#include "sealkv_common.cuh"

namespace {

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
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

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = smem_u32addr(smem_ptr);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = smem_u32addr(smem_ptr);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// GQA-packed Tensor-Core paged NVFP4 prefill kernel.
// Shares every K/V page load across all G = num_q_heads / num_kv_heads (<= 8) query heads
// in the same CTA, packing Q_ROWS x G query vectors into mma.sync.aligned.m16n8k16
// (Q_ROWS=2 for dense causal prefill, Q_ROWS=1 for per-row sparse page selection).
// Compressed NVFP4 pages are double-buffered directly into SMEM via cp.async and
// dequantized in registers immediately before MMA (zero flat-FP16 staging buffer).
template <int Q_ROWS, int MAX_HEAD_DIM>
__global__ void nvfp4_paged_prefill_gqa_tc_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ page_fp16_buf,
    const int32_t* __restrict__ page_fp16_slot,
    const int32_t* __restrict__ block_table,
    half* __restrict__ out,
    int32_t rows,
    int32_t start_pos,
    int32_t kv_len,
    int32_t max_seq_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* __restrict__ topk_indices,
    int32_t topk_k)
{
    static_assert(Q_ROWS == 1 || Q_ROWS == 2 || Q_ROWS == 8, "Q_ROWS must be 1, 2, or 8");
    static_assert(MAX_HEAD_DIM == 128 || MAX_HEAD_DIM == 256, "MAX_HEAD_DIM must be 128 or 256");

    constexpr int NUM_WARPS = 4;
    constexpr int BK = 32;
    constexpr int K_STEPS = MAX_HEAD_DIM / 16;
    constexpr int O_N_TILES = (Q_ROWS == 8) ? (MAX_HEAD_DIM / 8) : ((MAX_HEAD_DIM / 8) / NUM_WARPS);
    constexpr int M_ROWS = 16;
    constexpr int SH_S_ROWS = (Q_ROWS == 8) ? 1 : M_ROWS;
    constexpr int SH_S_STRIDE = BK + 4;
    constexpr float LOG2E = 1.4426950408889634f;
    const float sm_scale_log2 = sm_scale * LOG2E;

    __shared__ alignas(16) uint8_t sh_k_nvfp4[2][BK][MAX_HEAD_DIM / 2];
    __shared__ alignas(16) uint8_t sh_v_nvfp4[2][BK][MAX_HEAD_DIM / 2];
    __shared__ alignas(16) __nv_fp8_e4m3 sh_k_sc[2][BK][MAX_HEAD_DIM / 16];
    __shared__ alignas(16) __nv_fp8_e4m3 sh_v_sc[2][BK][MAX_HEAD_DIM / 16];
    __shared__ alignas(16) half sh_km[2][MAX_HEAD_DIM];
    __shared__ alignas(16) float sh_s[SH_S_ROWS][SH_S_STRIDE];
    __shared__ float sh_m[SH_S_ROWS];
    __shared__ float sh_l[SH_S_ROWS];
    __shared__ float sh_alpha[SH_S_ROWS];

    // Reverse causal CTA launch order so longest causal query tiles launch first.
    const int q_tile = ((int)gridDim.x - 1) - (int)blockIdx.x;
    const int q_tile_start = q_tile * Q_ROWS;
    if (q_tile_start >= rows) return;

    const int kvh = (int)blockIdx.y;
    const int G = num_q_heads / num_kv_heads;
    const int qh_base = kvh * G;

    const int lane = (int)threadIdx.x;
    const int warp_id = (int)threadIdx.y;
    const int tid = warp_id * 32 + lane;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    const int r0_idx = (Q_ROWS == 8) ? (q_tile_start + warp_id * 2) : q_tile_start;
    const int r1_idx = r0_idx + 1;
    const bool has_r0 = (r0_idx < rows) && (group_id < G);
    const bool has_r1 = (Q_ROWS >= 2) && (r1_idx < rows) && (group_id < G);
    const int qh = qh_base + group_id;
    const int64_t q_base0 = (int64_t)r0_idx * num_q_heads * head_dim + (int64_t)qh * head_dim;
    const int64_t q_base1 = (int64_t)r1_idx * num_q_heads * head_dim + (int64_t)qh * head_dim;

    // Load Q directly into per-warp MMA A-operand register fragments (no SMEM staging).
    uint32_t q_frag[K_STEPS][4];
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int d0 = ks * 16 + tid_in_group * 2;
        if (has_r0 && d0 < head_dim) {
            q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(q + q_base0 + d0);
            q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(q + q_base0 + d0 + 8);
        } else {
            q_frag[ks][0] = 0u;
            q_frag[ks][2] = 0u;
        }
        if constexpr (Q_ROWS >= 2) {
            if (has_r1 && d0 < head_dim) {
                q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(q + q_base1 + d0);
                q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(q + q_base1 + d0 + 8);
            } else {
                q_frag[ks][1] = 0u;
                q_frag[ks][3] = 0u;
            }
        } else {
            q_frag[ks][1] = 0u;
            q_frag[ks][3] = 0u;
        }
    }

    float reg_m0 = -1e30f, reg_m1 = -1e30f;
    float reg_l0 = 0.0f, reg_l1 = 0.0f;
    if constexpr (Q_ROWS < 8) {
        if (tid < M_ROWS) {
            sh_m[tid] = -1e30f;
            sh_l[tid] = 0.0f;
            sh_alpha[tid] = 1.0f;
        }
        __syncthreads();
    }

    float o_acc[O_N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < O_N_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const int q_tile_end = min(q_tile_start + Q_ROWS, rows);
    const int tile_kv_limit = min(kv_len, start_pos + q_tile_end);
    const int tiles_per_page = (page_size + BK - 1) / BK;
    const bool use_sparse = (Q_ROWS == 1) && (topk_indices != nullptr) && (topk_k > 0);

    int total_tiles = 0;
    if (tile_kv_limit > 0 && max_seq_pages > 0) {
        if (use_sparse) {
            total_tiles = topk_k * tiles_per_page;
        } else {
            int n_pages = min((tile_kv_limit + page_size - 1) / page_size, max_seq_pages);
            total_tiles = n_pages * tiles_per_page;
        }
    }

    const int blocks_per_head = head_dim >> 4;
    const int64_t pk_tok_stride = (int64_t)num_kv_heads * (head_dim >> 1);
    const int64_t sc_tok_stride = (int64_t)num_kv_heads * blocks_per_head;
    const int64_t pk_kvh_off = (int64_t)kvh * (head_dim >> 1);
    const int64_t sc_kvh_off = (int64_t)kvh * blocks_per_head;
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    const bool kv_16b_ok =
        (((reinterpret_cast<uintptr_t>(k_nvfp4) | reinterpret_cast<uintptr_t>(v_nvfp4) |
           (uintptr_t)pk_tok_stride | (uintptr_t)pk_kvh_off) & 15u) == 0u) &&
        ((head_dim & 31) == 0);
    const bool sc_4b_ok =
        (((reinterpret_cast<uintptr_t>(k_scales) | reinterpret_cast<uintptr_t>(v_scales) |
           (uintptr_t)sc_tok_stride | (uintptr_t)sc_kvh_off) & 3u) == 0u) &&
        ((blocks_per_head & 3) == 0);
    const bool km_16b_ok =
        (k_mean != nullptr) &&
        (((reinterpret_cast<uintptr_t>(k_mean) | (uintptr_t)((size_t)head_dim * sizeof(half))) & 15u) == 0u);

    auto resolve_tile = [&](int tile_idx, int& p_out, int& t_base_out, int& bk_valid_out,
                            int& phys_out, int& fp16_slot_out) {
        int page_slot_idx = tile_idx / tiles_per_page;
        t_base_out = (tile_idx - page_slot_idx * tiles_per_page) * BK;
        p_out = use_sparse ? topk_indices[(int64_t)r0_idx * topk_k + page_slot_idx] : page_slot_idx;
        if (p_out < 0 || p_out >= max_seq_pages) {
            bk_valid_out = 0;
            phys_out = -1;
            fp16_slot_out = -1;
            return;
        }
        int page_tok_end = min(page_size, tile_kv_limit - p_out * page_size);
        bk_valid_out = min(BK, max(0, page_tok_end - t_base_out));
        if (bk_valid_out <= 0) {
            phys_out = -1;
            fp16_slot_out = -1;
            return;
        }
        phys_out = block_table[p_out];
        if (phys_out < 0) {
            bk_valid_out = 0;
            fp16_slot_out = -1;
            return;
        }
        fp16_slot_out = (page_fp16_slot && page_fp16_buf) ? page_fp16_slot[phys_out] : -1;
    };

    auto stage_tile = [&](int tile_idx, int stage) {
        int p, t_base, bk_valid, phys, fp16_slot;
        resolve_tile(tile_idx, p, t_base, bk_valid, phys, fp16_slot);
        if (bk_valid > 0 && phys >= 0 && fp16_slot < 0) {
            const int64_t page_tok_base = (int64_t)phys * page_size;
            if (kv_16b_ok) {
                const int chunks16 = head_dim >> 5;
                const int total_chunks = bk_valid * chunks16;
                for (int idx = tid; idx < total_chunks; idx += 128) {
                    int j = idx / chunks16;
                    int c = idx - j * chunks16;
                    int byte_off = c << 4;
                    int64_t tok_pk_base = (page_tok_base + t_base + j) * pk_tok_stride + pk_kvh_off;
                    cp_async_ca_16(&sh_k_nvfp4[stage][j][byte_off], k_nvfp4 + tok_pk_base + byte_off);
                    cp_async_ca_16(&sh_v_nvfp4[stage][j][byte_off], v_nvfp4 + tok_pk_base + byte_off);
                }
            } else {
                const int bytes_per_tok = head_dim >> 1;
                const int total_bytes = bk_valid * bytes_per_tok;
                for (int idx = tid; idx < total_bytes; idx += 128) {
                    int j = idx / bytes_per_tok;
                    int b = idx - j * bytes_per_tok;
                    int64_t tok_pk_base = (page_tok_base + t_base + j) * pk_tok_stride + pk_kvh_off;
                    sh_k_nvfp4[stage][j][b] = k_nvfp4[tok_pk_base + b];
                    sh_v_nvfp4[stage][j][b] = v_nvfp4[tok_pk_base + b];
                }
            }

            if (sc_4b_ok) {
                const int sc_chunks4 = blocks_per_head >> 2;
                const int total_sc = bk_valid * sc_chunks4;
                for (int idx = tid; idx < total_sc; idx += 128) {
                    int j = idx / sc_chunks4;
                    int c = idx - j * sc_chunks4;
                    int byte_off = c << 2;
                    int64_t tok_sc_base = (page_tok_base + t_base + j) * sc_tok_stride + sc_kvh_off;
                    cp_async_ca_4(&sh_k_sc[stage][j][byte_off], k_scales + tok_sc_base + byte_off);
                    cp_async_ca_4(&sh_v_sc[stage][j][byte_off], v_scales + tok_sc_base + byte_off);
                }
            } else {
                const int total_sc_b = bk_valid * blocks_per_head;
                for (int idx = tid; idx < total_sc_b; idx += 128) {
                    int j = idx / blocks_per_head;
                    int b = idx - j * blocks_per_head;
                    int64_t tok_sc_base = (page_tok_base + t_base + j) * sc_tok_stride + sc_kvh_off;
                    sh_k_sc[stage][j][b] = k_scales[tok_sc_base + b];
                    sh_v_sc[stage][j][b] = v_scales[tok_sc_base + b];
                }
            }

            if (km_16b_ok) {
                const int km_chunks = head_dim >> 3;
                if (tid < km_chunks) {
                    int64_t km_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;
                    cp_async_ca_16(&sh_km[stage][tid * 8], k_mean + km_base + tid * 8);
                }
            } else {
                int64_t km_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;
                for (int d = tid; d < head_dim; d += 128) {
                    sh_km[stage][d] = k_mean ? k_mean[km_base + d] : __float2half(0.0f);
                }
            }
        }
        cp_async_commit();
    };

    if (total_tiles > 0) {
        stage_tile(0, 0);
    }

    for (int tile_idx = 0; tile_idx < total_tiles; ++tile_idx) {
        const int cur = tile_idx & 1;
        const int nxt = cur ^ 1;
        if (tile_idx + 1 < total_tiles) {
            stage_tile(tile_idx + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int p, t_base, bk_valid, phys, fp16_slot;
        resolve_tile(tile_idx, p, t_base, bk_valid, phys, fp16_slot);

        if (bk_valid > 0 && phys >= 0) {
            if constexpr (Q_ROWS == 8) {
                // Wide-verify Q_ROWS=8: each warp owns 2 Q-rows x G heads (16 rows) across all BK=32 keys,
                // doing Q@K^T, in-register exp2f causal softmax (zero SMEM/barriers), and P@V directly.
                float s_acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int tok_loc = nt * 8 + group_id;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if (fp16_slot < 0) {
                        #pragma unroll
                        for (int ks = 0; ks < K_STEPS; ++ks) {
                            if (ks * 16 < head_dim) {
                                uint32_t b0 = 0u, b1 = 0u;
                                if (tok_loc < bk_valid) {
                                    uint8_t pk0 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group];
                                    uint8_t pk1 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group + 4];
                                    half2 ks_h2 = __half2half2(static_cast<half>(sh_k_sc[cur][tok_loc][ks]));
                                    half2 km0 = *reinterpret_cast<const half2*>(&sh_km[cur][ks * 16 + tid_in_group * 2]);
                                    half2 km1 = *reinterpret_cast<const half2*>(&sh_km[cur][ks * 16 + tid_in_group * 2 + 8]);
                                    half2 kb0 = __hfma2(decode_e2m1x2(pk0), ks_h2, km0);
                                    half2 kb1 = __hfma2(decode_e2m1x2(pk1), ks_h2, km1);
                                    b0 = *reinterpret_cast<const uint32_t*>(&kb0);
                                    b1 = *reinterpret_cast<const uint32_t*>(&kb1);
                                }
                                mma_m16n8k16_f32_f16(
                                    s0, s1, s2, s3,
                                    q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                                    b0, b1, s0, s1, s2, s3);
                            }
                        }
                    } else {
                        const int t_phys = t_base + tok_loc;
                        const int64_t k_tok_base = ((int64_t)fp16_slot * 2 + 0) * slot_plane_stride +
                                                   ((int64_t)t_phys * num_kv_heads + kvh) * head_dim;
                        #pragma unroll
                        for (int ks = 0; ks < K_STEPS; ++ks) {
                            if (ks * 16 < head_dim) {
                                uint32_t b0 = 0u, b1 = 0u;
                                if (tok_loc < bk_valid) {
                                    int d0 = ks * 16 + tid_in_group * 2;
                                    b0 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0);
                                    b1 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0 + 8);
                                }
                                mma_m16n8k16_f32_f16(
                                    s0, s1, s2, s3,
                                    q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                                    b0, b1, s0, s1, s2, s3);
                            }
                        }
                    }
                    s_acc[nt][0] = s0; s_acc[nt][1] = s1; s_acc[nt][2] = s2; s_acc[nt][3] = s3;
                }

                const int kv_pos_base = p * page_size + t_base;
                const int valid0 = has_r0 ? min(bk_valid, min(kv_len, start_pos + r0_idx + 1) - kv_pos_base) : 0;
                const int valid1 = has_r1 ? min(bk_valid, min(kv_len, start_pos + r1_idx + 1) - kv_pos_base) : 0;

                float rmax0 = -1e30f, rmax1 = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + tid_in_group * 2;
                    const int c1 = c0 + 1;
                    s_acc[nt][0] = (c0 < valid0) ? (s_acc[nt][0] * sm_scale_log2) : -1e30f;
                    s_acc[nt][1] = (c1 < valid0) ? (s_acc[nt][1] * sm_scale_log2) : -1e30f;
                    s_acc[nt][2] = (c0 < valid1) ? (s_acc[nt][2] * sm_scale_log2) : -1e30f;
                    s_acc[nt][3] = (c1 < valid1) ? (s_acc[nt][3] * sm_scale_log2) : -1e30f;
                    rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));

                float alpha0 = 1.0f, alpha1 = 1.0f;
                float m_new0 = reg_m0, m_new1 = reg_m1;
                if (valid0 > 0) {
                    m_new0 = fmaxf(reg_m0, rmax0);
                    alpha0 = exp2f(reg_m0 - m_new0);
                }
                if (valid1 > 0) {
                    m_new1 = fmaxf(reg_m1, rmax1);
                    alpha1 = exp2f(reg_m1 - m_new1);
                }

                float rsum0 = 0.0f, rsum1 = 0.0f;
                uint32_t pa[2][4];
                #pragma unroll
                for (int ks_i = 0; ks_i < 2; ++ks_i) {
                    const int nt_a = ks_i * 2;
                    const int nt_b = nt_a + 1;
                    const int ca0 = nt_a * 8 + tid_in_group * 2;
                    const int cb0 = nt_b * 8 + tid_in_group * 2;
                    float p00 = (ca0 < valid0) ? exp2f(s_acc[nt_a][0] - m_new0) : 0.0f;
                    float p01 = (ca0 + 1 < valid0) ? exp2f(s_acc[nt_a][1] - m_new0) : 0.0f;
                    float p10 = (ca0 < valid1) ? exp2f(s_acc[nt_a][2] - m_new1) : 0.0f;
                    float p11 = (ca0 + 1 < valid1) ? exp2f(s_acc[nt_a][3] - m_new1) : 0.0f;
                    float q00 = (cb0 < valid0) ? exp2f(s_acc[nt_b][0] - m_new0) : 0.0f;
                    float q01 = (cb0 + 1 < valid0) ? exp2f(s_acc[nt_b][1] - m_new0) : 0.0f;
                    float q10 = (cb0 < valid1) ? exp2f(s_acc[nt_b][2] - m_new1) : 0.0f;
                    float q11 = (cb0 + 1 < valid1) ? exp2f(s_acc[nt_b][3] - m_new1) : 0.0f;
                    rsum0 += (p00 + p01) + (q00 + q01);
                    rsum1 += (p10 + p11) + (q10 + q11);
                    half2 h0 = __floats2half2_rn(p00, p01);
                    half2 h1 = __floats2half2_rn(p10, p11);
                    half2 h2 = __floats2half2_rn(q00, q01);
                    half2 h3 = __floats2half2_rn(q10, q11);
                    pa[ks_i][0] = *reinterpret_cast<const uint32_t*>(&h0);
                    pa[ks_i][1] = *reinterpret_cast<const uint32_t*>(&h1);
                    pa[ks_i][2] = *reinterpret_cast<const uint32_t*>(&h2);
                    pa[ks_i][3] = *reinterpret_cast<const uint32_t*>(&h3);
                }
                rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
                rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
                rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
                rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
                if (valid0 > 0) {
                    reg_l0 = reg_l0 * alpha0 + rsum0;
                    reg_m0 = m_new0;
                }
                if (valid1 > 0) {
                    reg_l1 = reg_l1 * alpha1 + rsum1;
                    reg_m1 = m_new1;
                }

                #pragma unroll
                for (int nt = 0; nt < O_N_TILES; ++nt) {
                    o_acc[nt][0] *= alpha0;
                    o_acc[nt][1] *= alpha0;
                    o_acc[nt][2] *= alpha1;
                    o_acc[nt][3] *= alpha1;
                }

                #pragma unroll
                for (int ks_i = 0; ks_i < 2; ++ks_i) {
                    const int k_step = ks_i * 16;
                    const int t0 = k_step + tid_in_group * 2;
                    const int t1 = t0 + 1;
                    const int t2 = t0 + 8;
                    const int t3 = t2 + 1;
                    #pragma unroll
                    for (int nt = 0; nt < O_N_TILES; ++nt) {
                        const int col_base = nt * 8;
                        if (col_base < head_dim) {
                            const int d = col_base + group_id;
                            uint32_t vb0 = 0u, vb1 = 0u;
                            if (d < head_dim) {
                                if (fp16_slot < 0) {
                                    const int d_byte = d >> 1;
                                    const int d_nib = d & 1;
                                    const int d_blk = d >> 4;
                                    uint8_t bt0 = (t0 < bk_valid) ? sh_v_nvfp4[cur][t0][d_byte] : 0u;
                                    uint8_t bt1 = (t1 < bk_valid) ? sh_v_nvfp4[cur][t1][d_byte] : 0u;
                                    uint8_t bt2 = (t2 < bk_valid) ? sh_v_nvfp4[cur][t2][d_byte] : 0u;
                                    uint8_t bt3 = (t3 < bk_valid) ? sh_v_nvfp4[cur][t3][d_byte] : 0u;
                                    uint8_t n0 = d_nib ? (bt0 >> 4) : (bt0 & 0x0Fu);
                                    uint8_t n1 = d_nib ? (bt1 >> 4) : (bt1 & 0x0Fu);
                                    uint8_t n2 = d_nib ? (bt2 >> 4) : (bt2 & 0x0Fu);
                                    uint8_t n3 = d_nib ? (bt3 >> 4) : (bt3 & 0x0Fu);
                                    half st0 = (t0 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t0][d_blk]) : __float2half(0.0f);
                                    half st1 = (t1 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t1][d_blk]) : __float2half(0.0f);
                                    half st2 = (t2 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t2][d_blk]) : __float2half(0.0f);
                                    half st3 = (t3 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t3][d_blk]) : __float2half(0.0f);
                                    half2 v01 = __hmul2(decode_e2m1x2((uint8_t)(n0 | (n1 << 4))), __halves2half2(st0, st1));
                                    half2 v23 = __hmul2(decode_e2m1x2((uint8_t)(n2 | (n3 << 4))), __halves2half2(st2, st3));
                                    vb0 = *reinterpret_cast<const uint32_t*>(&v01);
                                    vb1 = *reinterpret_cast<const uint32_t*>(&v23);
                                } else {
                                    const int64_t v_plane = ((int64_t)fp16_slot * 2 + 1) * slot_plane_stride;
                                    const int64_t v_tok_stride = (int64_t)num_kv_heads * head_dim;
                                    const int64_t v_kvh_d = (int64_t)kvh * head_dim + d;
                                    half vh0 = (t0 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t0) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                    half vh1 = (t1 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t1) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                    half vh2 = (t2 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t2) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                    half vh3 = (t3 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t3) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                    half2 v01 = __halves2half2(vh0, vh1);
                                    half2 v23 = __halves2half2(vh2, vh3);
                                    vb0 = *reinterpret_cast<const uint32_t*>(&v01);
                                    vb1 = *reinterpret_cast<const uint32_t*>(&v23);
                                }
                            }
                            mma_m16n8k16_f32_f16(
                                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                pa[ks_i][0], pa[ks_i][1], pa[ks_i][2], pa[ks_i][3], vb0, vb1,
                                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
                        }
                    }
                }
            } else {
            // 1. Q @ K^T with register-only NVFP4 -> FP16 dequantization directly into MMA B operand.
            const int n_base = warp_id * 8;
            const int tok_loc = n_base + group_id;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

            if (fp16_slot < 0) {
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    if (ks * 16 < head_dim) {
                        uint32_t b0 = 0u, b1 = 0u;
                        if (tok_loc < bk_valid) {
                            uint8_t pk0 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group];
                            uint8_t pk1 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group + 4];
                            half2 ks_h2 = __half2half2(static_cast<half>(sh_k_sc[cur][tok_loc][ks]));
                            half2 km0 = *reinterpret_cast<const half2*>(&sh_km[cur][ks * 16 + tid_in_group * 2]);
                            half2 km1 = *reinterpret_cast<const half2*>(&sh_km[cur][ks * 16 + tid_in_group * 2 + 8]);
                            half2 kb0 = __hfma2(decode_e2m1x2(pk0), ks_h2, km0);
                            half2 kb1 = __hfma2(decode_e2m1x2(pk1), ks_h2, km1);
                            b0 = *reinterpret_cast<const uint32_t*>(&kb0);
                            b1 = *reinterpret_cast<const uint32_t*>(&kb1);
                        }
                        mma_m16n8k16_f32_f16(
                            s0, s1, s2, s3,
                            q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                            b0, b1,
                            s0, s1, s2, s3);
                    }
                }
            } else {
                const int t_phys = t_base + tok_loc;
                const int64_t k_tok_base = ((int64_t)fp16_slot * 2 + 0) * slot_plane_stride +
                                           ((int64_t)t_phys * num_kv_heads + kvh) * head_dim;
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    if (ks * 16 < head_dim) {
                        uint32_t b0 = 0u, b1 = 0u;
                        if (tok_loc < bk_valid) {
                            int d0 = ks * 16 + tid_in_group * 2;
                            b0 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0);
                            b1 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0 + 8);
                        }
                        mma_m16n8k16_f32_f16(
                            s0, s1, s2, s3,
                            q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                            b0, b1,
                            s0, s1, s2, s3);
                    }
                }
            }

            sh_s[group_id][n_base + tid_in_group * 2] = s0;
            sh_s[group_id][n_base + tid_in_group * 2 + 1] = s1;
            if constexpr (Q_ROWS == 2) {
                sh_s[group_id + 8][n_base + tid_in_group * 2] = s2;
                sh_s[group_id + 8][n_base + tid_in_group * 2 + 1] = s3;
            }
            __syncthreads();

            // 2. Online causal softmax over sh_s[Q_ROWS*8][32] -> in-place FP16 sh_p row + sh_alpha.
            const int kv_pos_base = p * page_size + t_base;
            #pragma unroll
            for (int r = warp_id; r < Q_ROWS * 8; r += NUM_WARPS) {
                int r_loc = r >> 3;
                int g = r & 7;
                int q_row = q_tile_start + r_loc;
                bool active = (q_row < rows) && (g < G);
                int kv_limit_r = active ? min(kv_len, start_pos + q_row + 1) : 0;
                int valid_for_q = min(bk_valid, kv_limit_r - kv_pos_base);
                half* sh_p_row = reinterpret_cast<half*>(&sh_s[r][0]);
                if (valid_for_q <= 0) {
                    sh_p_row[lane] = __float2half(0.0f);
                    if (lane == 0) sh_alpha[r] = 1.0f;
                } else {
                    float score = (lane < valid_for_q) ? (sh_s[r][lane] * sm_scale_log2) : -1e30f;
                    float rmax = score;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, m));
                    }
                    float m_old = sh_m[r];
                    float m_new = fmaxf(m_old, rmax);
                    float alpha = exp2f(m_old - m_new);
                    float w = (lane < valid_for_q) ? exp2f(score - m_new) : 0.0f;
                    __syncwarp();
                    sh_p_row[lane] = __float2half(w);
                    float rsum = w;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, m);
                    }
                    if (lane == 0) {
                        sh_m[r] = m_new;
                        sh_l[r] = sh_l[r] * alpha + rsum;
                        sh_alpha[r] = alpha;
                    }
                }
            }
            __syncthreads();

            // 3. Rescale o_acc and accumulate P @ V with register-only NVFP4 -> FP16 dequantization.
            float alpha0 = sh_alpha[group_id];
            float alpha1 = (Q_ROWS == 2) ? sh_alpha[group_id + 8] : 1.0f;
            #pragma unroll
            for (int nt = 0; nt < O_N_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                if constexpr (Q_ROWS == 2) {
                    o_acc[nt][2] *= alpha1;
                    o_acc[nt][3] *= alpha1;
                }
            }

            #pragma unroll
            for (int k_step = 0; k_step < BK; k_step += 16) {
                const half* p_row0 = reinterpret_cast<const half*>(&sh_s[group_id][0]) + k_step;
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(p_row0 + tid_in_group * 2);
                uint32_t pa2 = *reinterpret_cast<const uint32_t*>(p_row0 + tid_in_group * 2 + 8);
                uint32_t pa1 = 0u, pa3 = 0u;
                if constexpr (Q_ROWS == 2) {
                    const half* p_row1 = reinterpret_cast<const half*>(&sh_s[group_id + 8][0]) + k_step;
                    pa1 = *reinterpret_cast<const uint32_t*>(p_row1 + tid_in_group * 2);
                    pa3 = *reinterpret_cast<const uint32_t*>(p_row1 + tid_in_group * 2 + 8);
                }

                const int t0 = k_step + tid_in_group * 2;
                const int t1 = t0 + 1;
                const int t2 = t0 + 8;
                const int t3 = t2 + 1;

                #pragma unroll
                for (int nt = 0; nt < O_N_TILES; ++nt) {
                    const int col_base = (warp_id * O_N_TILES + nt) * 8;
                    if (col_base < head_dim) {
                        const int d = col_base + group_id;
                        uint32_t vb0 = 0u, vb1 = 0u;
                        if (d < head_dim) {
                            if (fp16_slot < 0) {
                                const int d_byte = d >> 1;
                                const int d_nib = d & 1;
                                const int d_blk = d >> 4;
                                uint8_t bt0 = (t0 < bk_valid) ? sh_v_nvfp4[cur][t0][d_byte] : 0u;
                                uint8_t bt1 = (t1 < bk_valid) ? sh_v_nvfp4[cur][t1][d_byte] : 0u;
                                uint8_t bt2 = (t2 < bk_valid) ? sh_v_nvfp4[cur][t2][d_byte] : 0u;
                                uint8_t bt3 = (t3 < bk_valid) ? sh_v_nvfp4[cur][t3][d_byte] : 0u;
                                uint8_t n0 = d_nib ? (bt0 >> 4) : (bt0 & 0x0Fu);
                                uint8_t n1 = d_nib ? (bt1 >> 4) : (bt1 & 0x0Fu);
                                uint8_t n2 = d_nib ? (bt2 >> 4) : (bt2 & 0x0Fu);
                                uint8_t n3 = d_nib ? (bt3 >> 4) : (bt3 & 0x0Fu);
                                half st0 = (t0 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t0][d_blk]) : __float2half(0.0f);
                                half st1 = (t1 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t1][d_blk]) : __float2half(0.0f);
                                half st2 = (t2 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t2][d_blk]) : __float2half(0.0f);
                                half st3 = (t3 < bk_valid) ? static_cast<half>(sh_v_sc[cur][t3][d_blk]) : __float2half(0.0f);
                                half2 v01 = __hmul2(decode_e2m1x2((uint8_t)(n0 | (n1 << 4))), __halves2half2(st0, st1));
                                half2 v23 = __hmul2(decode_e2m1x2((uint8_t)(n2 | (n3 << 4))), __halves2half2(st2, st3));
                                vb0 = *reinterpret_cast<const uint32_t*>(&v01);
                                vb1 = *reinterpret_cast<const uint32_t*>(&v23);
                            } else {
                                const int64_t v_plane = ((int64_t)fp16_slot * 2 + 1) * slot_plane_stride;
                                const int64_t v_tok_stride = (int64_t)num_kv_heads * head_dim;
                                const int64_t v_kvh_d = (int64_t)kvh * head_dim + d;
                                half vh0 = (t0 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t0) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                half vh1 = (t1 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t1) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                half vh2 = (t2 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t2) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                half vh3 = (t3 < bk_valid) ? page_fp16_buf[v_plane + (int64_t)(t_base + t3) * v_tok_stride + v_kvh_d] : __float2half(0.0f);
                                half2 v01 = __halves2half2(vh0, vh1);
                                half2 v23 = __halves2half2(vh2, vh3);
                                vb0 = *reinterpret_cast<const uint32_t*>(&v01);
                                vb1 = *reinterpret_cast<const uint32_t*>(&v23);
                            }
                        }
                        mma_m16n8k16_f32_f16(
                            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                            pa0, pa1, pa2, pa3, vb0, vb1,
                            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
                    }
                }
            }
            }
        }
        __syncthreads();
    }

    // Write normalized FP16 outputs from registers directly to global memory.
    const float inv_l0 = (Q_ROWS == 8)
        ? ((reg_l0 > 0.0f) ? (1.0f / reg_l0) : 0.0f)
        : ((sh_l[group_id] > 0.0f) ? (1.0f / sh_l[group_id]) : 0.0f);
    const float inv_l1 = (Q_ROWS == 8)
        ? ((reg_l1 > 0.0f) ? (1.0f / reg_l1) : 0.0f)
        : ((Q_ROWS == 2 && sh_l[group_id + 8] > 0.0f) ? (1.0f / sh_l[group_id + 8]) : 0.0f);

    #pragma unroll
    for (int nt = 0; nt < O_N_TILES; ++nt) {
        const int c0 = ((Q_ROWS == 8) ? nt : (warp_id * O_N_TILES + nt)) * 8 + tid_in_group * 2;
        if (has_r0 && c0 < head_dim) {
            half2 o01 = __floats2half2_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
            *reinterpret_cast<uint32_t*>(out + q_base0 + c0) = *reinterpret_cast<const uint32_t*>(&o01);
        }
        if constexpr (Q_ROWS >= 2) {
            if (has_r1 && c0 < head_dim) {
                half2 o23 = __floats2half2_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
                *reinterpret_cast<uint32_t*>(out + q_base1 + c0) = *reinterpret_cast<const uint32_t*>(&o23);
            }
        }
    }
}

template <int BQ, int BK, int MAX_HEAD_DIM>
__global__ void nvfp4_paged_prefill_tiled_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    EsGraphDesc desc,
    half* __restrict__ out,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale)
{
    static_assert(BQ == 64 && BK == 32,
                  "Tensor Core prefill tile requires BQ == 64 and BK == 32");
    static_assert(MAX_HEAD_DIM == 128 || MAX_HEAD_DIM == 256,
                  "MAX_HEAD_DIM must be 128 or 256");
    constexpr int NUM_WARPS = 8;
    constexpr int WARPS_M = BQ / 16;          // 4
    constexpr int WARPS_N = NUM_WARPS / WARPS_M;  // 2
    constexpr int K_STEPS = MAX_HEAD_DIM / 16;
    constexpr int O_N_TILES_PER_WARP = (MAX_HEAD_DIM / 8) / WARPS_N;
    constexpr int SH_STRIDE = MAX_HEAD_DIM + 8;  // +8 halves padding => 0 bank conflicts for ldmatrix
    constexpr int SH_S_STRIDE = BK + 4;          // 36 floats = 144 B (16 B aligned, 0 bank conflicts)
    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;

    // Q is staged in registers (q_frag[K_STEPS][4]) via sh_kv at CTA entry;
    // sh_p aliases sh_s row-in-place after softmax, keeping static smem <= 28 KB for hd=256.
    __shared__ alignas(16) half sh_kv[BK][SH_STRIDE];
    __shared__ alignas(16) half sh_km[MAX_HEAD_DIM];
    __shared__ alignas(16) float sh_s[BQ][SH_S_STRIDE];
    __shared__ float sh_m[BQ];
    __shared__ float sh_l[BQ];
    __shared__ float sh_alpha[BQ];

    if (desc.active_rows <= 0) return;
    int row = blockIdx.z;
    if (row >= desc.active_rows) return;

    int chunk_toks = (desc.extra_tokens > 0) ? desc.extra_tokens : max(1, total_tokens / desc.active_rows);
    int row_start = row * chunk_toks;
    int row_toks = (row == desc.active_rows - 1)
                       ? max(0, total_tokens - row_start)
                       : min(chunk_toks, max(0, total_tokens - row_start));
    // Causal LPT scheduling: reverse q_tile order so longest causal tiles launch first.
    int tiles_per_row = (row_toks + BQ - 1) / BQ;
    if ((int)blockIdx.x >= tiles_per_row) return;
    int q_tile = (tiles_per_row - 1) - (int)blockIdx.x;
    int q_tile_start = q_tile * BQ;

    int qh = blockIdx.y;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;
    int tid = warp_id * 32 + lane;

    int prefix_len = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;
    int q_tile_end = min(q_tile_start + BQ, row_toks);
    int valid_q_rows = q_tile_end - q_tile_start;
    int row_kv_limit = prefix_len + row_toks;
    int q_pos_tile_max = prefix_len + q_tile_end - 1;
    int tile_kv_limit = min(row_kv_limit, q_pos_tile_max + 1);

    if (tile_kv_limit <= 0) {
        for (int r = warp_id; r < valid_q_rows; r += NUM_WARPS) {
            int tok_global = row_start + q_tile_start + r;
            const int64_t out_base = (int64_t)tok_global * num_q_heads * head_dim + qh * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                out[out_base + d] = __float2half(0.0f);
            }
        }
        return;
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int m_base = warp_m * 16;
    const int k_pad = ((head_dim + 15) / 16) * 16;

    // Stage BQ=64 Q rows into per-warp register fragments q_frag[K_STEPS][4] using sh_kv[32] in 2 halves.
    uint32_t q_frag[K_STEPS][4];
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        for (int r_loc = warp_id; r_loc < 32; r_loc += NUM_WARPS) {
            int r = half_idx * 32 + r_loc;
            bool active_r = (r < valid_q_rows);
            int tok_global = row_start + q_tile_start + r;
            const int64_t q_base = (int64_t)tok_global * num_q_heads * head_dim + qh * head_dim;
            for (int d = lane; d < MAX_HEAD_DIM; d += 32) {
                sh_kv[r_loc][d] = (active_r && d < head_dim) ? q[q_base + d] : __float2half(0.0f);
            }
        }
        __syncthreads();
        if ((warp_m >> 1) == half_idx) {
            int m_loc = (warp_m & 1) * 16;
            int a_row = m_loc + (lane & 15);
            int a_col_off = (lane >> 4) * 8;
            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                ldmatrix_x4(q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                            smem_u32addr(&sh_kv[a_row][ks * 16 + a_col_off]));
            }
        }
        __syncthreads();
    }

    if (tid < BQ) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[O_N_TILES_PER_WARP][4];
    #pragma unroll
    for (int nt = 0; nt < O_N_TILES_PER_WARP; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    // Causal early-exit: only visit pages up to tile_kv_limit.
    int n_pages = min((tile_kv_limit + page_size - 1) / page_size, desc.max_seq_pages);
    int blocks_per_head = head_dim / 16;
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
    const int64_t pk_tok_stride = (int64_t)num_kv_heads * (head_dim / 2);
    const int64_t sc_tok_stride = (int64_t)num_kv_heads * blocks_per_head;

    constexpr int KV_ELEMS_PER_TH = MAX_HEAD_DIM / 8;
    const bool kv_vec_ok = ((head_dim & (KV_ELEMS_PER_TH - 1)) == 0);

    for (int p = 0; p < n_pages; ++p) {
        int page_tok_end = min(page_size, tile_kv_limit - p * page_size);
        if (page_tok_end <= 0) break;
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p];
        if (phys < 0) continue;
        int fp16_slot = (page_fp16_slot && sealkv_fp16) ? page_fp16_slot[phys] : -1;

        if (fp16_slot < 0) {
            const int64_t km_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;
            for (int d = tid; d < MAX_HEAD_DIM; d += NUM_WARPS * 32) {
                sh_km[d] = (d < head_dim && k_mean) ? k_mean[km_base + d] : __float2half(0.0f);
            }
            __syncthreads();
        }

        const int64_t page_tok_base = (int64_t)phys * page_size;
        const int64_t pk_kvh_off = (int64_t)kvh * (head_dim / 2);
        const int64_t sc_kvh_off = (int64_t)kvh * blocks_per_head;

        for (int t_base = 0; t_base < page_tok_end; t_base += BK) {
            int bk_valid = min(BK, page_tok_end - t_base);
            const int kv_pos_base = p * page_size + t_base;
            if (kv_pos_base >= tile_kv_limit) break;

            // 1. Cooperatively load and decode BK=32 K tokens into sh_kv via coalesced uint4/uint2 loads.
            if (kv_vec_ok) {
                const int kv_j = tid >> 3;
                const int kv_blk = tid & 7;
                const int kv_d0 = kv_blk * KV_ELEMS_PER_TH;
                uint4* sh_dst = reinterpret_cast<uint4*>(&sh_kv[kv_j][kv_d0]);
                if (kv_j < bk_valid && kv_d0 < head_dim) {
                    int t = t_base + kv_j;
                    if (fp16_slot >= 0) {
                        const int64_t k_off = ((int64_t)fp16_slot * 2 + 0) * slot_plane_stride +
                                              ((int64_t)t * num_kv_heads + kvh) * head_dim + kv_d0;
                        const uint4* src = reinterpret_cast<const uint4*>(sealkv_fp16 + k_off);
                        if constexpr (KV_ELEMS_PER_TH == 32) {
                            sh_dst[0] = src[0];
                            sh_dst[1] = src[1];
                            sh_dst[2] = src[2];
                            sh_dst[3] = src[3];
                        } else {
                            sh_dst[0] = src[0];
                            sh_dst[1] = src[1];
                        }
                    } else {
                        const int64_t tok_pk_base = (page_tok_base + t) * pk_tok_stride + pk_kvh_off;
                        const int64_t tok_sc_base = (page_tok_base + t) * sc_tok_stride + sc_kvh_off;
                        const uint4* km_src = reinterpret_cast<const uint4*>(&sh_km[kv_d0]);
                        if constexpr (KV_ELEMS_PER_TH == 32) {
                            uint4 pk16 = *reinterpret_cast<const uint4*>(k_nvfp4 + tok_pk_base + (kv_d0 >> 1));
                            half2 ks0 = __half2half2(static_cast<half>(k_scales[tok_sc_base + kv_blk * 2 + 0]));
                            half2 ks1 = __half2half2(static_cast<half>(k_scales[tok_sc_base + kv_blk * 2 + 1]));
                            sh_dst[0] = decode_nvfp4_x8_k(pk16.x, ks0, km_src[0]);
                            sh_dst[1] = decode_nvfp4_x8_k(pk16.y, ks0, km_src[1]);
                            sh_dst[2] = decode_nvfp4_x8_k(pk16.z, ks1, km_src[2]);
                            sh_dst[3] = decode_nvfp4_x8_k(pk16.w, ks1, km_src[3]);
                        } else {
                            uint2 pk8 = *reinterpret_cast<const uint2*>(k_nvfp4 + tok_pk_base + (kv_d0 >> 1));
                            half2 ks0 = __half2half2(static_cast<half>(k_scales[tok_sc_base + kv_blk]));
                            sh_dst[0] = decode_nvfp4_x8_k(pk8.x, ks0, km_src[0]);
                            sh_dst[1] = decode_nvfp4_x8_k(pk8.y, ks0, km_src[1]);
                        }
                    }
                } else {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (KV_ELEMS_PER_TH == 32) {
                        sh_dst[0] = z4;
                        sh_dst[1] = z4;
                        sh_dst[2] = z4;
                        sh_dst[3] = z4;
                    } else {
                        sh_dst[0] = z4;
                        sh_dst[1] = z4;
                    }
                }
            } else {
                const half2 zh2 = __floats2half2_rn(0.0f, 0.0f);
                for (int j = warp_id; j < BK; j += NUM_WARPS) {
                    if (j < bk_valid) {
                        int t = t_base + j;
                        const int64_t tok_pk_base = (page_tok_base + t) * pk_tok_stride + pk_kvh_off;
                        const int64_t tok_sc_base = (page_tok_base + t) * sc_tok_stride + sc_kvh_off;
                        for (int d0 = lane * 2; d0 < MAX_HEAD_DIM; d0 += 64) {
                            int d1 = d0 + 1;
                            half2 kh = zh2;
                            if (d0 < head_dim) {
                                if (fp16_slot >= 0) {
                                    int64_t k_off = ((int64_t)fp16_slot * 2 + 0) * slot_plane_stride +
                                                    ((int64_t)t * num_kv_heads + kvh) * head_dim + d0;
                                    half k0 = sealkv_fp16[k_off];
                                    half k1 = (d1 < head_dim) ? sealkv_fp16[k_off + 1] : __float2half(0.0f);
                                    kh = __halves2half2(k0, k1);
                                } else {
                                    half2 kd = decode_e2m1x2(k_nvfp4[tok_pk_base + (d0 >> 1)]);
                                    half2 ks = __half2half2(static_cast<half>(k_scales[tok_sc_base + (d0 >> 4)]));
                                    half2 km2 = *reinterpret_cast<const half2*>(&sh_km[d0]);
                                    kh = __hfma2(kd, ks, km2);
                                    if (d1 >= head_dim) kh = __halves2half2(kh.x, __float2half(0.0f));
                                }
                            }
                            *reinterpret_cast<half2*>(&sh_kv[j][d0]) = kh;
                        }
                    } else {
                        for (int d0 = lane * 2; d0 < MAX_HEAD_DIM; d0 += 64) {
                            *reinterpret_cast<half2*>(&sh_kv[j][d0]) = zh2;
                        }
                    }
                }
            }
            __syncthreads();

            // 2. Tensor Core Q(regs) @ K^T(smem) -> sh_s[BQ][BK] via ldmatrix.x4.
            const int n_base0 = warp_n * 16;
            const int k_ld_row = n_base0 + ((lane >> 4) * 8) + (lane & 7);
            const int k_ld_col_off = ((lane >> 3) & 1) * 8;
            float s0_0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f, s3_0 = 0.0f;
            float s0_1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f, s3_1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                if (ks * 16 < k_pad) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                smem_u32addr(&sh_kv[k_ld_row][ks * 16 + k_ld_col_off]));
                    mma_m16n8k16_f32_f16(
                        s0_0, s1_0, s2_0, s3_0,
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0_0, b1_0,
                        s0_0, s1_0, s2_0, s3_0);
                    mma_m16n8k16_f32_f16(
                        s0_1, s1_1, s2_1, s3_1,
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0_1, b1_1,
                        s0_1, s1_1, s2_1, s3_1);
                }
            }
            sh_s[m_base + group_id][n_base0 + tid_in_group * 2] = s0_0;
            sh_s[m_base + group_id][n_base0 + tid_in_group * 2 + 1] = s1_0;
            sh_s[m_base + group_id + 8][n_base0 + tid_in_group * 2] = s2_0;
            sh_s[m_base + group_id + 8][n_base0 + tid_in_group * 2 + 1] = s3_0;
            sh_s[m_base + group_id][n_base0 + 8 + tid_in_group * 2] = s0_1;
            sh_s[m_base + group_id][n_base0 + 8 + tid_in_group * 2 + 1] = s1_1;
            sh_s[m_base + group_id + 8][n_base0 + 8 + tid_in_group * 2] = s2_1;
            sh_s[m_base + group_id + 8][n_base0 + 8 + tid_in_group * 2 + 1] = s3_1;
            __syncthreads();

            // 3. Online softmax over sh_s[BQ][32] -> in-place FP16 sh_p row + sh_alpha[BQ].
            #pragma unroll
            for (int r = warp_id; r < BQ; r += NUM_WARPS) {
                int q_tok = q_tile_start + r;
                int kv_limit_r = (r < valid_q_rows) ? (prefix_len + q_tok + 1) : 0;
                int valid_for_q = min(bk_valid, kv_limit_r - kv_pos_base);
                half* sh_p_row = reinterpret_cast<half*>(&sh_s[r][0]);
                if (valid_for_q <= 0) {
                    sh_p_row[lane] = __float2half(0.0f);
                    if (lane == 0) sh_alpha[r] = 1.0f;
                } else {
                    float score = (lane < valid_for_q) ? (sh_s[r][lane] * sm_scale_log2) : -1e30f;
                    float rmax = score;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, m));
                    }
                    float m_old = sh_m[r];
                    float m_new = fmaxf(m_old, rmax);
                    float alpha = exp2f(m_old - m_new);
                    float w = (lane < valid_for_q) ? exp2f(score - m_new) : 0.0f;
                    __syncwarp();
                    sh_p_row[lane] = __float2half(w);
                    float rsum = w;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, m);
                    }
                    if (lane == 0) {
                        sh_m[r] = m_new;
                        sh_l[r] = sh_l[r] * alpha + rsum;
                        sh_alpha[r] = alpha;
                    }
                }
            }

            // 4. Cooperatively load and decode BK=32 V tokens into sh_kv via coalesced uint4/uint2 loads.
            if (kv_vec_ok) {
                const int kv_j = tid >> 3;
                const int kv_blk = tid & 7;
                const int kv_d0 = kv_blk * KV_ELEMS_PER_TH;
                uint4* sh_dst = reinterpret_cast<uint4*>(&sh_kv[kv_j][kv_d0]);
                if (kv_j < bk_valid && kv_d0 < head_dim) {
                    int t = t_base + kv_j;
                    if (fp16_slot >= 0) {
                        const int64_t v_off = ((int64_t)fp16_slot * 2 + 1) * slot_plane_stride +
                                              ((int64_t)t * num_kv_heads + kvh) * head_dim + kv_d0;
                        const uint4* src = reinterpret_cast<const uint4*>(sealkv_fp16 + v_off);
                        if constexpr (KV_ELEMS_PER_TH == 32) {
                            sh_dst[0] = src[0];
                            sh_dst[1] = src[1];
                            sh_dst[2] = src[2];
                            sh_dst[3] = src[3];
                        } else {
                            sh_dst[0] = src[0];
                            sh_dst[1] = src[1];
                        }
                    } else {
                        const int64_t tok_pk_base = (page_tok_base + t) * pk_tok_stride + pk_kvh_off;
                        const int64_t tok_sc_base = (page_tok_base + t) * sc_tok_stride + sc_kvh_off;
                        if constexpr (KV_ELEMS_PER_TH == 32) {
                            uint4 pk16 = *reinterpret_cast<const uint4*>(v_nvfp4 + tok_pk_base + (kv_d0 >> 1));
                            half2 vs0 = __half2half2(static_cast<half>(v_scales[tok_sc_base + kv_blk * 2 + 0]));
                            half2 vs1 = __half2half2(static_cast<half>(v_scales[tok_sc_base + kv_blk * 2 + 1]));
                            sh_dst[0] = decode_nvfp4_x8_v(pk16.x, vs0);
                            sh_dst[1] = decode_nvfp4_x8_v(pk16.y, vs0);
                            sh_dst[2] = decode_nvfp4_x8_v(pk16.z, vs1);
                            sh_dst[3] = decode_nvfp4_x8_v(pk16.w, vs1);
                        } else {
                            uint2 pk8 = *reinterpret_cast<const uint2*>(v_nvfp4 + tok_pk_base + (kv_d0 >> 1));
                            half2 vs0 = __half2half2(static_cast<half>(v_scales[tok_sc_base + kv_blk]));
                            sh_dst[0] = decode_nvfp4_x8_v(pk8.x, vs0);
                            sh_dst[1] = decode_nvfp4_x8_v(pk8.y, vs0);
                        }
                    }
                } else {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (KV_ELEMS_PER_TH == 32) {
                        sh_dst[0] = z4;
                        sh_dst[1] = z4;
                        sh_dst[2] = z4;
                        sh_dst[3] = z4;
                    } else {
                        sh_dst[0] = z4;
                        sh_dst[1] = z4;
                    }
                }
            } else {
                const half2 zh2 = __floats2half2_rn(0.0f, 0.0f);
                for (int j = warp_id; j < BK; j += NUM_WARPS) {
                    if (j < bk_valid) {
                        int t = t_base + j;
                        const int64_t tok_pk_base = (page_tok_base + t) * pk_tok_stride + pk_kvh_off;
                        const int64_t tok_sc_base = (page_tok_base + t) * sc_tok_stride + sc_kvh_off;
                        for (int d0 = lane * 2; d0 < MAX_HEAD_DIM; d0 += 64) {
                            int d1 = d0 + 1;
                            half2 vh = zh2;
                            if (d0 < head_dim) {
                                if (fp16_slot >= 0) {
                                    int64_t v_off = ((int64_t)fp16_slot * 2 + 1) * slot_plane_stride +
                                                    ((int64_t)t * num_kv_heads + kvh) * head_dim + d0;
                                    half v0 = sealkv_fp16[v_off];
                                    half v1 = (d1 < head_dim) ? sealkv_fp16[v_off + 1] : __float2half(0.0f);
                                    vh = __halves2half2(v0, v1);
                                } else {
                                    half2 vd = decode_e2m1x2(v_nvfp4[tok_pk_base + (d0 >> 1)]);
                                    half2 vs = __half2half2(static_cast<half>(v_scales[tok_sc_base + (d0 >> 4)]));
                                    vh = __hmul2(vd, vs);
                                    if (d1 >= head_dim) vh = __halves2half2(vh.x, __float2half(0.0f));
                                }
                            }
                            *reinterpret_cast<half2*>(&sh_kv[j][d0]) = vh;
                        }
                    } else {
                        for (int d0 = lane * 2; d0 < MAX_HEAD_DIM; d0 += 64) {
                            *reinterpret_cast<half2*>(&sh_kv[j][d0]) = zh2;
                        }
                    }
                }
            }
            __syncthreads();

            // 5. Rescale o_acc and accumulate Tensor Core P @ V (64x32 @ 32xhead_dim) via ldmatrix.x4.trans.
            float alpha0 = sh_alpha[m_base + group_id];
            float alpha1 = sh_alpha[m_base + group_id + 8];
            #pragma unroll
            for (int nt = 0; nt < O_N_TILES_PER_WARP; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
            const int p_ld_row = m_base + (lane & 15);
            const int p_ld_col_off = (lane >> 4) * 8;
            const int v_ld_row_off = lane & 15;
            const int v_ld_col_off = (lane >> 4) * 8;
            #pragma unroll
            for (int k_step = 0; k_step < BK; k_step += 16) {
                uint32_t pa0, pa1, pa2, pa3;
                const half* p_ptr = reinterpret_cast<const half*>(&sh_s[p_ld_row][0]) + k_step + p_ld_col_off;
                ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32addr(p_ptr));

                #pragma unroll
                for (int nt = 0; nt < O_N_TILES_PER_WARP; nt += 2) {
                    int col_base = (warp_n * O_N_TILES_PER_WARP + nt) * 8;
                    if (col_base < head_dim) {
                        uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                        ldmatrix_x4_trans(
                            vb0_0, vb1_0, vb0_1, vb1_1,
                            smem_u32addr(&sh_kv[k_step + v_ld_row_off][col_base + v_ld_col_off]));
                        mma_m16n8k16_f32_f16(
                            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                            pa0, pa1, pa2, pa3, vb0_0, vb1_0,
                            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
                        if (col_base + 8 < head_dim) {
                            mma_m16n8k16_f32_f16(
                                o_acc[nt + 1][0], o_acc[nt + 1][1], o_acc[nt + 1][2], o_acc[nt + 1][3],
                                pa0, pa1, pa2, pa3, vb0_1, vb1_1,
                                o_acc[nt + 1][0], o_acc[nt + 1][1], o_acc[nt + 1][2], o_acc[nt + 1][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Write normalized output from registers to global memory.
    int r0 = m_base + group_id;
    int r1 = m_base + group_id + 8;
    float inv_l0 = (sh_l[r0] > 0.0f) ? (1.0f / sh_l[r0]) : 0.0f;
    float inv_l1 = (sh_l[r1] > 0.0f) ? (1.0f / sh_l[r1]) : 0.0f;
    int64_t out_base0 = (int64_t)(row_start + q_tile_start + r0) * num_q_heads * head_dim + qh * head_dim;
    int64_t out_base1 = (int64_t)(row_start + q_tile_start + r1) * num_q_heads * head_dim + qh * head_dim;

    #pragma unroll
    for (int nt = 0; nt < O_N_TILES_PER_WARP; ++nt) {
        int c0 = (warp_n * O_N_TILES_PER_WARP + nt) * 8 + tid_in_group * 2;
        int c1 = c0 + 1;
        if (r0 < valid_q_rows) {
            if (c0 < head_dim) out[out_base0 + c0] = __float2half(o_acc[nt][0] * inv_l0);
            if (c1 < head_dim) out[out_base0 + c1] = __float2half(o_acc[nt][1] * inv_l0);
        }
        if (r1 < valid_q_rows) {
            if (c0 < head_dim) out[out_base1 + c0] = __float2half(o_acc[nt][2] * inv_l1);
            if (c1 < head_dim) out[out_base1 + c1] = __float2half(o_acc[nt][3] * inv_l1);
        }
    }
}

__global__ void nvfp4_paged_prefill_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    EsGraphDesc desc,
    half* __restrict__ out,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale)
{
    __shared__ float sh_warps[32];
    int tok_global = blockIdx.x;
    if (tok_global >= total_tokens || desc.active_rows <= 0) return;

    int qh = blockIdx.y;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int d = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    bool active_d = (d < head_dim);

    int chunk_toks = (desc.extra_tokens > 0) ? desc.extra_tokens : max(1, total_tokens / desc.active_rows);
    int row = tok_global / chunk_toks;
    if (row >= desc.active_rows) row = desc.active_rows - 1;
    int q_tok = tok_global - row * chunk_toks;

    int prefix_len = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;
    int kv_limit = prefix_len + q_tok + 1;  // Causal mask boundary
    if (kv_limit <= 0) {
        if (active_d) {
            out[(int64_t)tok_global * num_q_heads * head_dim + qh * head_dim + d] = __float2half(0.0f);
        }
        return;
    }

    float qv = active_d ? __half2float(q[(int64_t)tok_global * num_q_heads * head_dim + qh * head_dim + d]) : 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    int n_pages = min((kv_limit + page_size - 1) / page_size, desc.max_seq_pages);
    int blocks_per_head = head_dim / 16;
    // SealKV FP16 open tail: same layout and branch condition as the decode kernel —
    // K at (slot*2+0), V at (slot*2+1), each plane page_size*num_kv_heads*head_dim halves.
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    for (int p = 0; p < n_pages; ++p) {
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p];
        if (phys < 0) continue;
        int fp16_slot = (page_fp16_slot && sealkv_fp16) ? page_fp16_slot[phys] : -1;
        int tok_end = min(page_size, kv_limit - p * page_size);
        float km = (active_d && k_mean) ? __half2float(k_mean[((int64_t)phys * num_kv_heads + kvh) * head_dim + d]) : 0.0f;

        for (int t = 0; t < tok_end; ++t) {
            float kv = 0.0f, vv = 0.0f;
            if (active_d) {
                if (fp16_slot >= 0) {
                    int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim + d;
                    kv = __half2float(sealkv_fp16[((int64_t)fp16_slot * 2 + 0) * slot_plane_stride + tok_off]);
                    vv = __half2float(sealkv_fp16[((int64_t)fp16_slot * 2 + 1) * slot_plane_stride + tok_off]);
                } else {
                int64_t pk_off = ((int64_t)phys * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2) + (d / 2);
                int64_t sc_off = ((int64_t)phys * page_size + t) * (num_kv_heads * blocks_per_head) + kvh * blocks_per_head + (d / 16);
                half2 kd = decode_e2m1x2(k_nvfp4[pk_off]);
                half2 vd = decode_e2m1x2(v_nvfp4[pk_off]);
                float k_elem = (d & 1) ? __half2float(kd.y) : __half2float(kd.x);
                float v_elem = (d & 1) ? __half2float(vd.y) : __half2float(vd.x);
                kv = k_elem * (float)k_scales[sc_off] + km;
                vv = v_elem * (float)v_scales[sc_off];
                }
            }
            float prod = block_reduce_sum_warps(qv * kv, sh_warps, num_warps);
            float score = prod * sm_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = expf(m_max - m_new);
            float w = expf(score - m_new);
            l_sum = l_sum * alpha + w;
            o_acc = o_acc * alpha + w * vv;
            m_max = m_new;
        }
    }
    if (active_d) {
        out[(int64_t)tok_global * num_q_heads * head_dim + qh * head_dim + d] = __float2half(l_sum > 0.0f ? (o_acc / l_sum) : 0.0f);
    }
}

}  // namespace

extern "C" {

es_status_t es_nvfp4_paged_attn_prefill(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3,
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const EsGraphDesc* desc, void* out,
    int32_t total_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t page_size, float sm_scale, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 1024 || (head_dim % 16) != 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    // The FP16 open-tail pair is optional as a unit: either both present or both null.
    if ((!sealkv_fp16) != (!page_fp16_slot)) return ES_ERR_INVALID_ARG;
    if (total_tokens <= 0 || desc->active_rows <= 0) return ES_OK;
    if (head_dim <= 256) {
        int chunk_toks = (desc->extra_tokens > 0) ? desc->extra_tokens : (total_tokens / desc->active_rows > 0 ? total_tokens / desc->active_rows : 1);
        int last_row_toks = total_tokens - (desc->active_rows - 1) * chunk_toks;
        int max_row_toks = chunk_toks > last_row_toks ? chunk_toks : last_row_toks;
        dim3 block(32u, 8u, 1u);
        constexpr int BQ = 64;
        constexpr int BK = 32;
        int tiles_per_row = (max_row_toks + BQ - 1) / BQ;
        dim3 grid((unsigned)tiles_per_row, (unsigned)num_q_heads, (unsigned)desc->active_rows);
        if (head_dim <= 128) {
            nvfp4_paged_prefill_tiled_kernel<BQ, BK, 128><<<grid, block, 0, (cudaStream_t)stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot,
                *desc, (half*)out, total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
        } else {
            nvfp4_paged_prefill_tiled_kernel<BQ, BK, 256><<<grid, block, 0, (cudaStream_t)stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot,
                *desc, (half*)out, total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
        }
    } else {
        dim3 grid((unsigned)total_tokens, (unsigned)num_q_heads, 1);
        int threads = ((head_dim + 31) / 32) * 32;
        dim3 block((unsigned)threads, 1, 1);
        nvfp4_paged_prefill_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot,
            *desc, (half*)out, total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

int es_nvfp4_paged_prefill_gqa_tc(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales,
    const void* k_mean,
    const void* v_nvfp4,
    const void* v_scales,
    const void* page_fp16_buf,
    const int32_t* page_fp16_slot,
    const int32_t* block_table,
    void* out,
    int32_t rows,
    int32_t start_pos,
    int32_t kv_len,
    int32_t max_seq_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* topk_indices,
    int32_t topk_k,
    void* stream)
{
    if (!q || !k_nvfp4 || !k_scales || !v_nvfp4 || !v_scales || !block_table || !out ||
        rows < 0 || start_pos < 0 || kv_len < 0 || max_seq_pages < 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || (head_dim % 16) != 0 || page_size <= 0) {
        return (int)ES_ERR_INVALID_ARG;
    }
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio < 1 || gqa_ratio > 8) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if ((!page_fp16_buf) != (!page_fp16_slot)) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return (int)ES_OK;
    }

    const bool use_sparse = (topk_indices != nullptr && topk_k > 0);
    const bool use_wide_q8 = !use_sparse && (rows >= 4);
    const int q_rows_per_tile = use_sparse ? 1 : (use_wide_q8 ? 8 : 2);
    const int num_q_tiles = (rows + q_rows_per_tile - 1) / q_rows_per_tile;
    dim3 block(32u, 4u, 1u);
    dim3 grid((unsigned)num_q_tiles, (unsigned)num_kv_heads, 1u);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (use_sparse) {
        if (head_dim <= 128) {
            nvfp4_paged_prefill_gqa_tc_kernel<1, 128><<<grid, block, 0, cu_stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales,
                (const half*)k_mean, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
                (const half*)page_fp16_buf, page_fp16_slot, block_table, (half*)out,
                rows, start_pos, kv_len, max_seq_pages,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                topk_indices, topk_k);
        } else {
            nvfp4_paged_prefill_gqa_tc_kernel<1, 256><<<grid, block, 0, cu_stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales,
                (const half*)k_mean, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
                (const half*)page_fp16_buf, page_fp16_slot, block_table, (half*)out,
                rows, start_pos, kv_len, max_seq_pages,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                topk_indices, topk_k);
        }
    } else if (use_wide_q8) {
        if (head_dim <= 128) {
            nvfp4_paged_prefill_gqa_tc_kernel<8, 128><<<grid, block, 0, cu_stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales,
                (const half*)k_mean, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
                (const half*)page_fp16_buf, page_fp16_slot, block_table, (half*)out,
                rows, start_pos, kv_len, max_seq_pages,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                nullptr, 0);
        } else {
            nvfp4_paged_prefill_gqa_tc_kernel<8, 256><<<grid, block, 0, cu_stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales,
                (const half*)k_mean, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
                (const half*)page_fp16_buf, page_fp16_slot, block_table, (half*)out,
                rows, start_pos, kv_len, max_seq_pages,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                nullptr, 0);
        }
    } else {
        if (head_dim <= 128) {
            nvfp4_paged_prefill_gqa_tc_kernel<2, 128><<<grid, block, 0, cu_stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales,
                (const half*)k_mean, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
                (const half*)page_fp16_buf, page_fp16_slot, block_table, (half*)out,
                rows, start_pos, kv_len, max_seq_pages,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                nullptr, 0);
        } else {
            nvfp4_paged_prefill_gqa_tc_kernel<2, 256><<<grid, block, 0, cu_stream>>>(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales,
                (const half*)k_mean, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
                (const half*)page_fp16_buf, page_fp16_slot, block_table, (half*)out,
                rows, start_pos, kv_len, max_seq_pages,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                nullptr, 0);
        }
    }
    return cudaGetLastError() == cudaSuccess ? (int)ES_OK : (int)ES_ERR_CUDA;
}

}  // extern "C"
