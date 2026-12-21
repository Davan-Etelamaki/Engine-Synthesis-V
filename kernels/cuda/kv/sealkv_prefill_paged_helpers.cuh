#pragma once

// Internal PTX/SMEM helpers and GQA-packed Tensor Core paged prefill kernel
// for SealKV NVFP4 prefill. Included only by sealkv_prefill_paged.cu.

#include "sealkv_common.cuh"

namespace es_internal_sealkv_prefill_paged {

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
    constexpr bool CACHE_Q_REG = !(Q_ROWS == 8 && MAX_HEAD_DIM == 256);
    constexpr int O_REG_TILES = CACHE_Q_REG ? O_N_TILES : 24;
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
    __shared__ float sh_o_tail[CACHE_Q_REG ? 1 : (128 * (O_N_TILES - O_REG_TILES) * 4)];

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
    auto calc_q_base0 = [&]() -> int64_t {
        return (int64_t)r0_idx * num_q_heads * head_dim + (int64_t)qh * head_dim;
    };
    auto calc_q_base1 = [&]() -> int64_t {
        return (int64_t)r1_idx * num_q_heads * head_dim + (int64_t)qh * head_dim;
    };

    // Load Q directly into per-warp MMA A-operand register fragments (no SMEM staging).
    // For Q_ROWS==8 && MAX_HEAD_DIM==256, stream Q via __ldg inside the K loop to free 64 registers.
    uint32_t q_frag[CACHE_Q_REG ? K_STEPS : 1][4];
    if constexpr (CACHE_Q_REG) {
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int d0 = ks * 16 + tid_in_group * 2;
            if (has_r0 && d0 < head_dim) {
                q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(q + calc_q_base0() + d0);
                q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(q + calc_q_base0() + d0 + 8);
            } else {
                q_frag[ks][0] = 0u;
                q_frag[ks][2] = 0u;
            }
            if constexpr (Q_ROWS >= 2) {
                if (has_r1 && d0 < head_dim) {
                    q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(q + calc_q_base1() + d0);
                    q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(q + calc_q_base1() + d0 + 8);
                } else {
                    q_frag[ks][1] = 0u;
                    q_frag[ks][3] = 0u;
                }
            } else {
                q_frag[ks][1] = 0u;
                q_frag[ks][3] = 0u;
            }
        }
    }

    float reg_m0 = -1e30f;
    float reg_m1 = -1e30f;
    float reg_l0 = 0.0f;
    float reg_l1 = 0.0f;
    if constexpr (Q_ROWS < 8) {
        if (tid < M_ROWS) {
            sh_m[tid] = -1e30f;
            sh_l[tid] = 0.0f;
            sh_alpha[tid] = 1.0f;
        }
        __syncthreads();
    }

    float o_acc[O_REG_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < O_REG_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    if constexpr (!CACHE_Q_REG) {
        for (int nt = O_REG_TILES; nt < O_N_TILES; ++nt) {
            const int ob = (tid * (O_N_TILES - O_REG_TILES) + (nt - O_REG_TILES)) * 4;
            sh_o_tail[ob + 0] = 0.0f;
            sh_o_tail[ob + 1] = 0.0f;
            sh_o_tail[ob + 2] = 0.0f;
            sh_o_tail[ob + 3] = 0.0f;
        }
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
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    const bool kv_16b_ok =
        (((reinterpret_cast<uintptr_t>(k_nvfp4) | reinterpret_cast<uintptr_t>(v_nvfp4) |
           (uintptr_t)((int64_t)num_kv_heads * (head_dim >> 1)) |
           (uintptr_t)((int64_t)kvh * (head_dim >> 1))) & 15u) == 0u) &&
        ((head_dim & 31) == 0);
    const bool sc_4b_ok =
        (((reinterpret_cast<uintptr_t>(k_scales) | reinterpret_cast<uintptr_t>(v_scales) |
           (uintptr_t)((int64_t)num_kv_heads * blocks_per_head) |
           (uintptr_t)((int64_t)kvh * blocks_per_head)) & 3u) == 0u) &&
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

    int prev_km_phys = -1;
    int km_stage = 1;
    int tile_km_stage0 = 0;
    int tile_km_stage1 = 0;

    auto stage_tile = [&](int tile_idx, int stage) {
        int p;
        int t_base;
        int bk_valid;
        int phys;
        int fp16_slot;
        resolve_tile(tile_idx, p, t_base, bk_valid, phys, fp16_slot);
        if (bk_valid > 0 && phys >= 0 && fp16_slot < 0) {
            const int64_t pk_tok_stride = (int64_t)num_kv_heads * (head_dim >> 1);
            const int64_t sc_tok_stride = (int64_t)num_kv_heads * blocks_per_head;
            const int64_t pk_kvh_off = (int64_t)kvh * (head_dim >> 1);
            const int64_t sc_kvh_off = (int64_t)kvh * blocks_per_head;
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

            if (phys != prev_km_phys) {
                km_stage ^= 1;
                prev_km_phys = phys;
                if (km_16b_ok) {
                    const int km_chunks = head_dim >> 3;
                    if (tid < km_chunks) {
                        int64_t km_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;
                        cp_async_ca_16(&sh_km[km_stage][tid * 8], k_mean + km_base + tid * 8);
                    }
                } else {
                    int64_t km_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;
                    for (int d = tid; d < head_dim; d += 128) {
                        sh_km[km_stage][d] = k_mean ? k_mean[km_base + d] : __float2half(0.0f);
                    }
                }
            }
            if (stage == 0) {
                tile_km_stage0 = km_stage;
            } else {
                tile_km_stage1 = km_stage;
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

        int p;
        int t_base;
        int bk_valid;
        int phys;
        int fp16_slot;
        resolve_tile(tile_idx, p, t_base, bk_valid, phys, fp16_slot);

        const int km_cur = (cur == 0) ? tile_km_stage0 : tile_km_stage1;
        if (bk_valid > 0 && phys >= 0) {
            auto load_q_step = [&](int ks, uint32_t& qa0, uint32_t& qa1, uint32_t& qa2, uint32_t& qa3) {
                if constexpr (CACHE_Q_REG) {
                    qa0 = q_frag[ks][0];
                    qa1 = q_frag[ks][1];
                    qa2 = q_frag[ks][2];
                    qa3 = q_frag[ks][3];
                } else {
                    int d0 = ks * 16 + tid_in_group * 2;
                    qa0 = (has_r0 && d0 < head_dim) ? __ldg(reinterpret_cast<const uint32_t*>(q + calc_q_base0() + d0)) : 0u;
                    qa2 = (has_r0 && d0 < head_dim) ? __ldg(reinterpret_cast<const uint32_t*>(q + calc_q_base0() + d0 + 8)) : 0u;
                    qa1 = (has_r1 && d0 < head_dim) ? __ldg(reinterpret_cast<const uint32_t*>(q + calc_q_base1() + d0)) : 0u;
                    qa3 = (has_r1 && d0 < head_dim) ? __ldg(reinterpret_cast<const uint32_t*>(q + calc_q_base1() + d0 + 8)) : 0u;
                }
            };
            if constexpr (Q_ROWS == 8) {
                // Wide-verify Q_ROWS=8: each warp owns 2 Q-rows x G heads (16 rows) across all BK=32 keys,
                // doing Q@K^T, in-register exp2f causal softmax (zero SMEM/barriers), and P@V directly.
                float s_acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int tok_loc = nt * 8 + group_id;
                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    float s2 = 0.0f;
                    float s3 = 0.0f;
                    if (fp16_slot < 0) {
                        #pragma unroll
                        for (int ks = 0; ks < K_STEPS; ++ks) {
                            if (ks * 16 < head_dim) {
                                uint32_t b0 = 0u;
                                uint32_t b1 = 0u;
                                if (tok_loc < bk_valid) {
                                    uint8_t pk0 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group];
                                    uint8_t pk1 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group + 4];
                                    half2 ks_h2 = __half2half2(static_cast<half>(sh_k_sc[cur][tok_loc][ks]));
                                    half2 km0 = *reinterpret_cast<const half2*>(&sh_km[km_cur][ks * 16 + tid_in_group * 2]);
                                    half2 km1 = *reinterpret_cast<const half2*>(&sh_km[km_cur][ks * 16 + tid_in_group * 2 + 8]);
                                    half2 kb0 = __hfma2(decode_e2m1x2(pk0), ks_h2, km0);
                                    half2 kb1 = __hfma2(decode_e2m1x2(pk1), ks_h2, km1);
                                    b0 = *reinterpret_cast<const uint32_t*>(&kb0);
                                    b1 = *reinterpret_cast<const uint32_t*>(&kb1);
                                }
                                uint32_t qa0;
                                uint32_t qa1;
                                uint32_t qa2;
                                uint32_t qa3;
                                load_q_step(ks, qa0, qa1, qa2, qa3);
                                mma_m16n8k16_f32_f16(
                                    s0, s1, s2, s3,
                                    qa0, qa1, qa2, qa3,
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
                                uint32_t b0 = 0u;
                                uint32_t b1 = 0u;
                                if (tok_loc < bk_valid) {
                                    int d0 = ks * 16 + tid_in_group * 2;
                                    b0 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0);
                                    b1 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0 + 8);
                                }
                                uint32_t qa0;
                                uint32_t qa1;
                                uint32_t qa2;
                                uint32_t qa3;
                                load_q_step(ks, qa0, qa1, qa2, qa3);
                                mma_m16n8k16_f32_f16(
                                    s0, s1, s2, s3,
                                    qa0, qa1, qa2, qa3,
                                    b0, b1, s0, s1, s2, s3);
                            }
                        }
                    }
                    s_acc[nt][0] = s0;
                    s_acc[nt][1] = s1;
                    s_acc[nt][2] = s2;
                    s_acc[nt][3] = s3;
                }
                const int kv_pos_base = p * page_size + t_base;
                const int valid0 = has_r0 ? min(bk_valid, min(kv_len, start_pos + r0_idx + 1) - kv_pos_base) : 0;
                const int valid1 = has_r1 ? min(bk_valid, min(kv_len, start_pos + r1_idx + 1) - kv_pos_base) : 0;
                float rmax0 = -1e30f;
                float rmax1 = -1e30f;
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
                float alpha0 = 1.0f;
                float alpha1 = 1.0f;
                float m_new0 = reg_m0;
                float m_new1 = reg_m1;
                if (valid0 > 0) {
                    m_new0 = fmaxf(reg_m0, rmax0);
                    alpha0 = exp2f(reg_m0 - m_new0);
                }
                if (valid1 > 0) {
                    m_new1 = fmaxf(reg_m1, rmax1);
                    alpha1 = exp2f(reg_m1 - m_new1);
                }
                float rsum0 = 0.0f;
                float rsum1 = 0.0f;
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
                for (int nt = 0; nt < O_REG_TILES; ++nt) {
                    o_acc[nt][0] *= alpha0;
                    o_acc[nt][1] *= alpha0;
                    o_acc[nt][2] *= alpha1;
                    o_acc[nt][3] *= alpha1;
                }
                if constexpr (!CACHE_Q_REG) {
                    for (int nt = O_REG_TILES; nt < O_N_TILES; ++nt) {
                        const int ob = (tid * (O_N_TILES - O_REG_TILES) + (nt - O_REG_TILES)) * 4;
                        sh_o_tail[ob + 0] *= alpha0;
                        sh_o_tail[ob + 1] *= alpha0;
                        sh_o_tail[ob + 2] *= alpha1;
                        sh_o_tail[ob + 3] *= alpha1;
                    }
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
                            uint32_t vb0 = 0u;
                            uint32_t vb1 = 0u;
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
                            if constexpr (CACHE_Q_REG) {
                                mma_m16n8k16_f32_f16(
                                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                    pa[ks_i][0], pa[ks_i][1], pa[ks_i][2], pa[ks_i][3], vb0, vb1,
                                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
                            } else if (nt < O_REG_TILES) {
                                mma_m16n8k16_f32_f16(
                                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                    pa[ks_i][0], pa[ks_i][1], pa[ks_i][2], pa[ks_i][3], vb0, vb1,
                                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
                            } else {
                                const int ob = (tid * (O_N_TILES - O_REG_TILES) + (nt - O_REG_TILES)) * 4;
                                float d0 = sh_o_tail[ob + 0];
                                float d1 = sh_o_tail[ob + 1];
                                float d2 = sh_o_tail[ob + 2];
                                float d3 = sh_o_tail[ob + 3];
                                mma_m16n8k16_f32_f16(
                                    d0, d1, d2, d3, pa[ks_i][0], pa[ks_i][1], pa[ks_i][2], pa[ks_i][3], vb0, vb1,
                                    d0, d1, d2, d3);
                                sh_o_tail[ob + 0] = d0;
                                sh_o_tail[ob + 1] = d1;
                                sh_o_tail[ob + 2] = d2;
                                sh_o_tail[ob + 3] = d3;
                            }
                        }
                    }
                }
            } else {
                // 1. Q @ K^T with register-only NVFP4 -> FP16 dequantization directly into MMA B operand.
                const int n_base = warp_id * 8;
                const int tok_loc = n_base + group_id;
                float s0 = 0.0f;
                float s1 = 0.0f;
                float s2 = 0.0f;
                float s3 = 0.0f;

                if (fp16_slot < 0) {
                    #pragma unroll
                    for (int ks = 0; ks < K_STEPS; ++ks) {
                        if (ks * 16 < head_dim) {
                            uint32_t b0 = 0u;
                            uint32_t b1 = 0u;
                            if (tok_loc < bk_valid) {
                                uint8_t pk0 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group];
                                uint8_t pk1 = sh_k_nvfp4[cur][tok_loc][ks * 8 + tid_in_group + 4];
                                half2 ks_h2 = __half2half2(static_cast<half>(sh_k_sc[cur][tok_loc][ks]));
                                half2 km0 = *reinterpret_cast<const half2*>(&sh_km[km_cur][ks * 16 + tid_in_group * 2]);
                                half2 km1 = *reinterpret_cast<const half2*>(&sh_km[km_cur][ks * 16 + tid_in_group * 2 + 8]);
                                half2 kb0 = __hfma2(decode_e2m1x2(pk0), ks_h2, km0);
                                half2 kb1 = __hfma2(decode_e2m1x2(pk1), ks_h2, km1);
                                b0 = *reinterpret_cast<const uint32_t*>(&kb0);
                                b1 = *reinterpret_cast<const uint32_t*>(&kb1);
                            }
                            mma_m16n8k16_f32_f16(
                                s0, s1, s2, s3,
                                q_frag[CACHE_Q_REG ? ks : 0][0],
                                q_frag[CACHE_Q_REG ? ks : 0][1],
                                q_frag[CACHE_Q_REG ? ks : 0][2],
                                q_frag[CACHE_Q_REG ? ks : 0][3],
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
                            uint32_t b0 = 0u;
                            uint32_t b1 = 0u;
                            if (tok_loc < bk_valid) {
                                int d0 = ks * 16 + tid_in_group * 2;
                                b0 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0);
                                b1 = *reinterpret_cast<const uint32_t*>(page_fp16_buf + k_tok_base + d0 + 8);
                            }
                            mma_m16n8k16_f32_f16(
                                s0, s1, s2, s3,
                                q_frag[CACHE_Q_REG ? ks : 0][0],
                                q_frag[CACHE_Q_REG ? ks : 0][1],
                                q_frag[CACHE_Q_REG ? ks : 0][2],
                                q_frag[CACHE_Q_REG ? ks : 0][3],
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
                    uint32_t pa1 = 0u;
                    uint32_t pa3 = 0u;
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
                            uint32_t vb0 = 0u;
                            uint32_t vb1 = 0u;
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
        const int ob = (tid * (O_N_TILES - O_REG_TILES) + (nt - O_REG_TILES)) * 4;
        const float r0a = (CACHE_Q_REG || nt < O_REG_TILES) ? o_acc[nt < O_REG_TILES ? nt : 0][0] : sh_o_tail[ob + 0];
        const float r0b = (CACHE_Q_REG || nt < O_REG_TILES) ? o_acc[nt < O_REG_TILES ? nt : 0][1] : sh_o_tail[ob + 1];
        const float r1a = (CACHE_Q_REG || nt < O_REG_TILES) ? o_acc[nt < O_REG_TILES ? nt : 0][2] : sh_o_tail[ob + 2];
        const float r1b = (CACHE_Q_REG || nt < O_REG_TILES) ? o_acc[nt < O_REG_TILES ? nt : 0][3] : sh_o_tail[ob + 3];
        if (has_r0 && c0 < head_dim) {
            half2 o01 = __floats2half2_rn(r0a * inv_l0, r0b * inv_l0);
            *reinterpret_cast<uint32_t*>(out + calc_q_base0() + c0) = *reinterpret_cast<const uint32_t*>(&o01);
        }
        if constexpr (Q_ROWS >= 2) {
            if (has_r1 && c0 < head_dim) {
                half2 o23 = __floats2half2_rn(r1a * inv_l1, r1b * inv_l1);
                *reinterpret_cast<uint32_t*>(out + calc_q_base1() + c0) = *reinterpret_cast<const uint32_t*>(&o23);
            }
        }
    }
}

}  // namespace es_internal_sealkv_prefill_paged
