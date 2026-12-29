// Mixed causal/bidirectional GQA FlashAttention-2 (mma.sync.m16n8k16 for HD 64/128
// with 2-stage cp.async double-buffering and XOR-swizzled SMEM) plus general scalar
// online-softmax fallback for arbitrary head_dim <= 256.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace es_dit_sdpa {

// Warp-cooperative tiled online-softmax SDPA with GQA and mixed causal prefix.
// Supports arbitrary head_dim <= 256, cross-attention (q_len != kv_len), and
// causal_prefix_len == 0 (bidirectional), > 0 (prefix causal), or INT32_MAX (full causal).
template <int V_PER_LANE, int TILE_K, int SUB_K>
__global__ void gqa_mmdit_sdpa_scalar_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t causal_prefix_len,
    float sm_scale_log2)
{
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int D_CAP = V_PER_LANE * 32;
    constexpr int V2 = V_PER_LANE / 2;

    __shared__ __nv_bfloat16 sh_k[TILE_K][D_CAP];
    __shared__ __nv_bfloat16 sh_v[TILE_K][D_CAP];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int qi = blockIdx.x * WARPS_PER_BLOCK + warp;
    const int q_h = blockIdx.y;
    const int kv_h = q_h / (num_q_heads / num_kv_heads);
    const int q_offset = kv_len - q_len;
    const int64_t q_row_stride = static_cast<int64_t>(num_q_heads) * head_dim;
    const int64_t kv_row_stride = static_cast<int64_t>(num_kv_heads) * head_dim;

    const bool active = (qi < q_len);
    int my_k_limit = 0;
    if (active) {
        if (causal_prefix_len == 0) {
            my_k_limit = kv_len;
        } else {
            const int gp = q_offset + qi;
            my_k_limit = (gp < causal_prefix_len) ? (gp + 1) : kv_len;
            if (my_k_limit < 0) my_k_limit = 0;
            if (my_k_limit > kv_len) my_k_limit = kv_len;
        }
    }

    int block_k_limit = 0;
    if (causal_prefix_len == 0) {
        block_k_limit = kv_len;
    } else {
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            const int wq = blockIdx.x * WARPS_PER_BLOCK + w;
            if (wq < q_len) {
                const int gp = q_offset + wq;
                int lim = (gp < causal_prefix_len) ? (gp + 1) : kv_len;
                if (lim < 0) lim = 0;
                if (lim > kv_len) lim = kv_len;
                if (lim > block_k_limit) block_k_limit = lim;
            }
        }
    }

    const bool vec_row_ok = ((head_dim % V_PER_LANE) == 0) &&
        (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
           reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(out)) &
          (static_cast<uintptr_t>(V_PER_LANE * 2) - 1u)) == 0);

    const int d0 = lane * V_PER_LANE;
    const bool lane_in_dim = (d0 < head_dim);
    float2 q_reg[V2];
    float2 o_acc[V2];
    #pragma unroll
    for (int i = 0; i < V2; ++i) {
        q_reg[i] = make_float2(0.0f, 0.0f);
        o_acc[i] = make_float2(0.0f, 0.0f);
    }

    if (active) {
        const int64_t q_base = static_cast<int64_t>(qi) * q_row_stride + static_cast<int64_t>(q_h) * head_dim;
        if (vec_row_ok && (d0 + V_PER_LANE <= head_dim)) {
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(q + q_base + d0);
            #pragma unroll
            for (int i = 0; i < V2; ++i) {
                q_reg[i] = __bfloat1622float2(q2[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < V2; ++i) {
                const int d = d0 + i * 2;
                const float a = (d < head_dim) ? __bfloat162float(q[q_base + d]) : 0.0f;
                const float b = (d + 1 < head_dim) ? __bfloat162float(q[q_base + d + 1]) : 0.0f;
                q_reg[i] = make_float2(a, b);
            }
        }
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    const __nv_bfloat16 bf0 = __float2bfloat16_rn(0.0f);

    for (int k_base = 0; k_base < block_k_limit; k_base += TILE_K) {
        const int tile_len = ((k_base + TILE_K) <= block_k_limit) ? TILE_K : (block_k_limit - k_base);
        if (vec_row_ok) {
            const int vec_per_row = head_dim / V_PER_LANE;
            const int total_vecs = tile_len * vec_per_row;
            for (int idx = threadIdx.x; idx < total_vecs; idx += WARPS_PER_BLOCK * 32) {
                const int tk = idx / vec_per_row;
                const int vc = idx - tk * vec_per_row;
                const int d = vc * V_PER_LANE;
                const int64_t kv_off =
                    static_cast<int64_t>(k_base + tk) * kv_row_stride + static_cast<int64_t>(kv_h) * head_dim + d;
                if constexpr (V_PER_LANE == 8) {
                    *reinterpret_cast<uint4*>(&sh_k[tk][d]) = *reinterpret_cast<const uint4*>(k + kv_off);
                    *reinterpret_cast<uint4*>(&sh_v[tk][d]) = *reinterpret_cast<const uint4*>(v + kv_off);
                } else {
                    *reinterpret_cast<uint2*>(&sh_k[tk][d]) = *reinterpret_cast<const uint2*>(k + kv_off);
                    *reinterpret_cast<uint2*>(&sh_v[tk][d]) = *reinterpret_cast<const uint2*>(v + kv_off);
                }
            }
        } else {
            const int total_load = tile_len * D_CAP;
            for (int idx = threadIdx.x; idx < total_load; idx += WARPS_PER_BLOCK * 32) {
                const int tk = idx / D_CAP;
                const int d = idx - tk * D_CAP;
                if (d < head_dim) {
                    const int64_t kv_off =
                        static_cast<int64_t>(k_base + tk) * kv_row_stride + static_cast<int64_t>(kv_h) * head_dim + d;
                    sh_k[tk][d] = k[kv_off];
                    sh_v[tk][d] = v[kv_off];
                } else {
                    sh_k[tk][d] = bf0;
                    sh_v[tk][d] = bf0;
                }
            }
        }
        __syncthreads();

        if (active && k_base < my_k_limit) {
            const int my_tile_end = ((k_base + tile_len) <= my_k_limit) ? tile_len : (my_k_limit - k_base);
            for (int s_base = 0; s_base < my_tile_end; s_base += SUB_K) {
                const int sub_len = ((s_base + SUB_K) <= my_tile_end) ? SUB_K : (my_tile_end - s_base);
                float sc[SUB_K];
                float m_tile = -INFINITY;

                #pragma unroll
                for (int j = 0; j < SUB_K; ++j) {
                    float s_val = -INFINITY;
                    if (j < sub_len) {
                        float dot = 0.0f;
                        if (lane_in_dim) {
                            const __nv_bfloat162* sk2 =
                                reinterpret_cast<const __nv_bfloat162*>(&sh_k[s_base + j][d0]);
                            #pragma unroll
                            for (int i = 0; i < V2; ++i) {
                                const float2 kv = __bfloat1622float2(sk2[i]);
                                dot = fmaf(q_reg[i].x, kv.x, dot);
                                dot = fmaf(q_reg[i].y, kv.y, dot);
                            }
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        }
                        s_val = dot * sm_scale_log2;
                        m_tile = fmaxf(m_tile, s_val);
                    }
                    sc[j] = s_val;
                }

                const float m_new = fmaxf(m_val, m_tile);
                const float alpha = (m_val == -INFINITY) ? 0.0f : exp2f(m_val - m_new);
                l_val *= alpha;
                #pragma unroll
                for (int i = 0; i < V2; ++i) {
                    o_acc[i].x *= alpha;
                    o_acc[i].y *= alpha;
                }

                #pragma unroll
                for (int j = 0; j < SUB_K; ++j) {
                    if (j < sub_len) {
                        const float p = exp2f(sc[j] - m_new);
                        l_val += p;
                        if (lane_in_dim) {
                            const __nv_bfloat162* sv2 =
                                reinterpret_cast<const __nv_bfloat162*>(&sh_v[s_base + j][d0]);
                            #pragma unroll
                            for (int i = 0; i < V2; ++i) {
                                const float2 vv = __bfloat1622float2(sv2[i]);
                                o_acc[i].x = fmaf(p, vv.x, o_acc[i].x);
                                o_acc[i].y = fmaf(p, vv.y, o_acc[i].y);
                            }
                        }
                    }
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        const int64_t o_base = static_cast<int64_t>(qi) * q_row_stride + static_cast<int64_t>(q_h) * head_dim;
        if (vec_row_ok && (d0 + V_PER_LANE <= head_dim)) {
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out + o_base + d0);
            #pragma unroll
            for (int i = 0; i < V2; ++i) {
                o2[i] = __float22bfloat162_rn(make_float2(o_acc[i].x * inv_l, o_acc[i].y * inv_l));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < V2; ++i) {
                const int d = d0 + i * 2;
                if (d < head_dim) out[o_base + d] = __float2bfloat16_rn(o_acc[i].x * inv_l);
                if (d + 1 < head_dim) out[o_base + d + 1] = __float2bfloat16_rn(o_acc[i].y * inv_l);
            }
        }
    }
}

__device__ __forceinline__ int32_t dit_k_lim(int32_t qi, int32_t q_offset, int32_t kv_len, int32_t cp_len) {
    if (cp_len == 0) return kv_len;
    const int32_t gp = q_offset + qi;
    int32_t lim = (gp < cp_len) ? (gp + 1) : kv_len;
    return (lim < 0) ? 0 : ((lim > kv_len) ? kv_len : lim);
}
__device__ __forceinline__ float dit_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t dit_pack_bf162(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t dit_load_bf162_raw(const __nv_bfloat16* p) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(u[0]) | (static_cast<uint32_t>(u[1]) << 16);
}
__device__ __forceinline__ void dit_mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dit_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dit_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dit_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void dit_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void dit_cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ float dit_quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}
__device__ __forceinline__ float dit_quad_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

template <int HEAD_DIM, int ROWS>
__device__ __forceinline__ void dit_load_tile_swz(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
    int32_t row_base, int32_t row_limit, int64_t row_stride, int32_t head_off, int32_t num_threads, int32_t vec8_ok) {
    constexpr int D8 = HEAD_DIM / 8, D8_SHIFT = (HEAD_DIM == 128) ? 4 : 3;
    if (vec8_ok) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < ROWS * D8; idx += num_threads) {
            const int r = idx >> D8_SHIFT, c8 = idx & (D8 - 1), gr = row_base + r, c8_swz = c8 ^ (r & 7);
            const int valid = (gr < row_limit) ? 16 : 0;
            dit_cp_async_cg_16(dst + r * HEAD_DIM + (c8_swz << 3),
                src + static_cast<int64_t>(valid ? gr : 0) * row_stride + head_off + (c8 << 3), valid);
        }
    } else {
        const __nv_bfloat16 bf0 = __float2bfloat16_rn(0.0f);
        for (int idx = threadIdx.x; idx < ROWS * HEAD_DIM; idx += num_threads) {
            const int r = idx / HEAD_DIM, c = idx - r * HEAD_DIM, c8_swz = (c >> 3) ^ (r & 7), gr = row_base + r;
            dst[r * HEAD_DIM + (c8_swz << 3) + (c & 7)] = (gr < row_limit)
                ? src[static_cast<int64_t>(gr) * row_stride + head_off + c] : bf0;
        }
    }
}

template <int HEAD_DIM>
__global__ __launch_bounds__(128, (HEAD_DIM == 64) ? 4 : 2)
void gqa_sdpa_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t causal_prefix_len, float sm_scale_log2, int32_t vec8_ok, int32_t out_aligned16)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BLOCK_M = 64, BLOCK_N = 32, NUM_THREADS = 128;
    constexpr int D_TILES8 = HEAD_DIM / 8, K_STEPS = HEAD_DIM / 16;
    constexpr int N_TILES8 = BLOCK_N / 8, N_TILES16 = BLOCK_N / 16;
    constexpr int KV_STAGE_ELEMS = BLOCK_N * HEAD_DIM;

    __shared__ __align__(16) __nv_bfloat16 sh_k[2 * KV_STAGE_ELEMS];
    __shared__ __align__(16) __nv_bfloat16 sh_v[2 * KV_STAGE_ELEMS];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid = lane >> 2, tlg = lane & 3;
    const int q0 = blockIdx.x * BLOCK_M, q_h = blockIdx.y;
    const int kv_h = q_h / (num_q_heads / num_kv_heads), q_offset = kv_len - q_len;
    const int32_t q_head_off = q_h * HEAD_DIM, kv_head_off = kv_h * HEAD_DIM;
    const int64_t kv_row_stride = static_cast<int64_t>(num_kv_heads) * HEAD_DIM;

    int block_k_limit = 0;
    if (causal_prefix_len == 0) {
        block_k_limit = kv_len;
    } else {
        const int q_end = (q0 + BLOCK_M < q_len) ? (q0 + BLOCK_M) : q_len;
        for (int qi = q0; qi < q_end; ++qi) {
            const int lim = dit_k_lim(qi, q_offset, kv_len, causal_prefix_len);
            if (lim > block_k_limit) block_k_limit = lim;
        }
    }

    const int num_tiles = (block_k_limit > 0) ? ((block_k_limit + BLOCK_N - 1) / BLOCK_N) : 0;

    if (num_tiles > 0) {
        dit_load_tile_swz<HEAD_DIM, BLOCK_N>(sh_k, k, 0, block_k_limit, kv_row_stride, kv_head_off, NUM_THREADS, vec8_ok);
        dit_load_tile_swz<HEAD_DIM, BLOCK_N>(sh_v, v, 0, block_k_limit, kv_row_stride, kv_head_off, NUM_THREADS, vec8_ok);
        if (vec8_ok) dit_cp_async_commit();
    }
    const int qi_lo_init = q0 + warp * 16 + gid, qi_hi_init = qi_lo_init + 8;
    const bool act_lo = (qi_lo_init < q_len), act_hi = (qi_hi_init < q_len);
    uint32_t q_reg[K_STEPS][4];
    {
        const int64_t q_row_stride = static_cast<int64_t>(num_q_heads) * HEAD_DIM;
        const __nv_bfloat16* qp_lo = act_lo ? (q + static_cast<int64_t>(qi_lo_init) * q_row_stride + q_head_off) : nullptr;
        const __nv_bfloat16* qp_hi = act_hi ? (q + static_cast<int64_t>(qi_hi_init) * q_row_stride + q_head_off) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int c0 = ks * 16 + tlg * 2;
            q_reg[ks][0] = qp_lo ? (vec8_ok ? *reinterpret_cast<const uint32_t*>(qp_lo + c0) : dit_load_bf162_raw(qp_lo + c0)) : 0u;
            q_reg[ks][1] = qp_hi ? (vec8_ok ? *reinterpret_cast<const uint32_t*>(qp_hi + c0) : dit_load_bf162_raw(qp_hi + c0)) : 0u;
            q_reg[ks][2] = qp_lo ? (vec8_ok ? *reinterpret_cast<const uint32_t*>(qp_lo + c0 + 8) : dit_load_bf162_raw(qp_lo + c0 + 8)) : 0u;
            q_reg[ks][3] = qp_hi ? (vec8_ok ? *reinterpret_cast<const uint32_t*>(qp_hi + c0 + 8) : dit_load_bf162_raw(qp_hi + c0 + 8)) : 0u;
        }
    }
    if (num_tiles > 0) { if (vec8_ok) dit_cp_async_wait0(); __syncthreads(); }
    float o_acc[D_TILES8][4];
    #pragma unroll
    for (int d = 0; d < D_TILES8; ++d) {
        o_acc[d][0] = 0.0f;
        o_acc[d][1] = 0.0f;
        o_acc[d][2] = 0.0f;
        o_acc[d][3] = 0.0f;
    }
    float m_lo = -INFINITY, m_hi = -INFINITY, l_lo = 0.0f, l_hi = 0.0f;
    const int k_lim_lo = act_lo ? dit_k_lim(qi_lo_init, q_offset, kv_len, causal_prefix_len) : 0;
    const int k_lim_hi = act_hi ? dit_k_lim(qi_hi_init, q_offset, kv_len, causal_prefix_len) : 0;
    const int ld_row = lane & 15, ld_c8_hi = lane >> 4, kv_swz_mask = ld_row & 7;

    for (int t = 0; t < num_tiles; ++t) {
        const int stage = t & 1;
        const int k_base = t * BLOCK_N;
        const __nv_bfloat16* sk = sh_k + stage * KV_STAGE_ELEMS;
        const __nv_bfloat16* sv = sh_v + stage * KV_STAGE_ELEMS;

        const bool has_next = (t + 1 < num_tiles);
        if (has_next && vec8_ok) {
            const int nstage = stage ^ 1, nk_base = (t + 1) * BLOCK_N;
            dit_load_tile_swz<HEAD_DIM, BLOCK_N>(sh_k + nstage * KV_STAGE_ELEMS, k, nk_base, block_k_limit, kv_row_stride, kv_head_off, NUM_THREADS, 1);
            dit_load_tile_swz<HEAD_DIM, BLOCK_N>(sh_v + nstage * KV_STAGE_ELEMS, v, nk_base, block_k_limit, kv_row_stride, kv_head_off, NUM_THREADS, 1);
            dit_cp_async_commit();
        }

        float s_acc[N_TILES8][4];
        #pragma unroll
        for (int n = 0; n < N_TILES8; ++n) {
            s_acc[n][0] = 0.0f;
            s_acc[n][1] = 0.0f;
            s_acc[n][2] = 0.0f;
            s_acc[n][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int kc8 = ((ks * 2) + ld_c8_hi) ^ kv_swz_mask;
            #pragma unroll
            for (int nt = 0; nt < N_TILES16; ++nt) {
                uint32_t b00, b10, b01, b11;
                dit_ldmatrix_x4(b00, b10, b01, b11, sk + (nt * 16 + ld_row) * HEAD_DIM + (kc8 << 3));
                dit_mma_m16n8k16_bf16(s_acc[nt * 2 + 0], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b00, b01);
                dit_mma_m16n8k16_bf16(s_acc[nt * 2 + 1], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b10, b11);
            }
        }

        const bool unmasked = (causal_prefix_len == 0)
            ? (k_base + BLOCK_N <= kv_len)
            : ((k_base + BLOCK_N <= k_lim_lo) && (k_base + BLOCK_N <= k_lim_hi));
        float row_max_lo = -INFINITY, row_max_hi = -INFINITY;
        if (unmasked) {
            #pragma unroll
            for (int n = 0; n < N_TILES8; ++n) {
                s_acc[n][0] *= sm_scale_log2; s_acc[n][1] *= sm_scale_log2;
                s_acc[n][2] *= sm_scale_log2; s_acc[n][3] *= sm_scale_log2;
                row_max_lo = fmaxf(row_max_lo, fmaxf(s_acc[n][0], s_acc[n][1]));
                row_max_hi = fmaxf(row_max_hi, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < N_TILES8; ++n) {
                const int kj0 = k_base + n * 8 + tlg * 2;
                const int kj1 = kj0 + 1;
                s_acc[n][0] = (act_lo && kj0 < k_lim_lo) ? (s_acc[n][0] * sm_scale_log2) : -INFINITY;
                s_acc[n][1] = (act_lo && kj1 < k_lim_lo) ? (s_acc[n][1] * sm_scale_log2) : -INFINITY;
                s_acc[n][2] = (act_hi && kj0 < k_lim_hi) ? (s_acc[n][2] * sm_scale_log2) : -INFINITY;
                s_acc[n][3] = (act_hi && kj1 < k_lim_hi) ? (s_acc[n][3] * sm_scale_log2) : -INFINITY;
                row_max_lo = fmaxf(row_max_lo, fmaxf(s_acc[n][0], s_acc[n][1]));
                row_max_hi = fmaxf(row_max_hi, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }

        const float m_lo_new = fmaxf(m_lo, dit_quad_max(row_max_lo));
        const float m_hi_new = fmaxf(m_hi, dit_quad_max(row_max_hi));
        const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : dit_ex2_approx(m_lo - m_lo_new);
        const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : dit_ex2_approx(m_hi - m_hi_new);
        m_lo = m_lo_new;
        m_hi = m_hi_new;
        const float m_lo_sub = (m_lo == -INFINITY) ? 0.0f : m_lo;
        const float m_hi_sub = (m_hi == -INFINITY) ? 0.0f : m_hi;

        if (__any_sync(0xFFFFFFFFu, (alpha_lo != 1.0f) || (alpha_hi != 1.0f))) {
            #pragma unroll
            for (int d = 0; d < D_TILES8; ++d) {
                o_acc[d][0] *= alpha_lo; o_acc[d][1] *= alpha_lo;
                o_acc[d][2] *= alpha_hi; o_acc[d][3] *= alpha_hi;
            }
        }

        float p_sum_lo = 0.0f, p_sum_hi = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES16; ++nt) {
            const float p00 = dit_ex2_approx(s_acc[nt * 2 + 0][0] - m_lo_sub);
            const float p01 = dit_ex2_approx(s_acc[nt * 2 + 0][1] - m_lo_sub);
            const float p02 = dit_ex2_approx(s_acc[nt * 2 + 0][2] - m_hi_sub);
            const float p03 = dit_ex2_approx(s_acc[nt * 2 + 0][3] - m_hi_sub);
            const float p10 = dit_ex2_approx(s_acc[nt * 2 + 1][0] - m_lo_sub);
            const float p11 = dit_ex2_approx(s_acc[nt * 2 + 1][1] - m_lo_sub);
            const float p12 = dit_ex2_approx(s_acc[nt * 2 + 1][2] - m_hi_sub);
            const float p13 = dit_ex2_approx(s_acc[nt * 2 + 1][3] - m_hi_sub);
            p_sum_lo += (p00 + p01) + (p10 + p11);
            p_sum_hi += (p02 + p03) + (p12 + p13);
            const uint32_t pa0 = dit_pack_bf162(p00, p01), pa1 = dit_pack_bf162(p02, p03);
            const uint32_t pa2 = dit_pack_bf162(p10, p11), pa3 = dit_pack_bf162(p12, p13);
            const __nv_bfloat16* sv_row = sv + (nt * 16 + ld_row) * HEAD_DIM;
            #pragma unroll
            for (int dt = 0; dt < D_TILES8; dt += 2) {
                const int vc8 = (dt + ld_c8_hi) ^ kv_swz_mask;
                uint32_t vb00, vb01, vb10, vb11;
                dit_ldmatrix_x4_trans(vb00, vb01, vb10, vb11, sv_row + (vc8 << 3));
                dit_mma_m16n8k16_bf16(o_acc[dt + 0], pa0, pa1, pa2, pa3, vb00, vb01);
                dit_mma_m16n8k16_bf16(o_acc[dt + 1], pa0, pa1, pa2, pa3, vb10, vb11);
            }
        }
        l_lo = l_lo * alpha_lo + dit_quad_sum(p_sum_lo);
        l_hi = l_hi * alpha_hi + dit_quad_sum(p_sum_hi);

        if (has_next) {
            if (vec8_ok) {
                dit_cp_async_wait0();
            } else {
                const int nstage = stage ^ 1, nk_base = (t + 1) * BLOCK_N;
                dit_load_tile_swz<HEAD_DIM, BLOCK_N>(sh_k + nstage * KV_STAGE_ELEMS, k, nk_base, block_k_limit, kv_row_stride, kv_head_off, NUM_THREADS, 0);
                dit_load_tile_swz<HEAD_DIM, BLOCK_N>(sh_v + nstage * KV_STAGE_ELEMS, v, nk_base, block_k_limit, kv_row_stride, kv_head_off, NUM_THREADS, 0);
            }
            __syncthreads();
        }
    }

    const int ep_lane = threadIdx.x & 31, ep_warp = threadIdx.x >> 5;
    const int ep_gid = ep_lane >> 2, ep_tlg = ep_lane & 3;
    const int ep_q0 = blockIdx.x * BLOCK_M, ep_q_h = blockIdx.y;
    const int ep_warp_q_row = ep_warp * 16;
    const int ep_qi_lo = ep_q0 + ep_warp_q_row + ep_gid, ep_qi_hi = ep_qi_lo + 8;
    const bool ep_act_lo = (ep_qi_lo < q_len), ep_act_hi = (ep_qi_hi < q_len);
    const int32_t ep_q_head_off = ep_q_h * HEAD_DIM;
    const int64_t q_row_stride = static_cast<int64_t>(num_q_heads) * HEAD_DIM;
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    if (out_aligned16) {
        if (num_tiles > 0) __syncthreads();
        __nv_bfloat16* sh_out = sh_k + ep_warp_q_row * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < D_TILES8; ++d) {
            const int col = d * 8 + ep_tlg * 2;
            *reinterpret_cast<uint32_t*>(sh_out + ep_gid * HEAD_DIM + col) =
                dit_pack_bf162(o_acc[d][0] * inv_l_lo, o_acc[d][1] * inv_l_lo);
            *reinterpret_cast<uint32_t*>(sh_out + (ep_gid + 8) * HEAD_DIM + col) =
                dit_pack_bf162(o_acc[d][2] * inv_l_hi, o_acc[d][3] * inv_l_hi);
        }
        __syncwarp();
        constexpr int D8 = HEAD_DIM / 8;
        constexpr int D8_SHIFT = (HEAD_DIM == 128) ? 4 : 3;
        #pragma unroll
        for (int idx = ep_lane; idx < 16 * D8; idx += 32) {
            const int rr = idx >> D8_SHIFT;
            const int c8 = idx & (D8 - 1);
            const int qi = ep_q0 + ep_warp_q_row + rr;
            if (qi < q_len) {
                const int64_t o_off = static_cast<int64_t>(qi) * q_row_stride + ep_q_head_off + (c8 << 3);
                *reinterpret_cast<uint4*>(out + o_off) =
                    *reinterpret_cast<const uint4*>(sh_out + rr * HEAD_DIM + (c8 << 3));
            }
        }
    } else {
        #pragma unroll
        for (int d = 0; d < D_TILES8; ++d) {
            const int col = d * 8 + ep_tlg * 2;
            if (ep_act_lo) {
                const int64_t o_off = static_cast<int64_t>(ep_qi_lo) * q_row_stride + ep_q_head_off + col;
                out[o_off + 0] = __float2bfloat16_rn(o_acc[d][0] * inv_l_lo);
                out[o_off + 1] = __float2bfloat16_rn(o_acc[d][1] * inv_l_lo);
            }
            if (ep_act_hi) {
                const int64_t o_off = static_cast<int64_t>(ep_qi_hi) * q_row_stride + ep_q_head_off + col;
                out[o_off + 0] = __float2bfloat16_rn(o_acc[d][2] * inv_l_hi);
                out[o_off + 1] = __float2bfloat16_rn(o_acc[d][3] * inv_l_hi);
            }
        }
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)q_len;
    (void)kv_len;
    (void)num_q_heads;
    (void)num_kv_heads;
    (void)causal_prefix_len;
    (void)sm_scale_log2;
    (void)vec8_ok;
    (void)out_aligned16;
    __trap();
#endif
}

}  // namespace es_dit_sdpa
