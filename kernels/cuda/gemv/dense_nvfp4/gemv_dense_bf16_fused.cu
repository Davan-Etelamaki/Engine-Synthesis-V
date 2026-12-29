#include "gemv_dense_common.cuh"

using namespace gemv_dense_internal;

namespace {

template <int TM, int SPLIT_K>
__global__ __launch_bounds__(128)
void gemv_dense_bf16_mr_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ partials,
    uint32_t* __restrict__ tickets,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int kBk = 128;
    constexpr int kStages = 3;
    constexpr int kSmemStride = 136;  // 128 + 8 bf16 padding (272 B)
    constexpr int kRowTiles = TM / 8;

    union SharedTile {
        struct {
            alignas(16) uint16_t w[kStages][16][kSmemStride];
            alignas(16) uint16_t x[kStages][TM][kSmemStride];
        } pipe;
        alignas(16) float out[4][TM][16];
    };
    __shared__ SharedTile smem;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = (int)blockIdx.x << 4;
    const int sk = (int)blockIdx.y;

    const int k_tiles = (k_dim + kBk - 1) >> 7;
    const int t_per_sk = (k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * t_per_sk) << 7;
    int k_end = ((sk + 1) * t_per_sk) << 7;
    if (k_end > k_dim) k_end = k_dim;

    const int load_r = tid >> 4;
    const int load_c = (tid & 15) << 3;
    const __nv_bfloat16* w_ptr0 = w + (size_t)(n_base + load_r) * (size_t)k_dim + (size_t)load_c;
    const __nv_bfloat16* w_ptr1 = w_ptr0 + (size_t)8 * (size_t)k_dim;
    const __nv_bfloat16* x_ptr0 = x + (size_t)load_r * (size_t)k_dim + (size_t)load_c;
    const __nv_bfloat16* x_ptr1 = x_ptr0 + (size_t)8 * (size_t)k_dim;

    auto load_w_stage = [&](int stage, int k_base) {
        const int kw = k_base + load_c;
        uint16_t* dst_w0 = &smem.pipe.w[stage][load_r][load_c];
        uint16_t* dst_w1 = &smem.pipe.w[stage][load_r + 8][load_c];
        if (kw < k_end) {
            es_cp_async_cg_16(dst_w0, w_ptr0 + k_base);
            es_cp_async_cg_16(dst_w1, w_ptr1 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_w0) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_w1) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_x_stage = [&](int stage, int k_base) {
        const int kx = k_base + load_c;
        uint16_t* dst_x0 = &smem.pipe.x[stage][load_r][load_c];
        if (load_r < rows && kx < k_end) {
            es_cp_async_ca_16(dst_x0, x_ptr0 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_x0) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (TM == 16) {
            uint16_t* dst_x1 = &smem.pipe.x[stage][load_r + 8][load_c];
            if (load_r + 8 < rows && kx < k_end) {
                es_cp_async_ca_16(dst_x1, x_ptr1 + k_base);
            } else {
                *reinterpret_cast<uint4*>(dst_x1) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const int num_iters = (k_end > k_start) ? ((k_end - k_start + kBk - 1) >> 7) : 0;
    if (num_iters > 0) {
        load_w_stage(0, k_start);
    }
    es_internal::es_pdl_wait();

    float acc[kRowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        acc[rt][0] = 0.0f;
        acc[rt][1] = 0.0f;
        acc[rt][2] = 0.0f;
        acc[rt][3] = 0.0f;
    }

    if (num_iters > 0) {
        load_x_stage(0, k_start);
        es_cp_async_commit_group();
        if (num_iters > 1) {
            load_w_stage(1, k_start + kBk);
            load_x_stage(1, k_start + kBk);
            es_cp_async_commit_group();
        }

        const int k_sub = warp << 5;
        const int w_ld_row = lane & 15;
        const int w_ld_col = k_sub + ((lane >> 4) << 3);
        const int x_ld_row = lane & 7;
        const int x_ld_col = k_sub + (((lane >> 3) & 1) << 3);

        int cur = 0;
        int pf = 2;
        for (int it = 0; it < num_iters; ++it) {
            if (it + 1 < num_iters) {
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks << 4;
                uint32_t a0, a1, a2, a3;
                es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.w[cur][w_ld_row][w_ld_col + k_off]);

                #pragma unroll
                for (int rt = 0; rt < kRowTiles; ++rt) {
                    uint32_t b0, b1;
                    es_ldmatrix_x2(b0, b1, &smem.pipe.x[cur][rt * 8 + x_ld_row][x_ld_col + k_off]);
                    es_mma_m16n8k16_bf16_f32(
                        acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3],
                        a0, a1, a2, a3, b0, b1,
                        acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3]);
                }
            }

            if (it + 2 < num_iters) {
                const int pf_k = k_start + (it + 2) * kBk;
                load_w_stage(pf, pf_k);
                load_x_stage(pf, pf_k);
                es_cp_async_commit_group();
            }
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        const int r0 = rt * 8 + tid_in_group * 2;
        const int r1 = r0 + 1;
        smem.out[warp][r0][group_id]     = acc[rt][0];
        smem.out[warp][r1][group_id]     = acc[rt][1];
        smem.out[warp][r0][group_id + 8] = acc[rt][2];
        smem.out[warp][r1][group_id + 8] = acc[rt][3];
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < TM * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (r < rows) {
            const float sum = smem.out[0][r][c] + smem.out[1][r][c] +
                              smem.out[2][r][c] + smem.out[3][r][c];
            if constexpr (SPLIT_K == 1) {
                y[(size_t)r * (size_t)n_dim + (size_t)(n_base + c)] = __float2bfloat16_rn(sum);
            } else {
                partials[((size_t)sk * (size_t)rows + (size_t)r) * (size_t)n_dim + (size_t)(n_base + c)] = sum;
            }
        }
    }

    if constexpr (SPLIT_K > 1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
        __threadfence();
#endif
        __syncthreads();
        __shared__ uint32_t s_is_last;
        if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            uint32_t old_tkt;
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                         : "=r"(old_tkt)
                         : "l"(&tickets[blockIdx.x]), "r"(1u)
                         : "memory");
            uint32_t arrived = old_tkt + 1u;
#else
            uint32_t arrived = atomicAdd(&tickets[blockIdx.x], 1u) + 1u;
#endif
            uint32_t is_last = (arrived == (uint32_t)SPLIT_K) ? 1u : 0u;
            if (is_last) {
                atomicExch(&tickets[blockIdx.x], 0u);
            }
            s_is_last = is_last;
        }
        __syncthreads();
        if (s_is_last) {
            const size_t stride = (size_t)rows * (size_t)n_dim;
            #pragma unroll
            for (int idx = tid; idx < TM * 16; idx += 128) {
                const int r = idx >> 4;
                const int c = idx & 15;
                if (r < rows) {
                    const size_t elem_off = (size_t)r * (size_t)n_dim + (size_t)(n_base + c);
                    float total = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < SPLIT_K; ++s) {
                        total += __ldcg(&partials[(size_t)s * stride + elem_off]);
                    }
                    y[elem_off] = __float2bfloat16_rn(total);
                }
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int TM, int SPLIT_K>
static cudaError_t launch_gemv_dense_bf16_mr_impl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float* partials,
    uint32_t* tickets,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    cudaStream_t stream)
{
    const dim3 grid((unsigned)(n_dim >> 4), (unsigned)SPLIT_K, 1);
    const dim3 block(128, 1, 1);
    return es_internal::launch_kernel_pdl(
        gemv_dense_bf16_mr_kernel<TM, SPLIT_K>,
        grid, block, 0, stream,
        x, w, y, partials, tickets, rows, k_dim, n_dim);
}

static cudaError_t launch_gemv_dense_bf16_mr(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float* partials,
    uint32_t* tickets,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int split_k,
    cudaStream_t stream)
{
    if (rows <= 8) {
        switch (split_k) {
            case 8: return launch_gemv_dense_bf16_mr_impl<8, 8>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
            case 4: return launch_gemv_dense_bf16_mr_impl<8, 4>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
            case 2: return launch_gemv_dense_bf16_mr_impl<8, 2>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
            default: return launch_gemv_dense_bf16_mr_impl<8, 1>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
        }
    }
    switch (split_k) {
        case 8: return launch_gemv_dense_bf16_mr_impl<16, 8>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
        case 4: return launch_gemv_dense_bf16_mr_impl<16, 4>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
        case 2: return launch_gemv_dense_bf16_mr_impl<16, 2>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
        default: return launch_gemv_dense_bf16_mr_impl<16, 1>(x, w, y, partials, tickets, rows, k_dim, n_dim, stream);
    }
}

// Multi-row fused Q+K+V BF16 SWAP_AB TensorCore GEMM for rows in 2..16.
// Partitions q_dim + 2*kv_dim output N-tiles across gridDim.x with 3-stage
// cp.async pipelining (kBk=128) and PDL weight prefetch before grid sync.
template <int TM, int SPLIT_K>
__global__ __launch_bounds__(128)
void gemv_dense_bf16_qkv_mr_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    float* __restrict__ partials,
    int32_t rows,
    int32_t k_dim,
    int32_t q_dim,
    int32_t kv_dim)
{
    constexpr int kBk = 128;
    constexpr int kStages = 3;
    constexpr int kSmemStride = 136;  // 128 + 8 bf16 padding (272 B)
    constexpr int kRowTiles = TM / 8;

    union SharedTile {
        struct {
            alignas(16) uint16_t w[kStages][16][kSmemStride];
            alignas(16) uint16_t x[kStages][TM][kSmemStride];
        } pipe;
        alignas(16) float out[4][TM][16];
    };
    __shared__ SharedTile smem;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_idx = (int)blockIdx.x;
    const int sk = (int)blockIdx.y;

    const int q_tiles = q_dim >> 4;
    const int kv_tiles = kv_dim >> 4;
    const __nv_bfloat16* w;
    __nv_bfloat16* y;
    int32_t n_local;
    int n_base;
    if (tile_idx < q_tiles) {
        w = wq;
        y = out_q;
        n_local = q_dim;
        n_base = tile_idx << 4;
    } else if (tile_idx < q_tiles + kv_tiles) {
        w = wk;
        y = out_k;
        n_local = kv_dim;
        n_base = (tile_idx - q_tiles) << 4;
    } else {
        w = wv;
        y = out_v;
        n_local = kv_dim;
        n_base = (tile_idx - q_tiles - kv_tiles) << 4;
    }

    const int k_tiles = (k_dim + kBk - 1) >> 7;
    const int t_per_sk = (k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * t_per_sk) << 7;
    int k_end = ((sk + 1) * t_per_sk) << 7;
    if (k_end > k_dim) k_end = k_dim;

    const int load_r = tid >> 4;
    const int load_c = (tid & 15) << 3;
    const __nv_bfloat16* w_ptr0 = w + (size_t)(n_base + load_r) * (size_t)k_dim + (size_t)load_c;
    const __nv_bfloat16* w_ptr1 = w_ptr0 + (size_t)8 * (size_t)k_dim;
    const __nv_bfloat16* x_ptr0 = x + (size_t)load_r * (size_t)k_dim + (size_t)load_c;
    const __nv_bfloat16* x_ptr1 = x_ptr0 + (size_t)8 * (size_t)k_dim;

    auto load_w_stage = [&](int stage, int k_base) {
        const int kw = k_base + load_c;
        uint16_t* dst_w0 = &smem.pipe.w[stage][load_r][load_c];
        uint16_t* dst_w1 = &smem.pipe.w[stage][load_r + 8][load_c];
        if (kw < k_end) {
            es_cp_async_cg_16(dst_w0, w_ptr0 + k_base);
            es_cp_async_cg_16(dst_w1, w_ptr1 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_w0) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_w1) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_x_stage = [&](int stage, int k_base) {
        const int kx = k_base + load_c;
        uint16_t* dst_x0 = &smem.pipe.x[stage][load_r][load_c];
        if (load_r < rows && kx < k_end) {
            es_cp_async_ca_16(dst_x0, x_ptr0 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_x0) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (TM == 16) {
            uint16_t* dst_x1 = &smem.pipe.x[stage][load_r + 8][load_c];
            if (load_r + 8 < rows && kx < k_end) {
                es_cp_async_ca_16(dst_x1, x_ptr1 + k_base);
            } else {
                *reinterpret_cast<uint4*>(dst_x1) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const int num_iters = (k_end > k_start) ? ((k_end - k_start + kBk - 1) >> 7) : 0;
    if (num_iters > 0) {
        load_w_stage(0, k_start);
    }
    es_internal::es_pdl_wait();

    float acc[kRowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        acc[rt][0] = 0.0f;
        acc[rt][1] = 0.0f;
        acc[rt][2] = 0.0f;
        acc[rt][3] = 0.0f;
    }

    if (num_iters > 0) {
        load_x_stage(0, k_start);
        es_cp_async_commit_group();
        if (num_iters > 1) {
            load_w_stage(1, k_start + kBk);
            load_x_stage(1, k_start + kBk);
            es_cp_async_commit_group();
        }

        const int k_sub = warp << 5;
        const int w_ld_row = lane & 15;
        const int w_ld_col = k_sub + ((lane >> 4) << 3);
        const int x_ld_row = lane & 7;
        const int x_ld_col = k_sub + (((lane >> 3) & 1) << 3);

        int cur = 0;
        int pf = 2;
        for (int it = 0; it < num_iters; ++it) {
            if (it + 1 < num_iters) {
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks << 4;
                uint32_t a0, a1, a2, a3;
                es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.w[cur][w_ld_row][w_ld_col + k_off]);

                #pragma unroll
                for (int rt = 0; rt < kRowTiles; ++rt) {
                    uint32_t b0, b1;
                    es_ldmatrix_x2(b0, b1, &smem.pipe.x[cur][rt * 8 + x_ld_row][x_ld_col + k_off]);
                    es_mma_m16n8k16_bf16_f32(
                        acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3],
                        a0, a1, a2, a3, b0, b1,
                        acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3]);
                }
            }

            if (it + 2 < num_iters) {
                const int pf_k = k_start + (it + 2) * kBk;
                load_w_stage(pf, pf_k);
                load_x_stage(pf, pf_k);
                es_cp_async_commit_group();
            }
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        const int r0 = rt * 8 + tid_in_group * 2;
        const int r1 = r0 + 1;
        smem.out[warp][r0][group_id]     = acc[rt][0];
        smem.out[warp][r1][group_id]     = acc[rt][1];
        smem.out[warp][r0][group_id + 8] = acc[rt][2];
        smem.out[warp][r1][group_id + 8] = acc[rt][3];
    }
    __syncthreads();

    const int32_t total_n = q_dim + 2 * kv_dim;
    const int col_g = tile_idx << 4;
    #pragma unroll
    for (int idx = tid; idx < TM * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (r < rows) {
            const float sum = smem.out[0][r][c] + smem.out[1][r][c] +
                              smem.out[2][r][c] + smem.out[3][r][c];
            if constexpr (SPLIT_K == 1) {
                y[(size_t)r * (size_t)n_local + (size_t)(n_base + c)] = __float2bfloat16_rn(sum);
            } else {
                partials[((size_t)sk * (size_t)rows + (size_t)r) * (size_t)total_n + (size_t)(col_g + c)] = sum;
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int SPLIT_K>
__global__ __launch_bounds__(256)
void gemv_dense_bf16_qkv_splitk_finalize_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    int32_t rows,
    int32_t q_dim,
    int32_t kv_dim)
{
    es_internal::es_pdl_wait();
    const int32_t total_n = q_dim + 2 * kv_dim;
    const int32_t total_elems = rows * total_n;
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < total_elems) {
        float sum = 0.0f;
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            sum += partials[(size_t)sk * (size_t)total_elems + (size_t)idx];
        }
        const int r = idx / total_n;
        const int col = idx - r * total_n;
        if (col < q_dim) {
            out_q[(size_t)r * (size_t)q_dim + (size_t)col] = __float2bfloat16_rn(sum);
        } else if (col < q_dim + kv_dim) {
            out_k[(size_t)r * (size_t)kv_dim + (size_t)(col - q_dim)] = __float2bfloat16_rn(sum);
        } else {
            out_v[(size_t)r * (size_t)kv_dim + (size_t)(col - q_dim - kv_dim)] = __float2bfloat16_rn(sum);
        }
    }
    es_internal::es_pdl_trigger();
}

template <int TM, int SPLIT_K>
static cudaError_t launch_gemv_dense_bf16_qkv_mr_impl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* wq,
    const __nv_bfloat16* wk,
    const __nv_bfloat16* wv,
    __nv_bfloat16* out_q,
    __nv_bfloat16* out_k,
    __nv_bfloat16* out_v,
    float* partials,
    int32_t rows,
    int32_t k_dim,
    int32_t q_dim,
    int32_t kv_dim,
    cudaStream_t stream)
{
    const int32_t total_n = q_dim + 2 * kv_dim;
    const dim3 grid((unsigned)(total_n >> 4), (unsigned)SPLIT_K, 1);
    const dim3 block(128, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_qkv_mr_kernel<TM, SPLIT_K>,
        grid, block, 0, stream,
        x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim);
    if constexpr (SPLIT_K == 1) {
        return err;
    } else {
        if (err != cudaSuccess) return err;
        const int32_t total_elems = rows * total_n;
        const dim3 fgrid((unsigned)((total_elems + 255) / 256), 1, 1);
        return es_internal::launch_kernel_pdl(
            gemv_dense_bf16_qkv_splitk_finalize_kernel<SPLIT_K>,
            fgrid, dim3(256, 1, 1), 0, stream,
            partials, out_q, out_k, out_v, rows, q_dim, kv_dim);
    }
}

static cudaError_t launch_gemv_dense_bf16_qkv_mr(
    const __nv_bfloat16* x,
    const __nv_bfloat16* wq,
    const __nv_bfloat16* wk,
    const __nv_bfloat16* wv,
    __nv_bfloat16* out_q,
    __nv_bfloat16* out_k,
    __nv_bfloat16* out_v,
    float* partials,
    int32_t rows,
    int32_t k_dim,
    int32_t q_dim,
    int32_t kv_dim,
    int split_k,
    cudaStream_t stream)
{
    if (rows <= 8) {
        switch (split_k) {
            case 8: return launch_gemv_dense_bf16_qkv_mr_impl<8, 8>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
            case 4: return launch_gemv_dense_bf16_qkv_mr_impl<8, 4>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
            case 2: return launch_gemv_dense_bf16_qkv_mr_impl<8, 2>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
            default: return launch_gemv_dense_bf16_qkv_mr_impl<8, 1>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
        }
    }
    switch (split_k) {
        case 8: return launch_gemv_dense_bf16_qkv_mr_impl<16, 8>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
        case 4: return launch_gemv_dense_bf16_qkv_mr_impl<16, 4>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
        case 2: return launch_gemv_dense_bf16_qkv_mr_impl<16, 2>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
        default: return launch_gemv_dense_bf16_qkv_mr_impl<16, 1>(x, wq, wk, wv, out_q, out_k, out_v, partials, rows, k_dim, q_dim, kv_dim, stream);
    }
}

// Multi-row fused gate_proj + up_proj + silu(gate)*up BF16 SWAP_AB TensorCore GEMM.
// Loads x once per CTA into smem (3-stage cp.async, kBk=128) with PDL weight prefetch,
// accumulates gate & up in registers, applies SwiGLU in FP32, and writes BF16 directly.
template <int TM, int SPLIT_K>
__global__ __launch_bounds__(128)
void gemv_dense_bf16_gate_up_swiglu_mr_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ partials,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim)
{
    constexpr int kBk = 128;
    constexpr int kStages = 3;
    constexpr int kSmemStride = 136;  // 128 + 8 bf16 padding (272 B)
    constexpr int kRowTiles = TM / 8;

    union SharedTile {
        struct {
            alignas(16) uint16_t wg[kStages][16][kSmemStride];
            alignas(16) uint16_t wu[kStages][16][kSmemStride];
            alignas(16) uint16_t x[kStages][TM][kSmemStride];
        } pipe;
        struct {
            alignas(16) float g[4][TM][16];
            alignas(16) float u[4][TM][16];
        } out;
    };
    __shared__ SharedTile smem;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = (int)blockIdx.x << 4;
    const int sk = (int)blockIdx.y;

    const int k_tiles = (k_dim + kBk - 1) >> 7;
    const int t_per_sk = (k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * t_per_sk) << 7;
    int k_end = ((sk + 1) * t_per_sk) << 7;
    if (k_end > k_dim) k_end = k_dim;

    const int load_r = tid >> 4;
    const int load_c = (tid & 15) << 3;
    const size_t w_row0_off = (size_t)(n_base + load_r) * (size_t)k_dim + (size_t)load_c;
    const size_t w_row1_off = w_row0_off + (size_t)8 * (size_t)k_dim;
    const __nv_bfloat16* wg_ptr0 = wg + w_row0_off;
    const __nv_bfloat16* wg_ptr1 = wg + w_row1_off;
    const __nv_bfloat16* wu_ptr0 = wu + w_row0_off;
    const __nv_bfloat16* wu_ptr1 = wu + w_row1_off;
    const __nv_bfloat16* x_ptr0 = x + (size_t)load_r * (size_t)k_dim + (size_t)load_c;
    const __nv_bfloat16* x_ptr1 = x_ptr0 + (size_t)8 * (size_t)k_dim;

    auto load_w_stage = [&](int stage, int k_base) {
        const int kw = k_base + load_c;
        uint16_t* dst_wg0 = &smem.pipe.wg[stage][load_r][load_c];
        uint16_t* dst_wg1 = &smem.pipe.wg[stage][load_r + 8][load_c];
        uint16_t* dst_wu0 = &smem.pipe.wu[stage][load_r][load_c];
        uint16_t* dst_wu1 = &smem.pipe.wu[stage][load_r + 8][load_c];
        if (kw < k_end) {
            es_cp_async_cg_16(dst_wg0, wg_ptr0 + k_base);
            es_cp_async_cg_16(dst_wg1, wg_ptr1 + k_base);
            es_cp_async_cg_16(dst_wu0, wu_ptr0 + k_base);
            es_cp_async_cg_16(dst_wu1, wu_ptr1 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_wg0) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_wg1) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_wu0) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_wu1) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_x_stage = [&](int stage, int k_base) {
        const int kx = k_base + load_c;
        uint16_t* dst_x0 = &smem.pipe.x[stage][load_r][load_c];
        if (load_r < rows && kx < k_end) {
            es_cp_async_ca_16(dst_x0, x_ptr0 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_x0) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (TM == 16) {
            uint16_t* dst_x1 = &smem.pipe.x[stage][load_r + 8][load_c];
            if (load_r + 8 < rows && kx < k_end) {
                es_cp_async_ca_16(dst_x1, x_ptr1 + k_base);
            } else {
                *reinterpret_cast<uint4*>(dst_x1) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const int num_iters = (k_end > k_start) ? ((k_end - k_start + kBk - 1) >> 7) : 0;
    if (num_iters > 0) {
        load_w_stage(0, k_start);
    }
    es_internal::es_pdl_wait();

    float acc_g[kRowTiles][4];
    float acc_u[kRowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        acc_g[rt][0] = 0.0f;
        acc_g[rt][1] = 0.0f;
        acc_g[rt][2] = 0.0f;
        acc_g[rt][3] = 0.0f;
        acc_u[rt][0] = 0.0f;
        acc_u[rt][1] = 0.0f;
        acc_u[rt][2] = 0.0f;
        acc_u[rt][3] = 0.0f;
    }

    if (num_iters > 0) {
        load_x_stage(0, k_start);
        es_cp_async_commit_group();
        if (num_iters > 1) {
            load_w_stage(1, k_start + kBk);
            load_x_stage(1, k_start + kBk);
            es_cp_async_commit_group();
        }

        const int k_sub = warp << 5;
        const int w_ld_row = lane & 15;
        const int w_ld_col = k_sub + ((lane >> 4) << 3);
        const int x_ld_row = lane & 7;
        const int x_ld_col = k_sub + (((lane >> 3) & 1) << 3);

        int cur = 0;
        int pf = 2;
        for (int it = 0; it < num_iters; ++it) {
            if (it + 1 < num_iters) {
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks << 4;
                uint32_t b0[kRowTiles], b1[kRowTiles];
                #pragma unroll
                for (int rt = 0; rt < kRowTiles; ++rt) {
                    es_ldmatrix_x2(b0[rt], b1[rt], &smem.pipe.x[cur][rt * 8 + x_ld_row][x_ld_col + k_off]);
                }

                uint32_t a0, a1, a2, a3;
                es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.wg[cur][w_ld_row][w_ld_col + k_off]);
                #pragma unroll
                for (int rt = 0; rt < kRowTiles; ++rt) {
                    es_mma_m16n8k16_bf16_f32(
                        acc_g[rt][0], acc_g[rt][1], acc_g[rt][2], acc_g[rt][3],
                        a0, a1, a2, a3, b0[rt], b1[rt],
                        acc_g[rt][0], acc_g[rt][1], acc_g[rt][2], acc_g[rt][3]);
                }

                es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.wu[cur][w_ld_row][w_ld_col + k_off]);
                #pragma unroll
                for (int rt = 0; rt < kRowTiles; ++rt) {
                    es_mma_m16n8k16_bf16_f32(
                        acc_u[rt][0], acc_u[rt][1], acc_u[rt][2], acc_u[rt][3],
                        a0, a1, a2, a3, b0[rt], b1[rt],
                        acc_u[rt][0], acc_u[rt][1], acc_u[rt][2], acc_u[rt][3]);
                }
            }

            if (it + 2 < num_iters) {
                const int pf_k = k_start + (it + 2) * kBk;
                load_w_stage(pf, pf_k);
                load_x_stage(pf, pf_k);
                es_cp_async_commit_group();
            }
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        const int r0 = rt * 8 + tid_in_group * 2;
        const int r1 = r0 + 1;
        smem.out.g[warp][r0][group_id]     = acc_g[rt][0];
        smem.out.g[warp][r1][group_id]     = acc_g[rt][1];
        smem.out.g[warp][r0][group_id + 8] = acc_g[rt][2];
        smem.out.g[warp][r1][group_id + 8] = acc_g[rt][3];
        smem.out.u[warp][r0][group_id]     = acc_u[rt][0];
        smem.out.u[warp][r1][group_id]     = acc_u[rt][1];
        smem.out.u[warp][r0][group_id + 8] = acc_u[rt][2];
        smem.out.u[warp][r1][group_id + 8] = acc_u[rt][3];
    }
    __syncthreads();

    const size_t total_elems = (size_t)rows * (size_t)inter_dim;
    #pragma unroll
    for (int idx = tid; idx < TM * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (r < rows) {
            const float g = smem.out.g[0][r][c] + smem.out.g[1][r][c] +
                            smem.out.g[2][r][c] + smem.out.g[3][r][c];
            const float u = smem.out.u[0][r][c] + smem.out.u[1][r][c] +
                            smem.out.u[2][r][c] + smem.out.u[3][r][c];
            const size_t elem_idx = (size_t)r * (size_t)inter_dim + (size_t)(n_base + c);
            if constexpr (SPLIT_K == 1) {
                const float y = (g / (1.0f + __expf(-g))) * u;
                out_bf16[elem_idx] = __float2bfloat16_rn(y);
            } else {
                partials[(size_t)sk * total_elems + elem_idx] = g;
                partials[((size_t)SPLIT_K + (size_t)sk) * total_elems + elem_idx] = u;
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int SPLIT_K>
__global__ __launch_bounds__(256)
void gemv_dense_bf16_gate_up_swiglu_splitk_finalize_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t total_elems)
{
    es_internal::es_pdl_wait();
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < total_elems) {
        float g = 0.0f;
        float u = 0.0f;
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            g += partials[(size_t)sk * (size_t)total_elems + (size_t)idx];
            u += partials[((size_t)SPLIT_K + (size_t)sk) * (size_t)total_elems + (size_t)idx];
        }
        const float y = (g / (1.0f + __expf(-g))) * u;
        out_bf16[idx] = __float2bfloat16_rn(y);
    }
    es_internal::es_pdl_trigger();
}

template <int TM, int SPLIT_K>
static cudaError_t launch_gemv_dense_bf16_gate_up_swiglu_mr_impl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* wg,
    const __nv_bfloat16* wu,
    __nv_bfloat16* out_bf16,
    float* partials,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    cudaStream_t stream)
{
    const dim3 grid((unsigned)(inter_dim >> 4), (unsigned)SPLIT_K, 1);
    const dim3 block(128, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_gate_up_swiglu_mr_kernel<TM, SPLIT_K>,
        grid, block, 0, stream,
        x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim);
    if constexpr (SPLIT_K == 1) {
        return err;
    } else {
        if (err != cudaSuccess) return err;
        const int32_t total_elems = rows * inter_dim;
        const dim3 fgrid((unsigned)((total_elems + 255) / 256), 1, 1);
        return es_internal::launch_kernel_pdl(
            gemv_dense_bf16_gate_up_swiglu_splitk_finalize_kernel<SPLIT_K>,
            fgrid, dim3(256, 1, 1), 0, stream,
            partials, out_bf16, total_elems);
    }
}

static cudaError_t launch_gemv_dense_bf16_gate_up_swiglu_mr(
    const __nv_bfloat16* x,
    const __nv_bfloat16* wg,
    const __nv_bfloat16* wu,
    __nv_bfloat16* out_bf16,
    float* partials,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    int split_k,
    cudaStream_t stream)
{
    if (rows <= 8) {
        switch (split_k) {
            case 8: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<8, 8>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
            case 4: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<8, 4>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
            case 2: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<8, 2>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
            default: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<8, 1>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
        }
    }
    switch (split_k) {
        case 8: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<16, 8>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
        case 4: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<16, 4>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
        case 2: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<16, 2>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
        default: return launch_gemv_dense_bf16_gate_up_swiglu_mr_impl<16, 1>(x, wg, wu, out_bf16, partials, rows, k_dim, inter_dim, stream);
    }
}

__global__ __launch_bounds__(256)
void gemv_dense_bf16_gate_up_swiglu_fallback_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim)
{
    es_internal::es_pdl_wait();
    const int col = (int)blockIdx.x * 8 + (int)threadIdx.y;
    const int row = (int)blockIdx.y;
    if (col < inter_dim && row < rows) {
        const __nv_bfloat16* xr = x + (size_t)row * (size_t)k_dim;
        const __nv_bfloat16* wgr = wg + (size_t)col * (size_t)k_dim;
        const __nv_bfloat16* wur = wu + (size_t)col * (size_t)k_dim;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        if ((((uintptr_t)xr | (uintptr_t)wgr | (uintptr_t)wur) & 15) == 0 && (k_dim & 7) == 0) {
            const int4* x4 = reinterpret_cast<const int4*>(xr);
            const int4* wg4 = reinterpret_cast<const int4*>(wgr);
            const int4* wu4 = reinterpret_cast<const int4*>(wur);
            const int k8 = k_dim >> 3;
            for (int i = (int)threadIdx.x; i < k8; i += 32) {
                const int4 xv = x4[i];
                const int4 wgv = __ldcs(wg4 + i);
                const int4 wuv = __ldcs(wu4 + i);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wgp = reinterpret_cast<const __nv_bfloat162*>(&wgv);
                const __nv_bfloat162* wup = reinterpret_cast<const __nv_bfloat162*>(&wuv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(xp[j]);
                    const float2 wgf = __bfloat1622float2(wgp[j]);
                    const float2 wuf = __bfloat1622float2(wup[j]);
                    acc_g = fmaf(xf.x, wgf.x, acc_g);
                    acc_g = fmaf(xf.y, wgf.y, acc_g);
                    acc_u = fmaf(xf.x, wuf.x, acc_u);
                    acc_u = fmaf(xf.y, wuf.y, acc_u);
                }
            }
        } else {
            for (int k = (int)threadIdx.x; k < k_dim; k += 32) {
                const float xv = __bfloat162float(xr[k]);
                acc_g = fmaf(xv, __bfloat162float(wgr[k]), acc_g);
                acc_u = fmaf(xv, __bfloat162float(wur[k]), acc_u);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
            acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
        }
        if (threadIdx.x == 0) {
            const float y = (acc_g / (1.0f + __expf(-acc_g))) * acc_u;
            out_bf16[(size_t)row * (size_t)inter_dim + (size_t)col] = __float2bfloat16_rn(y);
        }
    }
    es_internal::es_pdl_trigger();
}



struct Bf16BatchedKvArgs {
    const __nv_bfloat16* k_w[kBf16BatchedKvMaxLayers];
    const __nv_bfloat16* v_w[kBf16BatchedKvMaxLayers];
    __nv_bfloat16* k_out[kBf16BatchedKvMaxLayers];
    __nv_bfloat16* v_out[kBf16BatchedKvMaxLayers];
};

// Multi-layer batched BF16 SWAP_AB TensorCore GEMM for context K+V projections.
// Computes 2 * n_layers matrices (K and V per layer) of shape [rows, kv_dim] from
// a single shared activation x [rows, k_dim] in one launch with split_k = 1.
template <int TM>
__global__ __launch_bounds__(128)
void gemv_dense_bf16_batched_kv_mr_kernel(
    const __nv_bfloat16* __restrict__ x,
    Bf16BatchedKvArgs args,
    int32_t rows,
    int32_t k_dim,
    int32_t kv_dim)
{
    constexpr int kBk = 128;
    constexpr int kStages = 3;
    constexpr int kSmemStride = 136;  // 128 + 8 bf16 padding (272 B)
    constexpr int kRowTiles = TM / 8;

    union SharedTile {
        struct {
            alignas(16) uint16_t w[kStages][16][kSmemStride];
            alignas(16) uint16_t x[kStages][TM][kSmemStride];
        } pipe;
        alignas(16) float out[4][TM][16];
    };
    __shared__ SharedTile smem;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_per_mat = kv_dim >> 4;
    const int tile_idx = (int)blockIdx.x;
    const int mat_idx = tile_idx / tiles_per_mat;
    const int local_tile = tile_idx - mat_idx * tiles_per_mat;
    const int layer_idx = mat_idx >> 1;
    const int is_v = mat_idx & 1;
    const int n_base = local_tile << 4;

    const __nv_bfloat16* w = is_v ? args.v_w[layer_idx] : args.k_w[layer_idx];
    __nv_bfloat16* y = is_v ? args.v_out[layer_idx] : args.k_out[layer_idx];

    const int load_r = tid >> 4;
    const int load_c = (tid & 15) << 3;
    const __nv_bfloat16* w_ptr0 = w + (size_t)(n_base + load_r) * (size_t)k_dim + (size_t)load_c;
    const __nv_bfloat16* w_ptr1 = w_ptr0 + (size_t)8 * (size_t)k_dim;
    const __nv_bfloat16* x_ptr0 = x + (size_t)load_r * (size_t)k_dim + (size_t)load_c;
    const __nv_bfloat16* x_ptr1 = x_ptr0 + (size_t)8 * (size_t)k_dim;

    auto load_w_stage = [&](int stage, int k_base) {
        const int kw = k_base + load_c;
        uint16_t* dst_w0 = &smem.pipe.w[stage][load_r][load_c];
        uint16_t* dst_w1 = &smem.pipe.w[stage][load_r + 8][load_c];
        if (kw < k_dim) {
            es_cp_async_cg_16(dst_w0, w_ptr0 + k_base);
            es_cp_async_cg_16(dst_w1, w_ptr1 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_w0) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_w1) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_x_stage = [&](int stage, int k_base) {
        const int kx = k_base + load_c;
        uint16_t* dst_x0 = &smem.pipe.x[stage][load_r][load_c];
        if (load_r < rows && kx < k_dim) {
            es_cp_async_ca_16(dst_x0, x_ptr0 + k_base);
        } else {
            *reinterpret_cast<uint4*>(dst_x0) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (TM == 16) {
            uint16_t* dst_x1 = &smem.pipe.x[stage][load_r + 8][load_c];
            if (load_r + 8 < rows && kx < k_dim) {
                es_cp_async_ca_16(dst_x1, x_ptr1 + k_base);
            } else {
                *reinterpret_cast<uint4*>(dst_x1) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const int num_iters = (k_dim + kBk - 1) >> 7;
    if (num_iters > 0) {
        load_w_stage(0, 0);
    }
    es_internal::es_pdl_wait();

    float acc[kRowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        acc[rt][0] = 0.0f;
        acc[rt][1] = 0.0f;
        acc[rt][2] = 0.0f;
        acc[rt][3] = 0.0f;
    }

    if (num_iters > 0) {
        load_x_stage(0, 0);
        es_cp_async_commit_group();
        if (num_iters > 1) {
            load_w_stage(1, kBk);
            load_x_stage(1, kBk);
            es_cp_async_commit_group();
        }

        const int k_sub = warp << 5;
        const int w_ld_row = lane & 15;
        const int w_ld_col = k_sub + ((lane >> 4) << 3);
        const int x_ld_row = lane & 7;
        const int x_ld_col = k_sub + (((lane >> 3) & 1) << 3);

        int cur = 0;
        int pf = 2;
        for (int it = 0; it < num_iters; ++it) {
            if (it + 1 < num_iters) {
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks << 4;
                uint32_t a0, a1, a2, a3;
                es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.w[cur][w_ld_row][w_ld_col + k_off]);

                #pragma unroll
                for (int rt = 0; rt < kRowTiles; ++rt) {
                    uint32_t b0, b1;
                    es_ldmatrix_x2(b0, b1, &smem.pipe.x[cur][rt * 8 + x_ld_row][x_ld_col + k_off]);
                    es_mma_m16n8k16_bf16_f32(
                        acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3],
                        a0, a1, a2, a3, b0, b1,
                        acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3]);
                }
            }

            if (it + 2 < num_iters) {
                const int pf_k = (it + 2) * kBk;
                load_w_stage(pf, pf_k);
                load_x_stage(pf, pf_k);
                es_cp_async_commit_group();
            }
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        const int r0 = rt * 8 + tid_in_group * 2;
        const int r1 = r0 + 1;
        smem.out[warp][r0][group_id]     = acc[rt][0];
        smem.out[warp][r1][group_id]     = acc[rt][1];
        smem.out[warp][r0][group_id + 8] = acc[rt][2];
        smem.out[warp][r1][group_id + 8] = acc[rt][3];
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < TM * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (r < rows) {
            const float sum = smem.out[0][r][c] + smem.out[1][r][c] +
                              smem.out[2][r][c] + smem.out[3][r][c];
            y[(size_t)r * (size_t)kv_dim + (size_t)(n_base + c)] = __float2bfloat16_rn(sum);
        }
    }
    es_internal::es_pdl_trigger();
}


}  // namespace

namespace gemv_dense_internal {

cudaError_t launch_bf16_mr_dispatch(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    float* d_sk_buf, uint32_t* d_sk_tickets,
    int rows, int k_dim, int n_dim, int split_k, cudaStream_t stream)
{
    return launch_gemv_dense_bf16_mr(x, w, y, d_sk_buf, d_sk_tickets, rows, k_dim, n_dim, split_k, stream);
}

}  // namespace gemv_dense_internal

extern "C" {

es_status_t es_gemv_dense_bf16_qkv(
    const void* x,
    const void* wq,
    const void* wk,
    const void* wv,
    void* out_q,
    void* out_k,
    void* out_v,
    int32_t rows,
    int32_t k_dim,
    int32_t q_dim,
    int32_t kv_dim,
    es_stream_t stream)
{
    if (!x || !wq || !wk || !wv || !out_q || !out_k || !out_v ||
        k_dim <= 0 || q_dim <= 0 || kv_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (rows >= 2 && rows <= 16 &&
        (k_dim & 15) == 0 && (q_dim & 15) == 0 && (kv_dim & 15) == 0 &&
        (((uintptr_t)x | (uintptr_t)wq | (uintptr_t)wk | (uintptr_t)wv) & 15) == 0) {
        const int32_t total_n = q_dim + 2 * kv_dim;
        float* d_sk_buf = nullptr;
        const int split_k = choose_bf16_mr_split_k_ext(
            total_n >> 4, rows, k_dim, (size_t)rows * (size_t)total_n, &d_sk_buf);
        cudaError_t err = launch_gemv_dense_bf16_qkv_mr(
            (const __nv_bfloat16*)x,
            (const __nv_bfloat16*)wq, (const __nv_bfloat16*)wk, (const __nv_bfloat16*)wv,
            (__nv_bfloat16*)out_q, (__nv_bfloat16*)out_k, (__nv_bfloat16*)out_v,
            d_sk_buf, rows, k_dim, q_dim, kv_dim, split_k, cu_stream);
        if (err == cudaSuccess) return ES_OK;
        fprintf(stderr, "[es_gemv_dense_bf16_qkv] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }

    es_status_t st = es_gemv_dense(x, wq, out_q, rows, k_dim, q_dim, 1, stream);
    if (st != ES_OK) return st;
    st = es_gemv_dense(x, wk, out_k, rows, k_dim, kv_dim, 1, stream);
    if (st != ES_OK) return st;
    return es_gemv_dense(x, wv, out_v, rows, k_dim, kv_dim, 1, stream);
}

es_status_t es_gemv_dense_bf16_batched_kv_proj(
    const void* x,
    const void* const* k_ws,
    const void* const* v_ws,
    void* const* k_outs,
    void* const* v_outs,
    int32_t n_layers,
    int32_t rows,
    int32_t k_dim,
    int32_t kv_dim,
    es_stream_t stream)
{
    if (!x || !k_ws || !v_ws || !k_outs || !v_outs ||
        n_layers <= 0 || k_dim <= 0 || kv_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    bool aligned = (((uintptr_t)x) & 15) == 0;
    for (int32_t li = 0; li < n_layers; ++li) {
        if (!k_ws[li] || !v_ws[li] || !k_outs[li] || !v_outs[li]) {
            return ES_ERR_INVALID_ARG;
        }
        if ((((uintptr_t)k_ws[li] | (uintptr_t)v_ws[li]) & 15) != 0) {
            aligned = false;
        }
    }

    if (n_layers <= kBf16BatchedKvMaxLayers &&
        rows >= 1 && rows <= 16 &&
        (k_dim & 15) == 0 && (kv_dim & 15) == 0 && aligned) {
        Bf16BatchedKvArgs args{};
        for (int32_t li = 0; li < n_layers; ++li) {
            args.k_w[li] = (const __nv_bfloat16*)k_ws[li];
            args.v_w[li] = (const __nv_bfloat16*)v_ws[li];
            args.k_out[li] = (__nv_bfloat16*)k_outs[li];
            args.v_out[li] = (__nv_bfloat16*)v_outs[li];
        }
        const dim3 grid((uint32_t)((n_layers * 2 * kv_dim) >> 4), 1, 1);
        const dim3 block(128, 1, 1);
        cudaError_t err = cudaSuccess;
        if (rows <= 8) {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_bf16_batched_kv_mr_kernel<8>,
                grid, block, 0, (cudaStream_t)stream,
                (const __nv_bfloat16*)x, args, rows, k_dim, kv_dim);
        } else {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_bf16_batched_kv_mr_kernel<16>,
                grid, block, 0, (cudaStream_t)stream,
                (const __nv_bfloat16*)x, args, rows, k_dim, kv_dim);
        }
        if (err == cudaSuccess) return ES_OK;
        fprintf(stderr, "[es_gemv_dense_bf16_batched_kv_proj] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }

    for (int32_t li = 0; li < n_layers; ++li) {
        es_status_t st = es_gemv_dense(x, k_ws[li], k_outs[li], rows, k_dim, kv_dim, 1, stream);
        if (st != ES_OK) return st;
        st = es_gemv_dense(x, v_ws[li], v_outs[li], rows, k_dim, kv_dim, 1, stream);
        if (st != ES_OK) return st;
    }
    return ES_OK;
}

es_status_t es_gemv_dense_bf16_gate_up_swiglu(
    const void* x,
    const void* wg,
    const void* wu,
    void* out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    es_stream_t stream)
{
    if (!x || !wg || !wu || !out_bf16 || k_dim <= 0 || inter_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    if (rows > 16) return ES_ERR_UNSUPPORTED;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (rows >= 2 && rows <= 16 &&
        (k_dim & 15) == 0 && (inter_dim & 15) == 0 &&
        (((uintptr_t)x | (uintptr_t)wg | (uintptr_t)wu) & 15) == 0) {
        float* d_sk_buf = nullptr;
        const int split_k = choose_bf16_mr_split_k_ext(
            inter_dim >> 4, rows, k_dim, 2ULL * (size_t)rows * (size_t)inter_dim, &d_sk_buf);
        cudaError_t err = launch_gemv_dense_bf16_gate_up_swiglu_mr(
            (const __nv_bfloat16*)x,
            (const __nv_bfloat16*)wg, (const __nv_bfloat16*)wu,
            (__nv_bfloat16*)out_bf16,
            d_sk_buf, rows, k_dim, inter_dim, split_k, cu_stream);
        if (err == cudaSuccess) return ES_OK;
        fprintf(stderr, "[es_gemv_dense_bf16_gate_up_swiglu] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }

    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((inter_dim + 7) / 8), (unsigned)rows, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_gate_up_swiglu_fallback_kernel,
        grid, block, 0, cu_stream,
        (const __nv_bfloat16*)x,
        (const __nv_bfloat16*)wg, (const __nv_bfloat16*)wu,
        (__nv_bfloat16*)out_bf16, rows, k_dim, inter_dim);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}


}  // extern "C"
