#include "gemv/gemv_common.cuh"
#include <cuda_bf16.h>
#include <stdio.h>

namespace {

constexpr size_t kBf16MrSplitKCap = 262144;  // 1 MiB static scratch (CUDA-graph safe)
__device__ float g_bf16_mr_splitk_buf[kBf16MrSplitKCap];

static float* get_bf16_mr_splitk_buf() {
    static std::atomic<float*> s_ptrs[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    float* p = s_ptrs[dev].load(std::memory_order_acquire);
    if (p != nullptr) return p;
    void* addr = nullptr;
    if (cudaGetSymbolAddress(&addr, g_bf16_mr_splitk_buf) != cudaSuccess || !addr) {
        return nullptr;
    }
    p = reinterpret_cast<float*>(addr);
    s_ptrs[dev].store(p, std::memory_order_release);
    return p;
}

static int get_device_sm_count() {
    static std::atomic<int> s_sms[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    int v = s_sms[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        sms = 128;
    }
    s_sms[dev].store(sms, std::memory_order_relaxed);
    return sms;
}

__device__ __forceinline__ void es_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void es_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Multi-row BF16 SWAP_AB TensorCore GEMM for rows in 2..16.
// Each CTA computes 16 output columns x TM rows (TM=8 or 16), reading each
// BF16 weight tile once across all rows with 2-stage cp.async pipelining.
template <int TM, int SPLIT_K>
__global__ __launch_bounds__(128)
void gemv_dense_bf16_mr_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ partials,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int kBk = 64;
    constexpr int kSmemStride = 72;  // 64 + 8 bf16 padding (144 B)
    constexpr int kRowTiles = TM / 8;

    union SharedTile {
        struct {
            alignas(16) uint16_t w[2][16][kSmemStride];
            alignas(16) uint16_t x[2][TM][kSmemStride];
        } pipe;
        alignas(16) float out[4][TM][16];
    };
    __shared__ SharedTile smem;

    es_internal::es_pdl_wait();

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = (int)blockIdx.x << 4;
    const int sk = (int)blockIdx.y;

    const int k_tiles64 = (k_dim + kBk - 1) >> 6;
    const int t_per_sk = (k_tiles64 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * t_per_sk) << 6;
    int k_end = ((sk + 1) * t_per_sk) << 6;
    if (k_end > k_dim) k_end = k_dim;

    auto load_stage = [&](int stage, int k_base) {
        const int w_r = tid >> 3;
        const int w_c = (tid & 7) << 3;
        const int kw = k_base + w_c;
        uint16_t* dst_w = &smem.pipe.w[stage][w_r][w_c];
        if (kw < k_end) {
            es_cp_async_cg_16(dst_w, w + (size_t)(n_base + w_r) * (size_t)k_dim + (size_t)kw);
        } else {
            *reinterpret_cast<uint4*>(dst_w) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < TM * 8) {
            const int x_r = tid >> 3;
            const int x_c = (tid & 7) << 3;
            const int kx = k_base + x_c;
            uint16_t* dst_x = &smem.pipe.x[stage][x_r][x_c];
            if (x_r < rows && kx < k_end) {
                es_cp_async_cg_16(dst_x, x + (size_t)x_r * (size_t)k_dim + (size_t)kx);
            } else {
                *reinterpret_cast<uint4*>(dst_x) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[kRowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        acc[rt][0] = 0.0f;
        acc[rt][1] = 0.0f;
        acc[rt][2] = 0.0f;
        acc[rt][3] = 0.0f;
    }

    const int num_iters = (k_end > k_start) ? ((k_end - k_start + kBk - 1) >> 6) : 0;
    if (num_iters > 0) {
        load_stage(0, k_start);
        es_cp_async_commit_group();

        const int k_sub = warp << 4;
        const int w_ld_row = lane & 15;
        const int w_ld_col = k_sub + ((lane >> 4) << 3);
        const int x_ld_row = lane & 7;
        const int x_ld_col = k_sub + (((lane >> 3) & 1) << 3);

        for (int it = 0; it < num_iters; ++it) {
            const int cur = it & 1;
            const int nxt = cur ^ 1;
            if (it + 1 < num_iters) {
                load_stage(nxt, k_start + (it + 1) * kBk);
                es_cp_async_commit_group();
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            uint32_t a0, a1, a2, a3;
            es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.w[cur][w_ld_row][w_ld_col]);

            #pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                uint32_t b0, b1;
                es_ldmatrix_x2(b0, b1, &smem.pipe.x[cur][rt * 8 + x_ld_row][x_ld_col]);
                es_mma_m16n8k16_bf16_f32(
                    acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3]);
            }
            __syncthreads();
        }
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

    es_internal::es_pdl_trigger();
}

template <int SPLIT_K>
__global__ __launch_bounds__(256)
void gemv_dense_bf16_mr_splitk_finalize_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ y,
    int32_t total_elems)
{
    es_internal::es_pdl_wait();
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx < total_elems) {
        float sum = 0.0f;
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            sum += partials[(size_t)sk * (size_t)total_elems + (size_t)idx];
        }
        y[idx] = __float2bfloat16_rn(sum);
    }
    es_internal::es_pdl_trigger();
}

template <int TM, int SPLIT_K>
static cudaError_t launch_gemv_dense_bf16_mr_impl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float* partials,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    cudaStream_t stream)
{
    const dim3 grid((unsigned)(n_dim >> 4), (unsigned)SPLIT_K, 1);
    const dim3 block(128, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_mr_kernel<TM, SPLIT_K>,
        grid, block, 0, stream,
        x, w, y, partials, rows, k_dim, n_dim);
    if constexpr (SPLIT_K == 1) {
        return err;
    } else {
        if (err != cudaSuccess) return err;
        const int32_t total_elems = rows * n_dim;
        const dim3 fgrid((unsigned)((total_elems + 255) / 256), 1, 1);
        return es_internal::launch_kernel_pdl(
            gemv_dense_bf16_mr_splitk_finalize_kernel<SPLIT_K>,
            fgrid, dim3(256, 1, 1), 0, stream,
            partials, y, total_elems);
    }
}

static cudaError_t launch_gemv_dense_bf16_mr(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float* partials,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int split_k,
    cudaStream_t stream)
{
    if (rows <= 8) {
        switch (split_k) {
            case 8: return launch_gemv_dense_bf16_mr_impl<8, 8>(x, w, y, partials, rows, k_dim, n_dim, stream);
            case 4: return launch_gemv_dense_bf16_mr_impl<8, 4>(x, w, y, partials, rows, k_dim, n_dim, stream);
            case 2: return launch_gemv_dense_bf16_mr_impl<8, 2>(x, w, y, partials, rows, k_dim, n_dim, stream);
            default: return launch_gemv_dense_bf16_mr_impl<8, 1>(x, w, y, partials, rows, k_dim, n_dim, stream);
        }
    }
    switch (split_k) {
        case 8: return launch_gemv_dense_bf16_mr_impl<16, 8>(x, w, y, partials, rows, k_dim, n_dim, stream);
        case 4: return launch_gemv_dense_bf16_mr_impl<16, 4>(x, w, y, partials, rows, k_dim, n_dim, stream);
        case 2: return launch_gemv_dense_bf16_mr_impl<16, 2>(x, w, y, partials, rows, k_dim, n_dim, stream);
        default: return launch_gemv_dense_bf16_mr_impl<16, 1>(x, w, y, partials, rows, k_dim, n_dim, stream);
    }
}

// Multi-row fused Q+K+V BF16 SWAP_AB TensorCore GEMM for rows in 2..16.
// Partitions q_dim + 2*kv_dim output N-tiles across gridDim.x into one launch.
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
    constexpr int kBk = 64;
    constexpr int kSmemStride = 72;  // 64 + 8 bf16 padding (144 B)
    constexpr int kRowTiles = TM / 8;

    union SharedTile {
        struct {
            alignas(16) uint16_t w[2][16][kSmemStride];
            alignas(16) uint16_t x[2][TM][kSmemStride];
        } pipe;
        alignas(16) float out[4][TM][16];
    };
    __shared__ SharedTile smem;

    es_internal::es_pdl_wait();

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

    const int k_tiles64 = (k_dim + kBk - 1) >> 6;
    const int t_per_sk = (k_tiles64 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * t_per_sk) << 6;
    int k_end = ((sk + 1) * t_per_sk) << 6;
    if (k_end > k_dim) k_end = k_dim;

    auto load_stage = [&](int stage, int k_base) {
        const int w_r = tid >> 3;
        const int w_c = (tid & 7) << 3;
        const int kw = k_base + w_c;
        uint16_t* dst_w = &smem.pipe.w[stage][w_r][w_c];
        if (kw < k_end) {
            es_cp_async_cg_16(dst_w, w + (size_t)(n_base + w_r) * (size_t)k_dim + (size_t)kw);
        } else {
            *reinterpret_cast<uint4*>(dst_w) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < TM * 8) {
            const int x_r = tid >> 3;
            const int x_c = (tid & 7) << 3;
            const int kx = k_base + x_c;
            uint16_t* dst_x = &smem.pipe.x[stage][x_r][x_c];
            if (x_r < rows && kx < k_end) {
                es_cp_async_cg_16(dst_x, x + (size_t)x_r * (size_t)k_dim + (size_t)kx);
            } else {
                *reinterpret_cast<uint4*>(dst_x) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[kRowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
        acc[rt][0] = 0.0f;
        acc[rt][1] = 0.0f;
        acc[rt][2] = 0.0f;
        acc[rt][3] = 0.0f;
    }

    const int num_iters = (k_end > k_start) ? ((k_end - k_start + kBk - 1) >> 6) : 0;
    if (num_iters > 0) {
        load_stage(0, k_start);
        es_cp_async_commit_group();

        const int k_sub = warp << 4;
        const int w_ld_row = lane & 15;
        const int w_ld_col = k_sub + ((lane >> 4) << 3);
        const int x_ld_row = lane & 7;
        const int x_ld_col = k_sub + (((lane >> 3) & 1) << 3);

        for (int it = 0; it < num_iters; ++it) {
            const int cur = it & 1;
            const int nxt = cur ^ 1;
            if (it + 1 < num_iters) {
                load_stage(nxt, k_start + (it + 1) * kBk);
                es_cp_async_commit_group();
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            uint32_t a0, a1, a2, a3;
            es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.w[cur][w_ld_row][w_ld_col]);

            #pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                uint32_t b0, b1;
                es_ldmatrix_x2(b0, b1, &smem.pipe.x[cur][rt * 8 + x_ld_row][x_ld_col]);
                es_mma_m16n8k16_bf16_f32(
                    acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3]);
            }
            __syncthreads();
        }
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
// Loads x once per CTA into smem (2-stage cp.async), accumulates gate & up in registers,
// applies SwiGLU in FP32, and writes BF16 directly.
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
    constexpr int kBk = 64;
    constexpr int kSmemStride = 72;  // 64 + 8 bf16 padding (144 B)
    constexpr int kRowTiles = TM / 8;

    union SharedTile {
        struct {
            alignas(16) uint16_t wg[2][16][kSmemStride];
            alignas(16) uint16_t wu[2][16][kSmemStride];
            alignas(16) uint16_t x[2][TM][kSmemStride];
        } pipe;
        struct {
            alignas(16) float g[4][TM][16];
            alignas(16) float u[4][TM][16];
        } out;
    };
    __shared__ SharedTile smem;

    es_internal::es_pdl_wait();

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = (int)blockIdx.x << 4;
    const int sk = (int)blockIdx.y;

    const int k_tiles64 = (k_dim + kBk - 1) >> 6;
    const int t_per_sk = (k_tiles64 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * t_per_sk) << 6;
    int k_end = ((sk + 1) * t_per_sk) << 6;
    if (k_end > k_dim) k_end = k_dim;

    auto load_stage = [&](int stage, int k_base) {
        const int w_r = tid >> 3;
        const int w_c = (tid & 7) << 3;
        const int kw = k_base + w_c;
        uint16_t* dst_wg = &smem.pipe.wg[stage][w_r][w_c];
        uint16_t* dst_wu = &smem.pipe.wu[stage][w_r][w_c];
        if (kw < k_end) {
            const size_t w_off = (size_t)(n_base + w_r) * (size_t)k_dim + (size_t)kw;
            es_cp_async_cg_16(dst_wg, wg + w_off);
            es_cp_async_cg_16(dst_wu, wu + w_off);
        } else {
            *reinterpret_cast<uint4*>(dst_wg) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_wu) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < TM * 8) {
            const int x_r = tid >> 3;
            const int x_c = (tid & 7) << 3;
            const int kx = k_base + x_c;
            uint16_t* dst_x = &smem.pipe.x[stage][x_r][x_c];
            if (x_r < rows && kx < k_end) {
                es_cp_async_cg_16(dst_x, x + (size_t)x_r * (size_t)k_dim + (size_t)kx);
            } else {
                *reinterpret_cast<uint4*>(dst_x) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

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

    const int num_iters = (k_end > k_start) ? ((k_end - k_start + kBk - 1) >> 6) : 0;
    if (num_iters > 0) {
        load_stage(0, k_start);
        es_cp_async_commit_group();

        const int k_sub = warp << 4;
        const int w_ld_row = lane & 15;
        const int w_ld_col = k_sub + ((lane >> 4) << 3);
        const int x_ld_row = lane & 7;
        const int x_ld_col = k_sub + (((lane >> 3) & 1) << 3);

        for (int it = 0; it < num_iters; ++it) {
            const int cur = it & 1;
            const int nxt = cur ^ 1;
            if (it + 1 < num_iters) {
                load_stage(nxt, k_start + (it + 1) * kBk);
                es_cp_async_commit_group();
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            uint32_t b0[kRowTiles], b1[kRowTiles];
            #pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                es_ldmatrix_x2(b0[rt], b1[rt], &smem.pipe.x[cur][rt * 8 + x_ld_row][x_ld_col]);
            }

            uint32_t a0, a1, a2, a3;
            es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.wg[cur][w_ld_row][w_ld_col]);
            #pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                es_mma_m16n8k16_bf16_f32(
                    acc_g[rt][0], acc_g[rt][1], acc_g[rt][2], acc_g[rt][3],
                    a0, a1, a2, a3, b0[rt], b1[rt],
                    acc_g[rt][0], acc_g[rt][1], acc_g[rt][2], acc_g[rt][3]);
            }

            es_ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.wu[cur][w_ld_row][w_ld_col]);
            #pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                es_mma_m16n8k16_bf16_f32(
                    acc_u[rt][0], acc_u[rt][1], acc_u[rt][2], acc_u[rt][3],
                    a0, a1, a2, a3, b0[rt], b1[rt],
                    acc_u[rt][0], acc_u[rt][1], acc_u[rt][2], acc_u[rt][3]);
            }
            __syncthreads();
        }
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

template <int SPLIT_K>
__global__ __launch_bounds__(128)
void gemv_dense_f16_splitk_kernel(
    const half* __restrict__ x, const half* __restrict__ w, float* __restrict__ partials,
    int k_dim, int n_dim)
{
    const int col = (int)blockIdx.x * 4 + (int)threadIdx.y;
    const int sk = (int)blockIdx.y;
    if (col >= n_dim) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int k_blocks8 = k_dim >> 3;
    const int b_per_sk = (k_blocks8 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * b_per_sk) << 3;
    int k_end = ((sk + 1) * b_per_sk) << 3;
    if (sk == SPLIT_K - 1 || k_end > k_dim) k_end = k_dim;

    const half* wr = w + (size_t)col * k_dim;
    float acc = 0.f;
    if ((k_dim & 7) == 0 && (((uintptr_t)x | (uintptr_t)wr) & 15) == 0) {
        for (int k = k_start + (int)threadIdx.x * 8; k < k_end; k += 32 * 8) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x + k);
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const half2* xp = reinterpret_cast<const half2*>(&xv);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __half22float2(xp[i]);
                const float2 wf = __half22float2(wp[i]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int k = k_start + (int)threadIdx.x; k < k_end; k += 32) {
            acc = fmaf(__half2float(x[k]), __half2float(wr[k]), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) partials[(size_t)sk * n_dim + col] = acc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int SPLIT_K>
__global__ __launch_bounds__(256)
void gemv_dense_f16_splitk_finalize_kernel(
    const float* __restrict__ partials, half* __restrict__ y, int n_dim)
{
    const int col = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (col >= n_dim) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    float sum = 0.f;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        sum += partials[(size_t)sk * n_dim + col];
    }
    y[col] = __float2half(sum);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ __launch_bounds__(128)
void gemv_dense_f16_dual_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w_a, half* __restrict__ y_a, int32_t n_a,
    const half* __restrict__ w_b, half* __restrict__ y_b, int32_t n_b,
    int32_t k_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    const int col_g = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const bool is_b = (col_g >= n_a);
    const int col = is_b ? (col_g - n_a) : col_g;
    const int n_cur = is_b ? n_b : n_a;
    if (col >= n_cur) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const half* xr = x + (size_t)row * k_dim;
    const half* wr = (is_b ? w_b : w_a) + (size_t)col * k_dim;
    float acc = 0.0f;
    if ((k_dim & 7) == 0 && (((uintptr_t)xr | (uintptr_t)wr) & 15) == 0) {
        for (int k = (int)threadIdx.x * 8; k < k_dim; k += 128 * 8) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const half2* xp = reinterpret_cast<const half2*>(&xv);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __half22float2(xp[i]);
                const float2 wf = __half22float2(wp[i]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int k = (int)threadIdx.x; k < k_dim; k += 128) {
            acc = fmaf(__half2float(xr[k]), __half2float(wr[k]), acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    __shared__ float sh_w[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sh_w[warp] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
        half* y = is_b ? y_b : y_a;
        y[(size_t)row * n_cur + col] = __float2half_rn(sum);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void gemv_dense_f16_kernel(
    const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ y,
    int k_dim, int n_dim)
{
    const int col = blockIdx.x * 8 + threadIdx.y;
    const int row = blockIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    if (col < n_dim) {
        const half* xr = x + (size_t)row * k_dim;
        const half* wr = w + (size_t)col * k_dim;
        float acc = 0.f;
        if ((k_dim & 7) == 0 && (((uintptr_t)xr | (uintptr_t)wr) & 15) == 0) {
            const int k_vec = k_dim & ~7;
            // 16 B-aligned lanes: k must stay ≡ 0 (mod 8 elems). Row strides are
            // 16 B multiples, so lane starts at threadIdx.x*8 with warp stride
            // 32*8; full coverage preserved, every uint4 load aligned. (boot #2
            // postmortem: k = threadIdx.x made 28/32 lanes misaligned -> 716.)
            for (int k = threadIdx.x * 8; k < k_vec; k += 32 * 8) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
                const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
                const half2* xp = reinterpret_cast<const half2*>(&xv);
                const half2* wp = reinterpret_cast<const half2*>(&wv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __half22float2(xp[i]);
                    const float2 wf = __half22float2(wp[i]);
                    acc = fmaf(xf.x, wf.x, acc);
                    acc = fmaf(xf.y, wf.y, acc);
                }
            }
        } else {
            for (int k = threadIdx.x; k < k_dim; k += 32) {
                acc = fmaf(__half2float(xr[k]), __half2float(wr[k]), acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) y[(size_t)row * n_dim + col] = __float2half(acc);
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void gemv_dense_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    const int col = blockIdx.x * 8 + threadIdx.y;
    const int row = blockIdx.y;
    if (col >= n_dim || row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * k_dim;
    const __nv_bfloat16* wr = w + (size_t)col * k_dim;
    float acc = 0.0f;
    if ((((uintptr_t)xr | (uintptr_t)wr) & 15) == 0 && (k_dim & 7) == 0) {
        const int4* x4 = reinterpret_cast<const int4*>(xr);
        const int4* w4 = reinterpret_cast<const int4*>(wr);
        const int k8 = k_dim >> 3;
        for (int i = threadIdx.x; i < k8; i += 32) {
            const int4 xv = x4[i];
            const int4 wv = __ldcs(w4 + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xp[j]);
                const float2 wf = __bfloat1622float2(wp[j]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int k = threadIdx.x; k < k_dim; k += 32) {
            acc = fmaf(__bfloat162float(xr[k]), __bfloat162float(wr[k]), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) y[(size_t)row * n_dim + col] = __float2bfloat16(acc);
}

}  // namespace

extern "C" {

es_status_t es_gemv_dense(
    const void* x, const void* w, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t dtype,
    es_stream_t stream)
{
    if (!x || !w || !y || k_dim <= 0 || n_dim <= 0) return ES_ERR_INVALID_ARG;
    if (dtype != 0 && dtype != 1) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (dtype == 1) {
        if (rows >= 2 && rows <= 16 &&
            (k_dim & 15) == 0 && (n_dim & 15) == 0 &&
            (((uintptr_t)x | (uintptr_t)w) & 15) == 0) {
            const int32_t n_tiles = n_dim >> 4;
            const int num_sms = get_device_sm_count();
            int split_k = 1;
            float* d_sk_buf = nullptr;
            if (n_tiles < num_sms && k_dim >= 128) {
                d_sk_buf = get_bf16_mr_splitk_buf();
                if (d_sk_buf != nullptr) {
                    const int want = (num_sms + n_tiles - 1) / n_tiles;
                    if (want >= 8 && k_dim >= 512) split_k = 8;
                    else if (want >= 4 && k_dim >= 256) split_k = 4;
                    else if (want >= 2 && k_dim >= 128) split_k = 2;
                    while (split_k > 1 &&
                           (size_t)split_k * (size_t)rows * (size_t)n_dim > kBf16MrSplitKCap) {
                        split_k >>= 1;
                    }
                }
            }
            cudaError_t err = launch_gemv_dense_bf16_mr(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y,
                d_sk_buf, rows, k_dim, n_dim, split_k, cu_stream);
            if (err == cudaSuccess) return ES_OK;
            fprintf(stderr, "[es_gemv_dense] bf16_mr launch failed: %s\n", cudaGetErrorString(err));
            return ES_ERR_CUDA;
        }
        if (rows >= 2) {
            cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(cu_stream);
            if (cublas_h) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                cublasStatus_t cst = cublasGemmEx(
                    cublas_h,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    n_dim, rows, k_dim,
                    &alpha,
                    w, CUDA_R_16BF, k_dim,
                    x, CUDA_R_16BF, k_dim,
                    &beta,
                    y, CUDA_R_16BF, n_dim,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cst == CUBLAS_STATUS_SUCCESS) return ES_OK;
            }
        }
        dim3 block(32, 8, 1);
        dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
        gemv_dense_bf16_kernel<<<grid, block, 0, cu_stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y,
            rows, k_dim, n_dim);
        cudaError_t err = cudaGetLastError();
        return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }
    if (rows >= 16) {
        cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(cu_stream);
        if (cublas_h) {
            // Row-major Y[rows, N] = X[rows, K] @ W[N, K]^T
            // <=> Col-major Y^T[N, rows] = (W^T[K, N])^T @ X^T[K, rows] (TN).
            const float alpha = 1.0f;
            const float beta = 0.0f;
            cublasStatus_t cst = cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                n_dim, rows, k_dim,
                &alpha,
                w, CUDA_R_16F, k_dim,
                x, CUDA_R_16F, k_dim,
                &beta,
                y, CUDA_R_16F, n_dim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cst == CUBLAS_STATUS_SUCCESS) {
                return ES_OK;
            }
        }
    }

    if (rows == 1 && n_dim <= (int32_t)es_internal::DENSE_SPLITK_MAX_N && k_dim >= 1024) {
        float* d_sk_buf = es_internal::get_dense_splitk_f32();
        if (d_sk_buf) {
            dim3 sk_block(32, 4, 1);
            dim3 sk_grid((unsigned)((n_dim + 3) / 4), (unsigned)es_internal::DENSE_SPLITK_K, 1);
            cudaError_t err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_splitk_kernel<es_internal::DENSE_SPLITK_K>,
                sk_grid, sk_block, 0, cu_stream,
                (const half*)x, (const half*)w, d_sk_buf, k_dim, n_dim);
            if (err != cudaSuccess) {
                fprintf(stderr, "[es_gemv_dense] splitk launch failed: %s\n", cudaGetErrorString(err));
                return ES_ERR_CUDA;
            }
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_splitk_finalize_kernel<es_internal::DENSE_SPLITK_K>,
                dim3(1, 1, 1), dim3(256, 1, 1), 0, cu_stream,
                d_sk_buf, (half*)y, n_dim);
            if (err != cudaSuccess) {
                fprintf(stderr, "[es_gemv_dense] splitk finalize failed: %s\n", cudaGetErrorString(err));
                return ES_ERR_CUDA;
            }
            return ES_OK;
        }
    }

    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
    const cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_f16_kernel, grid, block, 0, cu_stream,
        (const half*)x, (const half*)w, (half*)y, k_dim, n_dim);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gemv_dense] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_gemv_dense_dual(
    const void* x_f16,
    const void* w_a_f16, void* y_a_f16, int32_t n_a,
    const void* w_b_f16, void* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k, es_stream_t stream)
{
    if (!x_f16 || !w_a_f16 || !y_a_f16 || !w_b_f16 || !y_b_f16 ||
        k <= 0 || n_a <= 0 || n_b <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    if (rows >= 16) {
        es_status_t st = es_gemv_dense(x_f16, w_a_f16, y_a_f16, rows, k, n_a, 0, stream);
        if (st != ES_OK) return st;
        return es_gemv_dense(x_f16, w_b_f16, y_b_f16, rows, k, n_b, 0, stream);
    }

    dim3 grid((unsigned)(n_a + n_b), (unsigned)rows, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_f16_dual_kernel,
        grid, dim3(128, 1, 1), 0, (cudaStream_t)stream,
        (const half*)x_f16,
        (const half*)w_a_f16, (half*)y_a_f16, n_a,
        (const half*)w_b_f16, (half*)y_b_f16, n_b,
        k);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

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
        const int32_t n_tiles = total_n >> 4;
        const int num_sms = get_device_sm_count();
        int split_k = 1;
        float* d_sk_buf = nullptr;
        if (n_tiles < num_sms && k_dim >= 128) {
            d_sk_buf = get_bf16_mr_splitk_buf();
            if (d_sk_buf != nullptr) {
                const int want = (num_sms + n_tiles - 1) / n_tiles;
                if (want >= 8 && k_dim >= 512) split_k = 8;
                else if (want >= 4 && k_dim >= 256) split_k = 4;
                else if (want >= 2 && k_dim >= 128) split_k = 2;
                while (split_k > 1 &&
                       (size_t)split_k * (size_t)rows * (size_t)total_n > kBf16MrSplitKCap) {
                    split_k >>= 1;
                }
            }
        }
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

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (rows >= 2 && rows <= 16 &&
        (k_dim & 15) == 0 && (inter_dim & 15) == 0 &&
        (((uintptr_t)x | (uintptr_t)wg | (uintptr_t)wu) & 15) == 0) {
        const int32_t n_tiles = inter_dim >> 4;
        const int num_sms = get_device_sm_count();
        int split_k = 1;
        float* d_sk_buf = nullptr;
        if (n_tiles < num_sms && k_dim >= 128) {
            d_sk_buf = get_bf16_mr_splitk_buf();
            if (d_sk_buf != nullptr) {
                const int want = (num_sms + n_tiles - 1) / n_tiles;
                if (want >= 8 && k_dim >= 512) split_k = 8;
                else if (want >= 4 && k_dim >= 256) split_k = 4;
                else if (want >= 2 && k_dim >= 128) split_k = 2;
                while (split_k > 1 &&
                       2ULL * (size_t)split_k * (size_t)rows * (size_t)inter_dim > kBf16MrSplitKCap) {
                    split_k >>= 1;
                }
            }
        }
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
