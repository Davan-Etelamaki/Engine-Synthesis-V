#include <atomic>
#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "gemv/exl3_wide/gemv_wide_common.cuh"
#include <stdlib.h>

extern "C" int32_t es_get_prefill_nvfp4_enabled(void);

namespace es_internal {
bool es_exl3_try_nvfp4_prefill(
    const half* x, const uint32_t* trellis, const half* suh, const half* svh, half* y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id,
    cudaStream_t stream, cudaError_t* out_err);

cudaError_t es_exl3_pair_reconstruct_f16(
    const uint32_t* trellis_words,
    half* w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_x2,
    int32_t pair_cb,
    cudaStream_t stream);

bool device_prefers_int8_prefill();

bool try_exl3_int8_tc_prefill(
    int32_t bits, int32_t cb,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    const int32_t* d_row_exp,
    cudaStream_t stream, cudaError_t* out_err);

int32_t* get_exl3_row_pow2_exp_scratch(int32_t rows, cudaStream_t stream);

cudaError_t launch_exl3_row_pow2_prescale(
    const half* x_in, half* x_out, int32_t* d_row_exp,
    int32_t rows, int32_t k_dim, cudaStream_t stream);

cudaError_t launch_exl3_row_pow2_unscale(
    half* y, const int32_t* d_row_exp,
    int32_t rows, int32_t n_dim, cudaStream_t stream);

cudaError_t es_had128_tc_mma_f16_pdl(
    bool pre_scale,
    bool post_scale,
    bool use_pdl,
    const half* x,
    half* y,
    const half* scale_ptr,
    int32_t rows,
    int32_t cols,
    cudaStream_t stream,
    float scale = 1.0f,
    bool x_is_bf16 = false);
}  // namespace es_internal

namespace {

static cudaError_t dispatch_had128(
    bool pre_scale,
    bool post_scale,
    bool use_w4,
    bool use_pdl,
    const half* input_ptr,
    half* output_ptr,
    const half* scale_ptr,
    float r_scale,
    int32_t rows,
    int32_t dim,
    cudaStream_t stream,
    float had_scale = 1.0f)
{
    if (rows >= 2 && (dim & 127) == 0 && (pre_scale != post_scale)) {
        return es_internal::es_had128_tc_mma_f16_pdl(
            pre_scale, post_scale, use_pdl,
            input_ptr, output_ptr, scale_ptr, rows, dim, stream, had_scale);
    }
    return es_internal::es_exl3_launch_had128(
        pre_scale, post_scale, use_w4, use_pdl,
        input_ptr, output_ptr, scale_ptr, r_scale * had_scale, rows, dim, stream);
}

static int get_had_sm_count() {
    static std::atomic<int> cached[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int sm = 0;
    v = (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0)
        ? sm
        : 128;
    cached[dev].store(v, std::memory_order_relaxed);
    return v;
}

static int choose_wide_splitk(
    int blocks_x, int total_h128, int rows, int bpw, int n_dim)
{
    constexpr int MAX_SK_BUF = 32;
    constexpr size_t BUF_CAP = (size_t)MAX_SK_BUF * 16384;
    constexpr int DONE_CAP = 512;
    if (blocks_x <= 0 || blocks_x > DONE_CAP || total_h128 < 4) return 1;
    const int sm = get_had_sm_count();
    const int occ = (rows == 1 && bpw <= 4) ? 3 : ((rows <= 4) ? 2 : 1);
    const int wave_ctas = sm * occ;
    if (blocks_x >= wave_ctas) return 1;
    int max_sk = wave_ctas / blocks_x;
    const int h_cap = total_h128 / 2;
    const int cap_sk = (rows == 1 && blocks_x <= 24 && total_h128 >= 48) ? 24 : 16;
    if (max_sk > h_cap) max_sk = h_cap;
    if (max_sk > cap_sk) max_sk = cap_sk;
    if (sm >= 160 && rows == 1 && blocks_x == 16 && total_h128 == 48 &&
        blocks_x * max_sk > 2 * sm) {
        max_sk = (2 * sm) / blocks_x;
    }
    const size_t row_n = (size_t)rows * (size_t)n_dim;
    if (row_n == 0) return 1;
    const int buf_sk = (int)(BUF_CAP / row_n);
    if (max_sk > buf_sk) max_sk = buf_sk;
    if (max_sk <= 1) return 1;
    const int h_per_sk = (total_h128 + max_sk - 1) / max_sk;
    const int best_sk = (total_h128 + h_per_sk - 1) / h_per_sk;
    return (best_sk > 1) ? best_sk : 1;
}

template <int bits, int cb, bool R8>
__global__ __launch_bounds__(128, (R8 && bits <= 4) ? 4 : 3)
void exl3_gemv_mma_nt8_rowscale_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ svh,
    half* __restrict__ Y,
    float svh_r_scale,
    float plain_scale,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    Exl3MmaSmem& sh = *reinterpret_cast<Exl3MmaSmem*>(dyn_smem);
    float* red_smem = reinterpret_cast<float*>(dyn_smem);
    __shared__ int sh_last;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        constexpr int k_shift = 6;
        const int num_units = k_dim >> k_shift;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = (sk * u_per_sk) << k_shift;
        k_end = ((sk + 1) * u_per_sk) << k_shift;
        if (k_end > k_dim) k_end = k_dim;
    }

    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;
    const size_t col_base = (size_t)n0;
    const int32_t red_stride = (rows < 8) ? rows : 8;

    if constexpr (R8) {
        float acc[8][2][2];
        exl3_mma_nt8_compute_r8<bits, cb>(
            X, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
        exl3_mma_nt8_epilogue_r8(
            acc, sh, sh_last, 0, rows, rows, n0, svh,
            splitk_partials, splitk_done, (int)blockIdx.x, (size_t)n_dim, col_base,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y + (size_t)row * n_dim + n0, outv, lane);
            },
            nullptr, red_smem, red_stride, svh_r_scale, plain_scale);
    } else {
        for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
            const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
            float acc[8][2][4];
            exl3_mma_nt8_compute<bits, cb>(
                X + (size_t)m0 * k_dim, B32, nullptr, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
            const int done_idx = pass * (int)gridDim.x + (int)blockIdx.x;
            exl3_mma_nt8_epilogue(
                acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
                splitk_partials, splitk_done, done_idx, (size_t)n_dim, col_base,
                [&](int row, es_half4 outv, int lane) {
                    es_store_128_half_warp(Y + (size_t)row * n_dim + n0, outv, lane);
                },
                nullptr, red_smem, red_stride, svh_r_scale, plain_scale);
        }
    }
    es_internal::es_pdl_trigger_block();
}

template <int bits, int cb>
static cudaError_t launch_exl3_mma_rowscale_inst(
    dim3 grid, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* svh, half* Y,
    float svh_r_scale, float plain_scale, int32_t rows, int32_t k_dim, int32_t n_dim,
    float* d_sk_buf, int32_t* d_sk_done)
{
    const size_t smem_bytes = es_exl3_mma_dyn_smem_bytes(rows, bits >= 5);
    if (rows <= 8) {
        return es_internal::launch_kernel_pdl(
            exl3_gemv_mma_nt8_rowscale_kernel<bits, cb, true>,
            grid, dim3(128, 1, 1), smem_bytes, stream,
            X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, d_sk_buf, d_sk_done);
    }
    return es_internal::launch_kernel_pdl(
        exl3_gemv_mma_nt8_rowscale_kernel<bits, cb, false>,
        grid, dim3(128, 1, 1), smem_bytes, stream,
        X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, d_sk_buf, d_sk_done);
}

template <int cb>
static cudaError_t launch_exl3_mma_rowscale_cb_impl(
    int32_t bits, dim3 grid, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* svh, half* Y,
    float svh_r_scale, float plain_scale, int32_t rows, int32_t k_dim, int32_t n_dim,
    float* d_sk_buf, int32_t* d_sk_done)
{
    switch (bits) {
        case 3: return launch_exl3_mma_rowscale_inst<3, cb>(grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, d_sk_buf, d_sk_done);
        case 4: return launch_exl3_mma_rowscale_inst<4, cb>(grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, d_sk_buf, d_sk_done);
        case 5: return launch_exl3_mma_rowscale_inst<5, cb>(grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, d_sk_buf, d_sk_done);
        case 6: return launch_exl3_mma_rowscale_inst<6, cb>(grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, d_sk_buf, d_sk_done);
        case 8: return launch_exl3_mma_rowscale_inst<8, cb>(grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, d_sk_buf, d_sk_done);
        default: return cudaErrorInvalidValue;
    }
}

static cudaError_t launch_exl3_mma_had_rowscale_cb(
    int32_t bits, int32_t cb, dim3 grid, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* svh, half* Y,
    float svh_r_scale, float plain_scale, int32_t rows, int32_t k_dim, int32_t n_dim)
{
    float* sk_buf = nullptr;
    int32_t* sk_done = nullptr;
    if (grid.y > 1) {
        const size_t num_passes = (size_t)((rows + 15) / 16);
        sk_buf = es_internal::get_mma_splitk_buf(stream);
        sk_done = es_internal::get_mma_splitk_done(stream);
        if (num_passes * (size_t)grid.x > (size_t)es_internal::MMA_SPLITK_DONE_CAP ||
            (size_t)grid.y * (size_t)rows * (size_t)n_dim > es_internal::MMA_SPLITK_BUF_CAP ||
            !sk_buf || !sk_done) {
            grid.y = 1;
            sk_buf = nullptr;
            sk_done = nullptr;
        }
    }
    switch (cb) {
        case 0: return launch_exl3_mma_rowscale_cb_impl<0>(bits, grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, sk_buf, sk_done);
        case 1: return launch_exl3_mma_rowscale_cb_impl<1>(bits, grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, sk_buf, sk_done);
        case 2: return launch_exl3_mma_rowscale_cb_impl<2>(bits, grid, stream, X, B32, svh, Y, svh_r_scale, plain_scale, rows, k_dim, n_dim, sk_buf, sk_done);
        default: return cudaErrorInvalidValue;
    }
}

template <int KA>
__device__ __forceinline__ void es_dq8_half_mul1(
    const uint32_t* ptr, int t_offset, half2 frag0[2], half2 frag1[2])
{
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        const int hi = (e7 - 1) >> 5;
        const int lo = (e7 - gspan) >> 5;
        const int s = (-e7) & 31;
        const uint32_t a = ptr[lo % words];
        const uint32_t b = ptr[hi % words];
        const uint32_t t = __funnelshift_r(b, a, s);
        w7 = t & 0xffffu;
        w6 = (t >> (KA + 1)) & 0xffffu;
        w5 = (t >> (2 * KA + 1)) & 0xffffu;
        w4 = (t >> (3 * KA + 2)) & 0xffffu;
    }
    {
        const int hi = (e3 - 1) >> 5;
        const int lo = (e3 - gspan) >> 5;
        const int s = (-e3) & 31;
        const uint32_t a = ptr[lo % words];
        const uint32_t b = ptr[hi % words];
        const uint32_t t = __funnelshift_r(b, a, s);
        w3 = t & 0xffffu;
        w2 = (t >> (KA + 1)) & 0xffffu;
        w1 = (t >> (2 * KA + 1)) & 0xffffu;
        w0 = (t >> (3 * KA + 2)) & 0xffffu;
    }
    frag0[0] = es_decode_3inst_2<2>(w0, w1);
    frag0[1] = es_decode_3inst_2<2>(w2, w3);
    frag1[0] = es_decode_3inst_2<2>(w4, w5);
    frag1[1] = es_decode_3inst_2<2>(w6, w7);
}

template <int KA>
__global__ __launch_bounds__(128)
void exl3_half_reconstruct_f16_kernel(
    const uint32_t* __restrict__ B32,
    half* __restrict__ W_f16,
    int32_t n_dim)
{
    constexpr int NT_PER_BLK = 4;
    constexpr int TILE_U32 = 4 * (2 * KA + 1);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = blockIdx.x * NT_PER_BLK;
    const int nt = nt_base + warp_id;
    const int kt = blockIdx.y;
    const int ntiles = n_dim >> 4;

    alignas(16) __shared__ half sh_w[16][72];
    __shared__ uint32_t sh_tile[NT_PER_BLK][33]; // +1 pad avoids 32-bank stride

    if (nt < ntiles) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * TILE_U32;
        sh_tile[warp_id][lane] = (lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
        __syncwarp();
        half2 f0[2], f1[2];
        es_dq8_half_mul1<KA>(sh_tile[warp_id], lane << 3, f0, f1);

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_n = warp_id * 16;

        sh_w[2 * kl    ][base_n + dn0] = __low2half(f0[0]);
        sh_w[2 * kl + 1][base_n + dn0] = __high2half(f0[0]);
        sh_w[2 * kl + 8][base_n + dn0] = __low2half(f0[1]);
        sh_w[2 * kl + 9][base_n + dn0] = __high2half(f0[1]);
        sh_w[2 * kl    ][base_n + dn1] = __low2half(f1[0]);
        sh_w[2 * kl + 1][base_n + dn1] = __high2half(f1[0]);
        sh_w[2 * kl + 8][base_n + dn1] = __low2half(f1[1]);
        sh_w[2 * kl + 9][base_n + dn1] = __high2half(f1[1]);
    }
    __syncthreads();

    const int r = threadIdx.x >> 3;
    const int c8 = threadIdx.x & 7;
    const int nt_w = nt_base + (c8 >> 1);
    if (nt_w < ntiles) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c8 * 8]);
        *reinterpret_cast<uint4*>(
            W_f16 + (size_t)(kt * 16 + r) * n_dim + (size_t)nt_base * 16 + c8 * 8) = v;
    }
}

static cudaError_t launch_exl3_half_reconstruct_f16(
    const uint32_t* trellis,
    half* w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_x2,
    cudaStream_t stream)
{
    constexpr int NT_PER_BLK = 4;
    const int32_t ntiles = n_dim >> 4;
    const int32_t ktiles = k_dim >> 4;
    const dim3 grid((unsigned)((ntiles + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1u);
    const dim3 block(128u, 1u, 1u);
    switch (bits_x2) {
        case 3:
            exl3_half_reconstruct_f16_kernel<1><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 5:
            exl3_half_reconstruct_f16_kernel<2><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 7:
            exl3_half_reconstruct_f16_kernel<3><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

__device__ __forceinline__ half2 es_decode_mul24_2(uint32_t x0, uint32_t x1) {
    uint32_t p0 = (x0 & 0xffffu) * 0x00DCD12Du;
    uint32_t p1 = (x1 & 0xffffu) * 0x00DCD12Du;
    int32_t b0 = (int32_t)((p0 & 0xffu) + ((p0 >> 8) & 0xffu) + ((p0 >> 16) & 0xffu) + ((p0 >> 24) & 0xffu));
    int32_t b1 = (int32_t)((p1 & 0xffu) + ((p1 >> 8) & 0xffu) + ((p1 >> 16) & 0xffu) + ((p1 >> 24) & 0xffu));
    int32_t q0 = (b0 - 509) >> 2;
    int32_t q1 = (b1 - 509) >> 2;
    constexpr float S_FIX = 4.0f * 887.0f / 131072.0f;
    return __halves2half2(__float2half_rn((float)q0 * S_FIX), __float2half_rn((float)q1 * S_FIX));
}

template <int KA>
__device__ __forceinline__ void es_dq8_half_mul24(
    const uint32_t* ptr, int t_offset, half2 frag0[2], half2 frag1[2])
{
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        const int hi = (e7 - 1) >> 5;
        const int lo = (e7 - gspan) >> 5;
        const int s = (-e7) & 31;
        const uint32_t a = ptr[lo % words];
        const uint32_t b = ptr[hi % words];
        const uint32_t t = __funnelshift_r(b, a, s);
        w7 = t & 0xffffu;
        w6 = (t >> (KA + 1)) & 0xffffu;
        w5 = (t >> (2 * KA + 1)) & 0xffffu;
        w4 = (t >> (3 * KA + 2)) & 0xffffu;
    }
    {
        const int hi = (e3 - 1) >> 5;
        const int lo = (e3 - gspan) >> 5;
        const int s = (-e3) & 31;
        const uint32_t a = ptr[lo % words];
        const uint32_t b = ptr[hi % words];
        const uint32_t t = __funnelshift_r(b, a, s);
        w3 = t & 0xffffu;
        w2 = (t >> (KA + 1)) & 0xffffu;
        w1 = (t >> (2 * KA + 1)) & 0xffffu;
        w0 = (t >> (3 * KA + 2)) & 0xffffu;
    }
    frag0[0] = es_decode_mul24_2(w0, w1);
    frag0[1] = es_decode_mul24_2(w2, w3);
    frag1[0] = es_decode_mul24_2(w4, w5);
    frag1[1] = es_decode_mul24_2(w6, w7);
}

template <int BITS>
__global__ __launch_bounds__(128)
void exl3_mul24_reconstruct_f16_kernel(
    const uint32_t* __restrict__ B32,
    half* __restrict__ W_f16,
    int32_t n_dim)
{
    constexpr int NT_PER_BLK = 4;
    constexpr int TILE_U32 = BITS * 8;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = blockIdx.x * NT_PER_BLK;
    const int nt = nt_base + warp_id;
    const int kt = blockIdx.y;
    const int ntiles = n_dim >> 4;

    alignas(16) __shared__ half sh_w[16][72];
    __shared__ uint32_t sh_tile[NT_PER_BLK][TILE_U32];

    if (nt < ntiles) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * TILE_U32;
        #pragma unroll
        for (int i = lane; i < TILE_U32; i += 32) {
            sh_tile[warp_id][i] = __ldcs(tp + i);
        }
        __syncwarp();

        uint32_t w[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t_idx = (lane << 3) + j;
            const int b1 = (t_idx + 257) * BITS;
            const int b0 = b1 - 16;
            const int i0 = b0 >> 5;
            const int i1 = (b1 - 1) >> 5;
            const int s0 = ((i1 + 1) << 5) - b1;
            const uint32_t a = sh_tile[warp_id][i0 % TILE_U32];
            const uint32_t b = sh_tile[warp_id][i1 % TILE_U32];
            w[j] = __funnelshift_r(b, a, s0) & 0xffffu;
        }
        half2 f00 = es_decode_mul24_2(w[0], w[1]);
        half2 f01 = es_decode_mul24_2(w[2], w[3]);
        half2 f10 = es_decode_mul24_2(w[4], w[5]);
        half2 f11 = es_decode_mul24_2(w[6], w[7]);

        const int r_base = 8 * (lane >> 4);
        const int col = lane & 15;
        const int base_n = warp_id * 16;
        sh_w[r_base + 0][base_n + col] = __low2half(f00);
        sh_w[r_base + 1][base_n + col] = __high2half(f00);
        sh_w[r_base + 2][base_n + col] = __low2half(f01);
        sh_w[r_base + 3][base_n + col] = __high2half(f01);
        sh_w[r_base + 4][base_n + col] = __low2half(f10);
        sh_w[r_base + 5][base_n + col] = __high2half(f10);
        sh_w[r_base + 6][base_n + col] = __low2half(f11);
        sh_w[r_base + 7][base_n + col] = __high2half(f11);
    }
    __syncthreads();

    const int r = threadIdx.x >> 3;
    const int c8 = threadIdx.x & 7;
    const int nt_w = nt_base + (c8 >> 1);
    if (nt_w < ntiles) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c8 * 8]);
        *reinterpret_cast<uint4*>(
            W_f16 + (size_t)(kt * 16 + r) * n_dim + (size_t)nt_base * 16 + c8 * 8) = v;
    }
}

template <int KA>
__global__ __launch_bounds__(128)
void exl3_mul24_half_reconstruct_f16_kernel(
    const uint32_t* __restrict__ B32,
    half* __restrict__ W_f16,
    int32_t n_dim)
{
    constexpr int NT_PER_BLK = 4;
    constexpr int TILE_U32 = 4 * (2 * KA + 1);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = blockIdx.x * NT_PER_BLK;
    const int nt = nt_base + warp_id;
    const int kt = blockIdx.y;
    const int ntiles = n_dim >> 4;

    alignas(16) __shared__ half sh_w[16][72];
    __shared__ uint32_t sh_tile[NT_PER_BLK][33]; // +1 pad avoids 32-bank stride

    if (nt < ntiles) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * TILE_U32;
        sh_tile[warp_id][lane] = (lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
        __syncwarp();
        half2 f0[2], f1[2];
        es_dq8_half_mul24<KA>(sh_tile[warp_id], lane << 3, f0, f1);

        const int r_base = 8 * (lane >> 4);
        const int col = lane & 15;
        const int base_n = warp_id * 16;
        sh_w[r_base + 0][base_n + col] = __low2half(f0[0]);
        sh_w[r_base + 1][base_n + col] = __high2half(f0[0]);
        sh_w[r_base + 2][base_n + col] = __low2half(f0[1]);
        sh_w[r_base + 3][base_n + col] = __high2half(f0[1]);
        sh_w[r_base + 4][base_n + col] = __low2half(f1[0]);
        sh_w[r_base + 5][base_n + col] = __high2half(f1[0]);
        sh_w[r_base + 6][base_n + col] = __low2half(f1[1]);
        sh_w[r_base + 7][base_n + col] = __high2half(f1[1]);
    }
    __syncthreads();

    const int r = threadIdx.x >> 3;
    const int c8 = threadIdx.x & 7;
    const int nt_w = nt_base + (c8 >> 1);
    if (nt_w < ntiles) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c8 * 8]);
        *reinterpret_cast<uint4*>(
            W_f16 + (size_t)(kt * 16 + r) * n_dim + (size_t)nt_base * 16 + c8 * 8) = v;
    }
}

static cudaError_t launch_exl3_mul24_reconstruct_f16(
    const uint32_t* trellis,
    half* w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits,
    cudaStream_t stream)
{
    constexpr int NT_PER_BLK = 4;
    const int32_t ntiles = n_dim >> 4;
    const int32_t ktiles = k_dim >> 4;
    const dim3 grid((unsigned)((ntiles + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1u);
    const dim3 block(128u, 1u, 1u);
    switch (bits) {
        case 1:
            exl3_mul24_reconstruct_f16_kernel<1><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 2:
            exl3_mul24_reconstruct_f16_kernel<2><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 3:
            exl3_mul24_reconstruct_f16_kernel<3><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 4:
            exl3_mul24_reconstruct_f16_kernel<4><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 5:
            exl3_mul24_reconstruct_f16_kernel<5><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 6:
            exl3_mul24_reconstruct_f16_kernel<6><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 7:
            exl3_mul24_reconstruct_f16_kernel<7><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 8:
            exl3_mul24_reconstruct_f16_kernel<8><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

static cublasStatus_t run_exl3_f16_cublas_gemm(
    cublasHandle_t cublas_h,
    const half* w_f16,
    const half* x_mat,
    half* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    static std::atomic<int> prefill_f32_acc_env{-1};
    int prefill_f32_acc = prefill_f32_acc_env.load(std::memory_order_acquire);
    if (prefill_f32_acc < 0) {
        const char* env = getenv("EXL3_PREFILL_F32_ACC");
        prefill_f32_acc = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
        prefill_f32_acc_env.store(prefill_f32_acc, std::memory_order_release);
    }
    if (prefill_f32_acc) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        return cublasGemmEx(
            cublas_h,
            CUBLAS_OP_N, CUBLAS_OP_N,
            n_dim, rows, k_dim,
            &alpha,
            w_f16, CUDA_R_16F, n_dim,
            x_mat, CUDA_R_16F, k_dim,
            &beta,
            y, CUDA_R_16F, n_dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    const __half h_one = __float2half(1.0f);
    const __half h_zero = __float2half(0.0f);
    return cublasGemmEx(
        cublas_h,
        CUBLAS_OP_N, CUBLAS_OP_N,
        n_dim, rows, k_dim,
        &h_one,
        w_f16, CUDA_R_16F, n_dim,
        x_mat, CUDA_R_16F, k_dim,
        &h_zero,
        y, CUDA_R_16F, n_dim,
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

static cudaError_t launch_exl3_mul24_half_reconstruct_f16(
    const uint32_t* trellis,
    half* w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_x2,
    cudaStream_t stream)
{
    constexpr int NT_PER_BLK = 4;
    const int32_t ntiles = n_dim >> 4;
    const int32_t ktiles = k_dim >> 4;
    const dim3 grid((unsigned)((ntiles + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1u);
    const dim3 block(128u, 1u, 1u);
    switch (bits_x2) {
        case 3:
            exl3_mul24_half_reconstruct_f16_kernel<1><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 5:
            exl3_mul24_half_reconstruct_f16_kernel<2><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        case 7:
            exl3_mul24_half_reconstruct_f16_kernel<3><<<grid, block, 0, stream>>>(trellis, w_f16, n_dim);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" {

es_status_t es_gemv_exl3_had(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream)
{
    if (codebook_id >= 6 && codebook_id <= 14) {
        return es_exlr8_gemv_had(
            x, trellis, suh, svh, work_x, y, rows, k_dim, n_dim,
            bits_per_weight, codebook_id, 0, stream);
    }
    const bool is_half_bpw = (bits_per_weight == 103 || bits_per_weight == 105 || bits_per_weight == 107);
    if (!x || !trellis || !y || k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 15) != 0 || (n_dim & 15) != 0 ||
        (!is_half_bpw && (bits_per_weight < 1 || bits_per_weight > 8)) ||
        (is_half_bpw && codebook_id != 2 && codebook_id != 5) ||
        codebook_id < 0 || codebook_id > 5) {
        return ES_ERR_INVALID_ARG;
    }
    if ((codebook_id == 3 || codebook_id == 4) && bits_per_weight > 6) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh && ((k_dim & 127) != 0 || !work_x)) {
        return ES_ERR_INVALID_ARG;
    }
    if (svh && (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    constexpr float r_scale = 0.088388347648f;  // 1 / sqrt(128)

    if (codebook_id == 3 || codebook_id == 4 || codebook_id == 5 || is_half_bpw) {
        int32_t* d_row_exp = nullptr;
        const half* x_mat = (const half*)x;
        if (suh) {
            if (rows >= 16) {
                d_row_exp = es_internal::get_exl3_row_pow2_exp_scratch(rows, cu_stream);
                if (d_row_exp) {
                    if (es_internal::launch_exl3_row_pow2_prescale(
                            (const half*)x, (half*)work_x, d_row_exp, rows, k_dim, cu_stream) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                    if (dispatch_had128(
                            true, false, rows >= 64, false,
                            (const half*)work_x, (half*)work_x, (const half*)suh, r_scale,
                            rows, k_dim, cu_stream) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                } else if (dispatch_had128(
                               true, false, rows >= 64, false,
                               (const half*)x, (half*)work_x, (const half*)suh, r_scale,
                               rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            } else if (dispatch_had128(
                           true, false, false, false,
                           (const half*)x, (half*)work_x, (const half*)suh, r_scale,
                           rows, k_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            x_mat = (const half*)work_x;
        }

        const size_t recon_bytes = (size_t)k_dim * (size_t)n_dim * sizeof(half);
        half* w_f16 = es_internal::get_recon_f16_scratch(recon_bytes, cu_stream);
        cublasHandle_t cublas_h = w_f16 ? es_internal::get_es_cublas_handle(cu_stream) : nullptr;
        if (!w_f16 || !cublas_h) return ES_ERR_CUDA;

        if (codebook_id == 5) {
            if (is_half_bpw) {
                if (launch_exl3_mul24_half_reconstruct_f16(
                        (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                        bits_per_weight - 100, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            } else {
                if (launch_exl3_mul24_reconstruct_f16(
                        (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                        bits_per_weight, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }
        } else if (is_half_bpw) {
            if (launch_exl3_half_reconstruct_f16(
                    (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                    bits_per_weight - 100, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        } else {
            const int32_t pair_cb = codebook_id - 3;
            if (es_internal::es_exl3_pair_reconstruct_f16(
                    (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                    bits_per_weight * 2, pair_cb, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        cublasStatus_t cst = run_exl3_f16_cublas_gemm(
            cublas_h, w_f16, x_mat, (half*)y, rows, k_dim, n_dim);
        if (cst != CUBLAS_STATUS_SUCCESS) return ES_ERR_CUDA;

        if (svh) {
            if (dispatch_had128(
                    false, true, rows >= 64, false,
                    (const half*)y, (half*)y, (const half*)svh, r_scale,
                    rows, n_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        if (d_row_exp) {
            if (es_internal::launch_exl3_row_pow2_unscale(
                    (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        return ES_OK;
    }

    static std::atomic<int> det_band_env{-1};
    int det_band = det_band_env.load(std::memory_order_acquire);
    if (det_band < 0) {
        const char* v = getenv("EXL3_DET_BAND");
        det_band = (v && v[0] == '1') ? 1 : 0;
        det_band_env.store(det_band, std::memory_order_release);
    }

    const bool bpw_wide_ok =
        (bits_per_weight == 3 || bits_per_weight == 4 || bits_per_weight == 5 ||
         bits_per_weight == 6 || bits_per_weight == 8);
    if (!det_band && rows >= 2 && rows <= 63 && bpw_wide_ok &&
        ((n_dim >> 4) & 7) == 0 && (k_dim & 127) == 0) {
        const half* fast_x = (const half*)x;
        float out_unscale = 1.0f;
        if (suh != nullptr) {
            half* had_out = ((size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP)
                ? es_internal::get_had_x_scratch(cu_stream)
                : nullptr;
            if (!had_out) had_out = (half*)work_x;
            if (dispatch_had128(
                    true, false, false, true,
                    (const half*)x, had_out, (const half*)suh, r_scale,
                    rows, k_dim, cu_stream, 0.125f) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            fast_x = had_out;
            out_unscale = 8.0f;
        }
        const int blocks_x = n_dim >> 7;
        const int sm = get_had_sm_count();
        int split_k = es_choose_mma_splitk(
            blocks_x, k_dim, rows, (size_t)n_dim, sm, false);
        if (sm >= 160 && blocks_x == 16 && k_dim == 6144 &&
            blocks_x * split_k > 2 * sm) {
            const int max_sk = (2 * sm) / blocks_x;
            const int num_units = k_dim >> 6;
            if (max_sk > 1) {
                const int u_per_sk = (num_units + max_sk - 1) / max_sk;
                const int best_sk = (num_units + u_per_sk - 1) / u_per_sk;
                split_k = (best_sk > 1) ? best_sk : 1;
            }
        }
        dim3 mma_grid((unsigned)blocks_x, (unsigned)split_k, 1);
        cudaError_t merr = launch_exl3_mma_had_rowscale_cb(
            bits_per_weight, codebook_id, mma_grid, cu_stream,
            fast_x, (const uint32_t*)trellis, (const half*)svh, (half*)y,
            r_scale * out_unscale, out_unscale, rows, k_dim, n_dim);
        return merr == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    constexpr int32_t MAX_DET_ROWS = 16;
    if (rows <= MAX_DET_ROWS && (det_band_env || rows < 16)) {
        int32_t ntiles = n_dim >> 4;
        dim3 fast_grid((unsigned)ntiles, 1, 1);

        const half* fast_x = (const half*)x;
        const half* fast_suh = (const half*)suh;
        if (n_dim >= 32768 && suh != nullptr && (size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had_x = es_internal::get_had_x_scratch(cu_stream);
            if (d_had_x) {
                if (dispatch_had128(
                        true, false, false, true,
                        (const half*)x, d_had_x, (const half*)suh, r_scale,
                        rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                fast_x = d_had_x;
                fast_suh = nullptr;
            }
        }

        if (!det_band_env && rows == 1 && bpw_wide_ok &&
            (ntiles & 7) == 0 && (k_dim & 127) == 0) {
            const int blocks_x = ntiles >> 3;
            const int total_h128 = k_dim >> 7;
            const int split_k = choose_wide_splitk(blocks_x, total_h128, rows, bits_per_weight, n_dim);
            dim3 wide_grid((unsigned)blocks_x, (unsigned)split_k, 1);
            cudaError_t werr = es_internal::launch_exl3_fast_wide_cb(
                bits_per_weight, 8, wide_grid, dim3(256, 1, 1), cu_stream,
                fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, (half*)y,
                k_dim, n_dim, codebook_id);
            return werr == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        if (rows <= 8 && ntiles <= 160 && k_dim >= 1024 && (k_dim & 127) == 0 &&
            (size_t)rows * (size_t)es_internal::EXL3_SPLITK_MAX * (size_t)n_dim <= es_internal::EXL3_SPLITK_BUF_CAP) {
            float* d_sk_buf = es_internal::get_exl3_splitk_buf(cu_stream);
            if (!d_sk_buf) {
                return ES_ERR_CUDA;
            }
            dim3 sk_grid((unsigned)ntiles, (unsigned)es_internal::EXL3_SPLITK_MAX, 1);
            cudaError_t sk_err = cudaSuccess;
            if (!det_band_env && rows <= 4) {
                int32_t rows_tmpl = (rows == 1) ? 1 : ((rows == 2) ? 2 : 4);
                sk_err = es_internal::launch_exl3_fast_wk8_small(
                    rows_tmpl, sk_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id, d_sk_buf);
            } else {
                sk_err = es_internal::launch_exl3_fast_wk8_large(
                    8, sk_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id, d_sk_buf);
            }
            if (sk_err != cudaSuccess) return ES_ERR_CUDA;

            dim3 fin_grid((unsigned)((n_dim + 127) / 128), (unsigned)rows, 1);
            sk_err = es_internal::launch_exl3_splitk_finalize_svh(
                fin_grid, dim3(32, 1, 1), cu_stream,
                d_sk_buf, (const half*)svh, (half*)y, n_dim);
            return sk_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        cudaError_t err = cudaSuccess;
        bool svh_fused = false;
        int32_t* d_fb_row_exp = nullptr;
        const bool use_wk16 = (ntiles <= 192 && k_dim >= 256);
        if (!det_band_env && rows == 1 &&
            (bits_per_weight == 4 || bits_per_weight == 5 || bits_per_weight == 6 || bits_per_weight == 8) &&
            ntiles >= 1024 && (ntiles & 7) == 0) {
            dim3 wide_grid((unsigned)(ntiles >> 3), 1, 1);
            err = es_internal::launch_exl3_fast_wide_cb(
                bits_per_weight, 8, wide_grid, dim3(256, 1, 1), cu_stream,
                fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, (half*)y,
                k_dim, n_dim, codebook_id);
            svh_fused = true;
        } else {
            if (fast_suh != nullptr && svh != nullptr) {
                d_fb_row_exp = es_internal::get_exl3_row_pow2_exp_scratch(rows, cu_stream);
                half* had_out = ((size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP)
                    ? es_internal::get_had_x_scratch(cu_stream)
                    : nullptr;
                if (!had_out) had_out = (half*)work_x;
                if (d_fb_row_exp != nullptr) {
                    if (es_internal::launch_exl3_row_pow2_prescale(
                            (const half*)x, had_out, d_fb_row_exp, rows, k_dim, cu_stream) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                    if (dispatch_had128(
                            true, false, false, true,
                            had_out, had_out, (const half*)suh, r_scale,
                            rows, k_dim, cu_stream) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                    fast_x = had_out;
                    fast_suh = nullptr;
                }
            }
            if (!det_band_env && rows == 1 && (bits_per_weight == 4 || bits_per_weight == 5) &&
                ntiles >= 768 && (ntiles & 3) == 0) {
                dim3 wide_grid((unsigned)(ntiles >> 2), 1, 1);
                err = es_internal::launch_exl3_fast_wide_cb(
                    bits_per_weight, 4, wide_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, nullptr, (half*)y,
                    k_dim, n_dim, codebook_id);
            } else if (!det_band_env && rows == 1 && (bits_per_weight == 4 || bits_per_weight == 5) &&
                       ntiles >= 384 && (ntiles & 1) == 0) {
                dim3 wide_grid((unsigned)(ntiles >> 1), 1, 1);
                err = es_internal::launch_exl3_fast_wide_cb(
                    bits_per_weight, 2, wide_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, nullptr, (half*)y,
                    k_dim, n_dim, codebook_id);
            } else if (!det_band_env && rows <= 4) {
                int32_t rows_tmpl = (rows == 1) ? 1 : ((rows == 2) ? 2 : 4);
                if (use_wk16) {
                    err = es_internal::launch_exl3_fast_wk16_small(
                        rows_tmpl, fast_grid, dim3(512, 1, 1), cu_stream,
                        fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                        rows, k_dim, n_dim, bits_per_weight, codebook_id);
                } else {
                    err = es_internal::launch_exl3_fast_wk8_small(
                        rows_tmpl, fast_grid, dim3(256, 1, 1), cu_stream,
                        fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                        rows, k_dim, n_dim, bits_per_weight, codebook_id);
                }
            } else {
                int32_t rows_tmpl = (rows <= 8) ? 8 : 16;
                if (use_wk16) {
                    err = es_internal::launch_exl3_fast_wk16_large(
                        rows_tmpl, fast_grid, dim3(512, 1, 1), cu_stream,
                        fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                        rows, k_dim, n_dim, bits_per_weight, codebook_id);
                } else {
                    err = es_internal::launch_exl3_fast_wk8_large(
                        rows_tmpl, fast_grid, dim3(256, 1, 1), cu_stream,
                        fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                        rows, k_dim, n_dim, bits_per_weight, codebook_id);
                }
            }
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;

        if (svh && !svh_fused) {
            if (dispatch_had128(
                    false, true, false, true,
                    (const half*)y, (half*)y, (const half*)svh, r_scale,
                    rows, n_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            if (d_fb_row_exp != nullptr) {
                if (es_internal::launch_exl3_row_pow2_unscale(
                        (half*)y, d_fb_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }
        }
        return ES_OK;
    }

    int32_t* d_row_exp = nullptr;
    const half* x_pre = (const half*)x;
    if (suh && rows >= 16) {
        d_row_exp = es_internal::get_exl3_row_pow2_exp_scratch(rows, cu_stream);
        if (d_row_exp) {
            if (es_internal::launch_exl3_row_pow2_prescale(
                    (const half*)x, (half*)work_x, d_row_exp, rows, k_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            x_pre = (const half*)work_x;
        }
    }

    if (rows >= 64 && (k_dim & 63) == 0 && es_get_prefill_nvfp4_enabled() &&
        !es_internal::device_prefers_int8_prefill()) {
        cudaError_t fp4_err = cudaSuccess;
        if (es_internal::es_exl3_try_nvfp4_prefill(
                x_pre, (const uint32_t*)trellis, (const half*)suh, (const half*)svh,
                (half*)y, rows, k_dim, n_dim, bits_per_weight, codebook_id, cu_stream, &fp4_err)) {
            if (fp4_err != cudaSuccess) return ES_ERR_CUDA;
            if (d_row_exp) {
                if (es_internal::launch_exl3_row_pow2_unscale(
                        (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }
            return ES_OK;
        }
    }

    const bool want_int8 = (rows >= 16) && es_internal::device_prefers_int8_prefill();

    static std::atomic<int> prefill_fp8_env{-1};
    int prefill_fp8 = prefill_fp8_env.load(std::memory_order_acquire);
    if (prefill_fp8 < 0) {
        const char* env = getenv("EXL3_PREFILL_FP8");
        prefill_fp8 = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
        prefill_fp8_env.store(prefill_fp8, std::memory_order_release);
    }
    const bool want_fp8 =
        !want_int8 && (rows >= 16) && prefill_fp8 && es_internal::device_supports_fp8_prefill();
    uint32_t* d_fp8_scales = want_fp8 ? es_internal::get_fp8_scale_buf(cu_stream) : nullptr;
    void* w_fp8 = nullptr;
    void* x_fp8 = nullptr;
    bool try_fp8 = false;
    if (want_fp8 && d_fp8_scales) {
        size_t w_fp8_bytes = (size_t)k_dim * (size_t)n_dim;
        size_t x_fp8_bytes = (size_t)rows * (size_t)k_dim;
        w_fp8 = (void*)es_internal::get_recon_f16_scratch(w_fp8_bytes, cu_stream);
        x_fp8 = w_fp8 ? es_internal::get_fp8_x_scratch(x_fp8_bytes, cu_stream) : nullptr;
        if (w_fp8 && x_fp8) {
            try_fp8 = true;
        }
    }

    const half* x_mat = x_pre;
    if (suh) {
        if (try_fp8) {
            if (cudaMemsetAsync(d_fp8_scales, 0, sizeof(uint32_t), cu_stream) != cudaSuccess ||
                es_internal::es_exl3_launch_had128_absmax(
                    x_pre, (half*)work_x, (const half*)suh, r_scale,
                    rows, k_dim, d_fp8_scales, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        } else {
            if (dispatch_had128(
                    true, false, rows >= 64, false,
                    x_pre, (half*)work_x, (const half*)suh, r_scale,
                    rows, k_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        x_mat = (const half*)work_x;
    }

    bool used_cublas = false;
    bool unscaled_in_epilogue = false;
    if (want_int8) {
        cudaError_t i8_err = cudaSuccess;
        const int32_t* ep_row_exp = (svh == nullptr) ? d_row_exp : nullptr;
        if (es_internal::try_exl3_int8_tc_prefill(
                bits_per_weight, codebook_id,
                x_mat, (const uint32_t*)trellis, (half*)y,
                rows, k_dim, n_dim, ep_row_exp, cu_stream, &i8_err)) {
            if (i8_err != cudaSuccess) return ES_ERR_CUDA;
            used_cublas = true;
            unscaled_in_epilogue = (ep_row_exp != nullptr);
        }
    }
    if (!used_cublas && try_fp8) {
        const size_t x_elems = (size_t)rows * (size_t)k_dim;
        cudaError_t ferr = cudaSuccess;
        if (!suh) {
            ferr = cudaMemsetAsync(d_fp8_scales, 0, sizeof(uint32_t), cu_stream);
            if (ferr == cudaSuccess) {
                ferr = es_internal::launch_exl3_f16_absmax(
                    x_mat, x_elems, d_fp8_scales, cu_stream);
            }
        }
        if (ferr == cudaSuccess) {
            ferr = es_internal::launch_exl3_f16_to_fp8_e4m3(
                x_mat, x_fp8, x_elems, d_fp8_scales, cu_stream);
        }
        if (ferr == cudaSuccess) {
            constexpr int KT_PER_BLK = 4;
            int32_t ntiles = n_dim >> 4;
            int32_t ktiles = k_dim >> 4;
            dim3 recon_grid((unsigned)ntiles, (unsigned)((ktiles + KT_PER_BLK - 1) / KT_PER_BLK), 1);
            dim3 recon_block(128, 1, 1);
            ferr = es_internal::launch_exl3_reconstruct_fp8_bits(
                recon_grid, recon_block, cu_stream,
                (const uint32_t*)trellis, w_fp8, k_dim, n_dim, bits_per_weight, codebook_id);
        }
        if (ferr != cudaSuccess) return ES_ERR_CUDA;

        const float* d_scale_x = reinterpret_cast<const float*>(d_fp8_scales) + 1;
        const float* d_scale_w = reinterpret_cast<const float*>(d_fp8_scales) + 2;
        if (es_internal::run_cublaslt_fp8_matmul(
                w_fp8, x_fp8, y, d_scale_w, d_scale_x,
                rows, k_dim, n_dim, cu_stream)) {
            used_cublas = true;
        }
    }

    if (!used_cublas && rows >= 16) {
        size_t recon_bytes = (size_t)k_dim * (size_t)n_dim * sizeof(half);
        half* w_f16 = es_internal::get_recon_f16_scratch(recon_bytes, cu_stream);
        cublasHandle_t cublas_h = w_f16 ? es_internal::get_es_cublas_handle(cu_stream) : nullptr;
        if (w_f16 && cublas_h) {
            constexpr int NT_PER_BLK = 4;
            int32_t ntiles = n_dim >> 4;
            int32_t ktiles = k_dim >> 4;
            dim3 recon_grid((unsigned)((ntiles + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1);
            dim3 recon_block(128, 1, 1);
            cudaError_t rerr = es_internal::launch_exl3_reconstruct_bits(
                recon_grid, recon_block, cu_stream,
                (const uint32_t*)trellis, w_f16, n_dim, bits_per_weight, codebook_id);
            if (rerr != cudaSuccess) return ES_ERR_CUDA;

            cublasStatus_t cst = run_exl3_f16_cublas_gemm(
                cublas_h, w_f16, x_mat, (half*)y, rows, k_dim, n_dim);
            if (cst == CUBLAS_STATUS_SUCCESS) {
                used_cublas = true;
            }
        }
    }

    if (!used_cublas) {
        constexpr int NT_PER_BLK = 4;
        dim3 mm_grid((unsigned)((n_dim / 16 + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)((rows + 15) / 16), 1);
        dim3 mm_block(128, 1, 1);
        cudaError_t err = es_internal::launch_exl3_trellis_cb(
            bits_per_weight, mm_grid, mm_block, cu_stream,
            x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }

    if (svh) {
        if (dispatch_had128(
                false, true, rows >= 64, false,
                (const half*)y, (half*)y, (const half*)svh, r_scale,
                rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    if (d_row_exp && !unscaled_in_epilogue) {
        if (es_internal::launch_exl3_row_pow2_unscale(
                (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

es_status_t es_gemv_exl3_had_f16_scratch(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* w_f16_scratch, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream)
{
    if (codebook_id >= 6 && codebook_id <= 14) {
        return es_exlr8_gemv_had_f16_scratch(
            x, trellis, suh, svh, work_x, w_f16_scratch, y, rows, k_dim, n_dim,
            bits_per_weight, codebook_id, 0, stream);
    }
    const bool is_half_bpw = (bits_per_weight == 103 || bits_per_weight == 105 || bits_per_weight == 107);
    if (!x || !trellis || !w_f16_scratch || !y || k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 15) != 0 || (n_dim & 15) != 0 ||
        (!is_half_bpw && (bits_per_weight < 1 || bits_per_weight > 8)) ||
        (is_half_bpw && codebook_id != 2 && codebook_id != 5) ||
        codebook_id < 0 || codebook_id > 5) {
        return ES_ERR_INVALID_ARG;
    }
    if ((codebook_id == 3 || codebook_id == 4) && bits_per_weight > 6) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh && ((k_dim & 127) != 0 || !work_x)) {
        return ES_ERR_INVALID_ARG;
    }
    if (svh && (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    constexpr float r_scale = 0.088388347648f;

    int32_t* d_row_exp = nullptr;
    const half* x_mat = (const half*)x;
    if (suh) {
        const half* x_pre = (const half*)x;
        if (rows >= 16) {
            d_row_exp = es_internal::get_exl3_row_pow2_exp_scratch(rows, cu_stream);
            if (d_row_exp) {
                if (es_internal::launch_exl3_row_pow2_prescale(
                        (const half*)x, (half*)work_x, d_row_exp, rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                x_pre = (const half*)work_x;
            }
        }
        if (dispatch_had128(
                true, false, rows >= 64, false,
                x_pre, (half*)work_x, (const half*)suh, r_scale,
                rows, k_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        x_mat = (const half*)work_x;
    }

    half* w_f16 = (half*)w_f16_scratch;
    if (codebook_id == 5) {
        if (is_half_bpw) {
            if (launch_exl3_mul24_half_reconstruct_f16(
                    (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                    bits_per_weight - 100, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        } else {
            if (launch_exl3_mul24_reconstruct_f16(
                    (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                    bits_per_weight, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
    } else if (is_half_bpw) {
        if (launch_exl3_half_reconstruct_f16(
                (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                bits_per_weight - 100, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    } else if (codebook_id == 3 || codebook_id == 4) {
        if (es_internal::es_exl3_pair_reconstruct_f16(
                (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                bits_per_weight * 2, codebook_id - 3, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    } else {
        constexpr int NT_PER_BLK = 4;
        int32_t ntiles = n_dim >> 4;
        int32_t ktiles = k_dim >> 4;
        dim3 recon_grid((unsigned)((ntiles + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1);
        dim3 recon_block(128, 1, 1);
        cudaError_t rerr = es_internal::launch_exl3_reconstruct_bits(
            recon_grid, recon_block, cu_stream,
            (const uint32_t*)trellis, w_f16, n_dim, bits_per_weight, codebook_id);
        if (rerr != cudaSuccess) return ES_ERR_CUDA;
    }

    cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(cu_stream);
    bool used_cublas = false;
    if (cublas_h) {
        cublasStatus_t cst = run_exl3_f16_cublas_gemm(
            cublas_h, w_f16, x_mat, (half*)y, rows, k_dim, n_dim);
        if (cst == CUBLAS_STATUS_SUCCESS) {
            used_cublas = true;
        }
    }
    if (!used_cublas) {
        if (codebook_id >= 3) return ES_ERR_CUDA;
        constexpr int NT_PER_BLK = 4;
        dim3 mm_grid((unsigned)((n_dim / 16 + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)((rows + 15) / 16), 1);
        dim3 mm_block(128, 1, 1);
        cudaError_t err = es_internal::launch_exl3_trellis_cb(
            bits_per_weight, mm_grid, mm_block, cu_stream,
            x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }

    if (svh) {
        if (dispatch_had128(
                false, true, rows >= 64, false,
                (const half*)y, (half*)y, (const half*)svh, r_scale,
                rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    if (d_row_exp) {
        if (es_internal::launch_exl3_row_pow2_unscale(
                (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

}  // extern "C"

namespace es_internal {
cudaError_t launch_exl3_mma_had_banded_cb(
    int32_t bits,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end, int32_t cb);
}  // namespace es_internal

extern "C" {

es_status_t es_gemv_exl3_had_banded(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end,
    int32_t bits_per_weight, int32_t codebook_id, int32_t x_is_bf16, es_stream_t stream)
{
    if (!x || !trellis || !y || rows <= 0 || rows > 32 ||
        k_dim <= 0 || (k_dim & 127) != 0 ||
        full_n_dim <= 0 || (full_n_dim & 127) != 0 ||
        (band0_end & 127) != 0 || (band1_start & 127) != 0 || (band1_end & 127) != 0 ||
        !(0 < band0_end && band0_end < band1_start && band1_start < band1_end && band1_end <= full_n_dim) ||
        !(bits_per_weight == 3 || bits_per_weight == 4 || bits_per_weight == 5 ||
          bits_per_weight == 6 || bits_per_weight == 8) ||
        codebook_id < 0 || codebook_id > 2 ||
        (x_is_bf16 != 0 && suh == nullptr)) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    constexpr float r_scale = 0.088388347648f;  // 1 / sqrt(128)

    const half* fast_x = (const half*)x;
    const half* fast_suh = (const half*)suh;
    if (suh != nullptr) {
        half* d_had_x = (half*)work_x;
        if (!d_had_x && (size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP) {
            d_had_x = es_internal::get_had_x_scratch(cu_stream);
        }
        if (d_had_x) {
            if (x_is_bf16 != 0) {
                if (es_internal::es_had128_tc_mma_f16_pdl(
                        true, false, true,
                        (const half*)x, d_had_x, (const half*)suh,
                        rows, k_dim, cu_stream, 1.0f, true) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            } else {
                if (dispatch_had128(
                        true, false, false, true,
                        (const half*)x, d_had_x, (const half*)suh, r_scale,
                        rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }
            fast_x = d_had_x;
            fast_suh = nullptr;
        } else if (x_is_bf16 != 0) {
            return ES_ERR_INVALID_ARG;
        }
    }

    const int32_t out_n_dim = band0_end + (band1_end - band1_start);
    dim3 grid((unsigned)(out_n_dim >> 7), 1, 1);
    dim3 block(128, 1, 1);
    cudaError_t err = es_internal::launch_exl3_mma_had_banded_cb(
        bits_per_weight, grid, block, cu_stream,
        fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, (half*)y,
        rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, codebook_id);
    if (err == cudaErrorInvalidValue) return ES_ERR_INVALID_ARG;
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
