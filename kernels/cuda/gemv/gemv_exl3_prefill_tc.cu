#include <atomic>
#include "gemv_exl3_prefill_common.cuh"

using gemv_prefill_internal::exl3_row_absmax_f16;

namespace {

constexpr int kI8PrefillMaxStreams = 16;

struct I8PrefillRetiredPtr {
    void* ptr;
    I8PrefillRetiredPtr* next;
};

struct Int8PrefillScratch {
    cudaStream_t stream = nullptr;
    bool valid = false;
    int32_t* c_i32 = nullptr;
    size_t cap_c_i32 = 0;
    bool c_i32_pinned = false;
    I8PrefillRetiredPtr* c_i32_retired = nullptr;
    float* row_scale = nullptr;
    size_t cap_row_scale = 0;
    bool row_scale_pinned = false;
    I8PrefillRetiredPtr* row_scale_retired = nullptr;
    int32_t* row_exp = nullptr;
    size_t cap_row_exp = 0;
    bool row_exp_pinned = false;
    I8PrefillRetiredPtr* row_exp_retired = nullptr;
};

static bool i8_retire_or_free(void* old_ptr, void* new_ptr, bool& pinned, I8PrefillRetiredPtr*& retired) {
    if (!old_ptr) return true;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        if (new_ptr) (void)cudaFree(new_ptr);
        return false;
    }
    if (pinned) {
        retired = new I8PrefillRetiredPtr{old_ptr, retired};
    } else if (cudaFree(old_ptr) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    pinned = false;
    return true;
}

static Int8PrefillScratch* get_i8_prefill_scratch_slot(int dev, cudaStream_t stream) {
    static Int8PrefillScratch bufs[16][kI8PrefillMaxStreams];
    for (int i = 0; i < kI8PrefillMaxStreams; ++i) {
        if (bufs[dev][i].valid && bufs[dev][i].stream == stream) {
            return &bufs[dev][i];
        }
    }
    for (int i = 0; i < kI8PrefillMaxStreams; ++i) {
        if (!bufs[dev][i].valid) {
            bufs[dev][i].valid = true;
            bufs[dev][i].stream = stream;
            return &bufs[dev][i];
        }
    }
    return nullptr;
}

static int32_t* get_row_pow2_exp_buf(int32_t rows, cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    Int8PrefillScratch* bp = get_i8_prefill_scratch_slot(dev, stream);
    if (!bp) return nullptr;
    Int8PrefillScratch& b = *bp;
    size_t need = (size_t)rows;
    if (b.row_exp && b.cap_row_exp >= need) {
        if (capturing) b.row_exp_pinned = true;
        return b.row_exp;
    }
    if (capturing) return nullptr;
    size_t alloc_n = need < 2048u ? 2048u : need;
    int32_t* p = nullptr;
    if (cudaMalloc(&p, alloc_n * sizeof(int32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (!i8_retire_or_free(b.row_exp, p, b.row_exp_pinned, b.row_exp_retired)) {
        return nullptr;
    }
    b.row_exp = p;
    b.cap_row_exp = alloc_n;
    return b.row_exp;
}

static bool ensure_i8_prefill_bufs(
    size_t need_c_i32, size_t need_rows, cudaStream_t stream,
    int32_t** out_c_i32, float** out_row_scale)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    Int8PrefillScratch* bp = get_i8_prefill_scratch_slot(dev, stream);
    if (!bp) return false;
    Int8PrefillScratch& b = *bp;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    if (!b.c_i32 || b.cap_c_i32 < need_c_i32) {
        if (capturing) return false;
        int32_t* p = nullptr;
        if (cudaMalloc(&p, need_c_i32 * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (!i8_retire_or_free(b.c_i32, p, b.c_i32_pinned, b.c_i32_retired)) {
            return false;
        }
        b.c_i32 = p;
        b.cap_c_i32 = need_c_i32;
    }
    if (!b.row_scale || b.cap_row_scale < need_rows) {
        if (capturing) return false;
        size_t alloc_r = need_rows < 2048u ? 2048u : need_rows;
        float* p = nullptr;
        if (cudaMalloc(&p, alloc_r * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (!i8_retire_or_free(b.row_scale, p, b.row_scale_pinned, b.row_scale_retired)) {
            return false;
        }
        b.row_scale = p;
        b.cap_row_scale = alloc_r;
    }
    if (capturing) {
        b.c_i32_pinned = true;
        b.row_scale_pinned = true;
    }
    *out_c_i32 = b.c_i32;
    *out_row_scale = b.row_scale;
    return true;
}

static bool device_prefers_int8_prefill_impl() {
    const char* env = getenv("EXL3_PREFILL_INT8");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    if (env && env[0] == '1' && env[1] == '\0') return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::atomic<int8_t> cached[16] = {};
    int8_t c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    int major = 0, minor = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
               major == 8 && (minor == 7 || minor == 9));
    cached[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

__global__ __launch_bounds__(256)
void exl3_f16_to_i8_row_quant_kernel(
    const half* __restrict__ x_f16,
    int8_t* __restrict__ x_i8,
    float* __restrict__ d_row_scale,
    int32_t rows,
    int32_t k_dim)
{
    const int32_t r = (int32_t)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const half* row_in = x_f16 + (size_t)r * (size_t)k_dim;
    int8_t* row_out = x_i8 + (size_t)r * (size_t)k_dim;

    const bool aligned8 =
        (((uintptr_t)row_in & 15u) == 0u) && (((uintptr_t)row_out & 7u) == 0u) && ((k_dim & 7) == 0);
    const float local_max = exl3_row_absmax_f16(row_in, k_dim, tid, aligned8);
    __shared__ float sh_max[8];
    __shared__ float sh_inv_sc;
    if ((tid & 31) == 0) sh_max[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = sh_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sh_max[w]);
        const bool nonzero = (isfinite(m) && m > 1e-8f);
        d_row_scale[r] = nonzero ? (m / 127.0f) : 1.0f;
        sh_inv_sc = nonzero ? (127.0f / m) : 0.0f;
    }
    __syncthreads();

    const float inv_sc = sh_inv_sc;
    if (aligned8) {
        const int n8 = k_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(row_in);
        uint2* y2 = reinterpret_cast<uint2*>(row_out);
        for (int i = tid; i < n8; i += 256) {
            uint4 q = x4[i];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
            auto q8 = [inv_sc](float v) -> uint32_t {
                int32_t iv = __float2int_rn(v * inv_sc);
                if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
                return static_cast<uint32_t>(static_cast<uint8_t>(iv));
            };
            uint32_t lo = q8(f0.x) | (q8(f0.y) << 8) | (q8(f1.x) << 16) | (q8(f1.y) << 24);
            uint32_t hi = q8(f2.x) | (q8(f2.y) << 8) | (q8(f3.x) << 16) | (q8(f3.y) << 24);
            y2[i] = make_uint2(lo, hi);
        }
    } else {
        for (int c = tid; c < k_dim; c += 256) {
            int32_t iv = __float2int_rn(__half2float(row_in[c]) * inv_sc);
            if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
            row_out[c] = static_cast<int8_t>(iv);
        }
    }
}

__global__ __launch_bounds__(256)
void exl3_i32_dequant_epilogue_f16_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ d_row_scale,
    const int32_t* __restrict__ d_row_exp,
    half* __restrict__ y_f16,
    int32_t rows,
    int32_t n_chunk,
    int32_t ldc,
    int32_t n_off)
{
    const int32_t r = (int32_t)blockIdx.y;
    if (r >= rows) return;
    float sc = d_row_scale[r] * 0.03125f;  // 1 / 32
    if (d_row_exp != nullptr) {
        const int32_t e = d_row_exp[r];
        if (e > 0) sc = ldexpf(sc, e);
    }
    const int32_t idx = (int32_t)blockIdx.x * 256 + (int32_t)threadIdx.x;
    const int32_t* src_row = c_i32 + (size_t)r * (size_t)n_chunk;
    half* dst_row = y_f16 + (size_t)r * (size_t)ldc + n_off;
    if ((n_chunk & 3) == 0 && (((uintptr_t)src_row & 15u) == 0u) && (((uintptr_t)dst_row & 7u) == 0u)) {
        const int32_t n4 = n_chunk >> 2;
        if (idx >= n4) return;
        const int4 v = reinterpret_cast<const int4*>(src_row)[idx];
        es_half4 h;
        h.x = __floats2half2_rn((float)v.x * sc, (float)v.y * sc);
        h.y = __floats2half2_rn((float)v.z * sc, (float)v.w * sc);
        reinterpret_cast<es_half4*>(dst_row)[idx] = h;
    } else if (idx < n_chunk) {
        dst_row[idx] = __float2half_rn((float)src_row[idx] * sc);
    }
}

static bool run_exl3_int8_tc_prefill(
    int32_t bits, int32_t cb,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    const int32_t* d_row_exp,
    cudaStream_t stream, cudaError_t* out_err)
{
    if (rows < 16 || bits < 1 || bits > 8 || cb < 0 || cb > 2 ||
        (k_dim & 15) != 0 || (n_dim & 15) != 0) {
        return false;
    }
    cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(stream);
    if (!cublas_h) return false;

    const size_t recon_max = es_internal::get_recon_f16_max_bytes();
    const size_t x_elems = (size_t)rows * (size_t)k_dim;
    int8_t* x_i8 = reinterpret_cast<int8_t*>(es_internal::get_fp8_x_scratch(x_elems, stream));
    size_t max_n_chunk = (recon_max / (size_t)k_dim) & ~15ULL;
    // Also bound C_i32 scratch to <= 64 MiB (16M int32 elements)
    const size_t max_n_c = ((16ULL * 1024ULL * 1024ULL) / (size_t)rows) & ~15ULL;
    if (max_n_c >= 16 && max_n_chunk > max_n_c) max_n_chunk = max_n_c;
    if (max_n_chunk > (size_t)n_dim) max_n_chunk = (size_t)n_dim;
    if (!x_i8 || max_n_chunk < 16) return false;

    int8_t* w_i8 = reinterpret_cast<int8_t*>(
        es_internal::get_recon_f16_scratch((size_t)k_dim * max_n_chunk, stream));
    if (!w_i8) return false;

    int32_t* c_i32 = nullptr;
    float* d_row_scale = nullptr;
    if (!ensure_i8_prefill_bufs((size_t)rows * max_n_chunk, (size_t)rows, stream, &c_i32, &d_row_scale)) {
        return false;
    }

    exl3_f16_to_i8_row_quant_kernel<<<(unsigned)rows, 256, 0, stream>>>(
        A, x_i8, d_row_scale, rows, k_dim);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        *out_err = err;
        return true;
    }

    constexpr int KT_PER_BLK = 4;
    const int32_t ktiles = k_dim >> 4;
    const int32_t alpha_i = 1;
    const int32_t beta_i = 0;

    for (int32_t n_off = 0; n_off < n_dim; n_off += (int32_t)max_n_chunk) {
        int32_t n_chunk = n_dim - n_off;
        if (n_chunk > (int32_t)max_n_chunk) n_chunk = (int32_t)max_n_chunk;
        int32_t nt_off = n_off >> 4;
        int32_t nt_chunk = n_chunk >> 4;
        dim3 recon_grid((unsigned)nt_chunk, (unsigned)((ktiles + KT_PER_BLK - 1) / KT_PER_BLK), 1u);
        err = gemv_prefill_internal::launch_exl3_reconstruct_i8_bits_ext(
            recon_grid, dim3(128, 1, 1), stream,
            B32, w_i8, k_dim, n_dim, bits, cb, nt_off);
        if (err != cudaSuccess) {
            *out_err = err;
            return true;
        }

        cublasStatus_t cst = cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            n_chunk, rows, k_dim,
            &alpha_i,
            w_i8, CUDA_R_8I, k_dim,
            x_i8, CUDA_R_8I, k_dim,
            &beta_i,
            c_i32, CUDA_R_32I, n_chunk,
            CUBLAS_COMPUTE_32I,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

        const int32_t vec_cols = ((n_chunk & 3) == 0) ? (n_chunk >> 2) : n_chunk;
        dim3 ep_grid((unsigned)((vec_cols + 255) / 256), (unsigned)rows, 1u);
        exl3_i32_dequant_epilogue_f16_kernel<<<ep_grid, 256, 0, stream>>>(
            c_i32, d_row_scale, d_row_exp, Y, rows, n_chunk, n_dim, n_off);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            *out_err = err;
            return true;
        }
    }
    *out_err = cudaSuccess;
    return true;
}


// Reconstruct EXL3 trellis weights [K/16, N/16, TILE_U32] directly into row-major FP8 E4M3
// W_fp8[N_chunk, K] (column-major [K, N_chunk] for cublasLtMatmul CUBLAS_OP_T, CUBLAS_OP_N).
// Each CTA processes 1 N-tile (16 rows of N) x 4 K-tiles (64 contiguous bytes along K).
template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_fp8_e4m3_kernel(
    const uint32_t* __restrict__ B32,
    __nv_fp8_e4m3* __restrict__ W_fp8,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_off = 0)
{
    constexpr int KT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_dst = (int)blockIdx.x;
    const int nt_src = nt_off + nt_dst;
    const int kt_base = (int)blockIdx.y * KT_PER_BLK;
    const int kt = kt_base + warp_id;
    const int ntiles = n_dim >> 4;
    const int ktiles = k_dim >> 4;

    alignas(16) __shared__ __nv_fp8_e4m3 sh_w[16][64];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 5 ? KT_PER_BLK : 1][bits > 5 ? 64 : 1];

    if (kt < ktiles && nt_src < ntiles) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt_src) * TILE_U32;
        half2 f0[2], f1[2];
        if constexpr (bits <= 4) {
            uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
            es_dq_shfl<bits, cb>(wl, lane, f0, f1);
        } else if constexpr (bits == 5) {
            uint32_t wl = __ldcs(tp + lane);
            uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
            es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
        } else {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            if (lane + 32 < TILE_U32) {
                sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            }
            __syncwarp();
            es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane << 3, f0, f1);
        }

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_k = warp_id * 16;

        __nv_fp8x2_e4m3 p00(f0[0]), p01(f0[1]), p10(f1[0]), p11(f1[1]);
        uint32_t u00 = p00.__x;
        uint32_t u01 = p01.__x;
        uint32_t u10 = p10.__x;
        uint32_t u11 = p11.__x;
        uint32_t hi00 = __shfl_down_sync(0xffffffffu, u00, 1);
        uint32_t hi01 = __shfl_down_sync(0xffffffffu, u01, 1);
        uint32_t hi10 = __shfl_down_sync(0xffffffffu, u10, 1);
        uint32_t hi11 = __shfl_down_sync(0xffffffffu, u11, 1);
        if ((kl & 1) == 0) {
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl    ]) = u00 | (hi00 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl + 8]) = u01 | (hi01 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl    ]) = u10 | (hi10 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl + 8]) = u11 | (hi11 << 16);
        }
    }
    __syncthreads();

    if (threadIdx.x < 64 && nt_src < ntiles) {
        const int r = threadIdx.x >> 2;
        const int c16 = threadIdx.x & 3;
        const int kt_w = kt_base + c16;
        if (kt_w < ktiles) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c16 * 16]);
            *reinterpret_cast<uint4*>(
                W_fp8 + (size_t)(nt_dst * 16 + r) * k_dim + (size_t)kt_w * 16) = v;
        }
    }
}

template <int bits>
static cudaError_t launch_exl3_reconstruct_fp8_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, __nv_fp8_e4m3* W_fp8, int32_t k_dim, int32_t n_dim, int32_t cb,
    int32_t nt_off = 0)
{
    switch (cb) {
        case 0:
            exl3_reconstruct_fp8_e4m3_kernel<bits, 0><<<grid, block, 0, stream>>>(B32, W_fp8, k_dim, n_dim, nt_off);
            return cudaGetLastError();
        case 1:
            exl3_reconstruct_fp8_e4m3_kernel<bits, 1><<<grid, block, 0, stream>>>(B32, W_fp8, k_dim, n_dim, nt_off);
            return cudaGetLastError();
        case 2:
            exl3_reconstruct_fp8_e4m3_kernel<bits, 2><<<grid, block, 0, stream>>>(B32, W_fp8, k_dim, n_dim, nt_off);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

// Batched EXL3 trellis reconstruction directly to row-major FP8 E4M3 W_fp8[B, N, K]
// (col-major [K, N] with strided batch offset N * K for cublasLtMatmul TN).
// Grid: (ntiles, (ktiles + 3) / 4, B), block: 128.
template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_fp8_batch_kernel(
    const void* const* __restrict__ d_trellis_arr,
    const int32_t* __restrict__ d_batch_eids,
    __nv_fp8_e4m3* __restrict__ W_fp8_base,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int KT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = (int)blockIdx.x;
    const int kt_base = (int)blockIdx.y * KT_PER_BLK;
    const int kt = kt_base + warp_id;
    const int b = (int)blockIdx.z;
    const int ntiles = n_dim >> 4;
    const int ktiles = k_dim >> 4;

    const int32_t eid = d_batch_eids[b];
    const uint32_t* B32 = (const uint32_t*)d_trellis_arr[eid];
    __nv_fp8_e4m3* W_fp8 = W_fp8_base + (size_t)b * (size_t)n_dim * (size_t)k_dim;

    alignas(16) __shared__ __nv_fp8_e4m3 sh_w[16][64];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 5 ? KT_PER_BLK : 1][bits > 5 ? 64 : 1];

    if (kt < ktiles) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * TILE_U32;
        half2 f0[2], f1[2];
        if constexpr (bits <= 4) {
            uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
            es_dq_shfl<bits, cb>(wl, lane, f0, f1);
        } else if constexpr (bits == 5) {
            uint32_t wl = __ldcs(tp + lane);
            uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
            es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
        } else {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            if (lane + 32 < TILE_U32) {
                sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            }
            __syncwarp();
            es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane << 3, f0, f1);
        }

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_k = warp_id * 16;

        __nv_fp8x2_e4m3 p00(f0[0]), p01(f0[1]), p10(f1[0]), p11(f1[1]);
        uint32_t u00 = p00.__x;
        uint32_t u01 = p01.__x;
        uint32_t u10 = p10.__x;
        uint32_t u11 = p11.__x;
        uint32_t hi00 = __shfl_down_sync(0xffffffffu, u00, 1);
        uint32_t hi01 = __shfl_down_sync(0xffffffffu, u01, 1);
        uint32_t hi10 = __shfl_down_sync(0xffffffffu, u10, 1);
        uint32_t hi11 = __shfl_down_sync(0xffffffffu, u11, 1);
        if ((kl & 1) == 0) {
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl    ]) = u00 | (hi00 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl + 8]) = u01 | (hi01 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl    ]) = u10 | (hi10 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl + 8]) = u11 | (hi11 << 16);
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        const int r = threadIdx.x >> 2;
        const int c16 = threadIdx.x & 3;
        const int kt_w = kt_base + c16;
        if (kt_w < ktiles) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c16 * 16]);
            *reinterpret_cast<uint4*>(
                W_fp8 + (size_t)(nt * 16 + r) * k_dim + (size_t)kt_w * 16) = v;
        }
    }
}

template <int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_fp8_batch_mixed_kernel(
    const void* const* __restrict__ d_trellis_arr,
    const int32_t* __restrict__ d_batch_eids,
    const uint8_t* __restrict__ d_bpw,
    __nv_fp8_e4m3* __restrict__ W_fp8_base,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int KT_PER_BLK = 4;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = (int)blockIdx.x;
    const int kt_base = (int)blockIdx.y * KT_PER_BLK;
    const int kt = kt_base + warp_id;
    const int b = (int)blockIdx.z;
    const int ntiles = n_dim >> 4;
    const int ktiles = k_dim >> 4;

    const int32_t eid = d_batch_eids[b];
    const int ebits = (int)d_bpw[eid];
    const uint32_t* B32 = (const uint32_t*)d_trellis_arr[eid];
    __nv_fp8_e4m3* W_fp8 = W_fp8_base + (size_t)b * (size_t)n_dim * (size_t)k_dim;

    alignas(16) __shared__ __nv_fp8_e4m3 sh_w[16][64];
    __shared__ uint32_t sh_tile[KT_PER_BLK][64];

    if (kt < ktiles) {
        const int tile_u32 = 8 * ebits;
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * tile_u32;
        half2 f0[2], f1[2];
        switch (ebits) {
            case 1: {
                uint32_t wl = (lane < 8) ? __ldcs(tp + lane) : 0u;
                es_dq_shfl<1, cb>(wl, lane, f0, f1);
                break;
            }
            case 2: {
                uint32_t wl = (lane < 16) ? __ldcs(tp + lane) : 0u;
                es_dq_shfl<2, cb>(wl, lane, f0, f1);
                break;
            }
            case 3: {
                uint32_t wl = (lane < 24) ? __ldcs(tp + lane) : 0u;
                es_dq_shfl<3, cb>(wl, lane, f0, f1);
                break;
            }
            case 4: {
                uint32_t wl = __ldcs(tp + lane);
                es_dq_shfl<4, cb>(wl, lane, f0, f1);
                break;
            }
            case 5: {
                uint32_t wl = __ldcs(tp + lane);
                uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
                es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
                break;
            }
            case 6: {
                sh_tile[warp_id][lane] = __ldcs(tp + lane);
                if (lane + 32 < 48) sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
                __syncwarp();
                es_dq_dispatch<6, cb>(sh_tile[warp_id], lane << 3, f0, f1);
                break;
            }
            case 7: {
                sh_tile[warp_id][lane] = __ldcs(tp + lane);
                if (lane + 32 < 56) sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
                __syncwarp();
                es_dq_dispatch<7, cb>(sh_tile[warp_id], lane << 3, f0, f1);
                break;
            }
            default: {
                sh_tile[warp_id][lane] = __ldcs(tp + lane);
                sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
                __syncwarp();
                es_dq_dispatch<8, cb>(sh_tile[warp_id], lane << 3, f0, f1);
                break;
            }
        }

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_k = warp_id * 16;

        __nv_fp8x2_e4m3 p00(f0[0]), p01(f0[1]), p10(f1[0]), p11(f1[1]);
        uint32_t u00 = p00.__x;
        uint32_t u01 = p01.__x;
        uint32_t u10 = p10.__x;
        uint32_t u11 = p11.__x;
        uint32_t hi00 = __shfl_down_sync(0xffffffffu, u00, 1);
        uint32_t hi01 = __shfl_down_sync(0xffffffffu, u01, 1);
        uint32_t hi10 = __shfl_down_sync(0xffffffffu, u10, 1);
        uint32_t hi11 = __shfl_down_sync(0xffffffffu, u11, 1);
        if ((kl & 1) == 0) {
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl    ]) = u00 | (hi00 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl + 8]) = u01 | (hi01 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl    ]) = u10 | (hi10 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl + 8]) = u11 | (hi11 << 16);
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        const int r = threadIdx.x >> 2;
        const int c16 = threadIdx.x & 3;
        const int kt_w = kt_base + c16;
        if (kt_w < ktiles) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c16 * 16]);
            *reinterpret_cast<uint4*>(
                W_fp8 + (size_t)(nt * 16 + r) * k_dim + (size_t)kt_w * 16) = v;
        }
    }
}

template <int cb>
static cudaError_t launch_exl3_reconstruct_fp8_batch_bits_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const void* const* d_trellis_arr, const int32_t* d_batch_eids,
    __nv_fp8_e4m3* W_fp8_base, int32_t k_dim, int32_t n_dim, int32_t bits,
    const uint8_t* d_bpw)
{
    if (bits == 0) {
        if (!d_bpw) return cudaErrorInvalidValue;
        exl3_reconstruct_fp8_batch_mixed_kernel<cb><<<grid, block, 0, stream>>>(
            d_trellis_arr, d_batch_eids, d_bpw, W_fp8_base, k_dim, n_dim);
        return cudaGetLastError();
    }
    switch (bits) {
        case 1: exl3_reconstruct_fp8_batch_kernel<1, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        case 2: exl3_reconstruct_fp8_batch_kernel<2, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        case 3: exl3_reconstruct_fp8_batch_kernel<3, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        case 4: exl3_reconstruct_fp8_batch_kernel<4, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        case 5: exl3_reconstruct_fp8_batch_kernel<5, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        case 6: exl3_reconstruct_fp8_batch_kernel<6, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        case 7: exl3_reconstruct_fp8_batch_kernel<7, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        case 8: exl3_reconstruct_fp8_batch_kernel<8, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp8_base, k_dim, n_dim); return cudaGetLastError();
        default: return cudaErrorInvalidValue;
    }
}

struct PrefillCublasLtApi {
    using CreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
    using DescCreateFn = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using DescSetAttrFn = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using DescDestroyFn = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using LayoutCreateFn = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using LayoutDestroyFn = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using PrefCreateFn = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using PrefSetAttrFn = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using PrefDestroyFn = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using HeuristicFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using MatmulFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        const void*, cublasLtMatrixLayout_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        void*, cublasLtMatrixLayout_t,
        const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    CreateFn create = nullptr;
    DescCreateFn desc_create = nullptr;
    DescSetAttrFn desc_set_attr = nullptr;
    DescDestroyFn desc_destroy = nullptr;
    LayoutCreateFn layout_create = nullptr;
    LayoutDestroyFn layout_destroy = nullptr;
    PrefCreateFn pref_create = nullptr;
    PrefSetAttrFn pref_set_attr = nullptr;
    PrefDestroyFn pref_destroy = nullptr;
    HeuristicFn get_heuristic = nullptr;
    MatmulFn matmul = nullptr;
    bool ready = false;
};

static const PrefillCublasLtApi& get_prefill_cublaslt_api() {
    static PrefillCublasLtApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        auto resolve = [](void* handle, const char* sym) -> void* {
            void* p = dlsym(RTLD_DEFAULT, sym);
            if (!p && handle) p = dlsym(handle, sym);
            return p;
        };
        void* dl = nullptr;
        if (!dlsym(RTLD_DEFAULT, "cublasLtMatmul")) {
            dl = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        }
        api.create         = reinterpret_cast<PrefillCublasLtApi::CreateFn>(resolve(dl, "cublasLtCreate"));
        api.desc_create    = reinterpret_cast<PrefillCublasLtApi::DescCreateFn>(resolve(dl, "cublasLtMatmulDescCreate"));
        api.desc_set_attr  = reinterpret_cast<PrefillCublasLtApi::DescSetAttrFn>(resolve(dl, "cublasLtMatmulDescSetAttribute"));
        api.desc_destroy   = reinterpret_cast<PrefillCublasLtApi::DescDestroyFn>(resolve(dl, "cublasLtMatmulDescDestroy"));
        api.layout_create  = reinterpret_cast<PrefillCublasLtApi::LayoutCreateFn>(resolve(dl, "cublasLtMatrixLayoutCreate"));
        api.layout_destroy = reinterpret_cast<PrefillCublasLtApi::LayoutDestroyFn>(resolve(dl, "cublasLtMatrixLayoutDestroy"));
        api.pref_create    = reinterpret_cast<PrefillCublasLtApi::PrefCreateFn>(resolve(dl, "cublasLtMatmulPreferenceCreate"));
        api.pref_set_attr  = reinterpret_cast<PrefillCublasLtApi::PrefSetAttrFn>(resolve(dl, "cublasLtMatmulPreferenceSetAttribute"));
        api.pref_destroy   = reinterpret_cast<PrefillCublasLtApi::PrefDestroyFn>(resolve(dl, "cublasLtMatmulPreferenceDestroy"));
        api.get_heuristic  = reinterpret_cast<PrefillCublasLtApi::HeuristicFn>(resolve(dl, "cublasLtMatmulAlgoGetHeuristic"));
        api.matmul         = reinterpret_cast<PrefillCublasLtApi::MatmulFn>(resolve(dl, "cublasLtMatmul"));
        api.ready = api.create && api.desc_create && api.desc_set_attr && api.desc_destroy &&
                    api.layout_create && api.layout_destroy && api.pref_create && api.pref_set_attr &&
                    api.pref_destroy && api.get_heuristic && api.matmul;
    });
    return api;
}

static bool run_prefill_fp8_matmul_ldc(
    const void* w_fp8_nk,
    const void* x_fp8_rk,
    void* y_f16_rn,
    const float* d_scale_w,
    const float* d_scale_x,
    int32_t rows,
    int32_t k_dim,
    int32_t n_chunk,
    int32_t ldc,
    cudaStream_t stream)
{
    if (n_chunk == ldc) {
        return es_internal::run_cublaslt_fp8_matmul(
            w_fp8_nk, x_fp8_rk, y_f16_rn, d_scale_w, d_scale_x, rows, k_dim, n_chunk, stream);
    }
    const PrefillCublasLtApi& api = get_prefill_cublaslt_api();
    if (!api.ready) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    cublasLtHandle_t lt_h = nullptr;
    void* ws_ptr = nullptr;
    size_t ws_bytes = 0;
    static std::mutex ws_mu;
    static cublasLtHandle_t handles[16] = {};
    static cudaStream_t ws_streams[16][kI8PrefillMaxStreams] = {};
    static bool ws_valid[16][kI8PrefillMaxStreams] = {};
    static void* ws_ptrs[16][kI8PrefillMaxStreams] = {};
    static size_t ws_caps[16][kI8PrefillMaxStreams] = {};
    {
        std::lock_guard<std::mutex> lock(ws_mu);
        lt_h = handles[dev];
        if (!lt_h) {
            if (api.create(&lt_h) != CUBLAS_STATUS_SUCCESS) return false;
            handles[dev] = lt_h;
        }
        int ws_slot = -1;
        for (int i = 0; i < kI8PrefillMaxStreams; ++i) {
            if (ws_valid[dev][i] && ws_streams[dev][i] == stream) {
                ws_slot = i;
                break;
            }
        }
        if (ws_slot < 0) {
            for (int i = 0; i < kI8PrefillMaxStreams; ++i) {
                if (!ws_valid[dev][i]) {
                    ws_valid[dev][i] = true;
                    ws_streams[dev][i] = stream;
                    ws_slot = i;
                    break;
                }
            }
        }
        if (ws_slot >= 0) {
            if (!ws_ptrs[dev][ws_slot]) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                                  cap_status != cudaStreamCaptureStatusNone);
                if (!capturing) {
                    size_t want = 32ULL * 1024ULL * 1024ULL;
                    void* p = nullptr;
                    if (cudaMalloc(&p, want) == cudaSuccess) {
                        ws_ptrs[dev][ws_slot] = p;
                        ws_caps[dev][ws_slot] = want;
                    }
                }
            }
            ws_ptr = ws_ptrs[dev][ws_slot];
            ws_bytes = ws_caps[dev][ws_slot];
        }
    }

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    auto cleanup = [&]() {
        if (pref) api.pref_destroy(pref);
        if (c_desc) api.layout_destroy(c_desc);
        if (b_desc) api.layout_destroy(b_desc);
        if (a_desc) api.layout_destroy(a_desc);
        if (op_desc) api.desc_destroy(op_desc);
    };
    if (api.desc_create(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        cleanup(); return false;
    }
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    int8_t fast_accum = 1;
    const void* sa_p = (const void*)d_scale_w;
    const void* sb_p = (const void*)d_scale_x;
    if (api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
        api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
        api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_p, sizeof(sa_p)) != CUBLAS_STATUS_SUCCESS ||
        api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_p, sizeof(sb_p)) != CUBLAS_STATUS_SUCCESS ||
        api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) {
        cleanup(); return false;
    }
    if (api.layout_create(&a_desc, CUDA_R_8F_E4M3, (uint64_t)k_dim, (uint64_t)n_chunk, (int64_t)k_dim) != CUBLAS_STATUS_SUCCESS ||
        api.layout_create(&b_desc, CUDA_R_8F_E4M3, (uint64_t)k_dim, (uint64_t)rows, (int64_t)k_dim) != CUBLAS_STATUS_SUCCESS ||
        api.layout_create(&c_desc, CUDA_R_16F, (uint64_t)n_chunk, (uint64_t)rows, (int64_t)ldc) != CUBLAS_STATUS_SUCCESS) {
        cleanup(); return false;
    }

    struct PrefillLtAlgoEntry {
        int dev = -1;
        int32_t rows = 0;
        int32_t k_dim = 0;
        int32_t n_chunk = 0;
        int32_t ldc = 0;
        size_t ws_bytes = 0;
        cublasLtMatmulAlgo_t algo = {};
        bool valid = false;
    };
    static std::mutex algo_mu;
    static PrefillLtAlgoEntry algo_cache[32];
    const uint32_t slot = (((uint32_t)rows * 2654435761u) ^ ((uint32_t)k_dim * 2246822519u) ^
                           ((uint32_t)n_chunk * 3266489917u) ^ ((uint32_t)ldc * 668265263u) ^
                           ((uint32_t)(ws_bytes >> 12) * 374761393u) ^
                           (uint32_t)dev) & 31u;

    cublasLtMatmulAlgo_t algo = {};
    bool have_algo = false;
    {
        std::lock_guard<std::mutex> lock(algo_mu);
        const PrefillLtAlgoEntry& e = algo_cache[slot];
        if (e.valid && e.dev == dev && e.rows == rows && e.k_dim == k_dim &&
            e.n_chunk == n_chunk && e.ldc == ldc && e.ws_bytes == ws_bytes) {
            algo = e.algo;
            have_algo = true;
        }
    }

    if (!have_algo) {
        if (api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        uint64_t max_ws = (uint64_t)ws_bytes;
        if (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        cublasLtMatmulHeuristicResult_t heur = {};
        int returned = 0;
        cublasStatus_t st = api.get_heuristic(lt_h, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
        if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            cleanup(); return false;
        }
        algo = heur.algo;
        std::lock_guard<std::mutex> lock(algo_mu);
        algo_cache[slot] = {dev, rows, k_dim, n_chunk, ldc, ws_bytes, algo, true};
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st;
    {
        std::lock_guard<std::mutex> lock(ws_mu);
        st = api.matmul(
            lt_h, op_desc, &alpha, w_fp8_nk, a_desc, x_fp8_rk, b_desc, &beta,
            y_f16_rn, c_desc, y_f16_rn, c_desc, &algo, ws_ptr, ws_bytes, stream);
    }
    cleanup();
    return st == CUBLAS_STATUS_SUCCESS;
}

// Fast dense EXL3 prefill path for rows >= 32 and bpw=2..6:
// Routes through Blackwell FP8 E4M3 cublasLtMatmul (with N-tiling when k*n > recon cap),
// falling back to FP16 cublasGemmEx (CUBLAS_COMPUTE_32F) on sm_89 or unsupported shapes.
static bool try_exl3_dense_prefill_fast(
    int32_t bits,
    cudaStream_t stream,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    cudaError_t* out_err)
{
    if (rows < 32 || bits < 2 || bits > 6 || (k_dim & 15) != 0 || (n_dim & 15) != 0) {
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }

    const size_t recon_max = es_internal::get_recon_f16_max_bytes();
    const int32_t ktiles = k_dim >> 4;

    if (device_prefers_int8_prefill_impl()) {
        if (run_exl3_int8_tc_prefill(bits, cb, A, B32, Y, rows, k_dim, n_dim, nullptr, stream, out_err)) {
            return true;
        }
    }

    static int prefill_fp8_env = -1;
    if (prefill_fp8_env < 0) {
        const char* env = getenv("EXL3_PREFILL_FP8");
        prefill_fp8_env = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    }

    if (prefill_fp8_env && es_internal::device_supports_fp8_prefill()) {
        uint32_t* d_fp8_scales = es_internal::get_fp8_scale_buf(stream);
        const size_t x_elems = (size_t)rows * (size_t)k_dim;
        void* x_fp8 = d_fp8_scales ? es_internal::get_fp8_x_scratch(x_elems, stream) : nullptr;
        size_t max_n_chunk = (recon_max / (size_t)k_dim) & ~15ULL;
        if (max_n_chunk > (size_t)n_dim) max_n_chunk = (size_t)n_dim;
        void* w_fp8 = (x_fp8 && max_n_chunk >= 16)
            ? (void*)es_internal::get_recon_f16_scratch((size_t)k_dim * max_n_chunk, stream)
            : nullptr;

        if (d_fp8_scales && x_fp8 && w_fp8) {
            cudaError_t err = cudaMemsetAsync(d_fp8_scales, 0, sizeof(uint32_t), stream);
            if (err == cudaSuccess) {
                err = es_internal::launch_exl3_f16_absmax(A, x_elems, d_fp8_scales, stream);
            }
            if (err == cudaSuccess) {
                err = es_internal::launch_exl3_f16_to_fp8_e4m3(A, x_fp8, x_elems, d_fp8_scales, stream);
            }
            if (err != cudaSuccess) {
                *out_err = err;
                return true;
            }

            const float* d_scale_x = reinterpret_cast<const float*>(d_fp8_scales) + 1;
            const float* d_scale_w = reinterpret_cast<const float*>(d_fp8_scales) + 2;
            constexpr int KT_PER_BLK = 4;
            bool all_ok = true;
            for (int32_t n_off = 0; n_off < n_dim; n_off += (int32_t)max_n_chunk) {
                int32_t n_chunk = n_dim - n_off;
                if (n_chunk > (int32_t)max_n_chunk) n_chunk = (int32_t)max_n_chunk;
                int32_t nt_off = n_off >> 4;
                int32_t nt_chunk = n_chunk >> 4;
                dim3 recon_grid((unsigned)nt_chunk, (unsigned)((ktiles + KT_PER_BLK - 1) / KT_PER_BLK), 1);
                __nv_fp8_e4m3* dst_w = reinterpret_cast<__nv_fp8_e4m3*>(w_fp8);
                switch (bits) {
                    case 2: err = launch_exl3_reconstruct_fp8_cb<2>(recon_grid, dim3(128, 1, 1), stream, B32, dst_w, k_dim, n_dim, cb, nt_off); break;
                    case 3: err = launch_exl3_reconstruct_fp8_cb<3>(recon_grid, dim3(128, 1, 1), stream, B32, dst_w, k_dim, n_dim, cb, nt_off); break;
                    case 4: err = launch_exl3_reconstruct_fp8_cb<4>(recon_grid, dim3(128, 1, 1), stream, B32, dst_w, k_dim, n_dim, cb, nt_off); break;
                    case 5: err = launch_exl3_reconstruct_fp8_cb<5>(recon_grid, dim3(128, 1, 1), stream, B32, dst_w, k_dim, n_dim, cb, nt_off); break;
                    case 6: err = launch_exl3_reconstruct_fp8_cb<6>(recon_grid, dim3(128, 1, 1), stream, B32, dst_w, k_dim, n_dim, cb, nt_off); break;
                    default: err = cudaErrorInvalidValue; break;
                }
                if (err != cudaSuccess) {
                    *out_err = err;
                    return true;
                }
                if (!run_prefill_fp8_matmul_ldc(
                        w_fp8, x_fp8, (void*)(Y + n_off), d_scale_w, d_scale_x,
                        rows, k_dim, n_chunk, n_dim, stream)) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                *out_err = cudaSuccess;
                return true;
            }
        }
    }

    // FP16 cuBLAS fallback (sm_89 or FP8 unsupported shape), with N-tiling if needed.
    cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(stream);
    size_t max_n_chunk_f16 = (recon_max / ((size_t)k_dim * sizeof(half))) & ~15ULL;
    if (max_n_chunk_f16 > (size_t)n_dim) max_n_chunk_f16 = (size_t)n_dim;
    half* w_f16 = (cublas_h && max_n_chunk_f16 >= 16)
        ? es_internal::get_recon_f16_scratch((size_t)k_dim * max_n_chunk_f16 * sizeof(half), stream)
        : nullptr;
    if (cublas_h && w_f16) {
        constexpr int NT_PER_BLK = 4;
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (int32_t n_off = 0; n_off < n_dim; n_off += (int32_t)max_n_chunk_f16) {
            int32_t n_chunk = n_dim - n_off;
            if (n_chunk > (int32_t)max_n_chunk_f16) n_chunk = (int32_t)max_n_chunk_f16;
            int32_t nt_off = n_off >> 4;
            int32_t nt_chunk = n_chunk >> 4;
            dim3 recon_grid((unsigned)((nt_chunk + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1);
            cudaError_t err = gemv_prefill_internal::launch_exl3_reconstruct_bits_ext(
                recon_grid, dim3(128, 1, 1), stream,
                B32, w_f16, n_dim, bits, cb, nt_off, n_chunk);
            if (err != cudaSuccess) {
                *out_err = err;
                return true;
            }
            cublasStatus_t cst = cublasGemmEx(
                cublas_h,
                CUBLAS_OP_N, CUBLAS_OP_N,
                n_chunk, rows, k_dim,
                &alpha,
                w_f16, CUDA_R_16F, n_chunk,
                A, CUDA_R_16F, k_dim,
                &beta,
                Y + n_off, CUDA_R_16F, n_dim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cst != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
        }
        *out_err = cudaSuccess;
        return true;
    }
    return false;
}

}  // namespace

namespace gemv_prefill_internal {

bool try_exl3_dense_prefill_fast_ext(
    int32_t bits,
    cudaStream_t stream,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    cudaError_t* out_err)
{
    return ::try_exl3_dense_prefill_fast(bits, stream, A, B32, Y, rows, k_dim, n_dim, cb, out_err);
}

}  // namespace gemv_prefill_internal

namespace es_internal {

bool device_prefers_int8_prefill() {
    return ::device_prefers_int8_prefill_impl();
}

bool try_exl3_int8_tc_prefill(
    int32_t bits, int32_t cb,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    const int32_t* d_row_exp,
    cudaStream_t stream, cudaError_t* out_err)
{
    return ::run_exl3_int8_tc_prefill(
        bits, cb, A, B32, Y, rows, k_dim, n_dim, d_row_exp, stream, out_err);
}

int32_t* get_exl3_row_pow2_exp_scratch(int32_t rows, cudaStream_t stream) {
    return ::get_row_pow2_exp_buf(rows, stream);
}



cudaError_t launch_exl3_reconstruct_fp8_batch_bits(
    int32_t cb,
    dim3 grid, dim3 block, cudaStream_t stream,
    const void* const* d_trellis_arr, const int32_t* d_batch_eids,
    void* W_fp8_base, int32_t k_dim, int32_t n_dim, int32_t bits,
    const uint8_t* d_bpw)
{
    __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(W_fp8_base);
    switch (cb) {
        case 0: return ::launch_exl3_reconstruct_fp8_batch_bits_cb<0>(grid, block, stream, d_trellis_arr, d_batch_eids, dst, k_dim, n_dim, bits, d_bpw);
        case 1: return ::launch_exl3_reconstruct_fp8_batch_bits_cb<1>(grid, block, stream, d_trellis_arr, d_batch_eids, dst, k_dim, n_dim, bits, d_bpw);
        case 2: return ::launch_exl3_reconstruct_fp8_batch_bits_cb<2>(grid, block, stream, d_trellis_arr, d_batch_eids, dst, k_dim, n_dim, bits, d_bpw);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_exl3_reconstruct_fp8_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, void* W_fp8, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb)
{
    __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(W_fp8);
    switch (bits) {
        case 1: return ::launch_exl3_reconstruct_fp8_cb<1>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        case 2: return ::launch_exl3_reconstruct_fp8_cb<2>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        case 3: return ::launch_exl3_reconstruct_fp8_cb<3>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        case 4: return ::launch_exl3_reconstruct_fp8_cb<4>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        case 5: return ::launch_exl3_reconstruct_fp8_cb<5>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        case 6: return ::launch_exl3_reconstruct_fp8_cb<6>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        case 7: return ::launch_exl3_reconstruct_fp8_cb<7>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        case 8: return ::launch_exl3_reconstruct_fp8_cb<8>(grid, block, stream, B32, dst, k_dim, n_dim, cb);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace es_internal
