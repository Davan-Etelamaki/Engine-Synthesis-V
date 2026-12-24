#include "gemv_dense_common.cuh"
#include <mutex>

using namespace gemv_dense_internal;

namespace {

constexpr size_t kBf16MrSplitKCap = 1048576;  // 4 MiB per-stream scratch
constexpr size_t kBf16MrSplitKMaxTiles = 1024;
constexpr int kBf16MrMaxStreams = 16;

struct Bf16MrSplitKSlot {
    cudaStream_t stream = nullptr;
    float* buf = nullptr;
    uint32_t* tickets = nullptr;
    bool valid = false;
};

static bool get_bf16_mr_splitk_scratch(
    cudaStream_t stream, float** out_buf, uint32_t** out_tickets)
{
    *out_buf = nullptr;
    if (out_tickets) *out_tickets = nullptr;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess || dev < 0 || dev >= 16) {
        fprintf(stderr, "[gemv_dense] cudaGetDevice failed (dev=%d): %s\n",
                dev, cudaGetErrorString(err));
        return false;
    }
    static std::mutex s_mu;
    static Bf16MrSplitKSlot s_slots[16][kBf16MrMaxStreams];
    std::lock_guard<std::mutex> lock(s_mu);

    int free_idx = -1;
    for (int i = 0; i < kBf16MrMaxStreams; ++i) {
        Bf16MrSplitKSlot& slot = s_slots[dev][i];
        if (slot.valid && slot.stream == stream) {
            *out_buf = slot.buf;
            if (out_tickets) *out_tickets = slot.tickets;
            return true;
        }
        if (!slot.valid && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) {
        fprintf(stderr, "[gemv_dense] bf16_mr split-K stream slot table full (max=%d, dev=%d)\n",
                kBf16MrMaxStreams, dev);
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    err = cudaStreamIsCapturing(stream, &cap);
    if (err != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        if (err != cudaSuccess) (void)cudaGetLastError();
        fprintf(stderr, "[gemv_dense] refusing bf16_mr split-K cudaMalloc during capture (dev=%d, status=%d, err=%s)\n",
                dev, (int)cap, cudaGetErrorString(err));
        return false;
    }
    float* buf = nullptr;
    uint32_t* tickets = nullptr;
    const size_t buf_bytes = kBf16MrSplitKCap * sizeof(float);
    const size_t tkt_bytes = kBf16MrSplitKMaxTiles * sizeof(uint32_t);
    err = cudaMalloc(&buf, buf_bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "[gemv_dense] cudaMalloc(bf16_mr_splitk_buf, %zu) failed: %s\n",
                buf_bytes, cudaGetErrorString(err));
        return false;
    }
    err = cudaMalloc(&tickets, tkt_bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(buf);
        fprintf(stderr, "[gemv_dense] cudaMalloc(bf16_mr_splitk_tickets, %zu) failed: %s\n",
                tkt_bytes, cudaGetErrorString(err));
        return false;
    }
    err = cudaMemsetAsync(tickets, 0, tkt_bytes, stream);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(tickets);
        cudaFree(buf);
        fprintf(stderr, "[gemv_dense] cudaMemsetAsync(bf16_mr_splitk_tickets) failed: %s\n",
                cudaGetErrorString(err));
        return false;
    }
    s_slots[dev][free_idx] = {stream, buf, tickets, true};
    *out_buf = buf;
    if (out_tickets) *out_tickets = tickets;
    return true;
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

static int choose_bf16_mr_split_k(
    int32_t n_tiles, int32_t rows, int32_t k_dim, size_t elems_per_split,
    cudaStream_t stream, float** out_buf, uint32_t** out_tickets = nullptr)
{
    *out_buf = nullptr;
    if (out_tickets) *out_tickets = nullptr;
    const int num_sms = get_device_sm_count();
    const int split_target = (num_sms >= 160 && num_sms < 256) ? 256 : num_sms;
    if (n_tiles <= 0 || n_tiles >= split_target || k_dim < 256) return 1;
    if (out_tickets && (size_t)n_tiles > kBf16MrSplitKMaxTiles) return 1;
    const int want = (split_target + n_tiles - 1) / n_tiles;
    int split_k = 1;
    if (want >= 8 && k_dim >= 1024) split_k = 8;
    else if (want >= 4 && k_dim >= 512) split_k = 4;
    else if ((want >= 2 && k_dim >= 256) || (n_tiles < split_target && k_dim >= 2048)) split_k = 2;
    while (split_k > 1 && (size_t)split_k * elems_per_split > kBf16MrSplitKCap) {
        split_k >>= 1;
    }
    if (split_k > 1) {
        float* buf = nullptr;
        uint32_t* tickets = nullptr;
        if (!get_bf16_mr_splitk_scratch(stream, &buf, out_tickets ? &tickets : nullptr)) {
            return -1;
        }
        *out_buf = buf;
        if (out_tickets) *out_tickets = tickets;
    }
    return split_k;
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
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int SPLIT_K>
__global__ __launch_bounds__(256)
void gemv_dense_f16_splitk_finalize_kernel(
    const float* __restrict__ partials, half* __restrict__ y, int n_dim)
{
    const int col = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    if (col < n_dim) {
        float sum = 0.f;
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            sum += partials[(size_t)sk * n_dim + col];
        }
        y[col] = __float2half(sum);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int MAX_ROWS>
__global__ __launch_bounds__(128)
void gemv_dense_f16_dual_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w_a, half* __restrict__ y_a, int32_t n_a,
    const half* __restrict__ w_b, half* __restrict__ y_b, int32_t n_b,
    int32_t rows, int32_t k_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    const int col_g = (int)blockIdx.x;
    const bool is_b = (col_g >= n_a);
    const int col = is_b ? (col_g - n_a) : col_g;
    const int n_cur = is_b ? n_b : n_a;
    if (col >= n_cur) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const half* wr = (is_b ? w_b : w_a) + (size_t)col * k_dim;
    float acc[MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) acc[r] = 0.0f;

    if ((k_dim & 7) == 0 && (((uintptr_t)x | (uintptr_t)wr) & 15) == 0) {
        for (int k = (int)threadIdx.x * 8; k < k_dim; k += 128 * 8) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[i] = __half22float2(wp[i]);
            }
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)r * k_dim + k);
                    const half2* xp = reinterpret_cast<const half2*>(&xv);
                    float a = acc[r];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf = __half22float2(xp[i]);
                        a = fmaf(xf.x, wf[i].x, a);
                        a = fmaf(xf.y, wf[i].y, a);
                    }
                    acc[r] = a;
                }
            }
        }
    } else {
        for (int k = (int)threadIdx.x; k < k_dim; k += 128) {
            const float wf = __half2float(wr[k]);
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    acc[r] = fmaf(__half2float(x[(size_t)r * k_dim + k]), wf, acc[r]);
                }
            }
        }
    }

    __shared__ float sh_w[MAX_ROWS][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r < rows) {
            float a = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_xor_sync(0xffffffffu, a, off);
            }
            if (lane == 0) sh_w[r][warp] = a;
        }
    }
    __syncthreads();

    if ((int)threadIdx.x < rows) {
        const int r = (int)threadIdx.x;
        float sum = sh_w[r][0] + sh_w[r][1] + sh_w[r][2] + sh_w[r][3];
        half* y = is_b ? y_b : y_a;
        y[(size_t)r * n_cur + col] = __float2half_rn(sum);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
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
    if (threadIdx.x == 0 && threadIdx.y == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int MAX_ROWS>
__global__ __launch_bounds__(256, 4)
void gemv_dense_f16_mr_kernel(
    const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ y,
    int32_t rows, int32_t k_dim, int32_t n_dim)
{
    const int col = (int)blockIdx.x * 8 + (int)threadIdx.y;
    const int lane = (int)threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    if (col < n_dim) {
        const uint4* w_v = reinterpret_cast<const uint4*>(w + (size_t)col * (size_t)k_dim);
        const int k_vec = k_dim >> 3;
        float acc[MAX_ROWS];
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) acc[r] = 0.0f;
        for (int kv = lane; kv < k_vec; kv += 32) {
            const uint4 wv = __ldg(w_v + kv);
            const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
            const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
            const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
            const uint4* x_ptr = reinterpret_cast<const uint4*>(x) + kv;
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    const uint4 xv = *x_ptr;
                    float a = acc[r];
                    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                    a = fmaf(x0.x, w0.x, a);
                    a = fmaf(x0.y, w0.y, a);
                    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                    a = fmaf(x1.x, w1.x, a);
                    a = fmaf(x1.y, w1.y, a);
                    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                    a = fmaf(x2.x, w2.x, a);
                    a = fmaf(x2.y, w2.y, a);
                    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                    a = fmaf(x3.x, w3.x, a);
                    a = fmaf(x3.y, w3.y, a);
                    acc[r] = a;
                }
                x_ptr += k_vec;
            }
        }
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < rows) {
                float a = acc[r];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                }
                if (lane == 0) {
                    y[(size_t)r * (size_t)n_dim + col] = __float2half_rn(a);
                }
            }
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0 && threadIdx.y == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int MAX_ROWS>
__global__ __launch_bounds__(256, 4)
void gemv_dense_f16_dual_w8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w_a, half* __restrict__ y_a, int32_t n_a,
    const half* __restrict__ w_b, half* __restrict__ y_b, int32_t n_b,
    int32_t rows, int32_t k_dim)
{
    const int col = (int)blockIdx.x * 8 + (int)threadIdx.y;
    const int lane = (int)threadIdx.x;
    const int total_n = n_a + n_b;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    if (col < total_n) {
        const bool is_b = (col >= n_a);
        const int local_col = is_b ? (col - n_a) : col;
        const uint4* w_v = reinterpret_cast<const uint4*>((is_b ? w_b : w_a) + (size_t)local_col * (size_t)k_dim);
        half* y_base = is_b ? y_b : y_a;
        const int32_t y_stride = is_b ? n_b : n_a;
        const int k_vec = k_dim >> 3;
        float acc[MAX_ROWS];
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) acc[r] = 0.0f;
        for (int kv = lane; kv < k_vec; kv += 32) {
            const uint4 wv = __ldg(w_v + kv);
            const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
            const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
            const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
            const uint4* x_ptr = reinterpret_cast<const uint4*>(x) + kv;
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    const uint4 xv = *x_ptr;
                    float a = acc[r];
                    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                    a = fmaf(x0.x, w0.x, a);
                    a = fmaf(x0.y, w0.y, a);
                    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                    a = fmaf(x1.x, w1.x, a);
                    a = fmaf(x1.y, w1.y, a);
                    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                    a = fmaf(x2.x, w2.x, a);
                    a = fmaf(x2.y, w2.y, a);
                    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                    a = fmaf(x3.x, w3.x, a);
                    a = fmaf(x3.y, w3.y, a);
                    acc[r] = a;
                }
                x_ptr += k_vec;
            }
        }
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < rows) {
                float a = acc[r];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                }
                if (lane == 0) {
                    y_base[(size_t)r * (size_t)y_stride + local_col] = __float2half_rn(a);
                }
            }
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0 && threadIdx.y == 0) cudaTriggerProgrammaticLaunchCompletion();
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
    const bool active = (col < n_dim && row < rows);
    const __nv_bfloat16* xr = active ? (x + (size_t)row * k_dim) : nullptr;
    const __nv_bfloat16* wr = active ? (w + (size_t)col * k_dim) : nullptr;
    const bool vec8 = active && ((((uintptr_t)xr | (uintptr_t)wr) & 15) == 0) && ((k_dim & 7) == 0);
    int4 wv0 = make_int4(0, 0, 0, 0);
    __nv_bfloat16 w0 = __float2bfloat16(0.0f);
    if (vec8) {
        if ((int)threadIdx.x < (k_dim >> 3)) {
            wv0 = __ldcs(reinterpret_cast<const int4*>(wr) + threadIdx.x);
        }
    } else if (active) {
        if ((int)threadIdx.x < k_dim) {
            w0 = wr[threadIdx.x];
        }
    }
    es_internal::es_pdl_wait();

    if (active) {
        float acc = 0.0f;
        if (vec8) {
            const int4* x4 = reinterpret_cast<const int4*>(xr);
            const int4* w4 = reinterpret_cast<const int4*>(wr);
            const int k8 = k_dim >> 3;
            for (int i = threadIdx.x; i < k8; i += 32) {
                const int4 xv = x4[i];
                const int4 wv = (i == (int)threadIdx.x) ? wv0 : __ldcs(w4 + i);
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
                const __nv_bfloat16 wv = (k == (int)threadIdx.x) ? w0 : wr[k];
                acc = fmaf(__bfloat162float(xr[k]), __bfloat162float(wv), acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) y[(size_t)row * n_dim + col] = __float2bfloat16(acc);
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

template <bool kInt8Lut>
__device__ __forceinline__ void init_weight_lut(float* smem_lut, int tid) {
    if (tid < 256) {
        if constexpr (kInt8Lut) {
            smem_lut[tid] = static_cast<float>(tid < 128 ? tid : tid - 256);
        } else {
            __nv_fp8_e4m3 v;
            v.__x = static_cast<uint8_t>(tid);
            smem_lut[tid] = static_cast<float>(v);
        }
    }
}

template <bool kInt8>
__global__ __launch_bounds__(256)
void quant_bf16_to_fp8_e4m3_rowwise_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ scales_f32,
    int32_t rows_n,
    int32_t cols_k)
{
    es_internal::es_pdl_wait();
    __shared__ float s_amax[8];
    __shared__ float s_scale;

    const int n = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float amax = 0.0f;
    if (n < rows_n) {
        const __nv_bfloat16* row_in = w_bf16 + (size_t)n * (size_t)cols_k;
        for (int k = tid; k < cols_k; k += 256) {
            amax = fmaxf(amax, fabsf(__bfloat162float(row_in[k])));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) s_amax[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? s_amax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            s_scale = fmaxf(v / (kInt8 ? 127.0f : 448.0f), 1e-12f);
        }
    }
    __syncthreads();

    if (n < rows_n) {
        const float scale = s_scale;
        const float inv_scale = 1.0f / scale;
        if (tid == 0) scales_f32[n] = scale;
        const __nv_bfloat16* row_in = w_bf16 + (size_t)n * (size_t)cols_k;
        uint8_t* row_out = w_fp8 + (size_t)n * (size_t)cols_k;
        for (int k = tid; k < cols_k; k += 256) {
            const float val = __bfloat162float(row_in[k]) * inv_scale;
            if constexpr (kInt8) {
                int qi = __float2int_rn(val);
                qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                row_out[k] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            } else {
                const __nv_fp8_e4m3 q(val);
                row_out[k] = q.__x;
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

template <bool kInt8>
__global__ __launch_bounds__(256)
void gemv_dense_bf16_fp8_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ wg_fp8,
    const float* __restrict__ sg_f32,
    const uint8_t* __restrict__ wu_fp8,
    const float* __restrict__ su_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim)
{
    __shared__ float lut[256];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    init_weight_lut<kInt8>(lut, tid);
    __syncthreads();

    const int n = (int)blockIdx.x * 8 + warp;
    const uint8_t* wg_row = nullptr;
    const uint8_t* wu_row = nullptr;
    float sg = 0.0f;
    float su = 0.0f;
    bool vec4 = false;
    uint32_t wg_pre = 0u;
    uint32_t wu_pre = 0u;
    if (n < inter_dim) {
        wg_row = wg_fp8 + (size_t)n * (size_t)k_dim;
        wu_row = wu_fp8 + (size_t)n * (size_t)k_dim;
        sg = sg_f32[n];
        su = su_f32[n];
        vec4 = ((k_dim & 3) == 0) &&
               ((((uintptr_t)wg_row | (uintptr_t)wu_row | (uintptr_t)x_bf16) & 3) == 0);
        if (vec4) {
            if (lane < (k_dim >> 2)) {
                wg_pre = __ldcs(reinterpret_cast<const uint32_t*>(wg_row) + lane);
                wu_pre = __ldcs(reinterpret_cast<const uint32_t*>(wu_row) + lane);
            }
        } else {
            if (lane < k_dim) {
                wg_pre = wg_row[lane];
                wu_pre = wu_row[lane];
            }
        }
    }
    es_internal::es_pdl_wait();

    if (n < inter_dim) {
        for (int r_base = 0; r_base < rows; r_base += 16) {
            const int r_cnt = (rows - r_base < 16) ? (rows - r_base) : 16;
            float acc_g[16];
            float acc_u[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                acc_g[r] = 0.0f;
                acc_u[r] = 0.0f;
            }

            if (vec4) {
                const uint32_t* wg4_ptr = reinterpret_cast<const uint32_t*>(wg_row);
                const uint32_t* wu4_ptr = reinterpret_cast<const uint32_t*>(wu_row);
                const int k4 = k_dim >> 2;
                for (int i = lane; i < k4; i += 32) {
                    const uint32_t wg4 = (i == lane) ? wg_pre : __ldcs(wg4_ptr + i);
                    const uint32_t wu4 = (i == lane) ? wu_pre : __ldcs(wu4_ptr + i);
                    const float g0 = lut[wg4 & 0xffu];
                    const float g1 = lut[(wg4 >> 8) & 0xffu];
                    const float g2 = lut[(wg4 >> 16) & 0xffu];
                    const float g3 = lut[(wg4 >> 24) & 0xffu];
                    const float u0 = lut[wu4 & 0xffu];
                    const float u1 = lut[(wu4 >> 8) & 0xffu];
                    const float u2 = lut[(wu4 >> 16) & 0xffu];
                    const float u3 = lut[(wu4 >> 24) & 0xffu];
                    const int k_off = i << 2;
                    for (int r = 0; r < r_cnt; ++r) {
                        const __nv_bfloat16* xr = x_bf16 + (size_t)(r_base + r) * (size_t)k_dim + k_off;
                        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr));
                        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + 2));
                        acc_g[r] = fmaf(x01.x, g0, acc_g[r]);
                        acc_g[r] = fmaf(x01.y, g1, acc_g[r]);
                        acc_g[r] = fmaf(x23.x, g2, acc_g[r]);
                        acc_g[r] = fmaf(x23.y, g3, acc_g[r]);
                        acc_u[r] = fmaf(x01.x, u0, acc_u[r]);
                        acc_u[r] = fmaf(x01.y, u1, acc_u[r]);
                        acc_u[r] = fmaf(x23.x, u2, acc_u[r]);
                        acc_u[r] = fmaf(x23.y, u3, acc_u[r]);
                    }
                }
            } else {
                for (int k = lane; k < k_dim; k += 32) {
                    const float gv = lut[(k == lane) ? wg_pre : wg_row[k]];
                    const float uv = lut[(k == lane) ? wu_pre : wu_row[k]];
                    for (int r = 0; r < r_cnt; ++r) {
                        const float xv = __bfloat162float(x_bf16[(size_t)(r_base + r) * (size_t)k_dim + k]);
                        acc_g[r] = fmaf(xv, gv, acc_g[r]);
                        acc_u[r] = fmaf(xv, uv, acc_u[r]);
                    }
                }
            }

            for (int r = 0; r < r_cnt; ++r) {
                float gv = acc_g[r];
                float uv = acc_u[r];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    gv += __shfl_xor_sync(0xffffffffu, gv, off);
                    uv += __shfl_xor_sync(0xffffffffu, uv, off);
                }
                if (lane == 0) {
                    const float g = gv * sg;
                    const float u = uv * su;
                    const float silu_g = g / (1.0f + expf(-g));
                    out_bf16[(size_t)(r_base + r) * (size_t)inter_dim + (size_t)n] =
                        __float2bfloat16_rn(silu_g * u);
                }
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

template <bool kInt8>
__global__ __launch_bounds__(256)
void gemv_dense_bf16_fp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ s_f32,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    __shared__ float lut[256];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    init_weight_lut<kInt8>(lut, tid);
    __syncthreads();

    const int n = (int)blockIdx.x * 8 + warp;
    const uint8_t* w_row = nullptr;
    float s = 0.0f;
    bool vec4 = false;
    uint32_t w_pre = 0u;
    if (n < n_dim) {
        w_row = w_fp8 + (size_t)n * (size_t)k_dim;
        s = s_f32[n];
        vec4 = ((k_dim & 3) == 0) &&
               ((((uintptr_t)w_row | (uintptr_t)x_bf16) & 3) == 0);
        if (vec4) {
            if (lane < (k_dim >> 2)) {
                w_pre = __ldcs(reinterpret_cast<const uint32_t*>(w_row) + lane);
            }
        } else {
            if (lane < k_dim) {
                w_pre = w_row[lane];
            }
        }
    }
    es_internal::es_pdl_wait();

    if (n < n_dim) {
        for (int r_base = 0; r_base < rows; r_base += 16) {
            const int r_cnt = (rows - r_base < 16) ? (rows - r_base) : 16;
            float acc[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

            if (vec4) {
                const uint32_t* w4_ptr = reinterpret_cast<const uint32_t*>(w_row);
                const int k4 = k_dim >> 2;
                for (int i = lane; i < k4; i += 32) {
                    const uint32_t w4 = (i == lane) ? w_pre : __ldcs(w4_ptr + i);
                    const float w0 = lut[w4 & 0xffu];
                    const float w1 = lut[(w4 >> 8) & 0xffu];
                    const float w2 = lut[(w4 >> 16) & 0xffu];
                    const float w3 = lut[(w4 >> 24) & 0xffu];
                    const int k_off = i << 2;
                    for (int r = 0; r < r_cnt; ++r) {
                        const __nv_bfloat16* xr = x_bf16 + (size_t)(r_base + r) * (size_t)k_dim + k_off;
                        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr));
                        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + 2));
                        acc[r] = fmaf(x01.x, w0, acc[r]);
                        acc[r] = fmaf(x01.y, w1, acc[r]);
                        acc[r] = fmaf(x23.x, w2, acc[r]);
                        acc[r] = fmaf(x23.y, w3, acc[r]);
                    }
                }
            } else {
                for (int k = lane; k < k_dim; k += 32) {
                    const float wv = lut[(k == lane) ? w_pre : w_row[k]];
                    for (int r = 0; r < r_cnt; ++r) {
                        const float xv = __bfloat162float(x_bf16[(size_t)(r_base + r) * (size_t)k_dim + k]);
                        acc[r] = fmaf(xv, wv, acc[r]);
                    }
                }
            }

            for (int r = 0; r < r_cnt; ++r) {
                float sum = acc[r];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                }
                if (lane == 0) {
                    y_bf16[(size_t)(r_base + r) * (size_t)n_dim + (size_t)n] =
                        __float2bfloat16_rn(sum * s);
                }
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}


}  // namespace

namespace gemv_dense_internal {

int choose_bf16_mr_split_k_ext(
    int n_tiles, int rows, int k_dim, size_t out_elems,
    float** out_buf, uint32_t** out_tickets)
{
    const int sk = choose_bf16_mr_split_k(n_tiles, rows, k_dim, out_elems, nullptr, out_buf, out_tickets);
    return (sk < 0) ? 1 : sk;
}

}  // namespace gemv_dense_internal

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
        if (rows >= 1 && rows <= 16 &&
            (k_dim & 15) == 0 && (n_dim & 15) == 0 &&
            (((uintptr_t)x | (uintptr_t)w) & 15) == 0) {
            float* d_sk_buf = nullptr;
            uint32_t* d_sk_tickets = nullptr;
            const int split_k = choose_bf16_mr_split_k(
                n_dim >> 4, rows, k_dim, (size_t)rows * (size_t)n_dim, cu_stream, &d_sk_buf, &d_sk_tickets);
            if (split_k < 0) return ES_ERR_CUDA;
            cudaError_t err = launch_bf16_mr_dispatch(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y,
                d_sk_buf, d_sk_tickets, rows, k_dim, n_dim, split_k, cu_stream);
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
        cudaError_t err = es_internal::launch_kernel_pdl(
            gemv_dense_bf16_kernel, grid, block, 0, cu_stream,
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y,
            rows, k_dim, n_dim);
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

    if (rows >= 2 && rows <= 15 && (k_dim & 7) == 0 && (((uintptr_t)x | (uintptr_t)w) & 15) == 0) {
        dim3 block(32, 8, 1);
        dim3 grid((unsigned)((n_dim + 7) / 8), 1, 1);
        cudaError_t err;
        if (rows <= 4) {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_mr_kernel<4>, grid, block, 0, cu_stream,
                (const half*)x, (const half*)w, (half*)y, rows, k_dim, n_dim);
        } else if (rows <= 8) {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_mr_kernel<8>, grid, block, 0, cu_stream,
                (const half*)x, (const half*)w, (half*)y, rows, k_dim, n_dim);
        } else {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_mr_kernel<15>, grid, block, 0, cu_stream,
                (const half*)x, (const half*)w, (half*)y, rows, k_dim, n_dim);
        }
        if (err != cudaSuccess) {
            fprintf(stderr, "[es_gemv_dense] f16_mr launch failed: %s\n", cudaGetErrorString(err));
            return ES_ERR_CUDA;
        }
        return ES_OK;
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

    if (rows >= 4 && (int64_t)(n_a + n_b) * (int64_t)k >= 8388608LL) {
        cublasHandle_t cublas_h = es_internal::get_es_cublas_handle((cudaStream_t)stream);
        if (cublas_h) {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            cublasStatus_t cst_a = cublasGemmEx(
                cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                n_a, rows, k, &alpha,
                w_a_f16, CUDA_R_16F, k,
                x_f16, CUDA_R_16F, k, &beta,
                y_a_f16, CUDA_R_16F, n_a,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cst_a == CUBLAS_STATUS_SUCCESS) {
                cublasStatus_t cst_b = cublasGemmEx(
                    cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_b, rows, k, &alpha,
                    w_b_f16, CUDA_R_16F, k,
                    x_f16, CUDA_R_16F, k, &beta,
                    y_b_f16, CUDA_R_16F, n_b,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cst_b == CUBLAS_STATUS_SUCCESS) return ES_OK;
            }
        }
    }

    if ((n_a + n_b) > 256 && (k & 7) == 0 &&
        (((uintptr_t)x_f16 | (uintptr_t)w_a_f16 | (uintptr_t)w_b_f16) & 15) == 0) {
        dim3 block(32, 8, 1);
        dim3 grid((unsigned)(((n_a + n_b) + 7) / 8), 1, 1);
        cudaError_t err;
        if (rows == 1) {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_dual_w8_kernel<1>, grid, block, 0, (cudaStream_t)stream,
                (const half*)x_f16, (const half*)w_a_f16, (half*)y_a_f16, n_a,
                (const half*)w_b_f16, (half*)y_b_f16, n_b, rows, k);
        } else if (rows <= 4) {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_dual_w8_kernel<4>, grid, block, 0, (cudaStream_t)stream,
                (const half*)x_f16, (const half*)w_a_f16, (half*)y_a_f16, n_a,
                (const half*)w_b_f16, (half*)y_b_f16, n_b, rows, k);
        } else if (rows <= 8) {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_dual_w8_kernel<8>, grid, block, 0, (cudaStream_t)stream,
                (const half*)x_f16, (const half*)w_a_f16, (half*)y_a_f16, n_a,
                (const half*)w_b_f16, (half*)y_b_f16, n_b, rows, k);
        } else {
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_dual_w8_kernel<15>, grid, block, 0, (cudaStream_t)stream,
                (const half*)x_f16, (const half*)w_a_f16, (half*)y_a_f16, n_a,
                (const half*)w_b_f16, (half*)y_b_f16, n_b, rows, k);
        }
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    dim3 grid((unsigned)(n_a + n_b), 1, 1);
    cudaError_t err;
    if (rows == 1) {
        err = es_internal::launch_kernel_pdl(
            gemv_dense_f16_dual_kernel<1>,
            grid, dim3(128, 1, 1), 0, (cudaStream_t)stream,
            (const half*)x_f16,
            (const half*)w_a_f16, (half*)y_a_f16, n_a,
            (const half*)w_b_f16, (half*)y_b_f16, n_b,
            rows, k);
    } else if (rows <= 4) {
        err = es_internal::launch_kernel_pdl(
            gemv_dense_f16_dual_kernel<4>,
            grid, dim3(128, 1, 1), 0, (cudaStream_t)stream,
            (const half*)x_f16,
            (const half*)w_a_f16, (half*)y_a_f16, n_a,
            (const half*)w_b_f16, (half*)y_b_f16, n_b,
            rows, k);
    } else if (rows <= 8) {
        err = es_internal::launch_kernel_pdl(
            gemv_dense_f16_dual_kernel<8>,
            grid, dim3(128, 1, 1), 0, (cudaStream_t)stream,
            (const half*)x_f16,
            (const half*)w_a_f16, (half*)y_a_f16, n_a,
            (const half*)w_b_f16, (half*)y_b_f16, n_b,
            rows, k);
    } else {
        err = es_internal::launch_kernel_pdl(
            gemv_dense_f16_dual_kernel<16>,
            grid, dim3(128, 1, 1), 0, (cudaStream_t)stream,
            (const half*)x_f16,
            (const half*)w_a_f16, (half*)y_a_f16, n_a,
            (const half*)w_b_f16, (half*)y_b_f16, n_b,
            rows, k);
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}


es_status_t es_quant_bf16_to_fp8_e4m3_rowwise(
    const void* w_bf16,
    uint8_t* w_fp8,
    float* scales_f32,
    int32_t rows_n,
    int32_t cols_k,
    es_stream_t stream)
{
    if (!w_bf16 || !w_fp8 || !scales_f32 || cols_k <= 0) return ES_ERR_INVALID_ARG;
    if (rows_n <= 0) return ES_OK;
    dim3 grid((unsigned)rows_n, 1, 1);
    dim3 block(256, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        quant_bf16_to_fp8_e4m3_rowwise_kernel<false>,
        grid, block, 0, (cudaStream_t)stream,
        (const __nv_bfloat16*)w_bf16, w_fp8, scales_f32, rows_n, cols_k);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_quant_bf16_to_int8_rowwise(
    const void* w_bf16,
    uint8_t* w_i8,
    float* scales_f32,
    int32_t rows_n,
    int32_t cols_k,
    es_stream_t stream)
{
    if (!w_bf16 || !w_i8 || !scales_f32 || cols_k <= 0) return ES_ERR_INVALID_ARG;
    if (rows_n <= 0) return ES_OK;
    dim3 grid((unsigned)rows_n, 1, 1);
    dim3 block(256, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        quant_bf16_to_fp8_e4m3_rowwise_kernel<true>,
        grid, block, 0, (cudaStream_t)stream,
        (const __nv_bfloat16*)w_bf16, w_i8, scales_f32, rows_n, cols_k);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_dense_bf16_fp8_gate_up_swiglu(
    const void* x_bf16,
    const uint8_t* wg_fp8,
    const float* sg_f32,
    const uint8_t* wu_fp8,
    const float* su_f32,
    void* out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    es_stream_t stream)
{
    if (!x_bf16 || !wg_fp8 || !sg_f32 || !wu_fp8 || !su_f32 || !out_bf16 ||
        k_dim <= 0 || inter_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 grid((unsigned)((inter_dim + 7) / 8), 1, 1);
    dim3 block(256, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_fp8_gate_up_swiglu_kernel<false>,
        grid, block, 0, (cudaStream_t)stream,
        (const __nv_bfloat16*)x_bf16, wg_fp8, sg_f32, wu_fp8, su_f32,
        (__nv_bfloat16*)out_bf16, rows, k_dim, inter_dim);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_dense_bf16_int8_gate_up_swiglu(
    const void* x_bf16,
    const uint8_t* wg_i8,
    const float* sg_f32,
    const uint8_t* wu_i8,
    const float* su_f32,
    void* out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    es_stream_t stream)
{
    if (!x_bf16 || !wg_i8 || !sg_f32 || !wu_i8 || !su_f32 || !out_bf16 ||
        k_dim <= 0 || inter_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 grid((unsigned)((inter_dim + 7) / 8), 1, 1);
    dim3 block(256, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_fp8_gate_up_swiglu_kernel<true>,
        grid, block, 0, (cudaStream_t)stream,
        (const __nv_bfloat16*)x_bf16, wg_i8, sg_f32, wu_i8, su_f32,
        (__nv_bfloat16*)out_bf16, rows, k_dim, inter_dim);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_dense_bf16_fp8(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const float* s_f32,
    void* y_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream)
{
    if (!x_bf16 || !w_fp8 || !s_f32 || !y_bf16 || k_dim <= 0 || n_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 grid((unsigned)((n_dim + 7) / 8), 1, 1);
    dim3 block(256, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_fp8_kernel<false>,
        grid, block, 0, (cudaStream_t)stream,
        (const __nv_bfloat16*)x_bf16, w_fp8, s_f32, (__nv_bfloat16*)y_bf16,
        rows, k_dim, n_dim);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_dense_bf16_int8(
    const void* x_bf16,
    const uint8_t* w_i8,
    const float* s_f32,
    void* y_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream)
{
    if (!x_bf16 || !w_i8 || !s_f32 || !y_bf16 || k_dim <= 0 || n_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 grid((unsigned)((n_dim + 7) / 8), 1, 1);
    dim3 block(256, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_bf16_fp8_kernel<true>,
        grid, block, 0, (cudaStream_t)stream,
        (const __nv_bfloat16*)x_bf16, w_i8, s_f32, (__nv_bfloat16*)y_bf16,
        rows, k_dim, n_dim);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
