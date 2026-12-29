#include "es_kernels/ops.h"
#include "common/es_pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace {

inline constexpr int32_t LORA_MAX_RANK = 256;

__device__ __forceinline__ float block_reduce_sum_f32(float v, float* sh) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int num_warps = (int)(blockDim.x >> 5);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < num_warps) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xffffffffu, t, off);
        }
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

__global__ __launch_bounds__(256)
void loopcd_copy_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ src,
    int64_t total_elems)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        dst[idx] = src[idx];
    }
}

__global__ __launch_bounds__(256)
void loopcd_extrapolate_no_rms_kernel(
    half* __restrict__ dst,
    const half* __restrict__ h_cur,
    const half* __restrict__ h_ref,
    int64_t total_elems,
    float omega)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const float cur = __half2float(h_cur[idx]);
        const float ref = __half2float(h_ref[idx]);
        const float out = cur + omega * (cur - ref);
        dst[idx] = __float2half_rn(out);
    }
}

__global__ __launch_bounds__(256)
void loopcd_extrapolate_preserve_rms_kernel(
    half* __restrict__ dst,
    const half* __restrict__ h_cur,
    const half* __restrict__ h_ref,
    int32_t dim,
    float omega)
{
    __shared__ float sh_cur[32];
    __shared__ float sh_ext[32];

    const int32_t r = (int32_t)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const size_t row_off = (size_t)r * (size_t)dim;
    const half* cur_row = h_cur + row_off;
    const half* ref_row = h_ref + row_off;
    half* dst_row = dst + row_off;

    float sum_cur2 = 0.0f;
    float sum_ext2 = 0.0f;
    for (int32_t j = tid; j < dim; j += 256) {
        const float cur = __half2float(cur_row[j]);
        const float ref = __half2float(ref_row[j]);
        const float ext = cur + omega * (cur - ref);
        sum_cur2 = fmaf(cur, cur, sum_cur2);
        sum_ext2 = fmaf(ext, ext, sum_ext2);
    }

    const float tot_cur2 = block_reduce_sum_f32(sum_cur2, sh_cur);
    const float tot_ext2 = block_reduce_sum_f32(sum_ext2, sh_ext);
    const float scale = (tot_ext2 > 1e-24f) ? sqrtf(tot_cur2 / tot_ext2) : 1.0f;

    for (int32_t j = tid; j < dim; j += 256) {
        const float cur = __half2float(cur_row[j]);
        const float ref = __half2float(ref_row[j]);
        const float ext = cur + omega * (cur - ref);
        dst_row[j] = __float2half_rn(ext * scale);
    }
}

constexpr int kLoraMaxStreams = 32;

struct LoraRetiredNode {
    float* ptr = nullptr;
    LoraRetiredNode* next = nullptr;
};

struct LoraScratch {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    float* d_mid = nullptr;
    size_t cap_floats = 0;
};

static LoraScratch s_lora_scratch[16][kLoraMaxStreams];
static LoraRetiredNode* s_lora_retired[16] = {};
static std::mutex s_lora_scratch_mu;

static float* get_lora_mid_scratch(size_t need_floats, cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return nullptr;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    std::lock_guard<std::mutex> lock(s_lora_scratch_mu);
    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < kLoraMaxStreams; ++i) {
        if (s_lora_scratch[dev][i].valid) {
            if (s_lora_scratch[dev][i].stream == stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (match >= 0) {
        LoraScratch& sc = s_lora_scratch[dev][match];
        if (sc.cap_floats >= need_floats && sc.d_mid != nullptr) {
            if (capturing) sc.pinned_by_graph = true;
            return sc.d_mid;
        }
        if (capturing) return nullptr;
        size_t new_cap = (need_floats < (size_t)64 * LORA_MAX_RANK)
                             ? ((size_t)64 * LORA_MAX_RANK)
                             : need_floats;
        float* new_ptr = nullptr;
        if (cudaMalloc(&new_ptr, new_cap * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (sc.d_mid != nullptr) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_ptr);
                return nullptr;
            }
            if (sc.pinned_by_graph) {
                s_lora_retired[dev] = new LoraRetiredNode{sc.d_mid, s_lora_retired[dev]};
            } else {
                (void)cudaFree(sc.d_mid);
            }
        }
        sc.d_mid = new_ptr;
        sc.cap_floats = new_cap;
        sc.pinned_by_graph = false;
        return sc.d_mid;
    }
    if (free_idx < 0 || capturing) return nullptr;
    size_t new_cap = (need_floats < (size_t)64 * LORA_MAX_RANK)
                         ? ((size_t)64 * LORA_MAX_RANK)
                         : need_floats;
    float* new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, new_cap * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    LoraScratch& sc = s_lora_scratch[dev][free_idx];
    sc.valid = true;
    sc.pinned_by_graph = false;
    sc.stream = stream;
    sc.d_mid = new_ptr;
    sc.cap_floats = new_cap;
    return sc.d_mid;
}

__global__ __launch_bounds__(256)
void lora_xa_f16_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ lora_a_f16,
    float* __restrict__ mid_f32,
    int32_t in_dim,
    int32_t rank)
{
    __shared__ float sh_red[32];

    const int32_t k = (int32_t)blockIdx.x;
    const int32_t r = (int32_t)blockIdx.y;
    const int tid = (int)threadIdx.x;

    const half* x_row = x_f16 + (size_t)r * (size_t)in_dim;
    const half* a_row = lora_a_f16 + (size_t)k * (size_t)in_dim;

    float acc = 0.0f;
    if (((in_dim & 1) == 0) &&
        ((((uintptr_t)x_row) & 3u) == 0u) &&
        ((((uintptr_t)a_row) & 3u) == 0u)) {
        const half2* x2 = reinterpret_cast<const half2*>(x_row);
        const half2* a2 = reinterpret_cast<const half2*>(a_row);
        const int32_t vec_n = in_dim >> 1;
        for (int32_t i = tid; i < vec_n; i += 256) {
            const float2 xf = __half22float2(x2[i]);
            const float2 af = __half22float2(a2[i]);
            acc = fmaf(xf.x, af.x, fmaf(xf.y, af.y, acc));
        }
    } else {
        for (int32_t i = tid; i < in_dim; i += 256) {
            acc = fmaf(__half2float(x_row[i]), __half2float(a_row[i]), acc);
        }
    }

    const float total = block_reduce_sum_f32(acc, sh_red);
    if (tid == 0) {
        mid_f32[(size_t)r * (size_t)rank + (size_t)k] = total;
    }
}

__global__ __launch_bounds__(256)
void lora_mb_add_f16_kernel(
    half* __restrict__ y_f16,
    const float* __restrict__ mid_f32,
    const half* __restrict__ lora_b_f16,
    int32_t out_dim,
    int32_t rank,
    float scale)
{
    __shared__ float sh_mid[LORA_MAX_RANK];

    const int32_t r = (int32_t)blockIdx.y;
    const int32_t o = (int32_t)blockIdx.x * 256 + (int32_t)threadIdx.x;
    const int tid = (int)threadIdx.x;

    if (tid < rank) {
        sh_mid[tid] = mid_f32[(size_t)r * (size_t)rank + (size_t)tid] * scale;
    }
    __syncthreads();

    if (o >= out_dim) return;

    const half* b_row = lora_b_f16 + (size_t)o * (size_t)rank;
    float acc = 0.0f;
    for (int32_t k = 0; k < rank; ++k) {
        acc = fmaf(sh_mid[k], __half2float(b_row[k]), acc);
    }

    half* y_ptr = y_f16 + (size_t)r * (size_t)out_dim + (size_t)o;
    *y_ptr = __float2half_rn(__half2float(*y_ptr) + acc);
}

// Outlier-guarded LoopCD hidden-state extrapolation with
// zero-host-sync device <think> token mask.
// Channels with |h_curr[j]| > outlier_rms_mult * rms(h_curr) are left untouched
// (neither extrapolated nor rescaled), preventing hidden-state explosion.
__global__ __launch_bounds__(256)
void loopcd_extrapolate_guarded_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ h_cur,
    const half* __restrict__ h_ref,
    const uint8_t* __restrict__ think_mask_dev,
    int32_t dim,
    float alpha,
    float outlier_rms_mult,
    int32_t preserve_rms)
{
    __shared__ float sh_a[32];
    __shared__ float sh_b[32];

    const int32_t r = (int32_t)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const size_t row_off = (size_t)r * (size_t)dim;
    const half* cur_row = h_cur + row_off;
    const half* ref_row = h_ref + row_off;
    half* dst_row = dst + row_off;

    // Zero-host-sync <think> mask check: outside guarded reasoning span -> pass through verbatim
    if (think_mask_dev != nullptr && think_mask_dev[r] == 0u) {
        if (dst_row != cur_row) {
            for (int32_t j = tid; j < dim; j += 256) {
                dst_row[j] = cur_row[j];
            }
        }
        return;
    }

    // Pass 1: FP32 RMS of h_cur across all channels
    float local_sq = 0.0f;
    for (int32_t j = tid; j < dim; j += 256) {
        const float cur = __half2float(cur_row[j]);
        local_sq = fmaf(cur, cur, local_sq);
    }
    const float tot_sq = block_reduce_sum_f32(local_sq, sh_a);
    const float rms = sqrtf(tot_sq / (float)dim);
    const float outlier_thresh = outlier_rms_mult * rms;

    // Pass 2: If preserve_rms != 0, compute RMS match scale ONLY over keep_mask channels
    float scale = 1.0f;
    if (preserve_rms != 0) {
        float local_keep_cur2 = 0.0f;
        float local_keep_ext2 = 0.0f;
        for (int32_t j = tid; j < dim; j += 256) {
            const float cur = __half2float(cur_row[j]);
            if (fabsf(cur) <= outlier_thresh) {
                const float ref = __half2float(ref_row[j]);
                const float ext = fmaf(alpha, cur - ref, cur);
                local_keep_cur2 = fmaf(cur, cur, local_keep_cur2);
                local_keep_ext2 = fmaf(ext, ext, local_keep_ext2);
            }
        }
        const float keep_cur2 = block_reduce_sum_f32(local_keep_cur2, sh_a);
        const float keep_ext2 = block_reduce_sum_f32(local_keep_ext2, sh_b);
        scale = (keep_ext2 > 1e-24f) ? sqrtf(keep_cur2 / keep_ext2) : 1.0f;
    }

    // Pass 3: Extrapolate only non-outlier channels; preserve outlier channels verbatim
    for (int32_t j = tid; j < dim; j += 256) {
        const float cur = __half2float(cur_row[j]);
        if (fabsf(cur) <= outlier_thresh) {
            const float ref = __half2float(ref_row[j]);
            const float ext = fmaf(alpha, cur - ref, cur);
            dst_row[j] = __float2half_rn(ext * scale);
        } else {
            dst_row[j] = cur_row[j];
        }
    }
}

__global__ __launch_bounds__(256)
void loopcd_copy_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t total_elems)
{
    es_internal::es_pdl_wait();
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        dst[idx] = src[idx];
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(256)
void loopcd_extrapolate_guarded_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ h_cur,
    const float* __restrict__ h_ref,
    uint8_t* __restrict__ out_clamped,
    int32_t dim,
    float omega,
    float outlier_rms_mult,
    int32_t preserve_rms)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_a[32];
    __shared__ float sh_b[32];

    const int32_t r = (int32_t)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const size_t row_off = (size_t)r * (size_t)dim;
    const float* cur_row = h_cur + row_off;
    const float* ref_row = h_ref + row_off;
    float* dst_row = dst + row_off;

    if (out_clamped != nullptr && out_clamped[r] == 0u) {
        if (dst_row != cur_row) {
            for (int32_t j = tid; j < dim; j += 256) {
                dst_row[j] = cur_row[j];
            }
        }
    } else {
        float local_sq = 0.0f;
        for (int32_t j = tid; j < dim; j += 256) {
            const float cur = cur_row[j];
            local_sq = fmaf(cur, cur, local_sq);
        }
        const float tot_sq = block_reduce_sum_f32(local_sq, sh_a);
        const float rms = sqrtf(tot_sq / (float)dim);
        const float outlier_thresh = outlier_rms_mult * rms;

        float scale = 1.0f;
        if (preserve_rms != 0) {
            float local_keep_cur2 = 0.0f;
            float local_keep_ext2 = 0.0f;
            for (int32_t j = tid; j < dim; j += 256) {
                const float cur = cur_row[j];
                if (fabsf(cur) <= outlier_thresh) {
                    const float ref = ref_row[j];
                    const float ext = fmaf(omega, cur - ref, cur);
                    local_keep_cur2 = fmaf(cur, cur, local_keep_cur2);
                    local_keep_ext2 = fmaf(ext, ext, local_keep_ext2);
                }
            }
            const float keep_cur2 = block_reduce_sum_f32(local_keep_cur2, sh_a);
            const float keep_ext2 = block_reduce_sum_f32(local_keep_ext2, sh_b);
            scale = (keep_ext2 > 1e-24f) ? sqrtf(keep_cur2 / keep_ext2) : 1.0f;
        }

        for (int32_t j = tid; j < dim; j += 256) {
            const float cur = cur_row[j];
            if (fabsf(cur) <= outlier_thresh) {
                const float ref = ref_row[j];
                const float ext = fmaf(omega, cur - ref, cur);
                dst_row[j] = ext * scale;
            } else {
                dst_row[j] = cur;
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(256)
void loopcd_delta_norm_f16_kernel(
    const half* __restrict__ h_cur,
    const half* __restrict__ h_ref,
    int64_t total_elems,
    float* __restrict__ out_delta_f32)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_diff[32];
    __shared__ float sh_ref[32];

    const int tid = (int)threadIdx.x;
    float local_diff2 = 0.0f;
    float local_ref2 = 0.0f;
    for (int64_t i = tid; i < total_elems; i += 256) {
        const float cur = __half2float(h_cur[i]);
        const float ref = __half2float(h_ref[i]);
        const float d = cur - ref;
        local_diff2 = fmaf(d, d, local_diff2);
        local_ref2 = fmaf(ref, ref, local_ref2);
    }
    const float tot_diff2 = block_reduce_sum_f32(local_diff2, sh_diff);
    const float tot_ref2 = block_reduce_sum_f32(local_ref2, sh_ref);
    if (tid == 0) {
        out_delta_f32[0] = sqrtf(tot_diff2) / (sqrtf(tot_ref2) + 1e-12f);
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(256)
void loopcd_delta_norm_f32_kernel(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_ref,
    int64_t total_elems,
    float* __restrict__ out_delta_f32)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_diff[32];
    __shared__ float sh_ref[32];

    const int tid = (int)threadIdx.x;
    float local_diff2 = 0.0f;
    float local_ref2 = 0.0f;
    for (int64_t i = tid; i < total_elems; i += 256) {
        const float cur = h_cur[i];
        const float ref = h_ref[i];
        const float d = cur - ref;
        local_diff2 = fmaf(d, d, local_diff2);
        local_ref2 = fmaf(ref, ref, local_ref2);
    }
    const float tot_diff2 = block_reduce_sum_f32(local_diff2, sh_diff);
    const float tot_ref2 = block_reduce_sum_f32(local_ref2, sh_ref);
    if (tid == 0) {
        out_delta_f32[0] = sqrtf(tot_diff2) / (sqrtf(tot_ref2) + 1e-12f);
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" int es_loopcd_extrapolate_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    int n_rows,
    int dim,
    float omega,
    int preserve_rms,
    es_stream_t stream)
{
    if (!dst_f16 || !h_cur_f16 || !h_ref_f16 || n_rows < 0 || dim < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (n_rows == 0 || dim == 0) {
        return ES_OK;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int64_t total = (int64_t)n_rows * (int64_t)dim;

    if (omega == 0.0f) {
        if (dst_f16 == h_cur_f16) {
            return ES_OK;
        }
        const unsigned grid = (unsigned)((total + 255) / 256);
        loopcd_copy_f16_kernel<<<grid, 256, 0, cu_stream>>>(
            reinterpret_cast<half*>(dst_f16),
            reinterpret_cast<const half*>(h_cur_f16),
            total);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    if (preserve_rms != 0) {
        loopcd_extrapolate_preserve_rms_kernel<<<(unsigned)n_rows, 256, 0, cu_stream>>>(
            reinterpret_cast<half*>(dst_f16),
            reinterpret_cast<const half*>(h_cur_f16),
            reinterpret_cast<const half*>(h_ref_f16),
            dim,
            omega);
    } else {
        const unsigned grid = (unsigned)((total + 255) / 256);
        loopcd_extrapolate_no_rms_kernel<<<grid, 256, 0, cu_stream>>>(
            reinterpret_cast<half*>(dst_f16),
            reinterpret_cast<const half*>(h_cur_f16),
            reinterpret_cast<const half*>(h_ref_f16),
            total,
            omega);
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" int es_lora_apply_f16(
    void* y_f16,
    const void* x_f16,
    const void* lora_a_f16,
    const void* lora_b_f16,
    int rows,
    int in_dim,
    int out_dim,
    int rank,
    float scale,
    es_stream_t stream)
{
    if (!y_f16 || !x_f16 || !lora_a_f16 || !lora_b_f16 ||
        rows < 0 || in_dim < 0 || out_dim < 0 || rank < 0 || rank > LORA_MAX_RANK) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0 || in_dim == 0 || out_dim == 0 || rank == 0 || scale == 0.0f) {
        return ES_OK;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const size_t need = (size_t)rows * (size_t)rank;
    float* d_mid = get_lora_mid_scratch(need, cu_stream);
    if (!d_mid) return ES_ERR_CUDA;

    lora_xa_f16_kernel<<<dim3((unsigned)rank, (unsigned)rows, 1), 256, 0, cu_stream>>>(
        reinterpret_cast<const half*>(x_f16),
        reinterpret_cast<const half*>(lora_a_f16),
        d_mid,
        in_dim,
        rank);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    const unsigned out_blocks = (unsigned)((out_dim + 255) / 256);
    lora_mb_add_f16_kernel<<<dim3(out_blocks, (unsigned)rows, 1), 256, 0, cu_stream>>>(
        reinterpret_cast<half*>(y_f16),
        d_mid,
        reinterpret_cast<const half*>(lora_b_f16),
        out_dim,
        rank,
        scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" int es_loopcd_extrapolate_guarded_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    const uint8_t* think_mask_dev,
    int n_rows,
    int dim,
    float alpha,
    float outlier_rms_mult,
    int preserve_rms,
    es_stream_t stream)
{
    if (!dst_f16 || !h_cur_f16 || !h_ref_f16 || n_rows < 0 || dim < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (n_rows == 0 || dim == 0) {
        return ES_OK;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int64_t total = (int64_t)n_rows * (int64_t)dim;
    if (alpha == 0.0f) {
        if (dst_f16 == h_cur_f16) {
            return ES_OK;
        }
        const unsigned grid = (unsigned)((total + 255) / 256);
        loopcd_copy_f16_kernel<<<grid, 256, 0, cu_stream>>>(
            reinterpret_cast<half*>(dst_f16),
            reinterpret_cast<const half*>(h_cur_f16),
            total);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    const float mult = (outlier_rms_mult > 0.0f) ? outlier_rms_mult : 8.0f;
    loopcd_extrapolate_guarded_f16_kernel<<<(unsigned)n_rows, 256, 0, cu_stream>>>(
        reinterpret_cast<half*>(dst_f16),
        reinterpret_cast<const half*>(h_cur_f16),
        reinterpret_cast<const half*>(h_ref_f16),
        think_mask_dev,
        dim,
        alpha,
        mult,
        preserve_rms);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_loopcd_extrapolate_guarded_f32(
    float* dst,
    const float* h_cur,
    const float* h_ref,
    uint8_t* out_clamped,
    int32_t n_rows,
    int32_t dim,
    float omega,
    float outlier_rms_mult,
    int32_t preserve_rms,
    es_stream_t stream)
{
    if (!dst || !h_cur || !h_ref || n_rows < 0 || dim < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (n_rows == 0 || dim == 0) {
        return ES_OK;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int64_t total = (int64_t)n_rows * (int64_t)dim;
    if (omega == 0.0f) {
        if (dst == h_cur) {
            return ES_OK;
        }
        const unsigned grid = (unsigned)((total + 255) / 256);
        cudaError_t err = es_internal::launch_kernel_pdl(
            loopcd_copy_f32_kernel, dim3(grid), dim3(256), 0, cu_stream,
            dst, h_cur, total);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    const float mult = (outlier_rms_mult > 0.0f) ? outlier_rms_mult : 8.0f;
    cudaError_t err = es_internal::launch_kernel_pdl(
        loopcd_extrapolate_guarded_f32_kernel, dim3((unsigned)n_rows), dim3(256), 0, cu_stream,
        dst, h_cur, h_ref, out_clamped, dim, omega, mult, preserve_rms);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_loopcd_delta_norm_f16(
    const void* h_cur_f16,
    const void* h_ref_f16,
    int32_t n_rows,
    int32_t dim,
    float* out_delta_f32,
    es_stream_t stream)
{
    if (!h_cur_f16 || !h_ref_f16 || !out_delta_f32 || n_rows < 0 || dim < 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int64_t total = (int64_t)n_rows * (int64_t)dim;
    if (total == 0) {
        return cudaMemsetAsync(out_delta_f32, 0, sizeof(float), cu_stream) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
    cudaError_t err = es_internal::launch_kernel_pdl(
        loopcd_delta_norm_f16_kernel, dim3(1), dim3(256), 0, cu_stream,
        reinterpret_cast<const half*>(h_cur_f16),
        reinterpret_cast<const half*>(h_ref_f16),
        total,
        out_delta_f32);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_loopcd_delta_norm_f32(
    const float* h_cur_f32,
    const float* h_ref_f32,
    int32_t n_rows,
    int32_t dim,
    float* out_delta_f32,
    es_stream_t stream)
{
    if (!h_cur_f32 || !h_ref_f32 || !out_delta_f32 || n_rows < 0 || dim < 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int64_t total = (int64_t)n_rows * (int64_t)dim;
    if (total == 0) {
        return cudaMemsetAsync(out_delta_f32, 0, sizeof(float), cu_stream) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
    cudaError_t err = es_internal::launch_kernel_pdl(
        loopcd_delta_norm_f32_kernel, dim3(1), dim3(256), 0, cu_stream,
        h_cur_f32,
        h_ref_f32,
        total,
        out_delta_f32);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
