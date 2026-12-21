// Small general-purpose diffusion GPU helper kernels (all archs sm_87/sm_89/sm_120a):
//   - exact FP8 E4M3FN -> BF16 conversion (zero/subnormal/NaN safe)
//   - tiled bank-conflict-free 2D BF16 transpose
//   - arbitrary patch_size >= 1 BF16 patchify & unpatchify (NCHW <-> token-patch)
//   - numerically stable online row softmax in BF16 w/ optional broadcast additive bias
//   - FP32 sampler/preconditioning helpers: eps/v/flow -> x0, inpaint blend, EDM
//     preconditioner, zero-sigma-safe DDIM x0 -> eps, fill_u16, broadcast_f32.
// Zero mutable device globals; explicit stream handle; STACK:0 LOCAL:0.

#include "diffusion_common.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using es_diff_internal::bf162_to_f2;
using es_diff_internal::f2_to_bf162;
using es_diff_internal::grid_for_elems;

// Exact E4M3FN -> BF16 conversion (all 254 finite values lossless; 0x7F/0xFF -> qNaN).
__device__ __forceinline__ uint16_t e4m3_to_bf16_bits(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 8;
    const uint32_t exp = (bits >> 3) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return static_cast<uint16_t>(sign | 0x7FC0u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign);
        }
        const int lz = 31 - __clz(mant);
        const uint32_t bf_exp = static_cast<uint32_t>(127 - 9 + lz);
        const uint32_t bf_mant = (mant ^ (1u << lz)) << (7 - lz);
        return static_cast<uint16_t>(sign | (bf_exp << 7) | bf_mant);
    }
    const uint32_t bf_exp = exp + (127u - 7u);
    const uint32_t bf_mant = mant << 4;
    return static_cast<uint16_t>(sign | (bf_exp << 7) | bf_mant);
}

__global__ __launch_bounds__(256) void fp8_e4m3_to_bf16_kernel(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n,
    int32_t vec8_ok)
{
    __shared__ uint16_t sh_lut[256];
    sh_lut[threadIdx.x] = e4m3_to_bf16_bits(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec8_ok) {
        const int64_t n8 = n >> 3;
        const uint2* s8 = reinterpret_cast<const uint2*>(src);
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint2 u = s8[i];
            const uint32_t b0 = sh_lut[u.x & 0xFFu] | (static_cast<uint32_t>(sh_lut[(u.x >> 8) & 0xFFu]) << 16);
            const uint32_t b1 = sh_lut[(u.x >> 16) & 0xFFu] | (static_cast<uint32_t>(sh_lut[u.x >> 24]) << 16);
            const uint32_t b2 = sh_lut[u.y & 0xFFu] | (static_cast<uint32_t>(sh_lut[(u.y >> 8) & 0xFFu]) << 16);
            const uint32_t b3 = sh_lut[(u.y >> 16) & 0xFFu] | (static_cast<uint32_t>(sh_lut[u.y >> 24]) << 16);
            d8[i] = make_uint4(b0, b1, b2, b3);
        }
        for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
            dst[i] = sh_lut[src[i]];
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            dst[i] = sh_lut[src[i]];
        }
    }
}

__global__ __launch_bounds__(256) void transpose_2d_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int32_t rows,
    int32_t cols)
{
    constexpr int TILE = 32;
    constexpr int BLOCK_ROWS = 8;
    __shared__ uint16_t sh[TILE][TILE + 1];

    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * TILE;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * TILE;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int32_t sx = x0 + tx;
    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        const int32_t sy = y0 + ty + j;
        if (sy < rows && sx < cols) {
            sh[ty + j][tx] = src[static_cast<int64_t>(sy) * cols + sx];
        }
    }
    __syncthreads();

    const int32_t dx = y0 + tx;
    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        const int32_t dy = x0 + ty + j;
        if (dy < cols && dx < rows) {
            dst[static_cast<int64_t>(dy) * rows + dx] = sh[tx][ty + j];
        }
    }
}

template <bool UNPATCHIFY>
__global__ __launch_bounds__(256) void patchify_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int32_t n,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t patch_size,
    int32_t gh,
    int32_t gw,
    int64_t total)
{
    const int64_t p2 = static_cast<int64_t>(patch_size) * patch_size;
    const int64_t token_dim = static_cast<int64_t>(c) * p2;
    const int64_t num_tokens = static_cast<int64_t>(gh) * gw;
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t iw = static_cast<int32_t>(idx % w);
        int64_t rem = idx / w;
        const int32_t ih = static_cast<int32_t>(rem % h);
        rem /= h;
        const int32_t ch = static_cast<int32_t>(rem % c);
        const int32_t ni = static_cast<int32_t>(rem / c);

        const int32_t ph = ih / patch_size;
        const int32_t py = ih - ph * patch_size;
        const int32_t pw = iw / patch_size;
        const int32_t px = iw - pw * patch_size;

        const int64_t tok = static_cast<int64_t>(ph) * gw + pw;
        const int64_t dim = (static_cast<int64_t>(ch) * patch_size + py) * patch_size + px;

        const int64_t nchw_off = (static_cast<int64_t>(ni) * c + ch) * hw +
                                 static_cast<int64_t>(ih) * w + iw;
        const int64_t tok_off = (static_cast<int64_t>(ni) * num_tokens + tok) * token_dim + dim;
        if constexpr (UNPATCHIFY) {
            dst[nchw_off] = src[tok_off];
        } else {
            dst[tok_off] = src[nchw_off];
        }
    }
    (void)n;
}

__global__ __launch_bounds__(256) void softmax_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t cols,
    int32_t bias_rows,
    float scale)
{
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    for (int32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * cols;
        __nv_bfloat16* orow = out + static_cast<int64_t>(row) * cols;
        const __nv_bfloat16* br = nullptr;
        if (bias) {
            const int32_t brow = (bias_rows == rows) ? row : (row % bias_rows);
            br = bias + static_cast<int64_t>(brow) * cols;
        }

        // Single-pass online softmax reduction (m, l) across row elements.
        float m_loc = -INFINITY;
        float l_loc = 0.0f;
        int has_nan_loc = 0;
        for (int32_t col = threadIdx.x; col < cols; col += blockDim.x) {
            float v = __bfloat162float(xr[col]) * scale;
            if (br) v += __bfloat162float(br[col]);
            if (isnan(v)) {
                has_nan_loc = 1;
                continue;
            }
            if (v > m_loc) {
                const float alpha = (m_loc == -INFINITY) ? 0.0f : expf(m_loc - v);
                l_loc = l_loc * alpha + 1.0f;
                m_loc = v;
            } else if (v == -INFINITY && m_loc == -INFINITY) {
                // Keep empty mass.
            } else {
                l_loc += expf(v - m_loc);
            }
        }
        const int row_has_nan = __syncthreads_or(has_nan_loc);
        if (row_has_nan) {
            const __nv_bfloat16 qnan = __ushort_as_bfloat16(0x7FC0u);
            for (int32_t col = threadIdx.x; col < cols; col += blockDim.x) {
                orow[col] = qnan;
            }
            continue;
        }

        // Reduce max across warp then CTA.
        float m_w = m_loc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_w = fmaxf(m_w, __shfl_xor_sync(0xFFFFFFFFu, m_w, off));
        }
        if (lane == 0) sh[warp] = m_w;
        __syncthreads();
        if (warp == 0) {
            float tm = (lane < num_warps) ? sh[lane] : -INFINITY;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, off));
            }
            if (lane == 0) sh[0] = tm;
        }
        __syncthreads();
        const float m_tot = sh[0];

        // Scale thread-local l_loc to global max m_tot and sum across CTA.
        const float l_scaled = (m_loc == -INFINITY || m_tot == -INFINITY)
            ? 0.0f
            : (l_loc * expf(m_loc - m_tot));
        const float l_tot = es_diff_internal::block_sum_f32(l_scaled, sh);
        const float inv_l = (l_tot > 0.0f && isfinite(m_tot)) ? (1.0f / l_tot) : 0.0f;

        if (inv_l == 0.0f) {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            for (int32_t col = threadIdx.x; col < cols; col += blockDim.x) {
                orow[col] = z;
            }
        } else {
            for (int32_t col = threadIdx.x; col < cols; col += blockDim.x) {
                float v = __bfloat162float(xr[col]) * scale;
                if (br) v += __bfloat162float(br[col]);
                const float p = (v == -INFINITY) ? 0.0f : (expf(v - m_tot) * inv_l);
                orow[col] = __float2bfloat16_rn(p);
            }
        }
    }
}

__global__ __launch_bounds__(256) void eps_v_to_x0_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ pred,
    float* __restrict__ out,
    int64_t n,
    float c_x,
    float c_pred,
    int32_t vec4_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec4_ok) {
        const int64_t n4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* p4 = reinterpret_cast<const float4*>(pred);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int64_t i = tid; i < n4; i += stride) {
            const float4 xv = x4[i];
            const float4 pv = p4[i];
            o4[i] = make_float4(
                fmaf(c_pred, pv.x, c_x * xv.x),
                fmaf(c_pred, pv.y, c_x * xv.y),
                fmaf(c_pred, pv.z, c_x * xv.z),
                fmaf(c_pred, pv.w, c_x * xv.w));
        }
        for (int64_t i = (n4 << 2) + tid; i < n; i += stride) {
            out[i] = fmaf(c_pred, pred[i], c_x * x[i]);
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            out[i] = fmaf(c_pred, pred[i], c_x * x[i]);
        }
    }
}

__global__ __launch_bounds__(256) void ddim_x0_to_eps_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ x0,
    float* __restrict__ out,
    int64_t n,
    float alpha,
    float inv_sigma,
    int32_t vec4_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (inv_sigma == 0.0f) {
        if (vec4_ok) {
            const int64_t n4 = n >> 2;
            float4* o4 = reinterpret_cast<float4*>(out);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t i = tid; i < n4; i += stride) o4[i] = z4;
            for (int64_t i = (n4 << 2) + tid; i < n; i += stride) out[i] = 0.0f;
        } else {
            for (int64_t i = tid; i < n; i += stride) out[i] = 0.0f;
        }
        return;
    }
    if (vec4_ok) {
        const int64_t n4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* z4 = reinterpret_cast<const float4*>(x0);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int64_t i = tid; i < n4; i += stride) {
            const float4 xv = x4[i];
            const float4 zv = z4[i];
            o4[i] = make_float4(
                fmaf(-alpha, zv.x, xv.x) * inv_sigma,
                fmaf(-alpha, zv.y, xv.y) * inv_sigma,
                fmaf(-alpha, zv.z, xv.z) * inv_sigma,
                fmaf(-alpha, zv.w, xv.w) * inv_sigma);
        }
        for (int64_t i = (n4 << 2) + tid; i < n; i += stride) {
            out[i] = fmaf(-alpha, x0[i], x[i]) * inv_sigma;
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            out[i] = fmaf(-alpha, x0[i], x[i]) * inv_sigma;
        }
    }
}

__global__ __launch_bounds__(256) void fill_u16_kernel(
    uint16_t* __restrict__ dst,
    uint16_t val,
    int64_t n,
    int32_t vec8_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec8_ok) {
        const uint32_t v2 = static_cast<uint32_t>(val) | (static_cast<uint32_t>(val) << 16);
        const uint4 v4 = make_uint4(v2, v2, v2, v2);
        const int64_t n8 = n >> 3;
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < n8; i += stride) d8[i] = v4;
        for (int64_t i = (n8 << 3) + tid; i < n; i += stride) dst[i] = val;
    } else {
        for (int64_t i = tid; i < n; i += stride) dst[i] = val;
    }
}

__global__ __launch_bounds__(256) void broadcast_f32_kernel(
    float* __restrict__ dst,
    float val,
    int64_t n,
    int32_t vec4_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec4_ok) {
        const float4 v4 = make_float4(val, val, val, val);
        const int64_t n4 = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < n4; i += stride) d4[i] = v4;
        for (int64_t i = (n4 << 2) + tid; i < n; i += stride) dst[i] = val;
    } else {
        for (int64_t i = tid; i < n; i += stride) dst[i] = val;
    }
}

}  // namespace

extern "C" es_status_t es_diff_fp8_e4m3_to_bf16(
    const uint8_t* src_fp8,
    void* dst_bf16,
    int64_t n,
    es_stream_t stream)
{
    if (!src_fp8 || !dst_bf16 || n <= 0) return ES_ERR_INVALID_ARG;
    const int32_t vec8_ok =
        (((reinterpret_cast<uintptr_t>(src_fp8) & 7u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(dst_bf16) & 15u) == 0u)) ? 1 : 0;
    const int64_t work = vec8_ok ? ((n + 7) >> 3) : n;
    const int threads = 256;
    const int blocks = grid_for_elems(work, threads);
    fp8_e4m3_to_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        src_fp8, static_cast<uint16_t*>(dst_bf16), n, vec8_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_transpose_2d_bf16(
    const void* src,
    void* dst,
    int32_t rows,
    int32_t cols,
    es_stream_t stream)
{
    if (!src || !dst || src == dst || rows <= 0 || cols <= 0) return ES_ERR_INVALID_ARG;
    const int64_t gx = (static_cast<int64_t>(cols) + 31) / 32;
    const int64_t gy = (static_cast<int64_t>(rows) + 31) / 32;
    if (gx > 65535 || gy > 65535) return ES_ERR_INVALID_ARG;
    const dim3 block(32, 8);
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    transpose_2d_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_patchify_bf16(
    const void* src,
    void* dst,
    int32_t n,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t patch_size,
    es_stream_t stream)
{
    if (!src || !dst || src == dst) return ES_ERR_INVALID_ARG;
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || patch_size <= 0) return ES_ERR_INVALID_ARG;
    if ((h % patch_size) != 0 || (w % patch_size) != 0) return ES_ERR_INVALID_ARG;
    const int32_t gh = h / patch_size;
    const int32_t gw = w / patch_size;
    const int64_t total = static_cast<int64_t>(n) * c * h * w;
    const int threads = 256;
    const int blocks = grid_for_elems(total, threads);
    patchify_bf16_kernel<false><<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst),
        n, c, h, w, patch_size, gh, gw, total);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_unpatchify_bf16(
    const void* src,
    void* dst,
    int32_t n,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t patch_size,
    es_stream_t stream)
{
    if (!src || !dst || src == dst) return ES_ERR_INVALID_ARG;
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || patch_size <= 0) return ES_ERR_INVALID_ARG;
    if ((h % patch_size) != 0 || (w % patch_size) != 0) return ES_ERR_INVALID_ARG;
    const int32_t gh = h / patch_size;
    const int32_t gw = w / patch_size;
    const int64_t total = static_cast<int64_t>(n) * c * h * w;
    const int threads = 256;
    const int blocks = grid_for_elems(total, threads);
    patchify_bf16_kernel<true><<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst),
        n, c, h, w, patch_size, gh, gw, total);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_softmax_rows_bf16(
    const void* x,
    const void* bias,
    void* out,
    int32_t rows,
    int32_t cols,
    int32_t bias_rows,
    float scale,
    es_stream_t stream)
{
    if (!x || !out || rows <= 0 || cols <= 0 || !isfinite(scale)) return ES_ERR_INVALID_ARG;
    if (bias != nullptr) {
        if (bias_rows <= 0 || (rows % bias_rows) != 0) return ES_ERR_INVALID_ARG;
    }
    const int threads = (cols >= 512) ? 256 : ((cols >= 128) ? 128 : 64);
    const int blocks = (rows > 65535) ? 65535 : rows;
    softmax_rows_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        rows, cols, bias ? bias_rows : 1, scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_eps_v_to_x0_f32(
    const float* x,
    const float* pred,
    float* out,
    int64_t n,
    float alpha,
    float sigma,
    int32_t pred_kind,
    es_stream_t stream)
{
    if (!x || !pred || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(alpha) || !isfinite(sigma)) return ES_ERR_INVALID_ARG;
    float c_x = 1.0f;
    float c_pred = -sigma;
    if (pred_kind == 0) {
        // .eps: x0 = (x - sigma * eps) / alpha
        if (alpha == 0.0f) return ES_ERR_INVALID_ARG;
        c_x = 1.0f / alpha;
        c_pred = -sigma / alpha;
        if (!isfinite(c_x) || !isfinite(c_pred)) return ES_ERR_INVALID_ARG;
    } else if (pred_kind == 1) {
        // .v_prediction: x0 = alpha * x - sigma * v
        c_x = alpha;
        c_pred = -sigma;
    } else if (pred_kind == 2) {
        // .flow: x0 = x - sigma * v
        c_x = 1.0f;
        c_pred = -sigma;
    } else {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t vec4_ok =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(pred) |
           reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) ? 1 : 0;
    const int64_t work = vec4_ok ? ((n + 3) >> 2) : n;
    const int threads = 256;
    const int blocks = grid_for_elems(work, threads);
    eps_v_to_x0_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, pred, out, n, c_x, c_pred, vec4_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_edm_precond_f32(
    const float* x,
    const float* model_out,
    float* out,
    int64_t n,
    float c_skip,
    float c_out,
    es_stream_t stream)
{
    if (!x || !model_out || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(c_skip) || !isfinite(c_out)) return ES_ERR_INVALID_ARG;
    const int32_t vec4_ok =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(model_out) |
           reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) ? 1 : 0;
    const int64_t work = vec4_ok ? ((n + 3) >> 2) : n;
    const int threads = 256;
    const int blocks = grid_for_elems(work, threads);
    eps_v_to_x0_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, model_out, out, n, c_skip, c_out, vec4_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_ddim_x0_to_eps_f32(
    const float* x,
    const float* x0,
    float* out,
    int64_t n,
    float alpha,
    float sigma,
    es_stream_t stream)
{
    if (!x || !x0 || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(alpha) || !isfinite(sigma)) return ES_ERR_INVALID_ARG;
    float inv_sigma = 0.0f;
    if (sigma != 0.0f) {
        inv_sigma = 1.0f / sigma;
        if (!isfinite(inv_sigma)) inv_sigma = 0.0f;
    }
    const int32_t vec4_ok =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x0) |
           reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) ? 1 : 0;
    const int64_t work = vec4_ok ? ((n + 3) >> 2) : n;
    const int threads = 256;
    const int blocks = grid_for_elems(work, threads);
    ddim_x0_to_eps_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, x0, out, n, alpha, inv_sigma, vec4_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_fill_u16(
    uint16_t* dst,
    uint16_t value,
    int64_t n,
    es_stream_t stream)
{
    if (!dst || n <= 0) return ES_ERR_INVALID_ARG;
    const int32_t vec8_ok = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) ? 1 : 0;
    const int64_t work = vec8_ok ? ((n + 7) >> 3) : n;
    const int threads = 256;
    const int blocks = grid_for_elems(work, threads);
    fill_u16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        dst, value, n, vec8_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_broadcast_f32(
    float* dst,
    float value,
    int64_t n,
    es_stream_t stream)
{
    if (!dst || n <= 0) return ES_ERR_INVALID_ARG;
    const int32_t vec4_ok = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) ? 1 : 0;
    const int64_t work = vec4_ok ? ((n + 3) >> 2) : n;
    const int threads = 256;
    const int blocks = grid_for_elems(work, threads);
    broadcast_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        dst, value, n, vec4_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

namespace {

__global__ __launch_bounds__(256) void spectral_scale_backbone_bf16_kernel(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int32_t b_ch,
    int32_t half_ch,
    int64_t hw,
    float b_gain)
{
    const int64_t total = static_cast<int64_t>(b_ch) * hw;
    const int64_t split = static_cast<int64_t>(half_ch) * hw;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        if (idx < split) {
            out[idx] = __float2bfloat16_rn(__bfloat162float(in[idx]) * b_gain);
        } else if (in != out) {
            out[idx] = in[idx];
        }
    }
}

__global__ __launch_bounds__(256) void spectral_balance_skip_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int32_t s_ch,
    int32_t h,
    int32_t w,
    float s_gain)
{
    // 16x16 output tile with 1-pixel halo -> 18x18 input tile in shared memory.
    constexpr int kBlk = 16;
    constexpr int kTile = kBlk + 2;
    __shared__ float sh_in[kTile][kTile];
    __shared__ float sh_h[kTile][kBlk];

    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t x = static_cast<int32_t>(blockIdx.x * kBlk + tx);
    const int32_t y = static_cast<int32_t>(blockIdx.y * kBlk + ty);
    const int32_t ch = static_cast<int32_t>(blockIdx.z);
    if (ch >= s_ch) return;

    const int64_t hw = static_cast<int64_t>(h) * w;
    const __nv_bfloat16* src = in + static_cast<int64_t>(ch) * hw;
    __nv_bfloat16* dst = out + static_cast<int64_t>(ch) * hw;

    const int32_t tile_x0 = static_cast<int32_t>(blockIdx.x * kBlk) - 1;
    const int32_t tile_y0 = static_cast<int32_t>(blockIdx.y * kBlk) - 1;
    for (int32_t sy = ty; sy < kTile; sy += kBlk) {
        const int32_t ny = max(0, min(h - 1, tile_y0 + sy));
        const int64_t row_off = static_cast<int64_t>(ny) * w;
        for (int32_t sx = tx; sx < kTile; sx += kBlk) {
            const int32_t nx = max(0, min(w - 1, tile_x0 + sx));
            sh_in[sy][sx] = __bfloat162float(src[row_off + nx]);
        }
    }
    __syncthreads();

    // Horizontal 3-tap [0.25, 0.5, 0.25] smoothing across all 18 tile rows.
    for (int32_t sy = ty; sy < kTile; sy += kBlk) {
        sh_h[sy][tx] = 0.25f * sh_in[sy][tx] + 0.5f * sh_in[sy][tx + 1] + 0.25f * sh_in[sy][tx + 2];
    }
    __syncthreads();

    if (x >= w || y >= h) return;
    const float low = 0.25f * sh_h[ty][tx] + 0.5f * sh_h[ty + 1][tx] + 0.25f * sh_h[ty + 2][tx];
    const float orig = sh_in[ty + 1][tx + 1];
    const float val = s_gain * low + (orig - low);
    dst[static_cast<int64_t>(y) * w + x] = __float2bfloat16_rn(val);
}

__global__ __launch_bounds__(256) void resize_nchw_bilinear_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t c,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    double scale_y,
    double scale_x)
{
    const int64_t dst_hw = static_cast<int64_t>(dst_h) * dst_w;
    const int64_t src_hw = static_cast<int64_t>(src_h) * src_w;
    const int64_t total = static_cast<int64_t>(c) * dst_hw;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int64_t ch = idx / dst_hw;
        const int64_t rem = idx - ch * dst_hw;
        const int32_t y = static_cast<int32_t>(rem / dst_w);
        const int32_t x = static_cast<int32_t>(rem - static_cast<int64_t>(y) * dst_w);

        const double fy = static_cast<double>(y) * scale_y;
        const int32_t y0 = static_cast<int32_t>(floor(fy));
        const int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
        const float wy = static_cast<float>(fy - static_cast<double>(y0));

        const double fx = static_cast<double>(x) * scale_x;
        const int32_t x0 = static_cast<int32_t>(floor(fx));
        const int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
        const float wx = static_cast<float>(fx - static_cast<double>(x0));

        const float* sp = src + ch * src_hw;
        const float v00 = sp[static_cast<int64_t>(y0) * src_w + x0];
        const float v01 = sp[static_cast<int64_t>(y0) * src_w + x1];
        const float v10 = sp[static_cast<int64_t>(y1) * src_w + x0];
        const float v11 = sp[static_cast<int64_t>(y1) * src_w + x1];
        const float top = fmaf(v01 - v00, wx, v00);
        const float bot = fmaf(v11 - v10, wx, v10);
        dst[idx] = fmaf(bot - top, wy, top);
    }
}

__global__ __launch_bounds__(256) void inpaint_blend_spatial_f32_kernel(
    const float* x_next,
    const float* __restrict__ known,
    const float* __restrict__ mask_1ch,
    float* out,
    int32_t c,
    int32_t hw,
    int32_t soft_enabled,
    float bias,
    float k,
    float center,
    float s0,
    float inv_span,
    int32_t use_sigmoid)
{
    const int64_t total = static_cast<int64_t>(c) * hw;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int64_t p = idx % hw;
        float m = mask_1ch[p];
        if (!isfinite(m)) {
            out[idx] = __int_as_float(0x7FC00000);
            continue;
        }
        if (soft_enabled) {
            if (m <= 0.0f) {
                m = 0.0f;
            } else if (m >= 1.0f) {
                m = 1.0f;
            } else {
                const float r = powf(m, bias);
                if (!use_sigmoid) {
                    m = r;
                } else {
                    const float sv = 1.0f / (1.0f + expf(-k * (r - center)));
                    m = fmaxf(0.0f, fminf(1.0f, (sv - s0) * inv_span));
                }
            }
        }
        const float kv = known[idx];
        out[idx] = fmaf(m, x_next[idx], fmaf(-m, kv, kv));
    }
}

__device__ __forceinline__ double rel_l1_block_sum_f64(double v, double* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    double tot = 0.0;
    if (warp == 0) {
        tot = (lane < num_warps) ? sh[lane] : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) sh[0] = tot;
    }
    __syncthreads();
    return sh[0];
}

__global__ __launch_bounds__(512) void rel_l1_single_cta_kernel(
    const float* __restrict__ curr,
    const float* __restrict__ prev,
    int64_t n,
    double norm_eps,
    float* __restrict__ d_out_rel_l1)
{
    __shared__ double sh_d[16];
    __shared__ double sh_p[16];
    double s_diff = 0.0;
    double s_prev = 0.0;
    int nonfin = 0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float cv = curr[i];
        const float pv = prev[i];
        if (!isfinite(cv) || !isfinite(pv)) {
            nonfin = 1;
        } else {
            s_diff += fabs(static_cast<double>(cv) - static_cast<double>(pv));
            s_prev += fabs(static_cast<double>(pv));
        }
    }
    const int any_nonfin = __syncthreads_or(nonfin);
    if (any_nonfin) {
        if (threadIdx.x == 0) *d_out_rel_l1 = __int_as_float(0x7FC00000);
        return;
    }
    const double tot_d = rel_l1_block_sum_f64(s_diff, sh_d);
    const double tot_p = rel_l1_block_sum_f64(s_prev, sh_p);
    if (threadIdx.x == 0) {
        const double res = (tot_d == 0.0) ? 0.0 : (tot_d / (tot_p + norm_eps));
        *d_out_rel_l1 = isfinite(res) ? static_cast<float>(res) : __int_as_float(0x7FC00000);
    }
}

__global__ __launch_bounds__(256) void rel_l1_accum_kernel(
    const float* __restrict__ curr,
    const float* __restrict__ prev,
    int64_t n,
    double* __restrict__ d_tmp_pair)
{
    __shared__ double sh_d[8];
    __shared__ double sh_p[8];
    double s_diff = 0.0;
    double s_prev = 0.0;
    int nonfin = 0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float cv = curr[i];
        const float pv = prev[i];
        if (!isfinite(cv) || !isfinite(pv)) {
            nonfin = 1;
        } else {
            s_diff += fabs(static_cast<double>(cv) - static_cast<double>(pv));
            s_prev += fabs(static_cast<double>(pv));
        }
    }
    const int any_nonfin = __syncthreads_or(nonfin);
    const double tot_d = rel_l1_block_sum_f64(s_diff, sh_d);
    const double tot_p = rel_l1_block_sum_f64(s_prev, sh_p);
    if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
        if (any_nonfin) {
            atomicExch(reinterpret_cast<unsigned long long*>(&d_tmp_pair[0]), 0x7FF8000000000000ULL);
        } else {
            if (tot_d != 0.0) atomicAdd(&d_tmp_pair[0], tot_d);
            if (tot_p != 0.0) atomicAdd(&d_tmp_pair[1], tot_p);
        }
#else
        (void)any_nonfin;
        (void)tot_d;
        (void)tot_p;
        __trap();
#endif
    }
}

__global__ void rel_l1_finalize_kernel(
    const double* __restrict__ d_tmp_pair,
    double norm_eps,
    float* __restrict__ d_out_rel_l1)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const double tot_d = d_tmp_pair[0];
        const double tot_p = d_tmp_pair[1];
        if (!isfinite(tot_d) || !isfinite(tot_p)) {
            *d_out_rel_l1 = __int_as_float(0x7FC00000);
        } else {
            const double res = (tot_d == 0.0) ? 0.0 : (tot_d / (tot_p + norm_eps));
            *d_out_rel_l1 = isfinite(res) ? static_cast<float>(res) : __int_as_float(0x7FC00000);
        }
    }
}

}  // namespace

extern "C" es_status_t es_diff_spectral_balance_bf16(
    const void* backbone_in,
    void* backbone_out,
    int32_t b_ch,
    const void* skip_in,
    void* skip_out,
    int32_t s_ch,
    int32_t h,
    int32_t w,
    float b_gain,
    float s_gain,
    es_stream_t stream)
{
    if (h <= 0 || w <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(b_gain) || b_gain < 0.0f || !isfinite(s_gain) || s_gain < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    const bool do_b = (backbone_in != nullptr || backbone_out != nullptr);
    const bool do_s = (skip_in != nullptr || skip_out != nullptr);
    if (!do_b && !do_s) return ES_OK;

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int64_t hw = static_cast<int64_t>(h) * w;

    if (do_b) {
        if (!backbone_in || !backbone_out || b_ch <= 0) return ES_ERR_INVALID_ARG;
        if (!(b_gain == 1.0f && backbone_in == backbone_out)) {
            const int64_t total_b = static_cast<int64_t>(b_ch) * hw;
            const int blocks = grid_for_elems(total_b, 256);
            spectral_scale_backbone_bf16_kernel<<<blocks, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(backbone_in),
                static_cast<__nv_bfloat16*>(backbone_out),
                b_ch, b_ch / 2, hw, b_gain);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        }
    }

    if (do_s) {
        if (!skip_in || !skip_out || skip_in == skip_out || s_ch <= 0 || s_ch > 65535) {
            return ES_ERR_INVALID_ARG;
        }
        if (s_gain == 1.0f) {
            const size_t bytes = static_cast<size_t>(s_ch) * static_cast<size_t>(hw) * sizeof(__nv_bfloat16);
            if (cudaMemcpyAsync(skip_out, skip_in, bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        } else {
            const int64_t gx64 = (static_cast<int64_t>(w) + 15LL) / 16LL;
            const int64_t gy64 = (static_cast<int64_t>(h) + 15LL) / 16LL;
            if (gx64 <= 0 || gx64 > 2147483647LL || gy64 <= 0 || gy64 > 65535LL) {
                return ES_ERR_INVALID_ARG;
            }
            const dim3 grid(static_cast<unsigned>(gx64), static_cast<unsigned>(gy64), static_cast<unsigned>(s_ch));
            const dim3 block(16, 16);
            spectral_balance_skip_bf16_kernel<<<grid, block, 0, s>>>(
                static_cast<const __nv_bfloat16*>(skip_in),
                static_cast<__nv_bfloat16*>(skip_out),
                s_ch, h, w, s_gain);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

extern "C" es_status_t es_diff_resize_nchw_bilinear_f32(
    const float* src,
    float* dst,
    int32_t c,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    es_stream_t stream)
{
    if (!src || !dst || c <= 0 || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (src_h == dst_h && src_w == dst_w) {
        if (src == dst) return ES_OK;
        const size_t elems = static_cast<size_t>(c) * static_cast<size_t>(src_h) * static_cast<size_t>(src_w);
        if (elems > SIZE_MAX / sizeof(float)) return ES_ERR_INVALID_ARG;
        return (cudaMemcpyAsync(dst, src, elems * sizeof(float), cudaMemcpyDeviceToDevice, s) == cudaSuccess)
            ? ES_OK : ES_ERR_CUDA;
    }
    if (src == dst) return ES_ERR_INVALID_ARG;
    const int64_t total = static_cast<int64_t>(c) * dst_h * dst_w;
    if (total <= 0) return ES_ERR_INVALID_ARG;
    const double scale_y = (dst_h > 1) ? (static_cast<double>(src_h - 1) / static_cast<double>(dst_h - 1)) : 0.0;
    const double scale_x = (dst_w > 1) ? (static_cast<double>(src_w - 1) / static_cast<double>(dst_w - 1)) : 0.0;
    const int blocks = grid_for_elems(total, 256);
    resize_nchw_bilinear_f32_kernel<<<blocks, 256, 0, s>>>(
        src, dst, c, src_h, src_w, dst_h, dst_w, scale_y, scale_x);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_inpaint_blend_spatial_f32(
    const float* x_next,
    const float* known,
    const float* mask_1ch,
    float* out,
    int32_t c,
    int32_t hw,
    int32_t soft_enabled,
    float step_frac,
    float schedule_bias,
    float transition_contrast,
    float preservation_strength,
    es_stream_t stream)
{
    if (!x_next || !known || !mask_1ch || !out || c <= 0 || hw <= 0) return ES_ERR_INVALID_ARG;
    float bias = 1.0f;
    float k = 0.0f;
    float center = 0.5f;
    float s0 = 0.0f;
    float inv_span = 1.0f;
    int32_t use_sigmoid = 0;
    if (soft_enabled) {
        if (!isfinite(step_frac) || step_frac < 0.0f || step_frac > 1.0f) return ES_ERR_INVALID_ARG;
        if (!isfinite(schedule_bias) || schedule_bias <= 0.0f) return ES_ERR_INVALID_ARG;
        if (!isfinite(transition_contrast) || transition_contrast < 0.0f) return ES_ERR_INVALID_ARG;
        if (!isfinite(preservation_strength)) return ES_ERR_INVALID_ARG;
        bias = schedule_bias;
        k = transition_contrast;
        const double ctr = fmax(0.1, fmin(0.9, 0.5 + 0.35 * static_cast<double>(preservation_strength) * static_cast<double>(step_frac)));
        center = static_cast<float>(ctr);
        if (k > 0.0f) {
            const double kd = static_cast<double>(k);
            const double s0d = 1.0 / (1.0 + exp(kd * ctr));
            const double s1d = 1.0 / (1.0 + exp(-kd * (1.0 - ctr)));
            const double span = s1d - s0d;
            if (span > 1e-12) {
                s0 = static_cast<float>(s0d);
                inv_span = static_cast<float>(1.0 / span);
                use_sigmoid = 1;
            }
        }
    }
    const int64_t total = static_cast<int64_t>(c) * hw;
    const int blocks = grid_for_elems(total, 256);
    inpaint_blend_spatial_f32_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x_next, known, mask_1ch, out, c, hw, soft_enabled ? 1 : 0,
        bias, k, center, s0, inv_span, use_sigmoid);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_rel_l1_delta_f32(
    const float* curr,
    const float* prev,
    int64_t n,
    double norm_eps,
    float* d_out_rel_l1,
    double* d_tmp_pair,
    es_stream_t stream)
{
    if (!curr || !prev || !d_out_rel_l1 || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(norm_eps) || norm_eps <= 0.0) return ES_ERR_INVALID_ARG;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (!d_tmp_pair || n <= 65536) {
        rel_l1_single_cta_kernel<<<1, 512, 0, s>>>(curr, prev, n, norm_eps, d_out_rel_l1);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }
    if (cudaMemsetAsync(d_tmp_pair, 0, 2 * sizeof(double), s) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    const int64_t b64 = (n + 255LL) / 256LL;
    const int blocks = static_cast<int>((b64 > 1024LL) ? 1024LL : b64);
    rel_l1_accum_kernel<<<blocks, 256, 0, s>>>(curr, prev, n, d_tmp_pair);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    rel_l1_finalize_kernel<<<1, 32, 0, s>>>(d_tmp_pair, norm_eps, d_out_rel_l1);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
