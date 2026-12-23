// EXLR8 trellis codebook kernels and GPU dispatch (FORMAT.md v4).
// Existing EXL3 codebook ids 0..5 are not touched; EXLR8 entry points accept
// ids 6..14 and validate widths/codebooks fail-closed.
#include "gemv/gemv_common.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using namespace es_exlr8;

namespace {

constexpr float k_r_scale = 0.08838834764831845f;  // 1 / sqrt(128)

cudaError_t exlr8_had(
    bool pre_scale, bool post_scale,
    const half* in, half* out, const half* scale_ptr,
    float extra_scale, int32_t rows, int32_t dim, cudaStream_t stream)
{
    if (rows >= 2) {
        return es_internal::es_had128_tc_mma_f16_pdl(
            pre_scale, post_scale, false, in, out, scale_ptr, rows, dim, stream, extra_scale, false);
    }
    return es_internal::es_exl3_launch_had128(
        pre_scale, post_scale, false, false, in, out, scale_ptr,
        k_r_scale * extra_scale, rows, dim, stream);
}

cublasStatus_t exlr8_gemm_f16(
    cublasHandle_t handle, const half* w_f16, const half* x_mat, half* y,
    int32_t rows, int32_t k_dim, int32_t n_dim, float alpha)
{
    const float beta = 0.0f;
    return cublasGemmEx(
        handle,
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

// ---------------------------------------------------------------------------
// Tile dequant kernels (stream order per tile)
// ---------------------------------------------------------------------------

template <bool OUT_F16>
__global__ __launch_bounds__(256)
void exlr8_tile_dequant_kernel(
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ scales_f16,
    int32_t num_tiles,
    int32_t kind,
    int32_t unit_bits,
    int32_t codebook_id,
    float global_scale,
    void* __restrict__ out)
{
    const int32_t tile = blockIdx.x;
    const int32_t j = threadIdx.x;
    if (tile >= num_tiles || j >= 256) return;
    const int32_t states = kind == 0 ? 256 : (kind == 1 ? 128 : 64);
    const int32_t nwords = (states * unit_bits) >> 5;
    const uint32_t* words = trellis + static_cast<size_t>(tile) * nwords;
    const float v = tile_stream_value(words, nwords, kind, unit_bits, codebook_id, j);
    float sc = global_scale;
    if (scales_f16 != nullptr) {
        sc *= __half2float(scales_f16[tile]);
    }
    if constexpr (OUT_F16) {
        // Match the legacy pair dequant path: decode to half, then multiply by the
        // half-rounded combined (global * per-tile) scale in half arithmetic.
        half hv = __float2half_rn(v);
        if (sc != 1.0f) {
            hv = __hmul(hv, __float2half_rn(sc));
        }
        reinterpret_cast<half*>(out)[static_cast<size_t>(tile) * 256 + j] = hv;
    } else {
        reinterpret_cast<float*>(out)[static_cast<size_t>(tile) * 256 + j] = v * sc;
    }
}

// ---------------------------------------------------------------------------
// Decode + placement into W_f16[k_dim, n_dim]
// ---------------------------------------------------------------------------

__device__ __forceinline__ void exlr8_tile_coords(
    int32_t t, int32_t ntiles, int32_t layout, int32_t& kt, int32_t& ct)
{
    if (layout == 0) {
        kt = t / ntiles;
        ct = t - kt * ntiles;
    } else {
        const int32_t per_unit = 8 * ntiles;
        const int32_t u = t / per_unit;
        const int32_t rem = t - u * per_unit;
        const int32_t b = rem >> 6;
        const int32_t rr = (rem >> 3) & 7;
        const int32_t c = rem & 7;
        kt = 8 * u + rr;
        ct = 8 * b + c;
    }
}

template <int CB>
__global__ __launch_bounds__(128)
void exlr8_recon_kernel(
    const uint32_t* __restrict__ trellis,
    half* __restrict__ w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t unit_bits,
    int32_t tile_words,
    int32_t layout)
{
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t ntiles = n_dim >> 4;
    const int32_t total_tiles = (k_dim >> 4) * ntiles;
    if (t >= total_tiles) return;

    int32_t kt = 0, ct = 0;
    exlr8_tile_coords(t, ntiles, layout, kt, ct);
    const uint32_t* words = trellis + static_cast<size_t>(t) * tile_words;

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = recon_stream_value_t<CB>(words, tile_words, unit_bits, (lane << 3) + i);
    }

    const int32_t r0 = 2 * (lane & 3);
    const int32_t c0 = lane >> 2;
    const int32_t base_r = kt * 16;
    const int32_t base_c = ct * 16;
    const int32_t rowoff[4] = {0, 1, 8, 9};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t dst = static_cast<size_t>(base_r + r0 + rowoff[i]) * n_dim + base_c + c0;
        w_f16[dst] = __float2half_rn(v[i]);
        w_f16[dst + 8] = __float2half_rn(v[4 + i]);
    }
}

__global__ __launch_bounds__(128)
void exlr8_recon_mixed_kernel(
    const uint32_t* __restrict__ trellis,
    half* __restrict__ w_f16,
    const uint8_t* __restrict__ unit_cb,
    int32_t num_units,
    int32_t unit_axis,
    int32_t bits_code,
    int32_t expected_tile_words,
    int32_t k_dim,
    int32_t n_dim,
    int32_t layout)
{
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t ntiles = n_dim >> 4;
    const int32_t total_tiles = (k_dim >> 4) * ntiles;
    if (t >= total_tiles) return;

    int32_t kt = 0, ct = 0;
    exlr8_tile_coords(t, ntiles, layout, kt, ct);
    const int32_t unit = unit_axis == 0 ? (ct >> 3) : (kt >> 3);
    const int32_t cb = (unit >= 0 && unit < num_units) ? static_cast<int32_t>(unit_cb[unit]) : -1;
    int kind = 0, unit_bits = 0;
    const bool ok = cb >= 0 && resolve_unit_width(cb, bits_code, &kind, &unit_bits);
    const int32_t words_needed = ok ? ((kind == 0 ? 256 : (kind == 1 ? 128 : 64)) * unit_bits) >> 5 : 0;

    const int32_t r0 = 2 * (lane & 3);
    const int32_t c0 = lane >> 2;
    const int32_t base_r = kt * 16;
    const int32_t base_c = ct * 16;
    const int32_t rowoff[4] = {0, 1, 8, 9};

    if (!ok || words_needed <= 0 || words_needed != expected_tile_words) {
        const half nan_h = __ushort_as_half(0x7e00u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t dst = static_cast<size_t>(base_r + r0 + rowoff[i]) * n_dim + base_c + c0;
            w_f16[dst] = nan_h;
            w_f16[dst + 8] = nan_h;
        }
        return;
    }

    const uint32_t* words = trellis + static_cast<size_t>(t) * words_needed;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = tile_stream_value(words, words_needed, kind, unit_bits, cb, (lane << 3) + i);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t dst = static_cast<size_t>(base_r + r0 + rowoff[i]) * n_dim + base_c + c0;
        w_f16[dst] = __float2half_rn(v[i]);
        w_f16[dst + 8] = __float2half_rn(v[4 + i]);
    }
}

// ---------------------------------------------------------------------------
// Native stores (mxfp4 / fp8b32) unit dequant
// ---------------------------------------------------------------------------

__device__ __forceinline__ float e8m0_to_f32(uint32_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(e << 23);
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t c) {
    float v;
    switch (c & 7u) {
        case 0: v = 0.0f; break;
        case 1: v = 0.5f; break;
        case 2: v = 1.0f; break;
        case 3: v = 1.5f; break;
        case 4: v = 2.0f; break;
        case 5: v = 3.0f; break;
        case 6: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return (c & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    const __half h = __half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3));
    return __half2float(h);
}

__global__ __launch_bounds__(256)
void exlr8_native_unit_kernel(
    const uint8_t* __restrict__ unit_bytes,
    int32_t store,
    int32_t proj,
    int32_t hidden_dim,
    half* __restrict__ out_f16)
{
    const int32_t out_rows = proj == 2 ? hidden_dim : 128;
    const int32_t out_cols = proj == 2 ? 128 : hidden_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(out_rows) * out_cols;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / out_cols);
    const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * out_cols);
    float val = 0.0f;

    if (store == 0) {
        // mxfp4: E2M1 nibbles, one E8M0 per 32 inputs.
        const int32_t half_h = hidden_dim >> 1;
        const int32_t scale_cols = hidden_dim >> 5;
        if (proj != 2) {
            const int32_t code_off = r * half_h + (c >> 1);
            const uint8_t byte = unit_bytes[code_off];
            const uint32_t code = (c & 1) ? (byte >> 4) : (byte & 0xFu);
            const int32_t scale_off = 128 * half_h + r * scale_cols + (c >> 5);
            val = e2m1_to_f32(code) * e8m0_to_f32(unit_bytes[scale_off]);
        } else {
            const int32_t code_off = r * 64 + (c >> 1);
            const uint8_t byte = unit_bytes[code_off];
            const uint32_t code = (c & 1) ? (byte >> 4) : (byte & 0xFu);
            const int32_t scale_off = hidden_dim * 64 + r * 4 + (c >> 5);
            val = e2m1_to_f32(code) * e8m0_to_f32(unit_bytes[scale_off]);
        }
    } else {
        // fp8b32: E4M3 bytes, one E8M0 per 32x32 block.
        const int32_t scale_cols = hidden_dim >> 5;
        if (proj != 2) {
            const int32_t fp8_off = r * hidden_dim + c;
            const int32_t scale_off = 128 * hidden_dim + (r >> 5) * scale_cols + (c >> 5);
            val = e4m3_byte_to_f32(unit_bytes[fp8_off]) * e8m0_to_f32(unit_bytes[scale_off]);
        } else {
            const int32_t fp8_off = r * 128 + c;
            const int32_t scale_off = hidden_dim * 128 + (r >> 5) * 4 + (c >> 5);
            val = e4m3_byte_to_f32(unit_bytes[fp8_off]) * e8m0_to_f32(unit_bytes[scale_off]);
        }
    }
    out_f16[idx] = __float2half_rn(val);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

template <int CB>
cudaError_t launch_recon_cb(
    const uint32_t* trellis, half* w_f16, int32_t k_dim, int32_t n_dim,
    int32_t unit_bits, int32_t tile_words, int32_t layout, cudaStream_t stream)
{
    const int32_t total_tiles = (k_dim >> 4) * (n_dim >> 4);
    const int32_t blocks = (total_tiles + 3) / 4;
    exlr8_recon_kernel<CB><<<blocks, 128, 0, stream>>>(
        trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout);
    return cudaGetLastError();
}

cudaError_t launch_recon_single(
    int32_t cb, const uint32_t* trellis, half* w_f16, int32_t k_dim, int32_t n_dim,
    int32_t unit_bits, int32_t tile_words, int32_t layout, cudaStream_t stream)
{
    switch (cb) {
        case CB_MCG: return launch_recon_cb<CB_MCG>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_MUL1: return launch_recon_cb<CB_MUL1>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_PMCGX: return launch_recon_cb<CB_PMCGX>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_PMUL1X: return launch_recon_cb<CB_PMUL1X>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_Q7X: return launch_recon_cb<CB_Q7X>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_MCG_F16: return launch_recon_cb<CB_MCG_F16>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_MUL1_F16: return launch_recon_cb<CB_MUL1_F16>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_PMCGX_F16: return launch_recon_cb<CB_PMCGX_F16>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        case CB_PMUL1X_F16: return launch_recon_cb<CB_PMUL1X_F16>(trellis, w_f16, k_dim, n_dim, unit_bits, tile_words, layout, stream);
        default: return cudaErrorInvalidValue;
    }
}

bool mixed_tile_words(int32_t bits_code, int32_t* out_words) {
    if (bits_code >= 201 && bits_code <= 205) {
        const int32_t k4 = bits_code - 200;
        if (k4 < 3 || k4 > 5) return false;
        *out_words = 2 * k4;
        return true;
    }
    if (bits_code >= 101 && bits_code <= 112) {
        *out_words = 4 * (bits_code - 100);
        return true;
    }
    if (bits_code >= 1 && bits_code <= 6) {
        *out_words = 8 * bits_code;
        return true;
    }
    return false;
}

es_status_t exlr8_gemv_had_common(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, half* w_f16, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_code, int32_t codebook_id, int32_t layout,
    const uint8_t* unit_cb, int32_t num_units, int32_t unit_axis,
    es_stream_t stream)
{
    if (!x || !trellis || !suh || !svh || !work_x || !w_f16 || !y) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || k_dim <= 0 || n_dim <= 0 || (k_dim & 127) != 0 || (n_dim & 127) != 0) return ES_ERR_INVALID_ARG;
    if (layout != 0 && layout != 1) return ES_ERR_INVALID_ARG;

    int kind = 0, unit_bits = 0, tile_words = 0;
    const bool mixed = unit_cb != nullptr;
    float out_scale = 1.0f;
    if (mixed) {
        if (codebook_id != 0 || num_units <= 0 || (unit_axis != 0 && unit_axis != 1)) return ES_ERR_INVALID_ARG;
        if (unit_axis == 0 && num_units != (n_dim >> 7)) return ES_ERR_INVALID_ARG;
        if (unit_axis == 1 && num_units != (k_dim >> 7)) return ES_ERR_INVALID_ARG;
        if (!mixed_tile_words(bits_code, &tile_words)) return ES_ERR_INVALID_ARG;
    } else {
        if (!resolve_width(codebook_id, bits_code, &kind, &unit_bits, &tile_words)) return ES_ERR_INVALID_ARG;
        if (codebook_id == CB_MUL1_F16 || codebook_id == CB_PMUL1X_F16) out_scale = C_MUL1;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const half* x_h = reinterpret_cast<const half*>(x);
    const half* suh_h = reinterpret_cast<const half*>(suh);
    const half* svh_h = reinterpret_cast<const half*>(svh);
    half* wx = reinterpret_cast<half*>(work_x);
    half* y_h = reinterpret_cast<half*>(y);

    cudaError_t err = exlr8_had(true, false, x_h, wx, suh_h, 1.0f, rows, k_dim, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    if (mixed) {
        const int32_t total_tiles = (k_dim >> 4) * (n_dim >> 4);
        const int32_t blocks = (total_tiles + 3) / 4;
        exlr8_recon_mixed_kernel<<<blocks, 128, 0, cu_stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), w_f16, unit_cb, num_units,
            unit_axis, bits_code, tile_words, k_dim, n_dim, layout);
    } else {
        err = launch_recon_single(
            codebook_id, reinterpret_cast<const uint32_t*>(trellis), w_f16,
            k_dim, n_dim, unit_bits, tile_words, layout, cu_stream);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    cublasHandle_t handle = es_internal::get_es_cublas_handle(cu_stream);
    if (!handle) return ES_ERR_CUDA;
    if (exlr8_gemm_f16(handle, w_f16, wx, y_h, rows, k_dim, n_dim, out_scale) != CUBLAS_STATUS_SUCCESS) {
        return ES_ERR_CUDA;
    }

    err = exlr8_had(false, true, y_h, y_h, svh_h, 1.0f, rows, n_dim, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    return ES_OK;
}

}  // namespace

extern "C" {

es_status_t es_exlr8_tile_dequant_f32(
    const void* trellis_bytes, int32_t num_tiles, int32_t bits_code, int32_t codebook_id,
    float global_scale, void* out_f32, es_stream_t stream)
{
    if (!trellis_bytes || !out_f32 || num_tiles <= 0) return ES_ERR_INVALID_ARG;
    int kind = 0, unit_bits = 0, tile_words = 0;
    if (!resolve_width(codebook_id, bits_code, &kind, &unit_bits, &tile_words)) return ES_ERR_INVALID_ARG;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    exlr8_tile_dequant_kernel<false><<<num_tiles, 256, 0, cu_stream>>>(
        reinterpret_cast<const uint32_t*>(trellis_bytes), nullptr, num_tiles, kind, unit_bits,
        codebook_id, global_scale, out_f32);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exlr8_tile_dequant_f16(
    const void* trellis_bytes, int32_t num_tiles, int32_t bits_code, int32_t codebook_id,
    const void* scales_f16, float global_scale, void* out_f16, es_stream_t stream)
{
    if (!trellis_bytes || !out_f16 || num_tiles <= 0) return ES_ERR_INVALID_ARG;
    int kind = 0, unit_bits = 0, tile_words = 0;
    if (!resolve_width(codebook_id, bits_code, &kind, &unit_bits, &tile_words)) return ES_ERR_INVALID_ARG;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    exlr8_tile_dequant_kernel<true><<<num_tiles, 256, 0, cu_stream>>>(
        reinterpret_cast<const uint32_t*>(trellis_bytes),
        reinterpret_cast<const half*>(scales_f16), num_tiles, kind, unit_bits,
        codebook_id, global_scale, out_f16);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exlr8_gemv_had(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_code, int32_t codebook_id, int32_t layout, es_stream_t stream)
{
    if (!x || !trellis || !suh || !svh || !work_x || !y) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || k_dim <= 0 || n_dim <= 0 || (k_dim & 127) != 0 || (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t recon_bytes = static_cast<size_t>(k_dim) * static_cast<size_t>(n_dim) * sizeof(half);
    half* w_f16 = es_internal::get_recon_f16_scratch(recon_bytes, reinterpret_cast<cudaStream_t>(stream));
    if (!w_f16) return ES_ERR_CUDA;
    return exlr8_gemv_had_common(
        x, trellis, suh, svh, work_x, w_f16, y, rows, k_dim, n_dim,
        bits_code, codebook_id, layout, nullptr, 0, 0, stream);
}

es_status_t es_exlr8_gemv_had_f16_scratch(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* w_f16_scratch, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_code, int32_t codebook_id, int32_t layout, es_stream_t stream)
{
    if (!w_f16_scratch) return ES_ERR_INVALID_ARG;
    return exlr8_gemv_had_common(
        x, trellis, suh, svh, work_x, reinterpret_cast<half*>(w_f16_scratch), y,
        rows, k_dim, n_dim, bits_code, codebook_id, layout, nullptr, 0, 0, stream);
}

es_status_t es_exlr8_gemv_had_mixed(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_code, const uint8_t* unit_codebook_ids, int32_t num_units,
    int32_t unit_axis, int32_t layout, es_stream_t stream)
{
    if (!x || !trellis || !suh || !svh || !work_x || !y || !unit_codebook_ids) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || k_dim <= 0 || n_dim <= 0 || (k_dim & 127) != 0 || (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t recon_bytes = static_cast<size_t>(k_dim) * static_cast<size_t>(n_dim) * sizeof(half);
    half* w_f16 = es_internal::get_recon_f16_scratch(recon_bytes, reinterpret_cast<cudaStream_t>(stream));
    if (!w_f16) return ES_ERR_CUDA;
    return exlr8_gemv_had_common(
        x, trellis, suh, svh, work_x, w_f16, y, rows, k_dim, n_dim,
        bits_code, 0, layout, unit_codebook_ids, num_units, unit_axis, stream);
}

es_status_t es_exlr8_native_unit_dequant_f16(
    const void* unit_bytes, int32_t store, int32_t proj, int32_t hidden_dim,
    void* out_f16, es_stream_t stream)
{
    if (!unit_bytes || !out_f16 || (store != 0 && store != 1) || (proj < 0 || proj > 2) ||
        hidden_dim <= 0 || (hidden_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t out_rows = proj == 2 ? hidden_dim : 128;
    const int64_t out_cols = proj == 2 ? 128 : hidden_dim;
    const int64_t total = out_rows * out_cols;
    const int64_t blocks = (total + 255) / 256;
    if (blocks > 2147483647LL) return ES_ERR_INVALID_ARG;
    exlr8_native_unit_kernel<<<static_cast<unsigned>(blocks), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t*>(unit_bytes), store, proj, hidden_dim,
        reinterpret_cast<half*>(out_f16));
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
