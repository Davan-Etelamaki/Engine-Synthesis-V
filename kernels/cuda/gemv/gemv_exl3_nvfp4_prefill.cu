#include "common/es_nvfp4_4over6.cuh"
#include "common/es_stream_scratch.cuh"
#include "gemv/gemv_common.cuh"
#include <atomic>
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <mutex>
#include <new>
#include <stdlib.h>

namespace {

static bool nvfp4_device_is_sm120_plus() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::atomic<int8_t> cached[16] = {};
    int8_t c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    int major = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               major >= 12);
    cached[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

static std::atomic<int32_t> g_prefill_nvfp4_enabled{-1};
static std::atomic<int> g_nvfp4_4over6_enabled{1};

// Two-level NVFP4 global scales: keep small EXL3 weights (~0.02-0.08) and FWHT activations
// inside the UE4M3 range [0.015625, 448.0] while providing headroom up to |x| <= 2688.0.
constexpr float NVFP4_GLOBAL_SCALE_W = 256.0f;
constexpr float NVFP4_GLOBAL_SCALE_X = 8.0f;
constexpr float NVFP4_MATMUL_ALPHA = 1.0f / (NVFP4_GLOBAL_SCALE_W * NVFP4_GLOBAL_SCALE_X);

__device__ __forceinline__ size_t nvfp4_sf_swizzle_tile4_offset(
    int32_t row, int32_t k_tile, int32_t k_sf_tiles)
{
    const size_t r_tile = (size_t)(row >> 7);
    const size_t sub_r = (size_t)((row >> 5) & 3);
    const size_t r32 = (size_t)(row & 31);
    return (r_tile * (size_t)k_sf_tiles + (size_t)k_tile) * 512ULL + r32 * 16ULL + sub_r * 4ULL;
}

// Reconstruct EXL3 trellis weights [K/16, N/16, TILE_U32] directly into:
//   W_fp4[N, K/2] (row-major E2M1x2, col-major [K, N] for cublasLtMatmul TN)
//   W_sf[N_tiles * K_sf_tiles * 512] (cuBLASLt 128x4 swizzled UE4M3 scale factors)
// Grid: (ntiles, k_dim / 64, 1), block: 128 (4 warps/CTA = 4 K-tiles = 64 K = 1 k_tile).
// Requires (k_dim & 63) == 0 and (n_dim & 15) == 0.
template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_nvfp4_kernel(
    const uint32_t* __restrict__ B32,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ W_sf,
    int32_t k_dim,
    int32_t n_dim,
    int use_4over6)
{
    constexpr int KT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = (int)blockIdx.x;
    const int kt_blk = (int)blockIdx.y;
    const int kt = kt_blk * KT_PER_BLK + warp_id;
    const int ntiles = n_dim >> 4;
    const int k_sf_tiles = k_dim >> 6;

    if (nt >= ntiles) {
        if (threadIdx.x < 16) {
            const int r = threadIdx.x;
            const size_t sf_off = nvfp4_sf_swizzle_tile4_offset(nt * 16 + r, kt_blk, k_sf_tiles);
            *reinterpret_cast<uint32_t*>(W_sf + sf_off) = 0u;
        }
        return;
    }

    alignas(16) __shared__ uint2 sh_w[16][4];
    alignas(4) __shared__ uint8_t sh_sf[16][4];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 5 ? KT_PER_BLK : 1][bits > 5 ? 64 : 1];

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

    // 4 consecutive lanes (kl=0..3) hold 16 consecutive K elements for dn0 and for dn1.
    uint8_t sf0_u8 = 0, q0_lo = 0, q0_hi = 0;
    es_internal::es_nvfp4_quant4_warp_h2(
        f0[0], f0[1],
        NVFP4_GLOBAL_SCALE_W, use_4over6, sf0_u8, q0_lo, q0_hi);
    uint32_t b0_lo = (uint32_t)q0_lo;
    uint32_t b0_hi = (uint32_t)q0_hi;

    uint8_t sf1_u8 = 0, q1_lo = 0, q1_hi = 0;
    es_internal::es_nvfp4_quant4_warp_h2(
        f1[0], f1[1],
        NVFP4_GLOBAL_SCALE_W, use_4over6, sf1_u8, q1_lo, q1_hi);
    uint32_t b1_lo = (uint32_t)q1_lo;
    uint32_t b1_hi = (uint32_t)q1_hi;

    // Pack 4 lanes' bytes into 2x32-bit words (8 bytes = 16 FP4 elements) on kl == 0.
    uint32_t p0_lo = b0_lo | (__shfl_down_sync(0xffffffffu, b0_lo, 1) << 8);
    p0_lo |= (__shfl_down_sync(0xffffffffu, p0_lo, 2) << 16);
    uint32_t p0_hi = b0_hi | (__shfl_down_sync(0xffffffffu, b0_hi, 1) << 8);
    p0_hi |= (__shfl_down_sync(0xffffffffu, p0_hi, 2) << 16);

    uint32_t p1_lo = b1_lo | (__shfl_down_sync(0xffffffffu, b1_lo, 1) << 8);
    p1_lo |= (__shfl_down_sync(0xffffffffu, p1_lo, 2) << 16);
    uint32_t p1_hi = b1_hi | (__shfl_down_sync(0xffffffffu, b1_hi, 1) << 8);
    p1_hi |= (__shfl_down_sync(0xffffffffu, p1_hi, 2) << 16);

    if (kl == 0) {
        sh_w[dn0][warp_id] = make_uint2(p0_lo, p0_hi);
        sh_w[dn1][warp_id] = make_uint2(p1_lo, p1_hi);
        sh_sf[dn0][warp_id] = sf0_u8;
        sh_sf[dn1][warp_id] = sf1_u8;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const int r = threadIdx.x >> 1;
        const int h = threadIdx.x & 1;
        const uint4 v = reinterpret_cast<const uint4*>(&sh_w[r][0])[h];
        *reinterpret_cast<uint4*>(
            W_fp4 + (size_t)(nt * 16 + r) * (size_t)(k_dim >> 1) + (size_t)kt_blk * 32 + (size_t)h * 16) = v;
    }
    if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        const uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sh_sf[r][0]);
        const size_t sf_off = nvfp4_sf_swizzle_tile4_offset(nt * 16 + r, kt_blk, k_sf_tiles);
        *reinterpret_cast<uint32_t*>(W_sf + sf_off) = sf4;
    }
}

template <int bits>
static cudaError_t launch_exl3_reconstruct_nvfp4_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, uint8_t* W_fp4, uint8_t* W_sf,
    int32_t k_dim, int32_t n_dim, int32_t cb, int use_4over6)
{
    switch (cb) {
        case 0:
            exl3_reconstruct_nvfp4_kernel<bits, 0><<<grid, block, 0, stream>>>(B32, W_fp4, W_sf, k_dim, n_dim, use_4over6);
            return cudaGetLastError();
        case 1:
            exl3_reconstruct_nvfp4_kernel<bits, 1><<<grid, block, 0, stream>>>(B32, W_fp4, W_sf, k_dim, n_dim, use_4over6);
            return cudaGetLastError();
        case 2:
            exl3_reconstruct_nvfp4_kernel<bits, 2><<<grid, block, 0, stream>>>(B32, W_fp4, W_sf, k_dim, n_dim, use_4over6);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

static cudaError_t launch_exl3_reconstruct_nvfp4_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, uint8_t* W_fp4, uint8_t* W_sf,
    int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb, int use_4over6)
{
    switch (bits) {
        case 1: return launch_exl3_reconstruct_nvfp4_cb<1>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        case 2: return launch_exl3_reconstruct_nvfp4_cb<2>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        case 3: return launch_exl3_reconstruct_nvfp4_cb<3>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        case 4: return launch_exl3_reconstruct_nvfp4_cb<4>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        case 5: return launch_exl3_reconstruct_nvfp4_cb<5>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        case 6: return launch_exl3_reconstruct_nvfp4_cb<6>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        case 7: return launch_exl3_reconstruct_nvfp4_cb<7>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        case 8: return launch_exl3_reconstruct_nvfp4_cb<8>(grid, block, stream, B32, W_fp4, W_sf, k_dim, n_dim, cb, use_4over6);
        default: return cudaErrorInvalidValue;
    }
}

// Fused suh + FWHT-128 + E2M1 pack + 128x4 swizzled UE4M3 scales in 1 pass (zero FP16 round-trip).
// Grid: ((rows + 3) / 4, k_dim / 128, 1), block: 128 (4 warps/CTA).
// Requires (k_dim & 127) == 0.
__global__ __launch_bounds__(128)
void exl3_had_128_to_nvfp4_kernel(
    const half* __restrict__ input_ptr,
    const half* __restrict__ suh,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    const float r_scale,
    int32_t rows,
    int32_t k_dim,
    int use_4over6)
{
    const int warp = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    const int h_blk = (int)blockIdx.y;
    const int k_sf_tiles = k_dim >> 6;
    if (row >= rows) {
        if (t == 0 || t == 16) {
            const int k_tile = h_blk * 2 + (t >> 4);
            const size_t sf_off = nvfp4_sf_swizzle_tile4_offset(row, k_tile, k_sf_tiles);
            *reinterpret_cast<uint32_t*>(out_sf + sf_off) = 0u;
        }
        return;
    }

    const int koff = h_blk * 128;

    es_half4 v = es_load_128_half_warp(input_ptr + (size_t)row * (size_t)k_dim + koff, t);
    if (suh) {
        es_half4 sc = es_load_128_half_warp(suh + koff, t);
        v.x = __hmul2(v.x, sc.x);
        v.y = __hmul2(v.y, sc.y);
    }

    float2 f01 = __half22float2(v.x);
    float2 f23 = __half22float2(v.y);
    float o0, o1, o2, o3;
    if (suh) {
        float s0 = f01.x + f01.y, d0 = f01.x - f01.y;
        float s1 = f23.x + f23.y, d1 = f23.x - f23.y;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, t);
        o0 = h0 * r_scale;
        o1 = h1 * r_scale;
        o2 = h2 * r_scale;
        o3 = h3 * r_scale;
    } else {
        o0 = f01.x;
        o1 = f01.y;
        o2 = f23.x;
        o3 = f23.y;
    }

    // 4 consecutive lanes hold 16 consecutive K elements.
    uint8_t sf_u8 = 0, q01 = 0, q23 = 0;
    es_internal::es_nvfp4_quant4_warp(
        o0, o1, o2, o3, NVFP4_GLOBAL_SCALE_X, use_4over6, sf_u8, q01, q23);

    uint32_t p16 = (uint32_t)q01 | ((uint32_t)q23 << 8);
    uint32_t p32 = p16 | (__shfl_down_sync(0xffffffffu, p16, 1) << 16);
    if ((t & 1) == 0) {
        reinterpret_cast<uint32_t*>(
            out_fp4 + (size_t)row * (size_t)(k_dim >> 1) + (size_t)h_blk * 64)[t >> 1] = p32;
    }

    // Pack 4 consecutive UE4M3 scales (lanes 0,4,8,12 -> k_tile0; lanes 16,20,24,28 -> k_tile1).
    uint32_t sf_w = (uint32_t)sf_u8;
    sf_w |= (__shfl_down_sync(0xffffffffu, sf_w, 4) << 8);
    sf_w |= (__shfl_down_sync(0xffffffffu, sf_w, 8) << 16);
    if (t == 0 || t == 16) {
        const int k_tile = h_blk * 2 + (t >> 4);
        const size_t sf_off = nvfp4_sf_swizzle_tile4_offset(row, k_tile, k_sf_tiles);
        *reinterpret_cast<uint32_t*>(out_sf + sf_off) = sf_w;
    }
}

// Direct FP16 -> NVFP4 + 128x4 swizzled UE4M3 scales for !suh when (k_dim & 63) == 0.
// Grid: ((rows + 3) / 4, k_dim / 64, 1), block: 128 (4 warps/CTA, each warp handles 64 K elements).
__global__ __launch_bounds__(128)
void exl3_f16_64_to_nvfp4_kernel(
    const half* __restrict__ input_ptr,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    int32_t rows,
    int32_t k_dim,
    int use_4over6)
{
    const int warp = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    const int k_tile = (int)blockIdx.y;
    const int k_sf_tiles = k_dim >> 6;
    if (row >= rows) {
        if (t == 0) {
            const size_t sf_off = nvfp4_sf_swizzle_tile4_offset(row, k_tile, k_sf_tiles);
            *reinterpret_cast<uint32_t*>(out_sf + sf_off) = 0u;
        }
        return;
    }

    const int koff = k_tile * 64;

    // Lanes 0..15 load 4 halfs each (64 elements total); lanes 16..31 are idle.
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (t < 16) {
        es_half4 v = reinterpret_cast<const es_half4*>(
            input_ptr + (size_t)row * (size_t)k_dim + koff)[t];
        float2 f01 = __half22float2(v.x);
        float2 f23 = __half22float2(v.y);
        o0 = f01.x; o1 = f01.y; o2 = f23.x; o3 = f23.y;
    }

    uint8_t sf_u8 = 0, q01 = 0, q23 = 0;
    es_internal::es_nvfp4_quant4_warp(
        o0, o1, o2, o3, NVFP4_GLOBAL_SCALE_X, use_4over6, sf_u8, q01, q23);

    uint32_t p16 = (uint32_t)q01 | ((uint32_t)q23 << 8);
    uint32_t p32 = p16 | (__shfl_down_sync(0xffffffffu, p16, 1) << 16);
    if (t < 16 && (t & 1) == 0) {
        reinterpret_cast<uint32_t*>(
            out_fp4 + (size_t)row * (size_t)(k_dim >> 1) + (size_t)k_tile * 32)[t >> 1] = p32;
    }

    uint32_t sf_w = (uint32_t)sf_u8;
    sf_w |= (__shfl_down_sync(0xffffffffu, sf_w, 4) << 8);
    sf_w |= (__shfl_down_sync(0xffffffffu, sf_w, 8) << 16);
    if (t == 0) {
        const size_t sf_off = nvfp4_sf_swizzle_tile4_offset(row, k_tile, k_sf_tiles);
        *reinterpret_cast<uint32_t*>(out_sf + sf_off) = sf_w;
    }
}

struct Nvfp4CublasLtApi {
    using CreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
    using DestroyFn = cublasStatus_t (*)(cublasLtHandle_t);
    using DescCreateFn = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using DescSetAttrFn = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using DescDestroyFn = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using LayoutCreateFn = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using LayoutSetAttrFn = cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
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
    DestroyFn destroy = nullptr;
    DescCreateFn desc_create = nullptr;
    DescSetAttrFn desc_set_attr = nullptr;
    DescDestroyFn desc_destroy = nullptr;
    LayoutCreateFn layout_create = nullptr;
    LayoutSetAttrFn layout_set_attr = nullptr;
    LayoutDestroyFn layout_destroy = nullptr;
    PrefCreateFn pref_create = nullptr;
    PrefSetAttrFn pref_set_attr = nullptr;
    PrefDestroyFn pref_destroy = nullptr;
    HeuristicFn get_heuristic = nullptr;
    MatmulFn matmul = nullptr;
    bool ready = false;
};

static const Nvfp4CublasLtApi& get_nvfp4_cublaslt_api() {
    static Nvfp4CublasLtApi api;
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
        api.create          = reinterpret_cast<Nvfp4CublasLtApi::CreateFn>(resolve(dl, "cublasLtCreate"));
        api.destroy         = reinterpret_cast<Nvfp4CublasLtApi::DestroyFn>(resolve(dl, "cublasLtDestroy"));
        api.desc_create     = reinterpret_cast<Nvfp4CublasLtApi::DescCreateFn>(resolve(dl, "cublasLtMatmulDescCreate"));
        api.desc_set_attr   = reinterpret_cast<Nvfp4CublasLtApi::DescSetAttrFn>(resolve(dl, "cublasLtMatmulDescSetAttribute"));
        api.desc_destroy    = reinterpret_cast<Nvfp4CublasLtApi::DescDestroyFn>(resolve(dl, "cublasLtMatmulDescDestroy"));
        api.layout_create   = reinterpret_cast<Nvfp4CublasLtApi::LayoutCreateFn>(resolve(dl, "cublasLtMatrixLayoutCreate"));
        api.layout_set_attr = reinterpret_cast<Nvfp4CublasLtApi::LayoutSetAttrFn>(resolve(dl, "cublasLtMatrixLayoutSetAttribute"));
        api.layout_destroy  = reinterpret_cast<Nvfp4CublasLtApi::LayoutDestroyFn>(resolve(dl, "cublasLtMatrixLayoutDestroy"));
        api.pref_create     = reinterpret_cast<Nvfp4CublasLtApi::PrefCreateFn>(resolve(dl, "cublasLtMatmulPreferenceCreate"));
        api.pref_set_attr   = reinterpret_cast<Nvfp4CublasLtApi::PrefSetAttrFn>(resolve(dl, "cublasLtMatmulPreferenceSetAttribute"));
        api.pref_destroy    = reinterpret_cast<Nvfp4CublasLtApi::PrefDestroyFn>(resolve(dl, "cublasLtMatmulPreferenceDestroy"));
        api.get_heuristic   = reinterpret_cast<Nvfp4CublasLtApi::HeuristicFn>(resolve(dl, "cublasLtMatmulAlgoGetHeuristic"));
        api.matmul          = reinterpret_cast<Nvfp4CublasLtApi::MatmulFn>(resolve(dl, "cublasLtMatmul"));
        api.ready = api.create && api.desc_create && api.desc_set_attr && api.desc_destroy &&
                    api.layout_create && api.layout_set_attr && api.layout_destroy &&
                    api.pref_create && api.pref_set_attr && api.pref_destroy &&
                    api.get_heuristic && api.matmul;
    });
    return api;
}

struct Nvfp4RetiredPtr {
    void* ptr;
    Nvfp4RetiredPtr* next;
};

constexpr int kNvfp4MaxStreams = 16;

static int nvfp4_get_stream_slot(
    cudaStream_t (&streams)[kNvfp4MaxStreams],
    bool (&valid)[kNvfp4MaxStreams],
    cudaStream_t s)
{
    for (int i = 0; i < kNvfp4MaxStreams; ++i) {
        if (valid[i] && streams[i] == s) return i;
    }
    for (int i = 0; i < kNvfp4MaxStreams; ++i) {
        if (!valid[i]) {
            valid[i] = true;
            streams[i] = s;
            return i;
        }
    }
    return -1;
}

struct Nvfp4ScratchTable {
    std::mutex mu;
    cudaStream_t streams[4][16][kNvfp4MaxStreams] = {};
    bool valid[4][16][kNvfp4MaxStreams] = {};
    uint8_t* ptrs[4][16][kNvfp4MaxStreams] = {};
    size_t caps[4][16][kNvfp4MaxStreams] = {};
    bool pinned[4][16][kNvfp4MaxStreams] = {};
    Nvfp4RetiredPtr* retired[4][16][kNvfp4MaxStreams] = {};
};

static Nvfp4ScratchTable& nvfp4_scratch_table() {
    static Nvfp4ScratchTable* tbl = new Nvfp4ScratchTable();
    return *tbl;
}

struct Nvfp4PlanCacheEntry {
    bool valid = false;
    int dev = -1;
    int32_t B = 0, M = 0, N = 0, K = 0, ldc = 0;
    size_t ws_bytes = 0;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo = {};
};

constexpr int kNvfp4PlanCacheSz = 256;
constexpr int kNvfp4PlanProbeMax = 16;

struct Nvfp4LtPlanTable {
    std::mutex slot_table_mu;
    std::mutex slot_mu[16][kNvfp4MaxStreams];
    cublasLtHandle_t handles[16][kNvfp4MaxStreams] = {};
    cudaStream_t ws_streams[16][kNvfp4MaxStreams] = {};
    bool ws_valid[16][kNvfp4MaxStreams] = {};
    void* ws_ptrs[16][kNvfp4MaxStreams] = {};
    size_t ws_caps[16][kNvfp4MaxStreams] = {};
    Nvfp4PlanCacheEntry* plan_caches[16][kNvfp4MaxStreams] = {};
};

static Nvfp4LtPlanTable& nvfp4_lt_plan_table() {
    static Nvfp4LtPlanTable* tbl = new Nvfp4LtPlanTable();
    return *tbl;
}

static uint8_t* get_nvfp4_scratch_slot(int slot, size_t need_bytes, cudaStream_t s) {
    if (need_bytes == 0 || slot < 0 || slot >= 4) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(s, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    auto& tbl = nvfp4_scratch_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    const int st_idx = nvfp4_get_stream_slot(tbl.streams[slot][dev], tbl.valid[slot][dev], s);
    if (st_idx < 0) return nullptr;
    if (tbl.ptrs[slot][dev][st_idx] && tbl.caps[slot][dev][st_idx] >= need_bytes) {
        if (capturing) tbl.pinned[slot][dev][st_idx] = true;
        return tbl.ptrs[slot][dev][st_idx];
    }
    if (capturing) return nullptr;
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (tbl.ptrs[slot][dev][st_idx]) {
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(p);
            return nullptr;
        }
        if (tbl.pinned[slot][dev][st_idx]) {
            tbl.retired[slot][dev][st_idx] = new Nvfp4RetiredPtr{
                tbl.ptrs[slot][dev][st_idx], tbl.retired[slot][dev][st_idx]};
        } else if (cudaFree(tbl.ptrs[slot][dev][st_idx]) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        tbl.pinned[slot][dev][st_idx] = false;
    }
    tbl.ptrs[slot][dev][st_idx] = p;
    tbl.caps[slot][dev][st_idx] = need_bytes;
    return p;
}

}  // namespace

extern "C" {

void es_set_prefill_nvfp4_enabled(int32_t enabled) {
    g_prefill_nvfp4_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

int32_t es_get_prefill_nvfp4_enabled(void) {
    if (!nvfp4_device_is_sm120_plus()) return 0;
    int32_t v = g_prefill_nvfp4_enabled.load(std::memory_order_relaxed);
    if (v < 0) {
        // Enabled by default on sm_120+ (arch gate above); EXL3_PREFILL_FP4=0 opts out.
        const char* env = getenv("EXL3_PREFILL_FP4");
        v = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
        g_prefill_nvfp4_enabled.store(v, std::memory_order_relaxed);
    }
    return v;
}

void es_set_nvfp4_4over6_enabled(int en) {
    g_nvfp4_4over6_enabled.store(en ? 1 : 0, std::memory_order_relaxed);
}

int es_get_nvfp4_4over6_enabled(void) {
    return g_nvfp4_4over6_enabled.load(std::memory_order_relaxed);
}

}  // extern "C"

namespace es_internal {

bool run_cublaslt_nvfp4_matmul(
    const void* a_fp4_bmk,
    const void* a_sf,
    const void* b_fp4_bnk,
    const void* b_sf,
    void* c_f16_bnm,
    int32_t B,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t ldc,
    cudaStream_t stream)
{
    if (!nvfp4_device_is_sm120_plus()) return false;
    const Nvfp4CublasLtApi& api = get_nvfp4_cublaslt_api();
    if (!api.ready) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    using PlanCacheEntry = Nvfp4PlanCacheEntry;
    constexpr int CACHE_SZ = kNvfp4PlanCacheSz;
    constexpr int PROBE_MAX = kNvfp4PlanProbeMax;

    cublasLtHandle_t lt_h = nullptr;
    void* ws_ptr = nullptr;
    size_t ws_bytes = 0;
    bool plan_hit = false;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulAlgo_t cached_algo = {};

    auto& ptbl = nvfp4_lt_plan_table();

    uint32_t h = ((uint32_t)dev * 2654435761u) ^ ((uint32_t)B * 40503u) ^
                 ((uint32_t)M * 2246822519u) ^ ((uint32_t)N * 3266489917u) ^
                 ((uint32_t)K * 668265263u) ^ ((uint32_t)ldc * 374761393u);
    int base_slot = (int)(h & (CACHE_SZ - 1));

    int stream_slot = -1;
    {
        std::lock_guard<std::mutex> tbl_lock(ptbl.slot_table_mu);
        stream_slot = nvfp4_get_stream_slot(ptbl.ws_streams[dev], ptbl.ws_valid[dev], stream);
    }
    if (stream_slot < 0) return false;

    std::lock_guard<std::mutex> lock(ptbl.slot_mu[dev][stream_slot]);
    lt_h = ptbl.handles[dev][stream_slot];
    if (!lt_h) {
        if (api.create(&lt_h) != CUBLAS_STATUS_SUCCESS) return false;
        ptbl.handles[dev][stream_slot] = lt_h;
    }
    if (!ptbl.ws_ptrs[dev][stream_slot]) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                          cap_status != cudaStreamCaptureStatusNone);
        if (!capturing) {
            size_t want = 32ULL * 1024ULL * 1024ULL;
            void* p = nullptr;
            if (cudaMalloc(&p, want) == cudaSuccess) {
                ptbl.ws_ptrs[dev][stream_slot] = p;
                ptbl.ws_caps[dev][stream_slot] = want;
            }
        }
    }
    ws_ptr = ptbl.ws_ptrs[dev][stream_slot];
    ws_bytes = ptbl.ws_caps[dev][stream_slot];

    PlanCacheEntry* plan_cache = ptbl.plan_caches[dev][stream_slot];
    if (!plan_cache) {
        plan_cache = new (std::nothrow) PlanCacheEntry[CACHE_SZ]();
        if (!plan_cache) return false;
        ptbl.plan_caches[dev][stream_slot] = plan_cache;
    }
    for (int p = 0; p < PROBE_MAX; ++p) {
        const PlanCacheEntry& e = plan_cache[(base_slot + p) & (CACHE_SZ - 1)];
        if (!e.valid) break;
        if (e.dev == dev && e.B == B && e.M == M && e.N == N && e.K == K && e.ldc == ldc &&
            e.ws_bytes == ws_bytes) {
            op_desc = e.op_desc;
            a_desc = e.a_desc;
            b_desc = e.b_desc;
            c_desc = e.c_desc;
            cached_algo = e.algo;
            plan_hit = true;
            break;
        }
    }

    if (!plan_hit) {
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup_new = [&]() {
            if (pref) api.pref_destroy(pref);
            if (c_desc) api.layout_destroy(c_desc);
            if (b_desc) api.layout_destroy(b_desc);
            if (a_desc) api.layout_destroy(a_desc);
            if (op_desc) api.desc_destroy(op_desc);
        };

        if (api.desc_create(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }
        cublasOperation_t op_t = CUBLAS_OP_T;
        cublasOperation_t op_n = CUBLAS_OP_N;
        int32_t sf_mode = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        if (api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sf_mode, sizeof(sf_mode)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sf_mode, sizeof(sf_mode)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf, sizeof(a_sf)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }

        if (api.layout_create(&a_desc, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)M, (int64_t)K) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&b_desc, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)N, (int64_t)K) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&c_desc, CUDA_R_16F, (uint64_t)M, (uint64_t)N, (int64_t)ldc) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }

        if (B > 1) {
            int32_t batch_cnt = B;
            int64_t strA = (int64_t)M * (int64_t)K;
            int64_t strB = (int64_t)N * (int64_t)K;
            int64_t strC = (int64_t)ldc * (int64_t)N;
            if (api.layout_set_attr(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC)) != CUBLAS_STATUS_SUCCESS) {
                cleanup_new();
                return false;
            }
        }

        if (api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }
        uint64_t max_ws = (uint64_t)ws_bytes;
        if (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }

        cublasLtMatmulHeuristicResult_t heur = {};
        int returned = 0;
        cublasStatus_t hst = api.get_heuristic(
            lt_h, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
        api.pref_destroy(pref);
        pref = nullptr;
        if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            cleanup_new();
            return false;
        }
        cached_algo = heur.algo;

        int ins_slot = base_slot;
        for (int p = 0; p < PROBE_MAX; ++p) {
            int s = (base_slot + p) & (CACHE_SZ - 1);
            if (!plan_cache[s].valid) {
                ins_slot = s;
                break;
            }
        }
        PlanCacheEntry& dst = plan_cache[ins_slot];
        if (dst.valid) {
            if (dst.c_desc) api.layout_destroy(dst.c_desc);
            if (dst.b_desc) api.layout_destroy(dst.b_desc);
            if (dst.a_desc) api.layout_destroy(dst.a_desc);
            if (dst.op_desc) api.desc_destroy(dst.op_desc);
        }
        dst = PlanCacheEntry{true, dev, B, M, N, K, ldc, ws_bytes,
                             op_desc, a_desc, b_desc, c_desc, cached_algo};
    }

    if (api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf, sizeof(a_sf)) != CUBLAS_STATUS_SUCCESS ||
        api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    const float alpha = NVFP4_MATMUL_ALPHA;
    const float beta = 0.0f;
    cublasStatus_t st = api.matmul(
        lt_h, op_desc, &alpha,
        a_fp4_bmk, a_desc,
        b_fp4_bnk, b_desc,
        &beta,
        c_f16_bnm, c_desc,
        c_f16_bnm, c_desc,
        &cached_algo, ws_ptr, ws_bytes, stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

bool es_exl3_try_nvfp4_prefill(
    const half* x,
    const uint32_t* trellis,
    const half* suh,
    const half* svh,
    half* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_per_weight,
    int32_t codebook_id,
    cudaStream_t stream,
    cudaError_t* out_err)
{
    if (rows < 64 || (k_dim & 63) != 0 || (n_dim & 15) != 0 || !es_get_prefill_nvfp4_enabled()) {
        return false;
    }
    if (suh && (k_dim & 127) != 0) {
        return false;
    }
    if (svh && (n_dim & 127) != 0) {
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }

    const size_t w_fp4_bytes = (size_t)n_dim * (size_t)(k_dim >> 1);
    const size_t x_fp4_bytes = (size_t)rows * (size_t)(k_dim >> 1);
    const size_t k_sf_tiles = (size_t)(k_dim >> 6);
    const size_t w_sf_bytes = ((size_t)(n_dim + 127) / 128ULL) * k_sf_tiles * 512ULL;
    const size_t x_sf_bytes = ((size_t)(rows + 127) / 128ULL) * k_sf_tiles * 512ULL;

    if (w_fp4_bytes > get_recon_f16_max_bytes()) {
        return false;
    }

    uint8_t* w_fp4 = reinterpret_cast<uint8_t*>(get_recon_f16_scratch(w_fp4_bytes, stream));
    uint8_t* x_fp4 = w_fp4 ? get_nvfp4_scratch_slot(0, x_fp4_bytes, stream) : nullptr;
    uint8_t* w_sf  = x_fp4 ? get_nvfp4_scratch_slot(1, w_sf_bytes, stream) : nullptr;
    uint8_t* x_sf  = w_sf  ? get_nvfp4_scratch_slot(2, x_sf_bytes, stream) : nullptr;
    if (!w_fp4 || !x_fp4 || !w_sf || !x_sf) {
        return false;
    }

    constexpr float r_scale = 0.088388347648f;
    const int use_4over6 = es_get_nvfp4_4over6_enabled();
    cudaError_t err = cudaSuccess;
    const unsigned x_grid_rows = (unsigned)(((rows + 127) >> 7) << 5);
    if (suh || (k_dim & 127) == 0) {
        dim3 x_grid(x_grid_rows, (unsigned)(k_dim >> 7), 1);
        exl3_had_128_to_nvfp4_kernel<<<x_grid, 128, 0, stream>>>(
            x, suh, x_fp4, x_sf, r_scale, rows, k_dim, use_4over6);
        err = cudaGetLastError();
    } else {
        dim3 x_grid(x_grid_rows, (unsigned)(k_dim >> 6), 1);
        exl3_f16_64_to_nvfp4_kernel<<<x_grid, 128, 0, stream>>>(
            x, x_fp4, x_sf, rows, k_dim, use_4over6);
        err = cudaGetLastError();
    }
    if (err != cudaSuccess) {
        *out_err = err;
        return true;
    }

    const unsigned w_grid_nt = (unsigned)(((n_dim + 127) >> 7) << 3);
    dim3 w_grid(w_grid_nt, (unsigned)(k_dim >> 6), 1);
    err = launch_exl3_reconstruct_nvfp4_bits(
        w_grid, dim3(128, 1, 1), stream,
        trellis, w_fp4, w_sf, k_dim, n_dim, bits_per_weight, codebook_id, use_4over6);
    if (err != cudaSuccess) {
        *out_err = err;
        return true;
    }

    if (!run_cublaslt_nvfp4_matmul(
            w_fp4, w_sf, x_fp4, x_sf, y,
            1, n_dim, rows, k_dim, n_dim, stream)) {
        return false;
    }

    if (svh) {
        err = es_exl3_launch_had128(
            false, true, rows >= 64, false,
            y, y, svh, r_scale, rows, n_dim, stream);
        if (err != cudaSuccess) {
            *out_err = err;
            return true;
        }
    }

    *out_err = cudaSuccess;
    return true;
}

void release_gemv_exl3_nvfp4_stream(cudaStream_t s) {
    if (!s) return;
    (void)cudaStreamSynchronize(s);
    struct PendingFree { int dev; void* ptr; };
    struct PendingRetired { int dev; Nvfp4RetiredPtr* head; };
    PendingFree to_free[16 * kNvfp4MaxStreams * 5];
    PendingRetired to_drain[16 * kNvfp4MaxStreams * 4];
    Nvfp4PlanCacheEntry* to_delete_plans[16 * kNvfp4MaxStreams];
    cublasLtHandle_t to_destroy_lt[16 * kNvfp4MaxStreams];
    int n_free = 0;
    int n_drain = 0;
    int n_plans = 0;
    int n_lt = 0;
    {
        auto& stbl = nvfp4_scratch_table();
        std::lock_guard<std::mutex> lock(stbl.mu);
        for (int slot = 0; slot < 4; ++slot) {
            for (int dev = 0; dev < 16; ++dev) {
                for (int i = 0; i < kNvfp4MaxStreams; ++i) {
                    if (stbl.valid[slot][dev][i] && stbl.streams[slot][dev][i] == s) {
                        if (stbl.ptrs[slot][dev][i] && n_free < (int)(sizeof(to_free) / sizeof(to_free[0]))) {
                            to_free[n_free++] = {dev, stbl.ptrs[slot][dev][i]};
                        }
                        if (stbl.retired[slot][dev][i] && n_drain < (int)(sizeof(to_drain) / sizeof(to_drain[0]))) {
                            to_drain[n_drain++] = {dev, stbl.retired[slot][dev][i]};
                        }
                        stbl.ptrs[slot][dev][i] = nullptr;
                        stbl.caps[slot][dev][i] = 0;
                        stbl.pinned[slot][dev][i] = false;
                        stbl.retired[slot][dev][i] = nullptr;
                        stbl.streams[slot][dev][i] = nullptr;
                        stbl.valid[slot][dev][i] = false;
                    }
                }
            }
        }
    }
    {
        auto& ptbl = nvfp4_lt_plan_table();
        std::lock_guard<std::mutex> tbl_lock(ptbl.slot_table_mu);
        for (int dev = 0; dev < 16; ++dev) {
            for (int i = 0; i < kNvfp4MaxStreams; ++i) {
                if (ptbl.ws_valid[dev][i] && ptbl.ws_streams[dev][i] == s) {
                    std::lock_guard<std::mutex> slock(ptbl.slot_mu[dev][i]);
                    if (ptbl.ws_ptrs[dev][i] && n_free < (int)(sizeof(to_free) / sizeof(to_free[0]))) {
                        to_free[n_free++] = {dev, ptbl.ws_ptrs[dev][i]};
                    }
                    ptbl.ws_ptrs[dev][i] = nullptr;
                    ptbl.ws_caps[dev][i] = 0;
                    if (ptbl.plan_caches[dev][i] && n_plans < 16 * kNvfp4MaxStreams) {
                        to_delete_plans[n_plans++] = ptbl.plan_caches[dev][i];
                    }
                    ptbl.plan_caches[dev][i] = nullptr;
                    if (ptbl.handles[dev][i] && n_lt < 16 * kNvfp4MaxStreams) {
                        to_destroy_lt[n_lt++] = ptbl.handles[dev][i];
                    }
                    ptbl.handles[dev][i] = nullptr;
                    ptbl.ws_streams[dev][i] = nullptr;
                    ptbl.ws_valid[dev][i] = false;
                }
            }
        }
    }
    const Nvfp4CublasLtApi& api = get_nvfp4_cublaslt_api();
    for (int i = 0; i < n_plans; ++i) {
        Nvfp4PlanCacheEntry* pc = to_delete_plans[i];
        if (api.ready) {
            for (int j = 0; j < kNvfp4PlanCacheSz; ++j) {
                if (!pc[j].valid) continue;
                if (pc[j].c_desc) api.layout_destroy(pc[j].c_desc);
                if (pc[j].b_desc) api.layout_destroy(pc[j].b_desc);
                if (pc[j].a_desc) api.layout_destroy(pc[j].a_desc);
                if (pc[j].op_desc) api.desc_destroy(pc[j].op_desc);
            }
        }
        delete[] pc;
    }
    for (int i = 0; i < n_lt; ++i) {
        if (api.destroy) api.destroy(to_destroy_lt[i]);
    }
    for (int i = 0; i < n_free; ++i) {
        es_free_buf_on_dev(to_free[i].dev, to_free[i].ptr);
    }
    for (int i = 0; i < n_drain; ++i) {
        Nvfp4RetiredPtr* cur = to_drain[i].head;
        while (cur) {
            Nvfp4RetiredPtr* next = cur->next;
            if (cur->ptr) es_free_buf_on_dev(to_drain[i].dev, cur->ptr);
            delete cur;
            cur = next;
        }
    }
}

}  // namespace es_internal
