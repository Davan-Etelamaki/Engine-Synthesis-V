// Shared internal device/host utilities for diffusion CUDA kernels:
// cached per-device compute capability & SM count, safe BF16<->FP32 helpers,
// NaN/-Inf-safe activations, saturating integer atomic reductions, and
// numerically stable Welford/Chan parallel variance reductions.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <atomic>

namespace es_diff_internal {

struct DiffDevCap {
    int32_t dev;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sm_count;
    bool has_fp8_mma;
    bool valid;
};

inline DiffDevCap query_dev_cap() {
    DiffDevCap cap = {0, 0, 0, 0, false, false};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return cap;
    }
    static std::atomic<uint32_t> s_packed[16] = {};
    uint32_t v = s_packed[dev].load(std::memory_order_acquire);
    if ((v & 0x80000000u) == 0u) {
        int maj = 0;
        int min = 0;
        int sms = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            return cap;
        }
        if (maj < 0) maj = 0;
        if (maj > 127) maj = 127;
        if (min < 0) min = 0;
        if (min > 255) min = 255;
        if (sms < 0) sms = 0;
        if (sms > 65535) sms = 65535;
        v = 0x80000000u |
            (static_cast<uint32_t>(maj) << 24) |
            (static_cast<uint32_t>(min) << 16) |
            static_cast<uint32_t>(sms);
        s_packed[dev].store(v, std::memory_order_release);
    }
    cap.dev = dev;
    cap.cc_major = static_cast<int32_t>((v >> 24) & 0x7Fu);
    cap.cc_minor = static_cast<int32_t>((v >> 16) & 0xFFu);
    cap.sm_count = static_cast<int32_t>(v & 0xFFFFu);
    cap.has_fp8_mma = (cap.cc_major > 8) || (cap.cc_major == 8 && cap.cc_minor >= 9);
    cap.valid = true;
    return cap;
}

inline int32_t grid_for_elems(int64_t n, int32_t block) {
    int64_t g = (n + block - 1) / block;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return static_cast<int32_t>(g);
}

__device__ __forceinline__ float2 bf162_to_f2(uint32_t packed) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint32_t f2_to_bf162(float2 v) {
    const __nv_bfloat162 b = __float22bfloat162_rn(v);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// Numerically safe activations: NaN propagates, -Inf -> 0.0f, +Inf -> +Inf.
__device__ __forceinline__ float safe_sigmoid_f32(float x) {
    if (isnan(x)) return x;
    if (isinf(x)) return (x > 0.0f) ? 1.0f : 0.0f;
    const float ex = expf(-fabsf(x));
    return (x >= 0.0f) ? (1.0f / (1.0f + ex)) : (ex / (1.0f + ex));
}

__device__ __forceinline__ float safe_silu_f32(float x) {
    if (isnan(x)) return x;
    if (isinf(x)) return (x > 0.0f) ? x : 0.0f;
    const float ex = expf(-fabsf(x));
    const float sig = (x >= 0.0f) ? (1.0f / (1.0f + ex)) : (ex / (1.0f + ex));
    return x * sig;
}

__device__ __forceinline__ float safe_fast_silu_f32(float x) {
    constexpr float kLog2e = 1.4426950408889634f;
    if (isnan(x)) return x;
    if (isinf(x)) return (x > 0.0f) ? x : 0.0f;
    return x / (1.0f + exp2f(-x * kLog2e));
}

__device__ __forceinline__ float safe_gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kGeluCoeff = 0.044715f;
    if (isnan(x)) return x;
    if (isinf(x)) return (x > 0.0f) ? x : 0.0f;
    const float x3 = x * x * x;
    const float inner = kSqrt2OverPi * fmaf(kGeluCoeff, x3, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float safe_quick_gelu_f32(float x) {
    constexpr float kQuickGeluCoeff = 1.702f;
    if (isnan(x)) return x;
    if (isinf(x)) return (x > 0.0f) ? x : 0.0f;
    return x * safe_sigmoid_f32(kQuickGeluCoeff * x);
}

__device__ __forceinline__ float safe_relu_f32(float x) {
    if (isnan(x)) return x;
    return (x > 0.0f) ? x : 0.0f;
}

// Saturating int32 arithmetic to prevent wrap on huge non-finite counts.
__device__ __forceinline__ int32_t sat_add_i32(int32_t a, int32_t b) {
    constexpr int32_t kMax = 0x7FFFFFFF;
    if (b <= 0) return a;
    if (a >= kMax - b) return kMax;
    return a + b;
}

__device__ __forceinline__ void sat_atomic_add_i32(int32_t* addr, int32_t delta) {
    constexpr int32_t kMax = 0x7FFFFFFF;
    if (delta <= 0) return;
    int32_t old = *addr;
    while (old >= 0 && old < kMax) {
        const int32_t next = (old >= kMax - delta) ? kMax : (old + delta);
        const int32_t assumed = old;
        old = atomicCAS(addr, assumed, next);
        if (old == assumed) return;
    }
}

__device__ __forceinline__ int32_t block_sum_sat_i32(int32_t val, int32_t* sh_warps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = sat_add_i32(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    if (lane == 0) sh_warps[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int32_t t = (lane < num_warps) ? sh_warps[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            t = sat_add_i32(t, __shfl_xor_sync(0xFFFFFFFFu, t, offset));
        }
        if (lane == 0) sh_warps[0] = t;
    }
    __syncthreads();
    return sh_warps[0];
}

// Welford/Chan parallel variance helpers (FP32, immune to E[x^2]-E[x]^2 cancellation).
struct WelfordF32 {
    float count;
    float mean;
    float m2;
};

__device__ __forceinline__ void welford_push_f32(WelfordF32& s, float x) {
    const float n1 = s.count + 1.0f;
    const float delta = x - s.mean;
    const float mean_new = fmaf(delta, 1.0f / n1, s.mean);
    const float delta2 = x - mean_new;
    s.count = n1;
    s.mean = mean_new;
    s.m2 = fmaf(delta, delta2, s.m2);
}

__device__ __forceinline__ void chan_merge_f32(WelfordF32& a, const WelfordF32& b) {
    if (b.count == 0.0f) return;
    if (a.count == 0.0f) {
        a = b;
        return;
    }
    const float n_ab = a.count + b.count;
    const float delta = b.mean - a.mean;
    const float ratio = b.count / n_ab;
    a.mean = fmaf(delta, ratio, a.mean);
    a.m2 = fmaf(delta * delta, a.count * ratio, a.m2 + b.m2);
    a.count = n_ab;
}

__device__ __forceinline__ void welford_push_8_f32(
    WelfordF32& s,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7)
{
    const float sum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
    const float mean_b = sum * 0.125f;
    const float d0 = x0 - mean_b;
    const float d1 = x1 - mean_b;
    const float d2 = x2 - mean_b;
    const float d3 = x3 - mean_b;
    const float d4 = x4 - mean_b;
    const float d5 = x5 - mean_b;
    const float d6 = x6 - mean_b;
    const float d7 = x7 - mean_b;
    float m2_b = fmaf(d0, d0, d1 * d1);
    m2_b = fmaf(d2, d2, m2_b);
    m2_b = fmaf(d3, d3, m2_b);
    m2_b = fmaf(d4, d4, m2_b);
    m2_b = fmaf(d5, d5, m2_b);
    m2_b = fmaf(d6, d6, m2_b);
    m2_b = fmaf(d7, d7, m2_b);
    chan_merge_f32(s, WelfordF32{8.0f, mean_b, m2_b});
}

__device__ __forceinline__ WelfordF32 block_welford_f32(
    WelfordF32 val, WelfordF32* sh)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        WelfordF32 other;
        other.count = __shfl_xor_sync(0xFFFFFFFFu, val.count, offset);
        other.mean = __shfl_xor_sync(0xFFFFFFFFu, val.mean, offset);
        other.m2 = __shfl_xor_sync(0xFFFFFFFFu, val.m2, offset);
        chan_merge_f32(val, other);
    }
    if (lane == 0) sh[warp] = val;
    __syncthreads();
    if (warp == 0) {
        WelfordF32 t = (lane < num_warps) ? sh[lane] : WelfordF32{0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            WelfordF32 other;
            other.count = __shfl_xor_sync(0xFFFFFFFFu, t.count, offset);
            other.mean = __shfl_xor_sync(0xFFFFFFFFu, t.mean, offset);
            other.m2 = __shfl_xor_sync(0xFFFFFFFFu, t.m2, offset);
            chan_merge_f32(t, other);
        }
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float block_sum_f32(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < num_warps) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, offset);
        }
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

}  // namespace es_diff_internal
