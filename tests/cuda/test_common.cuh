#pragma once

#include "es_kernels.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(_err));                 \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define ES_CHECK(call)                                                        \
    do {                                                                      \
        es_status_t _st = (call);                                             \
        if (_st != ES_OK) {                                                   \
            std::fprintf(stderr, "ES error %s:%d: status=%d\n", __FILE__,     \
                         __LINE__, (int)_st);                                 \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct Xorshift32 {
    uint32_t s;
    explicit Xorshift32(uint32_t seed = 0x12345678u) : s(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        float u = (float)(next_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

inline half f32_to_f16(float v) { return __float2half_rn(v); }
inline float f16_to_f32(half v) { return __half2float(v); }
inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }
inline float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

inline void fill_rand_f16(std::vector<half>& v, Xorshift32& rng, float lo = -0.5f, float hi = 0.5f) {
    for (half& x : v) x = f32_to_f16(rng.next_f32(lo, hi));
}
inline void fill_rand_f32(std::vector<float>& v, Xorshift32& rng, float lo = -0.5f, float hi = 0.5f) {
    for (float& x : v) x = rng.next_f32(lo, hi);
}

struct ErrStats {
    float max_abs = 0.0f;
    float rel_l2 = 0.0f;
};

inline ErrStats compute_err_f16(const half* got, const float* ref, size_t n) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float g = f16_to_f32(got[i]);
        float r = ref[i];
        float d = std::fabs(g - r);
        if (d > mx || std::isnan(g) || std::isinf(g)) mx = std::isnan(g) || std::isinf(g) ? 1e30f : d;
        num += (double)d * (double)d;
        den += (double)r * (double)r;
    }
    ErrStats e;
    e.max_abs = mx;
    e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    return e;
}

inline ErrStats compute_err_f32(const float* got, const float* ref, size_t n) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float g = got[i];
        float r = ref[i];
        float d = std::fabs(g - r);
        if (d > mx || std::isnan(g) || std::isinf(g)) mx = std::isnan(g) || std::isinf(g) ? 1e30f : d;
        num += (double)d * (double)d;
        den += (double)r * (double)r;
    }
    ErrStats e;
    e.max_abs = mx;
    e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    return e;
}

struct CudaTimer {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CudaTimer() {
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
    }
    ~CudaTimer() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }
    template <typename Fn>
    float measure_us(Fn&& fn, int warmup = 3, int iters = 10, cudaStream_t stream = nullptr) {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0f) / (float)iters;
    }
};

struct TestArgs {
    bool bench = false;
    int warmup = 2;
    int iters = 5;
};

inline TestArgs parse_test_args(int argc, char** argv) {
    TestArgs a;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            a.bench = true;
            a.warmup = 5;
            a.iters = 25;
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            a.bench = false;
            a.warmup = 2;
            a.iters = 5;
        }
    }
    return a;
}

inline void report_case(const char* name, bool pass, float max_err, float rel_l2,
                        float us, double bytes, double flops, int& fail_count) {
    if (!pass) ++fail_count;
    const char* tag = pass ? "[PASS]" : "[FAIL]";
    double gbps = (bytes > 0.0 && us > 0.0f) ? (bytes / (us * 1e3)) : 0.0;
    double tflops = (flops > 0.0 && us > 0.0f) ? (flops / (us * 1e6)) : 0.0;
    if (us >= 1000.0f) {
        std::printf("%s %-42s max_err=%.3e rel_l2=%.3e  %7.3f ms",
                    tag, name, max_err, rel_l2, us * 1e-3f);
    } else {
        std::printf("%s %-42s max_err=%.3e rel_l2=%.3e  %7.2f us",
                    tag, name, max_err, rel_l2, us);
    }
    if (gbps > 0.0) std::printf("  %7.1f GB/s", gbps);
    if (tflops > 0.0) std::printf("  %6.2f TFLOPS", tflops);
    std::printf("\n");
}
