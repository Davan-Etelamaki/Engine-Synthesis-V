#pragma once
// Shared CUDA test harness: CUDA_CHECK/ES_CHECK macros, Xorshift32 RNG, dtype casts, and error helpers.

#include "es_kernels/types.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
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

template <typename Fn>
inline void parallel_for(int32_t count, Fn&& fn, int32_t max_threads = 8) {
    if (count <= 0) return;
    int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    int32_t nthreads = std::min({count, max_threads, hw});
    if (nthreads <= 1) {
        for (int32_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));
    const int32_t chunk = (count + nthreads - 1) / nthreads;
    for (int32_t t = 0; t < nthreads; ++t) {
        const int32_t beg = t * chunk;
        if (beg >= count) break;
        const int32_t end = std::min(count, beg + chunk);
        workers.emplace_back([beg, end, &fn]() {
            for (int32_t i = beg; i < end; ++i) fn(i);
        });
    }
    for (auto& w : workers) w.join();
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

// ============================================================================
// Law 33 NaN poison, 256-byte OOB canary guards, sabotage self-test,
// and device-probed memory roofline measurement helpers.
// ============================================================================
namespace law33 {

constexpr uint32_t kCanaryDead = 0xDEADBEEFu;
constexpr uint32_t kPoisonNanF32 = 0x7FC01234u;
constexpr uint16_t kPoisonNanF16 = 0x7E12u;
inline double device_peak_bw_gbs() {
    static double cached = -1.0;
    if (cached > 0.0) return cached;
    int dev = 0;
    int mem_clk_khz = 0;
    int bus_width_bits = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess &&
        mem_clk_khz > 0 && bus_width_bits > 0) {
        cached = static_cast<double>(mem_clk_khz) * 1e3 * 2.0 *
                 (static_cast<double>(bus_width_bits) / 8.0) / 1e9;
    } else {
        cached = 1.0;
    }
    return cached;
}

struct RooflineMetrics {
    double ms = 0.0;
    double gbs = 0.0;
    double pct_roof = 0.0;
};

template <typename Fn>
inline RooflineMetrics measure_roofline(int warmup, int iters, double min_bytes, Fn&& fn,
                                        cudaStream_t stream = nullptr) {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    RooflineMetrics rm;
    rm.ms = static_cast<double>(ms_total) / static_cast<double>(iters);
    rm.gbs = (rm.ms > 0.0) ? ((min_bytes / 1e9) / (rm.ms / 1e3)) : 0.0;
    rm.pct_roof = 100.0 * rm.gbs / device_peak_bw_gbs();
    return rm;
}

inline void report_roofline(const char* name, bool ok, double max_err, double rel_l2,
                            RooflineMetrics rm, const char* cause, int& fails) {
    if (!ok) ++fails;
    std::printf("%s %-42s max_err=%.3e rel_l2=%.3e  [roofline %.4f ms, %.1f GB/s, %.1f%% HBM roof (%s)]\n",
                ok ? "[PASS]" : "[FAIL]", name, max_err, rel_l2, rm.ms, rm.gbs, rm.pct_roof, cause);
    std::fflush(stdout);
}

template <typename T>
struct GuardedBuf {
    static constexpr size_t kCanaryBytes = 256u;
    size_t count = 0;
    size_t shift_bytes = 0;
    size_t payload_bytes = 0;
    size_t alloc_bytes = 0;
    uint8_t* d_base = nullptr;
    std::vector<uint8_t> h_canary_pattern;

    explicit GuardedBuf(size_t n, size_t misalign_bytes = 0)
        : count(n), shift_bytes(misalign_bytes), payload_bytes(n * sizeof(T)) {
        const size_t tail_pad = (16u - ((payload_bytes + shift_bytes) & 15u)) & 15u;
        alloc_bytes = kCanaryBytes + shift_bytes + payload_bytes + tail_pad + kCanaryBytes;
        h_canary_pattern.resize(kCanaryBytes);
        for (size_t i = 0; i < kCanaryBytes; i += 4) {
            const uint32_t w = ((i / 4) & 1u) ? kPoisonNanF32 : kCanaryDead;
            std::memcpy(&h_canary_pattern[i], &w, 4);
        }
        CUDA_CHECK(cudaMalloc(&d_base, alloc_bytes));
        reset_canaries();
    }

    ~GuardedBuf() {
        if (d_base) {
            (void)cudaFree(d_base);
            d_base = nullptr;
        }
    }

    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;

    T* ptr() { return reinterpret_cast<T*>(d_base + kCanaryBytes + shift_bytes); }
    const T* cptr() const { return reinterpret_cast<const T*>(d_base + kCanaryBytes + shift_bytes); }

    void reset_canaries() {
        std::vector<uint8_t> full(alloc_bytes);
        for (size_t i = 0; i < alloc_bytes; i += 4) {
            const uint32_t w = ((i / 4) & 1u) ? kPoisonNanF32 : kCanaryDead;
            std::memcpy(&full[i], &w, (i + 4 <= alloc_bytes) ? 4 : (alloc_bytes - i));
        }
        CUDA_CHECK(cudaMemcpy(d_base, full.data(), alloc_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base, h_canary_pattern.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base + alloc_bytes - kCanaryBytes, h_canary_pattern.data(),
                              kCanaryBytes, cudaMemcpyHostToDevice));
    }

    void poison_and_verify(uint8_t tag = 0) {
        std::vector<uint8_t> p(payload_bytes);
        if constexpr (sizeof(T) == 2) {
            const uint16_t v = static_cast<uint16_t>(kPoisonNanF16 + (tag & 0x0Fu));
            const uint64_t v4 = static_cast<uint64_t>(v) | (static_cast<uint64_t>(v) << 16) |
                                (static_cast<uint64_t>(v) << 32) | (static_cast<uint64_t>(v) << 48);
            size_t i = 0;
            for (; i + 4 <= count; i += 4) std::memcpy(&p[i * 2], &v4, 8);
            for (; i < count; ++i) std::memcpy(&p[i * 2], &v, 2);
        } else if constexpr (sizeof(T) == 4) {
            const uint32_t v = kPoisonNanF32 + (tag & 0x0Fu);
            const uint64_t v2 = static_cast<uint64_t>(v) | (static_cast<uint64_t>(v) << 32);
            size_t i = 0;
            for (; i + 2 <= count; i += 2) std::memcpy(&p[i * 4], &v2, 8);
            for (; i < count; ++i) std::memcpy(&p[i * 4], &v, 4);
        } else {
            std::memset(p.data(), static_cast<uint8_t>(0xA5u ^ tag), payload_bytes);
        }
        CUDA_CHECK(cudaMemcpy(ptr(), p.data(), payload_bytes, cudaMemcpyHostToDevice));
        std::vector<uint8_t> rb(payload_bytes);
        CUDA_CHECK(cudaMemcpy(rb.data(), ptr(), payload_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(rb.data(), p.data(), payload_bytes) != 0) {
            std::fprintf(stderr, "FATAL: Law 33 poison failed to land!\n");
            std::exit(1);
        }
    }

    void upload(const std::vector<T>& h) {
        if (h.size() != count) {
            std::fprintf(stderr, "FATAL: upload size mismatch %zu != %zu\n", h.size(), count);
            std::exit(1);
        }
        CUDA_CHECK(cudaMemcpy(d_base, h_canary_pattern.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base + alloc_bytes - kCanaryBytes, h_canary_pattern.data(),
                              kCanaryBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ptr(), h.data(), payload_bytes, cudaMemcpyHostToDevice));
    }

    std::vector<T> download() const {
        std::vector<T> h(count);
        CUDA_CHECK(cudaMemcpy(h.data(), cptr(), payload_bytes, cudaMemcpyDeviceToHost));
        return h;
    }

    bool verify_canaries(const char* label) const {
        std::vector<uint8_t> head(kCanaryBytes);
        std::vector<uint8_t> tail(kCanaryBytes);
        CUDA_CHECK(cudaMemcpy(head.data(), d_base, kCanaryBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tail.data(), d_base + alloc_bytes - kCanaryBytes, kCanaryBytes,
                              cudaMemcpyDeviceToHost));
        const bool ok_h = (std::memcmp(head.data(), h_canary_pattern.data(), kCanaryBytes) == 0);
        const bool ok_t = (std::memcmp(tail.data(), h_canary_pattern.data(), kCanaryBytes) == 0);
        if (!ok_h || !ok_t) {
            std::fprintf(stderr, "[FAIL] %s canary corrupted (head=%d tail=%d)\n",
                         label, ok_h ? 1 : 0, ok_t ? 1 : 0);
            return false;
        }
        return true;
    }

    bool verify_poison_intact(uint8_t tag = 0) const {
        std::vector<uint8_t> rb(payload_bytes);
        CUDA_CHECK(cudaMemcpy(rb.data(), cptr(), payload_bytes, cudaMemcpyDeviceToHost));
        if constexpr (sizeof(T) == 2) {
            const uint16_t exp = static_cast<uint16_t>(kPoisonNanF16 + (tag & 0x0Fu));
            for (size_t i = 0; i < count; ++i) {
                uint16_t v = 0;
                std::memcpy(&v, &rb[i * 2], 2);
                if (v != exp) return false;
            }
            return true;
        } else if constexpr (sizeof(T) == 4) {
            const uint32_t exp = kPoisonNanF32 + (tag & 0x0Fu);
            for (size_t i = 0; i < count; ++i) {
                uint32_t v = 0;
                std::memcpy(&v, &rb[i * 4], 4);
                if (v != exp) return false;
            }
            return true;
        } else {
            const uint8_t exp = static_cast<uint8_t>(0xA5u ^ tag);
            for (size_t i = 0; i < payload_bytes; ++i) {
                if (rb[i] != exp) return false;
            }
            return true;
        }
    }
};

inline bool run_canary_self_test(int& fails) {
    GuardedBuf<half> buf(128, 0);
    buf.poison_and_verify();
    const bool intact = buf.verify_canaries("law33_canary_clean");
    uint8_t orig = 0;
    CUDA_CHECK(cudaMemcpy(&orig, buf.d_base + buf.alloc_bytes - 1, 1, cudaMemcpyDeviceToHost));
    const uint8_t flipped = static_cast<uint8_t>(orig ^ 0x01u);
    CUDA_CHECK(cudaMemcpy(buf.d_base + buf.alloc_bytes - 1, &flipped, 1, cudaMemcpyHostToDevice));
    const bool sab_detected = !buf.verify_canaries("law33_canary_sabotage_expected_red");
    CUDA_CHECK(cudaMemcpy(buf.d_base + buf.alloc_bytes - 1, &orig, 1, cudaMemcpyHostToDevice));
    const bool ok = intact && sab_detected;
    report_case("law33_canary_poison_and_sabotage", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    return ok;
}

}  // namespace law33
