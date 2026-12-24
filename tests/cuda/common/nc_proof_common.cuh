#pragma once
// Shared Law 33 guardrails, analytical error-bound checkers, FP64/FP32 math helpers,
// and device-probed memory roofline reporter for NemoChonk CUDA proof suites.

#include "es_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(_err));                             \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define ES_CHECK(call)                                                          \
    do {                                                                        \
        es_status_t _st = (call);                                               \
        if (_st != ES_OK) {                                                     \
            std::fprintf(stderr, "ES error %s:%d: status=%d\n", __FILE__,       \
                         __LINE__, static_cast<int>(_st));                      \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace nc_proof {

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

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
    int32_t randint(int32_t lo, int32_t hi_excl) {
        return lo + static_cast<int32_t>(next_u32() % static_cast<uint32_t>(hi_excl - lo));
    }
};

struct Err {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    bool has_nan_inf = false;
};

struct RooflineMetrics {
    double ms = 0.0;
    double gbs = 0.0;
    double pct_roof = 0.0;
};

inline int g_failures = 0;
inline int g_passes = 0;
inline bool g_quick_mode = false;

inline bool parse_quick_arg(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            g_quick_mode = true;
        }
    }
    return g_quick_mode;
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

inline void report(const char* name, bool ok, Err e, double max_abs_bound, double rel_l2_bound,
                   const char* extra = nullptr) {
    if (ok) {
        ++g_passes;
    } else {
        ++g_failures;
    }
    if (extra && extra[0] != '\0') {
        std::printf("[%s] %-46s max_abs=%.6g (bound=%.4g)  rel_l2=%.6g (bound=%.4g)  %s\n",
                    ok ? "PASS" : "FAIL", name, e.max_abs, max_abs_bound, e.rel_l2, rel_l2_bound, extra);
    } else {
        std::printf("[%s] %-46s max_abs=%.6g (bound=%.4g)  rel_l2=%.6g (bound=%.4g)\n",
                    ok ? "PASS" : "FAIL", name, e.max_abs, max_abs_bound, e.rel_l2, rel_l2_bound);
    }
    std::fflush(stdout);
}

inline void report_roofline(const char* name, bool ok, Err e,
                            double max_abs_bound, double rel_l2_bound,
                            RooflineMetrics rm, const char* cause,
                            const char* note = nullptr) {
    char extra[256];
    if (note && note[0] != '\0') {
        std::snprintf(extra, sizeof(extra),
                      "[roofline %.4f ms, %.1f GB/s, %.1f%% HBM roof (%s) | %s]",
                      rm.ms, rm.gbs, rm.pct_roof, cause, note);
    } else {
        std::snprintf(extra, sizeof(extra),
                      "[roofline %.4f ms, %.1f GB/s, %.1f%% HBM roof (%s)]",
                      rm.ms, rm.gbs, rm.pct_roof, cause);
    }
    report(name, ok, e, max_abs_bound, rel_l2_bound, extra);
}

template <typename Fn>
inline RooflineMetrics measure_roofline(int warmup, int iters, double min_bytes, Fn&& fn) {
    if (g_quick_mode) {
        warmup = std::min(warmup, 1);
        iters = std::min(iters, 3);
    }
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    CUDA_CHECK(cudaEventRecord(ev1));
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

inline Err compare_f16_vs_f64(const std::vector<half>& got, const std::vector<double>& ref) {
    Err e;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(__half2float(got[i]));
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            e.has_nan_inf = true;
            e.max_abs = std::numeric_limits<double>::infinity();
            continue;
        }
        const double d = std::fabs(g - r);
        if (d > e.max_abs) e.max_abs = d;
        num += d * d;
        den += r * r;
    }
    e.rel_l2 = std::sqrt(num / (den + 1e-24));
    return e;
}

inline Err compare_f16_bits(const std::vector<half>& a, const std::vector<half>& b) {
    Err e;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ba = 0, bb = 0;
        std::memcpy(&ba, &a[i], sizeof(ba));
        std::memcpy(&bb, &b[i], sizeof(bb));
        const double va = static_cast<double>(__half2float(a[i]));
        const double vb = static_cast<double>(__half2float(b[i]));
        if (ba != bb) {
            if (!std::isfinite(va) || !std::isfinite(vb)) {
                e.has_nan_inf = true;
                e.max_abs = std::numeric_limits<double>::infinity();
            } else {
                const double d = std::fabs(va - vb);
                if (d > e.max_abs) e.max_abs = d;
                num += d * d;
            }
        }
        if (std::isfinite(vb)) den += vb * vb;
    }
    e.rel_l2 = std::sqrt(num / (den + 1e-24));
    return e;
}

inline half f32_to_h(float v) { return __float2half_rn(v); }
inline double h_to_d(half h) { return static_cast<double>(__half2float(h)); }
inline half nan_h() { return __ushort_as_half(kPoisonNanF16); }

inline double d_silu(double x) { return x / (1.0 + std::exp(-x)); }
inline double d_sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double d_softplus(double x) { return (x > 20.0) ? x : std::log1p(std::exp(x)); }

inline double d_clamped_sq_relu(double x, double scale) {
    if (!(x > 0.0)) return 0.0;
    const double v = scale * std::tanh(x / scale);
    return v * v;
}

inline double d_e2m1(uint32_t nib) {
    static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double mag = kLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

inline double d_ue8m0(uint8_t s) {
    // OCP MX E8M0 scale: 0x00 encodes 2^-127 (subnormal exponent), 0xFF is the
    // reserved NaN code, and all other values encode 2^(s - 127).
    if (s == 0u) return std::ldexp(1.0, -127);
    if (s == 0xFFu) return std::numeric_limits<double>::quiet_NaN();
    const uint32_t bits = static_cast<uint32_t>(s) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

inline double d_decode_mul24(uint32_t x) {
    const uint32_t p = (x & 0xffffu) * 0x00DCD12Du;
    const int32_t b0 = static_cast<int32_t>(p & 0xffu);
    const int32_t b1 = static_cast<int32_t>((p >> 8) & 0xffu);
    const int32_t b2 = static_cast<int32_t>((p >> 16) & 0xffu);
    const int32_t b3 = static_cast<int32_t>((p >> 24) & 0xffu);
    const int32_t q = ((b0 + b1 + b2 + b3) - 509) >> 2;
    constexpr double S_FIX = 4.0 * 887.0 / 131072.0;
    return static_cast<double>(q) * S_FIX;
}

inline void d_fwht128(double* v) {
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int i = 0; i < 128; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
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
        if (g_quick_mode && alloc_bytes > (4u << 20)) {
            CUDA_CHECK(cudaMemcpy(d_base, h_canary_pattern.data(), kCanaryBytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_base + alloc_bytes - kCanaryBytes, h_canary_pattern.data(),
                                  kCanaryBytes, cudaMemcpyHostToDevice));
            return;
        }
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

    void poison_and_verify(uint8_t byte_pattern_tag = 0) {
        std::vector<uint8_t> p(payload_bytes);
        if constexpr (sizeof(T) == 2) {
            const uint16_t v = static_cast<uint16_t>(kPoisonNanF16 + (byte_pattern_tag & 0x0Fu));
            const uint64_t v4 = static_cast<uint64_t>(v) | (static_cast<uint64_t>(v) << 16) |
                                (static_cast<uint64_t>(v) << 32) | (static_cast<uint64_t>(v) << 48);
            size_t i = 0;
            for (; i + 4 <= count; i += 4) std::memcpy(&p[i * 2], &v4, 8);
            for (; i < count; ++i) std::memcpy(&p[i * 2], &v, 2);
        } else if constexpr (sizeof(T) == 4) {
            const uint32_t v = kPoisonNanF32 + (byte_pattern_tag & 0x0Fu);
            const uint64_t v2 = static_cast<uint64_t>(v) | (static_cast<uint64_t>(v) << 32);
            size_t i = 0;
            for (; i + 2 <= count; i += 2) std::memcpy(&p[i * 4], &v2, 8);
            for (; i < count; ++i) std::memcpy(&p[i * 4], &v, 4);
        } else {
            std::memset(p.data(), static_cast<uint8_t>(0xA5u ^ byte_pattern_tag), payload_bytes);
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

    bool verify_poison_intact(uint8_t byte_pattern_tag = 0) const {
        std::vector<uint8_t> rb(payload_bytes);
        CUDA_CHECK(cudaMemcpy(rb.data(), cptr(), payload_bytes, cudaMemcpyDeviceToHost));
        if constexpr (sizeof(T) == 2) {
            const uint16_t exp = static_cast<uint16_t>(kPoisonNanF16 + (byte_pattern_tag & 0x0Fu));
            for (size_t i = 0; i < count; ++i) {
                uint16_t v = 0;
                std::memcpy(&v, &rb[i * 2], 2);
                if (v != exp) return false;
            }
            return true;
        } else if constexpr (sizeof(T) == 4) {
            const uint32_t exp = kPoisonNanF32 + (byte_pattern_tag & 0x0Fu);
            for (size_t i = 0; i < count; ++i) {
                uint32_t v = 0;
                std::memcpy(&v, &rb[i * 4], 4);
                if (v != exp) return false;
            }
            return true;
        } else {
            const uint8_t exp = static_cast<uint8_t>(0xA5u ^ byte_pattern_tag);
            for (size_t i = 0; i < payload_bytes; ++i) {
                if (rb[i] != exp) return false;
            }
            return true;
        }
    }
};

inline void run_canary_self_test() {
    GuardedBuf<half> buf(128, 0);
    buf.poison_and_verify();
    bool intact = buf.verify_canaries("canary_clean");
    uint8_t orig = 0;
    CUDA_CHECK(cudaMemcpy(&orig, buf.d_base + buf.alloc_bytes - 1, 1, cudaMemcpyDeviceToHost));
    uint8_t flipped = static_cast<uint8_t>(orig ^ 0x01u);
    CUDA_CHECK(cudaMemcpy(buf.d_base + buf.alloc_bytes - 1, &flipped, 1, cudaMemcpyHostToDevice));
    bool sab_detected = !buf.verify_canaries("canary_sabotage_expected_red");
    CUDA_CHECK(cudaMemcpy(buf.d_base + buf.alloc_bytes - 1, &orig, 1, cudaMemcpyHostToDevice));
    bool ok = intact && sab_detected;
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("law33_canary_poison_and_sabotage", ok, e, 0.0, 0.0,
           "[expected RED line above proves detector]");
}

inline void print_vram_header(const char* suite_name) {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("=== %s | VRAM before: free=%.1f MiB / total=%.1f MiB ===\n",
                suite_name, free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0));
    std::fflush(stdout);
}

inline int print_suite_summary(const char* suite_name) {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("--- %s Summary: %d passed, %d failed | VRAM after: free=%.1f MiB ---\n",
                suite_name, g_passes, g_failures, free_b / (1024.0 * 1024.0));
    std::fflush(stdout);
    return (g_failures == 0) ? 0 : 1;
}

}  // namespace nc_proof
