// Scope: Common cast/mapped/L2-persist helpers, EmbeddingGemma2, and fused RMSNorm/RoPE CUDA proofs.
// Targets: es_cast_*, es_host_mapped_*, es_l2_persist_*, es_eg2_*, es_rmsnorm_*, es_rope_*.
// Invariants: max_abs/rel_l2 vs CPU ref, Law 33 NaN poison + OOB canary + sabotage, CUDA-event roofline.
#include "es_kernels/common.h"
#include "es_kernels/eg2.h"
#include "es_kernels/ops.h"
#include "common/es_stack_limit.cuh"
#include "test_common.cuh"
#include "exl3_ref.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <vector>

namespace {

// ============================================================================

// 1. common/ tests: cast, mapped host memory, L2 persistence window
// ============================================================================

void run_common_cast_tests(const TestArgs& args, int& fails) {
    // 1a. es_cast_f16_to_f32 (aligned vec4 + unaligned tail + special finite values)
    const int32_t elems_list[2] = {4096, 1027};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t n = elems_list[ci];
        Xorshift32 rng(0xCA5701u + (uint32_t)ci);
        std::vector<half> h_src((size_t)n);
        fill_rand_f16(h_src, rng, -50.0f, 50.0f);
        // Edge finite FP16 values: 0, -0, subnormal, max/min finite
        h_src[0] = f32_to_f16(0.0f);
        h_src[1] = f32_to_f16(-0.0f);
        h_src[2] = f32_to_f16(65504.0f);
        h_src[3] = f32_to_f16(-65504.0f);
        h_src[4] = f32_to_f16(6.103515625e-5f);
        h_src[5] = f32_to_f16(5.9604644775e-8f);

        std::vector<float> h_ref((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            h_ref[i] = f16_to_f32(h_src[i]);
        }

        half* d_src = nullptr;
        float* d_dst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, (size_t)n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dst, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), (size_t)n * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_cast_f16_to_f32(d_src, d_dst, n, nullptr));
        }, args.warmup, args.iters);

        std::vector<float> h_got((size_t)n);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), (size_t)n);
        bool pass = (e.max_abs == 0.0f);

        char label[64];
        std::snprintf(label, sizeof(label), "common_cast_f16_to_f32_n%d", n);
        report_case(label, pass, e.max_abs, e.rel_l2, us,
                    (double)n * (sizeof(half) + sizeof(float)), 0.0, fails);

        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d_dst));
    }

    // 1b. es_cast_bf16_to_f16 (finite values + overflow saturation/clamping to +-inf + tail)
    for (int ci = 0; ci < 2; ++ci) {
        const int64_t n = (ci == 0) ? 4096 : 1029;
        Xorshift32 rng(0xCA5702u + (uint32_t)ci);
        std::vector<__nv_bfloat16> h_src((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            h_src[(size_t)i] = f32_to_bf16(rng.next_f32(-100.0f, 100.0f));
        }
        // Finite edges + values exceeding FP16 max (65504) to verify saturation/inf behavior
        h_src[0] = f32_to_bf16(0.0f);
        h_src[1] = f32_to_bf16(-0.0f);
        h_src[2] = f32_to_bf16(65024.0f);
        h_src[3] = f32_to_bf16(-65024.0f);
        h_src[4] = f32_to_bf16(1.0e5f);
        h_src[5] = f32_to_bf16(-1.0e5f);
        h_src[6] = f32_to_bf16(1.0e20f);
        h_src[7] = f32_to_bf16(-1.0e20f);

        std::vector<uint16_t> h_ref_bits((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            half ref_h = __float2half_rn(bf16_to_f32(h_src[(size_t)i]));
            uint16_t bits = 0;
            std::memcpy(&bits, &ref_h, sizeof(bits));
            h_ref_bits[(size_t)i] = bits;
        }

        __nv_bfloat16* d_src = nullptr;
        half* d_dst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, (size_t)n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dst, (size_t)n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), (size_t)n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_cast_bf16_to_f16(d_src, d_dst, n, nullptr));
        }, args.warmup, args.iters);

        std::vector<half> h_got((size_t)n);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, (size_t)n * sizeof(half), cudaMemcpyDeviceToHost));

        int mismatches = 0;
        for (int64_t i = 0; i < n; ++i) {
            uint16_t got_bits = 0;
            std::memcpy(&got_bits, &h_got[(size_t)i], sizeof(got_bits));
            if (got_bits != h_ref_bits[(size_t)i]) ++mismatches;
        }
        bool overflow_ok = std::isinf(f16_to_f32(h_got[4])) && (f16_to_f32(h_got[4]) > 0.0f) &&
                           std::isinf(f16_to_f32(h_got[5])) && (f16_to_f32(h_got[5]) < 0.0f) &&
                           std::isinf(f16_to_f32(h_got[6])) && (f16_to_f32(h_got[6]) > 0.0f) &&
                           std::isinf(f16_to_f32(h_got[7])) && (f16_to_f32(h_got[7]) < 0.0f);
        bool pass = (mismatches == 0) && overflow_ok;

        char label[64];
        std::snprintf(label, sizeof(label), "common_cast_bf16_to_f16_n%lld", (long long)n);
        report_case(label, pass, (float)mismatches, 0.0f, us,
                    (double)n * (sizeof(__nv_bfloat16) + sizeof(half)), 0.0, fails);

        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d_dst));
    }
}

void run_common_host_mapped_test(const TestArgs& args, int& fails) {
    const int32_t n = 4096;
    void* h_in_raw = nullptr;
    void* d_in_raw = nullptr;
    void* h_out_raw = nullptr;
    void* d_out_raw = nullptr;

    ES_CHECK(es_host_alloc_mapped(&h_in_raw, &d_in_raw, (uint64_t)n * sizeof(half)));
    ES_CHECK(es_host_alloc_mapped(&h_out_raw, &d_out_raw, (uint64_t)n * sizeof(float)));

    bool ptrs_ok = (h_in_raw != nullptr && d_in_raw != nullptr &&
                    h_out_raw != nullptr && d_out_raw != nullptr);
    half* h_in = reinterpret_cast<half*>(h_in_raw);
    float* h_out = reinterpret_cast<float*>(h_out_raw);

    Xorshift32 rng(0xA110Cu);
    std::vector<float> h_ref((size_t)n);
    for (int32_t i = 0; i < n; ++i) {
        half hv = f32_to_f16(rng.next_f32(-16.0f, 16.0f));
        h_in[i] = hv;
        h_ref[(size_t)i] = f16_to_f32(hv);
        h_out[i] = -999.0f;
    }

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_cast_f16_to_f32(d_in_raw, reinterpret_cast<float*>(d_out_raw), n, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaDeviceSynchronize());

    ErrStats e = compute_err_f32(h_out, h_ref.data(), (size_t)n);
    es_status_t st_f1 = es_host_free_mapped(h_in_raw);
    es_status_t st_f2 = es_host_free_mapped(h_out_raw);
    es_status_t st_null = es_host_free_mapped(nullptr);
    bool pass = ptrs_ok && (e.max_abs == 0.0f) &&
                (st_f1 == ES_OK) && (st_f2 == ES_OK) && (st_null == ES_OK);

    report_case("common_host_alloc_mapped_roundtrip", pass, e.max_abs, e.rel_l2, us,
                (double)n * (sizeof(half) + sizeof(float)), 0.0, fails);

    // Query MemAvailable (invalid-arg + live positive check on Linux)
    uint64_t avail_bytes = 0;
    bool q_inv = (es_host_query_mem_available(nullptr) == ES_ERR_INVALID_ARG);
    es_status_t q_st = es_host_query_mem_available(&avail_bytes);
#if defined(__linux__)
    bool q_pos = (q_st == ES_OK) && (avail_bytes > 0ULL);
#else
    bool q_pos = (q_st == ES_ERR_UNSUPPORTED);
#endif
    report_case("common_host_query_mem_available", q_inv && q_pos,
                q_pos ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

#if defined(__linux__)
    // 2 MiB-aligned positive + invalid-arg round-trip for chunked register/unregister and UVA embed.
    constexpr uint64_t kAlign2M = 2ULL * 1024ULL * 1024ULL;
    const size_t raw_sz = (size_t)(kAlign2M + kAlign2M);
    void* raw = mmap(nullptr, raw_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    bool mmap_ok = (raw != MAP_FAILED);
    bool reg_ok = false;
    bool uva_ok = false;
    if (mmap_ok) {
        const uintptr_t raw_base = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_base = (raw_base + (kAlign2M - 1ULL)) & ~(kAlign2M - 1ULL);
        void* aligned_ptr = reinterpret_cast<void*>(aligned_base);
        void* unaligned_ptr = static_cast<uint8_t*>(aligned_ptr) + 4096;

        uint64_t chunks = 0;
        bool reg_inv = (es_host_register_chunked(nullptr, kAlign2M, cudaHostRegisterMapped, &chunks) == ES_ERR_INVALID_ARG) &&
                       (es_host_register_chunked(aligned_ptr, 0, cudaHostRegisterMapped, &chunks) == ES_ERR_INVALID_ARG) &&
                       (es_host_register_chunked(unaligned_ptr, 4096, cudaHostRegisterMapped, &chunks) == ES_ERR_INVALID_ARG) &&
                       (es_host_unregister_chunked(unaligned_ptr) == ES_ERR_INVALID_ARG);
        es_status_t st_reg = es_host_register_chunked(aligned_ptr, kAlign2M, cudaHostRegisterDefault, &chunks);
        const uint64_t reg_chunks = chunks;
        uint64_t dup_chunks = 99ULL;
        es_status_t st_dup = es_host_register_chunked(aligned_ptr, kAlign2M, cudaHostRegisterDefault, &dup_chunks);
        es_status_t st_unreg = es_host_unregister_chunked(aligned_ptr);
        es_status_t st_unreg_null = es_host_unregister_chunked(nullptr);
        reg_ok = reg_inv && (st_reg == ES_OK) && (reg_chunks == 1ULL) &&
                 (st_dup == ES_ERR_INVALID_ARG) && (dup_chunks == 0ULL) &&
                 (st_unreg == ES_OK) && (st_unreg_null == ES_OK);

        void* uva_dev = nullptr;
        bool uva_inv = (es_host_register_embed_uva(aligned_ptr, kAlign2M, nullptr) == ES_ERR_INVALID_ARG) &&
                       (es_host_register_embed_uva(unaligned_ptr, 4096, &uva_dev) == ES_ERR_INVALID_ARG);
        es_status_t st_uva = es_host_register_embed_uva(aligned_ptr, kAlign2M, &uva_dev);
        es_status_t st_uva_unreg = (st_uva == ES_OK) ? es_host_unregister_chunked(aligned_ptr) : ES_ERR_CUDA;
        uva_ok = uva_inv && (st_uva == ES_OK) && (uva_dev != nullptr) && (st_uva_unreg == ES_OK);

        (void)munmap(raw, raw_sz);
    }
    report_case("common_host_register_chunked_2mib", mmap_ok && reg_ok,
                (mmap_ok && reg_ok) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    report_case("common_host_register_embed_uva_2mib", mmap_ok && uva_ok,
                (mmap_ok && uva_ok) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
#endif

    // A2-K4: static CUDA stack limit sizing helper (align_up(max(32, v), 32), bounded cap).
    size_t sl_min = 0;
    size_t sl_round = 0;
    size_t sl_over = 99;
    size_t sl_applied = 0;
    bool sl_ok = es_internal::es_compute_stack_limit_bytes(0u, &sl_min) && (sl_min == 32u) &&
                 es_internal::es_compute_stack_limit_bytes(33u, &sl_round) && (sl_round == 64u) &&
                 !es_internal::es_compute_stack_limit_bytes(es_internal::kEsMaxStackLimitBytes + 1u, &sl_over) &&
                 (sl_over == 0u) &&
                 !es_internal::es_compute_stack_limit_bytes(SIZE_MAX, &sl_over) &&
                 (es_internal::es_ensure_cuda_stack_limit(64u, &sl_applied) == ES_OK) &&
                 (sl_applied >= 64u) &&
                 (es_internal::es_ensure_cuda_stack_limit(es_internal::kEsMaxStackLimitBytes + 1u, &sl_applied) == ES_ERR_INVALID_ARG);
    report_case("common_stack_limit_sizing_a2k4", sl_ok,
                sl_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

void run_common_l2_persist_test(int& fails) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    void* d_buf = nullptr;
    constexpr uint64_t kSmallBytes = 1ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kOversizeBytes = 64ULL * 1024ULL * 1024ULL;
    CUDA_CHECK(cudaMalloc(&d_buf, (size_t)kSmallBytes));

    int dev = 0;
    int max_persist = 0;
    int max_window = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, dev));

    // Invalid arg checks
    bool inv_ok = (es_set_l2_persist_window(nullptr, kSmallBytes, 1.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
                  (es_set_l2_persist_window(d_buf, 0, 1.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
                  (es_set_l2_persist_window(d_buf, kSmallBytes, -0.1f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
                  (es_set_l2_persist_window(d_buf, kSmallBytes, 1.5f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);

    // Ensure clean state first
    ES_CHECK(es_reset_l2_persist_window(reinterpret_cast<es_stream_t>(stream)));

    // 1. Oversize 64 MiB window: must return ES_OK and NOT set a carveout (num_bytes == 0)
    es_status_t st_over = es_set_l2_persist_window(d_buf, kOversizeBytes, 1.0f, reinterpret_cast<es_stream_t>(stream));
    cudaStreamAttrValue attr_over = {};
    CUDA_CHECK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr_over));
    bool over_ok = (st_over == ES_OK) && (attr_over.accessPolicyWindow.num_bytes == 0);
    report_case("common_l2_persist_64mib_noclaim", inv_ok && over_ok,
                (float)attr_over.accessPolicyWindow.num_bytes, 0.0f, 0.0f, 0.0, 0.0, fails);

    // 2. Fit 1 MiB window: succeeds, sets window when device supports persisting L2, resets cleanly
    es_status_t st_fit = es_set_l2_persist_window(d_buf, kSmallBytes, 1.0f, reinterpret_cast<es_stream_t>(stream));
    cudaStreamAttrValue attr_fit = {};
    CUDA_CHECK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr_fit));

    es_status_t st_rst = es_reset_l2_persist_window(reinterpret_cast<es_stream_t>(stream));
    cudaStreamAttrValue attr_rst = {};
    CUDA_CHECK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr_rst));

    bool hw_supports = (max_persist >= (int)kSmallBytes) && (max_window >= (int)kSmallBytes);
    bool fit_ok = (st_fit == ES_OK) && (st_rst == ES_OK) &&
                  (attr_rst.accessPolicyWindow.num_bytes == 0) &&
                  (!hw_supports || (attr_fit.accessPolicyWindow.num_bytes == (size_t)kSmallBytes &&
                                    attr_fit.accessPolicyWindow.base_ptr == d_buf));
    report_case("common_l2_persist_1mib_set_reset", fit_ok,
                (float)attr_rst.accessPolicyWindow.num_bytes, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ============================================================================
// 2. eg2/ tests: EmbeddingGemma-2 FP32 kernels
// ============================================================================

float run_eg2_tests(const TestArgs& args, int& fails) {
    // 2a. es_eg2_is_unified_memory
    {
        int dev = 0, integrated = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
        int got = es_eg2_is_unified_memory();
        bool pass = (got == (integrated ? 1 : 0));
        report_case("eg2_is_unified_memory", pass, (float)std::abs(got - (integrated ? 1 : 0)),
                    0.0f, 0.0f, 0.0, 0.0, fails);
    }

    // 2b. es_eg2_gemm_f32 (rows=1 GEMV fallback + rows=32 cuBLAS SGEMM)
    for (int ci = 0; ci < 2; ++ci) {
        const int rows = (ci == 0) ? 1 : 32;
        const int in_dim = 512;
        const int out_dim = 768;
        Xorshift32 rng(0xE6201u + (uint32_t)ci);
        std::vector<float> h_x((size_t)rows * in_dim);
        std::vector<float> h_w((size_t)out_dim * in_dim);
        fill_rand_f32(h_x, rng, -0.5f, 0.5f);
        fill_rand_f32(h_w, rng, -0.5f, 0.5f);

        std::vector<float> h_ref((size_t)rows * out_dim, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < out_dim; ++o) {
                double acc = 0.0;
                for (int k = 0; k < in_dim; ++k) {
                    acc += (double)h_x[(size_t)r * in_dim + k] * (double)h_w[(size_t)o * in_dim + k];
                }
                h_ref[(size_t)r * out_dim + o] = (float)acc;
            }
        }

        float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, h_ref.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            if (es_eg2_gemm_f32(d_x, d_w, d_y, rows, in_dim, out_dim, nullptr) != 0) {
                std::fprintf(stderr, "es_eg2_gemm_f32 failed\n");
                std::exit(1);
            }
        }, args.warmup, args.iters);

        std::vector<float> h_got(h_ref.size());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());
        bool pass = (e.max_abs < 1e-4f && e.rel_l2 < 1e-5f);

        char label[64];
        std::snprintf(label, sizeof(label), "eg2_gemm_f32_r%d_%dx%d", rows, in_dim, out_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us,
                    (double)(h_x.size() + h_w.size() + h_ref.size()) * sizeof(float),
                    2.0 * (double)rows * in_dim * out_dim, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_y));
    }

    // 2c. es_eg2_rmsnorm_f32 (out-of-place and in-place)
    {
        const int rows = 32, dim = 512;
        const float eps = 1e-6f;
        Xorshift32 rng(0xE6202u);
        std::vector<float> h_x((size_t)rows * dim), h_w((size_t)dim);
        fill_rand_f32(h_x, rng, -1.0f, 1.0f);
        fill_rand_f32(h_w, rng, -0.3f, 0.3f);

        std::vector<float> h_ref((size_t)rows * dim);
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int d = 0; d < dim; ++d) {
                double v = h_x[(size_t)r * dim + d];
                sq += v * v;
            }
            float inv_rms = 1.0f / std::sqrt((float)(sq / dim) + eps);
            for (int d = 0; d < dim; ++d) {
                h_ref[(size_t)r * dim + d] = h_x[(size_t)r * dim + d] * inv_rms * (1.0f + h_w[d]);
            }
        }

        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            if (es_eg2_rmsnorm_f32(d_x, d_w, d_out, rows, dim, eps, nullptr) != 0) std::exit(1);
        }, args.warmup, args.iters);

        std::vector<float> h_got(h_ref.size());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

        // Also check in-place (out == x)
        if (es_eg2_rmsnorm_f32(d_x, d_w, d_x, rows, dim, eps, nullptr) != 0) std::exit(1);
        std::vector<float> h_got_ip(h_ref.size());
        CUDA_CHECK(cudaMemcpy(h_got_ip.data(), d_x, h_got_ip.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e_ip = compute_err_f32(h_got_ip.data(), h_ref.data(), h_ref.size());

        bool pass = (e.max_abs < 1e-5f && e_ip.max_abs < 1e-5f);
        report_case("eg2_rmsnorm_f32_r32_d512", pass, std::max(e.max_abs, e_ip.max_abs),
                    std::max(e.rel_l2, e_ip.rel_l2), us,
                    (double)(2 * h_x.size() + h_w.size()) * sizeof(float), 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 2d. es_eg2_rmsnorm_res_scale_f32
    {
        const int rows = 32, dim = 512;
        const float eps = 1e-6f;
        const float layer_scale = 0.75f;
        Xorshift32 rng(0xE6203u);
        std::vector<float> h_x((size_t)rows * dim), h_w((size_t)dim), h_res((size_t)rows * dim);
        fill_rand_f32(h_x, rng, -1.0f, 1.0f);
        fill_rand_f32(h_w, rng, -0.3f, 0.3f);
        fill_rand_f32(h_res, rng, -1.0f, 1.0f);

        std::vector<float> h_ref = h_res;
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int d = 0; d < dim; ++d) {
                double v = h_x[(size_t)r * dim + d];
                sq += v * v;
            }
            float inv_rms = 1.0f / std::sqrt((float)(sq / dim) + eps);
            for (int d = 0; d < dim; ++d) {
                float normed = h_x[(size_t)r * dim + d] * inv_rms * (1.0f + h_w[d]);
                h_ref[(size_t)r * dim + d] = (h_res[(size_t)r * dim + d] + normed) * layer_scale;
            }
        }

        float *d_x = nullptr, *d_w = nullptr, *d_res = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_res, h_res.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));

        if (es_eg2_rmsnorm_res_scale_f32(d_x, d_w, d_res, rows, dim, eps, layer_scale, nullptr) != 0) std::exit(1);
        std::vector<float> h_got(h_ref.size());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_res, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            if (es_eg2_rmsnorm_res_scale_f32(d_x, d_w, d_res, rows, dim, eps, layer_scale, nullptr) != 0) std::exit(1);
        }, args.warmup, args.iters);

        bool pass = (e.max_abs < 1e-5f && e.rel_l2 < 1e-5f);
        report_case("eg2_rmsnorm_res_scale_f32", pass, e.max_abs, e.rel_l2, us,
                    (double)(3 * h_x.size() + h_w.size()) * sizeof(float), 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_res));
    }

    // 2e. es_eg2_rope_f32
    {
        const int seq_len = 32, n_heads = 4, head_dim = 128;
        const float theta = 10000.0f;
        Xorshift32 rng(0xE6204u);
        std::vector<float> h_vec((size_t)seq_len * n_heads * head_dim);
        fill_rand_f32(h_vec, rng, -1.0f, 1.0f);
        std::vector<float> h_ref = h_vec;

        const int half_d = head_dim >> 1;
        for (int pos = 0; pos < seq_len; ++pos) {
            for (int h = 0; h < n_heads; ++h) {
                float* row = h_ref.data() + ((size_t)pos * n_heads + h) * head_dim;
                for (int i = 0; i < half_d; ++i) {
                    float freq = 1.0f / std::pow(theta, (float)(2 * i) / (float)head_dim);
                    float ang = (float)pos * freq;
                    float c = std::cos(ang), s = std::sin(ang);
                    float x0 = row[i], x1 = row[i + half_d];
                    row[i] = x0 * c - x1 * s;
                    row[i + half_d] = x0 * s + x1 * c;
                }
            }
        }

        float* d_vec = nullptr;
        CUDA_CHECK(cudaMalloc(&d_vec, h_vec.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_vec, h_vec.data(), h_vec.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (es_eg2_rope_f32(d_vec, seq_len, n_heads, head_dim, theta, nullptr) != 0) std::exit(1);

        std::vector<float> h_got(h_vec.size());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_vec, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            if (es_eg2_rope_f32(d_vec, seq_len, n_heads, head_dim, theta, nullptr) != 0) std::exit(1);
        }, args.warmup, args.iters);

        bool pass = (e.max_abs < 1e-5f && e.rel_l2 < 1e-5f);
        report_case("eg2_rope_f32_s32_h4_d128", pass, e.max_abs, e.rel_l2, us,
                    (double)(2 * h_vec.size()) * sizeof(float), 0.0, fails);

        CUDA_CHECK(cudaFree(d_vec));
    }

    // 2f. es_eg2_geglu_tanh_f32
    {
        const int n = 32 * 1024;
        Xorshift32 rng(0xE6205u);
        std::vector<float> h_gate((size_t)n), h_up((size_t)n), h_ref((size_t)n);
        fill_rand_f32(h_gate, rng, -3.0f, 3.0f);
        fill_rand_f32(h_up, rng, -2.0f, 2.0f);
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        for (int i = 0; i < n; ++i) {
            float g = h_gate[i];
            float gelu = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g)));
            h_ref[i] = gelu * h_up[i];
        }

        float *d_gate = nullptr, *d_up = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gate, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            if (es_eg2_geglu_tanh_f32(d_gate, d_up, d_out, n, nullptr) != 0) std::exit(1);
        }, args.warmup, args.iters);

        std::vector<float> h_got((size_t)n);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), (size_t)n);
        bool pass = (e.max_abs < 1e-5f && e.rel_l2 < 1e-5f);
        report_case("eg2_geglu_tanh_f32_n32k", pass, e.max_abs, e.rel_l2, us,
                    (double)(3 * n) * sizeof(float), 0.0, fails);

        CUDA_CHECK(cudaFree(d_gate));
        CUDA_CHECK(cudaFree(d_up));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 2g. es_eg2_attn_bidir_f32 (full + sliding window with padding mask)
    for (int ci = 0; ci < 2; ++ci) {
        const int seq_len = 24, n_heads = 4, n_kv_heads = 1, head_dim = 64;
        const int window_size = (ci == 0) ? 0 : 4;
        const float scale = 1.0f / std::sqrt((float)head_dim);
        Xorshift32 rng(0xE6206u + (uint32_t)ci);

        std::vector<float> h_q((size_t)seq_len * n_heads * head_dim);
        std::vector<float> h_k((size_t)seq_len * n_kv_heads * head_dim);
        std::vector<float> h_v((size_t)seq_len * n_kv_heads * head_dim);
        fill_rand_f32(h_q, rng, -0.5f, 0.5f);
        fill_rand_f32(h_k, rng, -0.5f, 0.5f);
        fill_rand_f32(h_v, rng, -0.5f, 0.5f);

        std::vector<uint8_t> h_mask((size_t)seq_len, 1);
        for (int t = seq_len - 4; t < seq_len; ++t) h_mask[t] = 0;

        std::vector<float> h_ref((size_t)seq_len * n_heads * head_dim, 0.0f);
        const int kv_group = n_heads / n_kv_heads;
        for (int qp = 0; qp < seq_len; ++qp) {
            if (h_mask[qp] == 0) continue;
            int k_lo = (window_size > 0) ? std::max(0, qp - window_size) : 0;
            int k_hi = (window_size > 0) ? std::min(seq_len, qp + window_size + 1) : seq_len;
            for (int qh = 0; qh < n_heads; ++qh) {
                int kh = qh / kv_group;
                const float* qv = h_q.data() + ((size_t)qp * n_heads + qh) * head_dim;
                float* ov = h_ref.data() + ((size_t)qp * n_heads + qh) * head_dim;
                std::vector<float> scores;
                std::vector<int> kpos;
                float smax = -1e30f;
                for (int kp = k_lo; kp < k_hi; ++kp) {
                    if (h_mask[kp] == 0) continue;
                    const float* kv = h_k.data() + ((size_t)kp * n_kv_heads + kh) * head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) dot += (double)qv[d] * kv[d];
                    float sc = (float)dot * scale;
                    scores.push_back(sc);
                    kpos.push_back(kp);
                    if (sc > smax) smax = sc;
                }
                double lsum = 0.0;
                std::vector<double> probs(scores.size());
                for (size_t i = 0; i < scores.size(); ++i) {
                    probs[i] = std::exp((double)scores[i] - smax);
                    lsum += probs[i];
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < scores.size(); ++i) {
                        const float* vv = h_v.data() + ((size_t)kpos[i] * n_kv_heads + kh) * head_dim;
                        acc += (probs[i] / lsum) * vv[d];
                    }
                    ov[d] = (float)acc;
                }
            }
        }

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
        uint8_t* d_mask = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_o, h_ref.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            if (es_eg2_attn_bidir_f32(d_q, d_k, d_v, d_mask, d_o, seq_len, n_heads, n_kv_heads,
                                      head_dim, window_size, scale, nullptr) != 0) std::exit(1);
        }, args.warmup, args.iters);

        std::vector<float> h_got(h_ref.size());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_o, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());
        bool pass = (e.max_abs < 1e-5f && e.rel_l2 < 1e-5f);

        char label[64];
        std::snprintf(label, sizeof(label), "eg2_attn_bidir_f32_w%d", window_size);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_o));
        CUDA_CHECK(cudaFree(d_mask));
    }

    // 2h. es_eg2_mean_pool_l2_f32
    float eg2_embed_us = 0.0f;
    {
        const int seq_len = 64, hidden_dim = 512, out_dim = 768;
        Xorshift32 rng(0xE6207u);
        std::vector<float> h_hid((size_t)seq_len * hidden_dim);
        std::vector<float> h_proj((size_t)out_dim * hidden_dim);
        fill_rand_f32(h_hid, rng, -0.5f, 0.5f);
        fill_rand_f32(h_proj, rng, -0.5f, 0.5f);
        std::vector<uint8_t> h_mask((size_t)seq_len, 1);
        for (int t = 48; t < seq_len; ++t) h_mask[t] = 0;

        std::vector<float> pooled((size_t)hidden_dim, 0.0f);
        int valid_cnt = 0;
        for (int t = 0; t < seq_len; ++t) {
            if (h_mask[t]) {
                ++valid_cnt;
                for (int h = 0; h < hidden_dim; ++h) pooled[h] += h_hid[(size_t)t * hidden_dim + h];
            }
        }
        for (int h = 0; h < hidden_dim; ++h) pooled[h] /= (float)valid_cnt;

        std::vector<float> h_ref((size_t)out_dim, 0.0f);
        double sq = 0.0;
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int h = 0; h < hidden_dim; ++h) {
                acc += (double)h_proj[(size_t)o * hidden_dim + h] * pooled[h];
            }
            h_ref[o] = (float)acc;
            sq += acc * acc;
        }
        float inv_n = 1.0f / (float)std::sqrt(sq);
        for (int o = 0; o < out_dim; ++o) h_ref[o] *= inv_n;

        float *d_hid = nullptr, *d_proj = nullptr, *d_out = nullptr;
        uint8_t* d_mask = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hid, h_hid.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)out_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mask, (size_t)seq_len * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_hid, h_hid.data(), h_hid.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), (size_t)seq_len * sizeof(uint8_t), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            if (es_eg2_mean_pool_l2_f32(d_hid, d_mask, d_proj, d_out, seq_len, hidden_dim, out_dim, nullptr) != 0) {
                std::exit(1);
            }
        }, args.warmup, args.iters);
        eg2_embed_us = us;

        std::vector<float> h_got((size_t)out_dim);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), (size_t)out_dim);
        double got_sq = 0.0;
        for (float v : h_got) got_sq += (double)v * v;
        bool norm_ok = std::fabs(std::sqrt(got_sq) - 1.0) < 1e-5;
        bool pass = norm_ok && (e.max_abs < 1e-5f && e.rel_l2 < 1e-5f);
        report_case("eg2_mean_pool_l2_f32_s64_512x768", pass, e.max_abs, e.rel_l2, us,
                    (double)(h_hid.size() + h_proj.size() + out_dim) * sizeof(float), 0.0, fails);

        CUDA_CHECK(cudaFree(d_hid));
        CUDA_CHECK(cudaFree(d_proj));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_mask));
    }

    return eg2_embed_us;
}

// ============================================================================
// 3. ops/ tests: norm_rope, sample_top_k_p + companions, mtp_draft
// ============================================================================

float run_ops_norm_rope_tests(const TestArgs& args, int& fails) {
    // 3a. es_rmsnorm_f16 (both plain and fused residual + unit_offset)
    float bench_rmsnorm_us = 0.0f;
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = (ci == 0) ? 1 : 16;
        const int32_t hidden_dim = 4096;
        const float eps = 1e-6f;
        const int32_t add_res = (ci == 0) ? 0 : 1;
        const int32_t unit_off = (ci == 0) ? 0 : 1;
        Xorshift32 rng(0x90101u + (uint32_t)ci);

        std::vector<half> h_x((size_t)rows * hidden_dim), h_w((size_t)hidden_dim), h_res((size_t)rows * hidden_dim);
        fill_rand_f16(h_x, rng, -0.8f, 0.8f);
        fill_rand_f16(h_w, rng, -0.5f, 0.5f);
        fill_rand_f16(h_res, rng, -0.8f, 0.8f);

        std::vector<float> ref_out((size_t)rows * hidden_dim);
        std::vector<float> ref_res((size_t)rows * hidden_dim);
        const float bias = unit_off ? 1.0f : 0.0f;
        for (int32_t r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                size_t idx = (size_t)r * hidden_dim + d;
                float v = f16_to_f32(h_x[idx]);
                if (add_res) {
                    v += f16_to_f32(h_res[idx]);
                    ref_res[idx] = f16_to_f32(f32_to_f16(v));
                }
                sq += (double)v * v;
            }
            float inv_rms = 1.0f / std::sqrt((float)(sq / hidden_dim) + eps);
            for (int32_t d = 0; d < hidden_dim; ++d) {
                size_t idx = (size_t)r * hidden_dim + d;
                float s = add_res ? ref_res[idx] : f16_to_f32(h_x[idx]);
                ref_out[idx] = s * inv_rms * (f16_to_f32(h_w[d]) + bias);
            }
        }

        half *d_x = nullptr, *d_w = nullptr, *d_res = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_res, h_res.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(half), cudaMemcpyHostToDevice));

        ES_CHECK(es_rmsnorm_f16(d_x, d_w, add_res ? d_res : nullptr, d_out,
                                rows, hidden_dim, eps, add_res, unit_off, nullptr));

        std::vector<half> got_out(h_x.size()), got_res(h_res.size());
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_res.data(), d_res, got_res.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats e_out = compute_err_f16(got_out.data(), ref_out.data(), ref_out.size());
        ErrStats e_res = add_res ? compute_err_f16(got_res.data(), ref_res.data(), ref_res.size()) : ErrStats{};

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_rmsnorm_f16(d_x, d_w, add_res ? d_res : nullptr, d_out,
                                    rows, hidden_dim, eps, add_res, unit_off, nullptr));
        }, args.warmup, args.iters);
        if (ci == 0) bench_rmsnorm_us = us;

        bool pass = (e_out.max_abs < 5e-3f && e_out.rel_l2 < 2e-3f && e_res.max_abs < 5e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "ops_rmsnorm_f16_r%d_res%d_u%d", rows, add_res, unit_off);
        report_case(label, pass, std::max(e_out.max_abs, e_res.max_abs), e_out.rel_l2, us,
                    (double)(2 * h_x.size() + h_w.size()) * sizeof(half), 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_res));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 3b. es_rmsnorm_per_head_f16
    {
        const int32_t rows = 8, num_heads = 16, head_dim = 128;
        const float eps = 1e-6f;
        const int32_t unit_off = 1;
        Xorshift32 rng(0x90102u);

        std::vector<half> h_x((size_t)rows * num_heads * head_dim), h_w((size_t)head_dim);
        fill_rand_f16(h_x, rng, -0.8f, 0.8f);
        fill_rand_f16(h_w, rng, -0.4f, 0.4f);

        std::vector<float> ref(h_x.size());
        for (int32_t s = 0; s < rows * num_heads; ++s) {
            double sq = 0.0;
            for (int32_t d = 0; d < head_dim; ++d) {
                float v = f16_to_f32(h_x[(size_t)s * head_dim + d]);
                sq += (double)v * v;
            }
            float inv_rms = 1.0f / std::sqrt((float)(sq / head_dim) + eps);
            for (int32_t d = 0; d < head_dim; ++d) {
                size_t idx = (size_t)s * head_dim + d;
                ref[idx] = f16_to_f32(h_x[idx]) * inv_rms * (f16_to_f32(h_w[d]) + 1.0f);
            }
        }

        half *d_x = nullptr, *d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

        ES_CHECK(es_rmsnorm_per_head_f16(d_x, d_w, rows, num_heads, head_dim, eps, unit_off, nullptr));
        std::vector<half> got(h_x.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_x, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(got.data(), ref.data(), ref.size());

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_rmsnorm_per_head_f16(d_x, d_w, rows, num_heads, head_dim, eps, unit_off, nullptr));
        }, args.warmup, args.iters);

        bool pass = (e.max_abs < 5e-3f && e.rel_l2 < 2e-3f);
        report_case("ops_rmsnorm_per_head_f16_r8_h16_d128", pass, e.max_abs, e.rel_l2, us,
                    (double)(2 * h_x.size() + h_w.size()) * sizeof(half), 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
    }

    // 3c. es_rope_yarn_f16 (partial NEOX RoPE: rotary_dim=64, head_dim=128, yarn_scale=4.0)
    float bench_rope_us = 0.0f;
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = (ci == 0) ? 1 : 8;
        const int32_t num_q_heads = (ci == 0) ? 32 : 16;
        const int32_t num_kv_heads = (ci == 0) ? 8 : 4;
        const int32_t head_dim = 128;
        const int32_t rotary_dim = (ci == 0) ? 128 : 64;
        const float base_theta = 1000000.0f;
        const float yarn_scale = (ci == 0) ? 1.0f : 4.0f;
        const float yarn_attn = (ci == 0) ? 1.0f : 1.1386f;
        const float beta_fast = 32.0f, beta_slow = 1.0f;
        const int32_t orig_max_pos = 32768;

        Xorshift32 rng(0x90103u + (uint32_t)ci);
        std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
        std::vector<half> h_k((size_t)rows * num_kv_heads * head_dim);
        fill_rand_f16(h_q, rng, -0.8f, 0.8f);
        fill_rand_f16(h_k, rng, -0.8f, 0.8f);
        std::vector<int32_t> h_pos((size_t)rows);
        for (int32_t r = 0; r < rows; ++r) h_pos[r] = 17 + r * 313;

        std::vector<float> ref_q(h_q.size()), ref_k(h_k.size());
        for (size_t i = 0; i < h_q.size(); ++i) ref_q[i] = f16_to_f32(h_q[i]);
        for (size_t i = 0; i < h_k.size(); ++i) ref_k[i] = f16_to_f32(h_k[i]);

        const int32_t half_rot = rotary_dim >> 1;
        constexpr float kPi = 3.14159265358979323846f;
        float log_base = std::log(base_theta);
        float low_dim = std::floor(((float)rotary_dim * std::log((float)orig_max_pos / (beta_fast * 2.0f * kPi))) / (2.0f * log_base));
        float high_dim = std::ceil(((float)rotary_dim * std::log((float)orig_max_pos / (beta_slow * 2.0f * kPi))) / (2.0f * log_base));
        low_dim = std::min(std::max(low_dim, 0.0f), (float)(half_rot - 1));
        high_dim = std::min(std::max(high_dim, 0.0f), (float)(half_rot - 1));
        float neg_log2_base_over_half = -std::log2(base_theta) / (float)half_rot;

        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t pair = 0; pair < half_rot; ++pair) {
                float freq = std::exp2(neg_log2_base_over_half * (float)pair);
                float inv_freq = freq;
                if (yarn_scale > 1.0f) {
                    float denom = std::max(high_dim - low_dim, 1e-5f);
                    float gamma = std::min(std::max(((float)pair - low_dim) / denom, 0.0f), 1.0f);
                    inv_freq = gamma * (freq / yarn_scale) + (1.0f - gamma) * freq;
                }
                float ang = (float)h_pos[r] * inv_freq;
                float c = std::cos(ang) * yarn_attn;
                float s = std::sin(ang) * yarn_attn;

                for (int32_t h = 0; h < num_q_heads; ++h) {
                    float* qh = ref_q.data() + ((size_t)r * num_q_heads + h) * head_dim;
                    float q0 = qh[pair], q1 = qh[pair + half_rot];
                    qh[pair] = q0 * c - q1 * s;
                    qh[pair + half_rot] = q1 * c + q0 * s;
                }
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    float* kh = ref_k.data() + ((size_t)r * num_kv_heads + h) * head_dim;
                    float k0 = kh[pair], k1 = kh[pair + half_rot];
                    kh[pair] = k0 * c - k1 * s;
                    kh[pair + half_rot] = k1 * c + k0 * s;
                }
            }
        }

        half *d_q = nullptr, *d_k = nullptr;
        int32_t* d_pos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_rope_yarn_f16(d_q, d_k, d_pos, rows, num_q_heads, num_kv_heads, head_dim,
                                  rotary_dim, base_theta, yarn_scale, yarn_attn,
                                  beta_fast, beta_slow, orig_max_pos, nullptr));

        std::vector<half> got_q(h_q.size()), got_k(h_k.size());
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, got_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_k.data(), d_k, got_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats eq = compute_err_f16(got_q.data(), ref_q.data(), ref_q.size());
        ErrStats ek = compute_err_f16(got_k.data(), ref_k.data(), ref_k.size());

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_rope_yarn_f16(d_q, d_k, d_pos, rows, num_q_heads, num_kv_heads, head_dim,
                                      rotary_dim, base_theta, yarn_scale, yarn_attn,
                                      beta_fast, beta_slow, orig_max_pos, nullptr));
        }, args.warmup, args.iters);
        if (ci == 0) bench_rope_us = us;

        bool pass = (eq.max_abs < 5e-3f && eq.rel_l2 < 2e-3f && ek.max_abs < 5e-3f && ek.rel_l2 < 2e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "ops_rope_yarn_f16_r%d_rot%d_y%.0f", rows, rotary_dim, yarn_scale);
        report_case(label, pass, std::max(eq.max_abs, ek.max_abs), std::max(eq.rel_l2, ek.rel_l2), us,
                    (double)(2 * (h_q.size() + h_k.size())) * sizeof(half), 0.0, fails);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_pos));
    }

    // 3d. es_swiglu_f16
    {
        const int32_t rows = 8, inter_dim = 4096;
        Xorshift32 rng(0x90104u);
        std::vector<half> h_gate((size_t)rows * inter_dim), h_up((size_t)rows * inter_dim);
        fill_rand_f16(h_gate, rng, -2.0f, 2.0f);
        fill_rand_f16(h_up, rng, -1.5f, 1.5f);

        std::vector<float> ref(h_gate.size());
        for (size_t i = 0; i < h_gate.size(); ++i) {
            float g = f16_to_f32(h_gate[i]);
            float u = f16_to_f32(h_up[i]);
            ref[i] = (g / (1.0f + std::exp(-g))) * u;
        }

        half *d_gate = nullptr, *d_up = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_gate.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_swiglu_f16(d_gate, d_up, d_out, rows, inter_dim, nullptr));
        }, args.warmup, args.iters);

        std::vector<half> got(h_gate.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(got.data(), ref.data(), ref.size());
        bool pass = (e.max_abs < 5e-3f && e.rel_l2 < 2e-3f);
        report_case("ops_swiglu_f16_r8_d4096", pass, e.max_abs, e.rel_l2, us,
                    (double)(3 * h_gate.size()) * sizeof(half), 0.0, fails);

        CUDA_CHECK(cudaFree(d_gate));
        CUDA_CHECK(cudaFree(d_up));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 3e. es_residual_add_f16 (aligned vec8 + tail)
    {
        const int32_t elems = 8195;
        Xorshift32 rng(0x90105u);
        std::vector<half> h_dst((size_t)elems), h_add((size_t)elems);
        fill_rand_f16(h_dst, rng, -2.0f, 2.0f);
        fill_rand_f16(h_add, rng, -2.0f, 2.0f);

        std::vector<float> ref((size_t)elems);
        for (int32_t i = 0; i < elems; ++i) {
            ref[i] = f16_to_f32(h_dst[i]) + f16_to_f32(h_add[i]);
        }

        half *d_dst = nullptr, *d_add = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dst, h_dst.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_add, h_add.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_add, h_add.data(), h_add.size() * sizeof(half), cudaMemcpyHostToDevice));

        ES_CHECK(es_residual_add_f16(d_dst, d_add, elems, nullptr));
        std::vector<half> got(h_dst.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(got.data(), ref.data(), ref.size());

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_residual_add_f16(d_dst, d_add, elems, nullptr));
        }, args.warmup, args.iters);

        bool pass = (e.max_abs < 5e-3f && e.rel_l2 < 2e-3f);
        report_case("ops_residual_add_f16_n8195", pass, e.max_abs, e.rel_l2, us,
                    (double)(3 * elems) * sizeof(half), 0.0, fails);

        CUDA_CHECK(cudaFree(d_dst));
        CUDA_CHECK(cudaFree(d_add));
    }

    return bench_rmsnorm_us + bench_rope_us;
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_ops_common_eg2_norm (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;
    run_common_cast_tests(args, fails);
    run_common_host_mapped_test(args, fails);
    run_common_l2_persist_test(fails);
    const float eg2_embed_us = run_eg2_tests(args, fails);
    const float norm_rope_us = run_ops_norm_rope_tests(args, fails);
    {
        law33::GuardedBuf<half> gbuf(128);
        gbuf.poison_and_verify();
        bool poison_landed = gbuf.verify_poison_intact();
        bool guard_ok = gbuf.verify_canaries("ops_common_eg2_norm_guard");
        const double bytes_moved = 2.0 * (double)gbuf.payload_bytes;
        const law33::RooflineMetrics rm = law33::measure_roofline(1, 5, bytes_moved, [&]() {
            CUDA_CHECK(cudaMemsetAsync(gbuf.ptr(), 0, gbuf.payload_bytes, nullptr));
        });
        law33::report_roofline("ops_common_eg2_norm_law33_guard", poison_landed && guard_ok, 0.0, 0.0, rm, "law33_guard", fails);
    }
    (void)law33::run_canary_self_test(fails);
    if (args.bench) {
        std::printf("BENCH norm_rope_us %.3f\n", norm_rope_us);
        std::printf("BENCH eg2_embed_us %.3f\n", eg2_embed_us);
    }
    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
