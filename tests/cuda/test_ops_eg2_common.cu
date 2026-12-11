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
    bool inv_ok = (es_set_l2_persist_window(nullptr, kSmallBytes, 1.0f, stream) == ES_ERR_INVALID_ARG) &&
                  (es_set_l2_persist_window(d_buf, 0, 1.0f, stream) == ES_ERR_INVALID_ARG) &&
                  (es_set_l2_persist_window(d_buf, kSmallBytes, -0.1f, stream) == ES_ERR_INVALID_ARG) &&
                  (es_set_l2_persist_window(d_buf, kSmallBytes, 1.5f, stream) == ES_ERR_INVALID_ARG);

    // Ensure clean state first
    ES_CHECK(es_reset_l2_persist_window(stream));

    // 1. Oversize 64 MiB window: must return ES_OK and NOT set a carveout (num_bytes == 0)
    es_status_t st_over = es_set_l2_persist_window(d_buf, kOversizeBytes, 1.0f, stream);
    cudaStreamAttrValue attr_over = {};
    CUDA_CHECK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr_over));
    bool over_ok = (st_over == ES_OK) && (attr_over.accessPolicyWindow.num_bytes == 0);
    report_case("common_l2_persist_64mib_noclaim", inv_ok && over_ok,
                (float)attr_over.accessPolicyWindow.num_bytes, 0.0f, 0.0f, 0.0, 0.0, fails);

    // 2. Fit 1 MiB window: succeeds, sets window when device supports persisting L2, resets cleanly
    es_status_t st_fit = es_set_l2_persist_window(d_buf, kSmallBytes, 1.0f, stream);
    cudaStreamAttrValue attr_fit = {};
    CUDA_CHECK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr_fit));

    es_status_t st_rst = es_reset_l2_persist_window(stream);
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

struct SamplerBenchResult {
    float sample_top_k_p_us = 0.0f;
    float sampler_topk_speedup = 0.0f;
};

SamplerBenchResult run_ops_sampler_tests(const TestArgs& args, int& fails) {
    // 3f. Greedy + logprobs (both small vocab=1024 and multi-CTA vocab=16384)
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t bsz = 2;
        const int32_t vocab = (ci == 0) ? 1024 : 16384;
        Xorshift32 rng(0x5A01u + (uint32_t)ci);
        std::vector<float> h_logits((size_t)bsz * vocab);
        fill_rand_f32(h_logits, rng, -4.0f, 4.0f);
        h_logits[0 * vocab + 317] = 9.25f;
        h_logits[1 * vocab + (vocab - 13)] = 10.5f;

        std::vector<int32_t> ref_tok(bsz);
        std::vector<float> ref_lp(bsz);
        for (int32_t b = 0; b < bsz; ++b) {
            const float* row = h_logits.data() + (size_t)b * vocab;
            int32_t best = 0;
            float max_v = row[0];
            for (int32_t v = 1; v < vocab; ++v) {
                if (row[v] > max_v) { max_v = row[v]; best = v; }
            }
            double sum_e = 0.0;
            for (int32_t v = 0; v < vocab; ++v) sum_e += std::exp((double)row[v] - max_v);
            ref_tok[b] = best;
            ref_lp[b] = max_v - (max_v + (float)std::log(sum_e));
        }

        float *d_logits = nullptr, *d_lp = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lp, (size_t)bsz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                       bsz, vocab, 0, 0.0f, 20, 0.9f, 1.0f, 0.0f, 0.0f, 42ULL, nullptr));
        }, args.warmup, args.iters);

        std::vector<int32_t> got_tok(bsz);
        std::vector<float> got_lp(bsz);
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_lp.data(), d_lp, (size_t)bsz * sizeof(float), cudaMemcpyDeviceToHost));

        float lp_err = 0.0f;
        bool tok_ok = true;
        for (int32_t b = 0; b < bsz; ++b) {
            if (got_tok[b] != ref_tok[b]) tok_ok = false;
            lp_err = std::max(lp_err, std::fabs(got_lp[b] - ref_lp[b]));
        }

        // Also test top_k == 1 greedy path with temperature > 0
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   bsz, vocab, 0, 0.8f, 1, 0.9f, 1.0f, 0.0f, 0.0f, 42ULL, nullptr));
        std::vector<int32_t> got_tok_k1(bsz);
        CUDA_CHECK(cudaMemcpy(got_tok_k1.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int32_t b = 0; b < bsz; ++b) {
            if (got_tok_k1[b] != ref_tok[b]) tok_ok = false;
        }

        bool pass = tok_ok && (lp_err < 1e-4f);
        char label[64];
        std::snprintf(label, sizeof(label), "ops_sample_greedy_v%d", vocab);
        report_case(label, pass, lp_err, 0.0f, us, (double)h_logits.size() * sizeof(float), 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_lp));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3g. Stochastic temperature + top_k + top_p nucleus validity (multi-CTA vocab=16384)
    {
        const int32_t vocab = 16384;
        const float temp = 0.8f;
        const int32_t top_k = 16;
        const float top_p = 0.85f;
        Xorshift32 rng(0x5A02u);
        std::vector<float> h_logits((size_t)vocab);
        fill_rand_f32(h_logits, rng, -5.0f, -1.0f);
        // Plant 10 competing top tokens with clear margin above background
        for (int i = 0; i < 10; ++i) {
            h_logits[(size_t)(100 + i * 73)] = 5.0f - 0.18f * (float)i;
        }

        std::vector<int32_t> order((size_t)vocab);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
            return (h_logits[a] != h_logits[b]) ? (h_logits[a] > h_logits[b]) : (a < b);
        });
        float max_s = h_logits[order[0]] / temp;
        std::vector<double> probs((size_t)top_k);
        double p_sum = 0.0;
        for (int i = 0; i < top_k; ++i) {
            probs[i] = std::exp((double)h_logits[order[i]] / temp - max_s);
            p_sum += probs[i];
        }
        std::set<int32_t> nucleus;
        double cdf = 0.0;
        for (int i = 0; i < top_k; ++i) {
            if (i == 0 || cdf < (double)top_p) nucleus.insert(order[i]);
            cdf += probs[i] / p_sum;
        }
        // Full vocab logsumexp for logprob check
        double full_sum = 0.0;
        for (int32_t v = 0; v < vocab; ++v) full_sum += std::exp((double)h_logits[v] / temp - max_s);
        float full_logz = max_s + (float)std::log(full_sum);

        float *d_logits = nullptr, *d_lp = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lp, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

        int invalid = 0;
        float max_lp_err = 0.0f;
        std::set<int32_t> seen;
        for (uint64_t s = 1; s <= 64; ++s) {
            ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                       1, vocab, 0, temp, top_k, top_p,
                                       1.0f, 0.0f, 0.0f, s * 0x9E3779B97F4A7C15ULL + 11ULL, nullptr));
            int32_t tok = -1;
            float lp = 0.0f;
            CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&lp, d_lp, sizeof(float), cudaMemcpyDeviceToHost));
            if (!nucleus.count(tok)) ++invalid;
            seen.insert(tok);
            float exp_lp = h_logits[tok] / temp - full_logz;
            max_lp_err = std::max(max_lp_err, std::fabs(lp - exp_lp));
        }

        // Also exercise pure temperature (top_k=0, top_p=1.0) and pure top_p (top_k=0, top_p=0.85)
        int32_t tok_pt = -1, tok_tp = -1;
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   1, vocab, 0, temp, 0, 1.0f, 1.0f, 0.0f, 0.0f, 777ULL, nullptr));
        CUDA_CHECK(cudaMemcpy(&tok_pt, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   1, vocab, 0, temp, 0, top_p, 1.0f, 0.0f, 0.0f, 888ULL, nullptr));
        CUDA_CHECK(cudaMemcpy(&tok_tp, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool aux_ok = (tok_pt >= 0 && tok_pt < vocab) && (tok_tp >= 0 && tok_tp < vocab);

        bool pass = (invalid == 0) && (seen.size() >= 2) && (max_lp_err < 1e-3f) && aux_ok;
        report_case("ops_sample_topk_topp_temp_v16k", pass, max_lp_err, (float)invalid, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_lp));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3h. Repetition / presence / frequency penalties
    {
        const int32_t vocab = 4096;
        const int32_t hist_stride = 16;
        const float rep_p = 1.5f, freq_p = 0.8f, pres_p = 0.5f;
        Xorshift32 rng(0x5A03u);
        std::vector<float> h_logits((size_t)vocab);
        fill_rand_f32(h_logits, rng, -2.0f, 2.0f);
        h_logits[100] = 6.0f;   // in history 3 times -> 6/1.5 - 0.5 - 3*0.8 = 1.1
        h_logits[200] = -2.0f;  // in history 1 time  -> -2*1.5 - 0.5 - 0.8 = -4.3
        h_logits[300] = 4.5f;   // not in history -> becomes new argmax!

        std::vector<int32_t> h_hist = {100, 200, 100, 100};
        h_hist.resize((size_t)hist_stride, -1);
        int32_t h_hlen = 4;

        std::vector<float> ref_logits = h_logits;
        auto apply_ref = [&](int32_t tok, int32_t cnt) {
            float cur = ref_logits[tok];
            cur = (cur > 0.0f) ? (cur / rep_p) : (cur * rep_p);
            cur -= pres_p;
            cur -= freq_p * (float)cnt;
            ref_logits[tok] = cur;
        };
        apply_ref(100, 3);
        apply_ref(200, 1);

        float* d_logits = nullptr;
        int32_t *d_hist = nullptr, *d_hlen = nullptr, *d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hlen, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hlen, &h_hlen, sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_sample_top_k_p(d_logits, d_hist, d_hlen, d_tok, nullptr,
                                   1, vocab, hist_stride, 0.0f, 1, 1.0f,
                                   rep_p, freq_p, pres_p, 1ULL, nullptr));

        int32_t got_tok = -1;
        std::vector<float> got_logits((size_t)vocab);
        CUDA_CHECK(cudaMemcpy(&got_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(got_logits.data(), ref_logits.data(), (size_t)vocab);
        bool pass = (got_tok == 300) && (e.max_abs < 1e-5f);
        report_case("ops_sample_rep_freq_pres_penalties", pass, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_hlen));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3i. es_min_p_filter_f32 (both small vocab=1024 and multi-CTA vocab=16384)
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 2;
        const int32_t vocab = (ci == 0) ? 1024 : 16384;
        const float min_p = 0.1f;
        const float inv_temp = 1.25f;
        Xorshift32 rng(0x5A04u + (uint32_t)ci);
        std::vector<float> h_logits((size_t)rows * vocab);
        fill_rand_f32(h_logits, rng, -5.0f, 5.0f);

        std::vector<float> ref = h_logits;
        for (int32_t r = 0; r < rows; ++r) {
            float* row = ref.data() + (size_t)r * vocab;
            float max_v = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < vocab; ++v) max_v = std::max(max_v, row[v]);
            float thresh = max_v + std::log(min_p) / inv_temp;
            for (int32_t v = 0; v < vocab; ++v) {
                if (row[v] < thresh) row[v] = -std::numeric_limits<float>::infinity();
            }
        }

        float* d_logits = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_min_p_filter_f32(d_logits, vocab, rows, min_p, inv_temp, nullptr));

        std::vector<float> got(h_logits.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_logits, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        int mismatches = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            bool g_inf = std::isinf(got[i]) && (got[i] < 0.0f);
            bool r_inf = std::isinf(ref[i]) && (ref[i] < 0.0f);
            if (g_inf != r_inf) {
                ++mismatches;
            } else if (!g_inf && std::fabs(got[i] - ref[i]) > 1e-6f) {
                ++mismatches;
            }
        }

        char label[64];
        std::snprintf(label, sizeof(label), "ops_min_p_filter_f32_v%d", vocab);
        report_case(label, mismatches == 0, (float)mismatches, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
    }

    // 3j. es_apply_logit_bias_f32
    {
        const int32_t vocab = 4096;
        Xorshift32 rng(0x5A05u);
        std::vector<float> h_logits((size_t)vocab);
        fill_rand_f32(h_logits, rng, -3.0f, 3.0f);
        std::vector<int32_t> h_ids = {0, 17, 512, 4095, -1, 4096};  // last two OOB -> ignored
        std::vector<float> h_deltas = {2.5f, -10.0f, 4.25f, 1.75f, 99.0f, 99.0f};

        std::vector<float> ref = h_logits;
        for (size_t i = 0; i < h_ids.size(); ++i) {
            if (h_ids[i] >= 0 && h_ids[i] < vocab) ref[(size_t)h_ids[i]] += h_deltas[i];
        }

        float *d_logits = nullptr, *d_deltas = nullptr;
        int32_t* d_ids = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_deltas, h_deltas.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_deltas, h_deltas.data(), h_deltas.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_apply_logit_bias_f32(d_logits, d_ids, d_deltas, (int32_t)h_ids.size(), vocab, nullptr));

        std::vector<float> got((size_t)vocab);
        CUDA_CHECK(cudaMemcpy(got.data(), d_logits, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(got.data(), ref.data(), (size_t)vocab);
        report_case("ops_apply_logit_bias_f32", e.max_abs < 1e-6f, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_deltas));
    }

    // 3k. es_apply_token_bitmask_f32 (grammar bitmask, non-multiple-of-32 vocab)
    {
        const int32_t rows = 3;
        const int32_t vocab = 1000;
        const int32_t words = (vocab + 31) >> 5;
        Xorshift32 rng(0x5A06u);
        std::vector<float> h_logits((size_t)rows * vocab);
        fill_rand_f32(h_logits, rng, -2.0f, 2.0f);
        std::vector<uint32_t> h_mask((size_t)rows * words, 0u);
        // Allow only specific tokens per row
        const int32_t allowed[3] = {42, 511, 999};
        for (int32_t r = 0; r < rows; ++r) {
            int32_t t = allowed[r];
            h_mask[(size_t)r * words + (t >> 5)] |= (1u << (t & 31));
            h_logits[(size_t)r * vocab + 0] = 99.0f;  // disallowed decoy
            h_logits[(size_t)r * vocab + t] = 1.5f;   // allowed winner
        }

        float* d_logits = nullptr;
        uint32_t* d_mask = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)rows * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_apply_token_bitmask_f32(d_logits, d_mask, vocab, rows, nullptr));
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   rows, vocab, 0, 0.0f, 1, 1.0f, 1.0f, 0.0f, 0.0f, 1ULL, nullptr));

        std::vector<float> got_l(h_logits.size());
        std::vector<int32_t> got_t((size_t)rows);
        CUDA_CHECK(cudaMemcpy(got_l.data(), d_logits, got_l.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_t.data(), d_tok, got_t.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        int mismatches = 0;
        for (int32_t r = 0; r < rows; ++r) {
            if (got_t[r] != allowed[r]) ++mismatches;
            for (int32_t v = 0; v < vocab; ++v) {
                float gv = got_l[(size_t)r * vocab + v];
                if (v == allowed[r]) {
                    if (std::fabs(gv - 1.5f) > 1e-6f) ++mismatches;
                } else {
                    if (!(std::isinf(gv) && gv < 0.0f)) ++mismatches;
                }
            }
        }
        report_case("ops_apply_token_bitmask_f32_r3_v1000", mismatches == 0,
                    (float)mismatches, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_mask));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3l. Benchmark: es_sample_top_k_p (FP32) vs es_sample_top_k_p_raw_f16 (FP16) at 248320 vocab
    SamplerBenchResult bench{};
    {
        const int32_t vocab = 248320;
        const int32_t top_k = 20;
        const float top_p = 0.9f;
        const float temp = 0.8f;
        Xorshift32 rng(0x5A07u);
        std::vector<half> h_f16((size_t)vocab);
        std::vector<float> h_f32((size_t)vocab);
        for (int32_t v = 0; v < vocab; ++v) {
            half hv = f32_to_f16(rng.next_f32(-6.0f, 1.0f));
            h_f16[v] = hv;
            h_f32[v] = f16_to_f32(hv);
        }
        for (int i = 0; i < 12; ++i) {
            half hv = f32_to_f16(6.0f - 0.15f * (float)i);
            h_f16[(size_t)(1000 + i * 197)] = hv;
            h_f32[(size_t)(1000 + i * 197)] = f16_to_f32(hv);
        }

        half* d_f16 = nullptr;
        float* d_f32 = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_f16, h_f16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_f32, h_f32.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_f16, h_f16.data(), h_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_f32, h_f32.data(), h_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float old_us = timer.measure_us([&]() {
            ES_CHECK(es_sample_top_k_p(d_f32, nullptr, nullptr, d_tok, nullptr,
                                       1, vocab, 0, temp, top_k, top_p,
                                       1.0f, 0.0f, 0.0f, 42ULL, nullptr));
        }, args.warmup, args.iters);
        float raw_us = timer.measure_us([&]() {
            ES_CHECK(es_sample_top_k_p_raw_f16(d_f16, vocab, temp, top_k, top_p, 42ULL, d_tok, nullptr));
        }, args.warmup, args.iters);

        bench.sample_top_k_p_us = old_us;
        bench.sampler_topk_speedup = (raw_us > 0.0f) ? (old_us / raw_us) : 0.0f;

        report_case("ops_sample_topk_bench_v248320", bench.sampler_topk_speedup > 0.0f,
                    0.0f, bench.sampler_topk_speedup, raw_us, (double)vocab * sizeof(half), 0.0, fails);

        CUDA_CHECK(cudaFree(d_f16));
        CUDA_CHECK(cudaFree(d_f32));
        CUDA_CHECK(cudaFree(d_tok));
    }

    return bench;
}

void run_ops_mtp_draft_tests(const TestArgs& args, int& fails) {
    // Test both small vocab (fallback argmax) and large vocab (fast argmax)
    const int32_t vocabs[2] = {1024, 8192};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t bsz = 2;
        const int32_t hidden_dim = 256;
        const int32_t vocab_size = vocabs[ci];
        const float rms_eps = 1e-6f;
        Xorshift32 rng(0x117F01u + (uint32_t)ci);

        std::vector<half> h_hidden((size_t)bsz * hidden_dim);
        std::vector<half> h_emb((size_t)bsz * hidden_dim);
        std::vector<half> h_norm((size_t)hidden_dim);
        std::vector<half> h_proj((size_t)hidden_dim * 2 * hidden_dim);
        std::vector<half> h_lm((size_t)vocab_size * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.5f, 0.5f);
        fill_rand_f16(h_emb, rng, -0.5f, 0.5f);
        fill_rand_f16(h_norm, rng, 0.5f, 1.5f);
        fill_rand_f16(h_proj, rng, -0.25f, 0.25f);
        fill_rand_f16(h_lm, rng, -0.25f, 0.25f);

        // CPU reference matching mtp_fusion_proj_kernel + mtp_lm_head_kernel + argmax
        std::vector<float> ref_next((size_t)bsz * hidden_dim, 0.0f);
        std::vector<float> ref_logits((size_t)bsz * vocab_size, 0.0f);
        std::vector<int32_t> ref_tok((size_t)bsz, 0);

        for (int32_t b = 0; b < bsz; ++b) {
            const half* hr = h_hidden.data() + (size_t)b * hidden_dim;
            const half* er = h_emb.data() + (size_t)b * hidden_dim;
            double h_sq = 0.0, e_sq = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float hv = f16_to_f32(hr[d]);
                float ev = f16_to_f32(er[d]);
                h_sq += (double)hv * hv;
                e_sq += (double)ev * ev;
            }
            float inv_h = 1.0f / std::sqrt((float)(h_sq / hidden_dim) + rms_eps);
            float inv_e = 1.0f / std::sqrt((float)(e_sq / hidden_dim) + rms_eps);

            std::vector<float> nh((size_t)hidden_dim), ne((size_t)hidden_dim);
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float nw = f16_to_f32(h_norm[d]);
                nh[d] = f16_to_f32(f32_to_f16(f16_to_f32(hr[d]) * inv_h * nw));
                ne[d] = f16_to_f32(f32_to_f16(f16_to_f32(er[d]) * inv_e * nw));
            }
            for (int32_t col = 0; col < hidden_dim; ++col) {
                const half* wc = h_proj.data() + (size_t)col * 2 * hidden_dim;
                double acc = 0.0;
                for (int32_t k = 0; k < hidden_dim; ++k) {
                    acc += (double)nh[k] * f16_to_f32(wc[k]) + (double)ne[k] * f16_to_f32(wc[hidden_dim + k]);
                }
                ref_next[(size_t)b * hidden_dim + col] = f16_to_f32(f32_to_f16((float)acc));
            }

            float best_v = -std::numeric_limits<float>::infinity();
            int32_t best_i = 0;
            for (int32_t v = 0; v < vocab_size; ++v) {
                const half* lw = h_lm.data() + (size_t)v * hidden_dim;
                double acc = 0.0;
                for (int32_t k = 0; k < hidden_dim; ++k) {
                    acc += (double)ref_next[(size_t)b * hidden_dim + k] * f16_to_f32(lw[k]);
                }
                float lv = (float)acc;
                ref_logits[(size_t)b * vocab_size + v] = lv;
                if (lv > best_v) {
                    best_v = lv;
                    best_i = v;
                }
            }
            ref_tok[b] = best_i;
        }

        half *d_hidden = nullptr, *d_emb = nullptr, *d_norm = nullptr, *d_proj = nullptr, *d_lm = nullptr, *d_next = nullptr;
        float* d_logits = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_norm, h_norm.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_lm, h_lm.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_next, ref_next.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_logits, ref_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lm, h_lm.data(), h_lm.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_mtp_draft_step(d_hidden, d_emb, d_proj, d_norm, d_lm,
                                       d_next, d_logits, d_tok,
                                       bsz, hidden_dim, vocab_size, rms_eps, nullptr));
        }, args.warmup, args.iters);

        std::vector<half> got_next(ref_next.size());
        std::vector<float> got_logits(ref_logits.size());
        std::vector<int32_t> got_tok((size_t)bsz);
        CUDA_CHECK(cudaMemcpy(got_next.data(), d_next, got_next.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        ErrStats en = compute_err_f16(got_next.data(), ref_next.data(), ref_next.size());
        ErrStats el = compute_err_f32(got_logits.data(), ref_logits.data(), ref_logits.size());
        bool tok_ok = (got_tok == ref_tok);
        bool pass = tok_ok && (en.max_abs < 1e-2f && en.rel_l2 < 5e-3f) &&
                    (el.max_abs < 5e-2f && el.rel_l2 < 5e-3f);

        char label[64];
        std::snprintf(label, sizeof(label), "ops_mtp_draft_step_b%d_d%d_v%d", bsz, hidden_dim, vocab_size);
        report_case(label, pass, std::max(en.max_abs, el.max_abs), std::max(en.rel_l2, el.rel_l2),
                    us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_hidden));
        CUDA_CHECK(cudaFree(d_emb));
        CUDA_CHECK(cudaFree(d_norm));
        CUDA_CHECK(cudaFree(d_proj));
        CUDA_CHECK(cudaFree(d_lm));
        CUDA_CHECK(cudaFree(d_next));
        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_tok));
    }
}

void run_ops_sampler_determinism_and_nan_poison(int& fails) {
    constexpr int kRuns = 10;
    bool ok = true;

    auto poison_f16 = [&](half* d_ptr, size_t n, bool verify_landed) -> bool {
        std::vector<uint16_t> h_nan(n, 0x7E00u);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        half probe;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(half), cudaMemcpyDeviceToHost));
        return std::isnan(f16_to_f32(probe));
    };
    auto poison_f32 = [&](float* d_ptr, size_t n, bool verify_landed) -> bool {
        uint32_t nan_bits = 0x7FC00000u;
        float nan_f = 0.0f;
        std::memcpy(&nan_f, &nan_bits, sizeof(nan_f));
        std::vector<float> h_nan(n, nan_f);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        float probe = 0.0f;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(float), cudaMemcpyDeviceToHost));
        return std::isnan(probe);
    };
    auto has_nan_or_inf_f16 = [&](const std::vector<half>& v) -> bool {
        for (half h : v) {
            float f = f16_to_f32(h);
            if (std::isnan(f) || std::isinf(f)) return true;
        }
        return false;
    };

    // 1. es_rmsnorm_f16: 10-run bit-exact determinism + NaN poison
    {
        const int32_t rows = 4, hidden_dim = 1024;
        const float eps = 1e-6f;
        Xorshift32 rng(0xDE7E10u);
        std::vector<half> h_x((size_t)rows * hidden_dim), h_w((size_t)hidden_dim);
        fill_rand_f16(h_x, rng, -0.8f, 0.8f);
        fill_rand_f16(h_w, rng, -0.4f, 0.4f);

        half *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

        std::vector<half> ref_out(h_x.size()), cur_out(h_x.size());
        for (int run = 0; run < kRuns; ++run) {
            if (!poison_f16(d_out, cur_out.size(), run == 0)) ok = false;
            ES_CHECK(es_rmsnorm_f16(d_x, d_w, nullptr, d_out, rows, hidden_dim, eps, 0, 1, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_out.data(), d_out, cur_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
            if (has_nan_or_inf_f16(cur_out)) ok = false;
            if (run == 0) {
                ref_out = cur_out;
            } else if (std::memcmp(cur_out.data(), ref_out.data(), cur_out.size() * sizeof(half)) != 0) {
                ok = false;
            }
        }
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_out));
    }

    // 2. es_rope_yarn_f16: 10-run bit-exact determinism + NaN poison
    {
        const int32_t rows = 4, num_q_heads = 8, num_kv_heads = 2, head_dim = 128, rotary_dim = 64;
        Xorshift32 rng(0xDE7E11u);
        std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
        std::vector<half> h_k((size_t)rows * num_kv_heads * head_dim);
        fill_rand_f16(h_q, rng, -0.8f, 0.8f);
        fill_rand_f16(h_k, rng, -0.8f, 0.8f);
        std::vector<int32_t> h_pos = {17, 330, 1024, 4097};

        half *d_q = nullptr, *d_k = nullptr;
        int32_t* d_pos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<half> ref_q(h_q.size()), ref_k(h_k.size()), cur_q(h_q.size()), cur_k(h_k.size());
        for (int run = 0; run < kRuns; ++run) {
            if (!poison_f16(d_q, h_q.size(), run == 0)) ok = false;
            if (!poison_f16(d_k, h_k.size(), run == 0)) ok = false;
            CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
            ES_CHECK(es_rope_yarn_f16(d_q, d_k, d_pos, rows, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                                      1000000.0f, 4.0f, 1.1386f, 32.0f, 1.0f, 32768, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_q.data(), d_q, cur_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_k.data(), d_k, cur_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
            if (has_nan_or_inf_f16(cur_q) || has_nan_or_inf_f16(cur_k)) ok = false;
            if (run == 0) {
                ref_q = cur_q; ref_k = cur_k;
            } else if (std::memcmp(cur_q.data(), ref_q.data(), cur_q.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_k.data(), ref_k.data(), cur_k.size() * sizeof(half)) != 0) {
                ok = false;
            }
        }
        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_pos));
    }

    // 3. es_sample_top_k_p (greedy): 10-run bit-exact determinism + NaN poison
    {
        const int32_t bsz = 4, vocab = 4096;
        Xorshift32 rng(0xDE7E12u);
        std::vector<float> h_logits((size_t)bsz * vocab);
        fill_rand_f32(h_logits, rng, -5.0f, 2.0f);
        for (int32_t b = 0; b < bsz; ++b) {
            h_logits[(size_t)b * vocab + (size_t)(123 + b * 777)] = 9.5f;
        }

        float *d_logits = nullptr, *d_lp = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lp, (size_t)bsz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));

        std::vector<int32_t> ref_tok((size_t)bsz), cur_tok((size_t)bsz);
        std::vector<float> ref_lp((size_t)bsz), cur_lp((size_t)bsz);
        std::vector<int32_t> h_bad_tok((size_t)bsz, -999999);
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tok, h_bad_tok.data(), h_bad_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            if (!poison_f32(d_lp, (size_t)bsz, run == 0)) ok = false;
            ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                       bsz, vocab, 0, 0.0f, 1, 1.0f, 1.0f, 0.0f, 0.0f, 12345ULL, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_tok.data(), d_tok, cur_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_lp.data(), d_lp, cur_lp.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int32_t b = 0; b < bsz; ++b) {
                if (cur_tok[b] < 0 || cur_tok[b] >= vocab) ok = false;
                if (std::isnan(cur_lp[b]) || std::isinf(cur_lp[b])) ok = false;
            }
            if (run == 0) {
                ref_tok = cur_tok; ref_lp = cur_lp;
            } else if (std::memcmp(cur_tok.data(), ref_tok.data(), cur_tok.size() * sizeof(int32_t)) != 0 ||
                       std::memcmp(cur_lp.data(), ref_lp.data(), cur_lp.size() * sizeof(float)) != 0) {
                ok = false;
            }
        }
        CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_lp)); CUDA_CHECK(cudaFree(d_tok));
    }

    report_case("ops_sampler_determinism_and_nan_poison", ok, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

void run_ops_uniprefill_compact_test(int& fails) {
    const int32_t rows = 100;  // 6 full blocks of 16 + 1 tail block of 4 (n_blocks = 7)
    const int32_t hidden_dim = 64;
    const int32_t hc_mult = 4;
    const int32_t row_stride = hc_mult * hidden_dim;
    const int32_t block_size = 16;
    const int32_t sink_blocks = 1;
    const int32_t tail_blocks = 1;
    const float keep_ratio = 0.6f;  // lroundf(7 * 0.6f) = 4 kept blocks -> 1 sink + 2 mid + 1 tail = 52 rows
    const int32_t n_blocks = (rows + block_size - 1) / block_size;

    Xorshift32 rng(0x091F11u);
    std::vector<float> h_streams((size_t)rows * row_stride);
    fill_rand_f32(h_streams, rng, -2.0f, 2.0f);
    std::vector<int32_t> h_pos((size_t)rows);
    for (int32_t r = 0; r < rows; ++r) h_pos[r] = 1000 + r;

    // Middle blocks are 1..5. Put NaN on block 3 to verify NaN -> -inf handling; top-2 mid should be {4, 2} -> sorted {2, 4}.
    uint32_t nan_bits = 0x7FC00000u;
    float nan_f = 0.0f;
    std::memcpy(&nan_f, &nan_bits, sizeof(nan_f));
    std::vector<float> h_scores = {0.1f, 1.5f, 4.2f, nan_f, 7.8f, 2.1f, 0.2f};

    // CPU reference
    const std::vector<int32_t> ref_blocks = {0, 2, 4, 6};
    const int32_t ref_kept_rows = (int32_t)(ref_blocks.size() - 1) * block_size + (rows - (n_blocks - 1) * block_size);
    std::vector<float> ref_streams((size_t)ref_kept_rows * row_stride);
    std::vector<int32_t> ref_pos((size_t)ref_kept_rows);
    for (size_t dst_b = 0; dst_b < ref_blocks.size(); ++dst_b) {
        int32_t src_b = ref_blocks[dst_b];
        int32_t src_base = src_b * block_size;
        int32_t dst_base = (int32_t)dst_b * block_size;
        int32_t len = std::min(block_size, std::min(rows - src_base, ref_kept_rows - dst_base));
        for (int32_t r = 0; r < len; ++r) {
            std::memcpy(ref_streams.data() + (size_t)(dst_base + r) * row_stride,
                        h_streams.data() + (size_t)(src_base + r) * row_stride,
                        (size_t)row_stride * sizeof(float));
            ref_pos[dst_base + r] = h_pos[src_base + r];
        }
    }

    float *d_scores = nullptr, *d_streams = nullptr;
    int32_t* d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    int32_t got_kept_rows = -1;
    ES_CHECK(es_uniprefill_select_and_compact_f32(
        d_scores, d_streams, d_pos, &got_kept_rows,
        rows, hidden_dim, hc_mult, block_size, sink_blocks, tail_blocks, keep_ratio, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_streams((size_t)ref_kept_rows * row_stride);
    std::vector<int32_t> got_pos((size_t)ref_kept_rows);
    CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_pos.data(), d_pos, got_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    ErrStats e = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
    bool pos_ok = (got_pos == ref_pos);
    bool bytes_ok = (std::memcmp(got_streams.data(), ref_streams.data(), ref_streams.size() * sizeof(float)) == 0);
    bool pass = (got_kept_rows == ref_kept_rows) && pos_ok && bytes_ok && (e.max_abs == 0.0f);
    report_case("ops_uniprefill_select_and_compact_f32", pass, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_streams));
    CUDA_CHECK(cudaFree(d_pos));
}

void run_ops_decode_graph_cross_phase(int& fails) {
    Xorshift32 rng(0x6BA943u);
    const int32_t dec_rows = 1, pre_rows = 256;
    const int32_t hidden_dim = 1024, inter_dim = 1024;
    const int32_t num_q_heads = 8, num_kv_heads = 2, head_dim = 128, rotary_dim = 64;
    const int32_t vocab = 4096;

    std::vector<half> h_x((size_t)pre_rows * hidden_dim);
    std::vector<half> h_w((size_t)hidden_dim);
    std::vector<half> h_q((size_t)pre_rows * num_q_heads * head_dim);
    std::vector<half> h_k((size_t)pre_rows * num_kv_heads * head_dim);
    std::vector<half> h_gate((size_t)pre_rows * inter_dim);
    std::vector<half> h_up((size_t)pre_rows * inter_dim);
    std::vector<float> h_logits((size_t)vocab);
    std::vector<int32_t> h_pos((size_t)pre_rows);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_w, rng, 0.5f, 1.5f);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_gate, rng, -0.5f, 0.5f);
    fill_rand_f16(h_up, rng, -0.5f, 0.5f);
    fill_rand_f32(h_logits, rng, -4.0f, 2.0f);
    h_logits[1337] = 10.0f;
    for (int i = 0; i < pre_rows; ++i) h_pos[i] = 100 + i;

    half *d_x = nullptr, *d_w = nullptr, *d_norm_dec = nullptr, *d_norm_pre = nullptr;
    half *d_q_src = nullptr, *d_k_src = nullptr, *d_q = nullptr, *d_k = nullptr;
    half *d_gate = nullptr, *d_up = nullptr, *d_swi_dec = nullptr, *d_swi_pre = nullptr;
    float *d_logits_src = nullptr, *d_logits = nullptr, *d_lp = nullptr;
    int32_t *d_pos = nullptr, *d_tok = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_dec, (size_t)dec_rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_pre, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_src, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_src, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_swi_dec, (size_t)dec_rows * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_swi_pre, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits_src, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lp, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_src, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_src, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits_src, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = true;

    const size_t dec_norm_bytes = (size_t)dec_rows * hidden_dim * sizeof(half);
    const size_t dec_q_bytes = (size_t)dec_rows * num_q_heads * head_dim * sizeof(half);
    const size_t dec_k_bytes = (size_t)dec_rows * num_kv_heads * head_dim * sizeof(half);
    const size_t dec_swi_bytes = (size_t)dec_rows * inter_dim * sizeof(half);

    auto run_decode_ops = [&](cudaStream_t s) -> bool {
        if (cudaMemcpyAsync(d_q, d_q_src, dec_q_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d_k, d_k_src, dec_k_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d_logits, d_logits_src, (size_t)vocab * sizeof(float), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (es_rmsnorm_f16(d_x, d_w, nullptr, d_norm_dec, dec_rows, hidden_dim, 1e-6f, 0, 1, (es_stream_t)s) != ES_OK) return false;
        if (es_rope_yarn_f16(d_q, d_k, d_pos, dec_rows, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                             1000000.0f, 4.0f, 1.1386f, 32.0f, 1.0f, 32768, (es_stream_t)s) != ES_OK) return false;
        if (es_swiglu_f16(d_gate, d_up, d_swi_dec, dec_rows, inter_dim, (es_stream_t)s) != ES_OK) return false;
        if (es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                              1, vocab, 0, 0.0f, 1, 1.0f, 1.0f, 0.0f, 0.0f, 42ULL, (es_stream_t)s) != ES_OK) return false;
        return true;
    };

    if (!run_decode_ops(stream) || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    std::vector<half> ref_norm(hidden_dim), got_norm(hidden_dim);
    std::vector<half> ref_q(num_q_heads * head_dim), got_q(num_q_heads * head_dim);
    std::vector<half> ref_swi(inter_dim), got_swi(inter_dim);
    int32_t ref_tok = -1, got_tok = -2;
    CUDA_CHECK(cudaMemcpy(ref_norm.data(), d_norm_dec, dec_norm_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_q.data(), d_q, dec_q_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_swi.data(), d_swi_dec, dec_swi_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&ref_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok && !run_decode_ops(stream)) ok = false;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) ok = false;
    if (ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;

    // Run larger prefill shapes between capture and replay
    if (ok) {
        if (es_rmsnorm_f16(d_x, d_w, nullptr, d_norm_pre, pre_rows, hidden_dim, 1e-6f, 0, 1, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaMemcpyAsync(d_q, d_q_src, h_q.size() * sizeof(half), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) ok = false;
        if (cudaMemcpyAsync(d_k, d_k_src, h_k.size() * sizeof(half), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) ok = false;
        if (es_rope_yarn_f16(d_q, d_k, d_pos, pre_rows, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                             1000000.0f, 4.0f, 1.1386f, 32.0f, 1.0f, 32768, (es_stream_t)stream) != ES_OK) ok = false;
        if (es_swiglu_f16(d_gate, d_up, d_swi_pre, pre_rows, inter_dim, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    }

    // Replay captured decode graph & verify memcmp == 0
    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_norm_dec, 0x7E, dec_norm_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_swi_dec, 0x7E, dec_swi_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_tok, 0xFF, sizeof(int32_t), stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(got_norm.data(), d_norm_dec, dec_norm_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, dec_q_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_swi.data(), d_swi_dec, dec_swi_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (std::memcmp(got_norm.data(), ref_norm.data(), dec_norm_bytes) != 0) ok = false;
        if (std::memcmp(got_q.data(), ref_q.data(), dec_q_bytes) != 0) ok = false;
        if (std::memcmp(got_swi.data(), ref_swi.data(), dec_swi_bytes) != 0) ok = false;
        if (got_tok != ref_tok || got_tok != 1337) ok = false;
    }

    report_case("ops_decode_graph_cross_phase", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_norm_dec)); CUDA_CHECK(cudaFree(d_norm_pre));
    CUDA_CHECK(cudaFree(d_q_src)); CUDA_CHECK(cudaFree(d_k_src)); CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_gate)); CUDA_CHECK(cudaFree(d_up)); CUDA_CHECK(cudaFree(d_swi_dec)); CUDA_CHECK(cudaFree(d_swi_pre));
    CUDA_CHECK(cudaFree(d_logits_src)); CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_lp));
    CUDA_CHECK(cudaFree(d_pos)); CUDA_CHECK(cudaFree(d_tok));
}

void run_sample_topp_hist_det10(int& fails) {
    constexpr int kRuns = 10;
    const int32_t bsz = 4, vocab = 32768;
    Xorshift32 rng(0x5A0709u);
    std::vector<float> h_logits((size_t)bsz * vocab);
    fill_rand_f32(h_logits, rng, -3.0f, 3.0f);

    float *d_logits = nullptr, *d_lp = nullptr;
    int32_t* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lp, (size_t)bsz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));

    bool ok = true;
    std::vector<int32_t> ref_tok((size_t)bsz), cur_tok((size_t)bsz);
    std::vector<float> ref_lp((size_t)bsz), cur_lp((size_t)bsz);
    for (int run = 0; run < kRuns; ++run) {
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_tok, 0xFF, (size_t)bsz * sizeof(int32_t)));
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                   bsz, vocab, 0, 0.8f, 0, 0.9f, 1.0f, 0.0f, 0.0f, 987654321ULL, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_tok.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_lp.data(), d_lp, (size_t)bsz * sizeof(float), cudaMemcpyDeviceToHost));
        if (run == 0) {
            ref_tok = cur_tok;
            ref_lp = cur_lp;
        } else if (std::memcmp(cur_tok.data(), ref_tok.data(), (size_t)bsz * sizeof(int32_t)) != 0 ||
                   std::memcmp(cur_lp.data(), ref_lp.data(), (size_t)bsz * sizeof(float)) != 0) {
            ok = false;
        }
    }
    report_case("ops_sample_topp_hist_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_lp));
    CUDA_CHECK(cudaFree(d_tok));
}

void run_eg2_dequant_exl3_had_tests(const TestArgs& args, int& fails) {
    const int32_t k_dim = 256, n_dim = 256;
    const int32_t bpws[3] = {3, 4, 5};
    Xorshift32 rng(0xE62E31u);

    for (int bi = 0; bi < 3; ++bi) {
        const int32_t bpw = bpws[bi];
        const size_t trellis_u32 = (size_t)(k_dim / 16) * (size_t)(n_dim / 16) * (size_t)(8 * bpw);
        std::vector<uint32_t> h_trellis(trellis_u32);
        exl3_ref::fill_rand_trellis(h_trellis, rng);
        std::vector<half> h_suh((size_t)k_dim), h_svh((size_t)n_dim);
        fill_rand_f16(h_suh, rng, -1.5f, 1.5f);
        fill_rand_f16(h_svh, rng, -1.5f, 1.5f);

        // Independent CPU reference: Q = dequant_exl3_cb0, FWHT-128 on N, FWHT-128 on K, scale suh[k]*svh[n], transpose to [n_dim, k_dim]
        std::vector<float> q_kn;
        exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, q_kn);
        for (int k = 0; k < k_dim; ++k) {
            exl3_ref::fwht128_f32(q_kn.data() + (size_t)k * n_dim, n_dim);
        }
        std::vector<float> col((size_t)k_dim);
        std::vector<float> ref_nk((size_t)n_dim * k_dim);
        for (int n = 0; n < n_dim; ++n) {
            for (int k = 0; k < k_dim; ++k) col[(size_t)k] = q_kn[(size_t)k * n_dim + n];
            exl3_ref::fwht128_f32(col.data(), k_dim);
            const float sv = f16_to_f32(h_svh[(size_t)n]);
            for (int k = 0; k < k_dim; ++k) {
                ref_nk[(size_t)n * k_dim + k] = col[(size_t)k] * sv * f16_to_f32(h_suh[(size_t)k]);
            }
        }

        uint32_t* d_trellis = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_trellis, trellis_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, (size_t)n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, ref_nk.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out, 0x7F, ref_nk.size() * sizeof(float)));

        int rc = es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, bpw, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_nk(ref_nk.size());
        CUDA_CHECK(cudaMemcpy(got_nk.data(), d_out, ref_nk.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats es = compute_err_f32(got_nk.data(), ref_nk.data(), ref_nk.size());

        CudaTimer timer;
        float us = 0.0f;
        if (args.bench) {
            us = timer.measure_us([&]() {
                (void)es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, bpw, 0, nullptr);
            }, args.warmup, args.iters);
        }
        char name[64];
        std::snprintf(name, sizeof(name), "eg2_dequant_exl3_had_f32_bpw%d", bpw);
        bool ok = (rc == 0) && (es.max_abs < 1e-4f) && (es.rel_l2 < 1e-4f);
        report_case(name, ok, es.max_abs, es.rel_l2, us, 0.0, 0.0, fails);

        // Invalid-arg guards on first iteration
        if (bi == 0) {
            bool guard_ok = (es_eg2_dequant_exl3_had_f32(nullptr, d_suh, d_svh, d_out, k_dim, n_dim, 4, 0, nullptr) != 0) &&
                            (es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, 192, n_dim, 4, 0, nullptr) != 0) &&
                            (es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, 7, 0, nullptr) != 0) &&
                            (es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, 4, 9, nullptr) != 0);
            report_case("eg2_dequant_exl3_had_invalid_args", guard_ok, guard_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
        }
        CUDA_CHECK(cudaFree(d_trellis));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_svh));
        CUDA_CHECK(cudaFree(d_out));
    }
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_ops_eg2_common (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_common_cast_tests(args, fails);
    run_common_host_mapped_test(args, fails);
    run_common_l2_persist_test(fails);

    const float eg2_embed_us = run_eg2_tests(args, fails);
    const float norm_rope_us = run_ops_norm_rope_tests(args, fails);
    const SamplerBenchResult samp = run_ops_sampler_tests(args, fails);
    run_ops_mtp_draft_tests(args, fails);
    run_ops_sampler_determinism_and_nan_poison(fails);
    run_ops_uniprefill_compact_test(fails);
    run_ops_decode_graph_cross_phase(fails);
    run_sample_topp_hist_det10(fails);
    run_eg2_dequant_exl3_had_tests(args, fails);

    if (args.bench) {
        std::printf("BENCH norm_rope_us %.3f\n", norm_rope_us);
        std::printf("BENCH sample_top_k_p_us %.3f\n", samp.sample_top_k_p_us);
        std::printf("BENCH sampler_topk_speedup %.3f\n", samp.sampler_topk_speedup);
        std::printf("BENCH eg2_embed_us %.3f\n", eg2_embed_us);
    }

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
