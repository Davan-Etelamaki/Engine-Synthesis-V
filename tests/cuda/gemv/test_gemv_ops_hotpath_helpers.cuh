#pragma once
// NaN poison and buffer fixture helpers for GEMV hotpath CUDA proofs.
void poison_f16(half* d_ptr, size_t n) {
    std::vector<uint16_t> h(n, kNanF16Bits);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

void poison_f32(float* d_ptr, size_t n) {
    std::vector<uint32_t> h(n, kNanF32Bits);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

bool has_nan_or_inf_f16(const std::vector<half>& v) {
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

bool has_nan_or_inf_f32(const std::vector<float>& v) {
    for (float f : v) {
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float decode_e2m1_nib_cpu(uint8_t nib) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

void test_gemv_dense_dual(const TestArgs& args, int& fails) {
    const int32_t row_cases[2] = {4, 16};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = row_cases[ci];
        const int32_t k = 256;
        const int32_t n_a = 64;
        const int32_t n_b = 48;

        Xorshift32 rng(0x6E3701u + (uint32_t)ci);
        std::vector<half> h_x((size_t)rows * k);
        std::vector<half> h_wa((size_t)n_a * k);
        std::vector<half> h_wb((size_t)n_b * k);
        fill_rand_f16(h_x, rng, -0.5f, 0.5f);
        fill_rand_f16(h_wa, rng, -0.4f, 0.4f);
        fill_rand_f16(h_wb, rng, -0.4f, 0.4f);

        std::vector<float> ref_a((size_t)rows * n_a);
        std::vector<float> ref_b((size_t)rows * n_b);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t n = 0; n < n_a; ++n) {
                double acc = 0.0;
                for (int32_t j = 0; j < k; ++j) {
                    acc += (double)f16_to_f32(h_x[(size_t)r * k + j]) *
                           (double)f16_to_f32(h_wa[(size_t)n * k + j]);
                }
                ref_a[(size_t)r * n_a + n] = (float)acc;
            }
            for (int32_t n = 0; n < n_b; ++n) {
                double acc = 0.0;
                for (int32_t j = 0; j < k; ++j) {
                    acc += (double)f16_to_f32(h_x[(size_t)r * k + j]) *
                           (double)f16_to_f32(h_wb[(size_t)n * k + j]);
                }
                ref_b[(size_t)r * n_b + n] = (float)acc;
            }
        }

        half *d_x = nullptr, *d_wa = nullptr, *d_wb = nullptr, *d_ya = nullptr, *d_yb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_wa, h_wa.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_wb, h_wb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, ref_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, ref_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_ya, ref_a.size());
        poison_f16(d_yb, ref_b.size());

        ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_a(ref_a.size()), got_b(ref_b.size());
        CUDA_CHECK(cudaMemcpy(got_a.data(), d_ya, got_a.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_b.data(), d_yb, got_b.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats ea = compute_err_f16(got_a.data(), ref_a.data(), ref_a.size());
        ErrStats eb = compute_err_f16(got_b.data(), ref_b.data(), ref_b.size());
        float max_err = std::max(ea.max_abs, eb.max_abs);
        float rel_l2 = std::max(ea.rel_l2, eb.rel_l2);
        bool pass = !has_nan_or_inf_f16(got_a) && !has_nan_or_inf_f16(got_b) &&
                    (max_err < 5e-3f) && (rel_l2 < 2e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "gemv_dense_dual_r%d", rows);
        report_case(label, pass, max_err, rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_wa));
        CUDA_CHECK(cudaFree(d_wb));
        CUDA_CHECK(cudaFree(d_ya));
        CUDA_CHECK(cudaFree(d_yb));
    }
}

void test_gemv_nvfp4(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t k_dim = 256;
    const int32_t n_dim = 64;
    const float global_scale = 0.75f;
    const int32_t half_k = (k_dim + 1) / 2;
    const int32_t sc_k = (k_dim + 15) / 16;

    Xorshift32 rng(0x6E3703u);
    std::vector<half> h_x((size_t)rows * k_dim);
    std::vector<uint8_t> h_w((size_t)n_dim * half_k);
    std::vector<__nv_fp8_e4m3> h_sc((size_t)n_dim * sc_k);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    for (uint8_t& b : h_w) b = (uint8_t)(rng.next_u32() & 0xFFu);
    for (__nv_fp8_e4m3& s : h_sc) s = __nv_fp8_e4m3(rng.next_f32(0.05f, 0.5f));

    std::vector<float> h_ref((size_t)rows * n_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t col = 0; col < n_dim; ++col) {
            double acc = 0.0;
            for (int32_t blk = 0; blk < sc_k; ++blk) {
                __nv_fp8_e4m3 sf = h_sc[(size_t)col * sc_k + blk];
                sf.__x &= 0x7Fu;
                double sc = (double)(float)sf;
                double blk_sum = 0.0;
                for (int32_t p = 0; p < 8; ++p) {
                    int32_t k0 = blk * 16 + p * 2;
                    uint8_t bv = h_w[(size_t)col * half_k + blk * 8 + p];
                    double w0 = (double)decode_e2m1_nib_cpu(bv & 0x0Fu);
                    double w1 = (double)decode_e2m1_nib_cpu((bv >> 4) & 0x0Fu);
                    blk_sum += (double)f16_to_f32(h_x[(size_t)r * k_dim + k0]) * w0 +
                               (double)f16_to_f32(h_x[(size_t)r * k_dim + k0 + 1]) * w1;
                }
                acc += blk_sum * sc;
            }
            h_ref[(size_t)r * n_dim + col] = (float)(acc * (double)global_scale);
        }
    }

    half *d_x = nullptr, *d_y = nullptr;
    uint8_t* d_w = nullptr;
    __nv_fp8_e4m3* d_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMalloc(&d_y, h_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));
    poison_f16(d_y, h_ref.size());

    ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_y, rows, k_dim, n_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_got(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), h_ref.size());
    bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 2e-2f) && (e.rel_l2 < 2e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_y, rows, k_dim, n_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("gemv_nvfp4", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_y));
}
#include "es_kernels/gemv.h"
