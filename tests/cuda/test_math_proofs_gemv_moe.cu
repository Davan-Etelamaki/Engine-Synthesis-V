// First-Principles Mathematical Proof Tests for GEMV, EXL3 Hadamard Quantization & MoE.
// Proves algebraic/mathematical theorems directly on GPU kernels without duplicating kernel code.
// Portable across sm_120, sm_89, and sm_87; supports --quick and --bench.

#include "exl3_ref.cuh"
#include "test_common.cuh"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace {

inline bool has_nan_or_inf_f16(const std::vector<half>& v) {
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline bool has_nan_or_inf_f32(const std::vector<float>& v) {
    for (float f : v) {
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline void poison_f16(half* d_ptr, size_t n) {
    std::vector<uint16_t> h(n, 0x7E00u);  // quiet NaN in FP16
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

inline void fill_dyadic_f16(std::vector<half>& v, Xorshift32& rng, int32_t max_steps = 32) {
    // Exact multiples of 1/64 in [-max_steps/64, +max_steps/64] so exact dyadic
    // linear combinations (e.g. 1.5*x - 0.5*y) suffer zero FP16 input rounding error.
    for (half& h : v) {
        int32_t s = (int32_t)(rng.next_u32() % (uint32_t)(2 * max_steps + 1)) - max_steps;
        h = f32_to_f16((float)s * (1.0f / 64.0f));
    }
}

inline void make_pm1_signs(std::vector<half>& v, int32_t n, Xorshift32& rng, float scale = 1.0f) {
    v.resize((size_t)n);
    for (int32_t i = 0; i < n; ++i) {
        v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
    }
}

inline int get_sm_major() {
    int dev = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    return major;
}

inline ErrStats compare_f16_vecs(const std::vector<half>& a, const std::vector<half>& b) {
    std::vector<float> bf(b.size());
    for (size_t i = 0; i < b.size(); ++i) bf[i] = f16_to_f32(b[i]);
    return compute_err_f16(a.data(), bf.data(), a.size());
}

inline double frobenius_norm_f16(const std::vector<half>& v) {
    double s = 0.0;
    for (half h : v) {
        double f = (double)f16_to_f32(h);
        s += f * f;
    }
    return std::sqrt(s);
}

inline float max_abs_f16(const std::vector<half>& v) {
    float mx = 0.0f;
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return 1e30f;
        mx = std::max(mx, std::fabs(f));
    }
    return mx;
}

// ============================================================================
// 1. FWHT-128 & EXL3 Hadamard Orthonormality / Parseval / Involution
// ============================================================================

void proof_fwht128_parseval_and_involution(int& fails) {
    const int32_t dim = 1024;  // 8 blocks of 128
    Xorshift32 rng(0x128A001u);

    std::vector<float> x((size_t)dim), y((size_t)dim);
    fill_rand_f32(x, rng, -2.0f, 2.0f);
    fill_rand_f32(y, rng, -2.0f, 2.0f);

    std::vector<float> hx = x;
    std::vector<float> hy = y;
    exl3_ref::fwht128_f32(hx.data(), dim);
    exl3_ref::fwht128_f32(hy.data(), dim);

    // Theorem 1a: Parseval energy conservation ||H x||_2 == ||x||_2 and <Hx, Hy> == <x, y>.
    double nx = 0.0, nhx = 0.0, dot_xy = 0.0, dot_hxhy = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        nx += (double)x[i] * (double)x[i];
        nhx += (double)hx[i] * (double)hx[i];
        dot_xy += (double)x[i] * (double)y[i];
        dot_hxhy += (double)hx[i] * (double)hy[i];
    }
    double norm_x = std::sqrt(nx);
    double norm_hx = std::sqrt(nhx);
    double parseval_rel = std::fabs(norm_hx - norm_x) / (norm_x + 1e-12);
    double inner_rel = std::fabs(dot_hxhy - dot_xy) / (norm_x * std::sqrt(std::max(1e-12, nhx)) + 1e-12);

    // Theorem 1b: Involution H^2 = I, (H S_u)(S_u H) = I, and (S_u H)^2 = I for S_u = -I.
    std::vector<float> h2x = hx;
    exl3_ref::fwht128_f32(h2x.data(), dim);
    ErrStats e_h2 = compute_err_f32(h2x.data(), x.data(), (size_t)dim);

    // Random +/-1 signs S_u: (H S_u)(S_u H) x = x
    std::vector<float> su((size_t)dim);
    for (int32_t i = 0; i < dim; ++i) su[i] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
    std::vector<float> su_hx((size_t)dim);
    for (int32_t i = 0; i < dim; ++i) su_hx[i] = su[i] * hx[i];
    std::vector<float> inv_su_hx((size_t)dim);
    for (int32_t i = 0; i < dim; ++i) inv_su_hx[i] = su[i] * su_hx[i];
    exl3_ref::fwht128_f32(inv_su_hx.data(), dim);
    ErrStats e_orth = compute_err_f32(inv_su_hx.data(), x.data(), (size_t)dim);

    // Uniform sign S_u = -I: (S_u H)^2 x = x
    std::vector<float> shx((size_t)dim);
    for (int32_t i = 0; i < dim; ++i) shx[i] = -hx[i];
    exl3_ref::fwht128_f32(shx.data(), dim);
    for (int32_t i = 0; i < dim; ++i) shx[i] = -shx[i];
    ErrStats e_sh2 = compute_err_f32(shx.data(), x.data(), (size_t)dim);

    float max_err = std::max(std::max((float)parseval_rel, (float)inner_rel),
                             std::max(e_h2.max_abs, std::max(e_orth.max_abs, e_sh2.max_abs)));
    float rel_l2 = std::max(e_h2.rel_l2, std::max(e_orth.rel_l2, e_sh2.rel_l2));
    bool pass = (parseval_rel < 1e-5) && (inner_rel < 1e-5) &&
                (e_h2.max_abs < 1e-5f) && (e_orth.max_abs < 1e-5f) && (e_sh2.max_abs < 1e-5f);
    report_case("had_fwht128_parseval_and_involution", pass, max_err, rel_l2, 0.0f, 0.0, 0.0, fails);
}

void proof_exl3_gpu_had_parseval_and_involution(const TestArgs& args, int& fails) {
    // Use exact FP16/trellis path for algebraic Hadamard theorem verification.
    const int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    es_set_prefill_nvfp4_enabled(0);

    const int32_t k_dim = 128;
    const int32_t n_dim = 128;
    const int32_t bpw = 4;
    const size_t tr_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);

    Xorshift32 rng(0x128B002u);
    std::vector<uint32_t> h_tr(tr_u32);
    exl3_ref::fill_rand_trellis(h_tr, rng);

    std::vector<half> h_suh1, h_svh1, h_suh2, h_svh2, h_neg_one((size_t)k_dim, f32_to_f16(-1.0f));
    make_pm1_signs(h_suh1, k_dim, rng, 1.0f);
    make_pm1_signs(h_svh1, n_dim, rng, 1.0f);
    make_pm1_signs(h_suh2, k_dim, rng, 1.0f);
    make_pm1_signs(h_svh2, n_dim, rng, 1.0f);

    // X = I_128 (rows = 128)
    std::vector<half> h_eye((size_t)k_dim * k_dim, f32_to_f16(0.0f));
    for (int32_t i = 0; i < k_dim; ++i) h_eye[(size_t)i * k_dim + i] = f32_to_f16(1.0f);

    // X_inv = H_128 * diag(suh1): each row i is (H_128)_i * suh1 so (X_inv * suh1) * H_128 = H_128^2 = I_128.
    std::vector<half> h_x_inv((size_t)k_dim * k_dim);
    // X_neg_h = -H_128: with suh = -I_128, ((-H_128) * (-I)) * H_128 = H_128^2 = I_128.
    std::vector<half> h_x_neg_h((size_t)k_dim * k_dim);
    for (int32_t i = 0; i < k_dim; ++i) {
        std::vector<float> row((size_t)k_dim, 0.0f);
        row[i] = 1.0f;
        exl3_ref::fwht128_f32(row.data(), k_dim);
        for (int32_t j = 0; j < k_dim; ++j) {
            h_x_inv[(size_t)i * k_dim + j] = f32_to_f16(row[j] * f16_to_f32(h_suh1[j]));
            h_x_neg_h[(size_t)i * k_dim + j] = f32_to_f16(-row[j]);
        }
    }

    uint32_t* d_tr = nullptr;
    half *d_suh1 = nullptr, *d_svh1 = nullptr, *d_suh2 = nullptr, *d_svh2 = nullptr, *d_neg_one = nullptr;
    half *d_eye = nullptr, *d_x_inv = nullptr, *d_x_neg_h = nullptr, *d_work = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tr, tr_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_suh1, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh1, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh2, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh2, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_neg_one, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_eye, h_eye.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_x_inv, h_x_inv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_x_neg_h, h_x_neg_h.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, (size_t)k_dim * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)k_dim * n_dim * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), tr_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh1, h_suh1.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh1, h_svh1.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh2, h_suh2.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh2, h_svh2.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_neg_one, h_neg_one.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eye, h_eye.data(), h_eye.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x_inv, h_x_inv.data(), h_x_inv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x_neg_h, h_x_neg_h.data(), h_x_neg_h.size() * sizeof(half), cudaMemcpyHostToDevice));

    std::vector<half> y_raw((size_t)k_dim * n_dim);
    std::vector<half> y_had1((size_t)k_dim * n_dim);
    std::vector<half> y_had2((size_t)k_dim * n_dim);
    std::vector<half> y_inv((size_t)k_dim * n_dim);
    std::vector<half> y_sh2((size_t)k_dim * n_dim);

    // 1. Raw trellis matrix W_gpu = I_128 @ W_trellis (no Hadamard).
    poison_f16(d_y, y_raw.size());
    ES_CHECK(es_gemv_exl3_had(d_eye, d_tr, nullptr, nullptr, d_work, d_y, k_dim, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaMemcpy(y_raw.data(), d_y, y_raw.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // 2. Hadamard-conjugated matrices M1 = S_u1 H W H S_v1, M2 = S_u2 H W H S_v2.
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_had(d_eye, d_tr, d_suh1, d_svh1, d_work, d_y, k_dim, k_dim, n_dim, bpw, 0, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(y_had1.data(), d_y, y_had1.size() * sizeof(half), cudaMemcpyDeviceToHost));

    poison_f16(d_y, y_had2.size());
    ES_CHECK(es_gemv_exl3_had(d_eye, d_tr, d_suh2, d_svh2, d_work, d_y, k_dim, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaMemcpy(y_had2.data(), d_y, y_had2.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Parseval Frobenius invariance: ||M1||_F == ||M2||_F == ||W_gpu||_F.
    double f_raw = frobenius_norm_f16(y_raw);
    double f_had1 = frobenius_norm_f16(y_had1);
    double f_had2 = frobenius_norm_f16(y_had2);
    double rel_f1 = std::fabs(f_had1 - f_raw) / (f_raw + 1e-12);
    double rel_f2 = std::fabs(f_had2 - f_raw) / (f_raw + 1e-12);
    double max_parseval_rel = std::max(rel_f1, rel_f2);
    bool pass_parseval = !has_nan_or_inf_f16(y_raw) && !has_nan_or_inf_f16(y_had1) &&
                         !has_nan_or_inf_f16(y_had2) && (f_raw > 1.0) && (max_parseval_rel < 5e-3);
    report_case("had_exl3_gpu_parseval_frobenius_bpw4", pass_parseval,
                (float)max_parseval_rel, (float)rel_f2, us, 0.0, 0.0, fails);

    // 3. GPU Involution proofs:
    //    (a) (H_128 S_u1)(S_u1 H_128) W == W_gpu
    poison_f16(d_y, y_inv.size());
    ES_CHECK(es_gemv_exl3_had(d_x_inv, d_tr, d_suh1, nullptr, d_work, d_y, k_dim, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaMemcpy(y_inv.data(), d_y, y_inv.size() * sizeof(half), cudaMemcpyDeviceToHost));

    //    (b) ((-I) H_128)^2 W == W_gpu
    poison_f16(d_y, y_sh2.size());
    ES_CHECK(es_gemv_exl3_had(d_x_neg_h, d_tr, d_neg_one, nullptr, d_work, d_y, k_dim, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaMemcpy(y_sh2.data(), d_y, y_sh2.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats e_inv = compare_f16_vecs(y_inv, y_raw);
    ErrStats e_sh2 = compare_f16_vecs(y_sh2, y_raw);
    float inv_max = std::max(e_inv.max_abs, e_sh2.max_abs);
    float inv_rel = std::max(e_inv.rel_l2, e_sh2.rel_l2);
    bool pass_inv = !has_nan_or_inf_f16(y_inv) && !has_nan_or_inf_f16(y_sh2) &&
                    (inv_max < 2e-2f) && (inv_rel < 5e-3f);
    report_case("had_exl3_gpu_involution_bpw4", pass_inv, inv_max, inv_rel, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_suh1));
    CUDA_CHECK(cudaFree(d_svh1));
    CUDA_CHECK(cudaFree(d_suh2));
    CUDA_CHECK(cudaFree(d_svh2));
    CUDA_CHECK(cudaFree(d_neg_one));
    CUDA_CHECK(cudaFree(d_eye));
    CUDA_CHECK(cudaFree(d_x_inv));
    CUDA_CHECK(cudaFree(d_x_neg_h));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_y));

    es_set_prefill_nvfp4_enabled(prev_nvfp4);
}

// ============================================================================
// 2. GEMV Linearity, Superposition, Zero-Input & Basis-Impulse Recovery
// ============================================================================

void proof_gemv_dense_laws(const TestArgs& args, int& fails) {
    const int32_t k_dim = 256;
    const int32_t n_dim = 192;
    const float alpha = 1.5f;
    const float beta = -0.5f;
    Xorshift32 rng(0x2D001u);

    std::vector<half> h_w((size_t)n_dim * k_dim);
    fill_dyadic_f16(h_w, rng, 24);

    half* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    const int32_t row_cases[2] = {1, 16};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = row_cases[ci];
        std::vector<half> h_zero((size_t)rows * k_dim, f32_to_f16(0.0f));
        std::vector<half> h_x((size_t)rows * k_dim), h_y((size_t)rows * k_dim), h_comb((size_t)rows * k_dim);
        fill_dyadic_f16(h_x, rng, 24);
        fill_dyadic_f16(h_y, rng, 24);
        for (size_t i = 0; i < h_comb.size(); ++i) {
            h_comb[i] = f32_to_f16(alpha * f16_to_f32(h_x[i]) + beta * f16_to_f32(h_y[i]));
        }

        half *d_x = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * n_dim * sizeof(half)));

        std::vector<half> f_zero((size_t)rows * n_dim), fx((size_t)rows * n_dim),
            fy((size_t)rows * n_dim), f_comb((size_t)rows * n_dim);

        // f(0) == 0
        CUDA_CHECK(cudaMemcpy(d_x, h_zero.data(), h_zero.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, f_zero.size());
        ES_CHECK(es_gemv_dense(d_x, d_w, d_out, rows, k_dim, n_dim, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(f_zero.data(), d_out, f_zero.size() * sizeof(half), cudaMemcpyDeviceToHost));
        float zero_err = max_abs_f16(f_zero);

        // f(x), f(y), f(alpha x + beta y)
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_dense(d_x, d_w, d_out, rows, k_dim, n_dim, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(fx.data(), d_out, fx.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_y.data(), h_y.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_dense(d_x, d_w, d_out, rows, k_dim, n_dim, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(fy.data(), d_out, fy.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_comb.data(), h_comb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_dense(d_x, d_w, d_out, rows, k_dim, n_dim, 0, nullptr));
        }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(f_comb.data(), d_out, f_comb.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> lin_ref(f_comb.size());
        for (size_t i = 0; i < lin_ref.size(); ++i) {
            lin_ref[i] = alpha * f16_to_f32(fx[i]) + beta * f16_to_f32(fy[i]);
        }
        ErrStats e = compute_err_f16(f_comb.data(), lin_ref.data(), lin_ref.size());
        bool pass = (zero_err == 0.0f) && !has_nan_or_inf_f16(f_comb) &&
                    (e.max_abs < 2e-2f) && (e.rel_l2 < 5e-3f);

        char label[64];
        std::snprintf(label, sizeof(label), "gemv_dense_zero_linearity_r%d", rows);
        report_case(label, pass, std::max(zero_err, e.max_abs), e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out));
    }

    // Basis-impulse recovery: e_i @ W^T recovers exact i-th row of W^T (= column i of W).
    {
        std::vector<half> h_eye((size_t)k_dim * k_dim, f32_to_f16(0.0f));
        for (int32_t i = 0; i < k_dim; ++i) h_eye[(size_t)i * k_dim + i] = f32_to_f16(1.0f);

        half *d_eye = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_eye, h_eye.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)k_dim * n_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_eye, h_eye.data(), h_eye.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, (size_t)k_dim * n_dim);

        ES_CHECK(es_gemv_dense(d_eye, d_w, d_out, k_dim, k_dim, n_dim, 0, nullptr));
        std::vector<half> got_wt((size_t)k_dim * n_dim);
        CUDA_CHECK(cudaMemcpy(got_wt.data(), d_out, got_wt.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_wt((size_t)k_dim * n_dim);
        for (int32_t i = 0; i < k_dim; ++i) {
            for (int32_t j = 0; j < n_dim; ++j) {
                ref_wt[(size_t)i * n_dim + j] = f16_to_f32(h_w[(size_t)j * k_dim + i]);
            }
        }
        ErrStats e_batch = compute_err_f16(got_wt.data(), ref_wt.data(), ref_wt.size());

        // Single-row impulse probe e_17 (rows = 1)
        const int32_t probe = 17;
        std::vector<half> h_e1((size_t)k_dim, f32_to_f16(0.0f));
        h_e1[probe] = f32_to_f16(1.0f);
        half *d_e1 = nullptr, *d_o1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_e1, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_o1, (size_t)n_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_e1, h_e1.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_o1, (size_t)n_dim);
        ES_CHECK(es_gemv_dense(d_e1, d_w, d_o1, 1, k_dim, n_dim, 0, nullptr));
        std::vector<half> got_1((size_t)n_dim);
        CUDA_CHECK(cudaMemcpy(got_1.data(), d_o1, (size_t)n_dim * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e_single = compute_err_f16(got_1.data(), ref_wt.data() + (size_t)probe * n_dim, (size_t)n_dim);

        float mx = std::max(e_batch.max_abs, e_single.max_abs);
        float rl = std::max(e_batch.rel_l2, e_single.rel_l2);
        bool pass = (mx == 0.0f) && (rl == 0.0f);
        report_case("gemv_dense_basis_impulse_recovery", pass, mx, rl, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_eye));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_e1));
        CUDA_CHECK(cudaFree(d_o1));
    }

    CUDA_CHECK(cudaFree(d_w));
}

void proof_gemv_dense_dual_laws(const TestArgs& args, int& fails) {
    const int32_t k_dim = 256;
    const int32_t n_a = 64;
    const int32_t n_b = 96;
    const float alpha = 1.5f;
    const float beta = -0.5f;
    Xorshift32 rng(0x2D002u);

    std::vector<half> h_wa((size_t)n_a * k_dim), h_wb((size_t)n_b * k_dim);
    fill_dyadic_f16(h_wa, rng, 24);
    fill_dyadic_f16(h_wb, rng, 24);

    half *d_wa = nullptr, *d_wb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wa, h_wa.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wb, h_wb.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f, worst_rel = 0.0f, us_out = 0.0f;
    bool all_ok = true;

    const int32_t row_cases[2] = {1, 16};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = row_cases[ci];
        std::vector<half> h_zero((size_t)rows * k_dim, f32_to_f16(0.0f));
        std::vector<half> h_x((size_t)rows * k_dim), h_y((size_t)rows * k_dim), h_comb((size_t)rows * k_dim);
        fill_dyadic_f16(h_x, rng, 24);
        fill_dyadic_f16(h_y, rng, 24);
        for (size_t i = 0; i < h_comb.size(); ++i) {
            h_comb[i] = f32_to_f16(alpha * f16_to_f32(h_x[i]) + beta * f16_to_f32(h_y[i]));
        }

        half *d_x = nullptr, *d_ya = nullptr, *d_yb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * n_b * sizeof(half)));

        std::vector<half> za((size_t)rows * n_a), zb((size_t)rows * n_b);
        std::vector<half> xa((size_t)rows * n_a), xb((size_t)rows * n_b);
        std::vector<half> ya((size_t)rows * n_a), yb((size_t)rows * n_b);
        std::vector<half> ca((size_t)rows * n_a), cb((size_t)rows * n_b);

        // Zero-input
        CUDA_CHECK(cudaMemcpy(d_x, h_zero.data(), h_zero.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_ya, za.size());
        poison_f16(d_yb, zb.size());
        ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k_dim, nullptr));
        CUDA_CHECK(cudaMemcpy(za.data(), d_ya, za.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(zb.data(), d_yb, zb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        float zerr = std::max(max_abs_f16(za), max_abs_f16(zb));

        // Superposition
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k_dim, nullptr));
        CUDA_CHECK(cudaMemcpy(xa.data(), d_ya, xa.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(xb.data(), d_yb, xb.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_y.data(), h_y.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k_dim, nullptr));
        CUDA_CHECK(cudaMemcpy(ya.data(), d_ya, ya.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(yb.data(), d_yb, yb.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_comb.data(), h_comb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k_dim, nullptr));
        }, args.warmup, args.iters);
        if (ci == 0) us_out = us;
        CUDA_CHECK(cudaMemcpy(ca.data(), d_ya, ca.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cb.data(), d_yb, cb.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_a(ca.size()), ref_b(cb.size());
        for (size_t i = 0; i < ref_a.size(); ++i) ref_a[i] = alpha * f16_to_f32(xa[i]) + beta * f16_to_f32(ya[i]);
        for (size_t i = 0; i < ref_b.size(); ++i) ref_b[i] = alpha * f16_to_f32(xb[i]) + beta * f16_to_f32(yb[i]);
        ErrStats ea = compute_err_f16(ca.data(), ref_a.data(), ref_a.size());
        ErrStats eb = compute_err_f16(cb.data(), ref_b.data(), ref_b.size());

        worst_abs = std::max(worst_abs, std::max(zerr, std::max(ea.max_abs, eb.max_abs)));
        worst_rel = std::max(worst_rel, std::max(ea.rel_l2, eb.rel_l2));
        if (!(zerr == 0.0f && ea.max_abs < 2e-2f && eb.max_abs < 2e-2f &&
              ea.rel_l2 < 5e-3f && eb.rel_l2 < 5e-3f)) {
            all_ok = false;
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_ya));
        CUDA_CHECK(cudaFree(d_yb));
    }

    report_case("gemv_dense_dual_zero_linearity_r1_r16", all_ok, worst_abs, worst_rel, us_out, 0.0, 0.0, fails);
    CUDA_CHECK(cudaFree(d_wa));
    CUDA_CHECK(cudaFree(d_wb));
}

void proof_gemv_exl3_had_laws(int32_t bpw, const TestArgs& args, int& fails) {
    const int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    es_set_prefill_nvfp4_enabled(0);

    const int32_t k_dim = 512;
    const int32_t n_dim = 256;
    const float alpha = 1.5f;
    const float beta = -0.5f;
    const size_t tr_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);

    Xorshift32 rng(0x2E000u + (uint32_t)bpw);
    std::vector<uint32_t> h_tr(tr_u32);
    exl3_ref::fill_rand_trellis(h_tr, rng);
    std::vector<half> h_suh, h_svh;
    make_pm1_signs(h_suh, k_dim, rng, 1.0f);
    make_pm1_signs(h_svh, n_dim, rng, 0.25f);

    uint32_t* d_tr = nullptr;
    half *d_suh = nullptr, *d_svh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tr, tr_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), tr_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f, worst_rel = 0.0f, us_out = 0.0f;
    bool all_ok = true;

    const int32_t row_cases[3] = {1, 8, 16};
    for (int ci = 0; ci < 3; ++ci) {
        const int32_t rows = row_cases[ci];
        std::vector<half> h_zero((size_t)rows * k_dim, f32_to_f16(0.0f));
        std::vector<half> h_x((size_t)rows * k_dim), h_y((size_t)rows * k_dim), h_comb((size_t)rows * k_dim);
        fill_dyadic_f16(h_x, rng, 20);
        fill_dyadic_f16(h_y, rng, 20);
        for (size_t i = 0; i < h_comb.size(); ++i) {
            h_comb[i] = f32_to_f16(alpha * f16_to_f32(h_x[i]) + beta * f16_to_f32(h_y[i]));
        }

        half *d_x = nullptr, *d_work = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * n_dim * sizeof(half)));

        std::vector<half> f0((size_t)rows * n_dim), fx((size_t)rows * n_dim),
            fy((size_t)rows * n_dim), fc((size_t)rows * n_dim);

        CUDA_CHECK(cudaMemcpy(d_x, h_zero.data(), h_zero.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, f0.size());
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_out, rows, k_dim, n_dim, bpw, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(f0.data(), d_out, f0.size() * sizeof(half), cudaMemcpyDeviceToHost));
        float zerr = max_abs_f16(f0);

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_out, rows, k_dim, n_dim, bpw, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(fx.data(), d_out, fx.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_y.data(), h_y.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_out, rows, k_dim, n_dim, bpw, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(fy.data(), d_out, fy.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_comb.data(), h_comb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_out, rows, k_dim, n_dim, bpw, 0, nullptr));
        }, args.warmup, args.iters);
        if (ci == 0) us_out = us;
        CUDA_CHECK(cudaMemcpy(fc.data(), d_out, fc.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(fc.size());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = alpha * f16_to_f32(fx[i]) + beta * f16_to_f32(fy[i]);
        ErrStats e = compute_err_f16(fc.data(), ref.data(), ref.size());

        // rows < 16 uses exact FP16/trellis path; rows >= 16 uses FP8 E4M3 cuBLASLt prefill path.
        const bool fp8_path = (rows >= 16);
        const float max_tol = fp8_path ? 0.50f : 5e-2f;
        const float rel_tol = fp8_path ? 6e-2f : 1e-2f;
        if (!fp8_path) {
            worst_abs = std::max(worst_abs, std::max(zerr, e.max_abs));
            worst_rel = std::max(worst_rel, e.rel_l2);
        }
        if (!(zerr == 0.0f && !has_nan_or_inf_f16(fc) && e.max_abs < max_tol && e.rel_l2 < rel_tol)) {
            all_ok = false;
            worst_abs = std::max(worst_abs, std::max(zerr, e.max_abs));
            worst_rel = std::max(worst_rel, e.rel_l2);
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_work));
        CUDA_CHECK(cudaFree(d_out));
    }

    char label[64];
    std::snprintf(label, sizeof(label), "gemv_exl3_had_zero_lin_bpw%d_r1_r8_r16", bpw);
    report_case(label, all_ok, worst_abs, worst_rel, us_out, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    es_set_prefill_nvfp4_enabled(prev_nvfp4);
}

void proof_gemv_exl3_nvfp4_prefill_blackwell(const TestArgs& args, int& fails) {
    const int major = get_sm_major();
    if (major < 12) {
        std::printf("[SKIP] %-42s (sm_%d0 < sm_120 Blackwell FP4 TC)\n",
                    "gemv_exl3_nvfp4_prefill_zero_homog_r64", major);
        return;
    }

    const int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    es_set_prefill_nvfp4_enabled(1);

    const int32_t rows = 64;
    const int32_t k_dim = 512;
    const int32_t n_dim = 256;
    const int32_t bpw = 4;
    const float scale_a = 2.0f;  // Exact power-of-2 homogeneity under block-scaled FP4
    const size_t tr_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);

    Xorshift32 rng(0x2F040u);
    std::vector<uint32_t> h_tr(tr_u32);
    exl3_ref::fill_rand_trellis(h_tr, rng);
    std::vector<half> h_suh, h_svh;
    make_pm1_signs(h_suh, k_dim, rng, 1.0f);
    make_pm1_signs(h_svh, n_dim, rng, 0.25f);

    std::vector<half> h_zero((size_t)rows * k_dim, f32_to_f16(0.0f));
    std::vector<half> h_x((size_t)rows * k_dim), h_2x((size_t)rows * k_dim);
    fill_dyadic_f16(h_x, rng, 16);
    for (size_t i = 0; i < h_x.size(); ++i) h_2x[i] = f32_to_f16(scale_a * f16_to_f32(h_x[i]));

    uint32_t* d_tr = nullptr;
    half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_work = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tr, tr_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), tr_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));

    std::vector<half> f0((size_t)rows * n_dim), fx((size_t)rows * n_dim), f2x((size_t)rows * n_dim);

    CUDA_CHECK(cudaMemcpy(d_x, h_zero.data(), h_zero.size() * sizeof(half), cudaMemcpyHostToDevice));
    poison_f16(d_out, f0.size());
    es_status_t st = es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_out, rows, k_dim, n_dim, bpw, 0, nullptr);
    if (st == ES_ERR_UNSUPPORTED) {
        std::printf("[SKIP] %-42s (ES_ERR_UNSUPPORTED)\n", "gemv_exl3_nvfp4_prefill_zero_homog_r64");
    } else {
        ES_CHECK(st);
        CUDA_CHECK(cudaMemcpy(f0.data(), d_out, f0.size() * sizeof(half), cudaMemcpyDeviceToHost));
        float zerr = max_abs_f16(f0);

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_out, rows, k_dim, n_dim, bpw, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(fx.data(), d_out, fx.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_2x.data(), h_2x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_out, rows, k_dim, n_dim, bpw, 0, nullptr));
        }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(f2x.data(), d_out, f2x.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(f2x.size());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = scale_a * f16_to_f32(fx[i]);
        ErrStats e = compute_err_f16(f2x.data(), ref.data(), ref.size());
        bool pass = (zerr == 0.0f) && !has_nan_or_inf_f16(f2x) && (e.rel_l2 < 2e-2f);
        report_case("gemv_exl3_nvfp4_prefill_zero_homog_r64", pass,
                    std::max(zerr, e.max_abs), e.rel_l2, us, 0.0, 0.0, fails);
    }

    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_out));
    es_set_prefill_nvfp4_enabled(prev_nvfp4);
}

void proof_gemv_exl3_had_dual_laws(const TestArgs& args, int& fails) {
    const int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    es_set_prefill_nvfp4_enabled(0);

    const int32_t k_dim = 512;
    const int32_t n_a = 256;
    const int32_t n_b = 128;
    const int32_t bpw_a = 3;
    const int32_t bpw_b = 4;
    const float alpha = 1.5f;
    const float beta = -0.5f;

    Xorshift32 rng(0x2D0A1u);
    const size_t a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw_a);
    const size_t b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw_b);
    std::vector<uint32_t> h_atr(a_u32), h_btr(b_u32);
    exl3_ref::fill_rand_trellis(h_atr, rng);
    exl3_ref::fill_rand_trellis(h_btr, rng);
    std::vector<half> h_asuh, h_asvh, h_bsuh, h_bsvh;
    make_pm1_signs(h_asuh, k_dim, rng, 1.0f);
    make_pm1_signs(h_asvh, n_a, rng, 0.25f);
    make_pm1_signs(h_bsuh, k_dim, rng, 1.0f);
    make_pm1_signs(h_bsvh, n_b, rng, 0.25f);

    uint32_t *d_atr = nullptr, *d_btr = nullptr;
    half *d_asuh = nullptr, *d_asvh = nullptr, *d_bsuh = nullptr, *d_bsvh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_atr, a_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_btr, b_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_asuh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_asvh, (size_t)n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bsuh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bsvh, (size_t)n_b * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_atr, h_atr.data(), a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_btr, h_btr.data(), b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_asuh, h_asuh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_asvh, h_asvh.data(), (size_t)n_a * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bsuh, h_bsuh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bsvh, h_bsvh.data(), (size_t)n_b * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f, worst_rel = 0.0f, us_out = 0.0f;
    bool all_ok = true;

    const int32_t row_cases[2] = {1, 4};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = row_cases[ci];
        std::vector<half> h_zero((size_t)rows * k_dim, f32_to_f16(0.0f));
        std::vector<half> h_x((size_t)rows * k_dim), h_y((size_t)rows * k_dim), h_comb((size_t)rows * k_dim);
        fill_dyadic_f16(h_x, rng, 20);
        fill_dyadic_f16(h_y, rng, 20);
        for (size_t i = 0; i < h_comb.size(); ++i) {
            h_comb[i] = f32_to_f16(alpha * f16_to_f32(h_x[i]) + beta * f16_to_f32(h_y[i]));
        }

        half *d_x = nullptr, *d_work = nullptr, *d_ya = nullptr, *d_yb = nullptr, *d_sa = nullptr, *d_sb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * n_b * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sa, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sb, (size_t)rows * n_b * sizeof(half)));

        std::vector<half> za((size_t)rows * n_a), zb((size_t)rows * n_b);
        std::vector<half> xa((size_t)rows * n_a), xb((size_t)rows * n_b);
        std::vector<half> ya((size_t)rows * n_a), yb((size_t)rows * n_b);
        std::vector<half> ca((size_t)rows * n_a), cb((size_t)rows * n_b);
        std::vector<half> sa((size_t)rows * n_a), sb((size_t)rows * n_b);

        // Zero-input
        CUDA_CHECK(cudaMemcpy(d_x, h_zero.data(), h_zero.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_ya, za.size());
        poison_f16(d_yb, zb.size());
        ES_CHECK(es_gemv_exl3_had_dual(d_x, d_atr, d_asuh, d_asvh, d_ya, n_a, bpw_a,
                                       d_btr, d_bsuh, d_bsvh, d_yb, n_b, bpw_b,
                                       rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(za.data(), d_ya, za.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(zb.data(), d_yb, zb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        float zerr = std::max(max_abs_f16(za), max_abs_f16(zb));

        // Superposition + Equivalence vs independent es_gemv_exl3_had
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_had_dual(d_x, d_atr, d_asuh, d_asvh, d_ya, n_a, bpw_a,
                                       d_btr, d_bsuh, d_bsvh, d_yb, n_b, bpw_b,
                                       rows, k_dim, 0, nullptr));
        ES_CHECK(es_gemv_exl3_had(d_x, d_atr, d_asuh, d_asvh, d_work, d_sa, rows, k_dim, n_a, bpw_a, 0, nullptr));
        ES_CHECK(es_gemv_exl3_had(d_x, d_btr, d_bsuh, d_bsvh, d_work, d_sb, rows, k_dim, n_b, bpw_b, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(xa.data(), d_ya, xa.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(xb.data(), d_yb, xb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sa.data(), d_sa, sa.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sb.data(), d_sb, sb.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats eq_a = compare_f16_vecs(xa, sa);
        ErrStats eq_b = compare_f16_vecs(xb, sb);

        CUDA_CHECK(cudaMemcpy(d_x, h_y.data(), h_y.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_had_dual(d_x, d_atr, d_asuh, d_asvh, d_ya, n_a, bpw_a,
                                       d_btr, d_bsuh, d_bsvh, d_yb, n_b, bpw_b,
                                       rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(ya.data(), d_ya, ya.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(yb.data(), d_yb, yb.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_comb.data(), h_comb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_exl3_had_dual(d_x, d_atr, d_asuh, d_asvh, d_ya, n_a, bpw_a,
                                           d_btr, d_bsuh, d_bsvh, d_yb, n_b, bpw_b,
                                           rows, k_dim, 0, nullptr));
        }, args.warmup, args.iters);
        if (ci == 0) us_out = us;
        CUDA_CHECK(cudaMemcpy(ca.data(), d_ya, ca.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cb.data(), d_yb, cb.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ra(ca.size()), rb(cb.size());
        for (size_t i = 0; i < ra.size(); ++i) ra[i] = alpha * f16_to_f32(xa[i]) + beta * f16_to_f32(ya[i]);
        for (size_t i = 0; i < rb.size(); ++i) rb[i] = alpha * f16_to_f32(xb[i]) + beta * f16_to_f32(yb[i]);
        ErrStats la = compute_err_f16(ca.data(), ra.data(), ra.size());
        ErrStats lb = compute_err_f16(cb.data(), rb.data(), rb.size());

        float ma = std::max(std::max(zerr, std::max(la.max_abs, lb.max_abs)),
                            std::max(eq_a.max_abs, eq_b.max_abs));
        float rl = std::max(std::max(la.rel_l2, lb.rel_l2), std::max(eq_a.rel_l2, eq_b.rel_l2));
        worst_abs = std::max(worst_abs, ma);
        worst_rel = std::max(worst_rel, rl);
        if (!(zerr == 0.0f && ma < 5e-2f && rl < 1e-2f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_work));
        CUDA_CHECK(cudaFree(d_ya));
        CUDA_CHECK(cudaFree(d_yb));
        CUDA_CHECK(cudaFree(d_sa));
        CUDA_CHECK(cudaFree(d_sb));
    }

    report_case("gemv_exl3_had_dual_lin_and_equiv", all_ok, worst_abs, worst_rel, us_out, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_atr));
    CUDA_CHECK(cudaFree(d_btr));
    CUDA_CHECK(cudaFree(d_asuh));
    CUDA_CHECK(cudaFree(d_asvh));
    CUDA_CHECK(cudaFree(d_bsuh));
    CUDA_CHECK(cudaFree(d_bsvh));
    es_set_prefill_nvfp4_enabled(prev_nvfp4);
}

void proof_gemv_exl3_had_qkv_laws(const TestArgs& args, int& fails) {
    const int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    es_set_prefill_nvfp4_enabled(0);

    const int32_t k_dim = 512;
    const int32_t num_q_heads = 2;
    const int32_t head_dim = 128;
    const int32_t q_n = num_q_heads * 2 * head_dim;  // 512 (interleaved Q+Gate)
    const int32_t q_half_n = q_n / 2;                // 256
    const int32_t k_n = 128;
    const int32_t v_n = 128;
    const int32_t bpw = 4;
    const float alpha = 1.5f;
    const float beta = -0.5f;

    Xorshift32 rng(0x2F0C3u);
    const size_t q_u32 = ((size_t)(k_dim >> 4) * (size_t)(q_n >> 4)) * (size_t)(8 * bpw);
    const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_qtr(q_u32), h_ktr(kv_u32), h_vtr(kv_u32);
    exl3_ref::fill_rand_trellis(h_qtr, rng);
    exl3_ref::fill_rand_trellis(h_ktr, rng);
    exl3_ref::fill_rand_trellis(h_vtr, rng);

    std::vector<half> h_qsuh, h_qsvh, h_ksuh, h_ksvh, h_vsuh, h_vsvh;
    make_pm1_signs(h_qsuh, k_dim, rng, 1.0f); make_pm1_signs(h_qsvh, q_n, rng, 0.25f);
    make_pm1_signs(h_ksuh, k_dim, rng, 1.0f); make_pm1_signs(h_ksvh, k_n, rng, 0.25f);
    make_pm1_signs(h_vsuh, k_dim, rng, 1.0f); make_pm1_signs(h_vsvh, v_n, rng, 0.25f);

    uint32_t *d_qtr = nullptr, *d_ktr = nullptr, *d_vtr = nullptr;
    half *d_qsuh = nullptr, *d_qsvh = nullptr, *d_ksuh = nullptr, *d_ksvh = nullptr, *d_vsuh = nullptr, *d_vsvh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qtr, q_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ktr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_vtr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_qsuh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qsvh, (size_t)q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ksuh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ksvh, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vsuh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vsvh, (size_t)v_n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_qtr, h_qtr.data(), q_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ktr, h_ktr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vtr, h_vtr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qsuh, h_qsuh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qsvh, h_qsvh.data(), (size_t)q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ksuh, h_ksuh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ksvh, h_ksvh.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vsuh, h_vsuh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vsvh, h_vsvh.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f, worst_rel = 0.0f, us_out = 0.0f;
    bool all_ok = true;

    const int32_t row_cases[2] = {1, 4};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = row_cases[ci];
        std::vector<half> h_zero((size_t)rows * k_dim, f32_to_f16(0.0f));
        std::vector<half> h_x((size_t)rows * k_dim), h_y((size_t)rows * k_dim), h_comb((size_t)rows * k_dim);
        fill_dyadic_f16(h_x, rng, 20);
        fill_dyadic_f16(h_y, rng, 20);
        for (size_t i = 0; i < h_comb.size(); ++i) {
            h_comb[i] = f32_to_f16(alpha * f16_to_f32(h_x[i]) + beta * f16_to_f32(h_y[i]));
        }

        half *d_x = nullptr, *d_work = nullptr;
        half *d_q = nullptr, *d_g = nullptr, *d_k = nullptr, *d_v = nullptr;
        half *d_sqg = nullptr, *d_sk = nullptr, *d_sv = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)rows * q_half_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_g, (size_t)rows * q_half_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, (size_t)rows * k_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, (size_t)rows * v_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sqg, (size_t)rows * q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sk, (size_t)rows * k_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sv, (size_t)rows * v_n * sizeof(half)));

        auto run_qkv = [&](const std::vector<half>& inp,
                           std::vector<half>& oq, std::vector<half>& og,
                           std::vector<half>& ok, std::vector<half>& ov, bool time_it) -> float {
            CUDA_CHECK(cudaMemcpy(d_x, inp.data(), inp.size() * sizeof(half), cudaMemcpyHostToDevice));
            poison_f16(d_q, oq.size());
            poison_f16(d_g, og.size());
            poison_f16(d_k, ok.size());
            poison_f16(d_v, ov.size());
            float us = 0.0f;
            if (time_it) {
                CudaTimer timer;
                us = timer.measure_us([&]() {
                    ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
                        d_x, d_qtr, d_qsuh, d_qsvh, d_q, d_g, q_n, bpw, head_dim,
                        d_ktr, d_ksuh, d_ksvh, d_k, k_n, bpw,
                        d_vtr, d_vsuh, d_vsvh, d_v, v_n, bpw,
                        rows, k_dim, 0, nullptr));
                }, args.warmup, args.iters);
            } else {
                ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
                    d_x, d_qtr, d_qsuh, d_qsvh, d_q, d_g, q_n, bpw, head_dim,
                    d_ktr, d_ksuh, d_ksvh, d_k, k_n, bpw,
                    d_vtr, d_vsuh, d_vsvh, d_v, v_n, bpw,
                    rows, k_dim, 0, nullptr));
            }
            CUDA_CHECK(cudaMemcpy(oq.data(), d_q, oq.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(og.data(), d_g, og.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ok.data(), d_k, ok.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ov.data(), d_v, ov.size() * sizeof(half), cudaMemcpyDeviceToHost));
            return us;
        };

        std::vector<half> zq((size_t)rows * q_half_n), zg((size_t)rows * q_half_n),
            zk((size_t)rows * k_n), zv((size_t)rows * v_n);
        std::vector<half> xq((size_t)rows * q_half_n), xg((size_t)rows * q_half_n),
            xk((size_t)rows * k_n), xv((size_t)rows * v_n);
        std::vector<half> yq((size_t)rows * q_half_n), yg((size_t)rows * q_half_n),
            yk((size_t)rows * k_n), yv((size_t)rows * v_n);
        std::vector<half> cq((size_t)rows * q_half_n), cg((size_t)rows * q_half_n),
            ck((size_t)rows * k_n), cv((size_t)rows * v_n);

        run_qkv(h_zero, zq, zg, zk, zv, false);
        float zerr = std::max(std::max(max_abs_f16(zq), max_abs_f16(zg)),
                              std::max(max_abs_f16(zk), max_abs_f16(zv)));

        run_qkv(h_x, xq, xg, xk, xv, false);
        run_qkv(h_y, yq, yg, yk, yv, false);
        float us = run_qkv(h_comb, cq, cg, ck, cv, true);
        if (ci == 0) us_out = us;

        // Equivalence vs independent es_gemv_exl3_had on h_x
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_had(d_x, d_qtr, d_qsuh, d_qsvh, d_work, d_sqg, rows, k_dim, q_n, bpw, 0, nullptr));
        ES_CHECK(es_gemv_exl3_had(d_x, d_ktr, d_ksuh, d_ksvh, d_work, d_sk, rows, k_dim, k_n, bpw, 0, nullptr));
        ES_CHECK(es_gemv_exl3_had(d_x, d_vtr, d_vsuh, d_vsvh, d_work, d_sv, rows, k_dim, v_n, bpw, 0, nullptr));
        std::vector<half> sqg((size_t)rows * q_n), sk((size_t)rows * k_n), sv((size_t)rows * v_n);
        CUDA_CHECK(cudaMemcpy(sqg.data(), d_sqg, sqg.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sk.data(), d_sk, sk.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sv.data(), d_sv, sv.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<half> sq((size_t)rows * q_half_n), sg((size_t)rows * q_half_n);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < num_q_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    sq[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                        sqg[(size_t)r * q_n + (size_t)(2 * h) * head_dim + d];
                    sg[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                        sqg[(size_t)r * q_n + (size_t)(2 * h + 1) * head_dim + d];
                }
            }
        }
        ErrStats eq_q = compare_f16_vecs(xq, sq);
        ErrStats eq_g = compare_f16_vecs(xg, sg);
        ErrStats eq_k = compare_f16_vecs(xk, sk);
        ErrStats eq_v = compare_f16_vecs(xv, sv);

        auto check_lin = [&](const std::vector<half>& c, const std::vector<half>& a,
                             const std::vector<half>& b) -> ErrStats {
            std::vector<float> ref(c.size());
            for (size_t i = 0; i < ref.size(); ++i) ref[i] = alpha * f16_to_f32(a[i]) + beta * f16_to_f32(b[i]);
            return compute_err_f16(c.data(), ref.data(), ref.size());
        };
        ErrStats lq = check_lin(cq, xq, yq);
        ErrStats lg = check_lin(cg, xg, yg);
        ErrStats lk = check_lin(ck, xk, yk);
        ErrStats lv = check_lin(cv, xv, yv);

        float ma = std::max(zerr, std::max(std::max(std::max(lq.max_abs, lg.max_abs), std::max(lk.max_abs, lv.max_abs)),
                                           std::max(std::max(eq_q.max_abs, eq_g.max_abs), std::max(eq_k.max_abs, eq_v.max_abs))));
        float rl = std::max(std::max(std::max(lq.rel_l2, lg.rel_l2), std::max(lk.rel_l2, lv.rel_l2)),
                            std::max(std::max(eq_q.rel_l2, eq_g.rel_l2), std::max(eq_k.rel_l2, eq_v.rel_l2)));
        worst_abs = std::max(worst_abs, ma);
        worst_rel = std::max(worst_rel, rl);
        if (!(zerr == 0.0f && ma < 5e-2f && rl < 1e-2f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_work));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_g));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_sqg));
        CUDA_CHECK(cudaFree(d_sk));
        CUDA_CHECK(cudaFree(d_sv));
    }

    report_case("gemv_exl3_had_qkv_lin_and_equiv", all_ok, worst_abs, worst_rel, us_out, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qtr)); CUDA_CHECK(cudaFree(d_ktr)); CUDA_CHECK(cudaFree(d_vtr));
    CUDA_CHECK(cudaFree(d_qsuh)); CUDA_CHECK(cudaFree(d_qsvh));
    CUDA_CHECK(cudaFree(d_ksuh)); CUDA_CHECK(cudaFree(d_ksvh));
    CUDA_CHECK(cudaFree(d_vsuh)); CUDA_CHECK(cudaFree(d_vsvh));
    es_set_prefill_nvfp4_enabled(prev_nvfp4);
}

void proof_gemv_nvfp4_laws(const TestArgs& args, int& fails) {
    const int32_t k_dim = 256;
    const int32_t n_dim = 128;
    const int32_t half_k = k_dim / 2;
    const int32_t sc_k = (k_dim + 15) / 16;
    const float global_scale = 0.5f;
    const float alpha = 1.5f;
    const float beta = -0.5f;

    Xorshift32 rng(0x2F404u);
    std::vector<uint8_t> h_w((size_t)n_dim * half_k);
    std::vector<__nv_fp8_e4m3> h_sc((size_t)n_dim * sc_k);
    for (uint8_t& b : h_w) b = (uint8_t)(rng.next_u32() & 0xFFu);
    for (__nv_fp8_e4m3& s : h_sc) s = __nv_fp8_e4m3(rng.next_f32(0.05f, 0.5f));

    uint8_t* d_w = nullptr;
    __nv_fp8_e4m3* d_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f, worst_rel = 0.0f, us_out = 0.0f;
    bool all_ok = true;

    const int32_t row_cases[2] = {1, 16};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = row_cases[ci];
        std::vector<half> h_zero((size_t)rows * k_dim, f32_to_f16(0.0f));
        std::vector<half> h_x((size_t)rows * k_dim), h_y((size_t)rows * k_dim), h_comb((size_t)rows * k_dim);
        fill_dyadic_f16(h_x, rng, 20);
        fill_dyadic_f16(h_y, rng, 20);
        for (size_t i = 0; i < h_comb.size(); ++i) {
            h_comb[i] = f32_to_f16(alpha * f16_to_f32(h_x[i]) + beta * f16_to_f32(h_y[i]));
        }

        half *d_x = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * n_dim * sizeof(half)));

        std::vector<half> f0((size_t)rows * n_dim), fx((size_t)rows * n_dim),
            fy((size_t)rows * n_dim), fc((size_t)rows * n_dim);

        CUDA_CHECK(cudaMemcpy(d_x, h_zero.data(), h_zero.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, f0.size());
        ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_out, rows, k_dim, n_dim, nullptr));
        CUDA_CHECK(cudaMemcpy(f0.data(), d_out, f0.size() * sizeof(half), cudaMemcpyDeviceToHost));
        float zerr = max_abs_f16(f0);

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_out, rows, k_dim, n_dim, nullptr));
        CUDA_CHECK(cudaMemcpy(fx.data(), d_out, fx.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_y.data(), h_y.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_out, rows, k_dim, n_dim, nullptr));
        CUDA_CHECK(cudaMemcpy(fy.data(), d_out, fy.size() * sizeof(half), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_x, h_comb.data(), h_comb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_out, rows, k_dim, n_dim, nullptr));
        }, args.warmup, args.iters);
        if (ci == 0) us_out = us;
        CUDA_CHECK(cudaMemcpy(fc.data(), d_out, fc.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(fc.size());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = alpha * f16_to_f32(fx[i]) + beta * f16_to_f32(fy[i]);
        ErrStats e = compute_err_f16(fc.data(), ref.data(), ref.size());

        worst_abs = std::max(worst_abs, std::max(zerr, e.max_abs));
        worst_rel = std::max(worst_rel, e.rel_l2);
        if (!(zerr == 0.0f && !has_nan_or_inf_f16(fc) && e.max_abs < 5e-2f && e.rel_l2 < 5e-3f)) {
            all_ok = false;
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out));
    }

    report_case("gemv_nvfp4_zero_linearity_r1_r16", all_ok, worst_abs, worst_rel, us_out, 0.0, 0.0, fails);
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_sc));
}

// ============================================================================
// 3. MoE Routing Mathematical Laws (es_moe_topk_f32 & es_moe_topk_with_shared_f32)
// ============================================================================

void proof_moe_routing_laws(int32_t rows, bool with_shared, const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 256;
    const int32_t num_experts = 64;
    const int32_t top_k = 8;
    const int32_t out_stride = with_shared ? (top_k + 1) : top_k;

    Xorshift32 rng(0x3A000u + (uint32_t)rows * 17u + (with_shared ? 1u : 0u));
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<half> h_gate((size_t)num_experts * hidden_dim);
    std::vector<half> h_sgw((size_t)hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.5f, 0.5f);
    fill_rand_f16(h_gate, rng, -0.5f, 0.5f);
    fill_rand_f16(h_sgw, rng, -0.3f, 0.3f);

    // Reserve coordinates 0..7 as an isolated 8-element bias group:
    // hidden[r, 0] = 1.0, hidden[r, 1..7] = 0.0, gate[e, 0] = c, gate[e, 1..7] = 0.0, sgw[0..7] = 0.0.
    // Then dot(hidden[r], gate[e]) shifts by EXACT constant c for every expert e and row r
    // without FP16 8-element chunk cancellation in decode!
    for (int32_t r = 0; r < rows; ++r) {
        h_hidden[(size_t)r * hidden_dim + 0] = f32_to_f16(1.0f);
        for (int32_t d = 1; d < 8; ++d) h_hidden[(size_t)r * hidden_dim + d] = f32_to_f16(0.0f);
    }
    for (int32_t e = 0; e < num_experts; ++e) {
        for (int32_t d = 0; d < 8; ++d) h_gate[(size_t)e * hidden_dim + d] = f32_to_f16(0.0f);
    }
    for (int32_t d = 0; d < 8; ++d) h_sgw[d] = f32_to_f16(0.0f);

    // Precompute exact host logits z[r, e] for strict top-k dominance proof.
    std::vector<float> logits((size_t)rows * num_experts, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t e = 0; e < num_experts; ++e) {
            double acc = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                acc += (double)f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]) *
                       (double)f16_to_f32(h_gate[(size_t)e * hidden_dim + d]);
            }
            logits[(size_t)r * num_experts + e] = (float)acc;
        }
    }

    half *d_hidden = nullptr, *d_gate = nullptr, *d_sgw = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_sg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)rows * out_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, (size_t)rows * out_stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));

    auto run_with_shift = [&](float shift_c, std::vector<int32_t>& ids, std::vector<float>& wts,
                              std::vector<float>& sg, bool time_it) -> float {
        std::vector<half> g_shifted = h_gate;
        for (int32_t e = 0; e < num_experts; ++e) {
            g_shifted[(size_t)e * hidden_dim + 0] = f32_to_f16(shift_c);
        }
        CUDA_CHECK(cudaMemcpy(d_gate, g_shifted.data(), g_shifted.size() * sizeof(half), cudaMemcpyHostToDevice));
        float us = 0.0f;
        auto invoke = [&]() {
            if (with_shared) {
                ES_CHECK(es_moe_topk_with_shared_f32(
                    d_hidden, d_gate, d_sgw, d_ids, d_wts, d_sg,
                    rows, hidden_dim, num_experts, top_k, 1, nullptr));
            } else {
                ES_CHECK(es_moe_topk_f32(
                    d_hidden, d_gate, d_ids, d_wts, d_sg, d_sgw,
                    rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
            }
        };
        if (time_it) {
            CudaTimer timer;
            us = timer.measure_us(invoke, args.warmup, args.iters);
        } else {
            invoke();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        ids.resize((size_t)rows * out_stride);
        wts.resize((size_t)rows * out_stride);
        sg.resize((size_t)rows);
        CUDA_CHECK(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(wts.data(), d_wts, wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sg.data(), d_sg, sg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return us;
    };

    std::vector<int32_t> ids0, ids_neg, ids_pos;
    std::vector<float> wts0, wts_neg, wts_pos, sg0, sg_neg, sg_pos;
    float us = run_with_shift(0.0f, ids0, wts0, sg0, true);
    run_with_shift(-5.0f, ids_neg, wts_neg, sg_neg, false);
    run_with_shift(+12.5f, ids_pos, wts_pos, sg_pos, false);

    float max_prob_err = 0.0f;
    float max_shift_w_err = 0.0f;
    float max_dom_viol = 0.0f;
    int32_t id_mismatches = 0;
    bool structural_ok = !has_nan_or_inf_f32(wts0) && !has_nan_or_inf_f32(wts_neg) && !has_nan_or_inf_f32(wts_pos);

    for (int32_t r = 0; r < rows; ++r) {
        // 1. Probability conservation & non-negativity + distinctness
        double sum_w = 0.0;
        std::vector<bool> in_topk((size_t)num_experts, false);
        std::vector<std::pair<int32_t, float>> p0(top_k), pn(top_k), pp(top_k);
        for (int32_t j = 0; j < top_k; ++j) {
            size_t idx = (size_t)r * out_stride + j;
            int32_t e0 = ids0[idx];
            float w0 = wts0[idx];
            if (e0 < 0 || e0 >= num_experts || in_topk[e0] || w0 < 0.0f) {
                structural_ok = false;
            } else {
                in_topk[e0] = true;
            }
            sum_w += (double)w0;
            p0[j] = {ids0[idx], wts0[idx]};
            pn[j] = {ids_neg[idx], wts_neg[idx]};
            pp[j] = {ids_pos[idx], wts_pos[idx]};
        }
        max_prob_err = std::max(max_prob_err, (float)std::fabs(sum_w - 1.0));

        if (with_shared) {
            size_t sidx = (size_t)r * out_stride + top_k;
            if (ids0[sidx] != num_experts || ids_neg[sidx] != num_experts || ids_pos[sidx] != num_experts) {
                structural_ok = false;
            }
            if (!(wts0[sidx] > 0.0f && wts0[sidx] < 1.0f)) structural_ok = false;
            max_shift_w_err = std::max(max_shift_w_err, std::fabs(wts0[sidx] - sg0[r]));
            max_shift_w_err = std::max(max_shift_w_err, std::fabs(wts_neg[sidx] - wts0[sidx]));
            max_shift_w_err = std::max(max_shift_w_err, std::fabs(wts_pos[sidx] - wts0[sidx]));
        }

        // 2. Logit shift invariance: compare sorted (id, weight) sets for c = -5.0 and c = +12.5
        std::sort(p0.begin(), p0.end());
        std::sort(pn.begin(), pn.end());
        std::sort(pp.begin(), pp.end());
        for (int32_t j = 0; j < top_k; ++j) {
            if (p0[j].first != pn[j].first) ++id_mismatches;
            else max_shift_w_err = std::max(max_shift_w_err, std::fabs(p0[j].second - pn[j].second));
            if (p0[j].first != pp[j].first) ++id_mismatches;
            else max_shift_w_err = std::max(max_shift_w_err, std::fabs(p0[j].second - pp[j].second));
        }

        // 3. Strict top-k dominance: min_{j in top_k} z_j >= max_{i not in top_k} z_i
        float min_in = 1e30f;
        float max_out = -1e30f;
        for (int32_t e = 0; e < num_experts; ++e) {
            float z = logits[(size_t)r * num_experts + e];
            if (in_topk[e]) min_in = std::min(min_in, z);
            else max_out = std::max(max_out, z);
        }
        if (max_out > min_in) {
            max_dom_viol = std::max(max_dom_viol, max_out - min_in);
        }
    }

    float max_err = std::max(std::max(max_prob_err, max_shift_w_err), max_dom_viol);
    bool pass = structural_ok && (id_mismatches == 0) &&
                (max_prob_err < 1e-5f) && (max_shift_w_err < 5e-4f) && (max_dom_viol < 1e-3f);

    char label[64];
    std::snprintf(label, sizeof(label), "%s_laws_r%d",
                  with_shared ? "moe_topk_shared" : "moe_topk_f32", rows);
    report_case(label, pass, max_err, (float)id_mismatches, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_sgw));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_sg));
}

// ============================================================================
// 4. MoE Expert Convex-Combination, Invariance, Spec-Budget & LDA Pruning Laws
// ============================================================================

struct MoeExpertsFixture {
    int32_t hidden_dim;
    int32_t inter_dim;
    int32_t num_experts;
    int32_t bpw;

    std::vector<void*> h_g_tr, h_g_suh, h_g_svh;
    std::vector<void*> h_u_tr, h_u_suh, h_u_svh;
    std::vector<void*> h_d_tr, h_d_suh, h_d_svh;

    const void* const* d_g_tr = nullptr;
    const void* const* d_g_suh = nullptr;
    const void* const* d_g_svh = nullptr;
    const void* const* d_u_tr = nullptr;
    const void* const* d_u_suh = nullptr;
    const void* const* d_u_svh = nullptr;
    const void* const* d_d_tr = nullptr;
    const void* const* d_d_suh = nullptr;
    const void* const* d_d_svh = nullptr;

    void init(int32_t h_dim, int32_t i_dim, int32_t n_exp, int32_t bits, uint32_t seed) {
        hidden_dim = h_dim;
        inter_dim = i_dim;
        num_experts = n_exp;
        bpw = bits;
        const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
        const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

        h_g_tr.resize((size_t)num_experts); h_g_suh.resize((size_t)num_experts); h_g_svh.resize((size_t)num_experts);
        h_u_tr.resize((size_t)num_experts); h_u_suh.resize((size_t)num_experts); h_u_svh.resize((size_t)num_experts);
        h_d_tr.resize((size_t)num_experts); h_d_suh.resize((size_t)num_experts); h_d_svh.resize((size_t)num_experts);

        Xorshift32 rng(seed);
        auto upload = [](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, bytes));
            CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            return p;
        };

        std::vector<uint32_t> g_tr(gu_u32), u_tr(gu_u32), d_tr(dn_u32);
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        for (int32_t e = 0; e < num_experts; ++e) {
            exl3_ref::fill_rand_trellis(g_tr, rng);
            exl3_ref::fill_rand_trellis(u_tr, rng);
            exl3_ref::fill_rand_trellis(d_tr, rng);
            make_pm1_signs(g_suh, hidden_dim, rng, 1.0f); make_pm1_signs(g_svh, inter_dim, rng, 0.25f);
            make_pm1_signs(u_suh, hidden_dim, rng, 1.0f); make_pm1_signs(u_svh, inter_dim, rng, 0.25f);
            make_pm1_signs(d_suh, inter_dim, rng, 1.0f);  make_pm1_signs(d_svh, hidden_dim, rng, 0.25f);

            h_g_tr[e] = upload(g_tr.data(), gu_u32 * 4);
            h_g_suh[e] = upload(g_suh.data(), (size_t)hidden_dim * 2);
            h_g_svh[e] = upload(g_svh.data(), (size_t)inter_dim * 2);
            h_u_tr[e] = upload(u_tr.data(), gu_u32 * 4);
            h_u_suh[e] = upload(u_suh.data(), (size_t)hidden_dim * 2);
            h_u_svh[e] = upload(u_svh.data(), (size_t)inter_dim * 2);
            h_d_tr[e] = upload(d_tr.data(), dn_u32 * 4);
            h_d_suh[e] = upload(d_suh.data(), (size_t)inter_dim * 2);
            h_d_svh[e] = upload(d_svh.data(), (size_t)hidden_dim * 2);
        }

        auto upload_ptrs = [&](const std::vector<void*>& ptrs) -> const void* const* {
            void** d = nullptr;
            CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
            CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
            return (const void* const*)d;
        };
        d_g_tr = upload_ptrs(h_g_tr); d_g_suh = upload_ptrs(h_g_suh); d_g_svh = upload_ptrs(h_g_svh);
        d_u_tr = upload_ptrs(h_u_tr); d_u_suh = upload_ptrs(h_u_suh); d_u_svh = upload_ptrs(h_u_svh);
        d_d_tr = upload_ptrs(h_d_tr); d_d_suh = upload_ptrs(h_d_suh); d_d_svh = upload_ptrs(h_d_svh);
    }

    void destroy() {
        for (int32_t e = 0; e < num_experts; ++e) {
            CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
            CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
            CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
        }
        CUDA_CHECK(cudaFree(const_cast<void**>(d_g_tr)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_g_suh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_g_svh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_u_tr)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_u_suh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_u_svh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_d_tr)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_d_suh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_d_svh)));
    }
};

void proof_moe_experts_algebraic_laws(const MoeExpertsFixture& fx, int32_t rows,
                                      const TestArgs& args, int& fails) {
    const int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    es_set_prefill_nvfp4_enabled(0);

    const int32_t top_k = 4;
    Xorshift32 rng(0x4E000u + (uint32_t)rows);

    std::vector<half> h_hidden((size_t)rows * fx.hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.35f, 0.35f);

    // Distinct expert IDs per row with normalized positive weights.
    std::vector<int32_t> h_ids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            h_ids[(size_t)r * top_k + k] = (r * 5 + k * 3) % fx.num_experts;
            float w = rng.next_f32(0.15f, 1.0f);
            h_wts[(size_t)r * top_k + k] = w;
            sum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
    }

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * fx.inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * fx.hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_prealloc_workspace(rows, fx.hidden_dim, top_k, nullptr));

    auto run_experts = [&](const std::vector<int32_t>& ids, const std::vector<float>& wts,
                           std::vector<half>& out, bool time_it) -> float {
        CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, wts.data(), wts.size() * sizeof(float), cudaMemcpyHostToDevice));
        poison_f16(d_out, out.size());
        auto invoke = [&]() {
            ES_CHECK(es_moe_experts_exl3_mixed(
                d_hidden, d_ids, d_wts,
                fx.d_g_tr, fx.d_g_suh, fx.d_g_svh,
                fx.d_u_tr, fx.d_u_suh, fx.d_u_svh,
                fx.d_d_tr, fx.d_d_suh, fx.d_d_svh,
                d_scratch, d_out,
                rows, fx.hidden_dim, fx.inter_dim, top_k,
                fx.bpw, fx.bpw, nullptr, nullptr, nullptr, 0, nullptr));
        };
        float us = 0.0f;
        if (time_it) {
            CudaTimer timer;
            us = timer.measure_us(invoke, args.warmup, args.iters);
        } else {
            invoke();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        return us;
    };

    const size_t out_n = (size_t)rows * fx.hidden_dim;
    std::vector<half> y_base(out_n), y_repeat(out_n);
    float us = run_experts(h_ids, h_wts, y_base, true);
    run_experts(h_ids, h_wts, y_repeat, false);

    // Law 4a: Weight Homogeneity Y(alpha * w) == alpha * Y(w) for alpha = 2.0 and alpha = 0.5
    {
        std::vector<float> w_2x(h_wts.size()), w_half(h_wts.size());
        for (size_t i = 0; i < h_wts.size(); ++i) {
            w_2x[i] = 2.0f * h_wts[i];
            w_half[i] = 0.5f * h_wts[i];
        }
        std::vector<half> y_2x(out_n), y_half(out_n);
        run_experts(h_ids, w_2x, y_2x, false);
        run_experts(h_ids, w_half, y_half, false);

        std::vector<float> ref_2x(out_n), ref_half(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            ref_2x[i] = 2.0f * f16_to_f32(y_base[i]);
            ref_half[i] = 0.5f * f16_to_f32(y_base[i]);
        }
        ErrStats e2 = compute_err_f16(y_2x.data(), ref_2x.data(), out_n);
        ErrStats eh = compute_err_f16(y_half.data(), ref_half.data(), out_n);
        float mx = std::max(e2.max_abs, eh.max_abs);
        float rl = std::max(e2.rel_l2, eh.rel_l2);
        bool pass = !has_nan_or_inf_f16(y_2x) && !has_nan_or_inf_f16(y_half) &&
                    (mx < 1e-2f) && (rl < 5e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "moe_experts_weight_homogeneity_r%d", rows);
        report_case(label, pass, mx, rl, us, 0.0, 0.0, fails);
    }

    // Law 4b: Zero-Weight Erasure: w_j = 0 produces identical output to id_j = -1 (pruned)
    //         AND all-zero weights produce exact 0 output.
    {
        std::vector<int32_t> ids_pruned = h_ids;
        std::vector<float> wts_zeroed = h_wts;
        std::vector<float> wts_pruned = h_wts;
        for (int32_t r = 0; r < rows; ++r) {
            int32_t drop_slot = r % top_k;
            size_t idx = (size_t)r * top_k + drop_slot;
            wts_zeroed[idx] = 0.0f;
            ids_pruned[idx] = -1;
            wts_pruned[idx] = 0.0f;
        }
        std::vector<half> y_zeroed(out_n), y_pruned(out_n);
        run_experts(h_ids, wts_zeroed, y_zeroed, false);
        run_experts(ids_pruned, wts_pruned, y_pruned, false);
        ErrStats e_erase = compare_f16_vecs(y_zeroed, y_pruned);

        // All-zero weights -> exact zero output
        std::vector<float> wts_all0(h_wts.size(), 0.0f);
        std::vector<half> y_all0(out_n);
        run_experts(h_ids, wts_all0, y_all0, false);
        float all0_err = max_abs_f16(y_all0);

        bool pass = !has_nan_or_inf_f16(y_zeroed) && !has_nan_or_inf_f16(y_pruned) &&
                    (e_erase.max_abs < 5e-3f) && (e_erase.rel_l2 < 2e-3f) && (all0_err == 0.0f);
        char label[64];
        std::snprintf(label, sizeof(label), "moe_experts_zero_weight_erasure_r%d", rows);
        report_case(label, pass, std::max(e_erase.max_abs, all0_err), e_erase.rel_l2, us, 0.0, 0.0, fails);
        if (!pass) {
            std::printf("  [COUNTEREXAMPLE] %s: (w_j=0 vs id_j=-1) max_abs=%.4e rel_l2=%.4e | all_zero_w max_abs=%.4e\n",
                        label, e_erase.max_abs, e_erase.rel_l2, all0_err);
        }
    }

    // Law 4c: Expert-Order Permutation Invariance + Bit-Exact Determinism (memcmp == 0)
    {
        std::vector<int32_t> ids_perm = h_ids;
        std::vector<float> wts_perm = h_wts;
        for (int32_t r = 0; r < rows; ++r) {
            // Reverse + cyclic shift per row so every slot changes position.
            const int32_t shift = (r % (top_k - 1)) + 1;
            for (int32_t k = 0; k < top_k; ++k) {
                int32_t src = (top_k - 1 - ((k + shift) % top_k));
                ids_perm[(size_t)r * top_k + k] = h_ids[(size_t)r * top_k + src];
                wts_perm[(size_t)r * top_k + k] = h_wts[(size_t)r * top_k + src];
            }
        }
        std::vector<half> y_perm(out_n);
        run_experts(ids_perm, wts_perm, y_perm, false);

        ErrStats e_perm = compare_f16_vecs(y_perm, y_base);
        bool bit_exact = (std::memcmp(y_base.data(), y_repeat.data(), out_n * sizeof(half)) == 0);
        bool pass = bit_exact && !has_nan_or_inf_f16(y_perm) &&
                    (e_perm.max_abs < 5e-3f) && (e_perm.rel_l2 < 2e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "moe_experts_perm_invariance_det_r%d", rows);
        report_case(label, pass, e_perm.max_abs, bit_exact ? e_perm.rel_l2 : 1.0f, us, 0.0, 0.0, fails);
    }

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out));
    es_set_prefill_nvfp4_enabled(prev_nvfp4);
}

void proof_moe_spec_budget_monotonicity(const TestArgs& args, int& fails) {
    const int32_t rows = 8;
    const int32_t top_k = 6;
    const int32_t stride = top_k + 1;  // slot top_k is shared expert (num_experts)
    const int32_t num_experts = 64;

    Xorshift32 rng(0x5B001u);
    std::vector<int32_t> h_ids((size_t)rows * stride);
    std::vector<float> h_wts((size_t)rows * stride);

    // Construct routing assignments with > 20 unique experts across the 8 rows
    // and strictly distinct aggregate expert weights so top-B set is uniquely defined.
    std::vector<double> agg_w((size_t)num_experts, 0.0);
    for (int32_t r = 0; r < rows; ++r) {
        std::set<int32_t> used;
        float sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t eid = (r * 3 + k * 7) % num_experts;
            while (used.count(eid)) eid = (eid + 1) % num_experts;
            used.insert(eid);
            h_ids[(size_t)r * stride + k] = eid;
            float w = 0.05f + 0.02f * (float)(k + 1) + 0.0013f * (float)eid + rng.next_f32(0.0f, 0.01f);
            h_wts[(size_t)r * stride + k] = w;
            sum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) {
            h_wts[(size_t)r * stride + k] /= sum;
            agg_w[(size_t)h_ids[(size_t)r * stride + k]] += (double)h_wts[(size_t)r * stride + k];
        }
        // Shared expert slot must remain untouched.
        h_ids[(size_t)r * stride + top_k] = num_experts;
        h_wts[(size_t)r * stride + top_k] = 0.42f + 0.01f * (float)r;
    }

    // Row 0's top_k experts are always pinned (lossless verification anchor);
    // remaining experts are ranked by aggregate weight up to budget_b (>= top_k).
    std::set<int32_t> row0_pinned;
    for (int32_t k = 0; k < top_k; ++k) row0_pinned.insert(h_ids[k]);
    std::vector<std::pair<double, int32_t>> ranked_nonpinned;
    for (int32_t e = 0; e < num_experts; ++e) {
        if (agg_w[e] > 0.0 && !row0_pinned.count(e)) ranked_nonpinned.push_back({agg_w[e], e});
    }
    std::sort(ranked_nonpinned.begin(), ranked_nonpinned.end(),
              [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                  return a.first > b.first;
              });

    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));

    const int32_t budgets[3] = {8, 12, 16};
    std::set<int32_t> kept_sets[3];
    bool all_ok = true;
    float us_out = 0.0f;
    float worst_card_excess = 0.0f;

    for (int bi = 0; bi < 3; ++bi) {
        const int32_t B = budgets[bi];
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        if (bi == 1) {
            CudaTimer timer;
            us_out = timer.measure_us([&]() {
                CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
                ES_CHECK(es_moe_spec_budget_f32(d_ids, d_wts, rows, stride, top_k, num_experts, B, nullptr));
            }, args.warmup, args.iters);
        } else {
            ES_CHECK(es_moe_spec_budget_f32(d_ids, d_wts, rows, stride, top_k, num_experts, B, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<int32_t> out_ids(h_ids.size());
        std::vector<float> out_wts(h_wts.size());
        CUDA_CHECK(cudaMemcpy(out_ids.data(), d_ids, out_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_wts.data(), d_wts, out_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int32_t r = 0; r < rows; ++r) {
            // Shared slot untouched
            if (out_ids[(size_t)r * stride + top_k] != num_experts ||
                std::fabs(out_wts[(size_t)r * stride + top_k] - h_wts[(size_t)r * stride + top_k]) > 1e-6f) {
                all_ok = false;
            }
            for (int32_t k = 0; k < top_k; ++k) {
                int32_t eid = out_ids[(size_t)r * stride + k];
                float w = out_wts[(size_t)r * stride + k];
                if (eid >= 0) {
                    if (eid >= num_experts || w < 0.0f) all_ok = false;
                    kept_sets[bi].insert(eid);
                } else {
                    if (eid != -1 || w != 0.0f) all_ok = false;
                }
            }
        }

        // Exact cardinality <= B
        if ((int32_t)kept_sets[bi].size() > B) {
            all_ok = false;
            worst_card_excess = std::max(worst_card_excess, (float)((int32_t)kept_sets[bi].size() - B));
        }
        // Expected set: all row-0 pinned experts + top (B - pinned) remaining experts by aggregate weight
        std::set<int32_t> expected_kept = row0_pinned;
        const int32_t rem = std::max<int32_t>(0, B - (int32_t)row0_pinned.size());
        const int32_t lim = std::min<int32_t>(rem, (int32_t)ranked_nonpinned.size());
        for (int32_t i = 0; i < lim; ++i) expected_kept.insert(ranked_nonpinned[i].second);
        if (kept_sets[bi] != expected_kept) {
            all_ok = false;
        }
    }

    // Strict monotonicity: kept(B=8) subset of kept(B=12) subset of kept(B=16)
    for (int32_t e : kept_sets[0]) {
        if (!kept_sets[1].count(e)) all_ok = false;
    }
    for (int32_t e : kept_sets[1]) {
        if (!kept_sets[2].count(e)) all_ok = false;
    }

    report_case("moe_spec_budget_cardinality_monotonicity", all_ok,
                worst_card_excess, (float)kept_sets[0].size(), us_out, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
}

void proof_moe_lda_prune_rms_preservation(const TestArgs& args, int& fails) {
    const int prev_lda = es_get_moe_lda_enabled();
    const int32_t rows = 64;
    const int32_t hidden_dim = 512;
    const int32_t num_experts = 128;
    const int32_t top_k = 10;
    const float conf_thresh = 0.90f;

    Xorshift32 rng(0x5DA01u);
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<half> h_gate((size_t)num_experts * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.55f, 0.55f);
    fill_rand_f16(h_gate, rng, -0.55f, 0.55f);

    half *d_hidden = nullptr, *d_gate = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)rows * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, (size_t)rows * top_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));

    std::vector<int32_t> ids_full((size_t)rows * top_k), ids_l1((size_t)rows * top_k), ids_lda((size_t)rows * top_k);
    std::vector<float> wts_full((size_t)rows * top_k), wts_l1((size_t)rows * top_k), wts_lda((size_t)rows * top_k);

    // 1. Unpruned full top-k
    ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                             rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
    CUDA_CHECK(cudaMemcpy(ids_full.data(), d_ids, ids_full.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_full.data(), d_wts, wts_full.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 2. L1-renormalized pruning (LDA OFF)
    es_set_moe_lda_enabled(0);
    ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                             rows, hidden_dim, num_experts, top_k, conf_thresh, nullptr));
    CUDA_CHECK(cudaMemcpy(ids_l1.data(), d_ids, ids_l1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_l1.data(), d_wts, wts_l1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 3. LDA L2-norm-preserving pruning (LDA ON)
    es_set_moe_lda_enabled(1);
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                                 rows, hidden_dim, num_experts, top_k, conf_thresh, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(ids_lda.data(), d_ids, ids_lda.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_lda.data(), d_wts, wts_lda.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Synthesize orthonormal/uncorrelated zero-mean unit-variance expert outputs [num_experts, D_out]
    const int32_t D_out = 512;
    std::vector<float> exp_out((size_t)num_experts * D_out);
    for (int32_t e = 0; e < num_experts; ++e) {
        double mean = 0.0;
        for (int32_t d = 0; d < D_out; ++d) {
            float v = rng.next_f32(-1.0f, 1.0f);
            exp_out[(size_t)e * D_out + d] = v;
            mean += v;
        }
        mean /= (double)D_out;
        double var = 0.0;
        for (int32_t d = 0; d < D_out; ++d) {
            exp_out[(size_t)e * D_out + d] -= (float)mean;
            var += (double)exp_out[(size_t)e * D_out + d] * (double)exp_out[(size_t)e * D_out + d];
        }
        float inv_std = 1.0f / std::sqrt((float)(var / (double)D_out) + 1e-12f);
        for (int32_t d = 0; d < D_out; ++d) exp_out[(size_t)e * D_out + d] *= inv_std;
    }

    int32_t pruned_slots = 0;
    bool clean = true;
    double max_l2_weight_err = 0.0;
    double sq_full = 0.0, sq_l1 = 0.0, sq_lda = 0.0;
    std::vector<float> y_full(D_out), y_l1(D_out), y_lda(D_out);

    for (int32_t r = 0; r < rows; ++r) {
        std::fill(y_full.begin(), y_full.end(), 0.0f);
        std::fill(y_l1.begin(), y_l1.end(), 0.0f);
        std::fill(y_lda.begin(), y_lda.end(), 0.0f);
        double l2_full = 0.0, l2_lda = 0.0;
        for (int32_t k = 0; k < top_k; ++k) {
            size_t idx = (size_t)r * top_k + k;
            int32_t ef = ids_full[idx];
            float wf = wts_full[idx];
            l2_full += (double)wf * (double)wf;
            const float* evf = exp_out.data() + (size_t)ef * D_out;
            for (int32_t d = 0; d < D_out; ++d) y_full[d] += wf * evf[d];

            int32_t el = ids_l1[idx];
            float wl = wts_l1[idx];
            if (el >= 0) {
                const float* evl = exp_out.data() + (size_t)el * D_out;
                for (int32_t d = 0; d < D_out; ++d) y_l1[d] += wl * evl[d];
            } else if (wl != 0.0f) {
                clean = false;
            }

            int32_t ea = ids_lda[idx];
            float wa = wts_lda[idx];
            if (ea != el) clean = false;
            if (ea >= 0) {
                l2_lda += (double)wa * (double)wa;
                const float* eva = exp_out.data() + (size_t)ea * D_out;
                for (int32_t d = 0; d < D_out; ++d) y_lda[d] += wa * eva[d];
            } else {
                ++pruned_slots;
                if (ea != -1 || wa != 0.0f) clean = false;
            }
        }
        max_l2_weight_err = std::max(max_l2_weight_err,
                                     std::fabs(std::sqrt(l2_lda) - std::sqrt(l2_full)) / (std::sqrt(l2_full) + 1e-12));
        for (int32_t d = 0; d < D_out; ++d) {
            sq_full += (double)y_full[d] * (double)y_full[d];
            sq_l1 += (double)y_l1[d] * (double)y_l1[d];
            sq_lda += (double)y_lda[d] * (double)y_lda[d];
        }
    }

    const double rms_full = std::sqrt(sq_full / ((double)rows * D_out));
    const double rms_l1 = std::sqrt(sq_l1 / ((double)rows * D_out));
    const double rms_lda = std::sqrt(sq_lda / ((double)rows * D_out));
    const double l1_rel_err = std::fabs(rms_l1 - rms_full) / (rms_full + 1e-12);
    const double lda_rel_err = std::fabs(rms_lda - rms_full) / (rms_full + 1e-12);

    bool pass = (pruned_slots > 0) && clean &&
                (max_l2_weight_err < 1e-4) && (lda_rel_err < 0.02) && (lda_rel_err < l1_rel_err);
    report_case("moe_lda_prune_rms_preservation", pass,
                (float)lda_rel_err, (float)l1_rel_err, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    es_set_moe_lda_enabled(prev_lda);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fails = 0;

    std::printf("=== First-Principles Math Proofs: GEMV, EXL3 Hadamard & MoE (%s) ===\n",
                args.bench ? "bench" : "quick");

    // 1. FWHT-128 & EXL3 Hadamard Orthonormality / Parseval / Involution
    proof_fwht128_parseval_and_involution(fails);
    proof_exl3_gpu_had_parseval_and_involution(args, fails);

    // 2. GEMV Linearity, Superposition, Zero-Input & Basis-Impulse Recovery
    proof_gemv_dense_laws(args, fails);
    proof_gemv_dense_dual_laws(args, fails);
    proof_gemv_exl3_had_laws(3, args, fails);
    proof_gemv_exl3_had_laws(4, args, fails);
    proof_gemv_exl3_nvfp4_prefill_blackwell(args, fails);
    proof_gemv_exl3_had_dual_laws(args, fails);
    proof_gemv_exl3_had_qkv_laws(args, fails);
    proof_gemv_nvfp4_laws(args, fails);

    // 3. MoE Routing Mathematical Laws (rows=1 decode & rows=64 prefill)
    proof_moe_routing_laws(1, false, args, fails);
    proof_moe_routing_laws(64, false, args, fails);
    proof_moe_routing_laws(1, true, args, fails);
    proof_moe_routing_laws(64, true, args, fails);

    // 4. MoE Expert Convex-Combination, Invariance, Spec-Budget & LDA Pruning Laws
    MoeExpertsFixture fx;
    fx.init(256, 128, 16, 4, 0x4E042u);
    proof_moe_experts_algebraic_laws(fx, 1, args, fails);
    proof_moe_experts_algebraic_laws(fx, 64, args, fails);
    fx.destroy();

    proof_moe_spec_budget_monotonicity(args, fails);
    proof_moe_lda_prune_rms_preservation(args, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
