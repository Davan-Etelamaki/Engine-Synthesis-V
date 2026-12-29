// Scope: First-principles math proofs for RoPE, RMSNorm, SwiGLU/residual laws, sampler invariants, and EG2 GEMV.
// Targets: es_rope_*, es_rmsnorm_*, es_swiglu_f16, es_apply_{logit_bias,token_bitmask}_f32, es_eg2_*, es_gemv_exl3_had.
// Invariants: rotational equivariance, norm homogeneity, SwiGLU scaling, sampler monotonicity, Law 33, sabotage, roofline.
#include "es_kernels/eg2.h"
#include "es_kernels/gemv.h"
#include "es_kernels/ops.h"
#include "test_common.cuh"
#include "exl3_ref.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

void test_rope_theorems(const TestArgs& args, int& fails) {
    // --- 2a. es_rope_yarn_f16: L2 norm preservation + relative-position inner product ---
    {
        const int num_q = 4;
        const int num_kv = 2;
        const int hd = 128;
        const int rot_dim = 128;
        const int32_t pos_list[4] = {0, 7, 131, 4095};
        const int rows_norm = 4;

        Xorshift32 rng(0x66001122u);
        std::vector<half> h_q0((size_t)num_q * hd), h_k0((size_t)num_kv * hd);
        fill_rand_f16(h_q0, rng, -1.0f, 1.0f);
        fill_rand_f16(h_k0, rng, -1.0f, 1.0f);

        std::vector<half> h_q((size_t)rows_norm * num_q * hd);
        std::vector<half> h_k((size_t)rows_norm * num_kv * hd);
        for (int r = 0; r < rows_norm; ++r) {
            std::memcpy(h_q.data() + (size_t)r * num_q * hd, h_q0.data(), h_q0.size() * sizeof(half));
            std::memcpy(h_k.data() + (size_t)r * num_kv * hd, h_k0.data(), h_k0.size() * sizeof(half));
        }

        half *d_q = nullptr, *d_k = nullptr;
        int32_t* d_pos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(pos_list)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, pos_list, sizeof(pos_list), cudaMemcpyHostToDevice));

        ES_CHECK(es_rope_yarn_f16(
            d_q, d_k, d_pos, rows_norm, num_q, num_kv, hd, rot_dim,
            10000.0f, 1.0f, 1.0f, 32.0f, 1.0f, 4096, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> out_q(h_q.size()), out_k(h_k.size());
        CUDA_CHECK(cudaMemcpy(out_q.data(), d_q, out_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_k.data(), d_k, out_k.size() * sizeof(half), cudaMemcpyDeviceToHost));

        float max_norm_err = 0.0f;
        for (int r = 0; r < rows_norm; ++r) {
            for (int h = 0; h < num_q; ++h) {
                double n0 = 0.0, n1 = 0.0;
                for (int i = 0; i < hd; ++i) {
                    float a = f16_to_f32(h_q0[(size_t)h * hd + i]);
                    float b = f16_to_f32(out_q[((size_t)r * num_q + h) * hd + i]);
                    n0 += (double)a * a;
                    n1 += (double)b * b;
                }
                float err = (float)std::fabs(std::sqrt(n1) - std::sqrt(n0));
                if (err > max_norm_err) max_norm_err = err;
            }
            for (int h = 0; h < num_kv; ++h) {
                double n0 = 0.0, n1 = 0.0;
                for (int i = 0; i < hd; ++i) {
                    float a = f16_to_f32(h_k0[(size_t)h * hd + i]);
                    float b = f16_to_f32(out_k[((size_t)r * num_kv + h) * hd + i]);
                    n0 += (double)a * a;
                    n1 += (double)b * b;
                }
                float err = (float)std::fabs(std::sqrt(n1) - std::sqrt(n0));
                if (err > max_norm_err) max_norm_err = err;
            }
        }
        bool pass_norm = (max_norm_err < 5e-3f);
        report_case("rope_yarn_f16_norm_preserve", pass_norm, max_norm_err, 0.0f, 0.0f, 0.0, 0.0, fails);

        // Relative-position inner product: <R_m q, R_n k> == <R_{m-n} q, k> for m - n = 7
        const int32_t m_pos[4] = {7, 10, 138, 4095};
        const int32_t n_pos[4] = {0, 3, 131, 4088};

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, m_pos, sizeof(m_pos), cudaMemcpyHostToDevice));
        ES_CHECK(es_rope_yarn_f16(
            d_q, nullptr, d_pos, 4, num_q, 0, hd, rot_dim,
            10000.0f, 1.0f, 1.0f, 32.0f, 1.0f, 4096, nullptr));

        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, n_pos, sizeof(n_pos), cudaMemcpyHostToDevice));
        ES_CHECK(es_rope_yarn_f16(
            d_k, nullptr, d_pos, 4, num_kv, 0, hd, rot_dim,
            10000.0f, 1.0f, 1.0f, 32.0f, 1.0f, 4096, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(out_q.data(), d_q, out_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_k.data(), d_k, out_k.size() * sizeof(half), cudaMemcpyDeviceToHost));

        float max_ip_err = 0.0f;
        for (int h = 0; h < num_kv; ++h) {
            double ref_dot = 0.0;
            for (int i = 0; i < hd; ++i) {
                ref_dot += (double)f16_to_f32(out_q[(size_t)h * hd + i]) *
                           (double)f16_to_f32(h_k0[(size_t)h * hd + i]);  // R_7 q . R_0 k
            }
            for (int r = 1; r < 4; ++r) {
                double dot = 0.0;
                for (int i = 0; i < hd; ++i) {
                    dot += (double)f16_to_f32(out_q[((size_t)r * num_q + h) * hd + i]) *
                           (double)f16_to_f32(out_k[((size_t)r * num_kv + h) * hd + i]);
                }
                float err = (float)std::fabs(dot - ref_dot);
                if (err > max_ip_err) max_ip_err = err;
            }
        }
        bool pass_ip = (max_ip_err < 2e-2f);
        report_case("rope_yarn_f16_rel_pos_invariance", pass_ip, max_ip_err, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_pos));
    }

    // --- 2b. es_eg2_rope_f32: exact FP32 L2 norm + relative-position invariance ---
    {
        const int seq_len = 4096;
        const int n_heads = 4;
        const int hd = 64;
        const float theta = 10000.0f;
        const size_t total = (size_t)seq_len * n_heads * hd;

        Xorshift32 rng(0x66003344u);
        std::vector<float> base_q((size_t)n_heads * hd), base_k((size_t)n_heads * hd);
        fill_rand_f32(base_q, rng, -1.0f, 1.0f);
        fill_rand_f32(base_k, rng, -1.0f, 1.0f);

        std::vector<float> h_q(total), h_k(total);
        for (int p = 0; p < seq_len; ++p) {
            std::memcpy(h_q.data() + (size_t)p * n_heads * hd, base_q.data(), base_q.size() * sizeof(float));
            std::memcpy(h_k.data() + (size_t)p * n_heads * hd, base_k.data(), base_k.size() * sizeof(float));
        }

        float *d_q = nullptr, *d_k = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, total * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), total * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), total * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK((es_status_t)es_eg2_rope_f32(d_q, seq_len, n_heads, hd, theta, nullptr));
        ES_CHECK((es_status_t)es_eg2_rope_f32(d_k, seq_len, n_heads, hd, theta, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        CudaTimer timer;
        float us = 0.0f;
        if (args.bench) {
            us = timer.measure_us([&]() {
                ES_CHECK((es_status_t)es_eg2_rope_f32(d_q, seq_len, n_heads, hd, theta, nullptr));
            }, args.warmup, args.iters);
            // Restore rotated d_q for verification
            CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), total * sizeof(float), cudaMemcpyHostToDevice));
            ES_CHECK((es_status_t)es_eg2_rope_f32(d_q, seq_len, n_heads, hd, theta, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<float> out_q(total), out_k(total);
        CUDA_CHECK(cudaMemcpy(out_q.data(), d_q, total * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_k.data(), d_k, total * sizeof(float), cudaMemcpyDeviceToHost));

        const int check_pos[4] = {0, 7, 131, 4095};
        float max_norm_err = 0.0f;
        for (int pi = 0; pi < 4; ++pi) {
            int p = check_pos[pi];
            for (int h = 0; h < n_heads; ++h) {
                double n0 = 0.0, n1 = 0.0;
                for (int i = 0; i < hd; ++i) {
                    float a = base_q[(size_t)h * hd + i];
                    float b = out_q[((size_t)p * n_heads + h) * hd + i];
                    n0 += (double)a * a;
                    n1 += (double)b * b;
                }
                float err = (float)std::fabs(std::sqrt(n1) - std::sqrt(n0));
                if (err > max_norm_err) max_norm_err = err;
            }
        }

        const int m_list[3] = {10, 138, 4095};
        const int n_list[3] = {3, 131, 4088};
        float max_ip_err = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            double ref_dot = 0.0;
            for (int i = 0; i < hd; ++i) {
                ref_dot += (double)out_q[((size_t)7 * n_heads + h) * hd + i] *
                           (double)base_k[(size_t)h * hd + i];
            }
            for (int k = 0; k < 3; ++k) {
                double dot = 0.0;
                for (int i = 0; i < hd; ++i) {
                    dot += (double)out_q[((size_t)m_list[k] * n_heads + h) * hd + i] *
                           (double)out_k[((size_t)n_list[k] * n_heads + h) * hd + i];
                }
                float err = (float)std::fabs(dot - ref_dot);
                if (err > max_ip_err) max_ip_err = err;
            }
        }
        bool pass = (max_norm_err < 1e-5f) && (max_ip_err < 2e-4f);
        report_case("eg2_rope_f32_norm_and_rel_pos", pass,
                    std::max(max_norm_err, max_ip_err), 0.0f, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
    }
}

// ============================================================================
// 3. RMSNorm Positive Scale-Invariance & Unit-RMS Theorem
// ============================================================================

void test_rmsnorm_theorems(int& fails) {
    const float alphas[3] = {0.25f, 3.5f, 16.0f};
    const float eps = 1e-6f;

    // --- 3a. es_rmsnorm_f16 ---
    {
        const int rows = 8;
        const int dim = 256;
        Xorshift32 rng(0x77001122u);

        std::vector<half> h_x((size_t)rows * dim), h_w((size_t)dim);
        std::vector<half> h_ones((size_t)dim, f32_to_f16(1.0f));
        fill_rand_f16(h_x, rng, -1.5f, 1.5f);
        fill_rand_f16(h_w, rng, 0.5f, 1.5f);

        half *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_x.size() * sizeof(half)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_rmsnorm_f16(d_x, d_w, nullptr, d_out, rows, dim, eps, 0, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> base_out(h_x.size());
        CUDA_CHECK(cudaMemcpy(base_out.data(), d_out, base_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> base_f(base_out.size());
        for (size_t i = 0; i < base_out.size(); ++i) base_f[i] = f16_to_f32(base_out[i]);

        float max_scale_err = 0.0f;
        for (int ai = 0; ai < 3; ++ai) {
            std::vector<half> h_xs(h_x.size());
            for (size_t i = 0; i < h_x.size(); ++i) h_xs[i] = f32_to_f16(f16_to_f32(h_x[i]) * alphas[ai]);
            CUDA_CHECK(cudaMemcpy(d_x, h_xs.data(), h_xs.size() * sizeof(half), cudaMemcpyHostToDevice));
            ES_CHECK(es_rmsnorm_f16(d_x, d_w, nullptr, d_out, rows, dim, eps, 0, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> scaled_out(h_x.size());
            CUDA_CHECK(cudaMemcpy(scaled_out.data(), d_out, scaled_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats e = compute_err_f16(scaled_out.data(), base_f.data(), base_f.size());
            if (e.max_abs > max_scale_err) max_scale_err = e.max_abs;
        }

        // Unit-RMS check with w = 1
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_ones.data(), h_ones.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_rmsnorm_f16(d_x, d_w, nullptr, d_out, rows, dim, eps, 0, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> unit_out(h_x.size());
        CUDA_CHECK(cudaMemcpy(unit_out.data(), d_out, unit_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

        float max_rms_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int c = 0; c < dim; ++c) {
                float v = f16_to_f32(unit_out[(size_t)r * dim + c]);
                sq += (double)v * v;
            }
            float rms = (float)std::sqrt(sq / (double)dim);
            float err = std::fabs(rms - 1.0f);
            if (err > max_rms_err) max_rms_err = err;
        }

        bool pass = (max_scale_err < 5e-3f) && (max_rms_err < 2e-3f);
        report_case("rmsnorm_f16_scale_inv_and_unit_rms", pass,
                    std::max(max_scale_err, max_rms_err), 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
    }

    // --- 3b. es_rmsnorm_per_head_f16 ---
    {
        const int rows = 4;
        const int n_heads = 8;
        const int hd = 128;
        const size_t n = (size_t)rows * n_heads * hd;
        Xorshift32 rng(0x77003344u);

        std::vector<half> h_x(n), h_w((size_t)hd), h_ones((size_t)hd, f32_to_f16(1.0f));
        fill_rand_f16(h_x, rng, -1.5f, 1.5f);
        fill_rand_f16(h_w, rng, 0.5f, 1.5f);

        half *d_x = nullptr, *d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, (size_t)hd * sizeof(half)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), (size_t)hd * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_rmsnorm_per_head_f16(d_x, d_w, rows, n_heads, hd, eps, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> base_out(n);
        CUDA_CHECK(cudaMemcpy(base_out.data(), d_x, n * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> base_f(n);
        for (size_t i = 0; i < n; ++i) base_f[i] = f16_to_f32(base_out[i]);

        float max_scale_err = 0.0f;
        for (int ai = 0; ai < 3; ++ai) {
            std::vector<half> h_xs(n);
            for (size_t i = 0; i < n; ++i) h_xs[i] = f32_to_f16(f16_to_f32(h_x[i]) * alphas[ai]);
            CUDA_CHECK(cudaMemcpy(d_x, h_xs.data(), n * sizeof(half), cudaMemcpyHostToDevice));
            ES_CHECK(es_rmsnorm_per_head_f16(d_x, d_w, rows, n_heads, hd, eps, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> scaled_out(n);
            CUDA_CHECK(cudaMemcpy(scaled_out.data(), d_x, n * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats e = compute_err_f16(scaled_out.data(), base_f.data(), n);
            if (e.max_abs > max_scale_err) max_scale_err = e.max_abs;
        }

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_ones.data(), (size_t)hd * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_rmsnorm_per_head_f16(d_x, d_w, rows, n_heads, hd, eps, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> unit_out(n);
        CUDA_CHECK(cudaMemcpy(unit_out.data(), d_x, n * sizeof(half), cudaMemcpyDeviceToHost));

        float max_rms_err = 0.0f;
        for (int slice = 0; slice < rows * n_heads; ++slice) {
            double sq = 0.0;
            for (int c = 0; c < hd; ++c) {
                float v = f16_to_f32(unit_out[(size_t)slice * hd + c]);
                sq += (double)v * v;
            }
            float err = std::fabs((float)std::sqrt(sq / (double)hd) - 1.0f);
            if (err > max_rms_err) max_rms_err = err;
        }

        bool pass = (max_scale_err < 5e-3f) && (max_rms_err < 2e-3f);
        report_case("rmsnorm_per_head_f16_scale_unit_rms", pass,
                    std::max(max_scale_err, max_rms_err), 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
    }

    // --- 3c. es_eg2_rmsnorm_f32 (Gemma unit-offset +1) ---
    {
        const int rows = 8;
        const int dim = 768;
        const size_t n = (size_t)rows * dim;
        Xorshift32 rng(0x77005566u);

        std::vector<float> h_x(n), h_w((size_t)dim), h_zeros((size_t)dim, 0.0f);
        fill_rand_f32(h_x, rng, -2.0f, 2.0f);
        fill_rand_f32(h_w, rng, -0.3f, 0.5f);

        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, (size_t)dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), (size_t)dim * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK((es_status_t)es_eg2_rmsnorm_f32(d_x, d_w, d_out, rows, dim, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> base_out(n);
        CUDA_CHECK(cudaMemcpy(base_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

        float max_scale_err = 0.0f;
        for (int ai = 0; ai < 3; ++ai) {
            std::vector<float> h_xs(n);
            for (size_t i = 0; i < n; ++i) h_xs[i] = h_x[i] * alphas[ai];
            CUDA_CHECK(cudaMemcpy(d_x, h_xs.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            ES_CHECK((es_status_t)es_eg2_rmsnorm_f32(d_x, d_w, d_out, rows, dim, eps, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> scaled_out(n);
            CUDA_CHECK(cudaMemcpy(scaled_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats e = compute_err_f32(scaled_out.data(), base_out.data(), n);
            if (e.max_abs > max_scale_err) max_scale_err = e.max_abs;
        }

        // Unit weight for Gemma +1 offset is w = 0.0f (1 + w == 1.0f)
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_zeros.data(), (size_t)dim * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK((es_status_t)es_eg2_rmsnorm_f32(d_x, d_w, d_out, rows, dim, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> unit_out(n);
        CUDA_CHECK(cudaMemcpy(unit_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

        float max_rms_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int c = 0; c < dim; ++c) {
                float v = unit_out[(size_t)r * dim + c];
                sq += (double)v * v;
            }
            float err = std::fabs((float)std::sqrt(sq / (double)dim) - 1.0f);
            if (err > max_rms_err) max_rms_err = err;
        }

        bool pass = (max_scale_err < 5e-5f) && (max_rms_err < 1e-5f);
        report_case("eg2_rmsnorm_f32_scale_inv_unit_rms", pass,
                    std::max(max_scale_err, max_rms_err), 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
    }
}

// ============================================================================
// 4. SwiGLU & Residual Algebraic Laws
// ============================================================================

void test_swiglu_and_residual_laws(int& fails) {
    // --- 4a. es_swiglu_f16 ---
    {
        const int rows = 4;
        const int dim = 256;
        const size_t n = (size_t)rows * dim;
        Xorshift32 rng(0x88001122u);

        std::vector<half> h_g(n), h_u(n), h_zero(n, f32_to_f16(0.0f));
        fill_rand_f16(h_g, rng, -2.0f, 2.0f);
        fill_rand_f16(h_u, rng, -1.5f, 1.5f);

        half *d_g = nullptr, *d_u = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_g, n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_u, n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(half)));

        // SwiGLU(0, u) == 0
        CUDA_CHECK(cudaMemcpy(d_g, h_zero.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_swiglu_f16(d_g, d_u, d_out, rows, dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> out_z1(n);
        CUDA_CHECK(cudaMemcpy(out_z1.data(), d_out, n * sizeof(half), cudaMemcpyDeviceToHost));
        float z1_err = 0.0f;
        for (size_t i = 0; i < n; ++i) z1_err = std::max(z1_err, std::fabs(f16_to_f32(out_z1[i])));

        // SwiGLU(g, 0) == 0
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, h_zero.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_swiglu_f16(d_g, d_u, d_out, rows, dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> out_z2(n);
        CUDA_CHECK(cudaMemcpy(out_z2.data(), d_out, n * sizeof(half), cudaMemcpyDeviceToHost));
        float z2_err = 0.0f;
        for (size_t i = 0; i < n; ++i) z2_err = std::max(z2_err, std::fabs(f16_to_f32(out_z2[i])));

        // Homogeneity in u: SwiGLU(g, alpha * u) == alpha * SwiGLU(g, u)
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_swiglu_f16(d_g, d_u, d_out, rows, dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> out_base(n);
        CUDA_CHECK(cudaMemcpy(out_base.data(), d_out, n * sizeof(half), cudaMemcpyDeviceToHost));

        const float alphas[3] = {-2.0f, 0.5f, 3.0f};
        float max_hom_err = 0.0f;
        for (int ai = 0; ai < 3; ++ai) {
            std::vector<half> h_us(n);
            std::vector<float> expected(n);
            for (size_t i = 0; i < n; ++i) {
                h_us[i] = f32_to_f16(f16_to_f32(h_u[i]) * alphas[ai]);
                expected[i] = f16_to_f32(out_base[i]) * alphas[ai];
            }
            CUDA_CHECK(cudaMemcpy(d_u, h_us.data(), n * sizeof(half), cudaMemcpyHostToDevice));
            ES_CHECK(es_swiglu_f16(d_g, d_u, d_out, rows, dim, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> out_s(n);
            CUDA_CHECK(cudaMemcpy(out_s.data(), d_out, n * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats e = compute_err_f16(out_s.data(), expected.data(), n);
            max_hom_err = std::max(max_hom_err, e.max_abs);
        }

        // Asymptotic limits: SwiGLU(+10, 1) ~ 10, SwiGLU(-10, 1) ~ 0
        std::vector<half> h_asym_g(16), h_asym_u(16, f32_to_f16(1.0f));
        for (int i = 0; i < 8; ++i) h_asym_g[i] = f32_to_f16(10.0f);
        for (int i = 8; i < 16; ++i) h_asym_g[i] = f32_to_f16(-10.0f);
        CUDA_CHECK(cudaMemcpy(d_g, h_asym_g.data(), 16 * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, h_asym_u.data(), 16 * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_swiglu_f16(d_g, d_u, d_out, 1, 16, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> out_asym(16);
        CUDA_CHECK(cudaMemcpy(out_asym.data(), d_out, 16 * sizeof(half), cudaMemcpyDeviceToHost));

        float asym_err = 0.0f;
        for (int i = 0; i < 8; ++i) asym_err = std::max(asym_err, std::fabs(f16_to_f32(out_asym[i]) - 10.0f));
        for (int i = 8; i < 16; ++i) asym_err = std::max(asym_err, std::fabs(f16_to_f32(out_asym[i])));

        bool pass = (z1_err == 0.0f) && (z2_err == 0.0f) && (max_hom_err < 1e-2f) && (asym_err < 1e-2f);
        report_case("swiglu_f16_zero_homog_asymptotic", pass,
                    std::max({z1_err, z2_err, max_hom_err, asym_err}), 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_g));
        CUDA_CHECK(cudaFree(d_u));
        CUDA_CHECK(cudaFree(d_out));
    }

    // --- 4b. es_residual_add_f16: bit-exact commutativity + zero identity ---
    {
        const int elems = 4099;  // exercises both vec8 and tail
        Xorshift32 rng(0x88003344u);
        std::vector<half> h_a((size_t)elems), h_b((size_t)elems), h_zero((size_t)elems, f32_to_f16(0.0f));
        fill_rand_f16(h_a, rng, -5.0f, 5.0f);
        fill_rand_f16(h_b, rng, -5.0f, 5.0f);

        half *d_ab = nullptr, *d_ba = nullptr, *d_az = nullptr, *d_src = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ab, (size_t)elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ba, (size_t)elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_az, (size_t)elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_src, (size_t)elems * sizeof(half)));

        // a + b
        CUDA_CHECK(cudaMemcpy(d_ab, h_a.data(), (size_t)elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_src, h_b.data(), (size_t)elems * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_residual_add_f16(d_ab, d_src, elems, nullptr));

        // b + a
        CUDA_CHECK(cudaMemcpy(d_ba, h_b.data(), (size_t)elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_src, h_a.data(), (size_t)elems * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_residual_add_f16(d_ba, d_src, elems, nullptr));

        // a + 0
        CUDA_CHECK(cudaMemcpy(d_az, h_a.data(), (size_t)elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_src, h_zero.data(), (size_t)elems * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_residual_add_f16(d_az, d_src, elems, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_ab((size_t)elems), got_ba((size_t)elems), got_az((size_t)elems);
        CUDA_CHECK(cudaMemcpy(got_ab.data(), d_ab, (size_t)elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ba.data(), d_ba, (size_t)elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_az.data(), d_az, (size_t)elems * sizeof(half), cudaMemcpyDeviceToHost));

        bool comm_exact = (std::memcmp(got_ab.data(), got_ba.data(), (size_t)elems * sizeof(half)) == 0);
        bool zero_exact = (std::memcmp(got_az.data(), h_a.data(), (size_t)elems * sizeof(half)) == 0);
        bool pass = comm_exact && zero_exact;
        report_case("residual_add_f16_comm_and_zero_exact", pass, pass ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_ab));
        CUDA_CHECK(cudaFree(d_ba));
        CUDA_CHECK(cudaFree(d_az));
        CUDA_CHECK(cudaFree(d_src));
    }
}

// ============================================================================
// 5. Sampler Mathematical Invariants
// ============================================================================

void test_sampler_invariants(const TestArgs& args, int& fails) {
    // --- 5a. Greedy argmax shift & positive-scale invariance ---
    {
        const int bsz = 4;
        const int vocab = 8192;
        Xorshift32 rng(0x99001122u);

        std::vector<float> h_logits((size_t)bsz * vocab);
        fill_rand_f32(h_logits, rng, -5.0f, 5.0f);
        const int32_t expected_arg[4] = {17, 4095, 6123, 8191};
        for (int b = 0; b < bsz; ++b) {
            h_logits[(size_t)b * vocab + expected_arg[b]] = 8.5f + 0.1f * (float)b;
        }

        float* d_logits = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));

        bool ok = true;
        auto check_greedy = [&](const std::vector<float>& z) {
            CUDA_CHECK(cudaMemcpy(d_logits, z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice));
            ES_CHECK(es_sample_top_k_p(
                d_logits, nullptr, nullptr, d_tok, nullptr,
                bsz, vocab, 0, 0.0f, 0, 1.0f, 1.0f, 0.0f, 0.0f, 42ULL, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> got((size_t)bsz);
            CUDA_CHECK(cudaMemcpy(got.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int b = 0; b < bsz; ++b) {
                if (got[b] != expected_arg[b]) ok = false;
            }
        };

        check_greedy(h_logits);
        const float shifts[3] = {-100.0f, 42.5f, 1000.0f};
        for (int si = 0; si < 3; ++si) {
            std::vector<float> zs(h_logits.size());
            for (size_t i = 0; i < h_logits.size(); ++i) zs[i] = h_logits[i] + shifts[si];
            check_greedy(zs);
        }
        const float scales[3] = {0.01f, 3.7f, 100.0f};
        for (int si = 0; si < 3; ++si) {
            std::vector<float> zs(h_logits.size());
            for (size_t i = 0; i < h_logits.size(); ++i) zs[i] = h_logits[i] * scales[si];
            check_greedy(zs);
        }

        // Also check es_sample_top_k_p_raw_f16 greedy shift/scale invariance
        half* d_logits_f16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)vocab * sizeof(half)));
        const float f16_shifts[2] = {-5.0f, 5.0f};
        for (int si = 0; si < 2; ++si) {
            std::vector<half> z16((size_t)vocab);
            for (int v = 0; v < vocab; ++v) z16[v] = f32_to_f16(h_logits[v] + f16_shifts[si]);
            CUDA_CHECK(cudaMemcpy(d_logits_f16, z16.data(), (size_t)vocab * sizeof(half), cudaMemcpyHostToDevice));
            ES_CHECK(es_sample_top_k_p_raw_f16(d_logits_f16, vocab, 0.0f, 0, 1.0f, 42ULL, d_tok, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            int32_t tok = -1;
            CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (tok != expected_arg[0]) ok = false;
        }
        const float f16_scales[2] = {0.25f, 4.0f};
        for (int si = 0; si < 2; ++si) {
            std::vector<half> z16((size_t)vocab);
            for (int v = 0; v < vocab; ++v) z16[v] = f32_to_f16(h_logits[v] * f16_scales[si]);
            CUDA_CHECK(cudaMemcpy(d_logits_f16, z16.data(), (size_t)vocab * sizeof(half), cudaMemcpyHostToDevice));
            ES_CHECK(es_sample_top_k_p_raw_f16(d_logits_f16, vocab, 0.0f, 0, 1.0f, 42ULL, d_tok, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            int32_t tok = -1;
            CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (tok != expected_arg[0]) ok = false;
        }

        report_case("sampler_greedy_shift_and_scale_inv", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

        // --- 5b. top_k = 1 ALWAYS equals greedy argmax across temperatures ---
        bool topk1_ok = true;
        const float temps[4] = {0.1f, 0.7f, 1.5f, 5.0f};
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int ti = 0; ti < 4; ++ti) {
            for (uint64_t seed = 100ULL; seed < 104ULL; ++seed) {
                ES_CHECK(es_sample_top_k_p(
                    d_logits, nullptr, nullptr, d_tok, nullptr,
                    bsz, vocab, 0, temps[ti], 1, 0.9f, 1.0f, 0.0f, 0.0f, seed, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int32_t> got((size_t)bsz);
                CUDA_CHECK(cudaMemcpy(got.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int b = 0; b < bsz; ++b) {
                    if (got[b] != expected_arg[b]) topk1_ok = false;
                }
            }
        }
        report_case("sampler_topk1_equals_greedy_all_temps", topk1_ok,
                    topk1_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_logits_f16));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // --- 5c. Bitmask zero-probability proof across 500 distinct seeds ---
    {
        const int vocab = 4096;
        const int words = (vocab + 31) / 32;
        const int allowed_ids[17] = {3, 31, 32, 100, 255, 512, 777, 1024, 1500,
                                     2047, 2048, 2500, 3000, 3333, 3800, 4094, 4095};
        std::vector<uint8_t> is_allowed((size_t)vocab, 0);
        std::vector<uint32_t> h_mask((size_t)words, 0u);
        for (int id : allowed_ids) {
            is_allowed[id] = 1;
            h_mask[id >> 5] |= (1u << (id & 31));
        }

        // Give ALL masked tokens huge +50.0 logits, allowed tokens small 0.5..1.5 logits
        std::vector<float> h_logits((size_t)vocab, 50.0f);
        for (int i = 0; i < 17; ++i) {
            h_logits[allowed_ids[i]] = 0.5f + 0.06f * (float)i;
        }

        float* d_logits = nullptr;
        uint32_t* d_mask = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, (size_t)vocab * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mask, (size_t)words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), (size_t)vocab * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), (size_t)words * sizeof(uint32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_apply_token_bitmask_f32(d_logits, d_mask, vocab, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        int violations = 0;
        std::vector<int> hit_counts((size_t)vocab, 0);
        for (uint64_t seed = 1ULL; seed <= 500ULL; ++seed) {
            ES_CHECK(es_sample_top_k_p(
                d_logits, nullptr, nullptr, d_tok, nullptr,
                1, vocab, 0, 1.0f, 0, 1.0f, 1.0f, 0.0f, 0.0f, seed * 0x9E3779B97F4A7C15ULL, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            int32_t tok = -1;
            CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (tok < 0 || tok >= vocab || !is_allowed[tok]) {
                ++violations;
            } else {
                ++hit_counts[tok];
            }
        }
        int distinct_allowed_hits = 0;
        for (int id : allowed_ids) {
            if (hit_counts[id] > 0) ++distinct_allowed_hits;
        }

        bool pass = (violations == 0) && (distinct_allowed_hits >= 5);
        report_case("sampler_bitmask_zero_prob_500_seeds", pass,
                    (float)violations, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_mask));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // --- 5d. Penalties (rep/freq/pres), logit bias, and min_p exact algebraic deltas ---
    {
        const int vocab = 4096;
        Xorshift32 rng(0x99005566u);
        std::vector<float> h_logits((size_t)vocab);
        fill_rand_f32(h_logits, rng, -4.0f, 4.0f);
        // Ensure specific positive and negative logits for history tokens
        h_logits[10] = 3.0f;
        h_logits[20] = -2.0f;
        h_logits[30] = 1.5f;
        h_logits[40] = -0.5f;

        // History: tok 10 x3, tok 20 x2, tok 30 x1, tok 40 x4
        const std::vector<int32_t> h_hist = {10, 20, 10, 40, 30, 40, 20, 10, 40, 40};
        const int32_t hist_len = (int32_t)h_hist.size();
        const float rep_p = 1.25f;
        const float freq_p = 0.30f;
        const float pres_p = 0.50f;

        float* d_logits = nullptr;
        int32_t *d_hist = nullptr, *d_hlen = nullptr, *d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, (size_t)vocab * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hlen, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), (size_t)vocab * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hlen, &hist_len, sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_sample_top_k_p(
            d_logits, d_hist, d_hlen, d_tok, nullptr,
            1, vocab, hist_len, 0.0f, 0, 1.0f, rep_p, freq_p, pres_p, 7ULL, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_pen((size_t)vocab);
        CUDA_CHECK(cudaMemcpy(got_pen.data(), d_logits, (size_t)vocab * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<int> counts((size_t)vocab, 0);
        for (int32_t t : h_hist) counts[t]++;

        float max_pen_err = 0.0f;
        bool untouched_exact = true;
        for (int v = 0; v < vocab; ++v) {
            if (counts[v] == 0) {
                if (std::memcmp(&got_pen[v], &h_logits[v], sizeof(float)) != 0) untouched_exact = false;
            } else {
                float orig = h_logits[v];
                float exp_v = (orig > 0.0f ? orig / rep_p : orig * rep_p) - pres_p - freq_p * (float)counts[v];
                max_pen_err = std::max(max_pen_err, std::fabs(got_pen[v] - exp_v));
            }
        }

        // Logit bias exact algebraic delta
        const int32_t bias_ids[4] = {5, 100, 2048, 4095};
        const float bias_deltas[4] = {1.25f, -3.5f, 0.75f, 10.0f};
        int32_t* d_bids = nullptr;
        float* d_bdeltas = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bids, sizeof(bias_ids)));
        CUDA_CHECK(cudaMalloc(&d_bdeltas, sizeof(bias_deltas)));
        CUDA_CHECK(cudaMemcpy(d_bids, bias_ids, sizeof(bias_ids), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bdeltas, bias_deltas, sizeof(bias_deltas), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), (size_t)vocab * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_apply_logit_bias_f32(d_logits, d_bids, d_bdeltas, 4, vocab, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_bias((size_t)vocab);
        CUDA_CHECK(cudaMemcpy(got_bias.data(), d_logits, (size_t)vocab * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> exp_bias = h_logits;
        for (int i = 0; i < 4; ++i) exp_bias[bias_ids[i]] += bias_deltas[i];
        ErrStats e_bias = compute_err_f32(got_bias.data(), exp_bias.data(), (size_t)vocab);

        // min_p filter exact threshold invariant
        const float min_p = 0.1f;
        const float inv_temp = 1.25f;
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), (size_t)vocab * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_min_p_filter_f32(d_logits, vocab, 1, min_p, inv_temp, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_minp((size_t)vocab);
        CUDA_CHECK(cudaMemcpy(got_minp.data(), d_logits, (size_t)vocab * sizeof(float), cudaMemcpyDeviceToHost));

        float max_l = *std::max_element(h_logits.begin(), h_logits.end());
        float thresh = max_l + std::log(min_p) / inv_temp;
        int minp_bad = 0;
        for (int v = 0; v < vocab; ++v) {
            if (h_logits[v] < thresh - 1e-5f) {
                if (!(std::isinf(got_minp[v]) && got_minp[v] < 0.0f)) ++minp_bad;
            } else if (h_logits[v] > thresh + 1e-5f) {
                if (std::memcmp(&got_minp[v], &h_logits[v], sizeof(float)) != 0) ++minp_bad;
            }
        }

        CudaTimer timer;
        float us = 0.0f;
        if (args.bench) {
            us = timer.measure_us([&]() {
                ES_CHECK(es_min_p_filter_f32(d_logits, vocab, 1, min_p, inv_temp, nullptr));
            }, args.warmup, args.iters);
        }

        bool pass = untouched_exact && (max_pen_err < 1e-5f) && (e_bias.max_abs < 1e-6f) && (minp_bad == 0);
        report_case("sampler_penalties_bias_minp_exact", pass,
                    std::max(max_pen_err, e_bias.max_abs) + (float)minp_bad, 0.0f, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_hlen));
        CUDA_CHECK(cudaFree(d_tok));
        CUDA_CHECK(cudaFree(d_bids));
        CUDA_CHECK(cudaFree(d_bdeltas));
    }
}

// ============================================================================
// 6. EmbeddingGemma2 Unit-Norm & Sliding-Window Causality
// ============================================================================

void test_eg2_theorems(const TestArgs& args, int& fails) {
    // --- 6a. es_eg2_mean_pool_l2_f32: ||e||_2 == 1.0 within 1e-6 across scales ---
    {
        const int seq_len = 16;
        const int hidden_dim = 768;
        const int out_dim = 512;
        Xorshift32 rng(0xAA001122u);

        std::vector<float> h_hid((size_t)seq_len * hidden_dim);
        std::vector<float> h_proj((size_t)out_dim * hidden_dim);
        fill_rand_f32(h_hid, rng, -1.0f, 1.0f);
        fill_rand_f32(h_proj, rng, -0.2f, 0.2f);
        std::vector<uint8_t> h_mask((size_t)seq_len, 1);
        for (int t = 11; t < seq_len; ++t) h_mask[t] = 0;

        float *d_hid = nullptr, *d_proj = nullptr, *d_out = nullptr;
        uint8_t* d_mask = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hid, h_hid.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)hidden_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mask, (size_t)seq_len * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), (size_t)seq_len * sizeof(uint8_t), cudaMemcpyHostToDevice));

        const float scales[3] = {1e-3f, 1.0f, 1e3f};
        float max_unit_err = 0.0f;
        float max_scale_inv_err = 0.0f;
        std::vector<float> ref_emb((size_t)out_dim);

        for (int si = 0; si < 3; ++si) {
            std::vector<float> hs(h_hid.size());
            for (size_t i = 0; i < h_hid.size(); ++i) hs[i] = h_hid[i] * scales[si];
            CUDA_CHECK(cudaMemcpy(d_hid, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));

            // With projection
            ES_CHECK((es_status_t)es_eg2_mean_pool_l2_f32(
                d_hid, d_mask, d_proj, d_out, seq_len, hidden_dim, out_dim, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got((size_t)out_dim);
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, (size_t)out_dim * sizeof(float), cudaMemcpyDeviceToHost));
            double sq = 0.0;
            for (int i = 0; i < out_dim; ++i) sq += (double)got[i] * got[i];
            max_unit_err = std::max(max_unit_err, (float)std::fabs(std::sqrt(sq) - 1.0));
            if (si == 0) {
                ref_emb = got;
            } else {
                ErrStats e = compute_err_f32(got.data(), ref_emb.data(), (size_t)out_dim);
                max_scale_inv_err = std::max(max_scale_inv_err, e.max_abs);
            }

            // Without projection (identity)
            ES_CHECK((es_status_t)es_eg2_mean_pool_l2_f32(
                d_hid, d_mask, nullptr, d_out, seq_len, hidden_dim, hidden_dim, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got_id((size_t)hidden_dim);
            CUDA_CHECK(cudaMemcpy(got_id.data(), d_out, (size_t)hidden_dim * sizeof(float), cudaMemcpyDeviceToHost));
            double sq_id = 0.0;
            for (int i = 0; i < hidden_dim; ++i) sq_id += (double)got_id[i] * got_id[i];
            max_unit_err = std::max(max_unit_err, (float)std::fabs(std::sqrt(sq_id) - 1.0));
        }

        bool pass = (max_unit_err < 1e-6f) && (max_scale_inv_err < 1e-5f);
        report_case("eg2_mean_pool_l2_unit_norm_scale_inv", pass,
                    std::max(max_unit_err, max_scale_inv_err), 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_hid));
        CUDA_CHECK(cudaFree(d_proj));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_mask));
    }

    // --- 6b. es_eg2_attn_bidir_f32: sliding-window causality (window w = 2, bit-exact 0.0) ---
    {
        const int seq_len = 16;
        const int n_heads = 4;
        const int n_kv_heads = 2;
        const int hd = 64;
        const int window = 2;
        const int target_i = 7;
        const float scale = 1.0f / std::sqrt((float)hd);

        Xorshift32 rng(0xAA003344u);
        std::vector<float> h_Q((size_t)seq_len * n_heads * hd);
        std::vector<float> h_K((size_t)seq_len * n_kv_heads * hd);
        std::vector<float> h_V((size_t)seq_len * n_kv_heads * hd);
        fill_rand_f32(h_Q, rng, -0.8f, 0.8f);
        fill_rand_f32(h_K, rng, -0.8f, 0.8f);
        fill_rand_f32(h_V, rng, -0.8f, 0.8f);

        float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Q, h_Q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_K, h_K.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_O, h_Q.size() * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK((es_status_t)es_eg2_attn_bidir_f32(
            d_Q, d_K, d_V, nullptr, d_O, seq_len, n_heads, n_kv_heads, hd, window, scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> O_base(h_Q.size());
        CUDA_CHECK(cudaMemcpy(O_base.data(), d_O, O_base.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Perturb ALL K_j, V_j outside |target_i - j| > window
        std::vector<float> h_K_pert = h_K, h_V_pert = h_V;
        for (int j = 0; j < seq_len; ++j) {
            if (std::abs(target_i - j) > window) {
                for (int c = 0; c < n_kv_heads * hd; ++c) {
                    h_K_pert[(size_t)j * n_kv_heads * hd + c] += 100.0f;
                    h_V_pert[(size_t)j * n_kv_heads * hd + c] -= 100.0f;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_K, h_K_pert.data(), h_K_pert.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, h_V_pert.data(), h_V_pert.size() * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK((es_status_t)es_eg2_attn_bidir_f32(
            d_Q, d_K, d_V, nullptr, d_O, seq_len, n_heads, n_kv_heads, hd, window, scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> O_pert(h_Q.size());
        CUDA_CHECK(cudaMemcpy(O_pert.data(), d_O, O_pert.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const size_t row_floats = (size_t)n_heads * hd;
        const size_t row_off = (size_t)target_i * row_floats;
        bool bit_exact_zero = (std::memcmp(O_base.data() + row_off, O_pert.data() + row_off,
                                           row_floats * sizeof(float)) == 0);
        ErrStats e_out = compute_err_f32(O_pert.data() + row_off, O_base.data() + row_off, row_floats);

        // Positive control: perturb V_{target_i + window} (inside window) and confirm O[target_i] changes
        std::vector<float> h_V_in = h_V;
        for (int c = 0; c < n_kv_heads * hd; ++c) {
            h_V_in[(size_t)(target_i + window) * n_kv_heads * hd + c] += 10.0f;
        }
        CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, h_V_in.data(), h_V_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK((es_status_t)es_eg2_attn_bidir_f32(
            d_Q, d_K, d_V, nullptr, d_O, seq_len, n_heads, n_kv_heads, hd, window, scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> O_in(h_Q.size());
        CUDA_CHECK(cudaMemcpy(O_in.data(), d_O, O_in.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e_pos_ctrl = compute_err_f32(O_in.data() + row_off, O_base.data() + row_off, row_floats);

        CudaTimer timer;
        float us = 0.0f;
        if (args.bench) {
            us = timer.measure_us([&]() {
                ES_CHECK((es_status_t)es_eg2_attn_bidir_f32(
                    d_Q, d_K, d_V, nullptr, d_O, seq_len, n_heads, n_kv_heads, hd, window, scale, nullptr));
            }, args.warmup, args.iters);
        }

        bool pass = bit_exact_zero && (e_out.max_abs == 0.0f) && (e_pos_ctrl.max_abs > 1e-2f);
        report_case("eg2_attn_bidir_window2_causality", pass, e_out.max_abs, 0.0f, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_Q));
        CUDA_CHECK(cudaFree(d_K));
        CUDA_CHECK(cudaFree(d_V));
        CUDA_CHECK(cudaFree(d_O));
    }

    // 6c. es_eg2_dequant_exl3_had_f32: bilinear scale homogeneity (suh -> a*suh, svh -> b*svh => W -> a*b*W)
    //     and exact equivalence es_eg2_gemm_f32(X, W_dequant) == es_gemv_exl3_had(X, trellis, suh, svh).
    {
        const int32_t rows = 4, k_dim = 256, n_dim = 256, bpw = 5;
        const size_t trellis_u32 = (size_t)(k_dim / 16) * (size_t)(n_dim / 16) * (size_t)(8 * bpw);
        Xorshift32 rng(0xE62F05u);
        std::vector<uint32_t> h_trellis(trellis_u32);
        exl3_ref::fill_rand_trellis(h_trellis, rng);
        std::vector<half> h_suh((size_t)k_dim), h_svh((size_t)n_dim);
        std::vector<half> h_suh_scaled((size_t)k_dim), h_svh_scaled((size_t)n_dim);
        fill_rand_f16(h_suh, rng, -1.0f, 1.0f);
        fill_rand_f16(h_svh, rng, -1.0f, 1.0f);
        const float alpha = 2.0f, beta = -0.5f;
        for (int i = 0; i < k_dim; ++i) h_suh_scaled[(size_t)i] = f32_to_f16(f16_to_f32(h_suh[(size_t)i]) * alpha);
        for (int i = 0; i < n_dim; ++i) h_svh_scaled[(size_t)i] = f32_to_f16(f16_to_f32(h_svh[(size_t)i]) * beta);

        std::vector<half> h_x16((size_t)rows * k_dim);
        fill_rand_f16(h_x16, rng, -0.5f, 0.5f);
        std::vector<float> h_x32((size_t)rows * k_dim);
        for (size_t i = 0; i < h_x16.size(); ++i) h_x32[i] = f16_to_f32(h_x16[i]);

        uint32_t* d_trellis = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr, *d_suh_s = nullptr, *d_svh_s = nullptr;
        half *d_x16 = nullptr, *d_work16 = nullptr, *d_y16 = nullptr;
        float *d_w = nullptr, *d_ws = nullptr, *d_x32 = nullptr, *d_y32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_trellis, trellis_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, (size_t)n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh_s, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_s, (size_t)n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x16, h_x16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_work16, h_x16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y16, (size_t)rows * n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, (size_t)n_dim * k_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ws, (size_t)n_dim * k_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x32, h_x32.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y32, (size_t)rows * n_dim * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_s, h_suh_scaled.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_s, h_svh_scaled.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x32, h_x32.data(), h_x32.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK((es_status_t)es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_w, k_dim, n_dim, bpw, 0, nullptr));
        ES_CHECK((es_status_t)es_eg2_dequant_exl3_had_f32(d_trellis, d_suh_s, d_svh_s, d_ws, k_dim, n_dim, bpw, 0, nullptr));
        bool all_pass = true;
        float worst_homog = 0.0f;
        float worst_gemv = 0.0f;
        std::vector<float> h_w((size_t)n_dim * k_dim), h_ws((size_t)n_dim * k_dim), h_y32((size_t)rows * n_dim);
        std::vector<half> h_y16((size_t)rows * n_dim);
        std::vector<float> h_w_exp(h_w.size()), h_y16_f32(h_y16.size());
        for (int cb = 0; cb <= 2; ++cb) {
            ES_CHECK((es_status_t)es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_w, k_dim, n_dim, bpw, cb, nullptr));
            ES_CHECK((es_status_t)es_eg2_dequant_exl3_had_f32(d_trellis, d_suh_s, d_svh_s, d_ws, k_dim, n_dim, bpw, cb, nullptr));
            ES_CHECK((es_status_t)es_eg2_gemm_f32(d_x32, d_w, d_y32, rows, k_dim, n_dim, nullptr));
            ES_CHECK(es_gemv_exl3_had(d_x16, d_trellis, d_suh, d_svh, d_work16, d_y16, rows, k_dim, n_dim, bpw, cb, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ws.data(), d_ws, h_ws.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_y32.data(), d_y32, h_y32.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_y16.data(), d_y16, h_y16.size() * sizeof(half), cudaMemcpyDeviceToHost));

            for (size_t i = 0; i < h_w.size(); ++i) h_w_exp[i] = h_w[i] * (alpha * beta);
            ErrStats e_homog = compute_err_f32(h_ws.data(), h_w_exp.data(), h_w.size());

            for (size_t i = 0; i < h_y16.size(); ++i) h_y16_f32[i] = f16_to_f32(h_y16[i]);
            ErrStats e_gemv = compute_err_f32(h_y32.data(), h_y16_f32.data(), h_y32.size());

            if (e_homog.max_abs > worst_homog) worst_homog = e_homog.max_abs;
            if (e_gemv.rel_l2 > worst_gemv) worst_gemv = e_gemv.rel_l2;
            if (!(e_homog.max_abs < 1e-5f && e_gemv.rel_l2 < 5e-3f)) all_pass = false;
        }
        report_case("eg2_dequant_exl3_had_homog_gemv_equiv", all_pass, worst_homog, worst_gemv, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_trellis));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_svh));
        CUDA_CHECK(cudaFree(d_suh_s)); CUDA_CHECK(cudaFree(d_svh_s));
        CUDA_CHECK(cudaFree(d_x16));
        CUDA_CHECK(cudaFree(d_work16));
        CUDA_CHECK(cudaFree(d_y16));
        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_ws));
        CUDA_CHECK(cudaFree(d_x32)); CUDA_CHECK(cudaFree(d_y32));
    }
}

// ============================================================================
// 7. GDN Deferred Replay, Per-Key-Channel PDL & Chunk32-WY Boundary/Sabotage
//   - es_gdn_deferred_replay_flush_f32: null & non-pow2 Dk=7 guards,
//     T=1 H=1 Dk=8 odd-Dv=5, and decay sabotage (g -> -10.0) divergence.
//   - es_gdn_per_key_channel_decay_pdl_f32: null guard, H=1 Dk=8 odd-Dv=5,
//     and channel-0 decay sabotage (g_kc[0] -> -10.0) divergence.
//   - es_gdn_chunk32_bf16_splitk_wy_f32: null guard, exact single-chunk T=32
//     boundary (Dk=8 odd-Dv=5), and t=0 value sabotage divergence.
// ============================================================================


void test_norm_sampler_law33_sabotage_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);
    const int32_t rows = 16, inter = 6912;
    const size_t n = (size_t)rows * inter;
    Xorshift32 rng(0x571610u);
    std::vector<half> h_g(n), h_u(n);
    fill_rand_f16(h_g, rng, -2.0f, 2.0f);
    fill_rand_f16(h_u, rng, -2.0f, 2.0f);

    law33::GuardedBuf<half> g_g(n), g_u(n), g_o(n), g_o_sab(n);
    g_g.upload(h_g); g_u.upload(h_u);
    g_o.poison_and_verify(1); g_o_sab.poison_and_verify(2);

    ES_CHECK(es_swiglu_f16(g_g.cptr(), g_u.cptr(), g_o.ptr(), rows, inter, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ref = g_o.download();
    bool fin_ok = true;
    for (half h : ref) if (!std::isfinite(f16_to_f32(h))) { fin_ok = false; break; }
    bool can_ok = g_o.verify_canaries("swiglu_ref");

    // Negative-control sabotage arm: perturb gate input and verify SwiGLU output diverges.
    std::vector<half> h_g_sab = h_g;
    for (size_t i = 0; i < (size_t)inter; ++i) h_g_sab[i] = f32_to_f16(f16_to_f32(h_g[i]) + 2.0f);
    g_g.upload(h_g_sab);
    ES_CHECK(es_swiglu_f16(g_g.cptr(), g_u.cptr(), g_o_sab.ptr(), rows, inter, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto sab = g_o_sab.download();
    float sab_diff = 0.0f;
    for (size_t i = 0; i < n; ++i) sab_diff = std::max(sab_diff, std::fabs(f16_to_f32(ref[i]) - f16_to_f32(sab[i])));
    bool sab_ok = (sab_diff > 0.1f) && g_o_sab.verify_canaries("swiglu_sab");
    report_case("swiglu_f16_sabotage_gate_red", fin_ok && can_ok && sab_ok, sab_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    g_g.upload(h_g);
    const double bytes_moved = static_cast<double>(3u * n) * sizeof(half);
    auto rm = law33::measure_roofline(3, 20, bytes_moved, [&]() {
        ES_CHECK(es_swiglu_f16(g_g.cptr(), g_u.cptr(), g_o.ptr(), rows, inter, nullptr));
    });
    law33::report_roofline("swiglu_f16_16x6912_roofline", fin_ok && can_ok,
                           fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                           "663 KiB L2-hot vec8 SwiGLU bandwidth", fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_math_proofs_norm_sampler_eg2 (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    test_rope_theorems(args, fails);
    test_rmsnorm_theorems(fails);
    test_swiglu_and_residual_laws(fails);
    test_sampler_invariants(args, fails);
    test_eg2_theorems(args, fails);
    test_norm_sampler_law33_sabotage_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
