// Scope: EXL3 Hadamard MMA GEMV single, dual, and QKV deinterleave parity and WS timing test.
// Targets: es_gemv_exl3_had, es_gemv_exl3_had_dual, es_gemv_exl3_had_qkv_deinterleave.
// Invariants: max_abs and rel_l2 against host EXL3 codebook-0 reference dequantization.
#include "es_kernels/gemv.h"
#include "exl3_ref.cuh"
#include <cstdio>
#include <vector>

namespace {

void ref_had_gemm_f32(
    const std::vector<half>& h_x,
    const std::vector<float>& w_f32,
    const std::vector<half>& h_suh,
    const std::vector<half>& h_svh,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    bool use_suh, bool use_svh,
    std::vector<float>& y_ref)
{
    std::vector<float> x_rot((size_t)rows * (size_t)k_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t k = 0; k < k_dim; ++k) {
            float v = f16_to_f32(h_x[(size_t)r * k_dim + k]);
            if (use_suh) v *= f16_to_f32(h_suh[k]);
            x_rot[(size_t)r * k_dim + k] = v;
        }
        if (use_suh) exl3_ref::fwht128_f32(&x_rot[(size_t)r * k_dim], k_dim);
    }
    y_ref.assign((size_t)rows * (size_t)n_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t k = 0; k < k_dim; ++k) {
            float xv = x_rot[(size_t)r * k_dim + k];
            const float* wrow = &w_f32[(size_t)k * n_dim];
            float* yrow = &y_ref[(size_t)r * n_dim];
            for (int32_t n = 0; n < n_dim; ++n) {
                yrow[n] += xv * wrow[n];
            }
        }
        if (use_svh) {
            float* yrow = &y_ref[(size_t)r * n_dim];
            exl3_ref::fwht128_f32(yrow, n_dim);
            for (int32_t n = 0; n < n_dim; ++n) {
                yrow[n] *= f16_to_f32(h_svh[n]);
            }
        }
    }
}

void test_single_had(int& fail_count, Xorshift32& rng) {
    constexpr int32_t k_dim = 1024;
    constexpr int32_t n_dim = 512;
    const int32_t row_list[] = {1, 2, 4, 8, 12, 15, 16, 32};
    const int32_t bpw_list[] = {3, 4, 5};
    constexpr int32_t max_rows = 32;

    std::vector<half> h_x((size_t)max_rows * k_dim);
    std::vector<half> h_suh(k_dim), h_svh(n_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_suh, rng, -1.0f, 1.0f);
    fill_rand_f16(h_svh, rng, -1.0f, 1.0f);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)max_rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));

    for (int32_t bpw : bpw_list) {
        const size_t t_u32 = (size_t)(k_dim >> 4) * (size_t)(n_dim >> 4) * (size_t)(8 * bpw);
        std::vector<uint32_t> h_t(t_u32);
        exl3_ref::fill_rand_trellis(h_t, rng);
        std::vector<float> w_f32;
        exl3_ref::dequant_exl3_cb0(h_t.data(), k_dim, n_dim, bpw, w_f32);

        uint32_t* d_t = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t, t_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_t, h_t.data(), t_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        for (int32_t rows : row_list) {
            std::vector<float> y_ref;
            ref_had_gemm_f32(h_x, w_f32, h_suh, h_svh, rows, k_dim, n_dim, true, true, y_ref);

            CUDA_CHECK(cudaMemset(d_y, 0, (size_t)rows * n_dim * sizeof(half)));
            ES_CHECK(es_gemv_exl3_had(
                d_x, d_t, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> h_y((size_t)rows * n_dim);
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats err = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
            char name[96];
            std::snprintf(name, sizeof(name), "had_single_bpw%d_r%d_k%d_n%d", bpw, rows, k_dim, n_dim);
            report_case(name, err.rel_l2 < 1e-3f, err.max_abs, err.rel_l2, 0.0f, 0.0, 0.0, fail_count);
        }
        CUDA_CHECK(cudaFree(d_t));
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_y));
}

void test_dual_and_qkv(int& fail_count, Xorshift32& rng) {
    constexpr int32_t k_dim = 1024;
    constexpr int32_t n_a = 512, n_b = 512;
    constexpr int32_t q_n = 512, k_n = 256, v_n = 256, head_dim = 128;
    const int32_t row_list[] = {1, 2, 4, 8, 12, 15, 16, 32};
    constexpr int32_t max_rows = 32;

    std::vector<half> h_x((size_t)max_rows * k_dim);
    std::vector<half> h_suh(k_dim), h_svh_a(n_a), h_svh_b(n_b), h_svh_k(k_n), h_svh_v(v_n);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_suh, rng, -1.0f, 1.0f);
    fill_rand_f16(h_svh_a, rng, -1.0f, 1.0f);
    fill_rand_f16(h_svh_b, rng, -1.0f, 1.0f);
    fill_rand_f16(h_svh_k, rng, -1.0f, 1.0f);
    fill_rand_f16(h_svh_v, rng, -1.0f, 1.0f);

    const size_t ta_u32 = (size_t)(k_dim >> 4) * (size_t)(n_a >> 4) * 32;  // 4 bpw
    const size_t tb_u32 = (size_t)(k_dim >> 4) * (size_t)(n_b >> 4) * 40;  // 5 bpw
    const size_t tk_u32 = (size_t)(k_dim >> 4) * (size_t)(k_n >> 4) * 24;  // 3 bpw
    const size_t tv_u32 = (size_t)(k_dim >> 4) * (size_t)(v_n >> 4) * 32;  // 4 bpw
    std::vector<uint32_t> h_ta(ta_u32), h_tb(tb_u32), h_tk(tk_u32), h_tv(tv_u32);
    exl3_ref::fill_rand_trellis(h_ta, rng);
    exl3_ref::fill_rand_trellis(h_tb, rng);
    exl3_ref::fill_rand_trellis(h_tk, rng);
    exl3_ref::fill_rand_trellis(h_tv, rng);

    std::vector<float> wa_f32, wb_f32, wk_f32, wv_f32;
    exl3_ref::dequant_exl3_cb0(h_ta.data(), k_dim, n_a, 4, wa_f32);
    exl3_ref::dequant_exl3_cb0(h_tb.data(), k_dim, n_b, 5, wb_f32);
    exl3_ref::dequant_exl3_cb0(h_tk.data(), k_dim, k_n, 3, wk_f32);
    exl3_ref::dequant_exl3_cb0(h_tv.data(), k_dim, v_n, 4, wv_f32);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh_a = nullptr, *d_svh_b = nullptr;
    half *d_svh_k = nullptr, *d_svh_v = nullptr;
    half *d_ya = nullptr, *d_yb = nullptr, *d_q = nullptr, *d_g = nullptr, *d_k = nullptr, *d_v = nullptr;
    uint32_t *d_ta = nullptr, *d_tb = nullptr, *d_tk = nullptr, *d_tv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_a, h_svh_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_b, h_svh_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_k, h_svh_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_v, h_svh_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ya, (size_t)max_rows * n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_yb, (size_t)max_rows * n_b * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)max_rows * (q_n / 2) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g, (size_t)max_rows * (q_n / 2) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, (size_t)max_rows * k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, (size_t)max_rows * v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ta, ta_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tb, tb_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tk, tk_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tv, tv_u32 * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_a, h_svh_a.data(), h_svh_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_b, h_svh_b.data(), h_svh_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_k, h_svh_k.data(), h_svh_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_v, h_svh_v.data(), h_svh_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ta, h_ta.data(), ta_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tb, h_tb.data(), tb_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), tk_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tv, h_tv.data(), tv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    for (int32_t rows : row_list) {
        std::vector<float> ref_a, ref_b, ref_k, ref_v;
        ref_had_gemm_f32(h_x, wa_f32, h_suh, h_svh_a, rows, k_dim, n_a, true, true, ref_a);
        ref_had_gemm_f32(h_x, wb_f32, h_suh, h_svh_b, rows, k_dim, n_b, true, true, ref_b);
        ref_had_gemm_f32(h_x, wk_f32, h_suh, h_svh_k, rows, k_dim, k_n, true, true, ref_k);
        ref_had_gemm_f32(h_x, wv_f32, h_suh, h_svh_v, rows, k_dim, v_n, true, true, ref_v);

        // Dual same-bpw (4/4)
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x, d_ta, d_suh, d_svh_a, d_ya, n_a, 4,
            d_ta, d_suh, d_svh_a, d_yb, n_a, 4, rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_ya((size_t)rows * n_a), h_yb((size_t)rows * n_b);
        CUDA_CHECK(cudaMemcpy(h_ya.data(), d_ya, h_ya.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_yb.data(), d_yb, h_yb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats ea = compute_err_f16(h_ya.data(), ref_a.data(), ref_a.size());
        ErrStats eb = compute_err_f16(h_yb.data(), ref_a.data(), ref_a.size());
        char name[96];
        std::snprintf(name, sizeof(name), "dual_same4_r%d", rows);
        report_case(name, ea.rel_l2 < 1e-3f && eb.rel_l2 < 1e-3f,
                    std::fmax(ea.max_abs, eb.max_abs), std::fmax(ea.rel_l2, eb.rel_l2),
                    0.0f, 0.0, 0.0, fail_count);

        // Dual mixed-bpw (4/5)
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x, d_ta, d_suh, d_svh_a, d_ya, n_a, 4,
            d_tb, d_suh, d_svh_b, d_yb, n_b, 5, rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ya.data(), d_ya, h_ya.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_yb.data(), d_yb, h_yb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ea = compute_err_f16(h_ya.data(), ref_a.data(), ref_a.size());
        eb = compute_err_f16(h_yb.data(), ref_b.data(), ref_b.size());
        std::snprintf(name, sizeof(name), "dual_dyn45_r%d", rows);
        report_case(name, ea.rel_l2 < 1e-3f && eb.rel_l2 < 1e-3f,
                    std::fmax(ea.max_abs, eb.max_abs), std::fmax(ea.rel_l2, eb.rel_l2),
                    0.0f, 0.0, 0.0, fail_count);

        // QKV deinterleave mixed-bpw (4/3/4)
        ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
            d_x, d_ta, d_suh, d_svh_a, d_q, d_g, q_n, 4, head_dim,
            d_tk, d_suh, d_svh_k, d_k, k_n, 3,
            d_tv, d_suh, d_svh_v, d_v, v_n, 4, rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_q((size_t)rows * (q_n / 2)), h_g((size_t)rows * (q_n / 2));
        std::vector<half> h_k((size_t)rows * k_n), h_v((size_t)rows * v_n);
        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, h_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_g.data(), d_g, h_g.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_k.data(), d_k, h_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_v.data(), d_v, h_v.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_q((size_t)rows * (q_n / 2)), ref_g((size_t)rows * (q_n / 2));
        const int32_t n_heads = q_n / (2 * head_dim);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < n_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref_q[(size_t)r * (q_n / 2) + (size_t)h * head_dim + d] =
                        ref_a[(size_t)r * q_n + (size_t)(2 * h) * head_dim + d];
                    ref_g[(size_t)r * (q_n / 2) + (size_t)h * head_dim + d] =
                        ref_a[(size_t)r * q_n + (size_t)(2 * h + 1) * head_dim + d];
                }
            }
        }
        ErrStats eq = compute_err_f16(h_q.data(), ref_q.data(), ref_q.size());
        ErrStats eg = compute_err_f16(h_g.data(), ref_g.data(), ref_g.size());
        ErrStats ek = compute_err_f16(h_k.data(), ref_k.data(), ref_k.size());
        ErrStats ev = compute_err_f16(h_v.data(), ref_v.data(), ref_v.size());
        float max_l2 = std::fmax(std::fmax(eq.rel_l2, eg.rel_l2), std::fmax(ek.rel_l2, ev.rel_l2));
        float max_ab = std::fmax(std::fmax(eq.max_abs, eg.max_abs), std::fmax(ek.max_abs, ev.max_abs));
        std::snprintf(name, sizeof(name), "qkv_deinterleave_r%d", rows);
        report_case(name, max_l2 < 1e-3f, max_ab, max_l2, 0.0f, 0.0, 0.0, fail_count);
    }

    // CUDA Graph capture + replay parity check at rows=15
    {
        constexpr int32_t rows = 15;
        std::vector<float> ref_a;
        ref_had_gemm_f32(h_x, wa_f32, h_suh, h_svh_a, rows, k_dim, n_a, true, true, ref_a);

        cudaStream_t cap_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x, d_ta, d_suh, d_svh_a, d_ya, n_a, 4,
            d_ta, d_suh, d_svh_a, d_yb, n_a, 4, rows, k_dim, 0, (es_stream_t)cap_stream));
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaMemset(d_ya, 0, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        std::vector<half> h_ya((size_t)rows * n_a);
        CUDA_CHECK(cudaMemcpy(h_ya.data(), d_ya, h_ya.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats eg = compute_err_f16(h_ya.data(), ref_a.data(), ref_a.size());
        report_case("cuda_graph_capture_dual_r15", eg.rel_l2 < 1e-3f, eg.max_abs, eg.rel_l2, 0.0f, 0.0, 0.0, fail_count);
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(cap_stream));
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh_a));
    CUDA_CHECK(cudaFree(d_svh_b));
    CUDA_CHECK(cudaFree(d_svh_k));
    CUDA_CHECK(cudaFree(d_svh_v));
    CUDA_CHECK(cudaFree(d_ya));
    CUDA_CHECK(cudaFree(d_yb));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_ta));
    CUDA_CHECK(cudaFree(d_tb));
    CUDA_CHECK(cudaFree(d_tk));
    CUDA_CHECK(cudaFree(d_tv));
}

void test_ws_gdn_timing(const TestArgs& args, int& fail_count, Xorshift32& rng) {
    constexpr int32_t k_dim = 2560;
    constexpr int32_t max_rows = 15;
    constexpr int32_t bpw = 4;
    const int32_t n_list[] = {8192, 2560};
    const int32_t row_list[] = {8, 15};

    std::vector<half> h_x((size_t)max_rows * k_dim), h_suh(k_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_suh, rng, -1.0f, 1.0f);

    half *d_x = nullptr, *d_suh = nullptr, *d_work = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    for (int32_t n_dim : n_list) {
        std::vector<half> h_svh(n_dim);
        fill_rand_f16(h_svh, rng, -1.0f, 1.0f);
        const size_t t_u32 = (size_t)(k_dim >> 4) * (size_t)(n_dim >> 4) * (size_t)(8 * bpw);
        std::vector<uint32_t> h_t(t_u32);
        exl3_ref::fill_rand_trellis(h_t, rng);

        half *d_svh = nullptr, *d_y = nullptr;
        uint32_t* d_t = nullptr;
        CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)max_rows * n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_t, t_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t, h_t.data(), t_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        for (int32_t rows : row_list) {
            float us = timer.measure_us([&]() {
                ES_CHECK(es_gemv_exl3_had(
                    d_x, d_t, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
            }, args.warmup, args.iters);
            double bytes = (double)t_u32 * sizeof(uint32_t)
                         + ((double)rows * k_dim + (double)rows * n_dim + (double)k_dim + (double)n_dim) * sizeof(half);
            double flops = 2.0 * (double)rows * (double)k_dim * (double)n_dim;
            char name[96];
            std::snprintf(name, sizeof(name), "ws_gdn_had_bpw%d_r%d_k%d_n%d", bpw, rows, k_dim, n_dim);
            report_case(name, us > 0.0f, 0.0f, 0.0f, us, bytes, flops, fail_count);
        }
        CUDA_CHECK(cudaFree(d_svh));
        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_t));
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_work));
}

void test_poison_and_sabotage_had(int& fail_count, Xorshift32& rng) {
    constexpr int32_t rows = 4;
    constexpr int32_t k_dim = 512;
    constexpr int32_t n_dim = 256;
    constexpr int32_t bpw = 4;
    const size_t t_u32 = static_cast<size_t>(k_dim >> 4) * static_cast<size_t>(n_dim >> 4) * static_cast<size_t>(8 * bpw);

    std::vector<half> h_x(static_cast<size_t>(rows) * k_dim);
    std::vector<half> h_suh(k_dim), h_svh(n_dim);
    std::vector<uint32_t> h_t(t_u32);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_suh, rng, -1.0f, 1.0f);
    fill_rand_f16(h_svh, rng, -1.0f, 1.0f);
    exl3_ref::fill_rand_trellis(h_t, rng);

    law33::GuardedBuf<half> g_x(h_x.size());
    law33::GuardedBuf<half> g_suh(h_suh.size());
    law33::GuardedBuf<half> g_svh(h_svh.size());
    law33::GuardedBuf<half> g_work(h_x.size());
    law33::GuardedBuf<half> g_y(static_cast<size_t>(rows) * n_dim);
    law33::GuardedBuf<uint32_t> g_t(h_t.size());

    g_x.upload(h_x);
    g_suh.upload(h_suh);
    g_svh.upload(h_svh);
    g_t.upload(h_t);
    g_work.poison_and_verify(0x1);
    g_y.poison_and_verify(0x2);

    ES_CHECK(es_gemv_exl3_had(
        g_x.cptr(), g_t.cptr(), g_suh.cptr(), g_svh.cptr(), g_work.ptr(), g_y.ptr(),
        rows, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool guard_ok = g_x.verify_canaries("exl3_had_x") && g_y.verify_canaries("exl3_had_y") &&
                          g_work.verify_canaries("exl3_had_work") && g_t.verify_canaries("exl3_had_t");
    std::vector<half> h_clean = g_y.download();
    bool finite_ok = true;
    for (half v : h_clean) {
        if (!std::isfinite(f16_to_f32(v))) { finite_ok = false; break; }
    }
    report_case("exl3_had_nan_poison_and_canaries", guard_ok && finite_ok,
                (guard_ok && finite_ok) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);

    // Sabotage / negative-control RED arm: mutate one trellis word and confirm output diverges.
    std::vector<uint32_t> h_t_sab = h_t;
    h_t_sab[0] ^= 0x0F0F0F0Fu;
    g_t.upload(h_t_sab);
    g_y.poison_and_verify(0x3);
    ES_CHECK(es_gemv_exl3_had(
        g_x.cptr(), g_t.cptr(), g_suh.cptr(), g_svh.cptr(), g_work.ptr(), g_y.ptr(),
        rows, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_sab = g_y.download();
    const bool sab_caught = (std::memcmp(h_clean.data(), h_sab.data(), h_clean.size() * sizeof(half)) != 0);
    report_case("exl3_had_sabotage_trellis_red", sab_caught,
                sab_caught ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    law33::run_canary_self_test(fail_count);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fail_count = 0;
    Xorshift32 rng(0x9A1B2C3Du);
    test_single_had(fail_count, rng);
    test_dual_and_qkv(fail_count, rng);
    test_ws_gdn_timing(args, fail_count, rng);
    test_poison_and_sabotage_had(fail_count, rng);
    std::printf("test_gemv_exl3_mma: %s (fails=%d)\n", fail_count == 0 ? "PASS" : "FAIL", fail_count);
    return fail_count == 0 ? 0 : 1;
}
