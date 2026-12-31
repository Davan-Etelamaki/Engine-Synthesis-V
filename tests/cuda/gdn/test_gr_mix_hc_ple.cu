// Scope: GR-Mix decode/prefill, INT8 down-up, HC collapse, and PLE injection verification.
// Targets: es_gr_mix_{f32,int8_f32,prenorm_f32}, es_gr_apply_down_up_int8*, es_hc_collapse*, es_ple_inject_f32.
// Invariants: max_abs/rel_l2 vs FP32 ref, NaN poison+canary readback, sabotage divergence, and CUDA-event roofline.
#include "es_kernels/gr_mix.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline float silu_host(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_host(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void ref_gr_mix_row_f32(
    const float* s_row,
    const half* hc_norm_w,
    const half* down_w,
    const half* up_w,
    const half* inject_w,
    float rms_eps,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    float* post_out,
    float* mixed_out)
{
    const int32_t k_dim = hc_mult * hidden_dim;
    const float inv_hc = 1.0f / (float)hc_mult;
    std::vector<float> norm_s((size_t)k_dim);
    for (int h = 0; h < hc_mult; ++h) {
        const float* sh = s_row + (size_t)h * hidden_dim;
        float sq = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) sq += sh[d] * sh[d];
        float rmr = 1.0f / std::sqrt(sq / (float)hidden_dim + rms_eps);
        for (int d = 0; d < hidden_dim; ++d) {
            float nw = hc_norm_w ? (1.0f + f16_to_f32(hc_norm_w[(size_t)h * hidden_dim + d])) : 1.0f;
            norm_s[(size_t)h * hidden_dim + d] = sh[d] * rmr * nw;
        }
    }

    std::vector<float> t((size_t)lowrank, 0.0f);
    for (int m = 0; m < lowrank; ++m) {
        const half* dw = down_w + (size_t)m * k_dim;
        float acc = 0.0f;
        for (int k = 0; k < k_dim; ++k) acc = std::fma(norm_s[k], f16_to_f32(dw[k]), acc);
        t[m] = silu_host(acc * inv_hc);
    }

    if (inject_w && post_out) {
        for (int h = 0; h < hc_mult; ++h) {
            const half* iw = inject_w + (size_t)h * k_dim;
            float acc = 0.0f;
            for (int k = 0; k < k_dim; ++k) acc = std::fma(norm_s[k], f16_to_f32(iw[k]), acc);
            post_out[h] = 2.0f * sigmoid_host(acc * inv_hc);
        }
    }

    for (int d = 0; d < hidden_dim; ++d) mixed_out[d] = 0.0f;
    for (int h = 0; h < hc_mult; ++h) {
        for (int d = 0; d < hidden_dim; ++d) {
            int row_u = h * hidden_dim + d;
            const half* uw = up_w + (size_t)row_u * lowrank;
            float g = 0.0f;
            for (int m = 0; m < lowrank; ++m) g = std::fma(t[m], f16_to_f32(uw[m]), g);
            mixed_out[d] += sigmoid_host(g) * norm_s[row_u];
        }
    }
    for (int d = 0; d < hidden_dim; ++d) mixed_out[d] *= inv_hc;
}

void run_gr_int8_decode(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x6108u);
    const int32_t rows = 1;
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const int32_t k_groups = (k_dim + 127) / 128;
    const float eps = 1e-6f;

    std::vector<float> h_streams((size_t)rows * k_dim);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams, rng, -0.5f, 0.5f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.15f, 0.15f);
    fill_rand_f16(h_up, rng, -0.15f, 0.15f);
    fill_rand_f16(h_inj, rng, -0.15f, 0.15f);

    std::vector<float> ref_post((size_t)hc_mult), ref_mix((size_t)hidden_dim);
    ref_gr_mix_row_f32(h_streams.data(), h_nw.data(), h_down.data(), h_up.data(), h_inj.data(),
                       eps, hidden_dim, hc_mult, lowrank, ref_post.data(), ref_mix.data());

    float *d_streams = nullptr, *d_post = nullptr, *d_dots = nullptr;
    half *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr, *d_mix = nullptr;
    int8_t *d_down_i8 = nullptr, *d_up_i8 = nullptr, *d_inj_i8 = nullptr;
    half *d_down_sc = nullptr, *d_up_sc = nullptr, *d_inj_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down_i8, h_down.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_up_i8, h_up.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_inj_i8, h_inj.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_down_sc, (size_t)lowrank * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up_sc, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj_sc, (size_t)hc_mult * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_post, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots, (size_t)(lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_quant_hc_int8_g128(d_down, d_down_i8, d_down_sc, lowrank, k_dim, nullptr));
    ES_CHECK(es_quant_hc_int8_g128(d_inj, d_inj_i8, d_inj_sc, hc_mult, k_dim, nullptr));
    ES_CHECK(es_quantize_gr_up_repack_i8(d_up, d_up_i8, d_up_sc, hc_mult, hidden_dim, lowrank, nullptr));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gr_mix_int8_f32(
            d_streams, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post, d_mix, d_dots, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_mix((size_t)hidden_dim);
    std::vector<float> h_post((size_t)hc_mult);
    CUDA_CHECK(cudaMemcpy(h_mix.data(), d_mix, h_mix.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

    ErrStats e_mix = compute_err_f16(h_mix.data(), ref_mix.data(), (size_t)hidden_dim);
    ErrStats e_post = compute_err_f32(h_post.data(), ref_post.data(), (size_t)hc_mult);
    float mx = std::max(e_mix.max_abs, e_post.max_abs);
    double bytes = (double)(h_down.size() + h_up.size() + h_inj.size()) + (double)h_streams.size() * 4.0;
    bool pass = (e_mix.rel_l2 < 3.5e-2f && mx < 0.15f);
    report_case("gr_mix_int8_decode_r1_h1024_m4_lr256", pass, mx, e_mix.rel_l2, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_down_i8));
    CUDA_CHECK(cudaFree(d_up_i8));
    CUDA_CHECK(cudaFree(d_inj_i8));
    CUDA_CHECK(cudaFree(d_down_sc));
    CUDA_CHECK(cudaFree(d_up_sc));
    CUDA_CHECK(cudaFree(d_inj_sc));
    CUDA_CHECK(cudaFree(d_post));
    CUDA_CHECK(cudaFree(d_mix));
    CUDA_CHECK(cudaFree(d_dots));
}

void run_gr_apply_down_up_int8_case(
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x6108u ^ (uint32_t)(hidden_dim * 31 + lowrank));
    const int32_t rows = 1;
    const int32_t k_dim = hc_mult * hidden_dim;
    const int32_t k_groups = (k_dim + 127) / 128;
    const float eps = 1e-6f;

    std::vector<float> h_streams_init((size_t)k_dim);
    std::vector<half> h_sub((size_t)hidden_dim);
    std::vector<float> h_prev_post((size_t)hc_mult);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams_init, rng, -0.5f, 0.5f);
    fill_rand_f16(h_sub, rng, -0.25f, 0.25f);
    fill_rand_f32(h_prev_post, rng, 0.2f, 1.5f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.15f, 0.15f);
    fill_rand_f16(h_up, rng, -0.15f, 0.15f);
    fill_rand_f16(h_inj, rng, -0.15f, 0.15f);

    float *d_streams_ref = nullptr, *d_streams_got = nullptr, *d_prev_post = nullptr;
    float *d_post_ref = nullptr, *d_post_got = nullptr;
    float *d_dots_ref = nullptr, *d_dots_got = nullptr;
    half *d_sub = nullptr, *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    half *d_mix_ref = nullptr, *d_mix_got = nullptr;
    int8_t *d_down_i8 = nullptr, *d_up_i8 = nullptr, *d_inj_i8 = nullptr;
    half *d_down_sc = nullptr, *d_up_sc = nullptr, *d_inj_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_streams_ref, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams_got, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_prev_post, h_prev_post.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down_i8, h_down.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_up_i8, h_up.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_inj_i8, h_inj.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_down_sc, (size_t)lowrank * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up_sc, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj_sc, (size_t)hc_mult * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_post_ref, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post_got, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix_ref, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mix_got, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots_ref, (size_t)(lowrank + hc_mult) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots_got, (size_t)(lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_post, h_prev_post.data(), h_prev_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_quant_hc_int8_g128(d_down, d_down_i8, d_down_sc, lowrank, k_dim, nullptr));
    ES_CHECK(es_quant_hc_int8_g128(d_inj, d_inj_i8, d_inj_sc, hc_mult, k_dim, nullptr));
    ES_CHECK(es_quantize_gr_up_repack_i8(d_up, d_up_i8, d_up_sc, hc_mult, hidden_dim, lowrank, nullptr));

    // Reference: 3-launch sequence (es_gr_apply_and_norm_quant_int8_f32 + es_gr_mix_int8_prenorm_f32)
    CUDA_CHECK(cudaMemcpy(d_streams_ref, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_and_norm_quant_int8_f32(
        d_streams_ref, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
    ES_CHECK(es_gr_mix_int8_prenorm_f32(
        d_streams_ref, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_ref, d_mix_ref, d_dots_ref, rows, hidden_dim, hc_mult, lowrank, nullptr));

    // Fused: es_gr_apply_down_up_int8_f32
    CUDA_CHECK(cudaMemcpy(d_streams_got, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_down_up_int8_f32(
        d_streams_got, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ref_streams((size_t)k_dim), got_streams((size_t)k_dim);
    std::vector<half> ref_mix_h((size_t)hidden_dim), got_mix_h((size_t)hidden_dim);
    std::vector<float> ref_mix_f((size_t)hidden_dim);
    std::vector<float> ref_post((size_t)hc_mult), got_post((size_t)hc_mult);
    std::vector<float> ref_dots((size_t)lowrank), got_dots((size_t)lowrank);
    CUDA_CHECK(cudaMemcpy(ref_streams.data(), d_streams_ref, ref_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams_got, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_mix_h.data(), d_mix_ref, ref_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_mix_h.data(), d_mix_got, got_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_post.data(), d_post_ref, ref_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_post.data(), d_post_got, got_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_dots.data(), d_dots_ref, ref_dots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_dots.data(), d_dots_got, got_dots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < hidden_dim; ++i) ref_mix_f[i] = f16_to_f32(ref_mix_h[i]);

    ErrStats e_str = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
    ErrStats e_mix = compute_err_f16(got_mix_h.data(), ref_mix_f.data(), (size_t)hidden_dim);
    ErrStats e_post = compute_err_f32(got_post.data(), ref_post.data(), (size_t)hc_mult);
    ErrStats e_dots = compute_err_f32(got_dots.data(), ref_dots.data(), (size_t)lowrank);

    // CUDA Graph capture + multi-replay safety test (warm cap_stream before capture)
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&cap_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_streams_got, h_streams_init.data(), h_streams_init.size() * sizeof(float),
                               cudaMemcpyHostToDevice, cap_stream));
    ES_CHECK(es_gr_apply_down_up_int8_f32(
        d_streams_got, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, reinterpret_cast<es_stream_t>(cap_stream)));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    ES_CHECK(es_gr_apply_down_up_int8_f32(
        d_streams_got, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, reinterpret_cast<es_stream_t>(cap_stream)));
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    for (int rep = 0; rep < 4; ++rep) {
        CUDA_CHECK(cudaMemcpyAsync(d_streams_got, h_streams_init.data(), h_streams_init.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, cap_stream));
        CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    CUDA_CHECK(cudaMemcpy(got_mix_h.data(), d_mix_got, got_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_graph = compute_err_f16(got_mix_h.data(), ref_mix_f.data(), (size_t)hidden_dim);
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));

    // Fail-closed negative test: capturing on an unwarmed stream must return ES_ERR_CUDA
    // rather than launching with NULL stream-keyed scratch buffers.
    cudaStream_t unwarmed_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&unwarmed_stream));
    cudaGraph_t unwarmed_graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(unwarmed_stream, cudaStreamCaptureModeGlobal));
    es_status_t unwarmed_rc = es_gr_apply_down_up_int8_f32(
        d_streams_got, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, reinterpret_cast<es_stream_t>(unwarmed_stream));
    cudaError_t end_err = cudaStreamEndCapture(unwarmed_stream, &unwarmed_graph);
    if (unwarmed_graph != nullptr) CUDA_CHECK(cudaGraphDestroy(unwarmed_graph));
    CUDA_CHECK(cudaStreamDestroy(unwarmed_stream));
    if (end_err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    CUDA_CHECK(cudaGetLastError());
    if (unwarmed_rc != ES_ERR_CUDA) {
        fprintf(stderr, "FAIL: unwarmed capture stream expected ES_ERR_CUDA (%d), got %d\n",
                (int)ES_ERR_CUDA, (int)unwarmed_rc);
        std::exit(1);
    }

    const int wu = std::max(args.warmup, 20);
    const int it = std::max(args.iters, 200);
    CudaTimer timer;
    float us_apply = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_and_norm_quant_int8_f32(
            d_streams_ref, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
    }, wu, it);
    float us_prenorm = timer.measure_us([&]() {
        ES_CHECK(es_gr_mix_int8_prenorm_f32(
            d_streams_ref, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_ref, d_mix_ref, d_dots_ref, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, wu, it);
    float us_3launch = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_and_norm_quant_int8_f32(
            d_streams_ref, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
        ES_CHECK(es_gr_mix_int8_prenorm_f32(
            d_streams_ref, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_ref, d_mix_ref, d_dots_ref, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, wu, it);
    float us_fused = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_down_up_int8_f32(
            d_streams_got, d_sub, d_prev_post, d_nw,
            d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, wu, it);

    float mx = std::max(std::max(e_str.max_abs, e_mix.max_abs),
                        std::max(std::max(e_post.max_abs, e_dots.max_abs), e_graph.max_abs));
    float rl2 = std::max(std::max(e_str.rel_l2, e_mix.rel_l2),
                         std::max(std::max(e_post.rel_l2, e_dots.rel_l2), e_graph.rel_l2));
    double bytes = (double)(h_down.size() + h_up.size() + h_inj.size()) + (double)h_streams_init.size() * 8.0;
    bool pass = (mx < 1.0e-2f && rl2 < 1.0e-2f);
    char label[64];
    std::snprintf(label, sizeof(label), "gr_apply_down_up_i8_h%d_m%d_lr%d", hidden_dim, hc_mult, lowrank);
    report_case(label, pass, mx, rl2, us_fused, bytes, 0.0, fails);
    std::printf("  [h=%d m=%d lr=%d] 3-launch=%.2f us (apply=%.2f + prenorm=%.2f) vs fused=%.2f us (%.2fx, delta=%+.2f us) | errs: str=%.2e mix=%.2e post=%.2e dots=%.2e graph=%.2e\n",
                hidden_dim, hc_mult, lowrank, us_3launch, us_apply, us_prenorm, us_fused,
                us_3launch / us_fused, us_fused - us_3launch,
                e_str.max_abs, e_mix.max_abs, e_post.max_abs, e_dots.max_abs, e_graph.max_abs);

    CUDA_CHECK(cudaFree(d_streams_ref)); CUDA_CHECK(cudaFree(d_streams_got));
    CUDA_CHECK(cudaFree(d_sub));         CUDA_CHECK(cudaFree(d_prev_post));
    CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_down_i8));
    CUDA_CHECK(cudaFree(d_up_i8));
    CUDA_CHECK(cudaFree(d_inj_i8));
    CUDA_CHECK(cudaFree(d_down_sc));
    CUDA_CHECK(cudaFree(d_up_sc));
    CUDA_CHECK(cudaFree(d_inj_sc));
    CUDA_CHECK(cudaFree(d_post_ref));    CUDA_CHECK(cudaFree(d_post_got));
    CUDA_CHECK(cudaFree(d_mix_ref));     CUDA_CHECK(cudaFree(d_mix_got));
    CUDA_CHECK(cudaFree(d_dots_ref));    CUDA_CHECK(cudaFree(d_dots_got));
}

void run_gr_prefill_fused(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x6256u);
    const int32_t rows = args.bench ? 512 : 256;
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const float eps = 1e-6f;

    std::vector<float> h_streams_init((size_t)rows * k_dim);
    std::vector<half> h_sub((size_t)rows * hidden_dim);
    std::vector<float> h_prev_post((size_t)rows * hc_mult);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams_init, rng, -0.4f, 0.4f);
    fill_rand_f16(h_sub, rng, -0.25f, 0.25f);
    fill_rand_f32(h_prev_post, rng, 0.2f, 1.5f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.12f, 0.12f);
    fill_rand_f16(h_up, rng, -0.12f, 0.12f);
    fill_rand_f16(h_inj, rng, -0.12f, 0.12f);

    float *d_streams = nullptr, *d_prev_post = nullptr, *d_post = nullptr, *d_dots = nullptr;
    half *d_sub = nullptr, *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr, *d_mix = nullptr;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_prev_post, h_prev_post.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_post, (size_t)rows * hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_post, h_prev_post.data(), h_prev_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Accuracy run from clean initial streams.
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_and_norm_prefill_f32(d_streams, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
    ES_CHECK(es_gr_mix_prenorm_f32(d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
                                   rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_mix((size_t)rows * hidden_dim);
    std::vector<float> h_post((size_t)rows * hc_mult);
    CUDA_CHECK(cudaMemcpy(h_mix.data(), d_mix, h_mix.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify 8 sampled rows against host FP32 reference.
    std::vector<float> ref_mix_all, ref_post_all;
    std::vector<half> got_mix_all;
    std::vector<float> got_post_all;
    const int step = std::max<int>(1, rows / 8);
    std::vector<float> s_upd((size_t)k_dim);
    for (int r = 0; r < rows; r += step) {
        for (int h = 0; h < hc_mult; ++h) {
            float pw = h_prev_post[(size_t)r * hc_mult + h];
            for (int d = 0; d < hidden_dim; ++d) {
                s_upd[(size_t)h * hidden_dim + d] =
                    h_streams_init[(size_t)r * k_dim + (size_t)h * hidden_dim + d] +
                    pw * f16_to_f32(h_sub[(size_t)r * hidden_dim + d]);
            }
        }
        std::vector<float> rp((size_t)hc_mult), rm((size_t)hidden_dim);
        ref_gr_mix_row_f32(s_upd.data(), h_nw.data(), h_down.data(), h_up.data(), h_inj.data(),
                           eps, hidden_dim, hc_mult, lowrank, rp.data(), rm.data());
        ref_mix_all.insert(ref_mix_all.end(), rm.begin(), rm.end());
        ref_post_all.insert(ref_post_all.end(), rp.begin(), rp.end());
        got_mix_all.insert(got_mix_all.end(), h_mix.begin() + (size_t)r * hidden_dim,
                           h_mix.begin() + (size_t)(r + 1) * hidden_dim);
        got_post_all.insert(got_post_all.end(), h_post.begin() + (size_t)r * hc_mult,
                            h_post.begin() + (size_t)(r + 1) * hc_mult);
    }

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_and_norm_prefill_f32(d_streams, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
        ES_CHECK(es_gr_mix_prenorm_f32(d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
                                       rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    ErrStats e_mix = compute_err_f16(got_mix_all.data(), ref_mix_all.data(), ref_mix_all.size());
    ErrStats e_post = compute_err_f32(got_post_all.data(), ref_post_all.data(), ref_post_all.size());
    float mx = std::max(e_mix.max_abs, e_post.max_abs);
    double flops = 2.0 * (double)rows * (double)k_dim * (double)(2 * lowrank + hc_mult);
    char label[64];
    std::snprintf(label, sizeof(label), "gr_apply_norm_prenorm_r%d_h1024", rows);
    bool pass = (e_mix.rel_l2 < 1.5e-2f && mx < 0.08f);
    report_case(label, pass, mx, e_mix.rel_l2, us, 0.0, flops, fails);

    CUDA_CHECK(cudaFree(d_streams));
    CUDA_CHECK(cudaFree(d_sub));
    CUDA_CHECK(cudaFree(d_prev_post));
    CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_post));
    CUDA_CHECK(cudaFree(d_mix));
    CUDA_CHECK(cudaFree(d_dots));
}

void run_hc_collapse(int32_t rows, const TestArgs& args, int& fails) {
    Xorshift32 rng(0xC011u + (uint32_t)rows);
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const float eps = 1e-6f;

    std::vector<float> h_streams((size_t)rows * k_dim);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.12f, 0.12f);
    fill_rand_f16(h_up, rng, -0.12f, 0.12f);

    float* d_streams = nullptr;
    half *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_hc_collapse_f16(d_streams, d_nw, d_down, d_up, eps, d_out,
                                    rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_out((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

    const int step = std::max<int>(1, rows / 8);
    std::vector<float> ref_all;
    std::vector<half> got_all;
    for (int r = 0; r < rows; r += step) {
        std::vector<float> rm((size_t)hidden_dim);
        ref_gr_mix_row_f32(h_streams.data() + (size_t)r * k_dim,
                           h_nw.data(), h_down.data(), h_up.data(), nullptr,
                           eps, hidden_dim, hc_mult, lowrank, nullptr, rm.data());
        ref_all.insert(ref_all.end(), rm.begin(), rm.end());
        got_all.insert(got_all.end(), h_out.begin() + (size_t)r * hidden_dim,
                       h_out.begin() + (size_t)(r + 1) * hidden_dim);
    }

    ErrStats err = compute_err_f16(got_all.data(), ref_all.data(), ref_all.size());
    double bytes = (rows == 1) ? (double)(h_down.size() + h_up.size()) * 2.0 + (double)h_streams.size() * 4.0 : 0.0;
    double flops = (rows > 1) ? 4.0 * (double)rows * (double)k_dim * (double)lowrank : 0.0;
    char label[64];
    std::snprintf(label, sizeof(label), "hc_collapse_r%d_h1024_m4_lr256", rows);
    bool pass = (err.rel_l2 < 1.5e-2f && err.max_abs < 0.08f);
    report_case(label, pass, err.max_abs, err.rel_l2, us, bytes, flops, fails);

    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_out));
}


void run_gr_mix_prefill_f16_fast_r191_r2048(const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const float eps = 1e-6f;
    const int32_t row_list[2] = {191, 2048};

    Xorshift32 rng(0x62F1u);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.12f, 0.12f);
    fill_rand_f16(h_up, rng, -0.12f, 0.12f);
    fill_rand_f16(h_inj, rng, -0.12f, 0.12f);

    half *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_2048 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<float> h_streams((size_t)rows * k_dim);
        fill_rand_f32(h_streams, rng, -0.4f, 0.4f);

        float *d_streams = nullptr, *d_post = nullptr, *d_dots = nullptr;
        half* d_mix = nullptr;
        CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_post, (size_t)rows * hc_mult * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mix, (size_t)rows * hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dots, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gr_mix_f32(d_streams, d_nw, d_down, d_up, d_inj, eps,
                                   d_post, d_mix, d_dots, rows, hidden_dim, hc_mult, lowrank, nullptr));
        }, args.warmup, args.iters);
        if (rows == 2048) us_2048 = us;

        std::vector<half> h_mix((size_t)rows * hidden_dim);
        std::vector<float> h_post((size_t)rows * hc_mult);
        CUDA_CHECK(cudaMemcpy(h_mix.data(), d_mix, h_mix.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> ref_mix_all, ref_post_all, got_post_all;
        std::vector<half> got_mix_all;
        const int step = std::max<int>(1, rows / 8);
        for (int r = 0; r < rows; r += step) {
            std::vector<float> rp((size_t)hc_mult), rm((size_t)hidden_dim);
            ref_gr_mix_row_f32(h_streams.data() + (size_t)r * k_dim,
                               h_nw.data(), h_down.data(), h_up.data(), h_inj.data(),
                               eps, hidden_dim, hc_mult, lowrank, rp.data(), rm.data());
            ref_mix_all.insert(ref_mix_all.end(), rm.begin(), rm.end());
            ref_post_all.insert(ref_post_all.end(), rp.begin(), rp.end());
            got_mix_all.insert(got_mix_all.end(),
                               h_mix.begin() + (size_t)r * hidden_dim,
                               h_mix.begin() + (size_t)(r + 1) * hidden_dim);
            got_post_all.insert(got_post_all.end(),
                                h_post.begin() + (size_t)r * hc_mult,
                                h_post.begin() + (size_t)(r + 1) * hc_mult);
        }

        ErrStats e_mix = compute_err_f16(got_mix_all.data(), ref_mix_all.data(), ref_mix_all.size());
        ErrStats e_post = compute_err_f32(got_post_all.data(), ref_post_all.data(), ref_post_all.size());
        float mx = std::max(e_mix.max_abs, e_post.max_abs);
        worst_abs = std::max(worst_abs, mx);
        worst_rel = std::max(worst_rel, e_mix.rel_l2);
        if (!(e_mix.rel_l2 < 2.0e-2f && mx < 0.12f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_streams));
        CUDA_CHECK(cudaFree(d_post));
        CUDA_CHECK(cudaFree(d_mix));
        CUDA_CHECK(cudaFree(d_dots));
    }

    double flops = 2.0 * 2048.0 * (double)k_dim * (double)(2 * lowrank + hc_mult);
    report_case("gr_mix_prefill_f16_fast_r191_r2048", all_ok, worst_abs, worst_rel, us_2048, 0.0, flops, fails);
    if (args.bench) {
        std::printf("BENCH gr_mix_prefill_r2048_us %.2f\n", (double)us_2048);
    }

    CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));
}


void ref_ple_inject_seq(
    std::vector<float>& streams,
    const std::vector<half>& key_f16,
    const std::vector<half>& val_f16,
    const std::vector<half>& norm_key_w,
    const std::vector<half>& norm_query_w,
    const std::vector<half>& norm_conv_w,
    const std::vector<half>& conv1d_w,
    std::vector<float>& conv_state,
    const std::vector<int32_t>& slots_vec,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps)
{
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t win = (conv_k > 1 && dilation > 0) ? (conv_k - 1) * dilation : 0;
    const float gate_scale = 1.0f / std::sqrt((float)hidden_dim);

    for (int32_t r = 0; r < rows; ++r) {
        int32_t slot = (r < (int32_t)slots_vec.size()) ? slots_vec[r] : 0;
        if (slot < 0 || slot >= max_slots) slot = 0;
        for (int32_t h = 0; h < hc_mult; ++h) {
            const int32_t base = h * hidden_dim;
            const size_t s_base = (size_t)r * hc_hidden + base;
            const size_t v_base = (size_t)r * hidden_dim;

            double sq_k = 0.0, sq_q = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float kv = f16_to_f32(key_f16[s_base + d]);
                float qv = streams[s_base + d];
                sq_k += (double)kv * kv;
                sq_q += (double)qv * qv;
            }
            float inv_k = 1.0f / std::sqrt((float)(sq_k / hidden_dim) + eps);
            float inv_q = 1.0f / std::sqrt((float)(sq_q / hidden_dim) + eps);

            double dot = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float kn = f16_to_f32(key_f16[s_base + d]) * inv_k * (1.0f + f16_to_f32(norm_key_w[base + d]));
                float qn = streams[s_base + d] * inv_q * (1.0f + f16_to_f32(norm_query_w[base + d]));
                dot += (double)qn * kn;
            }
            float g = (float)dot * gate_scale;
            float ag = std::max(std::fabs(g), 1e-6f);
            float ss = (g > 0.0f) ? std::sqrt(ag) : ((g < 0.0f) ? -std::sqrt(ag) : 0.0f);
            float sig = 1.0f / (1.0f + std::exp(-ss));

            std::vector<float> gv((size_t)hidden_dim);
            double sq_c = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                gv[d] = sig * f16_to_f32(val_f16[v_base + d]);
                streams[s_base + d] += gv[d];
                sq_c += (double)gv[d] * gv[d];
            }
            float inv_c = 1.0f / std::sqrt((float)(sq_c / hidden_dim) + eps);

            const size_t slot_st_base = (size_t)slot * win * hc_hidden + base;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float gn = gv[d] * inv_c * (1.0f + f16_to_f32(norm_conv_w[base + d]));
                int32_t c = base + d;
                float conv_sum = gn * f16_to_f32(conv1d_w[(size_t)c * conv_k + (conv_k - 1)]);
                for (int32_t tap = 0; tap < conv_k - 1; ++tap) {
                    int32_t hist_t = win - (conv_k - 1 - tap) * dilation;
                    if (hist_t >= 0 && hist_t < win) {
                        float hv = conv_state[slot_st_base + (size_t)hist_t * hc_hidden + d];
                        conv_sum += hv * f16_to_f32(conv1d_w[(size_t)c * conv_k + tap]);
                    }
                }
                for (int32_t t = 0; t < win - 1; ++t) {
                    conv_state[slot_st_base + (size_t)t * hc_hidden + d] =
                        conv_state[slot_st_base + (size_t)(t + 1) * hc_hidden + d];
                }
                conv_state[slot_st_base + (size_t)(win - 1) * hc_hidden + d] = gn;
                streams[s_base + d] += silu_host(conv_sum);
            }
        }
    }
}

void run_ple_inject_and_verify_tests(int& fails) {
    Xorshift32 rng(0x91E01u);
    const int32_t hidden_dim = 128;
    const int32_t hc_mult = 4;
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t conv_k = 4;
    const int32_t dilation = 2;
    const int32_t win = (conv_k - 1) * dilation;  // 6
    const int32_t max_slots = 2;
    const float eps = 1e-6f;

    std::vector<half> h_nk((size_t)hc_hidden), h_nq((size_t)hc_hidden), h_nc((size_t)hc_hidden);
    std::vector<half> h_cw((size_t)hc_hidden * conv_k);
    std::vector<float> h_cstate0((size_t)max_slots * win * hc_hidden);
    fill_rand_f16(h_nk, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nq, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nc, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cw, rng, -0.25f, 0.25f);
    fill_rand_f32(h_cstate0, rng, -0.3f, 0.3f);

    half *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr, *d_cw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nk, h_nk.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nq, h_nq.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nc, h_nc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));

    // 1. es_ple_inject_f32: test both rows=4 (serial path) and rows=8 (parallel path) vs CPU reference
    {
        float worst_abs = 0.0f, worst_rel = 0.0f;
        bool all_ok = true;
        const int32_t row_list[2] = {4, 8};
        for (int ci = 0; ci < 2; ++ci) {
            const int32_t rows = row_list[ci];
            std::vector<float> h_streams((size_t)rows * hc_hidden);
            std::vector<half> h_key((size_t)rows * hc_hidden), h_val((size_t)rows * hidden_dim);
            fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
            fill_rand_f16(h_key, rng, -0.4f, 0.4f);
            fill_rand_f16(h_val, rng, -0.4f, 0.4f);
            std::vector<int32_t> h_slots((size_t)rows, 1);

            std::vector<float> ref_streams = h_streams;
            std::vector<float> ref_cstate = h_cstate0;
            ref_ple_inject_seq(ref_streams, h_key, h_val, h_nk, h_nq, h_nc, h_cw,
                               ref_cstate, h_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);

            float *d_streams = nullptr, *d_cstate = nullptr;
            half *d_key = nullptr, *d_val = nullptr;
            int32_t* d_slots = nullptr;
            CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_cstate, h_cstate0.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate0.data(), h_cstate0.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            ES_CHECK(es_ple_inject_f32(d_streams, d_key, d_val, d_nk, d_nq, d_nc, d_cw,
                                       d_cstate, d_slots, rows, hidden_dim, hc_mult,
                                       conv_k, dilation, max_slots, eps, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got_streams(h_streams.size()), got_cstate(h_cstate0.size());
            CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_cstate.data(), d_cstate, got_cstate.size() * sizeof(float), cudaMemcpyDeviceToHost));

            ErrStats es = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
            ErrStats ec = compute_err_f32(got_cstate.data(), ref_cstate.data(), ref_cstate.size());
            worst_abs = std::max(worst_abs, std::max(es.max_abs, ec.max_abs));
            worst_rel = std::max(worst_rel, std::max(es.rel_l2, ec.rel_l2));
            if (!(es.max_abs < 2.0e-4f && ec.max_abs < 2.0e-4f)) all_ok = false;

            CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_cstate));
            CUDA_CHECK(cudaFree(d_key));     CUDA_CHECK(cudaFree(d_val));
            CUDA_CHECK(cudaFree(d_slots));
        }
        report_case("ple_inject_f32_gpu_vs_cpu", all_ok, worst_abs, worst_rel, 0.0f, 0.0, 0.0, fails);
    }

    // 2. es_ple_inject_verify_f32 + es_ple_commit_verify_f32 vs CPU reference
    {
        const int32_t rows = 4;
        const int32_t keep_n = 2;
        std::vector<float> h_streams((size_t)rows * hc_hidden);
        std::vector<half> h_key((size_t)rows * hc_hidden), h_val((size_t)rows * hidden_dim);
        fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
        fill_rand_f16(h_key, rng, -0.4f, 0.4f);
        fill_rand_f16(h_val, rng, -0.4f, 0.4f);
        std::vector<int32_t> h_slots((size_t)rows, 0);

        // Reference streams after all 4 verify rows
        std::vector<float> ref_streams = h_streams;
        std::vector<float> ref_cstate_all = h_cstate0;
        ref_ple_inject_seq(ref_streams, h_key, h_val, h_nk, h_nq, h_nc, h_cw,
                           ref_cstate_all, h_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);
        // Reference committed conv_state after keep_n = 2 accepted tokens
        std::vector<float> ref_streams_keep = h_streams;
        std::vector<float> ref_cstate_keep = h_cstate0;
        ref_ple_inject_seq(ref_streams_keep, h_key, h_val, h_nk, h_nq, h_nc, h_cw,
                           ref_cstate_keep, h_slots, keep_n, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);

        float *d_streams = nullptr, *d_cstate = nullptr, *d_stage_cstate = nullptr;
        half *d_key = nullptr, *d_val = nullptr;
        int32_t* d_slots = nullptr;
        const size_t slot_cstate_elems = (size_t)win * hc_hidden;
        CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cstate, h_cstate0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stage_cstate, slot_cstate_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate0.data(), h_cstate0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_stage_cstate, h_cstate0.data(), slot_cstate_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_ple_prealloc_verify(rows, hc_hidden, nullptr));
        ES_CHECK(es_ple_inject_verify_f32(d_streams, d_key, d_val, d_nk, d_nq, d_nc, d_cw,
                                          d_cstate, d_slots, rows, hidden_dim, hc_mult,
                                          conv_k, dilation, max_slots, eps, nullptr));
        ES_CHECK(es_ple_commit_verify_f32(d_cstate, d_stage_cstate, keep_n, win, hc_hidden, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_streams(h_streams.size()), got_cstate(slot_cstate_elems);
        CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cstate.data(), d_cstate, slot_cstate_elems * sizeof(float), cudaMemcpyDeviceToHost));

        ErrStats es = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
        ErrStats ec = compute_err_f32(got_cstate.data(), ref_cstate_keep.data(), slot_cstate_elems);
        bool pass = (es.max_abs < 2.0e-4f && ec.max_abs < 2.0e-4f);
        report_case("ple_verify_commit_f32_gpu_vs_cpu", pass,
                    std::max(es.max_abs, ec.max_abs), std::max(es.rel_l2, ec.rel_l2),
                    0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_streams));
        CUDA_CHECK(cudaFree(d_cstate));
        CUDA_CHECK(cudaFree(d_stage_cstate));
        CUDA_CHECK(cudaFree(d_key));
        CUDA_CHECK(cudaFree(d_val));
        CUDA_CHECK(cudaFree(d_slots));
    }

    CUDA_CHECK(cudaFree(d_nk)); CUDA_CHECK(cudaFree(d_nq));
    CUDA_CHECK(cudaFree(d_nc)); CUDA_CHECK(cudaFree(d_cw));
}


void run_gr_mix_law33_sabotage_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);
    const int32_t rows = 1, hidden_dim = 1024, hc_mult = 4, lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    Xorshift32 rng(0x6C421Au);
    std::vector<float> h_s(k_dim);
    std::vector<half> h_nw(k_dim), h_down((size_t)lowrank * k_dim), h_up((size_t)k_dim * lowrank), h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_s, rng, -0.5f, 0.5f);
    fill_rand_f16(h_nw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_down, rng, -0.05f, 0.05f);
    fill_rand_f16(h_up, rng, -0.05f, 0.05f);
    fill_rand_f16(h_inj, rng, -0.2f, 0.2f);

    law33::GuardedBuf<float> g_s(k_dim), g_post(hc_mult), g_post_sab(hc_mult);
    law33::GuardedBuf<float> g_dots((size_t)rows * (lowrank + hc_mult));
    law33::GuardedBuf<half> g_nw(k_dim), g_down(h_down.size()), g_up(h_up.size()), g_inj(h_inj.size());
    law33::GuardedBuf<half> g_mix(hidden_dim), g_mix_sab(hidden_dim);
    g_s.upload(h_s);
    g_nw.upload(h_nw);
    g_down.upload(h_down);
    g_up.upload(h_up);
    g_inj.upload(h_inj);
    g_post.poison_and_verify(1); g_mix.poison_and_verify(2);
    g_post_sab.poison_and_verify(3); g_mix_sab.poison_and_verify(4);

    ES_CHECK(es_gr_mix_f32(g_s.cptr(), g_nw.cptr(), g_down.cptr(), g_up.cptr(), g_inj.cptr(),
                           1e-6f, g_post.ptr(), g_mix.ptr(), g_dots.ptr(),
                           rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto post_ref = g_post.download();
    auto mix_ref = g_mix.download();
    bool fin_ok = true;
    for (float v : post_ref) if (!std::isfinite(v)) fin_ok = false;
    for (half h : mix_ref) if (!std::isfinite(f16_to_f32(h))) fin_ok = false;
    bool can_ok = g_post.verify_canaries("gr_mix_post") && g_mix.verify_canaries("gr_mix_out");

    // Negative-control sabotage arm: perturb inject_w and assert post_out diverges.
    std::vector<half> h_inj_sab = h_inj;
    for (int i = 0; i < k_dim; ++i) h_inj_sab[i] = f32_to_f16(f16_to_f32(h_inj[i]) + 2.0f);
    g_inj.upload(h_inj_sab);
    ES_CHECK(es_gr_mix_f32(g_s.cptr(), g_nw.cptr(), g_down.cptr(), g_up.cptr(), g_inj.cptr(),
                           1e-6f, g_post_sab.ptr(), g_mix_sab.ptr(), g_dots.ptr(),
                           rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto post_sab = g_post_sab.download();
    float sab_diff = 0.0f;
    for (int i = 0; i < hc_mult; ++i) sab_diff = std::max(sab_diff, std::fabs(post_ref[i] - post_sab[i]));
    bool sab_ok = (sab_diff > 1e-2f) && g_post_sab.verify_canaries("gr_mix_post_sab");
    report_case("gr_mix_f32_sabotage_inject_red", fin_ok && can_ok && sab_ok,
                sab_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    g_inj.upload(h_inj);
    const double bytes_moved = static_cast<double>(
        (size_t)(k_dim + hc_mult) * sizeof(float) +
        ((size_t)k_dim + h_down.size() + h_up.size() + h_inj.size() + (size_t)hidden_dim) * sizeof(half));
    auto rm = law33::measure_roofline(3, 20, bytes_moved, [&]() {
        ES_CHECK(es_gr_mix_f32(g_s.cptr(), g_nw.cptr(), g_down.cptr(), g_up.cptr(), g_inj.cptr(),
                               1e-6f, g_post.ptr(), g_mix.ptr(), g_dots.ptr(),
                               rows, hidden_dim, hc_mult, lowrank, nullptr));
    });
    law33::report_roofline("gr_mix_f32_roofline", fin_ok && can_ok,
                           fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                           "GR-Mix decode 1x1024x4 lowrank=256 bytes moved", fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gr_mix_hc_ple (%s) ===\n", args.bench ? "bench" : "quick");
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "FAIL: no CUDA device available\n");
        return 1;
    }
    int fails = 0;

    run_ple_inject_and_verify_tests(fails);
    run_gr_int8_decode(args, fails);
    run_gr_apply_down_up_int8_case(2560, 4, 256, args, fails);
    run_gr_apply_down_up_int8_case(2048, 4, 256, args, fails);
    run_gr_prefill_fused(args, fails);
    run_gr_mix_prefill_f16_fast_r191_r2048(args, fails);
    run_hc_collapse(1, args, fails);
    run_hc_collapse(2048, args, fails);
    run_gr_mix_law33_sabotage_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
