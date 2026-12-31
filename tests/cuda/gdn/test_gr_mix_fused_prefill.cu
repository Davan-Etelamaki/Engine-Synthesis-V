// Scope: GR-Mix fused prefill, INT8 verification/repack, and multi-row PLE injection verification.
// Targets: es_gr_apply_and_norm_{inject_prefill,quant_int8}_f32, es_gr_apply_down_up_int8{,_f16inj}_f32,
//   es_gr_mix{,_int8}{,_prenorm}_f32, es_ple_inject_f32, es_quant_hc_int8_g128, es_quantize_gr_up_repack_i8.
// Invariants: max_abs and rel_l2 bounds vs FP32 reference across decode and prefill shapes.
#include "es_kernels/gr_mix.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

extern "C" {

es_status_t es_gr_apply_and_norm_inject_prefill_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, const void* inject_w, int32_t inject_is_bf16,
    float rms_eps, float* post_out, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream);

es_status_t es_gr_apply_down_up_int8_f16inj_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream);

}  // extern "C"

namespace {

static void ref_gr_mix_row_f32(
    const float* s_row,
    const half* hc_norm_w,
    const half* down_w,
    const half* up_w,
    const float* inject_w_f32,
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
    for (int32_t h = 0; h < hc_mult; ++h) {
        double sq = 0.0;
        for (int32_t d = 0; d < hidden_dim; ++d) {
            float v = s_row[(size_t)h * hidden_dim + d];
            sq += (double)v * (double)v;
        }
        float rmr = 1.0f / std::sqrt((float)(sq / (double)hidden_dim) + rms_eps);
        for (int32_t d = 0; d < hidden_dim; ++d) {
            float nw = hc_norm_w ? (1.0f + f16_to_f32(hc_norm_w[(size_t)h * hidden_dim + d])) : 1.0f;
            norm_s[(size_t)h * hidden_dim + d] = s_row[(size_t)h * hidden_dim + d] * rmr * nw;
        }
    }

    std::vector<float> t((size_t)lowrank);
    for (int32_t j = 0; j < lowrank; ++j) {
        double dot = 0.0;
        const half* w_row = down_w + (size_t)j * k_dim;
        for (int32_t k = 0; k < k_dim; ++k) {
            dot += (double)norm_s[(size_t)k] * (double)f16_to_f32(w_row[k]);
        }
        float scaled = (float)dot * inv_hc;
        t[(size_t)j] = scaled / (1.0f + std::exp(-scaled));
    }

    if (inject_w_f32 && post_out) {
        for (int32_t o = 0; o < hc_mult; ++o) {
            double dot = 0.0;
            const float* w_row = inject_w_f32 + (size_t)o * k_dim;
            for (int32_t k = 0; k < k_dim; ++k) {
                dot += (double)norm_s[(size_t)k] * (double)w_row[k];
            }
            float scaled = (float)dot * inv_hc;
            post_out[o] = 2.0f / (1.0f + std::exp(-scaled));
        }
    }

    for (int32_t d = 0; d < hidden_dim; ++d) {
        double mix = 0.0;
        for (int32_t h = 0; h < hc_mult; ++h) {
            double g = 0.0;
            const half* u_row = up_w + ((size_t)h * hidden_dim + d) * lowrank;
            for (int32_t j = 0; j < lowrank; ++j) {
                g += (double)t[(size_t)j] * (double)f16_to_f32(u_row[j]);
            }
            double sig = 1.0 / (1.0 + std::exp(-g));
            mix += sig * (double)norm_s[(size_t)h * hidden_dim + d];
        }
        mixed_out[d] = (float)(mix * (double)inv_hc);
    }
}

static void run_fused_prefill_case(
    int32_t rows, int32_t hidden_dim, int32_t lowrank, bool use_bf16_inject,
    bool use_prenorm_inject, const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x4C01u ^ (uint32_t)(rows * 17 + hidden_dim * 7 + (use_bf16_inject ? 3 : 0) + (use_prenorm_inject ? 11 : 0)));
    const int32_t hc_mult = 4;
    const int32_t k_dim = hc_mult * hidden_dim;
    const float eps = 1e-6f;
    const float w_scale = 0.05f;

    std::vector<float> h_streams_init((size_t)rows * k_dim);
    std::vector<half> h_sub((size_t)rows * hidden_dim);
    std::vector<float> h_prev_post((size_t)rows * hc_mult);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj_f16((size_t)hc_mult * k_dim);
    std::vector<__nv_bfloat16> h_inj_bf16((size_t)hc_mult * k_dim);
    std::vector<float> h_inj_ref((size_t)hc_mult * k_dim);

    fill_rand_f32(h_streams_init, rng, -0.35f, 0.35f);
    fill_rand_f16(h_sub, rng, -0.2f, 0.2f);
    fill_rand_f32(h_prev_post, rng, 0.3f, 1.2f);
    fill_rand_f16(h_nw, rng, -0.08f, 0.08f);
    fill_rand_f16(h_down, rng, -w_scale, w_scale);
    fill_rand_f16(h_up, rng, -w_scale, w_scale);
    for (size_t i = 0; i < h_inj_ref.size(); ++i) {
        float v = rng.next_f32(-w_scale, w_scale);
        if (use_bf16_inject) {
            h_inj_bf16[i] = f32_to_bf16(v);
            h_inj_ref[i] = bf16_to_f32(h_inj_bf16[i]);
            h_inj_f16[i] = f32_to_f16(h_inj_ref[i]);
        } else {
            h_inj_f16[i] = f32_to_f16(v);
            h_inj_ref[i] = f16_to_f32(h_inj_f16[i]);
            h_inj_bf16[i] = f32_to_bf16(h_inj_ref[i]);
        }
    }

    float *d_streams = nullptr, *d_prev_post = nullptr, *d_post = nullptr, *d_dots = nullptr;
    half *d_sub = nullptr, *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_mix = nullptr;
    void* d_inj = nullptr;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_prev_post, h_prev_post.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj_f16.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_post, (size_t)rows * hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_post, h_prev_post.data(), h_prev_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    if (use_bf16_inject) {
        CUDA_CHECK(cudaMemcpy(d_inj, h_inj_bf16.data(), h_inj_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(d_inj, h_inj_f16.data(), h_inj_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_streams, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    {
        cudaStream_t prewarm_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&prewarm_stream, cudaStreamNonBlocking));
        ES_CHECK(es_gr_mix_prewarm_scratch((es_stream_t)prewarm_stream));
        CUDA_CHECK(cudaStreamDestroy(prewarm_stream));
    }
    if (use_prenorm_inject) {
        ES_CHECK(es_gr_apply_and_norm_inject_prefill_f32(
            d_streams, d_sub, d_prev_post, d_nw, d_inj, use_bf16_inject ? 1 : 0,
            eps, d_post, rows, hidden_dim, hc_mult, nullptr));
        ES_CHECK(es_gr_mix_prenorm_f32(
            d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
            rows, hidden_dim, hc_mult, lowrank, nullptr));
    } else {
        ES_CHECK(es_gr_mix_f32(
            d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
            rows, hidden_dim, hc_mult, lowrank, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_mix((size_t)rows * hidden_dim);
    std::vector<float> h_post((size_t)rows * hc_mult);
    CUDA_CHECK(cudaMemcpy(h_mix.data(), d_mix, h_mix.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref_mix_all, ref_post_all, got_post_all;
    std::vector<half> got_mix_all;
    const int step = std::max<int>(1, rows / 8);
    std::vector<float> s_upd((size_t)k_dim);
    for (int r = 0; r < rows; r += step) {
        for (int h = 0; h < hc_mult; ++h) {
            float pw = h_prev_post[(size_t)r * hc_mult + h];
            for (int d = 0; d < hidden_dim; ++d) {
                float base = h_streams_init[(size_t)r * k_dim + (size_t)h * hidden_dim + d];
                s_upd[(size_t)h * hidden_dim + d] = use_prenorm_inject
                    ? (base + pw * f16_to_f32(h_sub[(size_t)r * hidden_dim + d]))
                    : base;
            }
        }
        std::vector<float> rp((size_t)hc_mult), rm((size_t)hidden_dim);
        ref_gr_mix_row_f32(
            s_upd.data(), h_nw.data(), h_down.data(), h_up.data(), h_inj_ref.data(),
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
        if (use_prenorm_inject) {
            ES_CHECK(es_gr_apply_and_norm_inject_prefill_f32(
                d_streams, d_sub, d_prev_post, d_nw, d_inj, use_bf16_inject ? 1 : 0,
                eps, d_post, rows, hidden_dim, hc_mult, nullptr));
            ES_CHECK(es_gr_mix_prenorm_f32(
                d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
                rows, hidden_dim, hc_mult, lowrank, nullptr));
        } else {
            ES_CHECK(es_gr_mix_f32(
                d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
                rows, hidden_dim, hc_mult, lowrank, nullptr));
        }
    }, args.warmup, args.iters);

    ErrStats e_mix = compute_err_f16(got_mix_all.data(), ref_mix_all.data(), ref_mix_all.size());
    ErrStats e_post = compute_err_f32(got_post_all.data(), ref_post_all.data(), ref_post_all.size());
    float mx = std::max(e_mix.max_abs, e_post.max_abs);
    double flops = 2.0 * (double)rows * (double)k_dim * (double)(2 * lowrank + hc_mult);
    char label[64];
    std::snprintf(label, sizeof(label), "prefill_%s_%s_r%d_h%d",
                  use_prenorm_inject ? "apply_inj" : "mix_only",
                  use_bf16_inject ? "bf16" : "f16", rows, hidden_dim);
    bool pass = (mx < 2e-3f);
    report_case(label, pass, mx, std::max(e_mix.rel_l2, e_post.rel_l2), us, 0.0, flops, fails);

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

static void run_fused_int8_verify_case(
    int32_t rows, int32_t hidden_dim, int32_t lowrank, const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x4C80u ^ (uint32_t)(rows * 29 + hidden_dim * 13 + lowrank));
    const int32_t hc_mult = 4;
    const int32_t k_dim = hc_mult * hidden_dim;
    const int32_t k_groups = (k_dim + 127) / 128;
    const float eps = 1e-6f;

    std::vector<float> h_streams_init((size_t)rows * k_dim);
    std::vector<half> h_sub((size_t)rows * hidden_dim);
    std::vector<float> h_prev_post((size_t)rows * hc_mult);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams_init, rng, -0.45f, 0.45f);
    fill_rand_f16(h_sub, rng, -0.2f, 0.2f);
    fill_rand_f32(h_prev_post, rng, 0.2f, 1.4f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.08f, 0.08f);
    fill_rand_f16(h_up, rng, -0.08f, 0.08f);
    fill_rand_f16(h_inj, rng, -0.08f, 0.08f);

    float *d_streams_ref = nullptr, *d_streams_got = nullptr, *d_streams_f16i = nullptr, *d_prev_post = nullptr;
    float *d_post_ref = nullptr, *d_post_got = nullptr, *d_post_f16i = nullptr;
    float *d_dots_ref = nullptr, *d_dots_got = nullptr, *d_dots_f16i = nullptr;
    half *d_sub = nullptr, *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    half *d_mix_ref = nullptr, *d_mix_got = nullptr, *d_mix_f16i = nullptr;
    int8_t *d_down_i8 = nullptr, *d_up_i8 = nullptr, *d_inj_i8 = nullptr;
    half *d_down_sc = nullptr, *d_up_sc = nullptr, *d_inj_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_streams_ref, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams_got, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams_f16i, h_streams_init.size() * sizeof(float)));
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
    CUDA_CHECK(cudaMalloc(&d_post_ref, (size_t)rows * hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post_got, (size_t)rows * hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post_f16i, (size_t)rows * hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix_ref, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mix_got, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mix_f16i, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots_ref, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots_got, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots_f16i, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_post, h_prev_post.data(), h_prev_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_quant_hc_int8_g128(d_down, d_down_i8, d_down_sc, lowrank, k_dim, nullptr));
    ES_CHECK(es_quant_hc_int8_g128(d_inj, d_inj_i8, d_inj_sc, hc_mult, k_dim, nullptr));
    ES_CHECK(es_quantize_gr_up_repack_i8(d_up, d_up_i8, d_up_sc, hc_mult, hidden_dim, lowrank, nullptr));

    // Reference: unfused 3-launch sequence per row (works for all rows including 16).
    CUDA_CHECK(cudaMemcpy(d_streams_ref, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int32_t r = 0; r < rows; ++r) {
        ES_CHECK(es_gr_apply_and_norm_quant_int8_f32(
            d_streams_ref + (size_t)r * k_dim,
            d_sub + (size_t)r * hidden_dim,
            d_prev_post + (size_t)r * hc_mult,
            d_nw, eps, 1, hidden_dim, hc_mult, nullptr));
        ES_CHECK(es_gr_mix_int8_prenorm_f32(
            d_streams_ref + (size_t)r * k_dim, d_nw,
            d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps,
            d_post_ref + (size_t)r * hc_mult,
            d_mix_ref + (size_t)r * hidden_dim,
            d_dots_ref + (size_t)r * lowrank,
            1, hidden_dim, hc_mult, lowrank, nullptr));
    }

    // Fused INT8 path for rows = 1..16.
    CUDA_CHECK(cudaMemcpy(d_streams_got, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_down_up_int8_f32(
        d_streams_got, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, nullptr));

    // Fused INT8 down/up + exact FP16 inject_w path for rows = 1..16.
    CUDA_CHECK(cudaMemcpy(d_streams_f16i, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_down_up_int8_f16inj_f32(
        d_streams_f16i, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj,
        eps, d_post_f16i, d_mix_f16i, d_dots_f16i, rows, hidden_dim, hc_mult, lowrank, nullptr));

    // Standalone multi-row es_gr_mix_int8_f32 path (exercises gr_mix_up_int8_decode_v2_kernel directly).
    half* d_mix_direct = nullptr;
    float* d_post_direct = nullptr;
    float* d_dots_direct = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mix_direct, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_post_direct, (size_t)rows * hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots_direct, (size_t)rows * lowrank * sizeof(float)));
    ES_CHECK(es_gr_mix_int8_f32(
        d_streams_ref, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_direct, d_mix_direct, d_dots_direct, rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ref_streams((size_t)rows * k_dim), got_streams((size_t)rows * k_dim), f16i_streams((size_t)rows * k_dim);
    std::vector<half> ref_mix_h((size_t)rows * hidden_dim), got_mix_h((size_t)rows * hidden_dim), f16i_mix_h((size_t)rows * hidden_dim);
    std::vector<float> ref_mix_f((size_t)rows * hidden_dim);
    std::vector<float> ref_post((size_t)rows * hc_mult), got_post((size_t)rows * hc_mult), f16i_post((size_t)rows * hc_mult);
    std::vector<float> ref_dots((size_t)rows * lowrank), got_dots((size_t)rows * lowrank);
    std::vector<half> dir_mix_h((size_t)rows * hidden_dim);
    std::vector<float> dir_post((size_t)rows * hc_mult), dir_dots((size_t)rows * lowrank);

    CUDA_CHECK(cudaMemcpy(ref_streams.data(), d_streams_ref, ref_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams_got, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f16i_streams.data(), d_streams_f16i, f16i_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_mix_h.data(), d_mix_ref, ref_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_mix_h.data(), d_mix_got, got_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f16i_mix_h.data(), d_mix_f16i, f16i_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_post.data(), d_post_ref, ref_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_post.data(), d_post_got, got_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f16i_post.data(), d_post_f16i, f16i_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_dots.data(), d_dots_ref, ref_dots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_dots.data(), d_dots_got, got_dots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dir_mix_h.data(), d_mix_direct, dir_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dir_post.data(), d_post_direct, dir_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dir_dots.data(), d_dots_direct, dir_dots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < ref_mix_f.size(); ++i) ref_mix_f[i] = f16_to_f32(ref_mix_h[i]);

    // Host exact FP32 reference for exact FP16 inject_w post_out.
    std::vector<float> exact_post_ref((size_t)rows * hc_mult);
    std::vector<float> h_inj_f32((size_t)hc_mult * k_dim);
    for (size_t i = 0; i < h_inj_f32.size(); ++i) h_inj_f32[i] = f16_to_f32(h_inj[i]);
    for (int32_t r = 0; r < rows; ++r) {
        std::vector<float> rm((size_t)hidden_dim);
        ref_gr_mix_row_f32(
            ref_streams.data() + (size_t)r * k_dim, h_nw.data(), h_down.data(), h_up.data(),
            h_inj_f32.data(), eps, hidden_dim, hc_mult, lowrank,
            exact_post_ref.data() + (size_t)r * hc_mult, rm.data());
    }

    ErrStats e_str = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
    ErrStats e_mix = compute_err_f16(got_mix_h.data(), ref_mix_f.data(), ref_mix_f.size());
    ErrStats e_post = compute_err_f32(got_post.data(), ref_post.data(), ref_post.size());
    ErrStats e_dots = compute_err_f32(got_dots.data(), ref_dots.data(), ref_dots.size());

    ErrStats e_f16i_str = compute_err_f32(f16i_streams.data(), ref_streams.data(), ref_streams.size());
    ErrStats e_f16i_mix = compute_err_f16(f16i_mix_h.data(), ref_mix_f.data(), ref_mix_f.size());
    ErrStats e_f16i_post = compute_err_f32(f16i_post.data(), exact_post_ref.data(), exact_post_ref.size());

    ErrStats e_dir_mix = compute_err_f16(dir_mix_h.data(), ref_mix_f.data(), ref_mix_f.size());
    ErrStats e_dir_post = compute_err_f32(dir_post.data(), ref_post.data(), ref_post.size());
    ErrStats e_dir_dots = compute_err_f32(dir_dots.data(), ref_dots.data(), ref_dots.size());

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_down_up_int8_f32(
            d_streams_got, d_sub, d_prev_post, d_nw,
            d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    float mx_int8 = std::max({e_str.max_abs, e_mix.max_abs, e_post.max_abs, e_dots.max_abs});
    float mx_f16i = std::max({e_f16i_str.max_abs, e_f16i_mix.max_abs, e_f16i_post.max_abs});
    char label[64];
    std::snprintf(label, sizeof(label), "verify_int8_fused_r%d_h%d", rows, hidden_dim);
    float tol_int8 = (rows >= 32) ? 2.5e-3f : 1e-4f;
    bool pass_int8 = (mx_int8 < tol_int8) && (e_mix.rel_l2 < 1e-3f);
    report_case(label, pass_int8, mx_int8, e_mix.rel_l2, us, 0.0, 0.0, fails);

    std::snprintf(label, sizeof(label), "verify_int8_f16inj_r%d_h%d", rows, hidden_dim);
    bool pass_f16i = (e_f16i_str.max_abs < tol_int8 && e_f16i_mix.max_abs < tol_int8 && e_f16i_post.max_abs < 2.5e-3f);
    report_case(label, pass_f16i, mx_f16i, e_f16i_post.rel_l2, us, 0.0, 0.0, fails);

    float mx_dir = std::max({e_dir_mix.max_abs, e_dir_post.max_abs, e_dir_dots.max_abs});
    std::snprintf(label, sizeof(label), "verify_int8_direct_r%d_h%d", rows, hidden_dim);
    float tol_dir = (rows >= 16) ? 2.5e-3f : 1e-4f;
    bool pass_dir = (mx_dir < tol_dir) && (e_dir_mix.rel_l2 < 1e-3f);
    report_case(label, pass_dir, mx_dir, e_dir_mix.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_mix_direct));
    CUDA_CHECK(cudaFree(d_post_direct));
    CUDA_CHECK(cudaFree(d_dots_direct));

    CUDA_CHECK(cudaFree(d_streams_ref));
    CUDA_CHECK(cudaFree(d_streams_got));
    CUDA_CHECK(cudaFree(d_streams_f16i));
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
    CUDA_CHECK(cudaFree(d_post_ref));
    CUDA_CHECK(cudaFree(d_post_got));
    CUDA_CHECK(cudaFree(d_post_f16i));
    CUDA_CHECK(cudaFree(d_mix_ref));
    CUDA_CHECK(cudaFree(d_mix_got));
    CUDA_CHECK(cudaFree(d_mix_f16i));
    CUDA_CHECK(cudaFree(d_dots_ref));
    CUDA_CHECK(cudaFree(d_dots_got));
    CUDA_CHECK(cudaFree(d_dots_f16i));
}

static void run_ple_inject_multirow_case(
    int32_t rows, int32_t hidden_dim, bool distinct_slots, bool use_graph,
    const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x5E10u ^ (uint32_t)(rows * 31 + hidden_dim * 11 + (distinct_slots ? 5 : 0) + (use_graph ? 17 : 0)));
    const int32_t hc_mult = 4;
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t conv_k = 4;
    const int32_t dilation = 3;
    const int32_t win = (conv_k - 1) * dilation;
    const int32_t max_slots = std::max<int32_t>(16, rows);
    const float eps = 1e-6f;

    std::vector<float> h_streams((size_t)rows * hc_hidden);
    std::vector<half> h_key((size_t)rows * hc_hidden);
    std::vector<half> h_val((size_t)rows * hidden_dim);
    std::vector<half> h_nk((size_t)hc_hidden), h_nq((size_t)hc_hidden), h_nc((size_t)hc_hidden);
    std::vector<half> h_cw((size_t)hc_hidden * conv_k);
    std::vector<float> h_st((size_t)max_slots * win * hc_hidden);
    std::vector<int32_t> h_slots((size_t)rows);
    fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
    fill_rand_f16(h_key, rng, -0.3f, 0.3f);
    fill_rand_f16(h_val, rng, -0.3f, 0.3f);
    fill_rand_f16(h_nk, rng, -0.1f, 0.1f);
    fill_rand_f16(h_nq, rng, -0.1f, 0.1f);
    fill_rand_f16(h_nc, rng, -0.1f, 0.1f);
    fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
    fill_rand_f32(h_st, rng, -0.25f, 0.25f);
    for (int32_t r = 0; r < rows; ++r) h_slots[(size_t)r] = distinct_slots ? r : 0;

    float *d_s_ref = nullptr, *d_s_got = nullptr, *d_st_ref = nullptr, *d_st_got = nullptr;
    half *d_key = nullptr, *d_val = nullptr, *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr, *d_cw = nullptr;
    int32_t* d_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s_ref, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s_got, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st_ref, h_st.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st_got, h_st.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nk, h_nk.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nq, h_nq.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nc, h_nc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_s_ref, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_got, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_st_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_st_got, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int32_t r = 0; r < rows; ++r) {
        ES_CHECK(es_ple_inject_f32(
            d_s_ref + (size_t)r * hc_hidden, d_key + (size_t)r * hc_hidden, d_val + (size_t)r * hidden_dim,
            d_nk, d_nq, d_nc, d_cw, d_st_ref, d_slots + r,
            1, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
    }

    if (use_graph) {
        cudaStream_t cap_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_ple_inject_f32(
            d_s_got, d_key, d_val, d_nk, d_nq, d_nc, d_cw, d_st_got, d_slots,
            rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, reinterpret_cast<es_stream_t>(cap_stream)));
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(cap_stream));
    } else {
        ES_CHECK(es_ple_inject_f32(
            d_s_got, d_key, d_val, d_nk, d_nq, d_nc, d_cw, d_st_got, d_slots,
            rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ref_s(h_streams.size()), got_s(h_streams.size());
    std::vector<float> ref_st(h_st.size()), got_st(h_st.size());
    CUDA_CHECK(cudaMemcpy(ref_s.data(), d_s_ref, ref_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_s.data(), d_s_got, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_st.data(), d_st_ref, ref_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_st.data(), d_st_got, got_st.size() * sizeof(float), cudaMemcpyDeviceToHost));

    ErrStats es = compute_err_f32(got_s.data(), ref_s.data(), ref_s.size());
    ErrStats est = compute_err_f32(got_st.data(), ref_st.data(), ref_st.size());
    float mx = std::max(es.max_abs, est.max_abs);
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_ple_inject_f32(
            d_s_got, d_key, d_val, d_nk, d_nq, d_nc, d_cw, d_st_got, d_slots,
            rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
    }, args.warmup, args.iters);
    char label[64];
    std::snprintf(label, sizeof(label), "ple_%s%s_r%d_h%d",
                  distinct_slots ? "distinct" : "single",
                  use_graph ? "_graph" : "", rows, hidden_dim);
    report_case(label, mx < 2e-5f, mx, std::max(es.rel_l2, est.rel_l2), us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_s_ref));  CUDA_CHECK(cudaFree(d_s_got));
    CUDA_CHECK(cudaFree(d_st_ref)); CUDA_CHECK(cudaFree(d_st_got));
    CUDA_CHECK(cudaFree(d_key));    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_nk));     CUDA_CHECK(cudaFree(d_nq));
    CUDA_CHECK(cudaFree(d_nc));     CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_slots));
}

static bool all_finite_f32(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static bool all_finite_f16(const std::vector<half>& v) {
    for (half x : v) {
        if (!std::isfinite(f16_to_f32(x))) return false;
    }
    return true;
}

static void run_wave25_gr_mix_r1_case(
    const char* tag, int32_t hidden_dim, int32_t lowrank, bool test_graph_5x,
    const TestArgs& args, int& fails)
{
    const int32_t rows = 1;
    const int32_t hc_mult = 4;
    const int32_t k_dim = hc_mult * hidden_dim;
    const int32_t k_groups = (k_dim + 127) / 128;
    const float eps = 1e-6f;
    Xorshift32 rng(0x25A1u ^ (uint32_t)(hidden_dim * 17 + lowrank * 31));

    std::vector<float> h_streams_init((size_t)k_dim);
    std::vector<half> h_sub((size_t)hidden_dim);
    std::vector<float> h_prev_post((size_t)hc_mult);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams_init, rng, -0.45f, 0.45f);
    fill_rand_f16(h_sub, rng, -0.2f, 0.2f);
    fill_rand_f32(h_prev_post, rng, 0.2f, 1.4f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.06f, 0.06f);
    fill_rand_f16(h_up, rng, -0.06f, 0.06f);
    fill_rand_f16(h_inj, rng, -0.06f, 0.06f);

    // FP32 CPU reference
    std::vector<float> ref_streams((size_t)k_dim);
    for (int32_t h = 0; h < hc_mult; ++h) {
        float pw = h_prev_post[(size_t)h];
        for (int32_t d = 0; d < hidden_dim; ++d) {
            ref_streams[(size_t)h * hidden_dim + d] =
                h_streams_init[(size_t)h * hidden_dim + d] + pw * f16_to_f32(h_sub[(size_t)d]);
        }
    }
    std::vector<float> h_inj_f32((size_t)hc_mult * k_dim);
    for (size_t i = 0; i < h_inj_f32.size(); ++i) h_inj_f32[i] = f16_to_f32(h_inj[i]);
    std::vector<float> ref_post((size_t)hc_mult), ref_mix((size_t)hidden_dim);
    ref_gr_mix_row_f32(
        ref_streams.data(), h_nw.data(), h_down.data(), h_up.data(), h_inj_f32.data(),
        eps, hidden_dim, hc_mult, lowrank, ref_post.data(), ref_mix.data());

    float *d_streams_init = nullptr, *d_streams_i8 = nullptr, *d_streams_f16i = nullptr, *d_prev_post = nullptr;
    float *d_post_i8 = nullptr, *d_post_f16i = nullptr, *d_dots_i8 = nullptr, *d_dots_f16i = nullptr;
    half *d_sub = nullptr, *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    half *d_mix_i8 = nullptr, *d_mix_f16i = nullptr;
    int8_t *d_down_i8 = nullptr, *d_up_i8 = nullptr, *d_inj_i8 = nullptr;
    half *d_down_sc = nullptr, *d_up_sc = nullptr, *d_inj_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_streams_init, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams_i8, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams_f16i, h_streams_init.size() * sizeof(float)));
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
    CUDA_CHECK(cudaMalloc(&d_post_i8, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post_f16i, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix_i8, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mix_f16i, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots_i8, (size_t)(lowrank + hc_mult) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots_f16i, (size_t)(lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_streams_init, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_post, h_prev_post.data(), h_prev_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_quant_hc_int8_g128(d_down, d_down_i8, d_down_sc, lowrank, k_dim, nullptr));
    ES_CHECK(es_quant_hc_int8_g128(d_inj, d_inj_i8, d_inj_sc, hc_mult, k_dim, nullptr));
    ES_CHECK(es_quantize_gr_up_repack_i8(d_up, d_up_i8, d_up_sc, hc_mult, hidden_dim, lowrank, nullptr));

    // Eager INT8 inject path
    CUDA_CHECK(cudaMemcpy(d_streams_i8, d_streams_init, h_streams_init.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    ES_CHECK(es_gr_apply_down_up_int8_f32(
        d_streams_i8, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_i8, d_mix_i8, d_dots_i8, rows, hidden_dim, hc_mult, lowrank, nullptr));

    // Eager FP16 inject path
    CUDA_CHECK(cudaMemcpy(d_streams_f16i, d_streams_init, h_streams_init.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    ES_CHECK(es_gr_apply_down_up_int8_f16inj_f32(
        d_streams_f16i, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj,
        eps, d_post_f16i, d_mix_f16i, d_dots_f16i, rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_streams_i8((size_t)k_dim), got_streams_f16i((size_t)k_dim);
    std::vector<float> got_post_i8((size_t)hc_mult), got_post_f16i((size_t)hc_mult);
    std::vector<half> got_mix_i8((size_t)hidden_dim), got_mix_f16i((size_t)hidden_dim);
    CUDA_CHECK(cudaMemcpy(got_streams_i8.data(), d_streams_i8, got_streams_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_streams_f16i.data(), d_streams_f16i, got_streams_f16i.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_post_i8.data(), d_post_i8, got_post_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_post_f16i.data(), d_post_f16i, got_post_f16i.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_mix_i8.data(), d_mix_i8, got_mix_i8.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_mix_f16i.data(), d_mix_f16i, got_mix_f16i.size() * sizeof(half), cudaMemcpyDeviceToHost));

    bool finite_i8 = all_finite_f32(got_streams_i8) && all_finite_f32(got_post_i8) && all_finite_f16(got_mix_i8);
    bool finite_f16i = all_finite_f32(got_streams_f16i) && all_finite_f32(got_post_f16i) && all_finite_f16(got_mix_f16i);

    ErrStats e_str_i8 = compute_err_f32(got_streams_i8.data(), ref_streams.data(), ref_streams.size());
    ErrStats e_post_i8 = compute_err_f32(got_post_i8.data(), ref_post.data(), ref_post.size());
    ErrStats e_mix_i8 = compute_err_f16(got_mix_i8.data(), ref_mix.data(), ref_mix.size());

    ErrStats e_str_f16i = compute_err_f32(got_streams_f16i.data(), ref_streams.data(), ref_streams.size());
    ErrStats e_post_f16i = compute_err_f32(got_post_f16i.data(), ref_post.data(), ref_post.size());
    ErrStats e_mix_f16i = compute_err_f16(got_mix_f16i.data(), ref_mix.data(), ref_mix.size());

    CudaTimer timer;
    float us_i8 = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_down_up_int8_f32(
            d_streams_i8, d_sub, d_prev_post, d_nw,
            d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_i8, d_mix_i8, d_dots_i8, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    char label[96];
    std::snprintf(label, sizeof(label), "w25_gr_r1_int8_%s", tag);
    bool pass_i8 = finite_i8 && (e_str_i8.max_abs < 1e-4f) &&
                   (e_post_i8.max_abs < 2.0e-2f) && (e_mix_i8.max_abs < 1.5e-2f) && (e_mix_i8.rel_l2 < 1.5e-2f);
    report_case(label, pass_i8, std::max({e_str_i8.max_abs, e_post_i8.max_abs, e_mix_i8.max_abs}),
                e_mix_i8.rel_l2, us_i8, 0.0, 0.0, fails);

    std::snprintf(label, sizeof(label), "w25_gr_r1_f16inj_%s", tag);
    bool pass_f16i = finite_f16i && (e_str_f16i.max_abs < 1e-4f) &&
                     (e_post_f16i.max_abs < 2.5e-3f) && (e_mix_f16i.max_abs < 1.5e-2f) && (e_mix_f16i.rel_l2 < 1.5e-2f);
    report_case(label, pass_f16i, std::max({e_str_f16i.max_abs, e_post_f16i.max_abs, e_mix_f16i.max_abs}),
                e_post_f16i.rel_l2, us_i8, 0.0, 0.0, fails);

    if (test_graph_5x) {
        std::vector<float> r_str_i8((size_t)k_dim), r_str_f16i((size_t)k_dim);
        std::vector<float> r_post_i8((size_t)hc_mult), r_post_f16i((size_t)hc_mult);
        std::vector<half> r_mix_i8((size_t)hidden_dim), r_mix_f16i((size_t)hidden_dim);
        std::vector<float> eager_mix_i8_f((size_t)hidden_dim), eager_mix_f16i_f((size_t)hidden_dim);
        for (int32_t d = 0; d < hidden_dim; ++d) {
            eager_mix_i8_f[(size_t)d] = f16_to_f32(got_mix_i8[(size_t)d]);
            eager_mix_f16i_f[(size_t)d] = f16_to_f32(got_mix_f16i[(size_t)d]);
        }

        // 48x sequential launches (verifies exact parity + clean persistent counter reset across 48 layers).
        float max_seq48_err = 0.0f;
        bool seq48_finite = true;
        for (int rep = 0; rep < 48; ++rep) {
            CUDA_CHECK(cudaMemcpy(d_streams_i8, d_streams_init, h_streams_init.size() * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_streams_f16i, d_streams_init, h_streams_init.size() * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            ES_CHECK(es_gr_apply_down_up_int8_f32(
                d_streams_i8, d_sub, d_prev_post, d_nw,
                d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
                eps, d_post_i8, d_mix_i8, d_dots_i8, rows, hidden_dim, hc_mult, lowrank, nullptr));
            ES_CHECK(es_gr_apply_down_up_int8_f16inj_f32(
                d_streams_f16i, d_sub, d_prev_post, d_nw,
                d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj,
                eps, d_post_f16i, d_mix_f16i, d_dots_f16i, rows, hidden_dim, hc_mult, lowrank, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(r_str_i8.data(), d_streams_i8, r_str_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_str_f16i.data(), d_streams_f16i, r_str_f16i.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_post_i8.data(), d_post_i8, r_post_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_post_f16i.data(), d_post_f16i, r_post_f16i.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_mix_i8.data(), d_mix_i8, r_mix_i8.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_mix_f16i.data(), d_mix_f16i, r_mix_f16i.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (!all_finite_f32(r_str_i8) || !all_finite_f32(r_str_f16i) ||
            !all_finite_f32(r_post_i8) || !all_finite_f32(r_post_f16i) ||
            !all_finite_f16(r_mix_i8) || !all_finite_f16(r_mix_f16i)) {
            seq48_finite = false;
        }
        max_seq48_err = std::max(max_seq48_err, compute_err_f32(r_str_i8.data(), got_streams_i8.data(), r_str_i8.size()).max_abs);
        max_seq48_err = std::max(max_seq48_err, compute_err_f32(r_str_f16i.data(), got_streams_f16i.data(), r_str_f16i.size()).max_abs);
        max_seq48_err = std::max(max_seq48_err, compute_err_f32(r_post_i8.data(), got_post_i8.data(), r_post_i8.size()).max_abs);
        max_seq48_err = std::max(max_seq48_err, compute_err_f32(r_post_f16i.data(), got_post_f16i.data(), r_post_f16i.size()).max_abs);
        max_seq48_err = std::max(max_seq48_err, compute_err_f16(r_mix_i8.data(), eager_mix_i8_f.data(), r_mix_i8.size()).max_abs);
        max_seq48_err = std::max(max_seq48_err, compute_err_f16(r_mix_f16i.data(), eager_mix_f16i_f.data(), r_mix_f16i.size()).max_abs);
        std::snprintf(label, sizeof(label), "w28_gr_r1_seq48_%s", tag);
        report_case(label, seq48_finite && (max_seq48_err < 1e-6f), max_seq48_err, 0.0f, us_i8, 0.0, 0.0, fails);

        cudaStream_t cap_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        ES_CHECK(es_gr_mix_prewarm_scratch((es_stream_t)cap_stream));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_gr_apply_down_up_int8_f32(
            d_streams_i8, d_sub, d_prev_post, d_nw,
            d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_i8, d_mix_i8, d_dots_i8, rows, hidden_dim, hc_mult, lowrank, reinterpret_cast<es_stream_t>(cap_stream)));
        ES_CHECK(es_gr_apply_down_up_int8_f16inj_f32(
            d_streams_f16i, d_sub, d_prev_post, d_nw,
            d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj,
            eps, d_post_f16i, d_mix_f16i, d_dots_f16i, rows, hidden_dim, hc_mult, lowrank, reinterpret_cast<es_stream_t>(cap_stream)));
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        float max_replay_err = 0.0f;
        bool replay_finite = true;

        for (int rep = 0; rep < 5; ++rep) {
            CUDA_CHECK(cudaMemcpyAsync(d_streams_i8, d_streams_init, h_streams_init.size() * sizeof(float),
                                       cudaMemcpyDeviceToDevice, cap_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_streams_f16i, d_streams_init, h_streams_init.size() * sizeof(float),
                                       cudaMemcpyDeviceToDevice, cap_stream));
            CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
            CUDA_CHECK(cudaStreamSynchronize(cap_stream));

            CUDA_CHECK(cudaMemcpy(r_str_i8.data(), d_streams_i8, r_str_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_str_f16i.data(), d_streams_f16i, r_str_f16i.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_post_i8.data(), d_post_i8, r_post_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_post_f16i.data(), d_post_f16i, r_post_f16i.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_mix_i8.data(), d_mix_i8, r_mix_i8.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r_mix_f16i.data(), d_mix_f16i, r_mix_f16i.size() * sizeof(half), cudaMemcpyDeviceToHost));

            if (!all_finite_f32(r_str_i8) || !all_finite_f32(r_str_f16i) ||
                !all_finite_f32(r_post_i8) || !all_finite_f32(r_post_f16i) ||
                !all_finite_f16(r_mix_i8) || !all_finite_f16(r_mix_f16i)) {
                replay_finite = false;
            }
            max_replay_err = std::max(max_replay_err, compute_err_f32(r_str_i8.data(), got_streams_i8.data(), r_str_i8.size()).max_abs);
            max_replay_err = std::max(max_replay_err, compute_err_f32(r_str_f16i.data(), got_streams_f16i.data(), r_str_f16i.size()).max_abs);
            max_replay_err = std::max(max_replay_err, compute_err_f32(r_post_i8.data(), got_post_i8.data(), r_post_i8.size()).max_abs);
            max_replay_err = std::max(max_replay_err, compute_err_f32(r_post_f16i.data(), got_post_f16i.data(), r_post_f16i.size()).max_abs);
            max_replay_err = std::max(max_replay_err, compute_err_f16(r_mix_i8.data(), eager_mix_i8_f.data(), r_mix_i8.size()).max_abs);
            max_replay_err = std::max(max_replay_err, compute_err_f16(r_mix_f16i.data(), eager_mix_f16i_f.data(), r_mix_f16i.size()).max_abs);
        }

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(cap_stream));

        std::snprintf(label, sizeof(label), "w25_gr_r1_graph5x_%s", tag);
        report_case(label, replay_finite && (max_replay_err < 1e-6f), max_replay_err, 0.0f, us_i8, 0.0, 0.0, fails);
    }

    CUDA_CHECK(cudaFree(d_streams_init));
    CUDA_CHECK(cudaFree(d_streams_i8));
    CUDA_CHECK(cudaFree(d_streams_f16i));
    CUDA_CHECK(cudaFree(d_sub));          CUDA_CHECK(cudaFree(d_prev_post));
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
    CUDA_CHECK(cudaFree(d_post_i8));      CUDA_CHECK(cudaFree(d_post_f16i));
    CUDA_CHECK(cudaFree(d_mix_i8));       CUDA_CHECK(cudaFree(d_mix_f16i));
    CUDA_CHECK(cudaFree(d_dots_i8));      CUDA_CHECK(cudaFree(d_dots_f16i));
}

static void run_wave25_gr_mix_r1_suite(const TestArgs& args, int& fails) {
    // a) Exact Qwen4 rows=1 shape (H=2560, hc_mult=4, lowrank=320, total_m=324) + CUDA Graph 5x replay.
    run_wave25_gr_mix_r1_case("qwen4_h2560_lr320", 2560, 320, true, args, fails);
    // b) Edge cases: lowrank % 4 != 0 (mixed down+inject CTA) and n_down_blocks < g_per_h (exact-once norm_s_f16 store).
    run_wave25_gr_mix_r1_case("edge_lr318", 2560, 318, false, args, fails);
    run_wave25_gr_mix_r1_case("edge_lr32_h2560", 2560, 32, false, args, fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fails = 0;

    // 1. Fused prefill hc_up + SMEM 16-bit sigmoid LUT + stream-mix + fused N=4 inject_w MMA.
    run_fused_prefill_case(64, 1024, 256, false, true, args, fails);
    run_fused_prefill_case(64, 1024, 256, true, true, args, fails);
    run_fused_prefill_case(128, 2048, 256, false, true, args, fails);
    run_fused_prefill_case(96, 1024, 256, false, false, args, fails);

    // 2. Fused 2-kernel / cluster DSMEM / multi-row INT8 decode/verify for rows in {1, 2, 4, 8, 15, 16, 32, 64}.
    const int32_t verify_rows[] = {1, 2, 4, 8, 15, 16, 32, 64};
    for (int32_t r : verify_rows) {
        run_fused_int8_verify_case(r, 2048, 256, args, fails);
    }
    run_fused_int8_verify_case(4, 2560, 256, args, fails);
    run_fused_int8_verify_case(8, 2560, 256, args, fails);
    run_fused_int8_verify_case(15, 2560, 256, args, fails);

    // 3. Multi-row PLE injection (single-slot, distinct-slot, and CUDA-graph capture) at H=2560.
    run_ple_inject_multirow_case(8, 2560, false, false, args, fails);
    run_ple_inject_multirow_case(8, 2560, true, true, args, fails);
    run_ple_inject_multirow_case(15, 2560, false, true, args, fails);
    run_ple_inject_multirow_case(15, 2560, true, true, args, fails);

    // 4. Wave 25: non-cluster 324-CTA rows=1 decode kernel (exact Qwen4 shape, edges, CUDA Graph 5x replay).
    run_wave25_gr_mix_r1_suite(args, fails);

    // 5. Remaining GR-Mix & PLE batch/verify/int4-fwht coverage (7 symbols).
    {
        Xorshift32 rng(0x61F4001u);

        // 5a. es_embed_hc_expand_f32
        {
            const int32_t rows = 4, hidden_dim = 256, vocab_size = 32, hc_mult = 4;
            std::vector<half> h_emb((size_t)vocab_size * hidden_dim);
            fill_rand_f16(h_emb, rng, -2.0f, 2.0f);
            std::vector<int32_t> h_ids = {0, 17, -1, vocab_size};
            int32_t* d_ids = nullptr;
            half* d_emb = nullptr;
            float* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hc_mult * hidden_dim * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_out, 0x7F, (size_t)rows * hc_mult * hidden_dim * sizeof(float)));
            ES_CHECK(es_embed_hc_expand_f32(d_ids, d_emb, d_out, rows, hidden_dim, vocab_size, hc_mult, nullptr));
            std::vector<float> got((size_t)rows * hc_mult * hidden_dim);
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float mx = 0.0f;
            for (int r = 0; r < rows; ++r) {
                int id = h_ids[r];
                for (int h = 0; h < hc_mult; ++h) {
                    for (int d = 0; d < hidden_dim; ++d) {
                        float exp_v = (id >= 0 && id < vocab_size) ? f16_to_f32(h_emb[(size_t)id * hidden_dim + d]) : 0.0f;
                        mx = std::max(mx, std::fabs(got[((size_t)r * hc_mult + h) * hidden_dim + d] - exp_v));
                    }
                }
            }
            bool g = (es_embed_hc_expand_f32(nullptr, d_emb, d_out, rows, hidden_dim, vocab_size, hc_mult, nullptr) == ES_ERR_INVALID_ARG);
            report_case("embed_hc_expand_f32", g && mx == 0.0f, mx, 0.0f, 0.0f, 0.0, 0.0, fails);
            CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_emb));
            CUDA_CHECK(cudaFree(d_out));
        }

        // 5b. es_ple_inject_verify_batch_f32 + es_ple_commit_verify_offset_f32
        {
            const int32_t bsz = 2, rps = 3, hidden_dim = 128, hc_mult = 4, conv_k = 4, dilation = 1;
            const int32_t max_slots = 4, hc_hidden = hc_mult * hidden_dim, win = (conv_k - 1) * dilation;
            const float eps = 1e-6f;
            std::vector<int32_t> h_slots = {1, 3};
            std::vector<float> h_s((size_t)bsz * rps * hc_hidden);
            std::vector<half> h_k((size_t)bsz * rps * hc_hidden), h_v((size_t)bsz * rps * hidden_dim);
            std::vector<half> h_nk(hc_hidden), h_nq(hc_hidden), h_nc(hc_hidden), h_cw((size_t)hc_hidden * conv_k);
            std::vector<float> h_cs((size_t)max_slots * win * hc_hidden);
            std::vector<float> h_stg((size_t)win * hc_hidden);
            fill_rand_f32(h_s, rng, -0.4f, 0.4f);
            fill_rand_f16(h_k, rng, -0.4f, 0.4f);
            fill_rand_f16(h_v, rng, -0.4f, 0.4f);
            fill_rand_f16(h_nk, rng, -0.2f, 0.2f);
            fill_rand_f16(h_nq, rng, -0.2f, 0.2f);
            fill_rand_f16(h_nc, rng, -0.2f, 0.2f);
            fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
            fill_rand_f32(h_cs, rng, -0.3f, 0.3f);
            fill_rand_f32(h_stg, rng, -0.3f, 0.3f);

            float *d_s = nullptr, *d_sr = nullptr, *d_cs = nullptr, *d_csr = nullptr, *d_stg = nullptr;
            half *d_k = nullptr, *d_v = nullptr, *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr, *d_cw = nullptr;
            int32_t* d_slots = nullptr;
            CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_sr, h_s.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_cs, h_cs.size() * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_csr, h_cs.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_stg, h_stg.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half))); CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_nk, h_nk.size() * sizeof(half))); CUDA_CHECK(cudaMalloc(&d_nq, h_nq.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_nc, h_nc.size() * sizeof(half))); CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sr, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cs, h_cs.data(), h_cs.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_csr, h_cs.data(), h_cs.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_stg, h_stg.data(), h_stg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            ES_CHECK(es_ple_prealloc_verify(bsz * rps, hc_hidden, nullptr));
            ES_CHECK(es_ple_inject_verify_batch_f32(d_s, d_k, d_v, d_nk, d_nq, d_nc, d_cw, d_cs, d_slots,
                                                    bsz, rps, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
            for (int b = 0; b < bsz; ++b) {
                ES_CHECK(es_ple_inject_verify_slot_f32(
                    d_sr + (size_t)b * rps * hc_hidden, d_k + (size_t)b * rps * hc_hidden, d_v + (size_t)b * rps * hidden_dim,
                    d_nk, d_nq, d_nc, d_cw, d_csr, h_slots[b], rps, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got_s(h_s.size()), ref_s(h_s.size());
            CUDA_CHECK(cudaMemcpy(got_s.data(), d_s, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_s.data(), d_sr, ref_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats ep = compute_err_f32(got_s.data(), ref_s.data(), got_s.size());
            report_case("ple_inject_verify_batch_f32", ep.max_abs < 2e-5f, ep.max_abs, ep.rel_l2, 0.0f, 0.0, 0.0, fails);

            // Commit verify offset on slot 0 (keep_n=2, row_offset=1)
            ES_CHECK(es_ple_commit_verify_offset_f32(d_cs, d_stg, 2, win, hc_hidden, 1, nullptr));
            bool bad_off = (es_ple_commit_verify_offset_f32(nullptr, d_stg, 2, win, hc_hidden, 1, nullptr) == ES_ERR_INVALID_ARG);
            std::vector<float> cs_after((size_t)win * hc_hidden);
            CUDA_CHECK(cudaMemcpy(cs_after.data(), d_cs, cs_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
            bool fin_c = all_finite_f32(cs_after);
            report_case("ple_commit_verify_offset_f32", bad_off && fin_c, fin_c ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

            CUDA_CHECK(cudaFree(d_s));
            CUDA_CHECK(cudaFree(d_sr));
            CUDA_CHECK(cudaFree(d_cs));
            CUDA_CHECK(cudaFree(d_csr));
            CUDA_CHECK(cudaFree(d_stg));
            CUDA_CHECK(cudaFree(d_k));
            CUDA_CHECK(cudaFree(d_v));
            CUDA_CHECK(cudaFree(d_nk));
            CUDA_CHECK(cudaFree(d_nq));
            CUDA_CHECK(cudaFree(d_nc));
            CUDA_CHECK(cudaFree(d_cw));
            CUDA_CHECK(cudaFree(d_slots));
        }

        // 5c. Qwen4 real-dim (H=2560, hc=4, lr=320): int8/int4 batch_fast + fwht int4 quantizers
        {
            const int32_t H = 2560, hc = 4, lr = 320, rows = 4, k_dim = hc * H;
            const size_t down_n = (size_t)lr * k_dim;
            const size_t up_n = (size_t)k_dim * lr;
            const size_t down_sc_n = (size_t)lr * (k_dim / 128);
            const size_t up_sc_n = (size_t)k_dim * ((lr + 127) / 128);
            const size_t down_sc4_n = (size_t)lr * (k_dim / 1280);
            const size_t up_sc4_n = (size_t)k_dim;

            std::vector<float> h_str((size_t)rows * k_dim), h_pp((size_t)rows * hc);
            std::vector<half> h_sub((size_t)rows * H), h_nw(k_dim), h_inj((size_t)hc * k_dim);
            std::vector<half> h_down(down_n), h_up(up_n);
            fill_rand_f32(h_str, rng, -0.3f, 0.3f);
            fill_rand_f32(h_pp, rng, -0.2f, 0.2f);
            fill_rand_f16(h_sub, rng, -0.3f, 0.3f);
            fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
            fill_rand_f16(h_inj, rng, -0.3f, 0.3f);
            fill_rand_f16(h_down, rng, -0.2f, 0.2f);
            fill_rand_f16(h_up, rng, -0.2f, 0.2f);

            float *d_str1 = nullptr, *d_str2 = nullptr, *d_str3 = nullptr, *d_pp = nullptr;
            float *d_post1 = nullptr, *d_post2 = nullptr, *d_post3 = nullptr, *d_dots = nullptr;
            half *d_sub = nullptr, *d_nw = nullptr, *d_inj = nullptr, *d_down = nullptr, *d_up = nullptr;
            half *d_mix1 = nullptr, *d_mix2 = nullptr, *d_mix3 = nullptr;
            int8_t *d_di8 = nullptr, *d_ui8 = nullptr;
            half *d_dsc8 = nullptr, *d_usc8 = nullptr, *d_dsc4 = nullptr, *d_usc4 = nullptr;
            uint8_t *d_di4 = nullptr, *d_ui4 = nullptr;

            CUDA_CHECK(cudaMalloc(&d_str1, h_str.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_str2, h_str.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_str3, h_str.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pp, h_pp.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_post1, h_pp.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_post2, h_pp.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_post3, h_pp.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dots, (size_t)rows * (hc * hc + 4 * hc) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_down, down_n * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_up, up_n * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_mix1, (size_t)rows * H * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_mix2, (size_t)rows * H * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_mix3, (size_t)rows * H * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_di8, down_n)); CUDA_CHECK(cudaMalloc(&d_ui8, up_n));
            CUDA_CHECK(cudaMalloc(&d_dsc8, down_sc_n * sizeof(half))); CUDA_CHECK(cudaMalloc(&d_usc8, up_sc_n * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_di4, down_n / 2)); CUDA_CHECK(cudaMalloc(&d_ui4, up_n / 2));
            CUDA_CHECK(cudaMalloc(&d_dsc4, down_sc4_n * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_usc4, up_sc4_n * sizeof(half)));

            CUDA_CHECK(cudaMemcpy(d_str1, h_str.data(), h_str.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_str2, h_str.data(), h_str.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_str3, h_str.data(), h_str.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pp, h_pp.data(), h_pp.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), down_n * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), up_n * sizeof(half), cudaMemcpyHostToDevice));
            // Law 33 poison output buffers before launch.
            CUDA_CHECK(cudaMemset(d_post1, 0x7F, h_pp.size() * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_post2, 0x7F, h_pp.size() * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_post3, 0x7F, h_pp.size() * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_mix1, 0x7E, (size_t)rows * H * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_mix2, 0x7E, (size_t)rows * H * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_mix3, 0x7E, (size_t)rows * H * sizeof(half)));

            ES_CHECK(es_quant_hc_int8_g128(d_down, d_di8, d_dsc8, lr, k_dim, nullptr));
            ES_CHECK(es_quantize_gr_up_repack_i8(d_up, d_ui8, d_usc8, hc, H, lr, nullptr));
            CUDA_CHECK(cudaMemset(d_dsc4, 0x7E, down_sc4_n * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_usc4, 0x7E, up_sc4_n * sizeof(half)));
            ES_CHECK(es_quant_hc_int4_fwht128_down(d_down, d_di4, d_dsc4, lr, k_dim, nullptr));
            ES_CHECK(es_quantize_gr_up_fwht64_repack_i4(d_up, d_ui4, d_usc4, hc, H, lr, nullptr));

            std::vector<half> h_d4sc(down_sc4_n), h_u4sc(up_sc4_n);
            CUDA_CHECK(cudaMemcpy(h_d4sc.data(), d_dsc4, down_sc4_n * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_u4sc.data(), d_usc4, up_sc4_n * sizeof(half), cudaMemcpyDeviceToHost));
            bool q4_ok = all_finite_f16(h_d4sc) && all_finite_f16(h_u4sc) &&
                         (es_quant_hc_int4_fwht128_down(nullptr, d_di4, d_dsc4, lr, k_dim, nullptr) == ES_ERR_INVALID_ARG) &&
                         (es_quantize_gr_up_fwht64_repack_i4(nullptr, d_ui4, d_usc4, hc, H, lr, nullptr) == ES_ERR_INVALID_ARG);
            report_case("quant_hc_int4_fwht128_down_and_up64", q4_ok, q4_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

            ES_CHECK(es_gr_apply_down_up_int8_f16inj_f32(
                d_str1, d_sub, d_pp, d_nw, d_di8, d_dsc8, d_ui8, d_usc8, d_inj,
                1e-6f, d_post1, d_mix1, d_dots, rows, H, hc, lr, nullptr));
            ES_CHECK(es_gr_apply_down_up_int8_f16inj_batch_fast_f32(
                d_str2, d_sub, d_pp, d_nw, d_di8, d_dsc8, d_ui8, d_usc8, d_inj,
                1e-6f, d_post2, d_mix2, d_dots, rows, H, hc, lr, nullptr));
            ES_CHECK(es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
                d_str3, d_sub, d_pp, d_nw, d_di4, d_dsc4, d_ui4, d_usc4, d_inj,
                1e-6f, d_post3, d_mix3, d_dots, rows, H, hc, lr, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> s1(h_str.size()), s2(h_str.size()), s3(h_str.size());
            std::vector<float> p1(h_pp.size()), p2(h_pp.size()), p3(h_pp.size());
            std::vector<half> m1((size_t)rows * H), m2((size_t)rows * H), m3((size_t)rows * H);
            CUDA_CHECK(cudaMemcpy(s1.data(), d_str1, s1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s2.data(), d_str2, s2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s3.data(), d_str3, s3.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(p1.data(), d_post1, p1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(p2.data(), d_post2, p2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(p3.data(), d_post3, p3.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(m1.data(), d_mix1, m1.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(m2.data(), d_mix2, m2.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(m3.data(), d_mix3, m3.size() * sizeof(half), cudaMemcpyDeviceToHost));
            std::vector<float> m1f(m1.size());
            for (size_t i = 0; i < m1.size(); ++i) m1f[i] = f16_to_f32(m1[i]);
            ErrStats es8 = compute_err_f32(s2.data(), s1.data(), s1.size());
            ErrStats em8 = compute_err_f16(m2.data(), m1f.data(), m1.size());
            ErrStats ep4 = compute_err_f32(p3.data(), p1.data(), p1.size());
            ErrStats em4 = compute_err_f16(m3.data(), m1f.data(), m1.size());
            report_case("gr_apply_down_up_int8_batch_fast_f32",
                        all_finite_f32(s2) && all_finite_f32(p2) && all_finite_f16(m2) && es8.rel_l2 < 1e-3f && em8.rel_l2 < 2e-3f,
                        std::max(es8.max_abs, em8.max_abs), std::max(es8.rel_l2, em8.rel_l2), 0.0f, 0.0, 0.0, fails);
            report_case("gr_apply_down_up_int4_fwht_batch_fast_f32",
                        all_finite_f32(s3) && all_finite_f32(p3) && all_finite_f16(m3) && ep4.rel_l2 < 0.25f && em4.rel_l2 < 0.25f,
                        std::max(ep4.max_abs, em4.max_abs), std::max(ep4.rel_l2, em4.rel_l2), 0.0f, 0.0, 0.0, fails);

            // Also cover decode_f32 variant (rows=1) and compare vs batch_fast (rows=1).
            CUDA_CHECK(cudaMemcpy(d_str2, h_str.data(), (size_t)k_dim * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_str3, h_str.data(), (size_t)k_dim * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_post2, 0x7F, (size_t)hc * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_post3, 0x7F, (size_t)hc * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_mix2, 0x7E, (size_t)H * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_mix3, 0x7E, (size_t)H * sizeof(half)));
            ES_CHECK(es_gr_apply_down_up_int4_fwht_f16inj_decode_f32(
                d_str2, d_sub, d_pp, d_nw, d_di4, d_dsc4, d_ui4, d_usc4, d_inj,
                1e-6f, d_post2, d_mix2, d_dots, 1, H, hc, lr, nullptr));
            ES_CHECK(es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
                d_str3, d_sub, d_pp, d_nw, d_di4, d_dsc4, d_ui4, d_usc4, d_inj,
                1e-6f, d_post3, d_mix3, d_dots, 1, H, hc, lr, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ds2(k_dim), ds3(k_dim), dp2(hc), dp3(hc);
            std::vector<half> dm2(H), dm3(H);
            CUDA_CHECK(cudaMemcpy(ds2.data(), d_str2, (size_t)k_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ds3.data(), d_str3, (size_t)k_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dp2.data(), d_post2, (size_t)hc * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dp3.data(), d_post3, (size_t)hc * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dm2.data(), d_mix2, (size_t)H * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dm3.data(), d_mix3, (size_t)H * sizeof(half), cudaMemcpyDeviceToHost));
            std::vector<float> dm3f(H);
            for (int i = 0; i < H; ++i) dm3f[i] = f16_to_f32(dm3[i]);
            ErrStats eds = compute_err_f32(ds2.data(), ds3.data(), k_dim);
            ErrStats edp = compute_err_f32(dp2.data(), dp3.data(), hc);
            ErrStats edm = compute_err_f16(dm2.data(), dm3f.data(), H);
            bool dec_i4_ok = all_finite_f32(ds2) && all_finite_f32(dp2) && all_finite_f16(dm2) &&
                             eds.rel_l2 < 1e-4f && edp.rel_l2 < 1e-3f && edm.rel_l2 < 5e-3f;
            report_case("gr_apply_down_up_int4_fwht_decode_f32", dec_i4_ok,
                        std::max(eds.max_abs, std::max(edp.max_abs, edm.max_abs)),
                        std::max(eds.rel_l2, std::max(edp.rel_l2, edm.rel_l2)), 0.0f, 0.0, 0.0, fails);

            CUDA_CHECK(cudaFree(d_str1));
            CUDA_CHECK(cudaFree(d_str2));
            CUDA_CHECK(cudaFree(d_str3));
            CUDA_CHECK(cudaFree(d_pp));
            CUDA_CHECK(cudaFree(d_post1));
            CUDA_CHECK(cudaFree(d_post2));
            CUDA_CHECK(cudaFree(d_post3));
            CUDA_CHECK(cudaFree(d_dots));
            CUDA_CHECK(cudaFree(d_sub));
            CUDA_CHECK(cudaFree(d_nw));
            CUDA_CHECK(cudaFree(d_inj));
            CUDA_CHECK(cudaFree(d_down));
            CUDA_CHECK(cudaFree(d_up));
            CUDA_CHECK(cudaFree(d_mix1));
            CUDA_CHECK(cudaFree(d_mix2));
            CUDA_CHECK(cudaFree(d_mix3));
            CUDA_CHECK(cudaFree(d_di8));
            CUDA_CHECK(cudaFree(d_ui8));
            CUDA_CHECK(cudaFree(d_dsc8));
            CUDA_CHECK(cudaFree(d_usc8));
            CUDA_CHECK(cudaFree(d_di4));
            CUDA_CHECK(cudaFree(d_ui4));
            CUDA_CHECK(cudaFree(d_dsc4));
            CUDA_CHECK(cudaFree(d_usc4));
        }
    }

    // Law 33 NaN poison + readback, CUDA-event roofline, and sabotage RED arm.
    {
        law33::run_canary_self_test(fails);
        const int32_t rows = 16, H = 2048, hc = 4, k_dim = hc * H;
        const size_t str_n = (size_t)rows * k_dim;
        const size_t post_n = (size_t)rows * hc;
        const size_t sub_n = (size_t)rows * H;
        const size_t inj_n = (size_t)hc * k_dim;
        Xorshift32 rng(0x6F105Au);
        std::vector<float> h_str(str_n), h_pp(post_n);
        std::vector<half> h_sub(sub_n), h_nw(k_dim), h_inj(inj_n);
        fill_rand_f32(h_str, rng, -0.5f, 0.5f);
        fill_rand_f32(h_pp, rng, 0.1f, 1.5f);
        fill_rand_f16(h_sub, rng, -0.5f, 0.5f);
        fill_rand_f16(h_nw, rng, -0.2f, 0.2f);
        fill_rand_f16(h_inj, rng, -0.3f, 0.3f);

        law33::GuardedBuf<float> g_str_ref(str_n), g_str_sab(str_n), g_pp(post_n);
        law33::GuardedBuf<float> g_post_ref(post_n), g_post_sab(post_n);
        law33::GuardedBuf<half> g_sub(sub_n), g_nw(k_dim), g_inj(inj_n);
        g_str_ref.upload(h_str);
        g_str_sab.upload(h_str);
        g_pp.upload(h_pp);
        g_sub.upload(h_sub);
        g_nw.upload(h_nw);
        g_inj.upload(h_inj);
        g_post_ref.poison_and_verify(1);
        g_post_sab.poison_and_verify(2);

        ES_CHECK(es_gr_apply_and_norm_inject_prefill_f32(
            g_str_ref.ptr(), g_sub.cptr(), g_pp.cptr(), g_nw.cptr(), g_inj.cptr(), 0,
            1e-6f, g_post_ref.ptr(), rows, H, hc, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto post_ref = g_post_ref.download();
        bool fin_ok = all_finite_f32(post_ref);
        bool can_ok = g_str_ref.verify_canaries("gr_prefill_str") && g_post_ref.verify_canaries("gr_prefill_post");

        // Negative-control sabotage arm: perturb inject_w and assert post_out diverges.
        std::vector<half> h_inj_sab = h_inj;
        for (size_t i = 0; i < (size_t)k_dim; ++i) h_inj_sab[i] = f32_to_f16(f16_to_f32(h_inj[i]) + 2.0f);
        g_inj.upload(h_inj_sab);
        ES_CHECK(es_gr_apply_and_norm_inject_prefill_f32(
            g_str_sab.ptr(), g_sub.cptr(), g_pp.cptr(), g_nw.cptr(), g_inj.cptr(), 0,
            1e-6f, g_post_sab.ptr(), rows, H, hc, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto post_sab = g_post_sab.download();
        float sab_diff = 0.0f;
        for (size_t i = 0; i < post_n; ++i) {
            sab_diff = std::max(sab_diff, std::fabs(post_ref[i] - post_sab[i]));
        }
        bool sab_ok = (sab_diff > 1e-2f) && g_post_sab.verify_canaries("gr_prefill_post_sab");
        report_case("gr_prefill_inject_sabotage_red", fin_ok && can_ok && sab_ok,
                    sab_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

        g_inj.upload(h_inj);
        const double bytes_moved = static_cast<double>(
            (2u * str_n + 2u * post_n) * sizeof(float) +
            (sub_n + (size_t)k_dim + inj_n) * sizeof(half));
        auto rm = law33::measure_roofline(3, 15, bytes_moved, [&]() {
            ES_CHECK(es_gr_apply_and_norm_inject_prefill_f32(
                g_str_ref.ptr(), g_sub.cptr(), g_pp.cptr(), g_nw.cptr(), g_inj.cptr(), 0,
                1e-6f, g_post_ref.ptr(), rows, H, hc, nullptr));
        });
        law33::report_roofline("gr_prefill_inject_roofline", fin_ok && can_ok,
                               fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                               "GR apply+norm+inject prefill 16x2048x4 bytes moved", fails);
    }

    if (fails != 0) {
        std::fprintf(stderr, "FAILED: %d cases\n", fails);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
