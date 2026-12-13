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

    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_sub)); CUDA_CHECK(cudaFree(d_prev_post));
    CUDA_CHECK(cudaFree(d_nw));      CUDA_CHECK(cudaFree(d_down)); CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));     CUDA_CHECK(cudaFree(d_post)); CUDA_CHECK(cudaFree(d_mix));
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

    CUDA_CHECK(cudaFree(d_mix_direct));  CUDA_CHECK(cudaFree(d_post_direct)); CUDA_CHECK(cudaFree(d_dots_direct));

    CUDA_CHECK(cudaFree(d_streams_ref)); CUDA_CHECK(cudaFree(d_streams_got)); CUDA_CHECK(cudaFree(d_streams_f16i));
    CUDA_CHECK(cudaFree(d_sub));         CUDA_CHECK(cudaFree(d_prev_post));
    CUDA_CHECK(cudaFree(d_nw));          CUDA_CHECK(cudaFree(d_down));        CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_down_i8));     CUDA_CHECK(cudaFree(d_up_i8));       CUDA_CHECK(cudaFree(d_inj_i8));
    CUDA_CHECK(cudaFree(d_down_sc));     CUDA_CHECK(cudaFree(d_up_sc));       CUDA_CHECK(cudaFree(d_inj_sc));
    CUDA_CHECK(cudaFree(d_post_ref));    CUDA_CHECK(cudaFree(d_post_got));    CUDA_CHECK(cudaFree(d_post_f16i));
    CUDA_CHECK(cudaFree(d_mix_ref));     CUDA_CHECK(cudaFree(d_mix_got));     CUDA_CHECK(cudaFree(d_mix_f16i));
    CUDA_CHECK(cudaFree(d_dots_ref));    CUDA_CHECK(cudaFree(d_dots_got));    CUDA_CHECK(cudaFree(d_dots_f16i));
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
            rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, cap_stream));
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

    if (fails != 0) {
        std::fprintf(stderr, "FAILED: %d cases\n", fails);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
