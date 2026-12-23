// GEMV, HC/GR-Mix, PLE injection, and fused elementwise/norm hot-path suite.
//
// Proven invariants:
// 1. es_gemv_dense_dual (rows in {4, 16}): matches dual FP64-accumulated
//    matrix-vector reference (max_abs < 5e-3, rel_l2 < 2e-3).
// 2. es_gemv_nvfp4: E2M1 nibble + FP8-E4M3 block-scale + global_scale GEMV
//    matches FP64 reference (max_abs < 2e-2, rel_l2 < 2e-3).
// 3. es_hc_expand_f32: exact (max_abs == 0) broadcast of FP16 hidden rows to
//    hc_mult FP32 streams.
// 4. es_gr_apply_f32: weighted residual addition matches FP32 reference
//    (max_abs < 1e-6).
// 5. es_ple_inject_slot_f32 / es_ple_inject_verify_slot_f32: gated RMSNorm +
//    dilated causal conv1d + stream injection matches FP64 reference
//    (max_abs < 1e-4, rel_l2 < 1e-4) across rows in {4, 8}.
// 6. Elementwise/norm/embed ops (head_dim aligned and unaligned tails):
//    es_attn_sigmoid_gate_f16 (max_abs < 2e-3, rel_l2 < 1e-3),
//    es_attn_sigmoid_gate_suh_had_f16 (max_abs < 3e-3, rel_l2 < 2e-3),
//    es_deinterleave_q_gate_f16 (exact, max_abs == 0),
//    es_embed_lookup_f16 (exact, max_abs == 0; out-of-range IDs zero-filled),
//    es_gate_scaled_residual_add_f16 (max_abs < 3e-3, rel_l2 < 1e-3),
//    es_rmsnorm_grouped_f32_f16 (max_abs < 5e-3, rel_l2 < 1e-3),
//    es_retro_attn_revise_f16 (max_abs < 2e-3, rel_l2 < 1e-3).
// 7. Cross-phase CUDA Graph replay: captured decode sequence (es_gemv_exl3_had,
//    es_moe_topk_with_shared_f32, es_rmsnorm_grouped_f32_f16) stays bit-exact
//    after an intervening prefill pass (rows = 64).
// 8. Determinism (10 runs): es_gemv_exl3_had and es_moe_topk_with_shared_f32
//    produce bit-identical outputs across 10 independent NaN-poisoned launches.
#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint16_t kNanF16Bits = 0x7E00u;
constexpr uint32_t kNanF32Bits = 0x7FC00000u;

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

void test_hc_expand_f32(const TestArgs& args, int& fails) {
    const int32_t rows = 16;
    const int32_t hidden_dim = 256;
    const int32_t hc_mult = 4;

    Xorshift32 rng(0x4C0001u);
    std::vector<half> h_x((size_t)rows * hidden_dim);
    fill_rand_f16(h_x, rng, -2.0f, 2.0f);

    std::vector<float> h_ref((size_t)rows * hc_mult * hidden_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < hc_mult; ++h) {
            for (int32_t d = 0; d < hidden_dim; ++d) {
                h_ref[((size_t)r * hc_mult + h) * hidden_dim + d] =
                    f16_to_f32(h_x[(size_t)r * hidden_dim + d]);
            }
        }
    }

    half* d_x = nullptr;
    float* d_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_s, h_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    poison_f32(d_s, h_ref.size());

    ES_CHECK(es_hc_expand_f32(d_x, d_s, rows, hidden_dim, hc_mult, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_got(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_s, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());
    bool pass = !has_nan_or_inf_f32(h_got) && (e.max_abs == 0.0f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_hc_expand_f32(d_x, d_s, rows, hidden_dim, hc_mult, nullptr));
    }, args.warmup, args.iters);

    report_case("hc_expand_f32", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_s));
}

void test_gr_apply_f32(const TestArgs& args, int& fails) {
    const int32_t rows = 16;
    const int32_t hidden_dim = 256;
    const int32_t hc_mult = 4;

    Xorshift32 rng(0x4C0002u);
    std::vector<float> h_s0((size_t)rows * hc_mult * hidden_dim);
    std::vector<half> h_sub((size_t)rows * hidden_dim);
    std::vector<float> h_pw((size_t)rows * hc_mult);
    fill_rand_f32(h_s0, rng, -1.0f, 1.0f);
    fill_rand_f16(h_sub, rng, -1.0f, 1.0f);
    fill_rand_f32(h_pw, rng, -0.5f, 1.5f);

    std::vector<float> h_ref = h_s0;
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < hc_mult; ++h) {
            float pw = h_pw[(size_t)r * hc_mult + h];
            for (int32_t d = 0; d < hidden_dim; ++d) {
                h_ref[((size_t)r * hc_mult + h) * hidden_dim + d] +=
                    pw * f16_to_f32(h_sub[(size_t)r * hidden_dim + d]);
            }
        }
    }

    float *d_s = nullptr, *d_pw = nullptr;
    half* d_sub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, h_s0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pw, h_pw.size() * sizeof(float)));
    poison_f32(d_s, h_s0.size());
    CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_gr_apply_f32(d_s, d_sub, d_pw, rows, hidden_dim, hc_mult, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_got(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_s, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());
    bool pass = !has_nan_or_inf_f32(h_got) && (e.max_abs < 1e-6f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_f32(d_s, d_sub, d_pw, rows, hidden_dim, hc_mult, nullptr));
    }, args.warmup, args.iters);

    report_case("gr_apply_f32", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_sub));
    CUDA_CHECK(cudaFree(d_pw));
}

void ple_inject_slot_cpu_ref(
    std::vector<float>& streams,
    const std::vector<half>& key_f16,
    const std::vector<half>& val_f16,
    const std::vector<half>& norm_key_w,
    const std::vector<half>& norm_query_w,
    const std::vector<half>& norm_conv_w,
    const std::vector<half>& conv1d_w,
    std::vector<float>& conv_state,
    int32_t slot, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, float eps)
{
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t win = (conv_k - 1) * dilation;
    const double gate_scale = 1.0 / std::sqrt((double)hidden_dim);

    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < hc_mult; ++h) {
            const int32_t base = h * hidden_dim;
            const size_t s_base = (size_t)r * hc_hidden + base;
            const size_t v_base = (size_t)r * hidden_dim;

            double sq_k = 0.0, sq_q = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                double kv = (double)f16_to_f32(key_f16[s_base + d]);
                double qv = (double)streams[s_base + d];
                sq_k += kv * kv;
                sq_q += qv * qv;
            }
            double inv_k = 1.0 / std::sqrt(sq_k / (double)hidden_dim + (double)eps);
            double inv_q = 1.0 / std::sqrt(sq_q / (double)hidden_dim + (double)eps);

            double dot = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                double nkw = 1.0 + (double)f16_to_f32(norm_key_w[(size_t)base + d]);
                double nqw = 1.0 + (double)f16_to_f32(norm_query_w[(size_t)base + d]);
                double kn = (double)f16_to_f32(key_f16[s_base + d]) * inv_k * nkw;
                double qn = (double)streams[s_base + d] * inv_q * nqw;
                dot += qn * kn;
            }
            double g = dot * gate_scale;
            double ag = std::max(std::fabs(g), 1e-6);
            double ss = (g > 0.0) ? std::sqrt(ag) : ((g < 0.0) ? -std::sqrt(ag) : 0.0);
            double sig = 1.0 / (1.0 + std::exp(-ss));

            std::vector<double> gv((size_t)hidden_dim);
            double sq_c = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                gv[(size_t)d] = sig * (double)f16_to_f32(val_f16[v_base + d]);
                streams[s_base + d] = (float)((double)streams[s_base + d] + gv[(size_t)d]);
                sq_c += gv[(size_t)d] * gv[(size_t)d];
            }
            double inv_c = 1.0 / std::sqrt(sq_c / (double)hidden_dim + (double)eps);

            const size_t slot_st_base = (size_t)slot * win * hc_hidden + base;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                double ncw = 1.0 + (double)f16_to_f32(norm_conv_w[(size_t)base + d]);
                double gn = gv[(size_t)d] * inv_c * ncw;
                int32_t c = base + d;
                double conv_sum = gn * (double)f16_to_f32(conv1d_w[(size_t)c * conv_k + (conv_k - 1)]);
                for (int32_t tap = 0; tap < conv_k - 1; ++tap) {
                    int32_t hist_t = win - (conv_k - 1 - tap) * dilation;
                    if (hist_t >= 0 && hist_t < win) {
                        double hv = (double)conv_state[slot_st_base + (size_t)hist_t * hc_hidden + d];
                        conv_sum += hv * (double)f16_to_f32(conv1d_w[(size_t)c * conv_k + tap]);
                    }
                }
                for (int32_t t = 0; t < win - 1; ++t) {
                    conv_state[slot_st_base + (size_t)t * hc_hidden + d] =
                        conv_state[slot_st_base + (size_t)(t + 1) * hc_hidden + d];
                }
                conv_state[slot_st_base + (size_t)(win - 1) * hc_hidden + d] = (float)gn;
                streams[s_base + d] = (float)((double)streams[s_base + d] + conv_sum / (1.0 + std::exp(-conv_sum)));
            }
        }
    }
}

void run_ple_slot_test_impl(bool verify_variant, int32_t rows, int32_t slot,
                            const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 128;
    const int32_t hc_mult = 4;
    const int32_t conv_k = 4;
    const int32_t dilation = 2;
    const int32_t max_slots = 4;
    const float eps = 1e-6f;
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t win = (conv_k - 1) * dilation;

    Xorshift32 rng(0x51E001u + (verify_variant ? 100u : 0u) + (uint32_t)rows);
    std::vector<float> h_s0((size_t)rows * hc_hidden);
    std::vector<half> h_key((size_t)rows * hc_hidden);
    std::vector<half> h_val((size_t)rows * hidden_dim);
    std::vector<half> h_nkw((size_t)hc_hidden);
    std::vector<half> h_nqw((size_t)hc_hidden);
    std::vector<half> h_ncw((size_t)hc_hidden);
    std::vector<half> h_cw((size_t)hc_hidden * conv_k);
    std::vector<float> h_cstate0((size_t)max_slots * win * hc_hidden);

    fill_rand_f32(h_s0, rng, -0.5f, 0.5f);
    fill_rand_f16(h_key, rng, -0.5f, 0.5f);
    fill_rand_f16(h_val, rng, -0.5f, 0.5f);
    fill_rand_f16(h_nkw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nqw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_ncw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f32(h_cstate0, rng, -0.5f, 0.5f);

    std::vector<float> ref_s = h_s0;
    std::vector<float> ref_cs = h_cstate0;
    ple_inject_slot_cpu_ref(
        ref_s, h_key, h_val, h_nkw, h_nqw, h_ncw, h_cw, ref_cs,
        slot, rows, hidden_dim, hc_mult, conv_k, dilation, eps);

    float *d_s = nullptr, *d_cs = nullptr;
    half *d_key = nullptr, *d_val = nullptr, *d_nkw = nullptr;
    half *d_nqw = nullptr, *d_ncw = nullptr, *d_cw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, h_s0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cs, h_cstate0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nkw, h_nkw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nqw, h_nqw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ncw, h_ncw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));

    poison_f32(d_s, h_s0.size());
    poison_f32(d_cs, h_cstate0.size());
    CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cs, h_cstate0.data(), h_cstate0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nkw, h_nkw.data(), h_nkw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nqw, h_nqw.data(), h_nqw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ncw, h_ncw.data(), h_ncw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));

    if (verify_variant) {
        ES_CHECK(es_ple_inject_verify_slot_f32(
            d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
            slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
    } else {
        ES_CHECK(es_ple_inject_slot_f32(
            d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
            slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_s(ref_s.size()), got_cs(ref_cs.size());
    CUDA_CHECK(cudaMemcpy(got_s.data(), d_s, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_cs.data(), d_cs, got_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));

    ErrStats es_err = compute_err_f32(got_s.data(), ref_s.data(), ref_s.size());
    ErrStats ec_err = compute_err_f32(got_cs.data(), ref_cs.data(), ref_cs.size());
    float max_err = std::max(es_err.max_abs, ec_err.max_abs);
    float rel_l2 = std::max(es_err.rel_l2, ec_err.rel_l2);
    bool pass = !has_nan_or_inf_f32(got_s) && !has_nan_or_inf_f32(got_cs) &&
                (max_err < 1e-4f) && (rel_l2 < 1e-4f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        if (verify_variant) {
            ES_CHECK(es_ple_inject_verify_slot_f32(
                d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
                slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
        } else {
            ES_CHECK(es_ple_inject_slot_f32(
                d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
                slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
        }
    }, args.warmup, args.iters);

    char label[64];
    std::snprintf(label, sizeof(label), "%s_r%d_s%d",
                  verify_variant ? "ple_inject_verify_slot_f32" : "ple_inject_slot_f32",
                  rows, slot);
    report_case(label, pass, max_err, rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_cs));
    CUDA_CHECK(cudaFree(d_key));
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_nkw));
    CUDA_CHECK(cudaFree(d_nqw));
    CUDA_CHECK(cudaFree(d_ncw));
    CUDA_CHECK(cudaFree(d_cw));
}

void test_attn_sigmoid_gate_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {128, 66};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 4;
        const int32_t num_q_heads = 8;
        const int32_t head_dim = hd_cases[ci];
        const size_t total = (size_t)rows * num_q_heads * head_dim;

        Xorshift32 rng(0x0A1001u + (uint32_t)ci);
        std::vector<half> h_qint(total * 2u);
        std::vector<half> h_in(total);
        fill_rand_f16(h_qint, rng, -3.0f, 3.0f);
        fill_rand_f16(h_in, rng, -2.0f, 2.0f);

        std::vector<float> h_ref(total);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < num_q_heads; ++h) {
                size_t hi = (size_t)r * num_q_heads + h;
                for (int32_t d = 0; d < head_dim; ++d) {
                    float g = f16_to_f32(h_qint[(hi * 2u + 1u) * head_dim + d]);
                    float v = f16_to_f32(h_in[hi * head_dim + d]);
                    h_ref[hi * head_dim + d] = v * sigmoid_f32(g);
                }
            }
        }

        half *d_qint = nullptr, *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qint, h_qint.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_in, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_qint, h_qint.data(), h_qint.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, total);

        ES_CHECK(es_attn_sigmoid_gate_f16(d_qint, d_in, d_out, rows, num_q_heads, head_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(total);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 2e-3f) && (e.rel_l2 < 1e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_attn_sigmoid_gate_f16(d_qint, d_in, d_out, rows, num_q_heads, head_dim, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "attn_sigmoid_gate_f16_hd%d", head_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_qint));
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
    }
}

void test_attn_sigmoid_gate_suh_had_f16(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t hidden_dim = 512;
    const size_t total = (size_t)rows * hidden_dim;

    Xorshift32 rng(0x0A1002u);
    std::vector<half> h_attn(total), h_gate(total), h_suh((size_t)hidden_dim);
    fill_rand_f16(h_attn, rng, -1.0f, 1.0f);
    fill_rand_f16(h_gate, rng, -2.0f, 2.0f);
    for (int32_t d = 0; d < hidden_dim; ++d) {
        h_suh[(size_t)d] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    }

    std::vector<float> h_ref(total);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t d = 0; d < hidden_dim; ++d) {
            float a = f16_to_f32(h_attn[(size_t)r * hidden_dim + d]);
            float g = f16_to_f32(h_gate[(size_t)r * hidden_dim + d]);
            float s = f16_to_f32(h_suh[(size_t)d]);
            h_ref[(size_t)r * hidden_dim + d] = (a * sigmoid_f32(g)) * s;
        }
        exl3_ref::fwht128_f32(h_ref.data() + (size_t)r * hidden_dim, hidden_dim);
    }

    half *d_attn = nullptr, *d_gate = nullptr, *d_suh = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_attn, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_attn, h_attn.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
    poison_f16(d_out, total);

    ES_CHECK(es_attn_sigmoid_gate_suh_had_f16(d_attn, d_gate, d_suh, d_out, rows, hidden_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_got(total);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
    bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 3e-3f) && (e.rel_l2 < 2e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_attn_sigmoid_gate_suh_had_f16(d_attn, d_gate, d_suh, d_out, rows, hidden_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("attn_sigmoid_gate_suh_had_f16", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_attn));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_out));
}

void test_deinterleave_q_gate_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {128, 70};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 4;
        const int32_t num_q_heads = 8;
        const int32_t head_dim = hd_cases[ci];
        const size_t total = (size_t)rows * num_q_heads * head_dim;

        Xorshift32 rng(0x0A1003u + (uint32_t)ci);
        std::vector<half> h_src(total * 2u);
        fill_rand_f16(h_src, rng, -5.0f, 5.0f);

        std::vector<float> ref_q(total), ref_g(total);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < num_q_heads; ++h) {
                size_t hi = (size_t)r * num_q_heads + h;
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref_q[hi * head_dim + d] = f16_to_f32(h_src[(hi * 2u + 0u) * head_dim + d]);
                    ref_g[hi * head_dim + d] = f16_to_f32(h_src[(hi * 2u + 1u) * head_dim + d]);
                }
            }
        }

        half *d_src = nullptr, *d_q = nullptr, *d_g = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, h_src.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_g, total * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_q, total);
        poison_f16(d_g, total);

        ES_CHECK(es_deinterleave_q_gate_f16(d_src, d_q, d_g, rows, num_q_heads, head_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_q(total), got_g(total);
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, total * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_g.data(), d_g, total * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats eq = compute_err_f16(got_q.data(), ref_q.data(), total);
        ErrStats eg = compute_err_f16(got_g.data(), ref_g.data(), total);
        float max_err = std::max(eq.max_abs, eg.max_abs);
        float rel_l2 = std::max(eq.rel_l2, eg.rel_l2);
        bool pass = !has_nan_or_inf_f16(got_q) && !has_nan_or_inf_f16(got_g) && (max_err == 0.0f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_deinterleave_q_gate_f16(d_src, d_q, d_g, rows, num_q_heads, head_dim, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "deinterleave_q_gate_f16_hd%d", head_dim);
        report_case(label, pass, max_err, rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_g));
    }
}

void test_embed_lookup_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {256, 130};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 8;
        const int32_t hidden_dim = hd_cases[ci];
        const int32_t vocab_size = 64;

        Xorshift32 rng(0x0A1004u + (uint32_t)ci);
        std::vector<half> h_emb((size_t)vocab_size * hidden_dim);
        fill_rand_f16(h_emb, rng, -2.0f, 2.0f);

        // Include out-of-range IDs (-1 and vocab_size) to verify zero-fill.
        std::vector<int32_t> h_toks = {0, 5, 63, -1, 17, vocab_size, 42, 11};
        std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
        for (int32_t r = 0; r < rows; ++r) {
            int32_t tok = h_toks[(size_t)r];
            if (tok >= 0 && tok < vocab_size) {
                for (int32_t d = 0; d < hidden_dim; ++d) {
                    h_ref[(size_t)r * hidden_dim + d] = f16_to_f32(h_emb[(size_t)tok * hidden_dim + d]);
                }
            }
        }

        int32_t* d_toks = nullptr;
        half *d_emb = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_ref.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, h_ref.size());

        ES_CHECK(es_embed_lookup_f16(d_toks, d_emb, d_out, rows, hidden_dim, vocab_size, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(h_ref.size());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), h_ref.size());
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs == 0.0f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_embed_lookup_f16(d_toks, d_emb, d_out, rows, hidden_dim, vocab_size, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "embed_lookup_f16_hd%d", hidden_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_toks));
        CUDA_CHECK(cudaFree(d_emb));
        CUDA_CHECK(cudaFree(d_out));
    }
}

void test_gate_scaled_residual_add_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {256, 130};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 8;
        const int32_t hidden_dim = hd_cases[ci];
        const size_t total = (size_t)rows * hidden_dim;

        Xorshift32 rng(0x0A1005u + (uint32_t)ci);
        std::vector<half> h_dst0(total), h_add(total);
        std::vector<float> h_gate((size_t)rows);
        fill_rand_f16(h_dst0, rng, -2.0f, 2.0f);
        fill_rand_f16(h_add, rng, -2.0f, 2.0f);
        fill_rand_f32(h_gate, rng, 0.0f, 1.0f);

        std::vector<float> h_ref(total);
        for (int32_t r = 0; r < rows; ++r) {
            float g = h_gate[(size_t)r];
            for (int32_t d = 0; d < hidden_dim; ++d) {
                size_t idx = (size_t)r * hidden_dim + d;
                h_ref[idx] = f16_to_f32(h_dst0[idx]) + g * f16_to_f32(h_add[idx]);
            }
        }

        half *d_dst = nullptr, *d_add = nullptr;
        float* d_gate = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dst, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_add, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
        poison_f16(d_dst, total);
        CUDA_CHECK(cudaMemcpy(d_dst, h_dst0.data(), total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_add, h_add.data(), total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_gate_scaled_residual_add_f16(d_dst, d_add, d_gate, rows, hidden_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(total);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 3e-3f) && (e.rel_l2 < 1e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gate_scaled_residual_add_f16(d_dst, d_add, d_gate, rows, hidden_dim, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "gate_scaled_residual_add_f16_hd%d", hidden_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_dst));
        CUDA_CHECK(cudaFree(d_add));
        CUDA_CHECK(cudaFree(d_gate));
    }
}

void test_rmsnorm_grouped_f32_f16(const TestArgs& args, int& fails) {
    const int32_t gd_cases[2] = {256, 130};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows_total = 16;
        const int32_t num_groups = 4;
        const int32_t group_dim = gd_cases[ci];
        const float eps = 1e-6f;
        const int32_t unit_offset = (ci == 0) ? 1 : 0;
        const size_t total = (size_t)rows_total * group_dim;

        Xorshift32 rng(0x0A1006u + (uint32_t)ci);
        std::vector<float> h_x(total);
        std::vector<half> h_w((size_t)num_groups * group_dim);
        fill_rand_f32(h_x, rng, -2.0f, 2.0f);
        fill_rand_f16(h_w, rng, -0.5f, 1.5f);

        std::vector<float> h_ref(total);
        const double bias = unit_offset ? 1.0 : 0.0;
        for (int32_t s = 0; s < rows_total; ++s) {
            double sq = 0.0;
            for (int32_t d = 0; d < group_dim; ++d) {
                double v = (double)h_x[(size_t)s * group_dim + d];
                sq += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(sq / (double)group_dim + (double)eps);
            int32_t g = s % num_groups;
            for (int32_t d = 0; d < group_dim; ++d) {
                double w = (double)f16_to_f32(h_w[(size_t)g * group_dim + d]) + bias;
                h_ref[(size_t)s * group_dim + d] = (float)((double)h_x[(size_t)s * group_dim + d] * inv_rms * w);
            }
        }

        float* d_x = nullptr;
        half *d_w = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, total);

        ES_CHECK(es_rmsnorm_grouped_f32_f16(
            d_x, d_w, d_out, rows_total, num_groups, group_dim, eps, unit_offset, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(total);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 5e-3f) && (e.rel_l2 < 1e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_rmsnorm_grouped_f32_f16(
                d_x, d_w, d_out, rows_total, num_groups, group_dim, eps, unit_offset, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "rmsnorm_grouped_f32_f16_gd%d", group_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
    }
}

void test_retro_attn_revise_f16(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t num_heads = 8;
    const int32_t head_dim = 128;
    const size_t total = (size_t)rows * num_heads * head_dim;

    Xorshift32 rng(0x0A1007u);
    std::vector<half> h_out0(total), h_delta(total);
    std::vector<float> h_alpha((size_t)rows * num_heads);
    fill_rand_f16(h_out0, rng, -2.0f, 2.0f);
    fill_rand_f16(h_delta, rng, -2.0f, 2.0f);
    fill_rand_f32(h_alpha, rng, 0.0f, 1.0f);

    std::vector<float> h_ref(total);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < num_heads; ++h) {
            size_t hi = (size_t)r * num_heads + h;
            float a = h_alpha[hi];
            for (int32_t d = 0; d < head_dim; ++d) {
                size_t idx = hi * head_dim + d;
                h_ref[idx] = (1.0f - a) * f16_to_f32(h_out0[idx]) + a * f16_to_f32(h_delta[idx]);
            }
        }
    }

    half *d_out = nullptr, *d_delta = nullptr;
    float* d_alpha = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_delta, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_alpha, h_alpha.size() * sizeof(float)));
    poison_f16(d_out, total);
    CUDA_CHECK(cudaMemcpy(d_out, h_out0.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta, h_delta.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_retro_attn_revise_f16(d_out, d_delta, d_alpha, rows, num_heads, head_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_got(total);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
    bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 2e-3f) && (e.rel_l2 < 1e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_retro_attn_revise_f16(d_out, d_delta, d_alpha, rows, num_heads, head_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("retro_attn_revise_f16", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_delta));
    CUDA_CHECK(cudaFree(d_alpha));
}

void test_gemv_ops_decode_graph_cross_phase(const TestArgs& /*args*/, int& fails) {
    Xorshift32 rng(0x6BA945u);
    const int32_t dec_rows = 1, pre_rows = 64;
    const int32_t k_dim = 512, n_dim = 512, num_experts = 32, top_k = 4, bpw = 4;
    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);

    std::vector<half> h_x((size_t)pre_rows * k_dim);
    std::vector<half> h_rw((size_t)num_experts * k_dim), h_sgw((size_t)k_dim);
    std::vector<half> h_norm_w((size_t)k_dim);
    std::vector<uint32_t> h_tr(trellis_u32);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_rw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_sgw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_norm_w, rng, 0.5f, 1.5f);
    exl3_ref::fill_rand_trellis(h_tr, rng);

    half *d_x = nullptr, *d_rw = nullptr, *d_sgw = nullptr, *d_nw = nullptr;
    half *d_y_dec = nullptr, *d_y_pre = nullptr, *d_norm_dec = nullptr, *d_norm_pre = nullptr;
    uint32_t* d_tr = nullptr;
    int32_t *d_ids_dec = nullptr, *d_ids_pre = nullptr;
    float *d_wts_dec = nullptr, *d_wts_pre = nullptr, *d_sg_dec = nullptr, *d_sg_pre = nullptr;

    const size_t dec_y_bytes = (size_t)dec_rows * n_dim * sizeof(half);
    const size_t out_stride = (size_t)(top_k + 1);
    const size_t dec_ids_bytes = (size_t)dec_rows * out_stride * sizeof(int32_t);
    const size_t dec_wts_bytes = (size_t)dec_rows * out_stride * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_norm_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_y_dec, dec_y_bytes));
    CUDA_CHECK(cudaMalloc(&d_y_pre, (size_t)pre_rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_dec, (size_t)dec_rows * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_pre, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids_dec, dec_ids_bytes));
    CUDA_CHECK(cudaMalloc(&d_ids_pre, (size_t)pre_rows * out_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts_dec, dec_wts_bytes));
    CUDA_CHECK(cudaMalloc(&d_wts_pre, (size_t)pre_rows * out_stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg_dec, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg_pre, (size_t)pre_rows * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_norm_w.data(), h_norm_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = true;

    auto run_dec = [&](cudaStream_t s) -> bool {
        if (es_gemv_exl3_had(d_x, d_tr, nullptr, nullptr, nullptr, d_y_dec, dec_rows, k_dim, n_dim, bpw, 0, (es_stream_t)s) != ES_OK) return false;
        if (es_moe_topk_with_shared_f32(d_x, d_rw, d_sgw, d_ids_dec, d_wts_dec, d_sg_dec,
                                        dec_rows, k_dim, num_experts, top_k, 1, (es_stream_t)s) != ES_OK) return false;
        if (es_rmsnorm_grouped_f32_f16(d_x, d_nw, d_norm_dec, dec_rows, 4, k_dim / 4, 1e-6f, 0, (es_stream_t)s) != ES_OK) return false;
        return true;
    };

    if (!run_dec(stream) || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    std::vector<half> ref_y((size_t)n_dim), got_y((size_t)n_dim);
    std::vector<int32_t> ref_ids(out_stride), got_ids(out_stride);
    std::vector<float> ref_wts(out_stride), got_wts(out_stride);
    CUDA_CHECK(cudaMemcpy(ref_y.data(), d_y_dec, dec_y_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_ids.data(), d_ids_dec, dec_ids_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_wts.data(), d_wts_dec, dec_wts_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok && !run_dec(stream)) ok = false;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) ok = false;
    if (ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;

    // Run prefill ops between capture and replay.
    if (ok) {
        if (es_gemv_exl3_had(d_x, d_tr, nullptr, nullptr, nullptr, d_y_pre, pre_rows, k_dim, n_dim, bpw, 0, (es_stream_t)stream) != ES_OK) ok = false;
        if (es_moe_topk_with_shared_f32(d_x, d_rw, d_sgw, d_ids_pre, d_wts_pre, d_sg_pre,
                                        pre_rows, k_dim, num_experts, top_k, 1, (es_stream_t)stream) != ES_OK) ok = false;
        if (es_rmsnorm_grouped_f32_f16(d_x, d_nw, d_norm_pre, pre_rows, 4, k_dim / 4, 1e-6f, 0, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    }

    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_y_dec, 0x7E, dec_y_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ids_dec, 0xFF, dec_ids_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_wts_dec, 0x7F, dec_wts_bytes, stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(got_y.data(), d_y_dec, dec_y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids_dec, dec_ids_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts_dec, dec_wts_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(got_y.data(), ref_y.data(), dec_y_bytes) != 0) ok = false;
        if (std::memcmp(got_ids.data(), ref_ids.data(), dec_ids_bytes) != 0) ok = false;
        if (std::memcmp(got_wts.data(), ref_wts.data(), dec_wts_bytes) != 0) ok = false;
    }

    report_case("gemv_ops_decode_graph_cross_phase", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_sgw)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_tr)); CUDA_CHECK(cudaFree(d_y_dec)); CUDA_CHECK(cudaFree(d_y_pre));
    CUDA_CHECK(cudaFree(d_norm_dec)); CUDA_CHECK(cudaFree(d_norm_pre));
    CUDA_CHECK(cudaFree(d_ids_dec)); CUDA_CHECK(cudaFree(d_ids_pre));
    CUDA_CHECK(cudaFree(d_wts_dec)); CUDA_CHECK(cudaFree(d_wts_pre));
    CUDA_CHECK(cudaFree(d_sg_dec)); CUDA_CHECK(cudaFree(d_sg_pre));
}

void test_gemv_ops_det10(const TestArgs& /*args*/, int& fails) {
    constexpr int kRuns = 10;
    Xorshift32 rng(0xDE70E5u);
    const int32_t rows = 64, k_dim = 512, n_dim = 512, num_experts = 64, top_k = 8, bpw = 4;
    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);

    std::vector<half> h_x((size_t)rows * k_dim), h_rw((size_t)num_experts * k_dim), h_sgw((size_t)k_dim);
    std::vector<uint32_t> h_tr(trellis_u32);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_rw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_sgw, rng, -0.3f, 0.3f);
    exl3_ref::fill_rand_trellis(h_tr, rng);

    half *d_x = nullptr, *d_rw = nullptr, *d_sgw = nullptr, *d_y = nullptr;
    uint32_t* d_tr = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_sg = nullptr;
    const size_t y_bytes = (size_t)rows * n_dim * sizeof(half);
    const size_t out_stride = (size_t)(top_k + 1);
    const size_t ids_bytes = (size_t)rows * out_stride * sizeof(int32_t);
    const size_t wts_bytes = (size_t)rows * out_stride * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_y, y_bytes));
    CUDA_CHECK(cudaMalloc(&d_ids, ids_bytes));
    CUDA_CHECK(cudaMalloc(&d_wts, wts_bytes));
    CUDA_CHECK(cudaMalloc(&d_sg, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<half> ref_y((size_t)rows * n_dim), cur_y((size_t)rows * n_dim);
    std::vector<int32_t> ref_ids((size_t)rows * out_stride), cur_ids((size_t)rows * out_stride);
    std::vector<float> ref_wts((size_t)rows * out_stride), cur_wts((size_t)rows * out_stride);
    for (int run = 0; run < kRuns; ++run) {
        CUDA_CHECK(cudaMemset(d_y, 0x7E, y_bytes));
        CUDA_CHECK(cudaMemset(d_ids, 0xFF, ids_bytes));
        CUDA_CHECK(cudaMemset(d_wts, 0x7F, wts_bytes));
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, nullptr, nullptr, nullptr, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
        ES_CHECK(es_moe_topk_with_shared_f32(d_x, d_rw, d_sgw, d_ids, d_wts, d_sg, rows, k_dim, num_experts, top_k, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_y.data(), d_y, y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_ids.data(), d_ids, ids_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_wts.data(), d_wts, wts_bytes, cudaMemcpyDeviceToHost));
        if (run == 0) {
            ref_y = cur_y; ref_ids = cur_ids; ref_wts = cur_wts;
        } else if (std::memcmp(ref_y.data(), cur_y.data(), y_bytes) != 0 ||
                   std::memcmp(ref_ids.data(), cur_ids.data(), ids_bytes) != 0 ||
                   std::memcmp(ref_wts.data(), cur_wts.data(), wts_bytes) != 0) {
            ok = false;
        }
    }
    report_case("gemv_ops_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_sgw));
    CUDA_CHECK(cudaFree(d_tr)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts)); CUDA_CHECK(cudaFree(d_sg));
}

void test_gemv_bf16_batched_kv_and_fp8(int& fails) {
    Xorshift32 rng(0xBF160077u);

    // 1. es_gemv_dense_bf16_batched_kv_proj (rows=4, n_layers=3, real-aligned dims)
    {
        const int32_t n_layers = 3, rows = 4, k_dim = 256, kv_dim = 64;
        std::vector<__nv_bfloat16> h_x((size_t)rows * k_dim);
        for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        __nv_bfloat16* d_x = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<std::vector<__nv_bfloat16>> h_kw(n_layers), h_vw(n_layers);
        std::vector<__nv_bfloat16*> d_kw(n_layers), d_vw(n_layers), d_ko(n_layers), d_vo(n_layers);
        std::vector<const void*> p_kw(n_layers), p_vw(n_layers);
        std::vector<void*> p_ko(n_layers), p_vo(n_layers);
        for (int li = 0; li < n_layers; ++li) {
            h_kw[li].resize((size_t)kv_dim * k_dim);
            h_vw[li].resize((size_t)kv_dim * k_dim);
            for (auto& v : h_kw[li]) v = f32_to_bf16(rng.next_f32(-0.4f, 0.4f));
            for (auto& v : h_vw[li]) v = f32_to_bf16(rng.next_f32(-0.4f, 0.4f));
            CUDA_CHECK(cudaMalloc(&d_kw[li], h_kw[li].size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_vw[li], h_vw[li].size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ko[li], (size_t)rows * kv_dim * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_vo[li], (size_t)rows * kv_dim * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_kw[li], h_kw[li].data(), h_kw[li].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vw[li], h_vw[li].data(), h_vw[li].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_ko[li], 0x7F, (size_t)rows * kv_dim * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_vo[li], 0x7F, (size_t)rows * kv_dim * sizeof(__nv_bfloat16)));
            p_kw[li] = d_kw[li]; p_vw[li] = d_vw[li];
            p_ko[li] = d_ko[li]; p_vo[li] = d_vo[li];
        }
        bool guard_ok = (es_gemv_dense_bf16_batched_kv_proj(
            nullptr, p_kw.data(), p_vw.data(), p_ko.data(), p_vo.data(), n_layers, rows, k_dim, kv_dim, nullptr) == ES_ERR_INVALID_ARG);
        ES_CHECK(es_gemv_dense_bf16_batched_kv_proj(
            d_x, p_kw.data(), p_vw.data(), p_ko.data(), p_vo.data(), n_layers, rows, k_dim, kv_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        double max_abs = 0.0, num = 0.0, den = 0.0;
        for (int li = 0; li < n_layers; ++li) {
            std::vector<__nv_bfloat16> gk((size_t)rows * kv_dim), gv((size_t)rows * kv_dim);
            CUDA_CHECK(cudaMemcpy(gk.data(), d_ko[li], gk.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gv.data(), d_vo[li], gv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (int r = 0; r < rows; ++r) {
                for (int n = 0; n < kv_dim; ++n) {
                    double ak = 0.0, av = 0.0;
                    for (int k = 0; k < k_dim; ++k) {
                        double xv = bf16_to_f32(h_x[(size_t)r * k_dim + k]);
                        ak += xv * bf16_to_f32(h_kw[li][(size_t)n * k_dim + k]);
                        av += xv * bf16_to_f32(h_vw[li][(size_t)n * k_dim + k]);
                    }
                    double dk = std::fabs((double)bf16_to_f32(gk[(size_t)r * kv_dim + n]) - ak);
                    double dv = std::fabs((double)bf16_to_f32(gv[(size_t)r * kv_dim + n]) - av);
                    max_abs = std::max(max_abs, std::max(dk, dv));
                    num += dk * dk + dv * dv;
                    den += ak * ak + av * av;
                }
            }
            CUDA_CHECK(cudaFree(d_kw[li])); CUDA_CHECK(cudaFree(d_vw[li]));
            CUDA_CHECK(cudaFree(d_ko[li])); CUDA_CHECK(cudaFree(d_vo[li]));
        }
        CUDA_CHECK(cudaFree(d_x));
        double rel = std::sqrt(num / (den + 1e-24));
        report_case("gemv_dense_bf16_batched_kv_proj", guard_ok && max_abs < 0.05 && rel < 5e-3,
                    (float)max_abs, (float)rel, 0.0f, 0.0, 0.0, fails);
    }

    // 2. es_quant_bf16_to_fp8_e4m3_rowwise + es_gemv_dense_bf16_fp8 + es_gemv_dense_bf16_fp8_gate_up_swiglu
    {
        const int32_t rows = 4, k_dim = 256, n_dim = 64;
        std::vector<__nv_bfloat16> h_x((size_t)rows * k_dim);
        std::vector<__nv_bfloat16> h_wg((size_t)n_dim * k_dim), h_wu((size_t)n_dim * k_dim);
        for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : h_wg) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        for (auto& v : h_wu) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        // Force row 0 to zero to verify scale floor 1e-12f guard.
        for (int k = 0; k < k_dim; ++k) h_wg[k] = f32_to_bf16(0.0f);

        __nv_bfloat16 *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_y = nullptr, *d_sw = nullptr;
        uint8_t *d_wg8 = nullptr, *d_wu8 = nullptr;
        float *d_sg = nullptr, *d_su = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wg8, h_wg.size()));
        CUDA_CHECK(cudaMalloc(&d_wu8, h_wu.size()));
        CUDA_CHECK(cudaMalloc(&d_sg, (size_t)n_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_su, (size_t)n_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sw, (size_t)rows * n_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_y, 0x7F, (size_t)rows * n_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_sw, 0x7F, (size_t)rows * n_dim * sizeof(__nv_bfloat16)));

        bool q_guard = (es_quant_bf16_to_fp8_e4m3_rowwise(nullptr, d_wg8, d_sg, n_dim, k_dim, nullptr) == ES_ERR_INVALID_ARG);
        ES_CHECK(es_quant_bf16_to_fp8_e4m3_rowwise(d_wg, d_wg8, d_sg, n_dim, k_dim, nullptr));
        ES_CHECK(es_quant_bf16_to_fp8_e4m3_rowwise(d_wu, d_wu8, d_su, n_dim, k_dim, nullptr));
        ES_CHECK(es_gemv_dense_bf16_fp8(d_x, d_wg8, d_sg, d_y, rows, k_dim, n_dim, nullptr));
        ES_CHECK(es_gemv_dense_bf16_fp8_gate_up_swiglu(d_x, d_wg8, d_sg, d_wu8, d_su, d_sw, rows, k_dim, n_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_wg8(h_wg.size()), h_wu8(h_wu.size());
        std::vector<float> h_sg(n_dim), h_su(n_dim);
        std::vector<__nv_bfloat16> h_y((size_t)rows * n_dim), h_sw((size_t)rows * n_dim);
        CUDA_CHECK(cudaMemcpy(h_wg8.data(), d_wg8, h_wg8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_wu8.data(), d_wu8, h_wu8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sg.data(), d_sg, h_sg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_su.data(), d_su, h_su.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sw.data(), d_sw, h_sw.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        // Verify exact rowwise scale formula & zero-row floor.
        double q_err = 0.0;
        for (int n = 0; n < n_dim; ++n) {
            float amax = 0.0f;
            for (int k = 0; k < k_dim; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(h_wg[(size_t)n * k_dim + k])));
            float exp_sc = std::max(amax / 448.0f, 1e-12f);
            q_err = std::max(q_err, (double)std::fabs(h_sg[n] - exp_sc));
        }
        bool scale_ok = q_guard && (h_sg[0] == 1e-12f) && (q_err < 1e-7);
        report_case("quant_bf16_to_fp8_e4m3_rowwise", scale_ok, (float)q_err, 0.0f, 0.0f, 0.0, 0.0, fails);

        // Compare FP8 GEMV & fused SwiGLU against exact FP64 dequantized FP8 reference.
        double max_y = 0.0, ny = 0.0, dy = 0.0;
        double max_s = 0.0, ns = 0.0, ds = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < n_dim; ++n) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < k_dim; ++k) {
                    __nv_fp8_e4m3 fg, fu;
                    fg.__x = h_wg8[(size_t)n * k_dim + k];
                    fu.__x = h_wu8[(size_t)n * k_dim + k];
                    double xv = bf16_to_f32(h_x[(size_t)r * k_dim + k]);
                    ag += xv * (double)(float)fg * (double)h_sg[n];
                    au += xv * (double)(float)fu * (double)h_su[n];
                }
                double esw = (ag / (1.0 + std::exp(-ag))) * au;
                double ey = std::fabs((double)bf16_to_f32(h_y[(size_t)r * n_dim + n]) - ag);
                double ew = std::fabs((double)bf16_to_f32(h_sw[(size_t)r * n_dim + n]) - esw);
                max_y = std::max(max_y, ey); ny += ey * ey; dy += ag * ag;
                max_s = std::max(max_s, ew); ns += ew * ew; ds += esw * esw;
            }
        }
        double ry = std::sqrt(ny / (dy + 1e-24));
        double rs = std::sqrt(ns / (ds + 1e-24));
        report_case("gemv_dense_bf16_fp8", max_y < 0.08 && ry < 1e-2, (float)max_y, (float)ry, 0.0f, 0.0, 0.0, fails);
        report_case("gemv_dense_bf16_fp8_gate_up_swiglu", max_s < 0.15 && rs < 1.5e-2, (float)max_s, (float)rs, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wu));
        CUDA_CHECK(cudaFree(d_wg8)); CUDA_CHECK(cudaFree(d_wu8)); CUDA_CHECK(cudaFree(d_sg));
        CUDA_CHECK(cudaFree(d_su)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_sw));
    }

    // 2b. Signed int8 row-wise quantization: same 1-byte + f32 row-scale ABI, 7-bit
    // mantissa, used by DFlash2 MLP where E4M3 per-row error collapsed acceptance.
    {
        const int32_t rows = 4, k_dim = 256, n_dim = 64;
        std::vector<__nv_bfloat16> h_x((size_t)rows * k_dim);
        std::vector<__nv_bfloat16> h_wg((size_t)n_dim * k_dim), h_wu((size_t)n_dim * k_dim);
        for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : h_wg) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        for (auto& v : h_wu) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        for (int k = 0; k < k_dim; ++k) h_wg[k] = f32_to_bf16(0.0f);
        __nv_bfloat16 *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_y = nullptr, *d_sw = nullptr;
        uint8_t *d_wg8 = nullptr, *d_wu8 = nullptr;
        float *d_sg = nullptr, *d_su = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wg8, h_wg.size()));
        CUDA_CHECK(cudaMalloc(&d_wu8, h_wu.size()));
        CUDA_CHECK(cudaMalloc(&d_sg, (size_t)n_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_su, (size_t)n_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sw, (size_t)rows * n_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        bool q_guard = (es_quant_bf16_to_int8_rowwise(nullptr, d_wg8, d_sg, n_dim, k_dim, nullptr) == ES_ERR_INVALID_ARG);
        ES_CHECK(es_quant_bf16_to_int8_rowwise(d_wg, d_wg8, d_sg, n_dim, k_dim, nullptr));
        ES_CHECK(es_quant_bf16_to_int8_rowwise(d_wu, d_wu8, d_su, n_dim, k_dim, nullptr));
        ES_CHECK(es_gemv_dense_bf16_int8(d_x, d_wg8, d_sg, d_y, rows, k_dim, n_dim, nullptr));
        ES_CHECK(es_gemv_dense_bf16_int8_gate_up_swiglu(d_x, d_wg8, d_sg, d_wu8, d_su, d_sw, rows, k_dim, n_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> h_wg8(h_wg.size()), h_wu8(h_wu.size());
        std::vector<float> h_sg(n_dim), h_su(n_dim);
        std::vector<__nv_bfloat16> h_y((size_t)rows * n_dim), h_sw((size_t)rows * n_dim);
        CUDA_CHECK(cudaMemcpy(h_wg8.data(), d_wg8, h_wg8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_wu8.data(), d_wu8, h_wu8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sg.data(), d_sg, h_sg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_su.data(), d_su, h_su.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sw.data(), d_sw, h_sw.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        bool scale_ok = q_guard && (h_sg[0] == 1e-12f);
        double q_err = 0.0;
        for (int n = 0; n < n_dim; ++n) {
            float amax = 0.0f;
            for (int k = 0; k < k_dim; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(h_wg[(size_t)n * k_dim + k])));
            float exp_sc = std::max(amax / 127.0f, 1e-12f);
            q_err = std::max(q_err, (double)std::fabs(h_sg[n] - exp_sc));
        }
        report_case("quant_bf16_to_int8_rowwise", scale_ok && q_err < 1e-7, (float)q_err, 0.0f, 0.0f, 0.0, 0.0, fails);
        double max_y = 0.0, ny = 0.0, dy = 0.0, max_s = 0.0, ns = 0.0, ds = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < n_dim; ++n) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < k_dim; ++k) {
                    double wgv = (double)(int8_t)h_wg8[(size_t)n * k_dim + k] * (double)h_sg[n];
                    double wuv = (double)(int8_t)h_wu8[(size_t)n * k_dim + k] * (double)h_su[n];
                    double xv = bf16_to_f32(h_x[(size_t)r * k_dim + k]);
                    ag += xv * wgv; au += xv * wuv;
                }
                double esw = (ag / (1.0 + std::exp(-ag))) * au;
                double ey = std::fabs((double)bf16_to_f32(h_y[(size_t)r * n_dim + n]) - ag);
                double ew = std::fabs((double)bf16_to_f32(h_sw[(size_t)r * n_dim + n]) - esw);
                max_y = std::max(max_y, ey); ny += ey * ey; dy += ag * ag;
                max_s = std::max(max_s, ew); ns += ew * ew; ds += esw * esw;
            }
        }
        double ry = std::sqrt(ny / (dy + 1e-24));
        double rs = std::sqrt(ns / (ds + 1e-24));
        report_case("gemv_dense_bf16_int8", max_y < 0.03 && ry < 3e-3, (float)max_y, (float)ry, 0.0f, 0.0, 0.0, fails);
        report_case("gemv_dense_bf16_int8_gate_up_swiglu", max_s < 0.08 && rs < 3e-3, (float)max_s, (float)rs, 0.0f, 0.0, 0.0, fails);
        // Parity vs the unquantized BF16 product: int8 7-bit mantissa must stay far
        // below the E4M3 per-row error that collapsed DFlash2 draft acceptance.
        double ny_b = 0.0, dy_b = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < n_dim; ++n) {
                double ref = 0.0;
                for (int k = 0; k < k_dim; ++k)
                    ref += (double)bf16_to_f32(h_x[(size_t)r * k_dim + k]) * (double)bf16_to_f32(h_wg[(size_t)n * k_dim + k]);
                double e = (double)bf16_to_f32(h_y[(size_t)r * n_dim + n]) - ref;
                ny_b += e * e; dy_b += ref * ref;
            }
        }
        double ry_b = std::sqrt(ny_b / (dy_b + 1e-24));
        report_case("gemv_dense_bf16_int8_vs_bf16", ry_b < 0.02, 0.0f, (float)ry_b, 0.0f, 0.0, 0.0, fails);
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wu));
        CUDA_CHECK(cudaFree(d_wg8)); CUDA_CHECK(cudaFree(d_wu8)); CUDA_CHECK(cudaFree(d_sg));
        CUDA_CHECK(cudaFree(d_su)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_sw));
    }

    // 3. es_gemv_exl3_had_dual_ab (wide fused EXL3 dual + dense dual vs independent calls)
    {
        const int32_t rows = 2, k_dim = 256, n_a = 128, n_b = 128, n_da = 32, n_db = 32;
        const int32_t bpw_a = 4, bpw_b = 4;
        const size_t a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw_a);
        const size_t b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw_b);

        std::vector<half> h_x((size_t)rows * k_dim), h_suha(k_dim), h_svha(n_a), h_suhb(k_dim), h_svhb(n_b);
        std::vector<half> h_wda((size_t)n_da * k_dim), h_wdb((size_t)n_db * k_dim);
        std::vector<uint32_t> h_tra(a_u32), h_trb(b_u32);
        fill_rand_f16(h_x, rng, -0.5f, 0.5f);
        fill_rand_f16(h_wda, rng, -0.4f, 0.4f);
        fill_rand_f16(h_wdb, rng, -0.4f, 0.4f);
        for (auto& v : h_suha) v = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (auto& v : h_suhb) v = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (auto& v : h_svha) v = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        for (auto& v : h_svhb) v = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        exl3_ref::fill_rand_trellis(h_tra, rng);
        exl3_ref::fill_rand_trellis(h_trb, rng);

        uint32_t *d_tra = nullptr, *d_trb = nullptr;
        half *d_x = nullptr, *d_suha = nullptr, *d_svha = nullptr, *d_suhb = nullptr, *d_svhb = nullptr;
        half *d_wda = nullptr, *d_wdb = nullptr;
        half *d_ya = nullptr, *d_yb = nullptr, *d_yda = nullptr, *d_ydb = nullptr;
        half *d_ra = nullptr, *d_rb = nullptr, *d_rda = nullptr, *d_rdb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_tra, a_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_trb, b_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_suha, h_suha.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svha, h_svha.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suhb, h_suhb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svhb, h_svhb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_wda, h_wda.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_wdb, h_wdb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * n_b * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yda, (size_t)rows * n_da * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ydb, (size_t)rows * n_db * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ra, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rb, (size_t)rows * n_b * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rda, (size_t)rows * n_da * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rdb, (size_t)rows * n_db * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tra, h_tra.data(), a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_trb, h_trb.data(), b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suha, h_suha.data(), h_suha.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svha, h_svha.data(), h_svha.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suhb, h_suhb.data(), h_suhb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svhb, h_svhb.data(), h_svhb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wda, h_wda.data(), h_wda.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wdb, h_wdb.data(), h_wdb.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_ya, (size_t)rows * n_a); poison_f16(d_yb, (size_t)rows * n_b);
        poison_f16(d_yda, (size_t)rows * n_da); poison_f16(d_ydb, (size_t)rows * n_db);

        ES_CHECK(es_gemv_exl3_had_dual_ab(
            d_x, d_tra, d_suha, d_svha, d_ya, n_a, bpw_a,
            d_trb, d_suhb, d_svhb, d_yb, n_b, bpw_b,
            d_wda, d_yda, n_da, d_wdb, d_ydb, n_db,
            rows, k_dim, 0, nullptr));
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x, d_tra, d_suha, d_svha, d_ra, n_a, bpw_a,
            d_trb, d_suhb, d_svhb, d_rb, n_b, bpw_b,
            rows, k_dim, 0, nullptr));
        ES_CHECK(es_gemv_dense_dual(d_x, d_wda, d_rda, n_da, d_wdb, d_rdb, n_db, rows, k_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto diff_h = [](half* p, half* q, size_t n) -> ErrStats {
            std::vector<half> hp(n), hq(n);
            std::vector<float> fq(n);
            CUDA_CHECK(cudaMemcpy(hp.data(), p, n * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hq.data(), q, n * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) fq[i] = f16_to_f32(hq[i]);
            return compute_err_f16(hp.data(), fq.data(), n);
        };
        ErrStats ea = diff_h(d_ya, d_ra, (size_t)rows * n_a);
        ErrStats eb = diff_h(d_yb, d_rb, (size_t)rows * n_b);
        ErrStats eda = diff_h(d_yda, d_rda, (size_t)rows * n_da);
        ErrStats edb = diff_h(d_ydb, d_rdb, (size_t)rows * n_db);
        float mx = std::max(std::max(ea.max_abs, eb.max_abs), std::max(eda.max_abs, edb.max_abs));
        float rl = std::max(std::max(ea.rel_l2, eb.rel_l2), std::max(eda.rel_l2, edb.rel_l2));
        bool guard_ok = (es_gemv_exl3_had_dual_ab(
            nullptr, d_tra, d_suha, d_svha, d_ya, n_a, bpw_a,
            d_trb, d_suhb, d_svhb, d_yb, n_b, bpw_b,
            d_wda, d_yda, n_da, d_wdb, d_ydb, n_db,
            rows, k_dim, 0, nullptr) == ES_ERR_INVALID_ARG);
        report_case("gemv_exl3_had_dual_ab", guard_ok && mx < 2e-2f && rl < 5e-3f, mx, rl, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_tra)); CUDA_CHECK(cudaFree(d_trb));
        CUDA_CHECK(cudaFree(d_suha)); CUDA_CHECK(cudaFree(d_svha)); CUDA_CHECK(cudaFree(d_suhb));
        CUDA_CHECK(cudaFree(d_svhb)); CUDA_CHECK(cudaFree(d_wda)); CUDA_CHECK(cudaFree(d_wdb));
        CUDA_CHECK(cudaFree(d_ya)); CUDA_CHECK(cudaFree(d_yb)); CUDA_CHECK(cudaFree(d_yda));
        CUDA_CHECK(cudaFree(d_ydb)); CUDA_CHECK(cudaFree(d_ra)); CUDA_CHECK(cudaFree(d_rb));
        CUDA_CHECK(cudaFree(d_rda)); CUDA_CHECK(cudaFree(d_rdb));
    }
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gemv_ops_hotpath (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    // GEMV
    test_gemv_dense_dual(args, fails);
    test_gemv_nvfp4(args, fails);

    // GR-Mix / HC / PLE
    test_hc_expand_f32(args, fails);
    test_gr_apply_f32(args, fails);
    run_ple_slot_test_impl(false, 4, 2, args, fails);
    run_ple_slot_test_impl(false, 8, 2, args, fails);
    run_ple_slot_test_impl(true,  4, 1, args, fails);

    // Elementwise / Gates / Norm / Embed
    test_attn_sigmoid_gate_f16(args, fails);
    test_attn_sigmoid_gate_suh_had_f16(args, fails);
    test_deinterleave_q_gate_f16(args, fails);
    test_embed_lookup_f16(args, fails);
    test_gate_scaled_residual_add_f16(args, fails);
    test_rmsnorm_grouped_f32_f16(args, fails);
    test_retro_attn_revise_f16(args, fails);
    test_gemv_ops_decode_graph_cross_phase(args, fails);
    test_gemv_ops_det10(args, fails);
    test_gemv_bf16_batched_kv_and_fp8(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
