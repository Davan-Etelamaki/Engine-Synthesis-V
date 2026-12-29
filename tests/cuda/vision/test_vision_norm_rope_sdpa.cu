// Scope: Vision encoder LayerNorm, bias/residual, GELU-tanh, 2D RoPE, merge, and SDPA proofs.
// Targets: es_vision_{layernorm,add_bias_residual,gelu_tanh,rope_2d,transpose_merge,sdpa}_f16 & BF16 vision ops.
// Invariants: FP64 specs with analytical bounds, Law 33 NaN poison + OOB canaries, sabotage controls, 1800 GB/s roofline.

#include "es_kernels/ops.h"
#include "nc_proof_common.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using nc_proof::Err;
using nc_proof::GuardedBuf;
using nc_proof::Rng;
using nc_proof::RooflineMetrics;
using nc_proof::compare_f16_vs_f64;
using nc_proof::f32_to_h;
using nc_proof::h_to_d;
using nc_proof::measure_roofline;
using nc_proof::print_suite_summary;
using nc_proof::print_vram_header;
using nc_proof::report;
using nc_proof::report_roofline;
using nc_proof::run_canary_self_test;

static bool check_err_ok(const Err& e, double max_abs_bound, double rel_l2_bound) {
    return !e.has_nan_inf && (e.max_abs <= max_abs_bound) && (e.rel_l2 <= rel_l2_bound);
}

static bool all_finite_f16(const std::vector<half>& v) {
    return std::all_of(v.begin(), v.end(), [](half h) { return std::isfinite(__half2float(h)); });
}

static void check_sabotage(const char* name, const Err& e, double min_abs, double min_rel, const char* note) {
    const bool ok = !e.has_nan_inf && (e.max_abs > min_abs) && (e.rel_l2 > min_rel);
    report(name, ok, e, 1e3, 1e3, note);
}


// 1. es_vision_layernorm_f16
static void test_layernorm() {
    Rng rng(101);
    const float eps = 1e-6f;

    // Invalid-arg and rows==0 poison-intact checks.
    {
        GuardedBuf<half> s(64), w(16), b(16), d(64);
        d.poison_and_verify(0x01u);
        const int r0 = es_vision_layernorm_f16(nullptr, s.cptr(), w.cptr(), b.cptr(), 4, 16, eps, nullptr);
        const int r1 = es_vision_layernorm_f16(d.ptr(), nullptr, w.cptr(), b.cptr(), 4, 16, eps, nullptr);
        const int r2 = es_vision_layernorm_f16(d.ptr(), s.cptr(), w.cptr(), b.cptr(), -1, 16, eps, nullptr);
        const int r3 = es_vision_layernorm_f16(d.ptr(), s.cptr(), w.cptr(), b.cptr(), 4, 0, eps, nullptr);
        const int r4 = es_vision_layernorm_f16(d.ptr(), s.cptr(), w.cptr(), b.cptr(), 0, 16, eps, nullptr);
        const bool ok = (r0 == 1 && r1 == 1 && r2 == 1 && r3 == 1 && r4 == 0 &&
                         d.verify_poison_intact(0x01u) && d.verify_canaries("ln_guard"));
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("layernorm_guards_and_zero_rows", ok, e, 0.0, 0.0, "[rc==1 bad args, rows=0 keeps poison]");
    }

    struct LnCase {
        const char* label;
        int rows;
        int dim;
        size_t misalign;
        bool do_roofline;
        bool do_sabotage;
    };
    const LnCase cases[] = {
        {"layernorm_f16_qwen3_1024x1152", 1024, 1152, 0, true, true},
        {"layernorm_f16_pixtral_256x1024", 256, 1024, 0, false, false},
        {"layernorm_f16_small_32x128_mis2", 32, 128, 2, false, false},
    };
    // Analytical bound: input ~U(-2,2), w ~U(0.5,1.5), b ~U(-0.5,0.5), |y| <= 5.
    // 0.5 ulp(f16) at |y|<=5 is 1.95e-3; FP32 2-pass mean/var/rsqrtf <= 2e-4 -> bound 5e-3, rel_l2 1e-3.
    const double max_bound = 5e-3;
    const double rel_bound = 1e-3;

    for (const auto& c : cases) {
        const size_t n = static_cast<size_t>(c.rows) * static_cast<size_t>(c.dim);
        std::vector<half> h_src(n), h_w(static_cast<size_t>(c.dim)), h_b(static_cast<size_t>(c.dim));
        for (auto& x : h_src) x = f32_to_h(rng.uniform(-2.0f, 2.0f));
        for (auto& x : h_w) x = f32_to_h(rng.uniform(0.5f, 1.5f));
        for (auto& x : h_b) x = f32_to_h(rng.uniform(-0.5f, 0.5f));

        std::vector<double> ref(n), ref_nobias(n);
        for (int r = 0; r < c.rows; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(c.dim);
            double mean = 0.0;
            for (int d = 0; d < c.dim; ++d) {
                mean += h_to_d(h_src[off + static_cast<size_t>(d)]);
            }
            mean /= static_cast<double>(c.dim);
            double var = 0.0;
            for (int d = 0; d < c.dim; ++d) {
                const double diff = h_to_d(h_src[off + static_cast<size_t>(d)]) - mean;
                var += diff * diff;
            }
            var /= static_cast<double>(c.dim);
            const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
            for (int d = 0; d < c.dim; ++d) {
                const double x = h_to_d(h_src[off + static_cast<size_t>(d)]);
                const double w = h_to_d(h_w[static_cast<size_t>(d)]);
                const double b = h_to_d(h_b[static_cast<size_t>(d)]);
                const double norm = (x - mean) * inv_std;
                ref[off + static_cast<size_t>(d)] = norm * w + b;
                ref_nobias[off + static_cast<size_t>(d)] = norm * w;
            }
        }

        GuardedBuf<half> d_src(n, c.misalign), d_w(static_cast<size_t>(c.dim), c.misalign),
                         d_b(static_cast<size_t>(c.dim), c.misalign), d_dst(n, c.misalign);
        d_src.upload(h_src);
        d_w.upload(h_w);
        d_b.upload(h_b);
        d_dst.poison_and_verify(0x02u);

        const int rc = es_vision_layernorm_f16(d_dst.ptr(), d_src.cptr(), d_w.cptr(), d_b.cptr(),
                                               c.rows, c.dim, eps, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_dst.download();
        const bool can_ok = d_src.verify_canaries(c.label) && d_w.verify_canaries(c.label) &&
                            d_b.verify_canaries(c.label) && d_dst.verify_canaries(c.label);
        const Err e = compare_f16_vs_f64(got, ref);
        const bool ok = (rc == 0) && can_ok && all_finite_f16(got) && check_err_ok(e, max_bound, rel_bound);

        if (c.do_roofline) {
            const double bytes = static_cast<double>(2 * n + 2 * static_cast<size_t>(c.dim)) * sizeof(half);
            const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
                (void)es_vision_layernorm_f16(d_dst.ptr(), d_src.cptr(), d_w.cptr(), d_b.cptr(),
                                              c.rows, c.dim, eps, nullptr);
            });
            report_roofline(c.label, ok, e, max_bound, rel_bound, rm,
                            "2-pass scalar f16 read + block syncthreads reduction");
        } else {
            report(c.label, ok, e, max_bound, rel_bound);
        }

        if (c.do_sabotage) {
            // Bias-omitted sabotage must diverge.
            check_sabotage("layernorm_f16_sab_nobias", compare_f16_vs_f64(got, ref_nobias),
                           0.05, 0.05, "[req div > 0.05: bias != nobias]");
            // Nobias path proof with fresh poison.
            d_dst.poison_and_verify(0x03u);
            const int rc_nb = es_vision_layernorm_f16(d_dst.ptr(), d_src.cptr(), d_w.cptr(), nullptr,
                                                      c.rows, c.dim, eps, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto got_nb = d_dst.download();
            const Err e_nb = compare_f16_vs_f64(got_nb, ref_nobias);
            const bool ok_nb = (rc_nb == 0) && d_dst.verify_canaries("ln_nobias") &&
                               check_err_ok(e_nb, max_bound, rel_bound);
            report("layernorm_f16_nobias_1024x1152", ok_nb, e_nb, max_bound, rel_bound);

            // RMSNorm-style mean-drop sabotage on shifted input must diverge.
            std::vector<half> h_shift(n);
            for (size_t i = 0; i < n; ++i) h_shift[i] = f32_to_h(rng.uniform(1.0f, 3.0f));
            std::vector<double> ref_shift_rms(n);
            for (int r = 0; r < c.rows; ++r) {
                const size_t off = static_cast<size_t>(r) * static_cast<size_t>(c.dim);
                double sq = 0.0;
                for (int d = 0; d < c.dim; ++d) {
                    const double x = h_to_d(h_shift[off + static_cast<size_t>(d)]);
                    sq += x * x;
                }
                const double inv = 1.0 / std::sqrt(sq / static_cast<double>(c.dim) + static_cast<double>(eps));
                for (int d = 0; d < c.dim; ++d) {
                    const double x = h_to_d(h_shift[off + static_cast<size_t>(d)]);
                    ref_shift_rms[off + static_cast<size_t>(d)] =
                        (x * inv) * h_to_d(h_w[static_cast<size_t>(d)]) + h_to_d(h_b[static_cast<size_t>(d)]);
                }
            }
            d_src.upload(h_shift);
            d_dst.poison_and_verify(0x04u);
            (void)es_vision_layernorm_f16(d_dst.ptr(), d_src.cptr(), d_w.cptr(), d_b.cptr(),
                                          c.rows, c.dim, eps, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto got_shift = d_dst.download();
            check_sabotage("layernorm_f16_sab_rmsnorm_no_mean", compare_f16_vs_f64(got_shift, ref_shift_rms),
                           0.2, 0.2, "[req div > 0.2: LayerNorm != RMSNorm]");
        }
    }
}

// 2. es_vision_add_bias_f16 & 3. es_vision_add_residual_f16
static void test_add_bias_and_residual() {
    Rng rng(202);
    // Guards & null-bias / zero-len poison preservation.
    {
        GuardedBuf<half> dst(64), bias(16), add(64);
        dst.poison_and_verify(0x05u);
        const int b0 = es_vision_add_bias_f16(nullptr, bias.cptr(), 4, 16, nullptr);
        const int b1 = es_vision_add_bias_f16(dst.ptr(), bias.cptr(), -1, 16, nullptr);
        const int b2 = es_vision_add_bias_f16(dst.ptr(), bias.cptr(), 4, 0, nullptr);
        const int b3 = es_vision_add_bias_f16(dst.ptr(), nullptr, 4, 16, nullptr);
        const int b4 = es_vision_add_bias_f16(dst.ptr(), bias.cptr(), 0, 16, nullptr);
        const bool ok_b = (b0 == 1 && b1 == 1 && b2 == 1 && b3 == 0 && b4 == 0 &&
                           dst.verify_poison_intact(0x05u) && dst.verify_canaries("bias_guard"));
        Err e;
        e.max_abs = ok_b ? 0.0 : 1.0;
        report("add_bias_guards_and_null_noop", ok_b, e, 0.0, 0.0, "[null bias/rows=0 keeps poison]");

        const int r0 = es_vision_add_residual_f16(nullptr, add.cptr(), 64, nullptr);
        const int r1 = es_vision_add_residual_f16(dst.ptr(), nullptr, 64, nullptr);
        const int r2 = es_vision_add_residual_f16(dst.ptr(), add.cptr(), -1, nullptr);
        const int r3 = es_vision_add_residual_f16(dst.ptr(), add.cptr(), 0, nullptr);
        const bool ok_r = (r0 == 1 && r1 == 1 && r2 == 1 && r3 == 0 &&
                           dst.verify_poison_intact(0x05u) && dst.verify_canaries("res_guard"));
        e.max_abs = ok_r ? 0.0 : 1.0;
        report("add_residual_guards_and_zero_n", ok_r, e, 0.0, 0.0, "[rc==1 bad args, n=0 keeps poison]");
    }

    const int rows = 1024;
    const int dim = 1152;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    std::vector<half> h_dst(n), h_bias(static_cast<size_t>(dim)), h_add(n);
    for (auto& x : h_dst) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_bias) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : h_add) x = f32_to_h(rng.uniform(-1.0f, 1.0f));

    std::vector<double> ref_bias(n), ref_bias_sab(n), ref_res(n), ref_res_sab(n);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < dim; ++c) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(c);
            const double d0 = h_to_d(h_dst[idx]);
            const double v = d0 + h_to_d(h_bias[static_cast<size_t>(c)]);
            ref_bias[idx] = v;
            ref_bias_sab[idx] = d0 + h_to_d(h_bias[static_cast<size_t>((c + 1) % dim)]);
            const double v_f16 = h_to_d(f32_to_h(static_cast<float>(v)));
            const double a = h_to_d(h_add[idx]);
            ref_res[idx] = v_f16 + a;
            ref_res_sab[idx] = v_f16 - a;
        }
    }

    // Analytical bound: |v| <= 3.0 -> 0.5 ulp(f16) <= 9.77e-4 -> bound 2e-3, rel_l2 1e-3.
    const double max_bound = 2e-3;
    const double rel_bound = 1e-3;

    GuardedBuf<half> d_dst(n), d_bias(static_cast<size_t>(dim)), d_add(n);
    d_dst.upload(h_dst);
    d_bias.upload(h_bias);
    d_add.upload(h_add);

    const int rc_b = es_vision_add_bias_f16(d_dst.ptr(), d_bias.cptr(), rows, dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto out_b = d_dst.download();
    const bool can_b = d_dst.verify_canaries("add_bias") && d_bias.verify_canaries("add_bias_b");
    const Err e_b = compare_f16_vs_f64(out_b, ref_bias);
    const double bytes_b = static_cast<double>(2 * n + static_cast<size_t>(dim)) * sizeof(half);
    const RooflineMetrics rm_b = measure_roofline(5, 30, bytes_b, [&]() {
        (void)es_vision_add_bias_f16(d_dst.ptr(), d_bias.cptr(), rows, dim, nullptr);
    });
    report_roofline("add_bias_f16_1024x1152",
                    (rc_b == 0) && can_b && all_finite_f16(out_b) && check_err_ok(e_b, max_bound, rel_bound),
                    e_b, max_bound, rel_bound, rm_b, "scalar 16b RMW + int64 modulo idx%dim");
    check_sabotage("add_bias_f16_sab_shifted_col", compare_f16_vs_f64(out_b, ref_bias_sab),
                   0.1, 0.1, "[req div > 0.1: col vs (col+1)%dim]");

    // Reset d_dst to exact post-bias state for residual proof + roofline.
    d_dst.upload(out_b);
    const int rc_r = es_vision_add_residual_f16(d_dst.ptr(), d_add.cptr(), static_cast<int>(n), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto out_r = d_dst.download();
    const bool can_r = d_dst.verify_canaries("add_res") && d_add.verify_canaries("add_res_a");
    const Err e_r = compare_f16_vs_f64(out_r, ref_res);
    const double bytes_r = static_cast<double>(3 * n) * sizeof(half);
    const RooflineMetrics rm_r = measure_roofline(5, 30, bytes_r, [&]() {
        (void)es_vision_add_residual_f16(d_dst.ptr(), d_add.cptr(), static_cast<int>(n), nullptr);
    });
    report_roofline("add_residual_f16_1024x1152",
                    (rc_r == 0) && can_r && all_finite_f16(out_r) && check_err_ok(e_r, max_bound, rel_bound),
                    e_r, max_bound, rel_bound, rm_r, "scalar 16b RMW without half2/uint4 vec");
    check_sabotage("add_residual_f16_sab_sub", compare_f16_vs_f64(out_r, ref_res_sab),
                   0.2, 0.2, "[req div > 0.2: add != sub]");

    // Qwen ViT MLP width check (256x4304) with misaligned odd tail +3.
    {
        const int r2 = 256, d2 = 4304;
        const size_t n2 = static_cast<size_t>(r2) * static_cast<size_t>(d2) + 3;
        std::vector<half> hd(n2), ha(n2);
        for (auto& x : hd) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& x : ha) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
        std::vector<double> ref2(n2);
        for (size_t i = 0; i < n2; ++i) ref2[i] = h_to_d(hd[i]) + h_to_d(ha[i]);
        GuardedBuf<half> gd(n2, 2), ga(n2, 2);
        gd.upload(hd);
        ga.upload(ha);
        const int rc2 = es_vision_add_residual_f16(gd.ptr(), ga.cptr(), static_cast<int>(n2), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got2 = gd.download();
        const Err e2 = compare_f16_vs_f64(got2, ref2);
        report("add_residual_f16_odd_tail_mis2",
               (rc2 == 0) && gd.verify_canaries("res_tail_d") && ga.verify_canaries("res_tail_a") &&
               check_err_ok(e2, max_bound, rel_bound),
               e2, max_bound, rel_bound);
    }
}

// 4. es_vision_gelu_tanh_f16
static void test_gelu_tanh() {
    Rng rng(303);
    {
        GuardedBuf<half> s(64), d(64);
        d.poison_and_verify(0x06u);
        const int r0 = es_vision_gelu_tanh_f16(nullptr, s.cptr(), 64, nullptr);
        const int r1 = es_vision_gelu_tanh_f16(d.ptr(), nullptr, 64, nullptr);
        const int r2 = es_vision_gelu_tanh_f16(d.ptr(), s.cptr(), -1, nullptr);
        const int r3 = es_vision_gelu_tanh_f16(d.ptr(), s.cptr(), 0, nullptr);
        const bool ok = (r0 == 1 && r1 == 1 && r2 == 1 && r3 == 0 &&
                         d.verify_poison_intact(0x06u) && d.verify_canaries("gelu_guard"));
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("gelu_tanh_guards_and_zero_n", ok, e, 0.0, 0.0, "[rc==1 bad args, n=0 keeps poison]");
    }

    // Analytical bound: x in [-4, 4] -> |y| <= 4.0 -> 0.5 ulp(f16) <= 1.95e-3 + tanhf err <= 3e-3, rel_l2 <= 1e-3.
    const double max_bound = 3e-3;
    const double rel_bound = 1e-3;

    const size_t n_pix = 1024u * 4096u;
    std::vector<half> h_src(n_pix);
    std::vector<double> ref(n_pix), ref_silu_sab(n_pix);
    for (size_t i = 0; i < n_pix; ++i) {
        h_src[i] = f32_to_h(rng.uniform(-4.0f, 4.0f));
        const double x = h_to_d(h_src[i]);
        const double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        ref[i] = 0.5 * x * (1.0 + std::tanh(inner));
        ref_silu_sab[i] = nc_proof::d_silu(x);
    }

    GuardedBuf<half> d_src(n_pix), d_dst(n_pix);
    d_src.upload(h_src);
    d_dst.poison_and_verify(0x07u);

    const int rc = es_vision_gelu_tanh_f16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n_pix), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_dst.download();
    const bool can_ok = d_src.verify_canaries("gelu_s") && d_dst.verify_canaries("gelu_d");
    const Err e = compare_f16_vs_f64(got, ref);
    const double bytes = static_cast<double>(2 * n_pix) * sizeof(half);
    const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
        (void)es_vision_gelu_tanh_f16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n_pix), nullptr);
    });
    report_roofline("gelu_tanh_f16_pixtral_1024x4096",
                    (rc == 0) && can_ok && all_finite_f16(got) && check_err_ok(e, max_bound, rel_bound),
                    e, max_bound, rel_bound, rm, "scalar 16b load/store + SFU tanhf");

    // In-place proof.
    const int rc_ip = es_vision_gelu_tanh_f16(d_src.ptr(), d_src.cptr(), static_cast<int>(n_pix), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got_ip = d_src.download();
    const Err e_ip = compare_f16_vs_f64(got_ip, ref);
    report("gelu_tanh_f16_inplace_1024x4096",
           (rc_ip == 0) && d_src.verify_canaries("gelu_ip") && check_err_ok(e_ip, max_bound, rel_bound),
           e_ip, max_bound, rel_bound);
    check_sabotage("gelu_tanh_f16_sab_silu", compare_f16_vs_f64(got, ref_silu_sab),
                   0.05, 0.05, "[req div > 0.05: GELU-tanh != SiLU]");

    // Qwen3-VL ViT FFN odd width check (256x4304).
    {
        const size_t n_q = 256u * 4304u;
        std::vector<half> qs(n_q);
        std::vector<double> qr(n_q);
        for (size_t i = 0; i < n_q; ++i) {
            qs[i] = f32_to_h(rng.uniform(-4.0f, 4.0f));
            const double x = h_to_d(qs[i]);
            qr[i] = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
        }
        GuardedBuf<half> gs(n_q), gd(n_q);
        gs.upload(qs);
        gd.poison_and_verify(0x08u);
        const int rc_q = es_vision_gelu_tanh_f16(gd.ptr(), gs.cptr(), static_cast<int>(n_q), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto qgot = gd.download();
        const Err eq = compare_f16_vs_f64(qgot, qr);
        report("gelu_tanh_f16_qwen_256x4304",
               (rc_q == 0) && gd.verify_canaries("gelu_q") && check_err_ok(eq, max_bound, rel_bound),
               eq, max_bound, rel_bound);
    }
}

// 5. es_vision_rope_2d_f16
static void test_rope_2d() {
    Rng rng(404);
    {
        GuardedBuf<half> q(64), k(64);
        GuardedBuf<float> freq(16);
        q.poison_and_verify(0x09u);
        k.poison_and_verify(0x0Au);
        const int r0 = es_vision_rope_2d_f16(q.ptr(), k.ptr(), nullptr, 4, 2, 8, nullptr);
        const int r1 = es_vision_rope_2d_f16(q.ptr(), k.ptr(), freq.cptr(), 4, 2, 7, nullptr);
        const int r2 = es_vision_rope_2d_f16(q.ptr(), k.ptr(), freq.cptr(), 0, 2, 8, nullptr);
        const bool ok = (r0 == 1 && r1 == 1 && r2 == 0 &&
                         q.verify_poison_intact(0x09u) && k.verify_poison_intact(0x0Au));
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("rope_2d_guards_and_zero_seq", ok, e, 0.0, 0.0, "[odd hd/null freq rc==1, seq=0 keeps poison]");
    }

    struct RopeCase {
        const char* label;
        int seq_len;
        int num_heads;
        int head_dim;
        bool do_roofline;
        bool do_sabotage;
    };
    const RopeCase cases[] = {
        {"rope_2d_f16_qwen3_1024x16x80", 1024, 16, 80, true, true},
        {"rope_2d_f16_qwen2_64x16x72", 64, 16, 72, false, false},
    };
    // Analytical bound: |q|,|k| <= 1.5 -> rotated mag <= 2.12 -> 0.5 ulp(f16) <= 9.77e-4 + __sincosf <= 3e-3.
    const double max_bound = 3e-3;
    const double rel_bound = 1e-3;

    for (const auto& c : cases) {
        const int half_d = c.head_dim / 2;
        const size_t total = static_cast<size_t>(c.seq_len) * static_cast<size_t>(c.num_heads) *
                             static_cast<size_t>(c.head_dim);
        std::vector<half> h_q(total), h_k(total);
        std::vector<float> h_freq(static_cast<size_t>(c.seq_len) * static_cast<size_t>(half_d));
        for (auto& x : h_q) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
        for (auto& x : h_k) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
        for (auto& x : h_freq) x = rng.uniform(-6.0f, 6.0f);

        std::vector<double> ref_q(total), ref_k(total), ref_interleaved_sab(total), ref_sign_sab(total);
        for (int s = 0; s < c.seq_len; ++s) {
            for (int h = 0; h < c.num_heads; ++h) {
                const size_t base = (static_cast<size_t>(s) * static_cast<size_t>(c.num_heads) +
                                     static_cast<size_t>(h)) * static_cast<size_t>(c.head_dim);
                for (int j = 0; j < half_d; ++j) {
                    const double th = static_cast<double>(h_freq[static_cast<size_t>(s) * half_d + j]);
                    const double cs = std::cos(th);
                    const double sn = std::sin(th);
                    const double q0 = h_to_d(h_q[base + j]);
                    const double q1 = h_to_d(h_q[base + j + half_d]);
                    ref_q[base + j] = q0 * cs - q1 * sn;
                    ref_q[base + j + half_d] = q1 * cs + q0 * sn;
                    ref_sign_sab[base + j] = q0 * cs + q1 * sn;
                    ref_sign_sab[base + j + half_d] = q1 * cs - q0 * sn;
                    const double k0 = h_to_d(h_k[base + j]);
                    const double k1 = h_to_d(h_k[base + j + half_d]);
                    ref_k[base + j] = k0 * cs - k1 * sn;
                    ref_k[base + j + half_d] = k1 * cs + k0 * sn;

                    const double iq0 = h_to_d(h_q[base + 2 * j]);
                    const double iq1 = h_to_d(h_q[base + 2 * j + 1]);
                    ref_interleaved_sab[base + 2 * j] = iq0 * cs - iq1 * sn;
                    ref_interleaved_sab[base + 2 * j + 1] = iq1 * cs + iq0 * sn;
                }
            }
        }

        GuardedBuf<half> d_q(total), d_k(total);
        GuardedBuf<float> d_freq(h_freq.size());
        d_q.upload(h_q);
        d_k.upload(h_k);
        d_freq.upload(h_freq);

        const int rc = es_vision_rope_2d_f16(d_q.ptr(), d_k.ptr(), d_freq.cptr(),
                                             c.seq_len, c.num_heads, c.head_dim, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got_q = d_q.download();
        const auto got_k = d_k.download();
        const bool can_ok = d_q.verify_canaries(c.label) && d_k.verify_canaries(c.label) &&
                            d_freq.verify_canaries(c.label);
        const Err eq = compare_f16_vs_f64(got_q, ref_q);
        const Err ek = compare_f16_vs_f64(got_k, ref_k);
        const bool ok_q = (rc == 0) && can_ok && all_finite_f16(got_q) && check_err_ok(eq, max_bound, rel_bound);
        const bool ok_k = (rc == 0) && can_ok && all_finite_f16(got_k) && check_err_ok(ek, max_bound, rel_bound);

        if (c.do_roofline) {
            const double bytes = static_cast<double>(4 * total) * sizeof(half) +
                                 static_cast<double>(h_freq.size()) * sizeof(float);
            const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
                (void)es_vision_rope_2d_f16(d_q.ptr(), d_k.ptr(), d_freq.cptr(),
                                            c.seq_len, c.num_heads, c.head_dim, nullptr);
            });
            char nq[64], nk[64];
            std::snprintf(nq, sizeof(nq), "%s(Q)", c.label);
            std::snprintf(nk, sizeof(nk), "%s(K)", c.label);
            report_roofline(nq, ok_q, eq, max_bound, rel_bound, rm,
                            "strided half-split pairs + __sincosf SFU + div/mod");
            report(nk, ok_k, ek, max_bound, rel_bound);
        } else {
            char nq[64], nk[64];
            std::snprintf(nq, sizeof(nq), "%s(Q)", c.label);
            std::snprintf(nk, sizeof(nk), "%s(K)", c.label);
            report(nq, ok_q, eq, max_bound, rel_bound);
            report(nk, ok_k, ek, max_bound, rel_bound);
        }

        if (c.do_sabotage) {
            check_sabotage("rope_2d_f16_sab_vs_interleaved", compare_f16_vs_f64(got_q, ref_interleaved_sab),
                           0.1, 0.1, "[req rel_l2 > 0.1: split-half != interleaved]");
            check_sabotage("rope_2d_f16_sab_wrong_sign", compare_f16_vs_f64(got_q, ref_sign_sab),
                           0.1, 0.1, "[req rel_l2 > 0.1: rot sign flipped]");

            // Q-only (k=nullptr) and K-only (q=nullptr) leave the absent buffer untouched.
            d_q.upload(h_q);
            d_k.poison_and_verify(0x0Bu);
            const int rc_qo = es_vision_rope_2d_f16(d_q.ptr(), nullptr, d_freq.cptr(),
                                                    c.seq_len, c.num_heads, c.head_dim, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            Err eo;
            const bool qo_ok = (rc_qo == 0) && d_k.verify_poison_intact(0x0Bu) &&
                               check_err_ok(compare_f16_vs_f64(d_q.download(), ref_q), max_bound, rel_bound);
            eo.max_abs = qo_ok ? 0.0 : 1.0;
            report("rope_2d_f16_q_only_keeps_k_poison", qo_ok, eo, 0.0, 0.0);
        }
    }
}

// 7. es_vision_transpose_merge_f16
static void test_transpose_merge() {
    Rng rng(450);
    {
        GuardedBuf<half> s(32), d(32);
        d.poison_and_verify(0x0Eu);
        const bool ok =
            (es_vision_transpose_merge_f16(nullptr, d.ptr(), 1, 4, 16, nullptr) == 1) &&
            (es_vision_transpose_merge_f16(s.cptr(), nullptr, 1, 4, 16, nullptr) == 1) &&
            (es_vision_transpose_merge_f16(s.cptr(), s.ptr(), 1, 4, 16, nullptr) == 1) &&
            (es_vision_transpose_merge_f16(s.cptr(), d.ptr(), -1, 4, 16, nullptr) == 1) &&
            (es_vision_transpose_merge_f16(s.cptr(), d.ptr(), 1, 0, 16, nullptr) == 1) &&
            (es_vision_transpose_merge_f16(s.cptr(), d.ptr(), 1, 4, 0, nullptr) == 1) &&
            (es_vision_transpose_merge_f16(s.cptr(), d.ptr(), 0, 4, 16, nullptr) == 0) &&
            d.verify_poison_intact(0x0Eu) && d.verify_canaries("tm_guard");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("transpose_merge_guards_and_zero_tok", ok, e, 0.0, 0.0, "[alias/bad args rc==1, 0tok keeps poison]");
    }

    struct Case {
        const char* label;
        int num_tokens;
        int merge_sq;
        int h_dim;
        size_t misalign;
        bool do_roofline;
        bool do_sabotage;
    };
    const Case cases[] = {
        {"transpose_merge_256x4x1152_vec", 256, 4, 1152, 0, true, true},
        {"transpose_merge_5x3x130_scalar", 5, 3, 130, 0, false, false},
        {"transpose_merge_3x4x257_mis2", 3, 4, 257, 2, false, false},
    };

    for (const auto& c : cases) {
        const size_t n = static_cast<size_t>(c.num_tokens) * static_cast<size_t>(c.merge_sq) *
                         static_cast<size_t>(c.h_dim);
        std::vector<half> h_src(n);
        for (auto& x : h_src) x = f32_to_h(rng.uniform(-8.0f, 8.0f));
        std::vector<double> ref(n), ref_identity_sab(n);
        const size_t slice = static_cast<size_t>(c.merge_sq) * static_cast<size_t>(c.h_dim);
        for (int t = 0; t < c.num_tokens; ++t) {
            for (int m = 0; m < c.merge_sq; ++m) {
                for (int d = 0; d < c.h_dim; ++d) {
                    const size_t si = static_cast<size_t>(t) * slice +
                                      static_cast<size_t>(m) * static_cast<size_t>(c.h_dim) +
                                      static_cast<size_t>(d);
                    const size_t di = static_cast<size_t>(t) * slice +
                                      static_cast<size_t>(d) * static_cast<size_t>(c.merge_sq) +
                                      static_cast<size_t>(m);
                    ref[di] = h_to_d(h_src[si]);
                    ref_identity_sab[si] = h_to_d(h_src[si]);
                }
            }
        }

        GuardedBuf<half> d_src(n, c.misalign), d_dst(n, c.misalign);
        d_src.upload(h_src);
        d_dst.poison_and_verify(0x0Fu);
        const int rc = es_vision_transpose_merge_f16(
            d_src.cptr(), d_dst.ptr(), c.num_tokens, c.merge_sq, c.h_dim, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_dst.download();
        const bool can_ok = d_src.verify_canaries(c.label) && d_dst.verify_canaries(c.label);
        const Err e = compare_f16_vs_f64(got, ref);
        const bool ok = (rc == 0) && can_ok && check_err_ok(e, 0.0, 0.0);

        if (c.do_roofline) {
            const double bytes = static_cast<double>(2 * n) * sizeof(half);
            const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
                (void)es_vision_transpose_merge_f16(
                    d_src.cptr(), d_dst.ptr(), c.num_tokens, c.merge_sq, c.h_dim, nullptr);
            });
            report_roofline(c.label, ok, e, 0.0, 0.0, rm, "uint2 store path, strided m*h_dim src reads");
        } else {
            report(c.label, ok, e, 0.0, 0.0);
        }
        if (c.do_sabotage) {
            check_sabotage("transpose_merge_sab_untransposed", compare_f16_vs_f64(got, ref_identity_sab),
                           0.1, 0.1, "[req div > 0.1: transposed != identity]");
        }
    }
}

// 8. es_vision_sdpa_f16 (cross-check in ops suite; full TC matrix in test_vision_tc_sdpa.cu)
static void test_sdpa_case(const char* label, int seq_len, int num_heads, int head_dim,
                           uint32_t seed, double max_abs_bound, double rel_l2_bound,
                           bool do_roofline, bool do_sabotage) {
    Rng rng(seed);
    const size_t total = static_cast<size_t>(seq_len) * static_cast<size_t>(num_heads) *
                         static_cast<size_t>(head_dim);
    std::vector<half> h_q(total), h_k(total), h_v(total);
    for (auto& x : h_q) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : h_k) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : h_v) x = f32_to_h(rng.uniform(-0.8f, 0.8f));

    std::vector<double> ref(total, 0.0), ref_causal(total, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> scores(static_cast<size_t>(seq_len));
    for (int h = 0; h < num_heads; ++h) {
        for (int qi = 0; qi < seq_len; ++qi) {
            const size_t q_off = (static_cast<size_t>(qi) * num_heads + h) * head_dim;
            double mx = -1e300;
            for (int kj = 0; kj < seq_len; ++kj) {
                const size_t k_off = (static_cast<size_t>(kj) * num_heads + h) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += h_to_d(h_q[q_off + d]) * h_to_d(h_k[k_off + d]);
                }
                const double sc = dot * scale;
                scores[static_cast<size_t>(kj)] = sc;
                if (sc > mx) mx = sc;
            }
            double sum_exp = 0.0;
            for (int kj = 0; kj < seq_len; ++kj) {
                const double p = std::exp(scores[static_cast<size_t>(kj)] - mx);
                scores[static_cast<size_t>(kj)] = p;
                sum_exp += p;
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int kj = 0; kj < seq_len; ++kj) {
                    const size_t v_off = (static_cast<size_t>(kj) * num_heads + h) * head_dim;
                    acc += scores[static_cast<size_t>(kj)] * h_to_d(h_v[v_off + d]);
                }
                ref[q_off + d] = acc / sum_exp;
            }
            if (do_sabotage) {
                double mx_c = -1e300;
                for (int kj = 0; kj <= qi; ++kj) {
                    const size_t k_off = (static_cast<size_t>(kj) * num_heads + h) * head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) dot += h_to_d(h_q[q_off + d]) * h_to_d(h_k[k_off + d]);
                    const double sc = dot * scale;
                    scores[static_cast<size_t>(kj)] = sc;
                    if (sc > mx_c) mx_c = sc;
                }
                double sum_c = 0.0;
                for (int kj = 0; kj <= qi; ++kj) {
                    scores[static_cast<size_t>(kj)] = std::exp(scores[static_cast<size_t>(kj)] - mx_c);
                    sum_c += scores[static_cast<size_t>(kj)];
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj <= qi; ++kj) {
                        const size_t v_off = (static_cast<size_t>(kj) * num_heads + h) * head_dim;
                        acc += scores[static_cast<size_t>(kj)] * h_to_d(h_v[v_off + d]);
                    }
                    ref_causal[q_off + d] = acc / sum_c;
                }
            }
        }
    }

    GuardedBuf<half> d_q(total), d_k(total), d_v(total), d_out(total);
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_out.poison_and_verify(0x01u);

    const int rc = es_vision_sdpa_f16(d_out.ptr(), d_q.cptr(), d_k.cptr(), d_v.cptr(),
                                      seq_len, num_heads, head_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_out.download();
    const bool can_ok = d_q.verify_canaries(label) && d_k.verify_canaries(label) &&
                        d_v.verify_canaries(label) && d_out.verify_canaries(label);
    const Err e = compare_f16_vs_f64(got, ref);
    const bool ok = (rc == 0) && can_ok && all_finite_f16(got) && check_err_ok(e, max_abs_bound, rel_l2_bound);

    if (do_roofline) {
        const double bytes = static_cast<double>(4 * total) * sizeof(half);
        const RooflineMetrics rm = measure_roofline(3, 15, bytes, [&]() {
            (void)es_vision_sdpa_f16(d_out.ptr(), d_q.cptr(), d_k.cptr(), d_v.cptr(),
                                     seq_len, num_heads, head_dim, nullptr);
        });
        report_roofline(label, ok, e, max_abs_bound, rel_l2_bound, rm,
                        "compute/MMA + shmem-pack + expf online softmax");
    } else {
        report(label, ok, e, max_abs_bound, rel_l2_bound);
    }
    if (do_sabotage) {
        check_sabotage("sdpa_tc_f16_sab_causal", compare_f16_vs_f64(got, ref_causal),
                       0.2, 0.2, "[req div > 0.2: bidirectional != causal]");
    }
}

static void test_sdpa() {
    test_sdpa_case("sdpa_f16_scalar_96x16x72", 96, 16, 72, 505, 3e-3, 2e-3, false, false);
    test_sdpa_case("sdpa_tc_f16_hd80_130x16x80", 130, 16, 80, 510, 3e-3, 2e-3, true, false);
    test_sdpa_case("sdpa_tc_f16_hd128_130x16x128", 130, 16, 128, 513, 3e-3, 2e-3, true, true);
}

// 9. Native BF16 vision ops (including >65504 range proof where FP16 overflows to Inf)
static inline __nv_bfloat16 f32_to_bf(float v) { return __float2bfloat16_rn(v); }
static inline double bf_to_d(__nv_bfloat16 b) { return static_cast<double>(__bfloat162float(b)); }

static bool all_finite_bf16(const std::vector<__nv_bfloat16>& v) {
    return std::all_of(v.begin(), v.end(), [](__nv_bfloat16 b) { return std::isfinite(__bfloat162float(b)); });
}

static Err compare_bf16_vs_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
    Err e;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = bf_to_d(got[i]);
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            e.has_nan_inf = true;
            e.max_abs = std::numeric_limits<double>::infinity();
            continue;
        }
        const double d = std::fabs(g - r);
        if (d > e.max_abs) e.max_abs = d;
        num += d * d;
        den += r * r;
    }
    e.rel_l2 = std::sqrt(num / (den + 1e-24));
    return e;
}

static void test_f16_to_bf16() {
    Rng rng(601);
    {
        GuardedBuf<half> s(64);
        GuardedBuf<__nv_bfloat16> d(64);
        d.poison_and_verify(0x11u);
        const bool ok = (es_vision_f16_to_bf16(nullptr, s.cptr(), 64, nullptr) == 1) &&
                        (es_vision_f16_to_bf16(d.ptr(), nullptr, 64, nullptr) == 1) &&
                        (es_vision_f16_to_bf16(d.ptr(), s.cptr(), -1, nullptr) == 1) &&
                        (es_vision_f16_to_bf16(d.ptr(), s.cptr(), 0, nullptr) == 0) &&
                        d.verify_poison_intact(0x11u) && d.verify_canaries("f16_to_bf16_guard");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("f16_to_bf16_guards_and_zero_n", ok, e, 0.0, 0.0, "[rc==1 bad args, n=0 keeps poison]");
    }
    const size_t n = 1024u * 2048u;
    std::vector<half> h_src(n);
    std::vector<double> ref(n);
    for (size_t i = 0; i < n; ++i) {
        h_src[i] = f32_to_h(rng.uniform(-4.0f, 4.0f));
        ref[i] = h_to_d(h_src[i]);
    }
    h_src[0] = f32_to_h(65504.0f);
    ref[0] = 65504.0;
    h_src[1] = f32_to_h(-65504.0f);
    ref[1] = -65504.0;

    GuardedBuf<half> d_src(n);
    GuardedBuf<__nv_bfloat16> d_dst(n);
    d_src.upload(h_src);
    d_dst.poison_and_verify(0x12u);
    const int rc = es_vision_f16_to_bf16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_dst.download();
    const Err e = compare_bf16_vs_f64(got, ref);
    const double bytes = static_cast<double>(n) * (sizeof(half) + sizeof(__nv_bfloat16));
    const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
        (void)es_vision_f16_to_bf16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    });
    // BF16 has 7 mantissa bits: 0.5 ulp at 65504 is 256.0 -> rel_l2 bound 5e-3.
    report_roofline("f16_to_bf16_1024x2048",
                    (rc == 0) && d_src.verify_canaries("f162bf_s") && d_dst.verify_canaries("f162bf_d") &&
                    all_finite_bf16(got) && check_err_ok(e, 256.0, 5e-3),
                    e, 256.0, 5e-3, rm, "scalar 16b load/store conversion");

    // In-place check (dst == src) + odd tail +3 misaligned.
    const size_t n_ip = 4099u;
    std::vector<half> h_ip(n_ip);
    std::vector<double> ref_ip(n_ip);
    for (size_t i = 0; i < n_ip; ++i) {
        h_ip[i] = f32_to_h(rng.uniform(-4.0f, 4.0f));
        ref_ip[i] = h_to_d(h_ip[i]);
    }
    GuardedBuf<half> d_ip(n_ip, 2);
    d_ip.upload(h_ip);
    const int rc_ip = es_vision_f16_to_bf16(d_ip.ptr(), d_ip.cptr(), static_cast<int>(n_ip), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_ip(n_ip);
    const auto raw_ip = d_ip.download();
    for (size_t i = 0; i < n_ip; ++i) {
        got_ip[i] = __ushort_as_bfloat16(__half_as_ushort(raw_ip[i]));
    }
    const Err e_ip = compare_bf16_vs_f64(got_ip, ref_ip);
    report("f16_to_bf16_inplace_odd_mis2",
           (rc_ip == 0) && d_ip.verify_canaries("f162bf_ip") && check_err_ok(e_ip, 0.032, 5e-3),
           e_ip, 0.032, 5e-3);

    // Sabotage: interpreting raw FP16 bits directly as BF16 must diverge wildly.
    std::vector<__nv_bfloat16> raw_as_bf(n);
    for (size_t i = 0; i < n; ++i) {
        raw_as_bf[i] = __ushort_as_bfloat16(__half_as_ushort(h_src[i]));
    }
    check_sabotage("f16_to_bf16_sab_raw_bitcast", compare_bf16_vs_f64(raw_as_bf, ref),
                   1.0, 0.1, "[req div > 0.1: converted != bitcast]");
}

static void test_add_bias_bf16() {
    Rng rng(602);
    {
        GuardedBuf<__nv_bfloat16> dst(64), bias(16);
        dst.poison_and_verify(0x13u);
        const bool ok = (es_vision_add_bias_bf16(nullptr, bias.cptr(), 4, 16, nullptr) == 1) &&
                        (es_vision_add_bias_bf16(dst.ptr(), bias.cptr(), -1, 16, nullptr) == 1) &&
                        (es_vision_add_bias_bf16(dst.ptr(), bias.cptr(), 4, 0, nullptr) == 1) &&
                        (es_vision_add_bias_bf16(dst.ptr(), nullptr, 4, 16, nullptr) == 0) &&
                        (es_vision_add_bias_bf16(dst.ptr(), bias.cptr(), 0, 16, nullptr) == 0) &&
                        dst.verify_poison_intact(0x13u) && dst.verify_canaries("bias_bf16_guard");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("add_bias_bf16_guards_and_noop", ok, e, 0.0, 0.0, "[null bias/rows=0 keeps poison]");
    }
    const int rows = 1024, dim = 2048;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    std::vector<__nv_bfloat16> h_dst(n), h_bias(static_cast<size_t>(dim));
    for (auto& x : h_dst) x = f32_to_bf(rng.uniform(-2.0f, 2.0f));
    for (auto& x : h_bias) x = f32_to_bf(rng.uniform(-0.5f, 0.5f));
    // Inject real NemoChonk Layer 29 magnitude > FP16 max (65504)
    h_dst[0] = f32_to_bf(81920.0f);
    h_bias[0] = f32_to_bf(512.0f);
    h_dst[dim + 1] = f32_to_bf(-81920.0f);
    h_bias[1] = f32_to_bf(-512.0f);
    const bool f16_overflows = !std::isfinite(__half2float(__float2half_rn(81920.0f)));

    std::vector<double> ref(n), ref_sab(n);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < dim; ++c) {
            const size_t idx = static_cast<size_t>(r) * dim + c;
            ref[idx] = bf_to_d(h_dst[idx]) + bf_to_d(h_bias[c]);
            ref_sab[idx] = bf_to_d(h_dst[idx]) + bf_to_d(h_bias[(c + 1) % dim]);
        }
    }
    GuardedBuf<__nv_bfloat16> d_dst(n), d_bias(static_cast<size_t>(dim));
    d_dst.upload(h_dst);
    d_bias.upload(h_bias);
    const int rc = es_vision_add_bias_bf16(d_dst.ptr(), d_bias.cptr(), rows, dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_dst.download();
    const Err e = compare_bf16_vs_f64(got, ref);
    const double bytes = static_cast<double>(2 * n + static_cast<size_t>(dim)) * sizeof(__nv_bfloat16);
    const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
        (void)es_vision_add_bias_bf16(d_dst.ptr(), d_bias.cptr(), rows, dim, nullptr);
    });
    // At 82432.0, BF16 ulp=512 (0.5 ulp=256); rel_l2 bound 5e-3.
    const bool ok = (rc == 0) && f16_overflows &&
                    d_dst.verify_canaries("bias_bf16_d") && d_bias.verify_canaries("bias_bf16_b") &&
                    all_finite_bf16(got) && check_err_ok(e, 256.0, 5e-3);
    report_roofline("add_bias_bf16_1024x2048_gt65504", ok, e, 256.0, 5e-3, rm,
                    "scalar 16b RMW + int64 modulo; 81920 finite");
    check_sabotage("add_bias_bf16_sab_shifted_col", compare_bf16_vs_f64(got, ref_sab),
                   0.1, 1e-3, "[req div > 1e-3: col vs (col+1)%dim]");
}

static void test_gelu_tanh_bf16() {
    Rng rng(603);
    {
        GuardedBuf<__nv_bfloat16> s(64), d(64);
        d.poison_and_verify(0x14u);
        const bool ok = (es_vision_gelu_tanh_bf16(nullptr, s.cptr(), 64, nullptr) == 1) &&
                        (es_vision_gelu_tanh_bf16(d.ptr(), nullptr, 64, nullptr) == 1) &&
                        (es_vision_gelu_tanh_bf16(d.ptr(), s.cptr(), -1, nullptr) == 1) &&
                        (es_vision_gelu_tanh_bf16(d.ptr(), s.cptr(), 0, nullptr) == 0) &&
                        d.verify_poison_intact(0x14u) && d.verify_canaries("gelu_bf16_guard");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("gelu_tanh_bf16_guards_and_zero_n", ok, e, 0.0, 0.0, "[rc==1 bad args, n=0 keeps poison]");
    }
    const size_t n = 1024u * 4096u;
    std::vector<__nv_bfloat16> h_src(n);
    for (auto& x : h_src) x = f32_to_bf(rng.uniform(-4.0f, 4.0f));
    h_src[0] = f32_to_bf(81920.0f);
    h_src[1] = f32_to_bf(-81920.0f);
    std::vector<double> ref(n), ref_silu_sab(n);
    for (size_t i = 0; i < n; ++i) {
        const double x = bf_to_d(h_src[i]);
        const double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        ref[i] = 0.5 * x * (1.0 + std::tanh(inner));
        ref_silu_sab[i] = nc_proof::d_silu(x);
    }
    GuardedBuf<__nv_bfloat16> d_src(n), d_dst(n);
    d_src.upload(h_src);
    d_dst.poison_and_verify(0x15u);
    const int rc = es_vision_gelu_tanh_bf16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_dst.download();
    const Err e = compare_bf16_vs_f64(got, ref);
    const double bytes = static_cast<double>(2 * n) * sizeof(__nv_bfloat16);
    const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
        (void)es_vision_gelu_tanh_bf16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    });
    const bool extremes_ok = std::isfinite(bf_to_d(got[0])) && std::fabs(bf_to_d(got[0]) - 81920.0) <= 512.0 &&
                             std::isfinite(bf_to_d(got[1])) && std::fabs(bf_to_d(got[1])) <= 1e-6;
    report_roofline("gelu_tanh_bf16_1024x4096_gt65504",
                    (rc == 0) && extremes_ok && d_src.verify_canaries("gelu_bf_s") &&
                    d_dst.verify_canaries("gelu_bf_d") && all_finite_bf16(got) &&
                    check_err_ok(e, 0.04, 5e-3),
                    e, 0.04, 5e-3, rm, "scalar 16b load/store + SFU tanhf; +/-81920 finite");

    const int rc_ip = es_vision_gelu_tanh_bf16(d_src.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Err e_ip = compare_bf16_vs_f64(d_src.download(), ref);
    report("gelu_tanh_bf16_inplace_1024x4096",
           (rc_ip == 0) && d_src.verify_canaries("gelu_bf_ip") && check_err_ok(e_ip, 0.04, 5e-3),
           e_ip, 0.04, 5e-3);
    check_sabotage("gelu_tanh_bf16_sab_silu", compare_bf16_vs_f64(got, ref_silu_sab),
                   0.05, 1e-3, "[req div > 1e-3: GELU-tanh != SiLU]");
}

static void test_rope_2d_interleaved_bf16() {
    Rng rng(604);
    {
        GuardedBuf<__nv_bfloat16> q(64), k(64);
        GuardedBuf<float> freq(16);
        q.poison_and_verify(0x16u);
        k.poison_and_verify(0x17u);
        const bool ok = (es_vision_rope_2d_interleaved_bf16(q.ptr(), k.ptr(), nullptr, 4, 2, 8, nullptr) == 1) &&
                        (es_vision_rope_2d_interleaved_bf16(q.ptr(), k.ptr(), freq.cptr(), 4, 2, 7, nullptr) == 1) &&
                        (es_vision_rope_2d_interleaved_bf16(q.ptr(), k.ptr(), freq.cptr(), 0, 2, 8, nullptr) == 0) &&
                        q.verify_poison_intact(0x16u) && k.verify_poison_intact(0x17u);
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("rope_2d_interleaved_bf16_guards", ok, e, 0.0, 0.0, "[odd hd/null freq rc==1, seq=0 keeps poison]");
    }
    const int seq_len = 1024, num_heads = 16, head_dim = 128, half_d = head_dim / 2;
    const size_t total = static_cast<size_t>(seq_len) * num_heads * head_dim;
    std::vector<__nv_bfloat16> h_q(total), h_k(total);
    std::vector<float> h_freq(static_cast<size_t>(seq_len) * half_d);
    for (auto& x : h_q) x = f32_to_bf(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_k) x = f32_to_bf(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_freq) x = rng.uniform(-6.0f, 6.0f);
    // Inject >65504 values into Q and K pair 0.
    h_q[0] = f32_to_bf(81920.0f);
    h_q[1] = f32_to_bf(-81920.0f);
    h_k[0] = f32_to_bf(81920.0f);
    h_k[1] = f32_to_bf(40960.0f);

    std::vector<double> ref_q(total), ref_k(total), ref_split_sab(total);
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            const size_t base = (static_cast<size_t>(s) * num_heads + h) * head_dim;
            for (int j = 0; j < half_d; ++j) {
                const double th = static_cast<double>(h_freq[static_cast<size_t>(s) * half_d + j]);
                const double cs = std::cos(th), sn = std::sin(th);
                const size_t p0 = base + 2 * static_cast<size_t>(j);
                const size_t p1 = p0 + 1;
                const double q0 = bf_to_d(h_q[p0]), q1 = bf_to_d(h_q[p1]);
                ref_q[p0] = q0 * cs - q1 * sn;
                ref_q[p1] = q1 * cs + q0 * sn;
                const double k0 = bf_to_d(h_k[p0]), k1 = bf_to_d(h_k[p1]);
                ref_k[p0] = k0 * cs - k1 * sn;
                ref_k[p1] = k1 * cs + k0 * sn;
                const double sq0 = bf_to_d(h_q[base + j]), sq1 = bf_to_d(h_q[base + j + half_d]);
                ref_split_sab[base + j] = sq0 * cs - sq1 * sn;
                ref_split_sab[base + j + half_d] = sq1 * cs + sq0 * sn;
            }
        }
    }
    GuardedBuf<__nv_bfloat16> d_q(total), d_k(total);
    GuardedBuf<float> d_freq(h_freq.size());
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_freq.upload(h_freq);
    const int rc = es_vision_rope_2d_interleaved_bf16(d_q.ptr(), d_k.ptr(), d_freq.cptr(),
                                                       seq_len, num_heads, head_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got_q = d_q.download();
    const auto got_k = d_k.download();
    const Err eq = compare_bf16_vs_f64(got_q, ref_q);
    const Err ek = compare_bf16_vs_f64(got_k, ref_k);
    const double bytes = static_cast<double>(4 * total) * sizeof(__nv_bfloat16) +
                         static_cast<double>(h_freq.size()) * sizeof(float);
    const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
        (void)es_vision_rope_2d_interleaved_bf16(d_q.ptr(), d_k.ptr(), d_freq.cptr(),
                                                 seq_len, num_heads, head_dim, nullptr);
    });
    const bool can_ok = d_q.verify_canaries("rope_bf_q") && d_k.verify_canaries("rope_bf_k") &&
                        d_freq.verify_canaries("rope_bf_f");
    // At |q|<=115852 (sqrt(2)*81920), BF16 ulp=512 (0.5 ulp=256); rel_l2 bound 1e-2.
    report_roofline("rope_2d_interleaved_bf16_1024x16x128_gt65504(Q)",
                    (rc == 0) && can_ok && all_finite_bf16(got_q) && check_err_ok(eq, 512.0, 1e-2),
                    eq, 512.0, 1e-2, rm, "scalar bf16 pairs + __sincosf; 81920 finite");
    report("rope_2d_interleaved_bf16_1024x16x128_gt65504(K)",
           (rc == 0) && can_ok && all_finite_bf16(got_k) && check_err_ok(ek, 512.0, 1e-2),
           ek, 512.0, 1e-2);
    check_sabotage("rope_2d_interleaved_bf16_sab_split_half", compare_bf16_vs_f64(got_q, ref_split_sab),
                   0.1, 0.1, "[req rel_l2 > 0.1: interleaved != split-half]");
    // Q-only leaves K poison untouched.
    d_q.upload(h_q);
    d_k.poison_and_verify(0x18u);
    const int rc_qo = es_vision_rope_2d_interleaved_bf16(d_q.ptr(), nullptr, d_freq.cptr(),
                                                          seq_len, num_heads, head_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    Err eo;
    const bool qo_ok = (rc_qo == 0) && d_k.verify_poison_intact(0x18u) &&
                       check_err_ok(compare_bf16_vs_f64(d_q.download(), ref_q), 512.0, 1e-2);
    eo.max_abs = qo_ok ? 0.0 : 1.0;
    report("rope_2d_interleaved_bf16_q_only_keeps_k_poison", qo_ok, eo, 0.0, 0.0);
}

static void test_sdpa_bf16_case(const char* label, int seq_len, int num_heads, int head_dim,
                                uint32_t seed, bool inject_large_v, bool do_roofline, bool do_sabotage) {
    Rng rng(seed);
    const size_t total = static_cast<size_t>(seq_len) * num_heads * head_dim;
    std::vector<__nv_bfloat16> h_q(total), h_k(total), h_v(total);
    for (auto& x : h_q) x = f32_to_bf(rng.uniform(-0.8f, 0.8f));
    for (auto& x : h_k) x = f32_to_bf(rng.uniform(-0.8f, 0.8f));
    for (auto& x : h_v) x = f32_to_bf(rng.uniform(-0.8f, 0.8f));
    if (inject_large_v) {
        for (int d = 0; d < head_dim; ++d) {
            h_v[static_cast<size_t>(d)] = f32_to_bf((d & 1) ? -81920.0f : 81920.0f);
        }
    }
    std::vector<double> ref(total, 0.0), ref_causal(total, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> scores(static_cast<size_t>(seq_len));
    for (int h = 0; h < num_heads; ++h) {
        for (int qi = 0; qi < seq_len; ++qi) {
            const size_t q_off = (static_cast<size_t>(qi) * num_heads + h) * head_dim;
            double mx = -1e300;
            for (int kj = 0; kj < seq_len; ++kj) {
                const size_t k_off = (static_cast<size_t>(kj) * num_heads + h) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += bf_to_d(h_q[q_off + d]) * bf_to_d(h_k[k_off + d]);
                scores[static_cast<size_t>(kj)] = dot * scale;
                if (scores[static_cast<size_t>(kj)] > mx) mx = scores[static_cast<size_t>(kj)];
            }
            double sum_exp = 0.0;
            for (int kj = 0; kj < seq_len; ++kj) {
                scores[static_cast<size_t>(kj)] = std::exp(scores[static_cast<size_t>(kj)] - mx);
                sum_exp += scores[static_cast<size_t>(kj)];
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int kj = 0; kj < seq_len; ++kj) {
                    acc += scores[static_cast<size_t>(kj)] * bf_to_d(h_v[(static_cast<size_t>(kj) * num_heads + h) * head_dim + d]);
                }
                ref[q_off + d] = acc / sum_exp;
            }
            if (do_sabotage) {
                double mx_c = -1e300, sum_c = 0.0;
                for (int kj = 0; kj <= qi; ++kj) {
                    const size_t k_off = (static_cast<size_t>(kj) * num_heads + h) * head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) dot += bf_to_d(h_q[q_off + d]) * bf_to_d(h_k[k_off + d]);
                    scores[static_cast<size_t>(kj)] = dot * scale;
                    if (scores[static_cast<size_t>(kj)] > mx_c) mx_c = scores[static_cast<size_t>(kj)];
                }
                for (int kj = 0; kj <= qi; ++kj) {
                    scores[static_cast<size_t>(kj)] = std::exp(scores[static_cast<size_t>(kj)] - mx_c);
                    sum_c += scores[static_cast<size_t>(kj)];
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj <= qi; ++kj) {
                        acc += scores[static_cast<size_t>(kj)] * bf_to_d(h_v[(static_cast<size_t>(kj) * num_heads + h) * head_dim + d]);
                    }
                    ref_causal[q_off + d] = acc / sum_c;
                }
            }
        }
    }
    GuardedBuf<__nv_bfloat16> d_q(total), d_k(total), d_v(total), d_out(total);
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_out.poison_and_verify(0x19u);
    const int rc = es_vision_sdpa_bf16(d_out.ptr(), d_q.cptr(), d_k.cptr(), d_v.cptr(),
                                       seq_len, num_heads, head_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_out.download();
    const Err e = compare_bf16_vs_f64(got, ref);
    const double max_b = inject_large_v ? 8.0 : 0.01;
    const double rel_b = 0.01;
    const bool ok = (rc == 0) && d_q.verify_canaries(label) && d_k.verify_canaries(label) &&
                    d_v.verify_canaries(label) && d_out.verify_canaries(label) &&
                    all_finite_bf16(got) && check_err_ok(e, max_b, rel_b);
    if (do_roofline) {
        const double bytes = static_cast<double>(4 * total) * sizeof(__nv_bfloat16);
        const RooflineMetrics rm = measure_roofline(3, 15, bytes, [&]() {
            (void)es_vision_sdpa_bf16(d_out.ptr(), d_q.cptr(), d_k.cptr(), d_v.cptr(),
                                      seq_len, num_heads, head_dim, nullptr);
        });
        report_roofline(label, ok, e, max_b, rel_b, rm, "tiled shmem BF16 + FP32 online softmax");
    } else {
        report(label, ok, e, max_b, rel_b);
    }
    if (do_sabotage) {
        check_sabotage("sdpa_bf16_sab_causal", compare_bf16_vs_f64(got, ref_causal),
                       0.2, 0.2, "[req div > 0.2: bidirectional != causal]");
    }
}

static void test_sdpa_bf16() {
    {
        GuardedBuf<__nv_bfloat16> q(64), k(64), v(64), o(64);
        o.poison_and_verify(0x1Au);
        const bool ok = (es_vision_sdpa_bf16(nullptr, q.cptr(), k.cptr(), v.cptr(), 4, 2, 8, nullptr) == 1) &&
                        (es_vision_sdpa_bf16(o.ptr(), q.cptr(), k.cptr(), v.cptr(), 4, 2, 129, nullptr) == 1) &&
                        (es_vision_sdpa_bf16(o.ptr(), q.cptr(), k.cptr(), v.cptr(), 0, 2, 8, nullptr) == 0) &&
                        o.verify_poison_intact(0x1Au) && o.verify_canaries("sdpa_bf16_guard");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("sdpa_bf16_guards_and_zero_seq", ok, e, 0.0, 0.0, "[hd>128/null rc==1, seq=0 keeps poison]");
    }
    test_sdpa_bf16_case("sdpa_bf16_96x16x72", 96, 16, 72, 605, false, false, false);
    test_sdpa_bf16_case("sdpa_bf16_pixtral_130x16x128_gt65504", 130, 16, 128, 609, true, true, true);
}

int main() {
    print_vram_header("test_vision_norm_rope_sdpa");
    run_canary_self_test();
    test_layernorm();
    test_add_bias_and_residual();
    test_gelu_tanh();
    test_rope_2d();
    test_transpose_merge();
    test_sdpa();
    test_f16_to_bf16();
    test_add_bias_bf16();
    test_gelu_tanh_bf16();
    test_rope_2d_interleaved_bf16();
    test_sdpa_bf16();
    return print_suite_summary("test_vision_norm_rope_sdpa");
}
