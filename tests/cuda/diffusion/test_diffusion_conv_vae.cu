// Scope: 5-pillar CUDA proof suite for diffusion VAE/conv kernels (groupnorm+silu,
//   rmsnorm_2d_gamma+silu, conv2d 1x1/3x3 tiled and general paths, nearest
//   upsample2d, channel norm/denorm).
// Pillars: FP64 CPU reference oracle with tight bounds, production-scale dims
//   (C=64, H=64, W=64), NaN poison + 256B OOB canaries, sabotage negative controls,
//   HBM roofline timing, and non-default stream isolation verification.

#include "es_kernels/common.h"
#include "es_kernels/diffusion.h"
#include "es_kernels/diffusion_ops.h"
#include "nc_proof_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using nc_proof::Err;
using nc_proof::GuardedBuf;
using nc_proof::Rng;
using nc_proof::RooflineMetrics;
using nc_proof::print_suite_summary;
using nc_proof::print_vram_header;
using nc_proof::report;
using nc_proof::report_roofline;
using nc_proof::run_canary_self_test;

namespace {

template <typename Fn>
static RooflineMetrics measure_roofline_stream(cudaStream_t stream, int warmup, int iters, double min_bytes, Fn&& fn) {
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    RooflineMetrics rm;
    rm.ms = static_cast<double>(ms_total) / static_cast<double>(iters);
    rm.gbs = (rm.ms > 0.0) ? ((min_bytes / 1e9) / (rm.ms / 1e3)) : 0.0;
    rm.pct_roof = 100.0 * rm.gbs / nc_proof::device_peak_bw_gbs();
    return rm;
}

constexpr uint16_t kPoisonBf16 = 0x7FC1u;

static inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }
static inline double bf16_to_d(__nv_bfloat16 v) { return static_cast<double>(__bfloat162float(v)); }

static Err compare_bf16_vs_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
    Err e;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = bf16_to_d(got[i]);
        const double r = ref[i];
        if (!std::isfinite(g)) {
            e.has_nan_inf = true;
            e.max_abs = 1e30;
            e.rel_l2 = 1e30;
            return e;
        }
        const double d = std::fabs(g - r);
        if (d > e.max_abs) e.max_abs = d;
        num += d * d;
        den += r * r;
    }
    e.rel_l2 = std::sqrt(num / (den + 1e-24));
    return e;
}

static Err compare_bf16_exact(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    Err e;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint16_t ua = *reinterpret_cast<const uint16_t*>(&a[i]);
        const uint16_t ub = *reinterpret_cast<const uint16_t*>(&b[i]);
        if (ua != ub) {
            const double d = std::fabs(bf16_to_d(a[i]) - bf16_to_d(b[i]));
            if (d > e.max_abs) e.max_abs = d;
            e.rel_l2 += 1.0;
        }
    }
    return e;
}

static void fill_bf16(std::vector<__nv_bfloat16>& v, Rng& rng, float lo, float hi) {
    for (auto& x : v) x = f32_to_bf16(rng.uniform(lo, hi));
}

static void test_invalid_args_and_poison() {
    GuardedBuf<__nv_bfloat16> x(64), g(16), b(16), w(64), out(64);
    GuardedBuf<float> mean(16), std_v(16);
    out.poison_and_verify(0x5Au);

    const es_status_t r1 = es_diff_groupnorm_silu_bf16(nullptr, nullptr, nullptr, out.ptr(), 1, 8, 8, 4, 1e-5f, 1, nullptr);
    const es_status_t r2 = es_diff_groupnorm_silu_bf16(x.cptr(), nullptr, nullptr, out.ptr(), 1, 7, 8, 4, 1e-5f, 0, nullptr);
    const es_status_t r3 = es_diff_groupnorm_silu_bf16(x.cptr(), nullptr, nullptr, out.ptr(), 1, 8, 8, 4, 0.0f, 0, nullptr);
    const es_status_t r4 = es_diff_conv2d_bf16(nullptr, w.cptr(), nullptr, out.ptr(), 1, 4, 4, 4, 4, 3, 3, 1, 1, 1, 1, nullptr);
    const es_status_t r5 = es_diff_conv2d_bf16(x.cptr(), w.cptr(), nullptr, out.ptr(), 1, 4, 2, 2, 4, 5, 5, 1, 1, 0, 0, nullptr);
    const es_status_t r6 = es_diff_upsample2d_nearest_bf16(x.cptr(), out.ptr(), 1, 4, 4, 4, 0, nullptr);
    const es_status_t r7 = es_diff_channel_norm_bf16(x.cptr(), nullptr, std_v.cptr(), out.ptr(), 1, 4, 8, 0, nullptr);
    const es_status_t r8 = es_diff_channel_norm_bf16(x.cptr(), mean.cptr(), nullptr, out.ptr(), 1, 4, 8, 1, nullptr);
    const es_status_t r9 = es_diff_rmsnorm_2d_gamma_bf16(nullptr, g.cptr(), out.ptr(), 1, 8, 8, 1e-5f, 0, nullptr);
    const es_status_t r10 = es_diff_rmsnorm_2d_gamma_bf16(x.cptr(), g.cptr(), out.ptr(), 1, 0, 8, 1e-5f, 0, nullptr);
    const es_status_t r11 = es_diff_rmsnorm_2d_gamma_bf16(x.cptr(), g.cptr(), out.ptr(), 1, 8, 8, -1e-5f, 1, nullptr);
    const es_status_t r12 = es_diff_qwen21_res_shortcut_bf16(nullptr, out.ptr(), 1, 8, 8, 4, 4, 2, 2, 0, nullptr);
    const es_status_t r13 = es_diff_qwen21_res_shortcut_bf16(out.cptr(), out.ptr(), 1, 8, 8, 4, 4, 2, 2, 0, nullptr);
    const es_status_t r14 = es_diff_qwen21_res_shortcut_bf16(x.cptr(), out.ptr(), 1, 8, 8, 4, 4, 2, 2, 2, nullptr);
    const es_status_t r15 = es_diff_qwen21_res_shortcut_bf16(x.cptr(), out.ptr(), 1, 6, 4, 4, 4, 1, 2, 0, nullptr);
    const es_status_t r16 = es_diff_qwen21_res_shortcut_bf16(x.cptr(), out.ptr(), 1, 8, 8, 3, 4, 2, 2, 1, nullptr);

    const bool poison_ok = out.verify_poison_intact(0x5Au);
    const bool can_ok = x.verify_canaries("conv_inv_x") && out.verify_canaries("conv_inv_out");
    const bool ok = (r1 == ES_ERR_INVALID_ARG) && (r2 == ES_ERR_INVALID_ARG) &&
                    (r3 == ES_ERR_INVALID_ARG) && (r4 == ES_ERR_INVALID_ARG) &&
                    (r5 == ES_ERR_INVALID_ARG) && (r6 == ES_ERR_INVALID_ARG) &&
                    (r7 == ES_ERR_INVALID_ARG) && (r8 == ES_ERR_INVALID_ARG) &&
                    (r9 == ES_ERR_INVALID_ARG) && (r10 == ES_ERR_INVALID_ARG) &&
                    (r11 == ES_ERR_INVALID_ARG) && (r12 == ES_ERR_INVALID_ARG) &&
                    (r13 == ES_ERR_INVALID_ARG) && (r14 == ES_ERR_INVALID_ARG) &&
                    (r15 == ES_ERR_INVALID_ARG) && (r16 == ES_ERR_INVALID_ARG) &&
                    poison_ok && can_ok;
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("conv_vae_invalid_args_and_poison", ok, e, 0.0, 0.0, "sabotage=null+bad_dims+poison_intact");
}

static void test_groupnorm_silu(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xC0011001u);
    const int n = quick ? 2 : 1;
    const int c = 64;
    const int h = quick ? 16 : 64;
    const int w = quick ? 16 : 64;
    const int hw = h * w;
    const int groups = 16;
    const float eps = 1e-5f;

    const size_t total = static_cast<size_t>(n) * c * hw;
    std::vector<__nv_bfloat16> hx(total), hg(c), hb(c), hout(total);
    fill_bf16(hx, rng, -2.0f, 2.0f);
    fill_bf16(hg, rng, 0.5f, 1.5f);
    fill_bf16(hb, rng, -0.5f, 0.5f);

    GuardedBuf<__nv_bfloat16> dx(total), dg(c), db(c), dout(total);
    dx.upload(hx);
    dg.upload(hg);
    db.upload(hb);

    for (int apply_silu = 0; apply_silu <= 1; ++apply_silu) {
        const bool use_affine = (apply_silu == 1);
        dout.poison_and_verify(0xA5u);
        ES_CHECK(es_diff_groupnorm_silu_bf16(
            dx.cptr(), use_affine ? dg.cptr() : nullptr, use_affine ? db.cptr() : nullptr,
            dout.ptr(), n, c, hw, groups, eps, apply_silu, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dout.download();

        std::vector<double> ref(total);
        const int cpg = c / groups;
        for (int ni = 0; ni < n; ++ni) {
            for (int gr = 0; gr < groups; ++gr) {
                const int64_t cnt = static_cast<int64_t>(cpg) * hw;
                const int64_t base = (static_cast<int64_t>(ni) * c + gr * cpg) * hw;
                double sum = 0.0;
                for (int64_t i = 0; i < cnt; ++i) sum += bf16_to_d(hx[base + i]);
                const double mean = sum / static_cast<double>(cnt);
                double var = 0.0;
                for (int64_t i = 0; i < cnt; ++i) {
                    const double d = bf16_to_d(hx[base + i]) - mean;
                    var += d * d;
                }
                var /= static_cast<double>(cnt);
                const double rstd = 1.0 / std::sqrt(var + static_cast<double>(eps));
                for (int64_t i = 0; i < cnt; ++i) {
                    const int ch = gr * cpg + static_cast<int>(i / hw);
                    const double gv = use_affine ? bf16_to_d(hg[ch]) : 1.0;
                    const double bv = use_affine ? bf16_to_d(hb[ch]) : 0.0;
                    double y = (bf16_to_d(hx[base + i]) - mean) * rstd * gv + bv;
                    if (apply_silu) y = y / (1.0 + std::exp(-y));
                    ref[base + i] = y;
                }
            }
        }

        const Err e = compare_bf16_vs_f64(hout, ref);
        const bool can_ok = dx.verify_canaries("gn_x") && dout.verify_canaries("gn_out");
        const double bytes = static_cast<double>(total) * 4.0 + (use_affine ? c * 4.0 : 0.0);
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_groupnorm_silu_bf16(
                dx.cptr(), use_affine ? dg.cptr() : nullptr, use_affine ? db.cptr() : nullptr,
                dout.ptr(), n, c, hw, groups, eps, apply_silu, reinterpret_cast<es_stream_t>(stream)));
        });
        const bool ok = !e.has_nan_inf && e.max_abs <= 0.06 && e.rel_l2 <= 0.01 && can_ok;
        report_roofline(apply_silu ? "groupnorm_silu_affine_bf16" : "groupnorm_no_silu_no_affine_bf16",
                        ok, e, 0.06, 0.01, rm, "bw-bound", quick ? "quick" : "prod-scale");
    }
}

static void run_rmsnorm_case(const char* name, int n, int c, int hw, bool use_gamma,
                             int apply_silu, int warmup, int iters, cudaStream_t stream, uint32_t seed) {
    Rng rng(seed);
    const float eps = 1e-5f;
    const size_t total = static_cast<size_t>(n) * c * hw;
    std::vector<__nv_bfloat16> hx(total), hg(c), hout(total), hout_b(total);
    fill_bf16(hx, rng, -2.0f, 2.0f);
    fill_bf16(hg, rng, 0.5f, 1.5f);

    GuardedBuf<__nv_bfloat16> dx(total), dg(c), dout(total), dout_b(total);
    dx.upload(hx);
    dg.upload(hg);
    dout.poison_and_verify(0x5Cu);
    dout_b.poison_and_verify(0x5Du);

    cudaStream_t stream_b = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking));
    ES_CHECK(es_diff_rmsnorm_2d_gamma_bf16(
        dx.cptr(), use_gamma ? dg.cptr() : nullptr, dout.ptr(), n, c, hw, eps, apply_silu, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_diff_rmsnorm_2d_gamma_bf16(
        dx.cptr(), use_gamma ? dg.cptr() : nullptr, dout_b.ptr(), n, c, hw, eps, apply_silu, reinterpret_cast<es_stream_t>(stream_b)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream_b));
    CUDA_CHECK(cudaStreamDestroy(stream_b));
    hout = dout.download();
    hout_b = dout_b.download();

    std::vector<double> ref(total);
    for (int ni = 0; ni < n; ++ni) {
        const size_t n_base = static_cast<size_t>(ni) * c * hw;
        for (int p = 0; p < hw; ++p) {
            double s2 = 0.0;
            for (int ch = 0; ch < c; ++ch) {
                const double v = bf16_to_d(hx[n_base + static_cast<size_t>(ch) * hw + p]);
                s2 += v * v;
            }
            const double rstd = 1.0 / std::sqrt(s2 / static_cast<double>(c) + static_cast<double>(eps));
            for (int ch = 0; ch < c; ++ch) {
                const size_t off = n_base + static_cast<size_t>(ch) * hw + p;
                const double g = use_gamma ? bf16_to_d(hg[ch]) : 1.0;
                double y = bf16_to_d(hx[off]) * rstd * g;
                if (apply_silu) y = y / (1.0 + std::exp(-y));
                ref[off] = y;
            }
        }
    }

    const Err e = compare_bf16_vs_f64(hout, ref);
    const Err e_iso = compare_bf16_exact(hout, hout_b);
    const bool can_ok = dx.verify_canaries("rms_x") && dout.verify_canaries("rms_out");
    const double bytes = static_cast<double>(total) * 4.0 + (use_gamma ? c * 2.0 : 0.0);
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_rmsnorm_2d_gamma_bf16(
            dx.cptr(), use_gamma ? dg.cptr() : nullptr, dout.ptr(), n, c, hw, eps, apply_silu, reinterpret_cast<es_stream_t>(stream)));
    });
    const bool ok = !e.has_nan_inf && e.max_abs <= 0.05 && e.rel_l2 <= 0.01 && can_ok && e_iso.max_abs == 0.0;
    report_roofline(name, ok, e, 0.05, 0.01, rm, "bw-bound");
}

static void test_rmsnorm_2d_gamma(bool quick, int warmup, int iters, cudaStream_t stream) {
    run_rmsnorm_case("rmsnorm_2d_nogamma_nosilu_bf16", 1, 64, quick ? 256 : 4096,
                     false, 0, warmup, iters, stream, 0xC0044001u);
    run_rmsnorm_case("rmsnorm_2d_gamma_silu_vec2_bf16", quick ? 1 : 2, 64, quick ? 256 : 4096,
                     true, 1, warmup, iters, stream, 0xC0044002u);
}

static void test_conv2d(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xC0022002u);

    // Path A: fast 3x3 stride-1 shared-memory tiled kernel.
    {
        const int n = 1;
        const int c_in = quick ? 16 : 64;
        const int c_out = quick ? 16 : 64;
        const int h = quick ? 16 : 64;
        const int w = quick ? 16 : 64;
        const int kh = 3, kw = 3, sh = 1, sw = 1, ph = 1, pw = 1;
        const int h_out = h;
        const int w_out = w;

        const size_t x_sz = static_cast<size_t>(n) * c_in * h * w;
        const size_t w_sz = static_cast<size_t>(c_out) * c_in * kh * kw;
        const size_t o_sz = static_cast<size_t>(n) * c_out * h_out * w_out;

        std::vector<__nv_bfloat16> hx(x_sz), hw(w_sz), hb(c_out), hout(o_sz);
        fill_bf16(hx, rng, -0.5f, 0.5f);
        fill_bf16(hw, rng, -0.25f, 0.25f);
        fill_bf16(hb, rng, -0.25f, 0.25f);

        GuardedBuf<__nv_bfloat16> dx(x_sz), dw(w_sz), db(c_out), dout(o_sz);
        dx.upload(hx);
        dw.upload(hw);
        db.upload(hb);
        dout.poison_and_verify(0x33u);

        ES_CHECK(es_diff_conv2d_bf16(
            dx.cptr(), dw.cptr(), db.cptr(), dout.ptr(),
            n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dout.download();

        // Verify full output in quick mode, strided exact subset in prod-scale mode.
        const size_t step = quick ? 1 : 64;
        std::vector<__nv_bfloat16> got_sub;
        std::vector<double> ref_sub;
        for (size_t idx = 0; idx < o_sz; idx += step) {
            const int ow = static_cast<int>(idx % w_out);
            const size_t rem = idx / w_out;
            const int oh = static_cast<int>(rem % h_out);
            const int oc = static_cast<int>((rem / h_out) % c_out);
            const int ni = static_cast<int>(rem / (static_cast<size_t>(h_out) * c_out));
            double acc = bf16_to_d(hb[oc]);
            for (int ic = 0; ic < c_in; ++ic) {
                for (int ky = 0; ky < kh; ++ky) {
                    const int ih = oh * sh - ph + ky;
                    if (ih < 0 || ih >= h) continue;
                    for (int kx = 0; kx < kw; ++kx) {
                        const int iw = ow * sw - pw + kx;
                        if (iw < 0 || iw >= w) continue;
                        const size_t xi = ((static_cast<size_t>(ni) * c_in + ic) * h + ih) * w + iw;
                        const size_t wi = ((static_cast<size_t>(oc) * c_in + ic) * kh + ky) * kw + kx;
                        acc += bf16_to_d(hx[xi]) * bf16_to_d(hw[wi]);
                    }
                }
            }
            got_sub.push_back(hout[idx]);
            ref_sub.push_back(acc);
        }

        const Err e = compare_bf16_vs_f64(got_sub, ref_sub);
        const bool can_ok = dx.verify_canaries("conv3_x") && dw.verify_canaries("conv3_w") && dout.verify_canaries("conv3_out");
        const double bytes = static_cast<double>(x_sz + w_sz + o_sz) * 2.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_conv2d_bf16(
                dx.cptr(), dw.cptr(), db.cptr(), dout.ptr(),
                n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw, reinterpret_cast<es_stream_t>(stream)));
        });
        const bool ok = !e.has_nan_inf && e.max_abs <= 0.08 && e.rel_l2 <= 0.01 && can_ok;
        report_roofline("conv2d_3x3_s1_tiled_bf16", ok, e, 0.08, 0.01, rm, "compute/shmem",
                        quick ? "16x16x16" : "64x64x64");
    }

    // Path B: fast 1x1 pointwise stride-1 pad-0 tiled kernel.
    {
        const int n = 1;
        const int c_in = quick ? 32 : 64;
        const int c_out = quick ? 32 : 64;
        const int h = quick ? 16 : 64;
        const int w = quick ? 16 : 64;
        const int hw = h * w;
        const size_t x_sz = static_cast<size_t>(n) * c_in * hw;
        const size_t w_sz = static_cast<size_t>(c_out) * c_in;
        const size_t o_sz = static_cast<size_t>(n) * c_out * hw;

        std::vector<__nv_bfloat16> hx(x_sz), hw_v(w_sz), hb(c_out), hout(o_sz);
        fill_bf16(hx, rng, -0.5f, 0.5f);
        fill_bf16(hw_v, rng, -0.25f, 0.25f);
        fill_bf16(hb, rng, -0.25f, 0.25f);

        GuardedBuf<__nv_bfloat16> dx(x_sz), dw(w_sz), db(c_out), dout(o_sz);
        dx.upload(hx);
        dw.upload(hw_v);
        db.upload(hb);
        dout.poison_and_verify(0x37u);

        ES_CHECK(es_diff_conv2d_bf16(
            dx.cptr(), dw.cptr(), db.cptr(), dout.ptr(),
            n, c_in, h, w, c_out, 1, 1, 1, 1, 0, 0, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dout.download();

        const size_t step = quick ? 1 : 64;
        std::vector<__nv_bfloat16> got_sub;
        std::vector<double> ref_sub;
        for (size_t idx = 0; idx < o_sz; idx += step) {
            const int p = static_cast<int>(idx % hw);
            const int oc = static_cast<int>((idx / hw) % c_out);
            const int ni = static_cast<int>(idx / (static_cast<size_t>(hw) * c_out));
            double acc = bf16_to_d(hb[oc]);
            for (int ic = 0; ic < c_in; ++ic) {
                const size_t xi = (static_cast<size_t>(ni) * c_in + ic) * hw + p;
                const size_t wi = static_cast<size_t>(oc) * c_in + ic;
                acc += bf16_to_d(hx[xi]) * bf16_to_d(hw_v[wi]);
            }
            got_sub.push_back(hout[idx]);
            ref_sub.push_back(acc);
        }

        const Err e = compare_bf16_vs_f64(got_sub, ref_sub);
        const bool can_ok = dx.verify_canaries("conv1_x") && dw.verify_canaries("conv1_w") && dout.verify_canaries("conv1_out");
        const double bytes = static_cast<double>(x_sz + w_sz + o_sz) * 2.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_conv2d_bf16(
                dx.cptr(), dw.cptr(), db.cptr(), dout.ptr(),
                n, c_in, h, w, c_out, 1, 1, 1, 1, 0, 0, reinterpret_cast<es_stream_t>(stream)));
        });
        const bool ok = !e.has_nan_inf && e.max_abs <= 0.05 && e.rel_l2 <= 0.01 && can_ok;
        report_roofline("conv2d_1x1_s1_tiled_bf16", ok, e, 0.05, 0.01, rm, "compute/shmem",
                        quick ? "32x16x16" : "64x64x64");
    }

    // Path C: general strided non-3x3 path with NULL bias.
    {
        const int n = 2, c_in = 8, c_out = 12, h = 11, w = 13;
        const int kh = 2, kw = 4, sh = 2, sw = 2, ph = 0, pw = 1;
        const int h_out = (h + 2 * ph - kh) / sh + 1;
        const int w_out = (w + 2 * pw - kw) / sw + 1;
        const size_t x_sz = static_cast<size_t>(n) * c_in * h * w;
        const size_t w_sz = static_cast<size_t>(c_out) * c_in * kh * kw;
        const size_t o_sz = static_cast<size_t>(n) * c_out * h_out * w_out;

        std::vector<__nv_bfloat16> hx(x_sz), hw(w_sz), hout(o_sz);
        fill_bf16(hx, rng, -0.5f, 0.5f);
        fill_bf16(hw, rng, -0.5f, 0.5f);

        GuardedBuf<__nv_bfloat16> dx(x_sz), dw(w_sz), dout(o_sz);
        dx.upload(hx);
        dw.upload(hw);
        dout.poison_and_verify(0x44u);

        ES_CHECK(es_diff_conv2d_bf16(
            dx.cptr(), dw.cptr(), nullptr, dout.ptr(),
            n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dout.download();

        std::vector<double> ref(o_sz, 0.0);
        for (int ni = 0; ni < n; ++ni) {
            for (int oc = 0; oc < c_out; ++oc) {
                for (int oh = 0; oh < h_out; ++oh) {
                    for (int ow = 0; ow < w_out; ++ow) {
                        double acc = 0.0;
                        for (int ic = 0; ic < c_in; ++ic) {
                            for (int ky = 0; ky < kh; ++ky) {
                                const int ih = oh * sh - ph + ky;
                                if (ih < 0 || ih >= h) continue;
                                for (int kx = 0; kx < kw; ++kx) {
                                    const int iw = ow * sw - pw + kx;
                                    if (iw < 0 || iw >= w) continue;
                                    const size_t xi = ((static_cast<size_t>(ni) * c_in + ic) * h + ih) * w + iw;
                                    const size_t wi = ((static_cast<size_t>(oc) * c_in + ic) * kh + ky) * kw + kx;
                                    acc += bf16_to_d(hx[xi]) * bf16_to_d(hw[wi]);
                                }
                            }
                        }
                        ref[((static_cast<size_t>(ni) * c_out + oc) * h_out + oh) * w_out + ow] = acc;
                    }
                }
            }
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        const bool can_ok = dout.verify_canaries("convg_out");
        const double bytes = static_cast<double>(x_sz + w_sz + o_sz) * 2.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_conv2d_bf16(
                dx.cptr(), dw.cptr(), nullptr, dout.ptr(),
                n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw, reinterpret_cast<es_stream_t>(stream)));
        });
        const bool ok = !e.has_nan_inf && e.max_abs <= 0.05 && e.rel_l2 <= 0.01 && can_ok;
        report_roofline("conv2d_general_2x4_s2_nobias_bf16", ok, e, 0.05, 0.01, rm, "direct");
    }
}

static void test_upsample_and_channel_norm(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xC0033003u);

    // Upsample2d nearest.
    {
        const int n = 1, c = 64, h_in = quick ? 16 : 32, w_in = quick ? 16 : 32, scale = 2;
        const int h_out = h_in * scale, w_out = w_in * scale;
        const size_t in_sz = static_cast<size_t>(n) * c * h_in * w_in;
        const size_t out_sz = static_cast<size_t>(n) * c * h_out * w_out;

        std::vector<__nv_bfloat16> hx(in_sz), hout(out_sz);
        fill_bf16(hx, rng, -3.0f, 3.0f);
        GuardedBuf<__nv_bfloat16> dx(in_sz), dout(out_sz);
        dx.upload(hx);
        dout.poison_and_verify(0x77u);

        ES_CHECK(es_diff_upsample2d_nearest_bf16(dx.cptr(), dout.ptr(), n, c, h_in, w_in, scale, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dout.download();

        std::vector<double> ref(out_sz);
        for (int ni = 0; ni < n; ++ni) {
            for (int ch = 0; ch < c; ++ch) {
                for (int oh = 0; oh < h_out; ++oh) {
                    for (int ow = 0; ow < w_out; ++ow) {
                        const size_t xi = ((static_cast<size_t>(ni) * c + ch) * h_in + (oh / scale)) * w_in + (ow / scale);
                        const size_t oi = ((static_cast<size_t>(ni) * c + ch) * h_out + oh) * w_out + ow;
                        ref[oi] = bf16_to_d(hx[xi]);
                    }
                }
            }
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        const bool can_ok = dx.verify_canaries("up_x") && dout.verify_canaries("up_out");
        const double bytes = static_cast<double>(in_sz + out_sz) * 2.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_upsample2d_nearest_bf16(dx.cptr(), dout.ptr(), n, c, h_in, w_in, scale, reinterpret_cast<es_stream_t>(stream)));
        });
        const bool ok = !e.has_nan_inf && e.max_abs == 0.0 && can_ok;
        report_roofline("upsample2d_nearest_bf16", ok, e, 0.0, 0.0, rm, "bw-bound");
    }

    // Channel norm forward + inverse + non-default stream isolation check.
    {
        const int n = 1, c = 64, hw = quick ? 16 * 16 : 64 * 64;
        const size_t total = static_cast<size_t>(n) * c * hw;
        std::vector<__nv_bfloat16> hx(total), hnorm(total), hinv(total), hnorm_b(total);
        std::vector<float> hmean(c), hstd(c);
        fill_bf16(hx, rng, -2.0f, 2.0f);
        for (int i = 0; i < c; ++i) {
            hmean[i] = rng.uniform(-0.5f, 0.5f);
            hstd[i] = rng.uniform(0.5f, 2.0f);
        }

        GuardedBuf<__nv_bfloat16> dx(total), dnorm(total), dinv(total), dnorm_b(total);
        GuardedBuf<float> dmean(c), dstd(c);
        dx.upload(hx);
        dmean.upload(hmean);
        dstd.upload(hstd);
        dnorm.poison_and_verify(0x11u);
        dinv.poison_and_verify(0x22u);

        cudaStream_t stream_b = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking));

        ES_CHECK(es_diff_channel_norm_bf16(dx.cptr(), dmean.cptr(), dstd.cptr(), dnorm.ptr(), n, c, hw, 0, reinterpret_cast<es_stream_t>(stream)));
        ES_CHECK(es_diff_channel_norm_bf16(dnorm.cptr(), dmean.cptr(), dstd.cptr(), dinv.ptr(), n, c, hw, 1, reinterpret_cast<es_stream_t>(stream)));
        ES_CHECK(es_diff_channel_norm_bf16(dx.cptr(), dmean.cptr(), dstd.cptr(), dnorm_b.ptr(), n, c, hw, 0, reinterpret_cast<es_stream_t>(stream_b)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamSynchronize(stream_b));
        CUDA_CHECK(cudaStreamDestroy(stream_b));

        hnorm = dnorm.download();
        hinv = dinv.download();
        hnorm_b = dnorm_b.download();

        std::vector<double> ref_norm(total), ref_inv(total);
        for (size_t i = 0; i < total; ++i) {
            const int ch = static_cast<int>((i / hw) % c);
            const double m = static_cast<double>(hmean[ch]);
            const double s = static_cast<double>(hstd[ch]);
            ref_norm[i] = (bf16_to_d(hx[i]) - m) / s;
            ref_inv[i] = (bf16_to_d(hnorm[i]) * s) + m;
        }
        const Err e_fwd = compare_bf16_vs_f64(hnorm, ref_norm);
        const Err e_inv = compare_bf16_vs_f64(hinv, ref_inv);
        const Err e_iso = compare_bf16_exact(hnorm, hnorm_b);
        const bool can_ok = dx.verify_canaries("cn_x") && dnorm.verify_canaries("cn_norm") && dinv.verify_canaries("cn_inv");
        const double bytes = static_cast<double>(total) * 4.0 + static_cast<double>(c) * 8.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_channel_norm_bf16(dx.cptr(), dmean.cptr(), dstd.cptr(), dnorm.ptr(), n, c, hw, 0, reinterpret_cast<es_stream_t>(stream)));
        });
        const bool ok_fwd = !e_fwd.has_nan_inf && e_fwd.max_abs <= 0.04 && e_fwd.rel_l2 <= 0.01 && can_ok && e_iso.max_abs == 0.0;
        const bool ok_inv = !e_inv.has_nan_inf && e_inv.max_abs <= 0.05 && e_inv.rel_l2 <= 0.01;
        report_roofline("channel_norm_fwd_stream_iso_bf16", ok_fwd, e_fwd, 0.04, 0.01, rm, "bw-bound");
        report("channel_norm_inverse_bf16", ok_inv, e_inv, 0.05, 0.01, "exact_denorm");
    }
    (void)kPoisonBf16;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    const int warmup = bench ? 8 : 2;
    const int iters = bench ? 30 : 5;

    print_vram_header(quick ? "diffusion_conv_vae --quick" : "diffusion_conv_vae");
    run_canary_self_test();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_invalid_args_and_poison();
    test_groupnorm_silu(quick, warmup, iters, stream);
    test_rmsnorm_2d_gamma(quick, warmup, iters, stream);
    test_conv2d(quick, warmup, iters, stream);
    test_upsample_and_channel_norm(quick, warmup, iters, stream);

    // Qwen-Image 2.1 T=1 residual stage shortcut proofs (DupUp3D mode=0 & AvgDown3D mode=1).
    {
        struct CaseCfg {
            const char* name;
            int in_c;
            int out_c;
            int h_in;
            int w_in;
            int ft;
            int fs;
            int mode;
        };
        const CaseCfg cases[] = {
            {"qwen21_dup_up_same_ft2", 16, 16, 4, 4, 2, 2, 0},
            {"qwen21_dup_up_half_ft2", 16, 8, 4, 4, 2, 2, 0},
            {"qwen21_dup_up_half_ft1", 16, 8, 4, 4, 1, 2, 0},
            {"qwen21_avg_down_ft1", 8, 16, 8, 8, 1, 2, 1},
            {"qwen21_avg_down_ft2", 8, 16, 8, 8, 2, 2, 1},
        };
        Rng rng(0xC0213D01u);
        for (const auto& cc : cases) {
            const int h_out = (cc.mode == 0) ? (cc.h_in * cc.fs) : (cc.h_in / cc.fs);
            const int w_out = (cc.mode == 0) ? (cc.w_in * cc.fs) : (cc.w_in / cc.fs);
            const size_t x_sz = static_cast<size_t>(cc.in_c) * cc.h_in * cc.w_in;
            const size_t o_sz = static_cast<size_t>(cc.out_c) * h_out * w_out;
            std::vector<__nv_bfloat16> hx(x_sz), ho_init(o_sz);
            fill_bf16(hx, rng, -2.0f, 2.0f);
            fill_bf16(ho_init, rng, -1.0f, 1.0f);
            std::vector<double> ref(o_sz);
            const int factor = cc.ft * cc.fs * cc.fs;
            const int hw_in = cc.h_in * cc.w_in;
            const int hw_out = h_out * w_out;
            if (cc.mode == 0) {
                const int repeats = (cc.out_c * factor) / cc.in_c;
                for (int oc = 0; oc < cc.out_c; ++oc) {
                    for (int yo = 0; yo < h_out; ++yo) {
                        for (int xo = 0; xo < w_out; ++xo) {
                            const int yi = yo / cc.fs;
                            const int dy = yo % cc.fs;
                            const int xi = xo / cc.fs;
                            const int dx = xo % cc.fs;
                            const int rep_c = (((oc * cc.ft + (cc.ft - 1)) * cc.fs + dy) * cc.fs + dx);
                            const int ic = rep_c / repeats;
                            const size_t oid = static_cast<size_t>(oc) * hw_out + yo * w_out + xo;
                            ref[oid] = bf16_to_d(ho_init[oid]) + bf16_to_d(hx[static_cast<size_t>(ic) * hw_in + yi * cc.w_in + xi]);
                        }
                    }
                }
            } else {
                const int group_size = (cc.in_c * factor) / cc.out_c;
                for (int oc = 0; oc < cc.out_c; ++oc) {
                    for (int yo = 0; yo < h_out; ++yo) {
                        for (int xo = 0; xo < w_out; ++xo) {
                            double acc = 0.0;
                            for (int g = 0; g < group_size; ++g) {
                                const int flat = oc * group_size + g;
                                const int dx = flat % cc.fs;
                                const int q1 = flat / cc.fs;
                                const int dy = q1 % cc.fs;
                                const int q2 = q1 / cc.fs;
                                const int t_sub = q2 % cc.ft;
                                if (t_sub != cc.ft - 1) continue;
                                const int ic = q2 / cc.ft;
                                acc += bf16_to_d(hx[static_cast<size_t>(ic) * hw_in + (yo * cc.fs + dy) * cc.w_in + (xo * cc.fs + dx)]);
                            }
                            const size_t oid = static_cast<size_t>(oc) * hw_out + yo * w_out + xo;
                            ref[oid] = bf16_to_d(ho_init[oid]) + acc / static_cast<double>(group_size);
                        }
                    }
                }
            }
            GuardedBuf<__nv_bfloat16> dx(x_sz), dout(o_sz);
            dx.upload(hx);
            dout.upload(ho_init);
            ES_CHECK(es_diff_qwen21_res_shortcut_bf16(
                dx.cptr(), dout.ptr(), 1, cc.in_c, cc.out_c, cc.h_in, cc.w_in, cc.ft, cc.fs, cc.mode, reinterpret_cast<es_stream_t>(stream)));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto got = dout.download();
            const Err er = compare_bf16_vs_f64(got, ref);
            const bool can_ok = dx.verify_canaries(cc.name) && dout.verify_canaries(cc.name);
            const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters,
                static_cast<double>(x_sz + o_sz * 2) * 2.0, [&]() {
                    ES_CHECK(es_diff_qwen21_res_shortcut_bf16(
                        dx.cptr(), dout.ptr(), 1, cc.in_c, cc.out_c, cc.h_in, cc.w_in, cc.ft, cc.fs, cc.mode, reinterpret_cast<es_stream_t>(stream)));
                });
            report_roofline(cc.name, !er.has_nan_inf && er.max_abs <= 0.03 && er.rel_l2 <= 0.01 && can_ok,
                            er, 0.03, 0.01, rm, cc.mode == 0 ? "DupUp3D_T1" : "AvgDown3D_T1");
        }
    }

    if (!quick) {
        // Multi-chunk im2col boundary verification (c_in=64, 256x256, 3x3 -> chunk_p < hw_out).
        Rng rng(0xC0912345u);
        const int n = 1, c_in = 64, c_out = 64, h = 256, w = 256;
        const size_t x_sz = static_cast<size_t>(n) * c_in * h * w;
        const size_t w_sz = static_cast<size_t>(c_out) * c_in * 9;
        const size_t o_sz = static_cast<size_t>(n) * c_out * h * w;
        std::vector<__nv_bfloat16> hx(x_sz), hw_v(w_sz), hb(c_out);
        fill_bf16(hx, rng, -0.5f, 0.5f);
        fill_bf16(hw_v, rng, -0.25f, 0.25f);
        fill_bf16(hb, rng, -0.25f, 0.25f);
        GuardedBuf<__nv_bfloat16> dx(x_sz), dw(w_sz), db(c_out), dout(o_sz);
        dx.upload(hx);
        dw.upload(hw_v);
        db.upload(hb);
        ES_CHECK(es_diff_conv2d_bf16(dx.cptr(), dw.cptr(), db.cptr(), dout.ptr(),
                                     n, c_in, h, w, c_out, 3, 3, 1, 1, 1, 1, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hout = dout.download();
        // Verify points across chunk boundaries (chunk_p = 14560 at c_in=64, 3x3).
        const int check_p[] = {0, 14559, 14560, 29120, 65535};
        std::vector<__nv_bfloat16> got_sub;
        std::vector<double> ref_sub;
        for (int p : check_p) {
            const int oh = p / w, ow = p % w;
            for (int oc = 0; oc < 4; ++oc) {
                double acc = bf16_to_d(hb[oc]);
                for (int ic = 0; ic < c_in; ++ic) {
                    for (int ky = 0; ky < 3; ++ky) {
                        const int ih = oh - 1 + ky;
                        if (ih < 0 || ih >= h) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iw = ow - 1 + kx;
                            if (iw < 0 || iw >= w) continue;
                            acc += bf16_to_d(hx[(static_cast<size_t>(ic) * h + ih) * w + iw]) *
                                   bf16_to_d(hw_v[((static_cast<size_t>(oc) * c_in + ic) * 3 + ky) * 3 + kx]);
                        }
                    }
                }
                got_sub.push_back(hout[static_cast<size_t>(oc) * h * w + p]);
                ref_sub.push_back(acc);
            }
        }
        const Err ec = compare_bf16_vs_f64(got_sub, ref_sub);
        report("conv2d_3x3_multichunk_stitch_bf16", !ec.has_nan_inf && ec.max_abs <= 0.12 && ec.rel_l2 <= 0.01 &&
               dout.verify_canaries("conv_chunk"), ec, 0.12, 0.01, "256x256_chunk_boundary");

        // 1x1 batched (n=2) parity check hitting cublasGemmStridedBatchedEx + vectorized bias.
        {
            const int bn = 2, bc = 32, bo_c = 48, bh_s = 16, bw_s = 16, bhw = bh_s * bw_s;
            std::vector<__nv_bfloat16> bx2(bn * bc * bhw), bw2(bo_c * bc), bb2(bo_c);
            fill_bf16(bx2, rng, -0.5f, 0.5f);
            fill_bf16(bw2, rng, -0.25f, 0.25f);
            fill_bf16(bb2, rng, -0.25f, 0.25f);
            GuardedBuf<__nv_bfloat16> dx2(bx2.size()), dw2(bw2.size()), db2(bo_c), do2(bn * bo_c * bhw);
            dx2.upload(bx2);
            dw2.upload(bw2);
            db2.upload(bb2);
            ES_CHECK(es_diff_conv2d_bf16(dx2.cptr(), dw2.cptr(), db2.cptr(), do2.ptr(),
                                         bn, bc, bh_s, bw_s, bo_c, 1, 1, 1, 1, 0, 0, reinterpret_cast<es_stream_t>(stream)));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto ho2 = do2.download();
            std::vector<__nv_bfloat16> got2; std::vector<double> ref2;
            for (int ni = 0; ni < bn; ++ni) for (int oc = 0; oc < bo_c; oc += 5) for (int p = 0; p < bhw; p += 17) {
                double acc = bf16_to_d(bb2[oc]);
                for (int ic = 0; ic < bc; ++ic) acc += bf16_to_d(bx2[(ni * bc + ic) * bhw + p]) * bf16_to_d(bw2[oc * bc + ic]);
                got2.push_back(ho2[(ni * bo_c + oc) * bhw + p]); ref2.push_back(acc);
            }
            const Err e2 = compare_bf16_vs_f64(got2, ref2);
            report("conv2d_1x1_batched_n2_bf16", !e2.has_nan_inf && e2.max_abs <= 0.08 && e2.rel_l2 <= 0.01 &&
                   do2.verify_canaries("conv1_n2"), e2, 0.08, 0.01, "strided_batched+vec8_bias");
        }

        // 3x3 pad=0 multi-chunk im2col verification (hits im2col_s1_bf16_chunk_kernel + cublasLt EPILOGUE_BIAS).
        {
            const int oh_p0 = h - 2, ow_p0 = w - 2;
            GuardedBuf<__nv_bfloat16> dp0(static_cast<size_t>(c_out) * oh_p0 * ow_p0);
            ES_CHECK(es_diff_conv2d_bf16(dx.cptr(), dw.cptr(), db.cptr(), dp0.ptr(),
                                         n, c_in, h, w, c_out, 3, 3, 1, 1, 0, 0, reinterpret_cast<es_stream_t>(stream)));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto hp0 = dp0.download();
            const int check_p0[] = {0, 14559, 14560, 29120, oh_p0 * ow_p0 - 1};
            std::vector<__nv_bfloat16> gp0; std::vector<double> rp0;
            for (int p : check_p0) {
                const int oh = p / ow_p0, ow = p % ow_p0;
                for (int oc = 0; oc < 4; ++oc) {
                    double acc = bf16_to_d(hb[oc]);
                    for (int ic = 0; ic < c_in; ++ic) for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx)
                        acc += bf16_to_d(hx[(static_cast<size_t>(ic) * h + oh + ky) * w + ow + kx]) *
                               bf16_to_d(hw_v[((static_cast<size_t>(oc) * c_in + ic) * 3 + ky) * 3 + kx]);
                    gp0.push_back(hp0[static_cast<size_t>(oc) * oh_p0 * ow_p0 + p]); rp0.push_back(acc);
                }
            }
            const Err ep0 = compare_bf16_vs_f64(gp0, rp0);
            report("conv2d_3x3_p0_im2col_multichunk_bf16", !ep0.has_nan_inf && ep0.max_abs <= 0.12 && ep0.rel_l2 <= 0.01 &&
                   dp0.verify_canaries("conv_im2col_p0"), ep0, 0.12, 0.01, "254x254_im2col_cublaslt");
        }

        // 1024x1024 TensorCore timing benchmarks (1x1, 3x3 s1p1 direct TC, and 3x3 s1p0 im2col+cublasLt).
        const int bh = 1024, bw = 1024;
        const size_t bxy = static_cast<size_t>(c_in) * bh * bw;
        GuardedBuf<__nv_bfloat16> bx(bxy), bo(bxy), bw1(c_out * c_in), bw3(c_out * c_in * 9), bb(c_out);
        CUDA_CHECK(cudaMemsetAsync(bx.ptr(), 0x3C, bxy * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(bw1.ptr(), 0x3C, static_cast<size_t>(c_out * c_in) * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(bw3.ptr(), 0x3C, static_cast<size_t>(c_out * c_in * 9) * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(bb.ptr(), 0, static_cast<size_t>(c_out) * 2, stream));
        const double bbytes = static_cast<double>(bxy) * 4.0;
        const RooflineMetrics rm1 = measure_roofline_stream(stream, 2, 5, bbytes, [&]() {
            ES_CHECK(es_diff_conv2d_bf16(bx.cptr(), bw1.cptr(), bb.cptr(), bo.ptr(),
                                         1, c_in, bh, bw, c_out, 1, 1, 1, 1, 0, 0, reinterpret_cast<es_stream_t>(stream)));
        });
        const RooflineMetrics rm3 = measure_roofline_stream(stream, 2, 5, bbytes, [&]() {
            ES_CHECK(es_diff_conv2d_bf16(bx.cptr(), bw3.cptr(), bb.cptr(), bo.ptr(),
                                         1, c_in, bh, bw, c_out, 3, 3, 1, 1, 1, 1, reinterpret_cast<es_stream_t>(stream)));
        });
        const RooflineMetrics rm3_im = measure_roofline_stream(stream, 1, 3, bbytes, [&]() {
            ES_CHECK(es_diff_conv2d_bf16(bx.cptr(), bw3.cptr(), bb.cptr(), bo.ptr(),
                                         1, c_in, bh, bw, c_out, 3, 3, 1, 1, 0, 0, reinterpret_cast<es_stream_t>(stream)));
        });
        Err eb;
        report_roofline("conv2d_1x1_1024x1024_tc_bench", rm1.ms > 0.0, eb, 0.0, 0.0, rm1, "1x1_64ch_1024x1024");
        report_roofline("conv2d_3x3_1024x1024_tc_bench", rm3.ms > 0.0, eb, 0.0, 0.0, rm3, "3x3_s1p1_direct_tc");
        report_roofline("conv2d_3x3_1024x1024_im2col_bench", rm3_im.ms > 0.0, eb, 0.0, 0.0, rm3_im, "3x3_s1p0_im2col_lt");
    }

    // Exact 0-byte workspace-lifetime proof for ConvLtApi (16 MiB) + im2col (16 MiB)
    // per-(dev, stream) workspaces. Uses the process-local diffusion workspace
    // accounting oracle (es_diff_live_workspace_bytes / es_diff_live_lt_handle_count)
    // instead of device-global cudaMemGetInfo, which is perturbed by concurrent
    // processes (live inference service, weight-keeper, parallel CUDA proof tests).
    {
        GuardedBuf<__nv_bfloat16> lx(64 * 32 * 32), lw(64 * 64 * 9), lb(64), lo(64 * 30 * 30);
        cudaStream_t ls = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&ls, cudaStreamNonBlocking));
        const size_t total_before = es_diff_live_workspace_bytes(nullptr);
        const size_t ws_before = es_diff_live_workspace_bytes(reinterpret_cast<es_stream_t>(ls));
        const uint32_t handles_before = es_diff_live_lt_handle_count(reinterpret_cast<es_stream_t>(ls));
        ES_CHECK(es_diff_conv2d_bf16(lx.cptr(), lw.cptr(), lb.cptr(), lo.ptr(),
                                     1, 64, 32, 32, 64, 3, 3, 1, 1, 0, 0, reinterpret_cast<es_stream_t>(ls)));
        const size_t ws_during = es_diff_live_workspace_bytes(reinterpret_cast<es_stream_t>(ls));
        const uint32_t handles_during = es_diff_live_lt_handle_count(reinterpret_cast<es_stream_t>(ls));
        CUDA_CHECK(cudaStreamSynchronize(ls));
        es_cublas_release_stream(reinterpret_cast<es_stream_t>(ls));
        CUDA_CHECK(cudaStreamDestroy(ls));
        const size_t ws_after = es_diff_live_workspace_bytes(reinterpret_cast<es_stream_t>(ls));
        const uint32_t handles_after = es_diff_live_lt_handle_count(reinterpret_cast<es_stream_t>(ls));
        const size_t total_after = es_diff_live_workspace_bytes(nullptr);
        const bool leak_ok = ws_before == 0 && ws_during > 0 && ws_after == 0 &&
                             handles_before == 0 && handles_during > 0 && handles_after == 0 &&
                             total_after == total_before;
        Err el;
        el.max_abs = leak_ok ? 0.0 : 1.0;
        char lnote[192];
        std::snprintf(lnote, sizeof(lnote),
                      "ws_before=%zu ws_during=%zu ws_after=%zu handles=%u->%u->%u total_delta=%lld",
                      ws_before, ws_during, ws_after,
                      static_cast<unsigned>(handles_before), static_cast<unsigned>(handles_during),
                      static_cast<unsigned>(handles_after),
                      static_cast<long long>(static_cast<int64_t>(total_after) - static_cast<int64_t>(total_before)));
        report("conv2d_stream_ws_zero_leak", leak_ok, el, 0.0, 0.0, lnote);
    }

    es_cublas_release_stream(reinterpret_cast<es_stream_t>(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return print_suite_summary("diffusion_conv_vae");
}
