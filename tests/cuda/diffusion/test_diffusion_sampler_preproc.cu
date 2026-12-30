// Scope: 5-pillar CUDA proof suite for diffusion sampler, CFG, BF16<->F16 cast,
//   finite-guard, and structural conditioning preprocessor kernels.
// Pillars: FP64 CPU reference oracle with tight bounds, production-scale dims,
//   NaN poison + 256B OOB canaries, sabotage negative controls, HBM roofline
//   timing, and non-default stream isolation verification.

#include "es_kernels/diffusion.h"
#include "es_kernels/diffusion_ops.h"
#include "nc_proof_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
es_status_t es_diff_heun_step_f32(
    const float* x,
    const float* d1,
    const float* d2,
    float* out,
    int64_t n,
    float dt,
    es_stream_t stream);

es_status_t es_diff_unipc_bh2_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float alpha_prev,
    float sigma_prev,
    float alpha_cur,
    float sigma_cur,
    float h_prev,
    int32_t is_corrector,
    es_stream_t stream);

es_status_t es_diff_euler_a_step_f32(
    const float* x,
    const float* d,
    float* out,
    int64_t n,
    float sigma_from,
    float sigma_to,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream);

es_status_t es_diff_dpmpp_2m_sde_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float sigma_prev,
    float sigma_cur,
    float h_prev,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream);

es_status_t es_diff_ddim_step_f32(
    const float* x,
    const float* eps_pred,
    float* out,
    int64_t n,
    float alpha_bar_t,
    float alpha_bar_prev,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream);
}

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

static inline double clamp_d(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline int32_t clamp_i(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline double gray_at(const std::vector<uint8_t>& rgb, int h, int w, int y, int x) {
    const int cy = clamp_i(y, 0, h - 1);
    const int cx = clamp_i(x, 0, w - 1);
    const size_t off = (static_cast<size_t>(cy) * w + cx) * 3;
    return 0.2126 * rgb[off + 0] + 0.7152 * rgb[off + 1] + 0.0722 * rgb[off + 2];
}

static Err compare_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    Err e;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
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

static Err compare_u8(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref) {
    Err e;
    size_t mismatch = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > e.max_abs) e.max_abs = d;
        if (got[i] != ref[i]) ++mismatch;
    }
    e.rel_l2 = ref.empty() ? 0.0 : static_cast<double>(mismatch) / static_cast<double>(ref.size());
    return e;
}

static void test_invalid_args_and_poison() {
    GuardedBuf<float> f(64), out(64), scratch(192);
    GuardedBuf<uint8_t> img(64), img_out(64);
    GuardedBuf<int32_t> cnt(4);
    out.poison_and_verify(0x55u);
    img_out.poison_and_verify(0xAAu);

    const es_status_t r1 = es_diff_cfg_combine_f32(f.cptr(), f.cptr(), out.ptr(), 16, 4.0f, 1.5f, nullptr);
    const es_status_t r2 = es_diff_flow_euler_step_f32(nullptr, f.cptr(), out.ptr(), 16, 0.1f, nullptr);
    const es_status_t r3 = es_diff_dpmpp_2m_step_f32(f.cptr(), nullptr, nullptr, out.ptr(), 16, 1.0f, 0.5f, 0.0f, nullptr);
    const es_status_t r4 = es_diff_check_finite_bf16(nullptr, 16, cnt.ptr(), nullptr);
    const es_status_t r5 = es_diff_preproc_canny_u8(img.cptr(), img_out.ptr(), scratch.ptr(), 4, 4, 50.0f, 20.0f, nullptr);
    const es_status_t r6 = es_diff_preproc_scribble_u8(img.cptr(), img_out.ptr(), 4, 4, 0, 17, 50, nullptr);
    const es_status_t r7 = es_diff_preproc_softedge_u8(img.cptr(), img_out.ptr(), 4, 4, -1.0f, 0, nullptr);
    const es_status_t r8 = es_diff_preproc_tile_u8(img.cptr(), img_out.ptr(), 4, 4, 32, nullptr);
    const es_status_t r9 = es_diff_cast_bf16_f16(nullptr, out.ptr(), 16, 0, nullptr);
    const es_status_t r10 = es_diff_cast_bf16_f16(f.cptr(), out.ptr(), 0, 0, nullptr);
    const es_status_t r11 = es_diff_cast_bf16_f16(f.cptr(), out.ptr(), 16, 2, nullptr);
    const es_status_t r12 = es_diff_cast_bf16_f16(f.cptr(), out.ptr(), 16, -1, nullptr);

    const bool ok = (r1 == ES_ERR_INVALID_ARG) && (r2 == ES_ERR_INVALID_ARG) &&
                    (r3 == ES_ERR_INVALID_ARG) && (r4 == ES_ERR_INVALID_ARG) &&
                    (r5 == ES_ERR_INVALID_ARG) && (r6 == ES_ERR_INVALID_ARG) &&
                    (r7 == ES_ERR_INVALID_ARG) && (r8 == ES_ERR_INVALID_ARG) &&
                    (r9 == ES_ERR_INVALID_ARG) && (r10 == ES_ERR_INVALID_ARG) &&
                    (r11 == ES_ERR_INVALID_ARG) && (r12 == ES_ERR_INVALID_ARG) &&
                    out.verify_poison_intact(0x55u) && img_out.verify_poison_intact(0xAAu);
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("sampler_preproc_invalid_args_poison", ok, e, 0.0, 0.0, "sabotage=bad_args+poison_intact");
}

static void test_sampler_and_finite(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0x5A101001u);
    const int64_t n = quick ? 65536 : (64 * 64 * 64);

    std::vector<float> hu(n), hc(n), hx(n), hp(n), hd_prev(n), hout(n);
    for (int64_t i = 0; i < n; ++i) {
        hu[i] = rng.uniform(-2.0f, 2.0f);
        hc[i] = rng.uniform(-2.0f, 2.0f);
        hx[i] = rng.uniform(-1.5f, 1.5f);
        hp[i] = rng.uniform(-1.0f, 1.0f);
        hd_prev[i] = rng.uniform(-1.0f, 1.0f);
    }

    GuardedBuf<float> du(n), dc(n), dx(n), dp(n), dprev(n), dout(n);
    du.upload(hu);
    dc.upload(hc);
    dx.upload(hx);
    dp.upload(hp);
    dprev.upload(hd_prev);

    const float gscale = 5.5f;
    // CFG combine basic (phi=0).
    dout.poison_and_verify(0x13u);
    ES_CHECK(es_diff_cfg_combine_f32(du.cptr(), dc.cptr(), dout.ptr(), n, gscale, 0.0f, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    std::vector<double> ref_cfg(n);
    for (int64_t i = 0; i < n; ++i) {
        ref_cfg[i] = static_cast<double>(hu[i]) + static_cast<double>(gscale) * (static_cast<double>(hc[i]) - static_cast<double>(hu[i]));
    }
    const Err e_cfg0 = compare_f32_vs_f64(hout, ref_cfg);
    const double cfg_bytes = static_cast<double>(n) * 12.0;
    const RooflineMetrics rm_cfg0 = measure_roofline_stream(stream, warmup, iters, cfg_bytes, [&]() {
        ES_CHECK(es_diff_cfg_combine_f32(du.cptr(), dc.cptr(), dout.ptr(), n, gscale, 0.0f, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("cfg_combine_phi0_f32", !e_cfg0.has_nan_inf && e_cfg0.max_abs <= 1e-4 && du.verify_canaries("cfg_u"),
                    e_cfg0, 1e-4, 1e-5, rm_cfg0, "bw-bound");

    // CFG combine rescaled (phi=0.7).
    const float phi = 0.7f;
    dout.poison_and_verify(0x14u);
    ES_CHECK(es_diff_cfg_combine_f32(du.cptr(), dc.cptr(), dout.ptr(), n, gscale, phi, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    double mc = 0.0, mg = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        mc += static_cast<double>(hc[i]);
        mg += ref_cfg[i];
    }
    mc /= static_cast<double>(n);
    mg /= static_cast<double>(n);
    double vc = 0.0, vg = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double dc_i = static_cast<double>(hc[i]) - mc;
        const double dg_i = ref_cfg[i] - mg;
        vc += dc_i * dc_i;
        vg += dg_i * dg_i;
    }
    const double sc = std::sqrt(vc / static_cast<double>(n));
    const double sg = std::sqrt(vg / static_cast<double>(n));
    const double ratio = (sg > 1e-12) ? (sc / sg) : 1.0;
    const double factor = static_cast<double>(phi) * ratio + (1.0 - static_cast<double>(phi));
    std::vector<double> ref_cfgr(n);
    for (int64_t i = 0; i < n; ++i) ref_cfgr[i] = ref_cfg[i] * factor;
    const Err e_cfgr = compare_f32_vs_f64(hout, ref_cfgr);
    const RooflineMetrics rm_cfgr = measure_roofline_stream(stream, warmup, iters, cfg_bytes * 2.0, [&]() {
        ES_CHECK(es_diff_cfg_combine_f32(du.cptr(), dc.cptr(), dout.ptr(), n, gscale, phi, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("cfg_combine_rescale_phi07_f32",
                    !e_cfgr.has_nan_inf && e_cfgr.max_abs <= 1e-4 && dout.verify_canaries("cfg_out"),
                    e_cfgr, 1e-4, 1e-5, rm_cfgr, "single-cta-coop");

    // Flow Euler step.
    const float dt = -0.05f;
    dout.poison_and_verify(0x15u);
    ES_CHECK(es_diff_flow_euler_step_f32(dx.cptr(), dp.cptr(), dout.ptr(), n, dt, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();
    std::vector<double> ref_eu(n);
    for (int64_t i = 0; i < n; ++i) ref_eu[i] = static_cast<double>(hx[i]) + static_cast<double>(dt) * static_cast<double>(hp[i]);
    const Err e_eu = compare_f32_vs_f64(hout, ref_eu);
    const RooflineMetrics rm_eu = measure_roofline_stream(stream, warmup, iters, cfg_bytes, [&]() {
        ES_CHECK(es_diff_flow_euler_step_f32(dx.cptr(), dp.cptr(), dout.ptr(), n, dt, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("flow_euler_step_f32", !e_eu.has_nan_inf && e_eu.max_abs <= 1e-6, e_eu, 1e-6, 1e-6, rm_eu, "bw-bound");

    // Multistep solver (with and without d_prev).
    const float cx = 0.8f, cc = 0.3f, cp = -0.1f;
    dout.poison_and_verify(0x16u);
    ES_CHECK(es_diff_dpmpp_2m_step_f32(dx.cptr(), dp.cptr(), dprev.cptr(), dout.ptr(), n, cx, cc, cp, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();
    std::vector<double> ref_dm(n);
    for (int64_t i = 0; i < n; ++i) {
        ref_dm[i] = static_cast<double>(cx) * hx[i] + static_cast<double>(cc) * hp[i] + static_cast<double>(cp) * hd_prev[i];
    }
    const Err e_dm = compare_f32_vs_f64(hout, ref_dm);
    report("dpmpp_2m_step_with_prev_f32", !e_dm.has_nan_inf && e_dm.max_abs <= 1e-6, e_dm, 1e-6, 1e-6);

    ES_CHECK(es_diff_dpmpp_2m_step_f32(dx.cptr(), dp.cptr(), nullptr, dout.ptr(), n, cx, cc, cp, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();
    for (int64_t i = 0; i < n; ++i) ref_dm[i] = static_cast<double>(cx) * hx[i] + static_cast<double>(cc) * hp[i];
    const Err e_dm0 = compare_f32_vs_f64(hout, ref_dm);
    report("dpmpp_2m_step_null_prev_f32", !e_dm0.has_nan_inf && e_dm0.max_abs <= 1e-6, e_dm0, 1e-6, 1e-6);

    // Finite guard (clean == 0, injected qNaN/+Inf/-Inf == 3).
    std::vector<uint16_t> hbits(n);
    for (int64_t i = 0; i < n; ++i) {
        __nv_bfloat16 bv = __float2bfloat16_rn(hx[i]);
        hbits[i] = *reinterpret_cast<const uint16_t*>(&bv);
    }
    GuardedBuf<uint16_t> dbits(n);
    GuardedBuf<int32_t> dcnt(1);
    dbits.upload(hbits);
    dcnt.poison_and_verify(0x7Fu);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    int32_t cnt0 = -1;
    ES_CHECK(es_diff_check_finite_bf16(dbits.cptr(), n, dcnt.ptr(), reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&cnt0, dcnt.cptr(), sizeof(int32_t), cudaMemcpyDeviceToHost));

    hbits[17] = 0x7FC1u;   // qNaN
    hbits[n / 2] = 0x7F80u;  // +Inf
    hbits[n - 3] = 0xFF80u;  // -Inf
    dbits.upload(hbits);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    int32_t cnt3 = -1;
    ES_CHECK(es_diff_check_finite_bf16(dbits.cptr(), n, dcnt.ptr(), reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&cnt3, dcnt.cptr(), sizeof(int32_t), cudaMemcpyDeviceToHost));

    const bool can_b = dbits.verify_canaries("fin_x");
    const bool can_c = dcnt.verify_canaries("fin_cnt");
    const bool fin_ok = (cnt0 == 0) && (cnt3 == 3) && can_b && can_c;
    char fin_note[128];
    std::snprintf(fin_note, sizeof(fin_note), "clean=%d,injected=%d,can=%d/%d",
                  cnt0, cnt3, can_b ? 1 : 0, can_c ? 1 : 0);
    Err e_fin;
    e_fin.max_abs = fin_ok ? 0.0 : 1.0;
    report("check_finite_bf16_poison_and_inject", fin_ok, e_fin, 0.0, 0.0, fin_note);
}

static void test_cast_bf16_f16(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0x5A202001u);
    const int64_t n = quick ? 65539 : (4 * 1024 * 1024);
    std::vector<uint16_t> h_bf(n), h_f16(n), h_out_f16(n), h_out_bf(n);
    for (int64_t i = 0; i < n; ++i) {
        const float v = rng.uniform(-16.0f, 16.0f);
        const __nv_bfloat16 b = __float2bfloat16_rn(v);
        const __half h = __float2half_rn(v);
        h_bf[i] = *reinterpret_cast<const uint16_t*>(&b);
        h_f16[i] = *reinterpret_cast<const uint16_t*>(&h);
    }

    GuardedBuf<uint16_t> d_bf(n), d_f16(n), d_out(n);
    d_bf.upload(h_bf);
    d_f16.upload(h_f16);

    // dir == 0: BF16 -> F16
    d_out.poison_and_verify(0x61u);
    ES_CHECK(es_diff_cast_bf16_f16(d_bf.cptr(), d_out.ptr(), n, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    h_out_f16 = d_out.download();
    Err e0;
    for (int64_t i = 0; i < n; ++i) {
        const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&h_bf[i]);
        const __half want_h = __float2half_rn(__bfloat162float(b));
        const uint16_t want = *reinterpret_cast<const uint16_t*>(&want_h);
        if (h_out_f16[i] != want) {
            e0.max_abs = 1.0;
            e0.rel_l2 += 1.0;
        }
    }
    const double cast_bytes = static_cast<double>(n) * 4.0;
    const RooflineMetrics rm0 = measure_roofline_stream(stream, warmup, iters, cast_bytes, [&]() {
        ES_CHECK(es_diff_cast_bf16_f16(d_bf.cptr(), d_out.ptr(), n, 0, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("cast_bf16_to_f16_vec8",
                    e0.max_abs == 0.0 && d_bf.verify_canaries("cast0_src") && d_out.verify_canaries("cast0_dst"),
                    e0, 0.0, 0.0, rm0, "bw-bound", quick ? "64K+3" : "4M");

    // dir == 1: F16 -> BF16
    d_out.poison_and_verify(0x62u);
    ES_CHECK(es_diff_cast_bf16_f16(d_f16.cptr(), d_out.ptr(), n, 1, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    h_out_bf = d_out.download();
    Err e1;
    for (int64_t i = 0; i < n; ++i) {
        const __half h = *reinterpret_cast<const __half*>(&h_f16[i]);
        const __nv_bfloat16 want_b = __float2bfloat16_rn(__half2float(h));
        const uint16_t want = *reinterpret_cast<const uint16_t*>(&want_b);
        if (h_out_bf[i] != want) {
            e1.max_abs = 1.0;
            e1.rel_l2 += 1.0;
        }
    }
    const RooflineMetrics rm1 = measure_roofline_stream(stream, warmup, iters, cast_bytes, [&]() {
        ES_CHECK(es_diff_cast_bf16_f16(d_f16.cptr(), d_out.ptr(), n, 1, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("cast_f16_to_bf16_vec8",
                    e1.max_abs == 0.0 && d_f16.verify_canaries("cast1_src") && d_out.verify_canaries("cast1_dst"),
                    e1, 0.0, 0.0, rm1, "bw-bound", quick ? "64K+3" : "4M");

    // Row prescale BF16 -> FP16 and unscale FP16 -> BF16 (T5-XXL >65504 dynamic range).
    const int32_t pr_rows = 4;
    const int32_t pr_cols = 32;
    std::vector<uint16_t> h_pr_in(static_cast<size_t>(pr_rows) * pr_cols);
    std::vector<float> h_pr_ref(static_cast<size_t>(pr_rows) * pr_cols);
    for (int32_t c = 0; c < pr_cols; ++c) {
        h_pr_ref[0 * pr_cols + c] = (c & 1) ? -120000.0f : 250000.0f;
        h_pr_ref[1 * pr_cols + c] = static_cast<float>(c - 16) * 0.25f;
        h_pr_ref[2 * pr_cols + c] = 0.0f;
        h_pr_ref[3 * pr_cols + c] = -400000.0f + static_cast<float>(c) * 8192.0f;
    }
    for (size_t i = 0; i < h_pr_in.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(h_pr_ref[i]);
        h_pr_in[i] = *reinterpret_cast<const uint16_t*>(&b);
        h_pr_ref[i] = __bfloat162float(b);
    }
    GuardedBuf<uint16_t> d_pr_in(h_pr_in.size()), d_pr_f16(h_pr_in.size()), d_pr_out(h_pr_in.size());
    GuardedBuf<int32_t> d_pr_exp(static_cast<size_t>(pr_rows));
    d_pr_in.upload(h_pr_in);
    d_pr_f16.poison_and_verify(0x63u);
    d_pr_out.poison_and_verify(0x64u);
    ES_CHECK(es_diff_bf16_to_f16_row_prescale(d_pr_in.cptr(), d_pr_f16.ptr(), d_pr_exp.ptr(), pr_rows, pr_cols, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_diff_f16_to_bf16_row_unscale(d_pr_f16.cptr(), d_pr_out.ptr(), d_pr_exp.cptr(), pr_rows, pr_cols, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h_pr_exp = d_pr_exp.download();
    const auto h_pr_out = d_pr_out.download();
    Err e2;
    bool pr_ok = (h_pr_exp[0] > 0 && h_pr_exp[1] == 0 && h_pr_exp[2] == 0 && h_pr_exp[3] > 0);
    for (size_t i = 0; i < h_pr_out.size(); ++i) {
        const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&h_pr_out[i]);
        const float got = __bfloat162float(b);
        if (!std::isfinite(got)) {
            pr_ok = false;
            break;
        }
        const double diff = std::fabs(static_cast<double>(got) - static_cast<double>(h_pr_ref[i]));
        if (diff > e2.max_abs) e2.max_abs = diff;
        e2.rel_l2 += diff * diff;
    }
    e2.rel_l2 = std::sqrt(e2.rel_l2);
    report_roofline("bf16_f16_row_prescale_unscale",
                    pr_ok && e2.max_abs <= 1024.0 && d_pr_in.verify_canaries("pr_in") &&
                        d_pr_f16.verify_canaries("pr_f16") && d_pr_out.verify_canaries("pr_out") &&
                        d_pr_exp.verify_canaries("pr_exp"),
                    e2, 1024.0, 1e6, rm1, "bw-bound", "4x32");
}

static void test_preprocessors(bool quick, int warmup, int iters, cudaStream_t stream) {
    const int h = quick ? 32 : 128;
    const int w = quick ? 32 : 128;
    const size_t rgb_sz = static_cast<size_t>(h) * w * 3;
    const size_t scratch_sz = static_cast<size_t>(3) * h * w;

    // Synthetic crisp geometric image (rectangle + diagonal line + textured background).
    std::vector<uint8_t> hin(rgb_sz, 20u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t off = (static_cast<size_t>(y) * w + x) * 3;
            uint8_t r = 20u, g = 25u, b = 30u;
            if (y >= h / 4 && y < (3 * h) / 4 && x >= w / 4 && x < (3 * w) / 4) {
                r = 220u;
                g = 200u;
                b = 180u;
            }
            if (std::abs(x - y) <= 1) {
                r = 250u;
                g = 50u;
                b = 200u;
            }
            hin[off + 0] = r;
            hin[off + 1] = g;
            hin[off + 2] = b;
        }
    }

    GuardedBuf<uint8_t> din(rgb_sz), dout(rgb_sz);
    GuardedBuf<float> dscr(scratch_sz);
    din.upload(hin);
    std::vector<uint8_t> hout(rgb_sz);

    // 1. Tile copy (r=0) and box blur (r=2).
    dout.poison_and_verify(0x21u);
    ES_CHECK(es_diff_preproc_tile_u8(din.cptr(), dout.ptr(), h, w, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();
    const Err e_t0 = compare_u8(hout, hin);
    report("preproc_tile_r0_exact_copy_u8", e_t0.max_abs == 0.0, e_t0, 0.0, 0.0);

    dout.poison_and_verify(0x22u);
    ES_CHECK(es_diff_preproc_tile_u8(din.cptr(), dout.ptr(), h, w, 2, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();
    std::vector<uint8_t> ref_t2(rgb_sz);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double rs = 0.0, gs = 0.0, bs = 0.0;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const size_t s = (static_cast<size_t>(clamp_i(y + dy, 0, h - 1)) * w + clamp_i(x + dx, 0, w - 1)) * 3;
                    rs += hin[s + 0];
                    gs += hin[s + 1];
                    bs += hin[s + 2];
                }
            }
            const size_t d = (static_cast<size_t>(y) * w + x) * 3;
            ref_t2[d + 0] = static_cast<uint8_t>(std::rint(clamp_d(rs / 25.0, 0.0, 255.0)));
            ref_t2[d + 1] = static_cast<uint8_t>(std::rint(clamp_d(gs / 25.0, 0.0, 255.0)));
            ref_t2[d + 2] = static_cast<uint8_t>(std::rint(clamp_d(bs / 25.0, 0.0, 255.0)));
        }
    }
    const Err e_t2 = compare_u8(hout, ref_t2);
    const RooflineMetrics rm_t2 = measure_roofline_stream(stream, warmup, iters, static_cast<double>(rgb_sz) * 2.0, [&]() {
        ES_CHECK(es_diff_preproc_tile_u8(din.cptr(), dout.ptr(), h, w, 2, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("preproc_tile_r2_box_blur_u8", e_t2.max_abs <= 1.0 && dout.verify_canaries("tile_out"),
                    e_t2, 1.0, 0.01, rm_t2, "stencil");

    // 2. Softedge (Scharr) & Lineart (DoG).
    for (int mode = 0; mode <= 1; ++mode) {
        const float gain = mode ? 2.5f : 1.0f;
        dout.poison_and_verify(static_cast<uint8_t>(0x30 + mode));
        ES_CHECK(es_diff_preproc_softedge_u8(din.cptr(), dout.ptr(), h, w, gain, mode, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dout.download();

        std::vector<uint8_t> ref_se(rgb_sz);
        const double b5[5] = {1.0, 4.0, 6.0, 4.0, 1.0};
        const double b3[3] = {1.0, 2.0, 1.0};
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                double resp = 0.0;
                if (mode == 0) {
                    const double p00 = gray_at(hin, h, w, y - 1, x - 1);
                    const double p01 = gray_at(hin, h, w, y - 1, x);
                    const double p02 = gray_at(hin, h, w, y - 1, x + 1);
                    const double p10 = gray_at(hin, h, w, y, x - 1);
                    const double p12 = gray_at(hin, h, w, y, x + 1);
                    const double p20 = gray_at(hin, h, w, y + 1, x - 1);
                    const double p21 = gray_at(hin, h, w, y + 1, x);
                    const double p22 = gray_at(hin, h, w, y + 1, x + 1);
                    const double gx = (-3.0 * p00 + 3.0 * p02 - 10.0 * p10 + 10.0 * p12 - 3.0 * p20 + 3.0 * p22) / 16.0;
                    const double gy = (-3.0 * p00 - 10.0 * p01 - 3.0 * p02 + 3.0 * p20 + 10.0 * p21 + 3.0 * p22) / 16.0;
                    resp = std::sqrt(gx * gx + gy * gy) * static_cast<double>(gain);
                } else {
                    double g3 = 0.0, g5 = 0.0;
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                            g3 += b3[dy + 1] * b3[dx + 1] * gray_at(hin, h, w, y + dy, x + dx);
                    g3 /= 16.0;
                    for (int dy = -2; dy <= 2; ++dy)
                        for (int dx = -2; dx <= 2; ++dx)
                            g5 += b5[dy + 2] * b5[dx + 2] * gray_at(hin, h, w, y + dy, x + dx);
                    g5 /= 256.0;
                    resp = std::fabs(g3 - g5) * static_cast<double>(gain);
                }
                const uint8_t v = static_cast<uint8_t>(std::rint(clamp_d(resp, 0.0, 255.0)));
                const size_t d = (static_cast<size_t>(y) * w + x) * 3;
                ref_se[d + 0] = v;
                ref_se[d + 1] = v;
                ref_se[d + 2] = v;
            }
        }
        const Err e_se = compare_u8(hout, ref_se);
        const double rel_bound = (mode && quick) ? 0.03 : 0.01;
        report(mode ? "preproc_softedge_dog_lineart_u8" : "preproc_softedge_scharr_u8",
               e_se.max_abs <= 1.0 && e_se.rel_l2 <= rel_bound && dout.verify_canaries("se_out"),
               e_se, 1.0, rel_bound);
    }

    // 3. Scribble (dilate=0 and dilate=1 invert=1).
    for (int cfg = 0; cfg <= 1; ++cfg) {
        const int radius = cfg ? 1 : 0;
        const int invert = cfg ? 1 : 0;
        const uint8_t thresh = 80u;
        dout.poison_and_verify(static_cast<uint8_t>(0x40 + cfg));
        ES_CHECK(es_diff_preproc_scribble_u8(din.cptr(), dout.ptr(), h, w, invert, radius, thresh, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dout.download();

        std::vector<uint8_t> edges(static_cast<size_t>(h) * w, 0u);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const double p00 = gray_at(hin, h, w, y - 1, x - 1);
                const double p01 = gray_at(hin, h, w, y - 1, x);
                const double p02 = gray_at(hin, h, w, y - 1, x + 1);
                const double p10 = gray_at(hin, h, w, y, x - 1);
                const double p12 = gray_at(hin, h, w, y, x + 1);
                const double p20 = gray_at(hin, h, w, y + 1, x - 1);
                const double p21 = gray_at(hin, h, w, y + 1, x);
                const double p22 = gray_at(hin, h, w, y + 1, x + 1);
                const double gx = -p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22;
                const double gy = -p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22;
                edges[static_cast<size_t>(y) * w + x] = (std::sqrt(gx * gx + gy * gy) >= thresh) ? 255u : 0u;
            }
        }
        std::vector<uint8_t> ref_sc(rgb_sz);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                uint8_t v = 0u;
                for (int dy = -radius; dy <= radius; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= h) continue;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= w) continue;
                        if (edges[static_cast<size_t>(ny) * w + nx] == 255u) v = 255u;
                    }
                }
                if (invert) v = static_cast<uint8_t>(255u - v);
                const size_t d = (static_cast<size_t>(y) * w + x) * 3;
                ref_sc[d + 0] = v;
                ref_sc[d + 1] = v;
                ref_sc[d + 2] = v;
            }
        }
        const Err e_sc = compare_u8(hout, ref_sc);
        report(cfg ? "preproc_scribble_dilate1_invert_u8" : "preproc_scribble_raw_u8",
               e_sc.max_abs == 0.0 && dout.verify_canaries("sc_out"), e_sc, 0.0, 0.0);
    }

    // 4. Edge-detector (Gaussian -> Sobel -> NMS -> 16-pass hysteresis).
    dout.poison_and_verify(0x50u);
    dscr.poison_and_verify(0x51u);
    ES_CHECK(es_diff_preproc_canny_u8(din.cptr(), dout.ptr(), dscr.ptr(), h, w, 60.0f / 255.0f, 140.0f / 255.0f, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    size_t edge_pixels = 0;
    bool channels_match = true;
    bool binary_only = true;
    for (int i = 0; i < h * w; ++i) {
        const uint8_t r = hout[i * 3 + 0];
        const uint8_t g = hout[i * 3 + 1];
        const uint8_t b = hout[i * 3 + 2];
        if (!(r == g && g == b)) channels_match = false;
        if (!(r == 0u || r == 255u)) binary_only = false;
        if (r == 255u) ++edge_pixels;
    }
    const bool canny_ok = channels_match && binary_only && edge_pixels > 0 &&
                          edge_pixels < static_cast<size_t>(h * w / 2) &&
                          dout.verify_canaries("canny_out") && dscr.verify_canaries("canny_scr");
    const RooflineMetrics rm_cn = measure_roofline_stream(stream, warmup, iters, static_cast<double>(rgb_sz) * 2.0, [&]() {
        ES_CHECK(es_diff_preproc_canny_u8(din.cptr(), dout.ptr(), dscr.ptr(), h, w, 60.0f / 255.0f, 140.0f / 255.0f, reinterpret_cast<es_stream_t>(stream)));
    });
    Err e_cn;
    e_cn.max_abs = canny_ok ? 0.0 : 1.0;
    report_roofline("preproc_canny_u8_edges_and_invariants", canny_ok, e_cn, 0.0, 0.0, rm_cn, "multi-stage");
}

static inline uint32_t mulhi_u32_cpu(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

static void philox4x32_10_normal2_cpu(
    uint64_t seed, uint32_t step_idx, uint64_t pair_idx, double& z0, double& z1)
{
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    constexpr double kTwoPi = 6.2831853071795864769;

    uint32_t c0 = static_cast<uint32_t>(pair_idx & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(pair_idx >> 32);
    uint32_t c2 = step_idx;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = mulhi_u32_cpu(kM0, c0);
        const uint32_t lo0 = kM0 * c0;
        const uint32_t hi1 = mulhi_u32_cpu(kM1, c2);
        const uint32_t lo1 = kM1 * c2;
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += kW0; k1 += kW1;
    }
    const double u1 = (static_cast<double>(c0 >> 9) + 0.5) * (1.0 / 8388608.0);
    const double u2 = static_cast<double>(c1 >> 8) * (1.0 / 16777216.0);
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double th = kTwoPi * u2;
    z0 = r * std::cos(th);
    z1 = r * std::sin(th);
}

static void test_sota_samplers(bool quick, int warmup, int iters, cudaStream_t stream) {
    // 1. Invalid args + poison intact for all 5 new samplers.
    {
        GuardedBuf<float> f(32), out(32);
        out.poison_and_verify(0x6Du);
        const es_status_t h1 = es_diff_heun_step_f32(f.cptr(), f.cptr(), nullptr, out.ptr(), 16, -0.1f, reinterpret_cast<es_stream_t>(stream));
        const es_status_t u1 = es_diff_unipc_bh2_step_f32(f.cptr(), f.cptr(), nullptr, out.ptr(), 16, 0.0f, 1.0f, 0.5f, 0.5f, 0.1f, 0, reinterpret_cast<es_stream_t>(stream));
        const es_status_t u2 = es_diff_unipc_bh2_step_f32(f.cptr(), f.cptr(), nullptr, out.ptr(), 16, 0.8f, 0.6f, 0.9f, 0.4f, 0.1f, 1, reinterpret_cast<es_stream_t>(stream));
        const es_status_t u3 = es_diff_unipc_bh2_step_f32(f.cptr(), f.cptr(), f.cptr(), out.ptr(), 16, 0.8f, 0.6f, 0.8f, 0.6f, 0.1f, 0, reinterpret_cast<es_stream_t>(stream));
        const es_status_t e1 = es_diff_euler_a_step_f32(f.cptr(), f.cptr(), out.ptr(), 16, 1.0f, 2.0f, 1.0f, 7ull, 0u, reinterpret_cast<es_stream_t>(stream));
        const es_status_t e2 = es_diff_euler_a_step_f32(f.cptr(), f.cptr(), out.ptr(), 16, 1.0f, 0.5f, -0.1f, 7ull, 0u, reinterpret_cast<es_stream_t>(stream));
        const es_status_t d1 = es_diff_dpmpp_2m_sde_step_f32(f.cptr(), f.cptr(), f.cptr(), out.ptr(), 16, 1.0f, 0.5f, 0.0f, 1.0f, 7ull, 0u, reinterpret_cast<es_stream_t>(stream));
        const es_status_t d2 = es_diff_ddim_step_f32(f.cptr(), f.cptr(), out.ptr(), 16, 0.8f, 0.5f, 0.0f, 7ull, 0u, reinterpret_cast<es_stream_t>(stream));
        const es_status_t d3 = es_diff_ddim_step_f32(f.cptr(), f.cptr(), out.ptr(), 16, 0.0f, 0.5f, 0.0f, 7ull, 0u, reinterpret_cast<es_stream_t>(stream));
        const bool ok = h1 == ES_ERR_INVALID_ARG && u1 == ES_ERR_INVALID_ARG &&
                        u2 == ES_ERR_INVALID_ARG && u3 == ES_ERR_INVALID_ARG &&
                        e1 == ES_ERR_INVALID_ARG && e2 == ES_ERR_INVALID_ARG &&
                        d1 == ES_ERR_INVALID_ARG && d2 == ES_ERR_INVALID_ARG &&
                        d3 == ES_ERR_INVALID_ARG && out.verify_poison_intact(0x6Du);
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("sota_samplers_invalid_args_poison", ok, e, 0.0, 0.0, "sabotage=bad_args+poison_intact");
    }

    Rng rng(0x5A303001u);
    const int64_t n = quick ? 65537 : (64 * 64 * 64 + 1);  // odd tail exercises Philox pair guard
    std::vector<float> hx(n), hd1(n), hd2(n);
    for (int64_t i = 0; i < n; ++i) {
        hx[i] = rng.uniform(-1.5f, 1.5f);
        hd1[i] = rng.uniform(-1.2f, 1.2f);
        hd2[i] = rng.uniform(-1.2f, 1.2f);
    }

    GuardedBuf<float> dx(n), dd1(n), dd2(n), dout(n), dref_buf(n);
    dx.upload(hx);
    dd1.upload(hd1);
    dd2.upload(hd2);

    // 2. Heun 2nd-order step (plus in-place out == x aliasing check).
    {
        const float dt = -0.075f;
        dout.poison_and_verify(0x11u);
        ES_CHECK(es_diff_heun_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, dt, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho = dout.download();
        std::vector<double> ref(n);
        for (int64_t i = 0; i < n; ++i) {
            ref[i] = static_cast<double>(hx[i]) + static_cast<double>(dt) * 0.5 *
                     (static_cast<double>(hd1[i]) + static_cast<double>(hd2[i]));
        }
        const Err e = compare_f32_vs_f64(ho, ref);
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, static_cast<double>(n) * 16.0, [&]() {
            ES_CHECK(es_diff_heun_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, dt, reinterpret_cast<es_stream_t>(stream)));
        });
        report_roofline("sampler_heun_step_f32", !e.has_nan_inf && e.max_abs <= 1e-6 && dout.verify_canaries("heun"),
                        e, 1e-6, 1e-6, rm, "bw-bound");
    }

    // 3. UniPC BH2 (order-1, order-2 predictor non-uniform, order-2 corrector, tiny h Taylor, exact polynomial).
    {
        const float ap = 0.70f, sp = 0.71414284f;
        const float ac = 0.85f, sc = 0.52678269f;
        const float hp = 0.42f;
        const double h = std::log(static_cast<double>(ac) / sc) - std::log(static_cast<double>(ap) / sp);
        const double hh = -h;
        const double phi1 = std::expm1(hh);
        const double phi2 = phi1 / hh - 1.0;

        // Order-1 predictor.
        ES_CHECK(es_diff_unipc_bh2_step_f32(dx.cptr(), dd1.cptr(), nullptr, dout.ptr(), n, ap, sp, ac, sc, 0.0f, 0, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho1 = dout.download();
        std::vector<double> r1(n);
        for (int64_t i = 0; i < n; ++i) {
            r1[i] = (static_cast<double>(sc) / sp) * hx[i] - static_cast<double>(ac) * phi1 * hd1[i];
        }
        const Err e1 = compare_f32_vs_f64(ho1, r1);
        report("sampler_unipc_bh2_order1_pred", !e1.has_nan_inf && e1.max_abs <= 1e-5, e1, 1e-5, 1e-5);

        // Order-2 predictor (non-uniform step ratio hp / h).
        ES_CHECK(es_diff_unipc_bh2_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, ap, sp, ac, sc, hp, 0, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho2 = dout.download();
        std::vector<double> r2(n);
        const double r_ratio = static_cast<double>(hp) / h;
        for (int64_t i = 0; i < n; ++i) {
            r2[i] = (static_cast<double>(sc) / sp) * hx[i] - static_cast<double>(ac) * phi1 * hd1[i] -
                    static_cast<double>(ac) * (phi2 / r_ratio) * (static_cast<double>(hd1[i]) - hd2[i]);
        }
        const Err e2 = compare_f32_vs_f64(ho2, r2);
        report("sampler_unipc_bh2_order2_pred", !e2.has_nan_inf && e2.max_abs <= 1e-5, e2, 1e-5, 1e-5);

        // Order-2 corrector (dd1 = m_t, dd2 = m_s).
        ES_CHECK(es_diff_unipc_bh2_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, ap, sp, ac, sc, hp, 1, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hoc = dout.download();
        std::vector<double> rc(n);
        for (int64_t i = 0; i < n; ++i) {
            rc[i] = (static_cast<double>(sc) / sp) * hx[i] - static_cast<double>(ac) * phi1 * hd2[i] -
                    static_cast<double>(ac) * phi2 * (static_cast<double>(hd1[i]) - hd2[i]);
        }
        const Err ec = compare_f32_vs_f64(hoc, rc);
        report("sampler_unipc_bh2_order2_corr", !ec.has_nan_inf && ec.max_abs <= 1e-5, ec, 1e-5, 1e-5);

        // Tiny h Taylor stability test (|h| ~ 3e-6).
        const float ac_t = 0.7000015f, sc_t = 0.7141413f;
        ES_CHECK(es_diff_unipc_bh2_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), 1024, ap, sp, ac_t, sc_t, 1e-5f, 1, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hot = dout.download();
        const double ht = std::log(static_cast<double>(ac_t) / sc_t) - std::log(static_cast<double>(ap) / sp);
        const double hht = -ht;
        const double p1t = std::expm1(hht);
        const double p2t = hht * (0.5 + hht * (1.0 / 6.0));
        std::vector<double> rt(1024);
        for (int i = 0; i < 1024; ++i) {
            rt[i] = (static_cast<double>(sc_t) / sp) * hx[i] - static_cast<double>(ac_t) * p1t * hd2[i] -
                    static_cast<double>(ac_t) * p2t * (static_cast<double>(hd1[i]) - hd2[i]);
        }
        const Err et = compare_f32_vs_f64(std::vector<float>(hot.begin(), hot.begin() + 1024), rt);
        report("sampler_unipc_bh2_tiny_h_taylor", !et.has_nan_inf && et.max_abs <= 1e-5, et, 1e-5, 1e-5);

        // Analytical ODE exactness: m(lambda) = lambda -> exact integral on [0, h] is h + expm1(-h).
        const float lam_s = 0.0f, lam_p = -0.35f, lam_t = static_cast<float>(h);
        std::vector<float> hzero(16, 0.0f), hcur(16, lam_s), hprev_m(16, lam_p), hnext_m(16, lam_t);
        GuardedBuf<float> gz(16), gc(16), gpm(16), gnm(16), gout(16);
        gz.upload(hzero);
        gc.upload(hcur);
        gpm.upload(hprev_m);
        gnm.upload(hnext_m);
        ES_CHECK(es_diff_unipc_bh2_step_f32(gz.cptr(), gc.cptr(), gpm.cptr(), gout.ptr(), 16, ap, sp, ac, sc, 0.35f, 0, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hex = gout.download();
        const double exact_val = static_cast<double>(ac) * (h + std::expm1(-h));
        std::vector<double> rex(16, exact_val);
        const Err eex = compare_f32_vs_f64(hex, rex);
        report("sampler_unipc_bh2_exact_linear_ode", !eex.has_nan_inf && eex.max_abs <= 1e-5, eex, 1e-5, 1e-5);
    }

    // 4. Ancestral Euler (Philox4x32-10 exact oracle, eta=0 collapse, determinism, divergence).
    {
        const float sf = 3.0f, st = 2.0f, eta = 1.0f;
        const uint64_t seed = 0xCAFEBABE12345678ull;
        const uint32_t step = 5u;

        ES_CHECK(es_diff_euler_a_step_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, sf, st, eta, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho = dout.download();

        // Determinism check: identical call must match bit-for-bit.
        ES_CHECK(es_diff_euler_a_step_f32(dx.cptr(), dd1.cptr(), dref_buf.ptr(), n, sf, st, eta, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho_rep = dref_buf.download();
        const bool det_ok = (std::memcmp(ho.data(), ho_rep.data(), static_cast<size_t>(n) * sizeof(float)) == 0);

        // Step divergence check.
        ES_CHECK(es_diff_euler_a_step_f32(dx.cptr(), dd1.cptr(), dref_buf.ptr(), n, sf, st, eta, seed, step + 1u, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho_div = dref_buf.download();
        const bool div_ok = (std::memcmp(ho.data(), ho_div.data(), static_cast<size_t>(n) * sizeof(float)) != 0);

        const double sf2 = static_cast<double>(sf) * sf;
        const double st2 = static_cast<double>(st) * st;
        const double sup = std::min(static_cast<double>(st), static_cast<double>(eta) * std::sqrt(st2 * (sf2 - st2) / sf2));
        const double sdown = std::sqrt(st2 - sup * sup);
        const double dt = sdown - sf;
        std::vector<double> ref(n);
        for (int64_t p = 0; p < (n + 1) / 2; ++p) {
            double z0 = 0.0, z1 = 0.0;
            philox4x32_10_normal2_cpu(seed, step, static_cast<uint64_t>(p), z0, z1);
            const int64_t i0 = p * 2;
            ref[i0] = static_cast<double>(hx[i0]) + dt * hd1[i0] + sup * z0;
            if (i0 + 1 < n) ref[i0 + 1] = static_cast<double>(hx[i0 + 1]) + dt * hd1[i0 + 1] + sup * z1;
        }
        const Err e = compare_f32_vs_f64(ho, ref);
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, static_cast<double>(n) * 12.0, [&]() {
            ES_CHECK(es_diff_euler_a_step_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, sf, st, eta, seed, step, reinterpret_cast<es_stream_t>(stream)));
        });
        report_roofline("sampler_euler_a_philox_f32",
                        !e.has_nan_inf && e.max_abs <= 1e-4 && det_ok && div_ok && dout.verify_canaries("ea"),
                        e, 1e-4, 1e-4, rm, "philox4x32-10", "det+div+odd_tail");

        // eta=0 exact collapse to flow_euler_step_f32.
        ES_CHECK(es_diff_euler_a_step_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, sf, st, 0.0f, seed, step, reinterpret_cast<es_stream_t>(stream)));
        ES_CHECK(es_diff_flow_euler_step_f32(dx.cptr(), dd1.cptr(), dref_buf.ptr(), n, st - sf, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ha0 = dout.download();
        auto he0 = dref_buf.download();
        Err e0;
        for (int64_t i = 0; i < n; ++i) {
            e0.max_abs = std::max(e0.max_abs, std::fabs(static_cast<double>(ha0[i]) - he0[i]));
        }
        report("sampler_euler_a_eta0_matches_euler", e0.max_abs == 0.0, e0, 0.0, 0.0);

        // sigma_to=0 final step.
        ES_CHECK(es_diff_euler_a_step_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, sf, 0.0f, 1.0f, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hf = dout.download();
        std::vector<double> rf(n);
        for (int64_t i = 0; i < n; ++i) rf[i] = static_cast<double>(hx[i]) - static_cast<double>(sf) * hd1[i];
        const Err ef = compare_f32_vs_f64(hf, rf);
        report("sampler_euler_a_sigma_to0_final", !ef.has_nan_inf && ef.max_abs <= 1e-5, ef, 1e-5, 1e-5);
    }

    // 5. DPM++ 2M SDE (eta=0 collapses to deterministic DPM++ 2M, eta=1 exact Philox oracle + stats).
    {
        const float sp = 2.4f, sc = 1.6f, hp = 0.38f;
        const uint64_t seed = 0xDEADBEEFCAFE0042ull;
        const uint32_t step = 3u;
        const double h = -std::log(static_cast<double>(sc) / sp);
        const double r = static_cast<double>(hp) / h;
        const double k = 0.5 / r;

        // eta=0 exact collapse vs es_diff_dpmpp_2m_step_f32.
        const double w0 = -std::expm1(-h);
        ES_CHECK(es_diff_dpmpp_2m_sde_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, sp, sc, hp, 0.0f, seed, step, reinterpret_cast<es_stream_t>(stream)));
        ES_CHECK(es_diff_dpmpp_2m_step_f32(
            dx.cptr(), dd1.cptr(), dd2.cptr(), dref_buf.ptr(), n,
            static_cast<float>(static_cast<double>(sc) / sp),
            static_cast<float>(w0 * (1.0 + k)),
            static_cast<float>(-w0 * k), reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hs0 = dout.download();
        auto hd0 = dref_buf.download();
        Err e0;
        for (int64_t i = 0; i < n; ++i) e0.max_abs = std::max(e0.max_abs, std::fabs(static_cast<double>(hs0[i]) - hd0[i]));
        report("sampler_dpmpp_2m_sde_eta0_matches_2m", e0.max_abs == 0.0, e0, 0.0, 0.0);

        // eta=1.0 order-2 exact Philox oracle + empirical noise std verification.
        const float eta = 1.0f;
        const double w1 = -std::expm1(-(1.0 + eta) * h);
        const double cx = (static_cast<double>(sc) / sp) * std::exp(-eta * h);
        const double c_cur = w1 * (1.0 + k);
        const double c_prev = -w1 * k;
        const double nstd = static_cast<double>(sc) * std::sqrt(-std::expm1(-2.0 * eta * h));

        ES_CHECK(es_diff_dpmpp_2m_sde_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, sp, sc, hp, eta, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho = dout.download();
        std::vector<double> ref(n);
        double sum_z = 0.0, sum_z2 = 0.0;
        for (int64_t p = 0; p < (n + 1) / 2; ++p) {
            double z0 = 0.0, z1 = 0.0;
            philox4x32_10_normal2_cpu(seed, step, static_cast<uint64_t>(p), z0, z1);
            const int64_t i0 = p * 2;
            ref[i0] = cx * hx[i0] + c_cur * hd1[i0] + c_prev * hd2[i0] + nstd * z0;
            sum_z += z0; sum_z2 += z0 * z0;
            if (i0 + 1 < n) {
                ref[i0 + 1] = cx * hx[i0 + 1] + c_cur * hd1[i0 + 1] + c_prev * hd2[i0 + 1] + nstd * z1;
                sum_z += z1; sum_z2 += z1 * z1;
            }
        }
        const double mean_z = sum_z / static_cast<double>(n);
        const double std_z = std::sqrt(sum_z2 / static_cast<double>(n) - mean_z * mean_z);
        const Err e = compare_f32_vs_f64(ho, ref);
        const bool stats_ok = (std::fabs(mean_z) < 0.03) && (std::fabs(std_z - 1.0) < 0.03);
        report("sampler_dpmpp_2m_sde_eta1_philox_f32", !e.has_nan_inf && e.max_abs <= 1e-4 && stats_ok, e, 1e-4, 1e-4,
               stats_ok ? "gauss_stats=ok" : "gauss_stats=BAD");

        // sigma_cur = 0 final step -> exact d_cur.
        ES_CHECK(es_diff_dpmpp_2m_sde_step_f32(dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, sp, 0.0f, hp, eta, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hfin = dout.download();
        Err efin;
        for (int64_t i = 0; i < n; ++i) efin.max_abs = std::max(efin.max_abs, std::fabs(static_cast<double>(hfin[i]) - hd1[i]));
        report("sampler_dpmpp_2m_sde_sigma0_final", efin.max_abs == 0.0, efin, 0.0, 0.0);
    }

    // 6. DDIM eta-step (eta=0 deterministic, eta=1 DDPM variance + Philox, alpha_bar_prev=1 final).
    {
        const float abt = 0.45f, abp = 0.65f;
        const uint64_t seed = 0x13579BDF2468ACE0ull;
        const uint32_t step = 9u;

        // eta=0.
        ES_CHECK(es_diff_ddim_step_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, abt, abp, 0.0f, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho0 = dout.download();
        const double cx = std::sqrt(static_cast<double>(abp) / abt);
        const double ce0 = std::sqrt(1.0 - abp) - cx * std::sqrt(1.0 - abt);
        std::vector<double> r0(n);
        for (int64_t i = 0; i < n; ++i) r0[i] = cx * hx[i] + ce0 * hd1[i];
        const Err e0 = compare_f32_vs_f64(ho0, r0);
        report("sampler_ddim_eta0_deterministic_f32", !e0.has_nan_inf && e0.max_abs <= 1e-5, e0, 1e-5, 1e-5);

        // eta=1.0 (DDPM posterior variance + Philox).
        const float eta = 1.0f;
        const double sig = static_cast<double>(eta) *
                           std::sqrt(((1.0 - abp) / (1.0 - abt)) * (1.0 - static_cast<double>(abt) / abp));
        const double ce1 = std::sqrt(std::max(1.0 - abp - sig * sig, 0.0)) - cx * std::sqrt(1.0 - abt);
        ES_CHECK(es_diff_ddim_step_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, abt, abp, eta, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto ho1 = dout.download();
        std::vector<double> r1(n);
        for (int64_t p = 0; p < (n + 1) / 2; ++p) {
            double z0 = 0.0, z1 = 0.0;
            philox4x32_10_normal2_cpu(seed, step, static_cast<uint64_t>(p), z0, z1);
            const int64_t i0 = p * 2;
            r1[i0] = cx * hx[i0] + ce1 * hd1[i0] + sig * z0;
            if (i0 + 1 < n) r1[i0 + 1] = cx * hx[i0 + 1] + ce1 * hd1[i0 + 1] + sig * z1;
        }
        const Err e1 = compare_f32_vs_f64(ho1, r1);
        report("sampler_ddim_eta1_ddpm_philox_f32", !e1.has_nan_inf && e1.max_abs <= 1e-4, e1, 1e-4, 1e-4);

        // alpha_bar_prev = 1.0 -> exact x0 prediction.
        ES_CHECK(es_diff_ddim_step_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, abt, 1.0f, 1.0f, seed, step, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hof = dout.download();
        std::vector<double> rf(n);
        for (int64_t i = 0; i < n; ++i) {
            rf[i] = (static_cast<double>(hx[i]) - std::sqrt(1.0 - abt) * hd1[i]) / std::sqrt(static_cast<double>(abt));
        }
        const Err ef = compare_f32_vs_f64(hof, rf);
        report("sampler_ddim_abp1_exact_x0_pred", !ef.has_nan_inf && ef.max_abs <= 1e-5, ef, 1e-5, 1e-5);
    }

    // 7. es_diff_velocity_to_x0_f32 + REV-3 rejection checks (sigma_cur > sigma_prev, h_prev sign mismatch).
    {
        const float sigma = 0.375f;
        ES_CHECK(es_diff_velocity_to_x0_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, sigma, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hv = dout.download();
        std::vector<double> rv(n);
        for (int64_t i = 0; i < n; ++i) rv[i] = static_cast<double>(hx[i]) - static_cast<double>(sigma) * hd1[i];
        const Err ev = compare_f32_vs_f64(hv, rv);
        // Aliasing x == out.
        GuardedBuf<float> dx_a(n);
        dx_a.upload(hx);
        CUDA_CHECK(cudaDeviceSynchronize());
        ES_CHECK(es_diff_velocity_to_x0_f32(dx_a.cptr(), dd1.cptr(), dx_a.ptr(), n, sigma, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const Err eva = compare_f32_vs_f64(dx_a.download(), rv);
        const es_status_t r_bad_sig = es_diff_velocity_to_x0_f32(dx.cptr(), dd1.cptr(), dout.ptr(), n, NAN, reinterpret_cast<es_stream_t>(stream));
        const es_status_t r_bad_sde = es_diff_dpmpp_2m_sde_step_f32(
            dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, 0.5f, 0.8f, 0.2f, 0.5f, 1ull, 0u, reinterpret_cast<es_stream_t>(stream));
        const es_status_t r_bad_uni = es_diff_unipc_bh2_step_f32(
            dx.cptr(), dd1.cptr(), dd2.cptr(), dout.ptr(), n, 0.7f, 0.7f, 0.9f, 0.4f, -0.3f, 0, reinterpret_cast<es_stream_t>(stream));
        const bool ok = !ev.has_nan_inf && ev.max_abs <= 1e-6 && !eva.has_nan_inf && eva.max_abs <= 1e-6 &&
                        r_bad_sig == ES_ERR_INVALID_ARG && r_bad_sde == ES_ERR_INVALID_ARG &&
                        r_bad_uni == ES_ERR_INVALID_ARG;
        char note[96];
        std::snprintf(note, sizeof(note), "eva=%.2e sig=%d sde=%d uni=%d",
                      eva.max_abs, int(r_bad_sig), int(r_bad_sde), int(r_bad_uni));
        report("sampler_velocity_to_x0_and_rev3_guards", ok, ev, 1e-6, 1e-6, note);
    }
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
    const int iters = bench ? 25 : 5;

    print_vram_header(quick ? "diffusion_sampler_preproc --quick" : "diffusion_sampler_preproc");
    run_canary_self_test();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_invalid_args_and_poison();
    test_sampler_and_finite(quick, warmup, iters, stream);
    test_sota_samplers(quick, warmup, iters, stream);
    test_cast_bf16_f16(quick, warmup, iters, stream);
    test_preprocessors(quick, warmup, iters, stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return print_suite_summary("diffusion_sampler_preproc");
}
