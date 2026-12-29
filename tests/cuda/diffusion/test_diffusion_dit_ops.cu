// Scope: 5-pillar CUDA proof suite for diffusion transformer and adapter kernels
//   (adaln_modulate, gated_residual, mrope_3d, mrope_4d, causal_mmdit_sdpa, lora_apply).
// Pillars: FP64 CPU reference oracle with tight bounds, production-scale dims
//   (D=4096, heads=32, head_dim=128), NaN poison + 256B OOB canaries, sabotage
//   negative controls, HBM roofline timing, and non-default stream isolation.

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

static inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }
static inline double bf16_to_d(__nv_bfloat16 v) { return static_cast<double>(__bfloat162float(v)); }

static void fill_bf16(std::vector<__nv_bfloat16>& v, Rng& rng, float lo, float hi) {
    for (auto& x : v) x = f32_to_bf16(rng.uniform(lo, hi));
}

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

static void test_invalid_args_and_poison() {
    GuardedBuf<__nv_bfloat16> buf(64), out(64);
    GuardedBuf<int32_t> pos(16);
    GuardedBuf<float> tmp(16);
    out.poison_and_verify(0x6Bu);

    const es_status_t r1 = es_diff_adaln_modulate_bf16(nullptr, nullptr, nullptr, out.ptr(), 2, 8, 1e-5f, nullptr);
    const es_status_t r2 = es_diff_gated_residual_bf16(buf.cptr(), buf.cptr(), nullptr, out.ptr(), 2, 8, nullptr);
    const es_status_t r3 = es_diff_mrope_3d_bf16(out.ptr(), pos.cptr(), 2, 2, 16, 5, 5, 6, 10000.0f, nullptr);
    const es_status_t r4 = es_diff_mrope_3d_bf16(out.ptr(), pos.cptr(), 2, 2, 16, 4, 4, 4, 10000.0f, nullptr);
    const es_status_t r5 = es_diff_causal_mmdit_sdpa_bf16(buf.cptr(), buf.cptr(), buf.cptr(), out.ptr(), 8, 4, 2, 8, 0, 0.25f, nullptr);
    const es_status_t r6 = es_diff_causal_mmdit_sdpa_bf16(buf.cptr(), buf.cptr(), buf.cptr(), out.ptr(), 4, 4, 2, 257, 0, 0.25f, nullptr);
    const es_status_t r7 = es_diff_lora_apply_bf16(buf.cptr(), out.ptr(), buf.cptr(), buf.cptr(), nullptr, 2, 4, 4, 2, 1.0f, nullptr);
    const es_status_t r8 = es_diff_mrope_4d_bf16(out.ptr(), pos.cptr(), 2, 2, 16, 3, 5, 4, 4, 10000.0f, nullptr);
    const es_status_t r9 = es_diff_mrope_4d_bf16(out.ptr(), pos.cptr(), 2, 2, 16, 4, 4, 4, 2, 10000.0f, nullptr);
    const es_status_t r10 = es_diff_mrope_4d_bf16(out.ptr(), nullptr, 2, 2, 16, 4, 4, 4, 4, 10000.0f, nullptr);

    const bool poison_ok = out.verify_poison_intact(0x6Bu);
    const bool can_ok = out.verify_canaries("dit_inv_out");
    const bool ok = (r1 == ES_ERR_INVALID_ARG) && (r2 == ES_ERR_INVALID_ARG) &&
                    (r3 == ES_ERR_INVALID_ARG) && (r4 == ES_ERR_INVALID_ARG) &&
                    (r5 == ES_ERR_INVALID_ARG) && (r6 == ES_ERR_INVALID_ARG) &&
                    (r7 == ES_ERR_INVALID_ARG) && (r8 == ES_ERR_INVALID_ARG) &&
                    (r9 == ES_ERR_INVALID_ARG) && (r10 == ES_ERR_INVALID_ARG) &&
                    poison_ok && can_ok;
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("dit_ops_invalid_args_and_poison", ok, e, 0.0, 0.0, "sabotage=bad_args+poison_intact");
    (void)tmp;
}

static void test_adaln_and_gated_residual(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1711001u);
    const int rows = quick ? 16 : 64;
    const int dim = quick ? 512 : 4096;
    const float eps = 1e-5f;
    const size_t total = static_cast<size_t>(rows) * dim;

    std::vector<__nv_bfloat16> hx(total), hsh(dim), hsc(dim), hres(total), hgate(dim), hout(total);
    fill_bf16(hx, rng, -2.0f, 2.0f);
    fill_bf16(hsh, rng, -0.5f, 0.5f);
    fill_bf16(hsc, rng, -0.5f, 0.5f);
    fill_bf16(hres, rng, -1.5f, 1.5f);
    fill_bf16(hgate, rng, -1.0f, 1.0f);

    GuardedBuf<__nv_bfloat16> dx(total), dsh(dim), dsc(dim), dres(total), dgate(dim), dout(total);
    dx.upload(hx);
    dsh.upload(hsh);
    dsc.upload(hsc);
    dres.upload(hres);
    dgate.upload(hgate);

    // AdaLN modulate.
    dout.poison_and_verify(0x12u);
    ES_CHECK(es_diff_adaln_modulate_bf16(dx.cptr(), dsh.cptr(), dsc.cptr(), dout.ptr(), rows, dim, eps, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    std::vector<double> ref_ada(total);
    for (int r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * dim;
        double sum = 0.0;
        for (int d = 0; d < dim; ++d) sum += bf16_to_d(hx[base + d]);
        const double mean = sum / static_cast<double>(dim);
        double var = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double diff = bf16_to_d(hx[base + d]) - mean;
            var += diff * diff;
        }
        var /= static_cast<double>(dim);
        const double rstd = 1.0 / std::sqrt(var + static_cast<double>(eps));
        for (int d = 0; d < dim; ++d) {
            const double norm = (bf16_to_d(hx[base + d]) - mean) * rstd;
            ref_ada[base + d] = (1.0 + bf16_to_d(hsc[d])) * norm + bf16_to_d(hsh[d]);
        }
    }
    const Err e_ada = compare_bf16_vs_f64(hout, ref_ada);
    const bool can_ada = dx.verify_canaries("ada_x") && dout.verify_canaries("ada_out");
    const double ada_bytes = static_cast<double>(total) * 4.0 + static_cast<double>(dim) * 4.0;
    const RooflineMetrics rm_ada = measure_roofline_stream(stream, warmup, iters, ada_bytes, [&]() {
        ES_CHECK(es_diff_adaln_modulate_bf16(dx.cptr(), dsh.cptr(), dsc.cptr(), dout.ptr(), rows, dim, eps, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("adaln_modulate_bf16",
                    !e_ada.has_nan_inf && e_ada.max_abs <= 0.05 && e_ada.rel_l2 <= 0.01 && can_ada,
                    e_ada, 0.05, 0.01, rm_ada, "bw-bound", quick ? "16x512" : "64x4096");

    // Gated residual.
    dout.poison_and_verify(0x21u);
    ES_CHECK(es_diff_gated_residual_bf16(dres.cptr(), dx.cptr(), dgate.cptr(), dout.ptr(), rows, dim, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    std::vector<double> ref_gr(total);
    for (size_t i = 0; i < total; ++i) {
        ref_gr[i] = bf16_to_d(hres[i]) + bf16_to_d(hgate[i % dim]) * bf16_to_d(hx[i]);
    }
    const Err e_gr = compare_bf16_vs_f64(hout, ref_gr);
    const bool can_gr = dres.verify_canaries("gr_res") && dout.verify_canaries("gr_out");
    const double gr_bytes = static_cast<double>(total) * 6.0 + static_cast<double>(dim) * 2.0;
    const RooflineMetrics rm_gr = measure_roofline_stream(stream, warmup, iters, gr_bytes, [&]() {
        ES_CHECK(es_diff_gated_residual_bf16(dres.cptr(), dx.cptr(), dgate.cptr(), dout.ptr(), rows, dim, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("gated_residual_bf16",
                    !e_gr.has_nan_inf && e_gr.max_abs <= 0.04 && e_gr.rel_l2 <= 0.01 && can_gr,
                    e_gr, 0.04, 0.01, rm_gr, "bw-bound");

    // Odd-dim scalar fallback check for gated_residual_bf16_kernel (zero 64-bit modulo path).
    {
        const int sr = 17, sd = 259;
        const size_t st = static_cast<size_t>(sr) * sd;
        std::vector<__nv_bfloat16> sres(st), sx(st), sgate(sd), sout(st);
        fill_bf16(sres, rng, -1.0f, 1.0f);
        fill_bf16(sx, rng, -1.0f, 1.0f);
        fill_bf16(sgate, rng, -1.0f, 1.0f);
        GuardedBuf<__nv_bfloat16> dsr(st), dsx(st), dsg(sd), dso(st);
        dsr.upload(sres);
        dsx.upload(sx);
        dsg.upload(sgate);
        dso.poison_and_verify(0x33u);
        ES_CHECK(es_diff_gated_residual_bf16(dsr.cptr(), dsx.cptr(), dsg.cptr(), dso.ptr(), sr, sd, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        sout = dso.download();
        std::vector<double> sref(st);
        for (int r = 0; r < sr; ++r)
            for (int d = 0; d < sd; ++d)
                sref[static_cast<size_t>(r) * sd + d] =
                    bf16_to_d(sres[static_cast<size_t>(r) * sd + d]) +
                    bf16_to_d(sgate[d]) * bf16_to_d(sx[static_cast<size_t>(r) * sd + d]);
        const Err es = compare_bf16_vs_f64(sout, sref);
        const bool scan = dsr.verify_canaries("gr_odd_r") && dso.verify_canaries("gr_odd_o");
        report("gated_residual_odd_dim_scalar_bf16",
               !es.has_nan_inf && es.max_abs <= 0.04 && es.rel_l2 <= 0.01 && scan,
               es, 0.04, 0.01, "17x259 scalar grid.y");
    }
}

static void test_mrope_3d(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1722002u);
    const int seq = quick ? 32 : 128;
    const int heads = quick ? 8 : 32;
    const int hd = 128;
    const int d0 = 32, d1 = 48, d2 = 48;
    const float theta = 10000.0f;
    const size_t total = static_cast<size_t>(seq) * heads * hd;

    std::vector<__nv_bfloat16> hqk(total), hout(total);
    std::vector<int32_t> hpos(static_cast<size_t>(seq) * 3);
    fill_bf16(hqk, rng, -2.0f, 2.0f);
    for (int s = 0; s < seq; ++s) {
        hpos[s * 3 + 0] = s % 8;
        hpos[s * 3 + 1] = (s * 3) % 64;
        hpos[s * 3 + 2] = (s * 5) % 64;
    }

    GuardedBuf<__nv_bfloat16> dqk(total);
    GuardedBuf<int32_t> dpos(static_cast<size_t>(seq) * 3);
    dqk.upload(hqk);
    dpos.upload(hpos);

    ES_CHECK(es_diff_mrope_3d_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, theta, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dqk.download();

    std::vector<double> ref(total);
    const int dims[3] = {d0, d1, d2};
    const int offs[3] = {0, d0, d0 + d1};
    for (int s = 0; s < seq; ++s) {
        for (int h = 0; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(s) * heads + h) * hd;
            for (int ax = 0; ax < 3; ++ax) {
                const int half_ax = dims[ax] / 2;
                const double pos_v = static_cast<double>(hpos[s * 3 + ax]);
                for (int i = 0; i < half_ax; ++i) {
                    const double ang = pos_v * std::pow(static_cast<double>(theta), -2.0 * i / dims[ax]);
                    const double cv = std::cos(ang);
                    const double sv = std::sin(ang);
                    const double x0 = bf16_to_d(hqk[base + offs[ax] + i]);
                    const double x1 = bf16_to_d(hqk[base + offs[ax] + i + half_ax]);
                    ref[base + offs[ax] + i] = x0 * cv - x1 * sv;
                    ref[base + offs[ax] + i + half_ax] = x0 * sv + x1 * cv;
                }
            }
        }
    }
    const Err e = compare_bf16_vs_f64(hout, ref);
    const bool can_ok = dqk.verify_canaries("mrope_qk") && dpos.verify_canaries("mrope_pos");
    const double bytes = static_cast<double>(total) * 4.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_mrope_3d_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, theta, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("mrope_3d_bf16",
                    !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 && can_ok,
                    e, 0.04, 0.01, rm, "bw-bound", quick ? "32x8x128" : "128x32x128");
}

static void run_mrope_4d_case(const char* name, int seq, int heads, int d0, int d1, int d2, int d3,
                              int warmup, int iters, cudaStream_t stream, uint32_t seed) {
    Rng rng(seed);
    const int hd = d0 + d1 + d2 + d3;
    const float theta = 10000.0f;
    const size_t total = static_cast<size_t>(seq) * heads * hd;

    std::vector<__nv_bfloat16> hqk(total), hout(total);
    std::vector<int32_t> hpos(static_cast<size_t>(seq) * 4);
    fill_bf16(hqk, rng, -2.0f, 2.0f);
    for (int s = 0; s < seq; ++s) {
        hpos[s * 4 + 0] = s % 4;
        hpos[s * 4 + 1] = s % 8;
        hpos[s * 4 + 2] = (s * 3) % 64;
        hpos[s * 4 + 3] = (s * 5) % 64;
    }

    GuardedBuf<__nv_bfloat16> dqk(total);
    GuardedBuf<int32_t> dpos(static_cast<size_t>(seq) * 4);
    dqk.upload(hqk);
    dpos.upload(hpos);

    ES_CHECK(es_diff_mrope_4d_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, d3, theta, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dqk.download();

    std::vector<double> ref(total);
    const int dims[4] = {d0, d1, d2, d3};
    const int offs[4] = {0, d0, d0 + d1, d0 + d1 + d2};
    for (int s = 0; s < seq; ++s) {
        for (int h = 0; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(s) * heads + h) * hd;
            for (int ax = 0; ax < 4; ++ax) {
                if (dims[ax] == 0) continue;
                const int half_ax = dims[ax] / 2;
                const double pos_v = static_cast<double>(hpos[s * 4 + ax]);
                for (int i = 0; i < half_ax; ++i) {
                    const double ang = pos_v * std::pow(static_cast<double>(theta), -2.0 * i / dims[ax]);
                    const double cv = std::cos(ang);
                    const double sv = std::sin(ang);
                    const double x0 = bf16_to_d(hqk[base + offs[ax] + i]);
                    const double x1 = bf16_to_d(hqk[base + offs[ax] + i + half_ax]);
                    ref[base + offs[ax] + i] = x0 * cv - x1 * sv;
                    ref[base + offs[ax] + i + half_ax] = x0 * sv + x1 * cv;
                }
            }
        }
    }
    const Err e = compare_bf16_vs_f64(hout, ref);
    const bool can_ok = dqk.verify_canaries("mrope4_qk") && dpos.verify_canaries("mrope4_pos");
    const double bytes = static_cast<double>(total) * 4.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_mrope_4d_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, d3, theta, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline(name, !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 && can_ok,
                    e, 0.04, 0.01, rm, "bw-bound");
}

static void test_mrope_interleaved(bool quick, int warmup, int iters, cudaStream_t stream) {
    // 3D interleaved (Flux.1/2 convention: pairs (2*i, 2*i+1) inside each axis section).
    {
        Rng rng(0xD1724001u);
        const int seq = quick ? 32 : 128;
        const int heads = quick ? 8 : 32;
        const int d0 = 16, d1 = 56, d2 = 56;
        const int hd = d0 + d1 + d2;
        const float theta = 10000.0f;
        const size_t total = static_cast<size_t>(seq) * heads * hd;

        std::vector<__nv_bfloat16> hqk(total), hout(total);
        std::vector<int32_t> hpos(static_cast<size_t>(seq) * 3);
        fill_bf16(hqk, rng, -2.0f, 2.0f);
        for (int s = 0; s < seq; ++s) {
            hpos[s * 3 + 0] = s % 8;
            hpos[s * 3 + 1] = (s * 3) % 64;
            hpos[s * 3 + 2] = (s * 5) % 64;
        }
        GuardedBuf<__nv_bfloat16> dqk(total);
        GuardedBuf<int32_t> dpos(static_cast<size_t>(seq) * 3);
        dqk.upload(hqk);
        dpos.upload(hpos);

        {
            const bool inv_ok =
                es_diff_mrope_3d_interleaved_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, 15, 57, 56, theta, reinterpret_cast<es_stream_t>(stream)) != ES_OK &&
                es_diff_mrope_3d_interleaved_bf16(nullptr, dpos.cptr(), seq, heads, hd, d0, d1, d2, theta, reinterpret_cast<es_stream_t>(stream)) != ES_OK;
            Err ei;
            ei.max_abs = inv_ok ? 0.0 : 1.0;
            report("mrope_3d_interleaved_invalid_args", inv_ok, ei, 0.0, 0.0, "expected invalid-arg rejections");
        }

        ES_CHECK(es_diff_mrope_3d_interleaved_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, theta, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dqk.download();

        std::vector<double> ref(total);
        const int dims[3] = {d0, d1, d2};
        const int offs[3] = {0, d0, d0 + d1};
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < heads; ++h) {
                const size_t base = (static_cast<size_t>(s) * heads + h) * hd;
                for (int ax = 0; ax < 3; ++ax) {
                    const int half_ax = dims[ax] / 2;
                    const double pos_v = static_cast<double>(hpos[s * 3 + ax]);
                    for (int i = 0; i < half_ax; ++i) {
                        const double ang = pos_v * std::pow(static_cast<double>(theta), -2.0 * i / dims[ax]);
                        const double cv = std::cos(ang);
                        const double sv = std::sin(ang);
                        const double x0 = bf16_to_d(hqk[base + offs[ax] + 2 * i]);
                        const double x1 = bf16_to_d(hqk[base + offs[ax] + 2 * i + 1]);
                        ref[base + offs[ax] + 2 * i] = x0 * cv - x1 * sv;
                        ref[base + offs[ax] + 2 * i + 1] = x0 * sv + x1 * cv;
                    }
                }
            }
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        const bool can_ok = dqk.verify_canaries("mrope3i_qk") && dpos.verify_canaries("mrope3i_pos");
        const double bytes = static_cast<double>(total) * 4.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_mrope_3d_interleaved_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, theta, reinterpret_cast<es_stream_t>(stream)));
        });
        report_roofline("mrope_3d_interleaved_bf16",
                        !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 && can_ok,
                        e, 0.04, 0.01, rm, "bw-bound", quick ? "32x8x128" : "128x32x128");
    }

    // 4D interleaved (Flux.3 Klein convention: pairs (2*i, 2*i+1) inside each axis section).
    {
        Rng rng(0xD1724002u);
        const int seq = quick ? 32 : 128;
        const int heads = quick ? 8 : 32;
        const int d0 = 32, d1 = 32, d2 = 32, d3 = 32;
        const int hd = d0 + d1 + d2 + d3;
        const float theta = 10000.0f;
        const size_t total = static_cast<size_t>(seq) * heads * hd;

        std::vector<__nv_bfloat16> hqk(total), hout(total);
        std::vector<int32_t> hpos(static_cast<size_t>(seq) * 4);
        fill_bf16(hqk, rng, -2.0f, 2.0f);
        for (int s = 0; s < seq; ++s) {
            hpos[s * 4 + 0] = s % 4;
            hpos[s * 4 + 1] = s % 8;
            hpos[s * 4 + 2] = (s * 3) % 64;
            hpos[s * 4 + 3] = (s * 5) % 64;
        }
        GuardedBuf<__nv_bfloat16> dqk(total);
        GuardedBuf<int32_t> dpos(static_cast<size_t>(seq) * 4);
        dqk.upload(hqk);
        dpos.upload(hpos);

        {
            const bool inv_ok =
                es_diff_mrope_4d_interleaved_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, 31, 33, 32, 32, theta, reinterpret_cast<es_stream_t>(stream)) != ES_OK &&
                es_diff_mrope_4d_interleaved_bf16(nullptr, dpos.cptr(), seq, heads, hd, d0, d1, d2, d3, theta, reinterpret_cast<es_stream_t>(stream)) != ES_OK;
            Err ei;
            ei.max_abs = inv_ok ? 0.0 : 1.0;
            report("mrope_4d_interleaved_invalid_args", inv_ok, ei, 0.0, 0.0, "expected invalid-arg rejections");
        }

        ES_CHECK(es_diff_mrope_4d_interleaved_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, d3, theta, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        hout = dqk.download();

        std::vector<double> ref(total);
        const int dims[4] = {d0, d1, d2, d3};
        const int offs[4] = {0, d0, d0 + d1, d0 + d1 + d2};
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < heads; ++h) {
                const size_t base = (static_cast<size_t>(s) * heads + h) * hd;
                for (int ax = 0; ax < 4; ++ax) {
                    const int half_ax = dims[ax] / 2;
                    const double pos_v = static_cast<double>(hpos[s * 4 + ax]);
                    for (int i = 0; i < half_ax; ++i) {
                        const double ang = pos_v * std::pow(static_cast<double>(theta), -2.0 * i / dims[ax]);
                        const double cv = std::cos(ang);
                        const double sv = std::sin(ang);
                        const double x0 = bf16_to_d(hqk[base + offs[ax] + 2 * i]);
                        const double x1 = bf16_to_d(hqk[base + offs[ax] + 2 * i + 1]);
                        ref[base + offs[ax] + 2 * i] = x0 * cv - x1 * sv;
                        ref[base + offs[ax] + 2 * i + 1] = x0 * sv + x1 * cv;
                    }
                }
            }
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        const bool can_ok = dqk.verify_canaries("mrope4i_qk") && dpos.verify_canaries("mrope4i_pos");
        const double bytes = static_cast<double>(total) * 4.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_mrope_4d_interleaved_bf16(dqk.ptr(), dpos.cptr(), seq, heads, hd, d0, d1, d2, d3, theta, reinterpret_cast<es_stream_t>(stream)));
        });
        report_roofline("mrope_4d_interleaved_bf16",
                        !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 && can_ok,
                        e, 0.04, 0.01, rm, "bw-bound");
    }
}

// Poison static shared memory (48 KiB, covering gqa_sdpa_wmma_bf16_kernel<128>)
// with BF16 quiet-NaN pairs (0x7FC1) across all SMs to expose uninitialized tail reads.
__global__ void poison_smem_bf16_nan_kernel(uint32_t* sink, int32_t read_back) {
    __shared__ uint32_t sm[12000];
    for (int i = threadIdx.x; i < 12000; i += blockDim.x) {
        volatile uint32_t* slot = &sm[i];
        *slot = 0x7FC17FC1u;
    }
    __syncthreads();
    if (read_back && blockIdx.x == 0 && threadIdx.x == 0) {
        volatile uint32_t* slot = &sm[11999];
        *sink = *slot;
    }
}

static void launch_poison_smem(cudaStream_t stream, uint32_t* sink) {
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    const int blocks = std::max(sm_count * 4, 64);
    poison_smem_bf16_nan_kernel<<<blocks, 256, 0, stream>>>(sink, 1);
    CUDA_CHECK(cudaGetLastError());
}

static void run_sdpa_case(const char* name, int q_len, int kv_len, int heads, int hd,
                          int causal_prefix, int warmup, int iters, cudaStream_t stream, uint32_t seed,
                          bool poison_smem = false) {
    Rng rng(seed);
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t q_sz = static_cast<size_t>(q_len) * heads * hd;
    const size_t kv_sz = static_cast<size_t>(kv_len) * heads * hd;

    std::vector<__nv_bfloat16> hq(q_sz), hk(kv_sz), hv(kv_sz), hout(q_sz);
    fill_bf16(hq, rng, -0.8f, 0.8f);
    fill_bf16(hk, rng, -0.8f, 0.8f);
    fill_bf16(hv, rng, -0.8f, 0.8f);

    GuardedBuf<__nv_bfloat16> dq(q_sz), dk(kv_sz), dv(kv_sz), dout(q_sz);
    GuardedBuf<uint32_t> dsink(1);
    dq.upload(hq);
    dk.upload(hk);
    dv.upload(hv);
    dout.poison_and_verify(0x88u);

    if (poison_smem) {
        launch_poison_smem(stream, dsink.ptr());
    }
    ES_CHECK(es_diff_causal_mmdit_sdpa_bf16(
        dq.cptr(), dk.cptr(), dv.cptr(), dout.ptr(),
        q_len, kv_len, heads, hd, causal_prefix, sm_scale, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    const int q_offset = kv_len - q_len;
    std::vector<double> ref(q_sz, 0.0);
    std::vector<double> scores(kv_len);
    for (int qi = 0; qi < q_len; ++qi) {
        const int gp = q_offset + qi;
        const int k_lim = (gp < causal_prefix) ? std::min(gp + 1, kv_len) : kv_len;
        for (int h = 0; h < heads; ++h) {
            const size_t q_base = (static_cast<size_t>(qi) * heads + h) * hd;
            double mx = -1e300;
            for (int kj = 0; kj < k_lim; ++kj) {
                const size_t k_base = (static_cast<size_t>(kj) * heads + h) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += bf16_to_d(hq[q_base + d]) * bf16_to_d(hk[k_base + d]);
                scores[kj] = dot * static_cast<double>(sm_scale);
                if (scores[kj] > mx) mx = scores[kj];
            }
            double l = 0.0;
            for (int kj = 0; kj < k_lim; ++kj) {
                scores[kj] = std::exp(scores[kj] - mx);
                l += scores[kj];
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int kj = 0; kj < k_lim; ++kj) {
                    const size_t v_base = (static_cast<size_t>(kj) * heads + h) * hd;
                    acc += scores[kj] * bf16_to_d(hv[v_base + d]);
                }
                ref[q_base + d] = acc * inv_l;
            }
        }
    }

    const Err e = compare_bf16_vs_f64(hout, ref);
    const bool can_ok = dq.verify_canaries("sdpa_q") && dout.verify_canaries("sdpa_out");
    const double bytes = static_cast<double>(q_sz + kv_sz * 2 + q_sz) * 2.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_causal_mmdit_sdpa_bf16(
            dq.cptr(), dk.cptr(), dv.cptr(), dout.ptr(),
            q_len, kv_len, heads, hd, causal_prefix, sm_scale, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline(name, !e.has_nan_inf && e.max_abs <= 0.03 && e.rel_l2 <= 0.01 && can_ok,
                    e, 0.03, 0.01, rm, "online-softmax");
}

static void run_gqa_sdpa_case(const char* name, int q_len, int kv_len, int q_heads, int kv_heads, int hd,
                              int is_causal, int warmup, int iters, cudaStream_t stream, uint32_t seed,
                              bool poison_smem = false) {
    Rng rng(seed);
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t q_sz = static_cast<size_t>(q_len) * q_heads * hd;
    const size_t kv_sz = static_cast<size_t>(kv_len) * kv_heads * hd;

    std::vector<__nv_bfloat16> hq(q_sz), hk(kv_sz), hv(kv_sz), hout(q_sz);
    fill_bf16(hq, rng, -0.8f, 0.8f);
    fill_bf16(hk, rng, -0.8f, 0.8f);
    fill_bf16(hv, rng, -0.8f, 0.8f);

    GuardedBuf<__nv_bfloat16> dq(q_sz), dk(kv_sz), dv(kv_sz), dout(q_sz);
    GuardedBuf<uint32_t> dsink(1);
    dq.upload(hq);
    dk.upload(hk);
    dv.upload(hv);
    dout.poison_and_verify(0x99u);

    if (poison_smem) launch_poison_smem(stream, dsink.ptr());
    ES_CHECK(es_diff_gqa_sdpa_bf16(dq.cptr(), dk.cptr(), dv.cptr(), dout.ptr(),
                                   q_len, kv_len, q_heads, kv_heads, hd, is_causal, sm_scale, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    // Determinism regression check (catches cross-warp shared-memory races).
    GuardedBuf<__nv_bfloat16> dout2(q_sz);
    dout2.poison_and_verify(0xAAu);
    ES_CHECK(es_diff_gqa_sdpa_bf16(dq.cptr(), dk.cptr(), dv.cptr(), dout2.ptr(),
                                   q_len, kv_len, q_heads, kv_heads, hd, is_causal, sm_scale, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hout2 = dout2.download();
    int det_diffs = 0;
    for (size_t i = 0; i < q_sz; ++i) {
        if (std::memcmp(&hout[i], &hout2[i], sizeof(uint16_t)) != 0) ++det_diffs;
    }

    const int q_offset = kv_len - q_len;
    const int group_sz = q_heads / kv_heads;
    std::vector<double> ref(q_sz, 0.0);
    std::vector<double> scores(kv_len);
    for (int qi = 0; qi < q_len; ++qi) {
        const int k_lim = is_causal ? std::min(std::max(q_offset + qi + 1, 0), kv_len) : kv_len;
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / group_sz;
            const size_t q_base = (static_cast<size_t>(qi) * q_heads + qh) * hd;
            double mx = -1e300;
            for (int kj = 0; kj < k_lim; ++kj) {
                const size_t k_base = (static_cast<size_t>(kj) * kv_heads + kvh) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += bf16_to_d(hq[q_base + d]) * bf16_to_d(hk[k_base + d]);
                scores[kj] = dot * static_cast<double>(sm_scale);
                if (scores[kj] > mx) mx = scores[kj];
            }
            double l = 0.0;
            for (int kj = 0; kj < k_lim; ++kj) { scores[kj] = std::exp(scores[kj] - mx); l += scores[kj]; }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int kj = 0; kj < k_lim; ++kj) {
                    acc += scores[kj] * bf16_to_d(hv[(static_cast<size_t>(kj) * kv_heads + kvh) * hd + d]);
                }
                ref[q_base + d] = acc * inv_l;
            }
        }
    }

    const Err e = compare_bf16_vs_f64(hout, ref);
    const bool can_ok = dq.verify_canaries("gqa_q") && dout.verify_canaries("gqa_out");
    const double bytes = static_cast<double>(q_sz + kv_sz * 2 + q_sz) * 2.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_gqa_sdpa_bf16(dq.cptr(), dk.cptr(), dv.cptr(), dout.ptr(),
                                       q_len, kv_len, q_heads, kv_heads, hd, is_causal, sm_scale, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline(name, !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 && can_ok && det_diffs == 0,
                    e, 0.04, 0.01, rm, (hd == 64 || hd == 128) ? "wmma-tc+det" : "online-softmax+det");
}

static void test_gqa_invalid_args() {
    GuardedBuf<__nv_bfloat16> buf(64), out(64);
    out.poison_and_verify(0x7Du);
    const es_status_t r1 = es_diff_gqa_sdpa_bf16(buf.cptr(), buf.cptr(), buf.cptr(), out.ptr(), 8, 8, 8, 3, 64, 0, 0.125f, nullptr);
    const es_status_t r2 = es_diff_gqa_sdpa_bf16(buf.cptr(), buf.cptr(), buf.cptr(), out.ptr(), 8, 4, 8, 4, 64, 1, 0.125f, nullptr);
    const es_status_t r3 = es_diff_gqa_sdpa_bf16(buf.cptr(), buf.cptr(), buf.cptr(), out.ptr(), 8, 8, 8, 4, 257, 0, 0.125f, nullptr);
    const bool ok = (r1 == ES_ERR_INVALID_ARG) && (r2 == ES_ERR_INVALID_ARG) &&
                    (r3 == ES_ERR_INVALID_ARG) && out.verify_poison_intact(0x7Du);
    Err e; e.max_abs = ok ? 0.0 : 1.0;
    report("gqa_sdpa_invalid_args_and_poison", ok, e, 0.0, 0.0, "bad_gqa+causal+hd");
}

static void test_lora_apply(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1733003u);
    const int rows = quick ? 16 : 64;
    const int in_dim = quick ? 256 : 1024;
    const int out_dim = quick ? 256 : 1024;
    const int rank = 16;
    const float scale = 0.75f;

    const size_t x_sz = static_cast<size_t>(rows) * in_dim;
    const size_t a_sz = static_cast<size_t>(rank) * in_dim;
    const size_t b_sz = static_cast<size_t>(out_dim) * rank;
    const size_t o_sz = static_cast<size_t>(rows) * out_dim;
    const size_t t_sz = static_cast<size_t>(rows) * rank;

    std::vector<__nv_bfloat16> hx(x_sz), ha(a_sz), hb(b_sz), hout0(o_sz), hout(o_sz);
    fill_bf16(hx, rng, -0.5f, 0.5f);
    fill_bf16(ha, rng, -0.25f, 0.25f);
    fill_bf16(hb, rng, -0.25f, 0.25f);
    fill_bf16(hout0, rng, -1.0f, 1.0f);

    GuardedBuf<__nv_bfloat16> dx(x_sz), da(a_sz), db(b_sz), dout(o_sz);
    GuardedBuf<float> dtmp(t_sz);
    dx.upload(hx);
    da.upload(ha);
    db.upload(hb);
    dout.upload(hout0);
    dtmp.poison_and_verify(0x99u);

    ES_CHECK(es_diff_lora_apply_bf16(dx.cptr(), dout.ptr(), da.cptr(), db.cptr(), dtmp.ptr(),
                                     rows, in_dim, out_dim, rank, scale, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hout = dout.download();

    std::vector<double> mid(t_sz, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < rank; ++k) {
            double acc = 0.0;
            for (int i = 0; i < in_dim; ++i) {
                acc += bf16_to_d(hx[static_cast<size_t>(r) * in_dim + i]) *
                       bf16_to_d(ha[static_cast<size_t>(k) * in_dim + i]);
            }
            mid[static_cast<size_t>(r) * rank + k] = acc;
        }
    }
    std::vector<double> ref(o_sz, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int k = 0; k < rank; ++k) {
                acc += mid[static_cast<size_t>(r) * rank + k] *
                       bf16_to_d(hb[static_cast<size_t>(o) * rank + k]);
            }
            const size_t oi = static_cast<size_t>(r) * out_dim + o;
            ref[oi] = bf16_to_d(hout0[oi]) + static_cast<double>(scale) * acc;
        }
    }
    const Err e = compare_bf16_vs_f64(hout, ref);
    const bool can_ok = dx.verify_canaries("lora_x") && dout.verify_canaries("lora_out") && dtmp.verify_canaries("lora_tmp");
    const double bytes = static_cast<double>(x_sz + a_sz + b_sz + o_sz * 2) * 2.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_lora_apply_bf16(dx.cptr(), dout.ptr(), da.cptr(), db.cptr(), dtmp.ptr(),
                                         rows, in_dim, out_dim, rank, scale, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("lora_apply_nondestructive_bf16",
                    !e.has_nan_inf && e.max_abs <= 0.08 && e.rel_l2 <= 0.01 && can_ok,
                    e, 0.08, 0.01, rm, "2-stage-fp32-accum");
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

    print_vram_header(quick ? "diffusion_dit_ops --quick" : "diffusion_dit_ops");
    run_canary_self_test();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_invalid_args_and_poison();
    test_adaln_and_gated_residual(quick, warmup, iters, stream);
    test_mrope_3d(quick, warmup, iters, stream);
    run_mrope_4d_case("mrope_4d_32x4_bf16", quick ? 32 : 128, quick ? 8 : 32,
                      32, 32, 32, 32, warmup, iters, stream, 0xD1723001u);
    run_mrope_4d_case("mrope_4d_zero_axis_bf16", quick ? 16 : 32, 8,
                      0, 32, 48, 48, warmup, iters, stream, 0xD1723002u);
    test_mrope_interleaved(quick, warmup, iters, stream);
    run_sdpa_case("sdpa_bidir_hd128_bf16", quick ? 32 : 64, quick ? 32 : 64, quick ? 4 : 16, 128, 0, warmup, iters, stream, 0xD1740001u);
    run_sdpa_case("sdpa_mixed_causal_prefix_hd128_bf16", quick ? 24 : 48, quick ? 32 : 64, quick ? 4 : 8, 128, 16, warmup, iters, stream, 0xD1740002u);
    run_sdpa_case("sdpa_mixed_prefix_hd192_bf16", 16, 20, 4, 192, 10, warmup, iters, stream, 0xD1740003u, true);
    run_sdpa_case("sdpa_poison_smem_hd16_bf16", 16, 24, 4, 16, 8, warmup, iters, stream, 0xD1740004u, true);
    run_sdpa_case("sdpa_poison_smem_hd64_bf16", 24, 32, 4, 64, 12, warmup, iters, stream, 0xD1740005u, true);
    test_gqa_invalid_args();
    run_gqa_sdpa_case("gqa_sdpa_32q8kv_hd128_bidir", 71, 53, 32, 8, 128, 0, warmup, iters, stream, 0xD1750001u, true);
    run_gqa_sdpa_case("gqa_sdpa_32q8kv_hd128_causal", 67, 99, 32, 8, 128, 1, warmup, iters, stream, 0xD1750002u, true);
    run_gqa_sdpa_case("gqa_sdpa_32q8kv_hd64_cross", 137, 77, 32, 8, 64, 0, warmup, iters, stream, 0xD1750003u, true);
    run_gqa_sdpa_case("gqa_sdpa_scalar_hd80_cross", 35, 29, 8, 2, 80, 0, warmup, iters, stream, 0xD1750004u, true);
    // Unaligned pointer fallback check (exercises vec8_ok=0 and out_aligned16=0 on HD=128 MMA path).
    {
        Rng urng(0xD1750005u);
        const int uq = 65, ukv = 35, uqh = 8, ukvh = 4, uhd = 128;
        const float usm = 1.0f / std::sqrt(static_cast<float>(uhd));
        const size_t uqsz = static_cast<size_t>(uq) * uqh * uhd;
        const size_t ukvsz = static_cast<size_t>(ukv) * ukvh * uhd;
        std::vector<__nv_bfloat16> hq(uqsz), hk(ukvsz), hv(ukvsz), ho(uqsz);
        fill_bf16(hq, urng, -0.7f, 0.7f);
        fill_bf16(hk, urng, -0.7f, 0.7f);
        fill_bf16(hv, urng, -0.7f, 0.7f);
        GuardedBuf<__nv_bfloat16> dq(uqsz + 3), dk(ukvsz + 3), dv(ukvsz + 3), dout(uqsz + 3), dout2(uqsz + 3);
        CUDA_CHECK(cudaMemcpyAsync(dq.ptr() + 1, hq.data(), uqsz * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dk.ptr() + 1, hk.data(), ukvsz * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dv.ptr() + 1, hv.data(), ukvsz * 2, cudaMemcpyHostToDevice, stream));
        dout.poison_and_verify(0x55u);
        dout2.poison_and_verify(0x66u);
        ES_CHECK(es_diff_gqa_sdpa_bf16(dq.cptr() + 1, dk.cptr() + 1, dv.cptr() + 1, dout.ptr() + 1,
                                       uq, ukv, uqh, ukvh, uhd, 0, usm, reinterpret_cast<es_stream_t>(stream)));
        ES_CHECK(es_diff_gqa_sdpa_bf16(dq.cptr() + 1, dk.cptr() + 1, dv.cptr() + 1, dout2.ptr() + 1,
                                       uq, ukv, uqh, ukvh, uhd, 0, usm, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> ho2(uqsz);
        CUDA_CHECK(cudaMemcpy(ho.data(), dout.ptr() + 1, uqsz * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho2.data(), dout2.ptr() + 1, uqsz * 2, cudaMemcpyDeviceToHost));
        int det_diffs = 0;
        for (size_t i = 0; i < uqsz; ++i)
            if (std::memcmp(&ho[i], &ho2[i], sizeof(uint16_t)) != 0) ++det_diffs;
        std::vector<double> uref(uqsz, 0.0), uscores(ukv);
        const int ugs = uqh / ukvh;
        for (int qi = 0; qi < uq; ++qi) {
            for (int qh = 0; qh < uqh; ++qh) {
                const int kvh = qh / ugs;
                const size_t qb = (static_cast<size_t>(qi) * uqh + qh) * uhd;
                double mx = -1e300;
                for (int kj = 0; kj < ukv; ++kj) {
                    const size_t kb = (static_cast<size_t>(kj) * ukvh + kvh) * uhd;
                    double dot = 0.0;
                    for (int d = 0; d < uhd; ++d) dot += bf16_to_d(hq[qb + d]) * bf16_to_d(hk[kb + d]);
                    uscores[kj] = dot * static_cast<double>(usm);
                    mx = std::max(mx, uscores[kj]);
                }
                double l = 0.0;
                for (int kj = 0; kj < ukv; ++kj) { uscores[kj] = std::exp(uscores[kj] - mx); l += uscores[kj]; }
                for (int d = 0; d < uhd; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj < ukv; ++kj) acc += uscores[kj] * bf16_to_d(hv[(static_cast<size_t>(kj) * ukvh + kvh) * uhd + d]);
                    uref[qb + d] = acc / l;
                }
            }
        }
        const Err eu = compare_bf16_vs_f64(ho, uref);
        const bool ucan = dq.verify_canaries("gqa_un_q") && dout.verify_canaries("gqa_un_o");
        report("gqa_sdpa_unaligned_hd128_bidir",
               !eu.has_nan_inf && eu.max_abs <= 0.04 && eu.rel_l2 <= 0.005 && ucan && det_diffs == 0,
               eu, 0.04, 0.005, "vec8_ok=0 out_aligned16=0 det=0");
    }
    if (!quick) {
        const int bq = 4096, bkv = 4096, bqh = 32, bkvh = 8, bhd = 128;
        const size_t qsz = static_cast<size_t>(bq) * bqh * bhd;
        const size_t kvsz = static_cast<size_t>(bkv) * bkvh * bhd;
        GuardedBuf<__nv_bfloat16> dq(qsz), dk(kvsz), dv(kvsz), dout(qsz);
        const float sm = 1.0f / std::sqrt(static_cast<float>(bhd));
        const double bytes = static_cast<double>(qsz + kvsz * 2 + qsz) * 2.0;
        const double flops = 4.0 * bqh * static_cast<double>(bq) * bkv * bhd;
        char note[64];
        CUDA_CHECK(cudaMemsetAsync(dq.ptr(), 0x3C, qsz * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(dk.ptr(), 0x3C, kvsz * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(dv.ptr(), 0x3C, kvsz * 2, stream));
        const RooflineMetrics rm = measure_roofline_stream(stream, 2, 5, bytes, [&]() {
            ES_CHECK(es_diff_gqa_sdpa_bf16(dq.cptr(), dk.cptr(), dv.cptr(), dout.ptr(),
                                           bq, bkv, bqh, bkvh, bhd, 0, sm, reinterpret_cast<es_stream_t>(stream)));
        });
        std::snprintf(note, sizeof(note), "mma-tc-4096 %.1f TFLOPS", flops / (rm.ms * 1e9));
        Err eb;
        report_roofline("gqa_sdpa_4096_32q8kv_hd128_bench", rm.ms > 0.0, eb, 0.0, 0.0, rm, note);

        Rng brng(0xD1759999u);
        std::vector<__nv_bfloat16> hq(qsz), hk(kvsz), hv(kvsz);
        fill_bf16(hq, brng, -0.8f, 0.8f);
        fill_bf16(hk, brng, -0.8f, 0.8f);
        fill_bf16(hv, brng, -0.8f, 0.8f);
        dq.upload(hq);
        dk.upload(hk);
        dv.upload(hv);
        const RooflineMetrics rm_r = measure_roofline_stream(stream, 2, 5, bytes, [&]() {
            ES_CHECK(es_diff_gqa_sdpa_bf16(dq.cptr(), dk.cptr(), dv.cptr(), dout.ptr(),
                                           bq, bkv, bqh, bkvh, bhd, 0, sm, reinterpret_cast<es_stream_t>(stream)));
        });
        std::snprintf(note, sizeof(note), "mma-tc-4096-rand %.1f TFLOPS", flops / (rm_r.ms * 1e9));
        report_roofline("gqa_sdpa_4096_32q8kv_hd128_rand", rm_r.ms > 0.0, eb, 0.0, 0.0, rm_r, note);
    }
    test_lora_apply(quick, warmup, iters, stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return print_suite_summary("diffusion_dit_ops");
}
