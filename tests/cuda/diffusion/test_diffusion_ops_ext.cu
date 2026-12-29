// Scope: 5-pillar CUDA proof suite for extended diffusion ops (inpaint_blend_spatial_f32,
//   lora_apply_bf16_checked, rel_l1_delta_f32, resize_nchw_bilinear_f32,
//   spectral_balance_bf16, swiglu_strided_bf16, scatter_kv_pair_bf16,
//   pack_control_129_bf16, taylorseer_record/forecast_f32, pag_combine_f32,
//   cfg_zero_star_f32).
// Pillars: FP64 CPU oracles, NaN poison proven landed + 256B OOB canaries,
//   sabotage negative controls, invalid-arg guards, and HBM roofline timing.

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
#include <limits>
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
static RooflineMetrics measure_roofline_stream(
    cudaStream_t stream, int warmup, int iters, double min_bytes, Fn&& fn) {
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
static inline float bf16_to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
static inline __nv_bfloat16 bf16_qnan() { return __ushort_as_bfloat16(0x7FC0u); }

static inline double ref_silu(double x) {
    return x / (1.0 + std::exp(-x));
}

static inline double ref_gelu_tanh(double x) {
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    const double inner = kSqrt2OverPi * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(inner));
}

struct ErrAcc {
    double max_abs = 0.0;
    double num = 0.0;
    double den = 0.0;
    bool has_nan_inf = false;

    void update(double got, double ref) {
        if (!std::isfinite(got) || !std::isfinite(ref)) {
            has_nan_inf = true;
            max_abs = std::numeric_limits<double>::infinity();
            return;
        }
        const double d = std::fabs(got - ref);
        if (d > max_abs) max_abs = d;
        num += d * d;
        den += ref * ref;
    }

    Err finish() const {
        Err e;
        e.max_abs = max_abs;
        e.rel_l2 = std::sqrt(num / (den + 1e-24));
        e.has_nan_inf = has_nan_inf;
        return e;
    }
};

static void poison_bf16_qnan_and_verify(GuardedBuf<__nv_bfloat16>& buf) {
    std::vector<__nv_bfloat16> p(buf.count, bf16_qnan());
    buf.upload(p);
    auto rb = buf.download();
    for (size_t i = 0; i < rb.size(); ++i) {
        if (!std::isnan(bf16_to_f(rb[i]))) {
            std::fprintf(stderr, "FATAL: BF16 qNaN poison failed to land at %zu\n", i);
            std::exit(1);
        }
    }
}

static void poison_f32_qnan_and_verify(GuardedBuf<float>& buf) {
    std::vector<float> p(buf.count, std::numeric_limits<float>::quiet_NaN());
    buf.upload(p);
    auto rb = buf.download();
    for (size_t i = 0; i < rb.size(); ++i) {
        if (!std::isnan(rb[i])) {
            std::fprintf(stderr, "FATAL: FP32 qNaN poison failed to land at %zu\n", i);
            std::exit(1);
        }
    }
}

static void zero_buf_f32(GuardedBuf<float>& buf) {
    std::vector<float> z(buf.count, 0.0f);
    buf.upload(z);
}

static void zero_buf_bf16(GuardedBuf<__nv_bfloat16>& buf) {
    std::vector<__nv_bfloat16> z(buf.count, f32_to_bf16(0.0f));
    buf.upload(z);
}

static void test_inpaint_blend_spatial(cudaStream_t s, bool quick) {
    Rng rng(0x10101u);
    const int32_t c = quick ? 4 : 16;
    const int32_t hw = quick ? 259 : 4099;
    const int64_t total = static_cast<int64_t>(c) * hw;

    std::vector<float> h_xn(total), h_kn(total), h_m(hw);
    for (auto& v : h_xn) v = rng.uniform(-2.0f, 2.0f);
    for (auto& v : h_kn) v = rng.uniform(-2.0f, 2.0f);
    for (int32_t p = 0; p < hw; ++p) h_m[p] = rng.uniform(-0.1f, 1.1f);
    h_m[0] = 0.0f;
    h_m[1] = 1.0f;

    GuardedBuf<float> dxn(total), dkn(total), dm(hw), dout(total);
    dxn.upload(h_xn);
    dkn.upload(h_kn);
    dm.upload(h_m);
    dout.poison_and_verify();

    const bool arg_ok =
        es_diff_inpaint_blend_spatial_f32(nullptr, dkn.cptr(), dm.cptr(), dout.ptr(), c, hw, 0, 0.f, 1.f, 0.f, 0.f, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG &&
        es_diff_inpaint_blend_spatial_f32(dxn.cptr(), dkn.cptr(), dm.cptr(), dout.ptr(), c, 0, 0, 0.f, 1.f, 0.f, 0.f, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG &&
        es_diff_inpaint_blend_spatial_f32(dxn.cptr(), dkn.cptr(), dm.cptr(), dout.ptr(), c, hw, 1, 1.5f, 1.f, 0.f, 0.f, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG &&
        es_diff_inpaint_blend_spatial_f32(dxn.cptr(), dkn.cptr(), dm.cptr(), dout.ptr(), c, hw, 1, 0.5f, 0.f, 0.f, 0.f, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

    ES_CHECK(es_diff_inpaint_blend_spatial_f32(dxn.cptr(), dkn.cptr(), dm.cptr(), dout.ptr(), c, hw, 0, 0.f, 1.f, 0.f, 0.f, reinterpret_cast<es_stream_t>(s)));
    CUDA_CHECK(cudaStreamSynchronize(s));
    auto h_out = dout.download();
    ErrAcc ea_hard;
    for (int64_t i = 0; i < total; ++i) {
        const double m = static_cast<double>(h_m[i % hw]);
        ea_hard.update(h_out[i], m * h_xn[i] + (1.0 - m) * h_kn[i]);
    }
    const Err e_hard = ea_hard.finish();
    const bool can_hard = dout.verify_canaries("inpaint_blend_spatial_hard");

    const float step_frac = 0.4f;
    const float bias = 1.25f;
    const float k = 6.0f;
    const float pres = 0.5f;
    dout.upload(h_xn);
    ES_CHECK(es_diff_inpaint_blend_spatial_f32(dout.cptr(), dkn.cptr(), dm.cptr(), dout.ptr(), c, hw, 1, step_frac, bias, k, pres, reinterpret_cast<es_stream_t>(s)));
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_out = dout.download();

    const double ctr = std::max(0.1, std::min(0.9, 0.5 + 0.35 * pres * step_frac));
    const double s0 = 1.0 / (1.0 + std::exp(k * ctr));
    const double s1 = 1.0 / (1.0 + std::exp(-k * (1.0 - ctr)));
    const double inv_span = 1.0 / (s1 - s0);
    ErrAcc ea_soft;
    for (int64_t i = 0; i < total; ++i) {
        double m = static_cast<double>(h_m[i % hw]);
        if (m <= 0.0) {
            m = 0.0;
        } else if (m >= 1.0) {
            m = 1.0;
        } else {
            const double r = std::pow(m, bias);
            const double sv = 1.0 / (1.0 + std::exp(-k * (r - ctr)));
            m = std::max(0.0, std::min(1.0, (sv - s0) * inv_span));
        }
        ea_soft.update(h_out[i], m * h_xn[i] + (1.0 - m) * h_kn[i]);
    }
    const Err e_soft = ea_soft.finish();

    // Sabotage negative control: non-finite mask must propagate qNaN.
    std::vector<float> h_m_nan = h_m;
    h_m_nan[hw / 2] = std::numeric_limits<float>::quiet_NaN();
    dm.upload(h_m_nan);
    dout.poison_and_verify();
    ES_CHECK(es_diff_inpaint_blend_spatial_f32(dxn.cptr(), dkn.cptr(), dm.cptr(), dout.ptr(), c, hw, 1, step_frac, bias, k, pres, reinterpret_cast<es_stream_t>(s)));
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_out = dout.download();
    const bool sab_nan_propagated = std::isnan(h_out[hw / 2]) && std::isfinite(h_out[0]);
    dm.upload(h_m);

    const double bytes_moved = static_cast<double>(total * 3 + hw) * sizeof(float);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes_moved, [&]() {
        ES_CHECK(es_diff_inpaint_blend_spatial_f32(dxn.cptr(), dkn.cptr(), dm.cptr(), dout.ptr(), c, hw, 1, step_frac, bias, k, pres, reinterpret_cast<es_stream_t>(s)));
    });
    const bool ok = arg_ok && can_hard && dout.verify_canaries("inpaint_blend_spatial_soft") &&
                    sab_nan_propagated && !e_hard.has_nan_inf && !e_soft.has_nan_inf &&
                    e_hard.max_abs < 1e-5 && e_soft.max_abs < 1e-5;
    report_roofline("inpaint_blend_spatial_f32", ok, e_soft, 1e-5, 1e-5, rm, "mem-bound",
                    sab_nan_propagated ? "nan_sab=1" : "nan_sab=0");
}

static void test_lora_apply_checked(cudaStream_t s, bool quick) {
    Rng rng(0x20202u);
    auto run_case = [&](int32_t rows, int32_t in_dim, int32_t out_dim, int32_t rank, float scale, const char* tag) {
        const size_t x_n = static_cast<size_t>(rows) * in_dim;
        const size_t a_n = static_cast<size_t>(rank) * in_dim;
        const size_t b_n = static_cast<size_t>(out_dim) * rank;
        const size_t o_n = static_cast<size_t>(rows) * out_dim;
        const size_t tmp_bytes = static_cast<size_t>(rows) * rank * sizeof(float);

        std::vector<__nv_bfloat16> h_x(x_n), h_a(a_n), h_b(b_n), h_base(o_n);
        for (auto& v : h_x) v = f32_to_bf16(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_a) v = f32_to_bf16(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_b) v = f32_to_bf16(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_base) v = f32_to_bf16(rng.uniform(-0.5f, 0.5f));

        GuardedBuf<__nv_bfloat16> dx(x_n), da(a_n), db(b_n), dout(o_n);
        GuardedBuf<uint8_t> dtmp(tmp_bytes);
        dx.upload(h_x);
        da.upload(h_a);
        db.upload(h_b);
        dout.upload(h_base);
        dtmp.poison_and_verify();

        // Sabotage negative control: undersized tmp_rank_bytes must be rejected fail-closed.
        const bool sab_short_buf =
            es_diff_lora_apply_bf16_checked(
                dx.cptr(), dout.ptr(), da.cptr(), db.cptr(),
                dtmp.ptr(), tmp_bytes - 1, rows, in_dim, out_dim, rank, scale, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_null =
            es_diff_lora_apply_bf16_checked(
                dx.cptr(), dout.ptr(), da.cptr(), db.cptr(),
                nullptr, tmp_bytes, rows, in_dim, out_dim, rank, scale, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

        ES_CHECK(es_diff_lora_apply_bf16_checked(
            dx.cptr(), dout.ptr(), da.cptr(), db.cptr(),
            dtmp.ptr(), tmp_bytes, rows, in_dim, out_dim, rank, scale, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto h_out = dout.download();

        ErrAcc ea;
        std::vector<double> mid(rank, 0.0);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t k = 0; k < rank; ++k) {
                double acc = 0.0;
                for (int32_t j = 0; j < in_dim; ++j) {
                    acc += bf16_to_d(h_x[r * in_dim + j]) * bf16_to_d(h_a[k * in_dim + j]);
                }
                mid[k] = acc;
            }
            for (int32_t o = 0; o < out_dim; ++o) {
                double acc = 0.0;
                for (int32_t k = 0; k < rank; ++k) {
                    acc += mid[k] * bf16_to_d(h_b[o * rank + k]);
                }
                ea.update(bf16_to_d(h_out[r * out_dim + o]), bf16_to_d(h_base[r * out_dim + o]) + scale * acc);
            }
        }
        const Err err = ea.finish();
        const bool can_ok = dout.verify_canaries(tag) && dtmp.verify_canaries(tag);

        // NaN poison propagation check: beta=1.0 accumulates into poisoned output -> qNaN preserved.
        poison_bf16_qnan_and_verify(dout);
        ES_CHECK(es_diff_lora_apply_bf16_checked(
            dx.cptr(), dout.ptr(), da.cptr(), db.cptr(),
            dtmp.ptr(), tmp_bytes, rows, in_dim, out_dim, rank, scale, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        h_out = dout.download();
        bool nan_prop = true;
        for (auto v : h_out) {
            if (!std::isnan(bf16_to_f(v))) { nan_prop = false; break; }
        }

        const bool ok = sab_short_buf && sab_null && can_ok && nan_prop && !err.has_nan_inf && err.rel_l2 < 2e-2;
        report(tag, ok, err, 0.2, 2e-2, sab_short_buf ? "short_sab=1 nan_prop=1" : "short_sab=0");
    };

    run_case(7, 48, 32, 8, 0.25f, "lora_apply_bf16_checked_small");
    run_case(quick ? 32 : 64, 64, 64, 16, 0.5f, "lora_apply_bf16_checked_tc");

    const int32_t r = 64, d = 64, k = 16;
    GuardedBuf<__nv_bfloat16> dx(r * d), da(k * d), db(d * k), dout(r * d);
    GuardedBuf<uint8_t> dtmp(r * k * sizeof(float));
    zero_buf_bf16(dx);
    zero_buf_bf16(da);
    zero_buf_bf16(db);
    zero_buf_bf16(dout);
    const double bytes_moved = static_cast<double>(r * d * 2 + k * d + d * k + r * k * 2) * sizeof(__nv_bfloat16);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes_moved, [&]() {
        ES_CHECK(es_diff_lora_apply_bf16_checked(dx.cptr(), dout.ptr(), da.cptr(), db.cptr(), dtmp.ptr(), r * k * sizeof(float), r, d, d, k, 0.5f, reinterpret_cast<es_stream_t>(s)));
    });
    Err zero_e;
    report_roofline("lora_apply_bf16_checked_roofline", true, zero_e, 1e-2, 1e-2, rm, "tc-gemm");
}

static void test_rel_l1_delta(cudaStream_t s, bool quick) {
    Rng rng(0x30303u);
    auto run_case = [&](int64_t n, bool use_multi_cta, const char* tag) {
        std::vector<float> h_curr(n), h_prev(n);
        double ref_d = 0.0;
        double ref_p = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            h_curr[i] = rng.uniform(-1.5f, 1.5f);
            h_prev[i] = rng.uniform(-1.5f, 1.5f);
            ref_d += std::fabs(static_cast<double>(h_curr[i]) - static_cast<double>(h_prev[i]));
            ref_p += std::fabs(static_cast<double>(h_prev[i]));
        }
        const double eps = 1e-6;
        const double ref = ref_d / (ref_p + eps);

        GuardedBuf<float> dc(n), dp(n), dout(1);
        GuardedBuf<double> dtmp(2);
        dc.upload(h_curr);
        dp.upload(h_prev);
        dout.poison_and_verify();

        ES_CHECK(es_diff_rel_l1_delta_f32(
            dc.cptr(), dp.cptr(), n, eps, dout.ptr(),
            use_multi_cta ? dtmp.ptr() : nullptr, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto h_out = dout.download();
        Err e;
        e.max_abs = std::fabs(static_cast<double>(h_out[0]) - ref);
        e.rel_l2 = e.max_abs / (std::fabs(ref) + 1e-24);
        e.has_nan_inf = !std::isfinite(h_out[0]);

        // Sabotage negative control: inject NaN at tail element -> output must be qNaN.
        h_curr[n - 1] = std::numeric_limits<float>::quiet_NaN();
        dc.upload(h_curr);
        zero_buf_f32(dout);
        ES_CHECK(es_diff_rel_l1_delta_f32(
            dc.cptr(), dp.cptr(), n, eps, dout.ptr(),
            use_multi_cta ? dtmp.ptr() : nullptr, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        h_out = dout.download();
        const bool sab_nan_ok = std::isnan(h_out[0]);

        const bool arg_ok =
            es_diff_rel_l1_delta_f32(nullptr, dp.cptr(), n, eps, dout.ptr(), nullptr, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG &&
            es_diff_rel_l1_delta_f32(dc.cptr(), dp.cptr(), 0, eps, dout.ptr(), nullptr, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG &&
            es_diff_rel_l1_delta_f32(dc.cptr(), dp.cptr(), n, 0.0, dout.ptr(), nullptr, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

        const bool ok = arg_ok && sab_nan_ok && dout.verify_canaries(tag) && dtmp.verify_canaries(tag) &&
                        !e.has_nan_inf && e.max_abs < 1e-5;
        report(tag, ok, e, 1e-5, 1e-5, sab_nan_ok ? "nan_sab=1" : "nan_sab=0");
    };

    run_case(1027, false, "rel_l1_delta_single_cta");
    // n > 65536 forces the multi-CTA accum + <<<1, 32>>> finalize kernel path.
    const int64_t big_n = quick ? 131075 : 262147;
    run_case(big_n, true, "rel_l1_delta_multi_cta");

    GuardedBuf<float> dc(big_n), dp(big_n), dout(1);
    GuardedBuf<double> dtmp(2);
    zero_buf_f32(dc);
    zero_buf_f32(dp);
    const double bytes_moved = static_cast<double>(big_n * 2) * sizeof(float);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes_moved, [&]() {
        ES_CHECK(es_diff_rel_l1_delta_f32(dc.cptr(), dp.cptr(), big_n, 1e-6, dout.ptr(), dtmp.ptr(), reinterpret_cast<es_stream_t>(s)));
    });
    Err zero_e;
    report_roofline("rel_l1_delta_f32_roofline", true, zero_e, 1e-5, 1e-5, rm, "mem-bound");
}

static void test_resize_nchw_bilinear(cudaStream_t s, bool quick) {
    Rng rng(0x40404u);
    const int32_t c = 4;
    const int32_t sh = quick ? 17 : 33;
    const int32_t sw = quick ? 23 : 41;
    const int32_t dh = quick ? 35 : 67;
    const int32_t dw = quick ? 13 : 29;
    const size_t src_n = static_cast<size_t>(c) * sh * sw;
    const size_t dst_n = static_cast<size_t>(c) * dh * dw;

    std::vector<float> h_src(src_n);
    for (auto& v : h_src) v = rng.uniform(-3.0f, 3.0f);

    GuardedBuf<float> dsrc(src_n), ddst(dst_n);
    dsrc.upload(h_src);
    ddst.poison_and_verify();

    // Sabotage negative control: in-place resize with mismatched dims must fail closed.
    const bool sab_alias =
        es_diff_resize_nchw_bilinear_f32(dsrc.cptr(), dsrc.ptr(), c, sh, sw, dh, dw, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
    const bool ok_noop =
        es_diff_resize_nchw_bilinear_f32(dsrc.cptr(), dsrc.ptr(), c, sh, sw, sh, sw, reinterpret_cast<es_stream_t>(s)) == ES_OK;

    ES_CHECK(es_diff_resize_nchw_bilinear_f32(dsrc.cptr(), ddst.ptr(), c, sh, sw, dh, dw, reinterpret_cast<es_stream_t>(s)));
    CUDA_CHECK(cudaStreamSynchronize(s));
    auto h_dst = ddst.download();

    const double sy = (dh > 1) ? (static_cast<double>(sh - 1) / static_cast<double>(dh - 1)) : 0.0;
    const double sx = (dw > 1) ? (static_cast<double>(sw - 1) / static_cast<double>(dw - 1)) : 0.0;
    ErrAcc ea;
    for (int32_t ch = 0; ch < c; ++ch) {
        for (int32_t y = 0; y < dh; ++y) {
            const double fy = y * sy;
            const int32_t y0 = static_cast<int32_t>(std::floor(fy));
            const int32_t y1 = std::min(y0 + 1, sh - 1);
            const double wy = fy - y0;
            for (int32_t x = 0; x < dw; ++x) {
                const double fx = x * sx;
                const int32_t x0 = static_cast<int32_t>(std::floor(fx));
                const int32_t x1 = std::min(x0 + 1, sw - 1);
                const double wx = fx - x0;
                const float* sp = h_src.data() + static_cast<size_t>(ch) * sh * sw;
                const double v00 = sp[y0 * sw + x0];
                const double v01 = sp[y0 * sw + x1];
                const double v10 = sp[y1 * sw + x0];
                const double v11 = sp[y1 * sw + x1];
                const double top = v00 + (v01 - v00) * wx;
                const double bot = v10 + (v11 - v10) * wx;
                ea.update(h_dst[(static_cast<size_t>(ch) * dh + y) * dw + x], top + (bot - top) * wy);
            }
        }
    }
    const Err err = ea.finish();
    const double bytes_moved = static_cast<double>(src_n + dst_n) * sizeof(float);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes_moved, [&]() {
        ES_CHECK(es_diff_resize_nchw_bilinear_f32(dsrc.cptr(), ddst.ptr(), c, sh, sw, dh, dw, reinterpret_cast<es_stream_t>(s)));
    });
    const bool ok = sab_alias && ok_noop && ddst.verify_canaries("resize_nchw_bilinear_f32") &&
                    !err.has_nan_inf && err.max_abs < 1e-5;
    report_roofline("resize_nchw_bilinear_f32", ok, err, 1e-5, 1e-5, rm, "mem-bound",
                    sab_alias ? "alias_sab=1" : "alias_sab=0");
}

static void test_spectral_balance(cudaStream_t s, bool quick) {
    Rng rng(0x50505u);
    const int32_t b_ch = 4, s_ch = 4;
    const int32_t h = quick ? 19 : 35;
    const int32_t w = quick ? 21 : 37;
    const size_t bn = static_cast<size_t>(b_ch) * h * w;
    const size_t sn = static_cast<size_t>(s_ch) * h * w;
    const float b_gain = 1.3f, s_gain = 0.7f;

    std::vector<__nv_bfloat16> h_b(bn), h_s(sn);
    for (auto& v : h_b) v = f32_to_bf16(rng.uniform(-2.0f, 2.0f));
    for (auto& v : h_s) v = f32_to_bf16(rng.uniform(-2.0f, 2.0f));

    GuardedBuf<__nv_bfloat16> db(bn), ds(sn), dso(sn);
    db.upload(h_b);
    ds.upload(h_s);
    poison_bf16_qnan_and_verify(dso);

    // Sabotage negative controls: in-place skip and negative gain must be rejected fail-closed.
    const bool sab_skip_alias =
        es_diff_spectral_balance_bf16(nullptr, nullptr, 0, ds.cptr(), ds.ptr(), s_ch, h, w, b_gain, s_gain, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
    const bool sab_neg_gain =
        es_diff_spectral_balance_bf16(db.cptr(), db.ptr(), b_ch, nullptr, nullptr, 0, h, w, -1.0f, s_gain, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

    ES_CHECK(es_diff_spectral_balance_bf16(db.cptr(), db.ptr(), b_ch, ds.cptr(), dso.ptr(), s_ch, h, w, b_gain, s_gain, reinterpret_cast<es_stream_t>(s)));
    CUDA_CHECK(cudaStreamSynchronize(s));
    auto h_bo = db.download();
    auto h_so = dso.download();

    ErrAcc eab, eas;
    const int64_t hw = static_cast<int64_t>(h) * w;
    for (size_t i = 0; i < bn; ++i) {
        const double x = bf16_to_d(h_b[i]);
        const double ref = (i < static_cast<size_t>((b_ch / 2) * hw)) ? (x * b_gain) : x;
        eab.update(bf16_to_d(h_bo[i]), ref);
    }
    auto sample_rep = [&](int32_t ch, int32_t y, int32_t x) -> double {
        const int32_t cy = std::max(0, std::min(h - 1, y));
        const int32_t cx = std::max(0, std::min(w - 1, x));
        return bf16_to_d(h_s[(static_cast<size_t>(ch) * h + cy) * w + cx]);
    };
    for (int32_t ch = 0; ch < s_ch; ++ch) {
        for (int32_t y = 0; y < h; ++y) {
            for (int32_t x = 0; x < w; ++x) {
                double low = 0.0;
                const double wy[3] = {0.25, 0.5, 0.25};
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const double row = 0.25 * sample_rep(ch, y + dy, x - 1) +
                                       0.5 * sample_rep(ch, y + dy, x) +
                                       0.25 * sample_rep(ch, y + dy, x + 1);
                    low += wy[dy + 1] * row;
                }
                const double orig = sample_rep(ch, y, x);
                eas.update(bf16_to_d(h_so[(static_cast<size_t>(ch) * h + y) * w + x]),
                           s_gain * low + (orig - low));
            }
        }
    }
    const Err eb = eab.finish();
    const Err es = eas.finish();
    const double bytes_moved = static_cast<double>(bn * 2 + sn * 2) * sizeof(__nv_bfloat16);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes_moved, [&]() {
        ES_CHECK(es_diff_spectral_balance_bf16(db.cptr(), db.ptr(), b_ch, ds.cptr(), dso.ptr(), s_ch, h, w, b_gain, s_gain, reinterpret_cast<es_stream_t>(s)));
    });
    const bool ok = sab_skip_alias && sab_neg_gain &&
                    db.verify_canaries("spectral_balance_b") && dso.verify_canaries("spectral_balance_s") &&
                    !eb.has_nan_inf && !es.has_nan_inf && eb.max_abs < 2e-2 && es.max_abs < 2e-2;
    report_roofline("spectral_balance_bf16", ok, es, 2e-2, 2e-2, rm, "mem-bound",
                    (sab_skip_alias && sab_neg_gain) ? "alias_sab=1 neg_sab=1" : "sab=0");
}

static void test_swiglu_strided(cudaStream_t s, bool quick) {
    Rng rng(0x60606u);
    auto run_case = [&](int32_t rows, int32_t row_stride, int32_t gate_off, int32_t up_off, int32_t inter_dim, int32_t use_gelu, const char* tag) {
        const size_t in_n = static_cast<size_t>(rows) * row_stride;
        const size_t out_n = static_cast<size_t>(rows) * inter_dim;
        std::vector<__nv_bfloat16> h_in(in_n);
        for (auto& v : h_in) v = f32_to_bf16(rng.uniform(-3.0f, 3.0f));

        GuardedBuf<__nv_bfloat16> din(in_n), dout(out_n);
        din.upload(h_in);
        poison_bf16_qnan_and_verify(dout);

        const bool sab_alias =
            es_diff_swiglu_strided_bf16(din.cptr(), row_stride, gate_off, up_off, din.ptr(), rows, inter_dim, use_gelu, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_oob =
            es_diff_swiglu_strided_bf16(din.cptr(), row_stride, row_stride - inter_dim + 1, up_off, dout.ptr(), rows, inter_dim, use_gelu, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

        ES_CHECK(es_diff_swiglu_strided_bf16(din.cptr(), row_stride, gate_off, up_off, dout.ptr(), rows, inter_dim, use_gelu, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto h_out = dout.download();

        ErrAcc ea;
        for (int32_t r = 0; r < rows; ++r) {
            const size_t base = static_cast<size_t>(r) * row_stride;
            for (int32_t d = 0; d < inter_dim; ++d) {
                const double g = bf16_to_d(h_in[base + gate_off + d]);
                const double u = bf16_to_d(h_in[base + up_off + d]);
                const double act = use_gelu ? ref_gelu_tanh(g) : ref_silu(g);
                ea.update(bf16_to_d(h_out[static_cast<size_t>(r) * inter_dim + d]), act * u);
            }
        }
        const Err err = ea.finish();
        const bool ok = sab_alias && sab_oob && dout.verify_canaries(tag) && !err.has_nan_inf && err.rel_l2 < 1e-2;
        report(tag, ok, err, 0.2, 1e-2, (sab_oob && sab_alias) ? "oob_sab=1 alias_sab=1" : "sab=0");
    };

    const int32_t rows = quick ? 32 : 128;
    run_case(rows, 512, 0, 256, 256, 0, "swiglu_strided_bf16_silu_vec8");
    run_case(rows, 512, 128, 384, 128, 1, "swiglu_strided_bf16_gelu_vec8");
    run_case(17, 73, 5, 39, 31, 0, "swiglu_strided_bf16_scalar_tail");

    GuardedBuf<__nv_bfloat16> din(static_cast<size_t>(rows) * 512), dout(static_cast<size_t>(rows) * 256);
    zero_buf_bf16(din);
    const double bytes_moved = static_cast<double>(rows) * (256 * 3) * sizeof(__nv_bfloat16);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes_moved, [&]() {
        ES_CHECK(es_diff_swiglu_strided_bf16(din.cptr(), 512, 0, 256, dout.ptr(), rows, 256, 0, reinterpret_cast<es_stream_t>(s)));
    });
    Err zero_e;
    report_roofline("swiglu_strided_bf16_roofline", true, zero_e, 1e-2, 1e-2, rm, "mem-bound");
}

static void test_scatter_kv_pair(cudaStream_t s, bool quick) {
    Rng rng(0x5CA77E20u);
    auto run_case = [&](int64_t pref_elems, int64_t batch_stride, int64_t img_elems, const char* tag) {
        const int64_t dst_cond_off = pref_elems;
        const int64_t dst_unc_off = batch_stride + pref_elems;
        const size_t dst_total = static_cast<size_t>(dst_unc_off + img_elems + 16);

        GuardedBuf<__nv_bfloat16> k_dst(dst_total), v_dst(dst_total);
        GuardedBuf<__nv_bfloat16> k_cond(img_elems), v_cond(img_elems);
        GuardedBuf<__nv_bfloat16> k_unc(img_elems), v_unc(img_elems);
        poison_bf16_qnan_and_verify(k_dst);
        poison_bf16_qnan_and_verify(v_dst);

        std::vector<__nv_bfloat16> hkc(img_elems), hvc(img_elems), hku(img_elems), hvu(img_elems);
        for (int64_t i = 0; i < img_elems; ++i) {
            hkc[i] = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
            hvc[i] = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
            hku[i] = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
            hvu[i] = f32_to_bf16(rng.uniform(-4.0f, 4.0f));
        }
        k_cond.upload(hkc); v_cond.upload(hvc);
        k_unc.upload(hku);  v_unc.upload(hvu);

        // Sabotage controls: null, negative offset, zero img_elems, dest/dest overlap, dest/src overlap
        const bool sab_null =
            es_diff_scatter_kv_pair_bf16(nullptr, v_dst.ptr(), k_cond.cptr(), v_cond.cptr(), k_unc.cptr(), v_unc.cptr(), dst_cond_off, dst_unc_off, img_elems, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_neg =
            es_diff_scatter_kv_pair_bf16(k_dst.ptr(), v_dst.ptr(), k_cond.cptr(), v_cond.cptr(), k_unc.cptr(), v_unc.cptr(), -1, dst_unc_off, img_elems, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_zero =
            es_diff_scatter_kv_pair_bf16(k_dst.ptr(), v_dst.ptr(), k_cond.cptr(), v_cond.cptr(), k_unc.cptr(), v_unc.cptr(), dst_cond_off, dst_unc_off, 0, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_dd =
            es_diff_scatter_kv_pair_bf16(k_dst.ptr(), v_dst.ptr(), k_cond.cptr(), v_cond.cptr(), k_unc.cptr(), v_unc.cptr(), dst_cond_off, dst_cond_off + 1, img_elems, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_ds =
            es_diff_scatter_kv_pair_bf16(k_dst.ptr(), v_dst.ptr(), k_dst.cptr() + dst_cond_off, v_cond.cptr(), k_unc.cptr(), v_unc.cptr(), dst_cond_off, dst_unc_off, img_elems, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

        ES_CHECK(es_diff_scatter_kv_pair_bf16(
            k_dst.ptr(), v_dst.ptr(), k_cond.cptr(), v_cond.cptr(), k_unc.cptr(), v_unc.cptr(),
            dst_cond_off, dst_unc_off, img_elems, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));

        auto gk = k_dst.download();
        auto gv = v_dst.download();
        size_t mismatches = 0;
        for (int64_t i = 0; i < img_elems; ++i) {
            if (std::memcmp(&gk[dst_cond_off + i], &hkc[i], 2) != 0) ++mismatches;
            if (std::memcmp(&gv[dst_cond_off + i], &hvc[i], 2) != 0) ++mismatches;
            if (std::memcmp(&gk[dst_unc_off + i], &hku[i], 2) != 0) ++mismatches;
            if (std::memcmp(&gv[dst_unc_off + i], &hvu[i], 2) != 0) ++mismatches;
        }
        // Prefix bytes outside scattered spans must remain qNaN poison (no clobber).
        bool poison_intact = true;
        for (int64_t i = 0; i < dst_cond_off; ++i) {
            if (!std::isnan(bf16_to_f(gk[i])) || !std::isnan(bf16_to_f(gv[i]))) poison_intact = false;
        }
        const bool ok_can = k_dst.verify_canaries(tag) && v_dst.verify_canaries(tag);
        const bool sab_ok = sab_null && sab_neg && sab_zero && sab_dd && sab_ds;
        Err e;
        e.max_abs = static_cast<double>(mismatches);
        e.rel_l2 = static_cast<double>(mismatches);
        report(tag, sab_ok && ok_can && poison_intact && mismatches == 0, e, 0.0, 0.0,
               sab_ok && poison_intact ? "bit_exact=1 sab=1" : "fail");
    };

    const int64_t img_n = quick ? (4096 * 8 + 5) : (4096 * 64 + 3);
    run_case(128, 4096 * 128, img_n, "scatter_kv_pair_bf16_vec8_tail");
    run_case(3, 1000, 173, "scatter_kv_pair_bf16_scalar_unaligned");

    // Also verify contiguous non-overlapping source buffer (matches gpu_qwen_dit.v layout).
    const int64_t blk = 4096;
    GuardedBuf<__nv_bfloat16> k_src(blk * 2), v_src(blk * 2);
    GuardedBuf<__nv_bfloat16> k_dst(blk * 4), v_dst(blk * 4);
    zero_buf_bf16(k_src); zero_buf_bf16(v_src);
    poison_bf16_qnan_and_verify(k_dst); poison_bf16_qnan_and_verify(v_dst);
    const bool contig_ok = es_diff_scatter_kv_pair_bf16(
        k_dst.ptr(), v_dst.ptr(), k_src.cptr(), v_src.cptr(),
        k_src.cptr() + blk, v_src.cptr() + blk, 0, blk * 2, blk, reinterpret_cast<es_stream_t>(s)) == ES_OK;
    CUDA_CHECK(cudaStreamSynchronize(s));
    Err ce;
    report("scatter_kv_pair_bf16_contig_src", contig_ok && k_dst.verify_canaries("contig_k") && v_dst.verify_canaries("contig_v"),
           ce, 0.0, 0.0, "contig_src=1");

    const int64_t rf_n = quick ? 262144 : 1048576;
    GuardedBuf<__nv_bfloat16> rk_d(rf_n * 2), rv_d(rf_n * 2), rk_c(rf_n), rv_c(rf_n), rk_u(rf_n), rv_u(rf_n);
    zero_buf_bf16(rk_c);
    zero_buf_bf16(rv_c);
    zero_buf_bf16(rk_u);
    zero_buf_bf16(rv_u);
    const double bytes_moved = static_cast<double>(rf_n) * 8.0 * sizeof(__nv_bfloat16);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes_moved, [&]() {
        ES_CHECK(es_diff_scatter_kv_pair_bf16(rk_d.ptr(), rv_d.ptr(), rk_c.cptr(), rv_c.cptr(),
                                              rk_u.cptr(), rv_u.cptr(), 0, rf_n, rf_n, reinterpret_cast<es_stream_t>(s)));
    });
    Err ze;
    report_roofline("scatter_kv_pair_bf16_roofline", true, ze, 0.0, 0.0, rm, "mem-bound");
}

static void test_pack_control_129(cudaStream_t s, bool quick) {
    Rng rng(0x129C7120u);
    constexpr int32_t kZ = 64;
    constexpr int32_t kOutCh = 129;

    auto run_case = [&](int32_t hw, bool use_mask, bool use_init, const char* tag) {
        GuardedBuf<__nv_bfloat16> d_ctrl(static_cast<size_t>(kZ) * hw);
        GuardedBuf<float> d_mask(hw);
        GuardedBuf<__nv_bfloat16> d_init(static_cast<size_t>(kZ) * hw);
        GuardedBuf<__nv_bfloat16> d_out(static_cast<size_t>(hw) * kOutCh);
        poison_bf16_qnan_and_verify(d_out);

        std::vector<__nv_bfloat16> h_ctrl(static_cast<size_t>(kZ) * hw);
        std::vector<float> h_mask(hw, 0.0f);
        std::vector<__nv_bfloat16> h_init(static_cast<size_t>(kZ) * hw);
        for (size_t i = 0; i < h_ctrl.size(); ++i) {
            h_ctrl[i] = f32_to_bf16(rng.uniform(-3.0f, 3.0f));
            h_init[i] = f32_to_bf16(rng.uniform(-3.0f, 3.0f));
        }
        for (int32_t t = 0; t < hw; ++t) {
            h_mask[t] = rng.uniform(0.0f, 1.0f);
        }
        d_ctrl.upload(h_ctrl);
        if (use_mask) d_mask.upload(h_mask);
        if (use_init) d_init.upload(h_init);

        const float* p_mask = use_mask ? d_mask.cptr() : nullptr;
        const void* p_init = use_init ? d_init.cptr() : nullptr;

        const bool sab_z =
            es_diff_pack_control_129_bf16(d_ctrl.cptr(), p_mask, p_init, d_out.ptr(), 32, hw, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_hw =
            es_diff_pack_control_129_bf16(d_ctrl.cptr(), p_mask, p_init, d_out.ptr(), kZ, 0, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_alias =
            es_diff_pack_control_129_bf16(d_ctrl.cptr(), p_mask, p_init, d_ctrl.ptr(), kZ, hw, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

        ES_CHECK(es_diff_pack_control_129_bf16(d_ctrl.cptr(), p_mask, p_init, d_out.ptr(), kZ, hw, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto h_out = d_out.download();

        ErrAcc ea;
        bool exact_ch64_ok = true;
        for (int32_t t = 0; t < hw; ++t) {
            const double keep = use_mask ? (1.0 - static_cast<double>(h_mask[t])) : (use_init ? 1.0 : 0.0);
            const size_t base = static_cast<size_t>(t) * kOutCh;
            for (int32_t c = 0; c < kZ; ++c) {
                const double exp_c = bf16_to_d(h_ctrl[static_cast<size_t>(c) * hw + t]);
                ea.update(bf16_to_d(h_out[base + c]), exp_c);
            }
            const double got_ch64 = bf16_to_d(h_out[base + 64]);
            if (!use_mask && got_ch64 != keep) exact_ch64_ok = false;
            ea.update(got_ch64, keep);
            for (int32_t c = 0; c < kZ; ++c) {
                const double exp_i = use_init ? (bf16_to_d(h_init[static_cast<size_t>(c) * hw + t]) * keep) : 0.0;
                ea.update(bf16_to_d(h_out[base + 65 + c]), exp_i);
            }
        }
        const Err err = ea.finish();
        const bool sab_ok = sab_z && sab_hw && sab_alias;
        const bool ok = sab_ok && exact_ch64_ok && d_out.verify_canaries(tag) && !err.has_nan_inf && err.rel_l2 < 1e-2;
        report(tag, ok, err, 0.05, 1e-2, (sab_ok && exact_ch64_ok) ? "sab=1" : "sab=0");
    };

    const int32_t hw = quick ? 257 : 1024;
    run_case(hw, true, true, "pack_control_129_bf16_masked_init");
    run_case(hw, false, true, "pack_control_129_bf16_nomask_init");
    run_case(hw, false, false, "pack_control_129_bf16_ctrl_only");
    run_case(17, true, false, "pack_control_129_bf16_masked_noinit");

    // Sabotage: negative, >1.0, and NaN mask values must poison all 129 channels of those tokens.
    {
        constexpr int32_t kHwBad = 5;
        GuardedBuf<__nv_bfloat16> d_ctrl(static_cast<size_t>(kZ) * kHwBad);
        GuardedBuf<float> d_mask(kHwBad);
        GuardedBuf<__nv_bfloat16> d_init(static_cast<size_t>(kZ) * kHwBad);
        GuardedBuf<__nv_bfloat16> d_out(static_cast<size_t>(kHwBad) * kOutCh);
        zero_buf_bf16(d_ctrl); zero_buf_bf16(d_init);
        std::vector<float> bad_m = {0.25f, -0.01f, 1.01f, std::numeric_limits<float>::quiet_NaN(), 0.75f};
        d_mask.upload(bad_m);
        ES_CHECK(es_diff_pack_control_129_bf16(d_ctrl.cptr(), d_mask.cptr(), d_init.cptr(), d_out.ptr(), kZ, kHwBad, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto ho = d_out.download();
        bool bad_ok = true;
        for (int32_t t = 0; t < kHwBad; ++t) {
            const bool expect_nan = (t == 1 || t == 2 || t == 3);
            for (int32_t c = 0; c < kOutCh; ++c) {
                const bool is_n = std::isnan(bf16_to_f(ho[static_cast<size_t>(t) * kOutCh + c]));
                if (is_n != expect_nan) bad_ok = false;
            }
        }
        Err be;
        report("pack_control_129_bf16_bad_mask_qnan", bad_ok && d_out.verify_canaries("bad_mask"), be, 0.0, 0.0,
               bad_ok ? "oob_neg_nan=qnan" : "fail");
    }

    const int32_t rhw = quick ? 1024 : 4096;
    GuardedBuf<__nv_bfloat16> rc(static_cast<size_t>(kZ) * rhw), ri(static_cast<size_t>(kZ) * rhw), ro(static_cast<size_t>(rhw) * kOutCh);
    GuardedBuf<float> rm_buf(rhw);
    zero_buf_bf16(rc);
    zero_buf_bf16(ri);
    zero_buf_f32(rm_buf);
    const double bytes = static_cast<double>(rhw) * (kZ * 2 + kOutCh) * sizeof(__nv_bfloat16) + rhw * sizeof(float);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes, [&]() {
        ES_CHECK(es_diff_pack_control_129_bf16(rc.cptr(), rm_buf.cptr(), ri.cptr(), ro.ptr(), kZ, rhw, reinterpret_cast<es_stream_t>(s)));
    });
    Err ze;
    report_roofline("pack_control_129_bf16_roofline", true, ze, 0.05, 1e-2, rm, "mem-bound");
}

// Reference FP64 FeatureForecastCache matching src/diffusion/guidance_attn_cache.v:908-1040.
static void ref_feature_forecast(
    const std::vector<int>& steps,
    const std::vector<std::vector<double>>& feats,
    int max_order,
    int target_step,
    std::vector<double>& out_vals)
{
    const int n = static_cast<int>(steps.size());
    const int p = n - 1;
    const size_t dim = feats[0].size();
    out_vals.assign(dim, 0.0);
    std::vector<double> nodes(n), shifts(n), tbl(n), newton_a(n), power_c(n);
    for (int k = 0; k < n; ++k) {
        nodes[k] = static_cast<double>(steps[n - 1 - k]);
        shifts[k] = nodes[0] - nodes[k];
    }
    const double delta = static_cast<double>(target_step - steps.back());
    (void)max_order;
    for (size_t d = 0; d < dim; ++d) {
        for (int k = 0; k < n; ++k) tbl[k] = feats[n - 1 - k][d];
        newton_a[0] = tbl[0];
        for (int j = 1; j < n; ++j) {
            for (int k = 0; k < n - j; ++k) {
                tbl[k] = (tbl[k] - tbl[k + 1]) / (nodes[k] - nodes[k + j]);
            }
            newton_a[j] = tbl[0];
        }
        std::fill(power_c.begin(), power_c.end(), 0.0);
        power_c[0] = newton_a[p];
        for (int k = p - 1; k >= 0; --k) {
            const double dk = shifts[k];
            for (int m = p; m >= 1; --m) power_c[m] = power_c[m - 1] + dk * power_c[m];
            power_c[0] = newton_a[k] + dk * power_c[0];
        }
        double acc = 0.0, pow_d = 1.0, fact = 1.0;
        for (int m = 0; m < n; ++m) {
            const double deriv = power_c[m] * fact;
            acc += (deriv / fact) * pow_d;
            pow_d *= delta;
            fact *= static_cast<double>(m + 1);
        }
        out_vals[d] = acc;
    }
}

static void test_taylorseer(cudaStream_t s, bool quick) {
    Rng rng(0x7A710255u);
    const int64_t n = quick ? 257 : 4096;

    // Exact multi-keyframe parity against FeatureForecastCache for max_order=1..4 across
    // power-of-two and non-power-of-two step gaps (1, 2, 3, 5) validating hoisted reciprocals.
    const int case_orders[] = {1, 2, 3, 4, 4, 4};
    const int case_gaps[] = {2, 3, 1, 2, 3, 5};
    const int num_cases = static_cast<int>(sizeof(case_orders) / sizeof(case_orders[0]));
    for (int ci = 0; ci < num_cases; ++ci) {
        const int max_order = case_orders[ci];
        const int step_gap = case_gaps[ci];
        const int total_kfs = max_order + 3;
        GuardedBuf<float> d_ring(static_cast<size_t>(max_order + 1) * n);
        GuardedBuf<float> d_curr(n), d_out(n);
        zero_buf_f32(d_ring);
        poison_f32_qnan_and_verify(d_out);

        std::vector<int> hist_steps;
        std::vector<std::vector<double>> hist_feats;
        ErrAcc ea;
        bool sab_ok = true;

        for (int kf = 0; kf < total_kfs; ++kf) {
            const int step_idx = kf * step_gap;
            const int eff_ord = std::min(kf, max_order);
            std::vector<float> h_curr(n);
            std::vector<double> h_curr_d(n);
            for (int64_t i = 0; i < n; ++i) {
                // Smooth degree-4 polynomial + gentle noise so derivatives stay well-conditioned.
                const double t = static_cast<double>(step_idx) * 0.15;
                const double a = std::sin(static_cast<double>(i) * 0.13);
                const double b = std::cos(static_cast<double>(i) * 0.07);
                const double val = a * (1.0 + 0.5 * t - 0.25 * t * t + 0.08 * t * t * t) + b * 0.2 * t * t * t * t;
                h_curr[i] = static_cast<float>(val);
                h_curr_d[i] = static_cast<double>(h_curr[i]);
            }
            d_curr.upload(h_curr);
            if (kf == 0) {
                sab_ok &= (es_diff_taylorseer_record_f32(d_curr.cptr(), d_ring.ptr(), -1, step_gap, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG);
                sab_ok &= (es_diff_taylorseer_record_f32(d_curr.cptr(), d_ring.ptr(), 5, step_gap, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG);
                sab_ok &= (es_diff_taylorseer_record_f32(d_curr.cptr(), d_ring.ptr(), 0, 0, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG);
                sab_ok &= (es_diff_taylorseer_record_f32(d_ring.cptr(), d_ring.ptr(), 0, step_gap, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG);
                sab_ok &= (es_diff_taylorseer_forecast_f32(d_ring.cptr(), d_ring.ptr(), 0, 1, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG);
                sab_ok &= (es_diff_taylorseer_forecast_f32(d_ring.cptr(), d_out.ptr(), 0, -1, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG);
            }
            ES_CHECK(es_diff_taylorseer_record_f32(d_curr.cptr(), d_ring.ptr(), eff_ord, step_gap, n, reinterpret_cast<es_stream_t>(s)));
            hist_steps.push_back(step_idx);
            hist_feats.push_back(h_curr_d);
            if (static_cast<int>(hist_steps.size()) > max_order + 1) {
                hist_steps.erase(hist_steps.begin());
                hist_feats.erase(hist_feats.begin());
            }

            for (int delta = 0; delta <= step_gap; ++delta) {
                poison_f32_qnan_and_verify(d_out);
                ES_CHECK(es_diff_taylorseer_forecast_f32(d_ring.cptr(), d_out.ptr(), eff_ord, delta, n, reinterpret_cast<es_stream_t>(s)));
                CUDA_CHECK(cudaStreamSynchronize(s));
                auto h_got = d_out.download();
                std::vector<double> h_ref;
                ref_feature_forecast(hist_steps, hist_feats, max_order, step_idx + delta, h_ref);
                for (int64_t i = 0; i < n; ++i) {
                    ea.update(static_cast<double>(h_got[i]), h_ref[i]);
                }
            }
        }
        const Err err = ea.finish();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "taylorseer_ord%d_gap%d", max_order, step_gap);
        const bool ok = sab_ok && d_ring.verify_canaries(tag) && d_out.verify_canaries(tag) &&
                        !err.has_nan_inf && err.rel_l2 < 1e-4;
        report(tag, ok, err, 5e-4, 1e-4, sab_ok ? "oracle=ffc sab=1" : "sab=0");
    }

    // NaN poison propagation through record -> forecast.
    {
        GuardedBuf<float> d_ring(3 * n), d_curr(n), d_out(n);
        zero_buf_f32(d_ring);
        std::vector<float> hc(n, 1.0f);
        hc[n / 2] = std::numeric_limits<float>::quiet_NaN();
        d_curr.upload(hc);
        ES_CHECK(es_diff_taylorseer_record_f32(d_curr.cptr(), d_ring.ptr(), 2, 2, n, reinterpret_cast<es_stream_t>(s)));
        ES_CHECK(es_diff_taylorseer_forecast_f32(d_ring.cptr(), d_out.ptr(), 2, 1, n, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto ho = d_out.download();
        const bool nan_ok = std::isnan(ho[n / 2]) && std::isfinite(ho[0]);
        Err ne;
        report("taylorseer_nan_poison_prop", nan_ok && d_out.verify_canaries("ts_nan"), ne, 0.0, 0.0,
               nan_ok ? "nan_prop=1" : "fail");
    }

    const int64_t rf_n = quick ? 262144 : 1048576;
    GuardedBuf<float> rr(4 * rf_n), rc(rf_n), ro(rf_n);
    zero_buf_f32(rr); zero_buf_f32(rc);
    const double bytes = static_cast<double>(rf_n) * 5.0 * sizeof(float);
    const RooflineMetrics rm = measure_roofline_stream(s, 2, 10, bytes, [&]() {
        ES_CHECK(es_diff_taylorseer_forecast_f32(rr.cptr(), ro.ptr(), 3, 1, rf_n, reinterpret_cast<es_stream_t>(s)));
    });
    Err ze;
    report_roofline("taylorseer_forecast_f32_roofline", true, ze, 1e-4, 1e-4, rm, "mem-bound");
    (void)rng;
}

static void test_pag_and_cfg_zero_star(cudaStream_t s, bool quick) {
    Rng rng(0xC6F057A2u);

    // 1. PAG combine: CFG+PAG (vec4+tail, unaligned scalar), single-branch (uncond=NULL), in-place, NaN.
    auto run_pag = [&](int64_t n, bool use_cfg, bool inplace, bool unaligned, float cfg_scale, float pag_scale, const char* tag) {
        const size_t pad = unaligned ? 1 : 0;
        GuardedBuf<float> d_c(n + pad), d_u(n + pad), d_p(n + pad), d_o(n + pad);
        std::vector<float> hc(n + pad), hu(n + pad), hp(n + pad);
        for (int64_t i = 0; i < n; ++i) {
            hc[pad + i] = rng.uniform(-3.0f, 3.0f);
            hu[pad + i] = rng.uniform(-3.0f, 3.0f);
            hp[pad + i] = rng.uniform(-3.0f, 3.0f);
        }
        d_c.upload(hc);
        d_u.upload(hu);
        d_p.upload(hp);
        poison_f32_qnan_and_verify(d_o);

        const float* pc = d_c.cptr() + pad;
        const float* pu = use_cfg ? (d_u.cptr() + pad) : nullptr;
        const float* pp = d_p.cptr() + pad;
        float* po = inplace ? (d_c.ptr() + pad) : (d_o.ptr() + pad);

        const bool sab_nan_s =
            es_diff_pag_combine_f32(pc, pu, pp, po, std::numeric_limits<float>::quiet_NaN(), pag_scale, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        const bool sab_part = (n > 2) &&
            es_diff_pag_combine_f32(pc, pu, pp, d_c.ptr() + pad + 1, cfg_scale, pag_scale, n - 1, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;

        ES_CHECK(es_diff_pag_combine_f32(pc, pu, pp, po, cfg_scale, pag_scale, n, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto ho = inplace ? d_c.download() : d_o.download();

        ErrAcc ea;
        for (int64_t i = 0; i < n; ++i) {
            const double cd = static_cast<double>(hc[pad + i]);
            const double ud = use_cfg ? static_cast<double>(hu[pad + i]) : cd;
            const double pd = static_cast<double>(hp[pad + i]);
            const double ref = use_cfg
                ? (cd + (static_cast<double>(cfg_scale) - 1.0) * (cd - ud) + static_cast<double>(pag_scale) * (cd - pd))
                : (cd + static_cast<double>(pag_scale) * (cd - pd));
            ea.update(static_cast<double>(ho[pad + i]), ref);
        }
        const Err err = ea.finish();
        const bool sab_ok = sab_nan_s && sab_part;
        const bool ok = sab_ok && d_c.verify_canaries(tag) && d_o.verify_canaries(tag) &&
                        !err.has_nan_inf && err.rel_l2 < 1e-5;
        report(tag, ok, err, 1e-4, 1e-5, sab_ok ? "sab=1" : "sab=0");
    };

    run_pag(quick ? 4099 : 65539, true, false, false, 4.5f, 1.5f, "pag_combine_cfg_vec4_tail");
    run_pag(quick ? 1024 : 16384, false, false, false, 4.5f, 2.0f, "pag_combine_single_vec4");
    run_pag(513, true, true, true, 3.0f, 0.75f, "pag_combine_inplace_scalar");

    // 2. CFG-Zero*: single-CTA (d_tmp_pair=NULL), multi-CTA (d_tmp_pair!=NULL, n>65536), zero uncond, NaN.
    auto run_czs = [&](int64_t n, bool use_scratch, bool zero_uncond, bool inject_nan, float cfg_scale, const char* tag) {
        GuardedBuf<float> d_c(n), d_u(n), d_o(n);
        GuardedBuf<double> d_tmp(2);
        std::vector<float> hc(n), hu(n, 0.0f);
        for (int64_t i = 0; i < n; ++i) {
            hc[i] = rng.uniform(-2.5f, 2.5f);
            if (!zero_uncond) hu[i] = rng.uniform(-2.5f, 2.5f);
        }
        if (inject_nan) hc[n / 2] = std::numeric_limits<float>::quiet_NaN();
        d_c.upload(hc); d_u.upload(hu);
        poison_f32_qnan_and_verify(d_o);
        if (use_scratch) {
            std::vector<double> bad_t = {12345.0, 67890.0};
            d_tmp.upload(bad_t);
        }

        double* pt = use_scratch ? d_tmp.ptr() : nullptr;
        const bool sab_w =
            es_diff_cfg_zero_star_f32(d_c.cptr(), d_u.cptr(), d_o.ptr(), std::numeric_limits<float>::infinity(), pt, n, reinterpret_cast<es_stream_t>(s)) == ES_ERR_INVALID_ARG;
        ES_CHECK(es_diff_cfg_zero_star_f32(d_c.cptr(), d_u.cptr(), d_o.ptr(), cfg_scale, pt, n, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto ho = d_o.download();

        if (inject_nan) {
            bool all_nan = true;
            for (int64_t i = 0; i < n; ++i) {
                if (!std::isnan(ho[i])) all_nan = false;
            }
            Err ne;
            report(tag, sab_w && all_nan && d_o.verify_canaries(tag), ne, 0.0, 0.0,
                   all_nan ? "all_qnan=1" : "fail");
            return;
        }
        double dot = 0.0, nsq = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double cd = static_cast<double>(hc[i]);
            const double ud = static_cast<double>(hu[i]);
            dot += cd * ud;
            nsq += ud * ud;
        }
        const double s_star = (nsq == 0.0) ? 0.0 : (dot / (nsq + 1e-8));
        const double w = static_cast<double>(cfg_scale);
        ErrAcc ea;
        for (int64_t i = 0; i < n; ++i) {
            const double su = s_star * static_cast<double>(hu[i]);
            const double ref = su + w * (static_cast<double>(hc[i]) - su);
            ea.update(static_cast<double>(ho[i]), ref);
        }
        const Err err = ea.finish();
        const bool ok = sab_w && d_o.verify_canaries(tag) && (!use_scratch || d_tmp.verify_canaries(tag)) &&
                        !err.has_nan_inf && err.rel_l2 < 1e-5;
        report(tag, ok, err, 1e-4, 1e-5, sab_w ? "sab=1" : "sab=0");
    };

    run_czs(4099, false, false, false, 4.0f, "cfg_zero_star_single_cta");
    run_czs(quick ? 131073 : 262145, true, false, false, 5.5f, "cfg_zero_star_multi_cta");
    run_czs(1024, false, true, false, 3.5f, "cfg_zero_star_zero_uncond");
    run_czs(131073, true, false, true, 4.0f, "cfg_zero_star_nan_prop");

    const int64_t rf_n = quick ? 262144 : 1048576;
    GuardedBuf<float> rc(rf_n), ru(rf_n), rp(rf_n), ro(rf_n);
    GuardedBuf<double> rtmp(2);
    zero_buf_f32(rc);
    zero_buf_f32(ru);
    zero_buf_f32(rp);
    const double pag_bytes = static_cast<double>(rf_n) * 4.0 * sizeof(float);
    const RooflineMetrics rm_pag = measure_roofline_stream(s, 2, 10, pag_bytes, [&]() {
        ES_CHECK(es_diff_pag_combine_f32(rc.cptr(), ru.cptr(), rp.cptr(), ro.ptr(), 4.0f, 1.5f, rf_n, reinterpret_cast<es_stream_t>(s)));
    });
    Err ze;
    report_roofline("pag_combine_f32_roofline", true, ze, 1e-4, 1e-5, rm_pag, "mem-bound");

    const double czs_bytes = static_cast<double>(rf_n) * 5.0 * sizeof(float);
    const RooflineMetrics rm_czs = measure_roofline_stream(s, 2, 10, czs_bytes, [&]() {
        ES_CHECK(es_diff_cfg_zero_star_f32(rc.cptr(), ru.cptr(), ro.ptr(), 4.0f, rtmp.ptr(), rf_n, reinterpret_cast<es_stream_t>(s)));
    });
    report_roofline("cfg_zero_star_f32_roofline", true, ze, 1e-4, 1e-5, rm_czs, "mem-bound");
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }
    print_vram_header("diffusion_ops_ext");
    run_canary_self_test();

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    test_inpaint_blend_spatial(s, quick);
    test_lora_apply_checked(s, quick);
    test_rel_l1_delta(s, quick);
    test_resize_nchw_bilinear(s, quick);
    test_spectral_balance(s, quick);
    test_swiglu_strided(s, quick);
    test_scatter_kv_pair(s, quick);
    test_pack_control_129(s, quick);
    test_taylorseer(s, quick);
    test_pag_and_cfg_zero_star(s, quick);

    CUDA_CHECK(cudaStreamDestroy(s));
    return print_suite_summary("diffusion_ops_ext");
}
