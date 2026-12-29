// Scope: 5-pillar CUDA proof suite for full-graph BF16 diffusion kernels:
//   rmsnorm (+ fused residual), per-head QK rmsnorm, affine layernorm, swiglu/geglu,
//   elementwise activations (SiLU/GELU_tanh/QuickGELU/ReLU), scaled/broadcast add,
//   sinusoidal timestep embedding, bounds-checked embedding lookup, BF16<->FP32 cast,
//   and native BF16 TensorCore linear projection via cuBLAS.
// Pillars: FP64 CPU reference oracle, prod-scale dims, NaN poison + 256B OOB canaries,
//   sabotage negative controls, HBM/TensorCore timing, and non-default stream isolation.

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

static double ref_sigmoid(double x) {
    const double ex = std::exp(-std::fabs(x));
    return (x >= 0.0) ? (1.0 / (1.0 + ex)) : (ex / (1.0 + ex));
}

static double ref_silu(double x) { return x * ref_sigmoid(x); }

static double ref_gelu_tanh(double x) {
    constexpr double kSqrt2Pi = 0.7978845608028654;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2Pi * (x + 0.044715 * x * x * x)));
}

static double ref_quick_gelu(double x) { return x * ref_sigmoid(1.702 * x); }

static double ref_relu(double x) { return (x > 0.0) ? x : 0.0; }

static void test_invalid_args_and_poison() {
    GuardedBuf<__nv_bfloat16> buf(64), out(64);
    GuardedBuf<int32_t> ids(16);
    out.poison_and_verify(0x4Du);

    const es_status_t r1 = es_diff_rmsnorm_bf16(nullptr, nullptr, nullptr, nullptr, out.ptr(), 2, 8, 1e-5f, 0, nullptr);
    const es_status_t r2 = es_diff_rmsnorm_bf16(buf.cptr(), nullptr, nullptr, nullptr, out.ptr(), 2, 8, 1e-5f, 1, nullptr);
    const es_status_t r3 = es_diff_rmsnorm_bf16(buf.cptr(), nullptr, nullptr, nullptr, out.ptr(), 2, 8, 0.0f, 0, nullptr);
    const es_status_t r4 = es_diff_rmsnorm_per_head_bf16(nullptr, nullptr, 2, 4, 16, 1e-5f, nullptr);
    const es_status_t r5 = es_diff_rmsnorm_per_head_bf16(out.ptr(), nullptr, 2, 4, 0, 1e-5f, nullptr);
    const es_status_t r6 = es_diff_layernorm_bf16(buf.cptr(), nullptr, nullptr, out.ptr(), 2, 8, -1e-5f, nullptr);
    const es_status_t r7 = es_diff_swiglu_bf16(buf.cptr(), nullptr, out.ptr(), 2, 8, 0, nullptr);
    const es_status_t r8 = es_diff_act_bf16(buf.cptr(), out.ptr(), 16, 4, nullptr);
    const es_status_t r9 = es_diff_add_bias_bf16(buf.cptr(), buf.cptr(), out.ptr(), 2, 8, 1, NAN, nullptr);
    const es_status_t r10 = es_diff_sinusoidal_embed_bf16(1.0f, out.ptr(), 15, 10000.0f, 1.0f, 0, nullptr);
    const es_status_t r11 = es_diff_sinusoidal_embed_bf16(1.0f, out.ptr(), 16, 0.0f, 1.0f, 0, nullptr);
    const es_status_t r12 = es_diff_embed_lookup_bf16(ids.cptr(), buf.cptr(), out.ptr(), 2, 8, 0, nullptr);
    const es_status_t r13 = es_diff_cast_bf16_f32(buf.cptr(), out.ptr(), 16, 2, nullptr);
    const es_status_t r14 = es_diff_linear_bf16(buf.cptr(), nullptr, nullptr, out.ptr(), 2, 8, 8, nullptr);
    GuardedBuf<int32_t> cnt(1);
    const es_status_t r15 = es_diff_check_finite_bf16_accum(nullptr, 16, cnt.ptr(), nullptr);
    const es_status_t r16 = es_diff_check_finite_bf16_accum(buf.cptr(), 0, cnt.ptr(), nullptr);
    const es_status_t r17 = es_diff_check_finite_bf16_accum(buf.cptr(), 16, nullptr, nullptr);

    const bool poison_ok = out.verify_poison_intact(0x4Du);
    const bool can_ok = out.verify_canaries("gops_inv_out");
    const bool ok = (r1 == ES_ERR_INVALID_ARG) && (r2 == ES_ERR_INVALID_ARG) &&
                    (r3 == ES_ERR_INVALID_ARG) && (r4 == ES_ERR_INVALID_ARG) &&
                    (r5 == ES_ERR_INVALID_ARG) && (r6 == ES_ERR_INVALID_ARG) &&
                    (r7 == ES_ERR_INVALID_ARG) && (r8 == ES_ERR_INVALID_ARG) &&
                    (r9 == ES_ERR_INVALID_ARG) && (r10 == ES_ERR_INVALID_ARG) &&
                    (r11 == ES_ERR_INVALID_ARG) && (r12 == ES_ERR_INVALID_ARG) &&
                    (r13 == ES_ERR_INVALID_ARG) && (r14 == ES_ERR_INVALID_ARG) &&
                    (r15 == ES_ERR_INVALID_ARG) && (r16 == ES_ERR_INVALID_ARG) &&
                    (r17 == ES_ERR_INVALID_ARG) &&
                    poison_ok && can_ok;
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("graph_ops_invalid_args_and_poison", ok, e, 0.0, 0.0, "17_bad_args+poison_intact");
}

static void test_rmsnorm_and_residual(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0x9A010001u);
    const int rows = quick ? 16 : 128;
    const int dim = quick ? 512 : 4096;
    const float eps = 1e-6f;
    const size_t total = static_cast<size_t>(rows) * dim;

    std::vector<__nv_bfloat16> hx(total), hw(dim), hr(total);
    fill_bf16(hx, rng, -2.0f, 2.0f);
    fill_bf16(hw, rng, 0.5f, 1.5f);
    fill_bf16(hr, rng, -1.5f, 1.5f);

    GuardedBuf<__nv_bfloat16> dx(total), dw(dim), dr(total), drout(total), dout(total);
    dx.upload(hx);
    dw.upload(hw);
    dr.upload(hr);
    dout.poison_and_verify(0x12u);
    drout.poison_and_verify(0x13u);

    // Case A: fused residual add + weight + residual_out.
    ES_CHECK(es_diff_rmsnorm_bf16(dx.cptr(), dw.cptr(), dr.cptr(), drout.ptr(), dout.ptr(), rows, dim, eps, 1, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hout = dout.download();
    const auto hrout = drout.download();

    std::vector<double> ref_o(total), ref_r(total);
    for (int r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r) * dim;
        double sq = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double v = bf16_to_d(hx[off + d]) + bf16_to_d(hr[off + d]);
            ref_r[off + d] = v;
            sq += v * v;
        }
        const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(dim) + static_cast<double>(eps));
        for (int d = 0; d < dim; ++d) {
            ref_o[off + d] = ref_r[off + d] * rstd * bf16_to_d(hw[d]);
        }
    }
    const Err eo = compare_bf16_vs_f64(hout, ref_o);
    const Err er = compare_bf16_vs_f64(hrout, ref_r);
    const bool can_ok = dx.verify_canaries("rn_x") && dout.verify_canaries("rn_out") && drout.verify_canaries("rn_rout");
    const double bytes = static_cast<double>(total) * 8.0 + static_cast<double>(dim) * 2.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_rmsnorm_bf16(dx.cptr(), dw.cptr(), dr.cptr(), drout.ptr(), dout.ptr(), rows, dim, eps, 1, reinterpret_cast<es_stream_t>(stream)));
    });
    report_roofline("rmsnorm_fused_res_vec8_bf16", !eo.has_nan_inf && eo.max_abs <= 0.04 && eo.rel_l2 <= 0.01 &&
                    !er.has_nan_inf && er.max_abs <= 0.04 && can_ok, eo, 0.04, 0.01, rm, "bw-bound");

    // Case B: NULL weight, no residual, odd scalar dim + out==x aliasing.
    const int odd_r = 7, odd_d = 131;
    const size_t odd_sz = static_cast<size_t>(odd_r) * odd_d;
    std::vector<__nv_bfloat16> hox(odd_sz);
    fill_bf16(hox, rng, -2.0f, 2.0f);
    GuardedBuf<__nv_bfloat16> dox(odd_sz);
    dox.upload(hox);
    ES_CHECK(es_diff_rmsnorm_bf16(dox.cptr(), nullptr, nullptr, nullptr, dox.ptr(), odd_r, odd_d, eps, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto ho_got = dox.download();
    std::vector<double> ho_ref(odd_sz);
    for (int r = 0; r < odd_r; ++r) {
        const size_t off = static_cast<size_t>(r) * odd_d;
        double sq = 0.0;
        for (int d = 0; d < odd_d; ++d) {
            const double v = bf16_to_d(hox[off + d]);
            sq += v * v;
        }
        const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(odd_d) + static_cast<double>(eps));
        for (int d = 0; d < odd_d; ++d) ho_ref[off + d] = bf16_to_d(hox[off + d]) * rstd;
    }
    const Err eodd = compare_bf16_vs_f64(ho_got, ho_ref);
    report("rmsnorm_scalar_alias_noweight_bf16", !eodd.has_nan_inf && eodd.max_abs <= 0.04 && eodd.rel_l2 <= 0.01 &&
           dox.verify_canaries("rn_odd"), eodd, 0.04, 0.01, "odd_dim+alias+null_w");

    // Case C: NaN poison propagation check.
    std::vector<__nv_bfloat16> hnan(odd_sz, f32_to_bf16(1.0f));
    hnan[3] = __ushort_as_bfloat16(0x7FC1u);
    dox.upload(hnan);
    ES_CHECK(es_diff_rmsnorm_bf16(dox.cptr(), nullptr, nullptr, nullptr, dox.ptr(), odd_r, odd_d, eps, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hnan_out = dox.download();
    const bool nan_prop = !std::isfinite(__bfloat162float(hnan_out[0])) && std::isfinite(__bfloat162float(hnan_out[odd_d]));
    Err ep; ep.max_abs = nan_prop ? 0.0 : 1.0;
    report("rmsnorm_nan_isolation_bf16", nan_prop, ep, 0.0, 0.0, "row0_nan_row1_finite");
}

static void test_rmsnorm_per_head(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0x9A020002u);
    const int cases[4][2] = {{128, 32}, {37, 8}, {320, 4}, {64, 16}};
    const char* names[4] = {"rmsnorm_per_head_warp128_bf16", "rmsnorm_per_head_odd37_bf16",
                            "rmsnorm_per_head_block320_bf16", "rmsnorm_per_head_u4_64_bf16"};
    for (int ci = 0; ci < 4; ++ci) {
        const int rows = 5;
        const int heads = cases[ci][1];
        const int hd = cases[ci][0];
        const float eps = 1e-6f;
        const size_t total = static_cast<size_t>(rows) * heads * hd;
        std::vector<__nv_bfloat16> hx(total), hw(hd);
        fill_bf16(hx, rng, -2.0f, 2.0f);
        fill_bf16(hw, rng, 0.5f, 1.5f);
        GuardedBuf<__nv_bfloat16> dx(total), dw(hd);
        dx.upload(hx); dw.upload(hw);
        const bool use_w = (ci != 1);
        ES_CHECK(es_diff_rmsnorm_per_head_bf16(dx.ptr(), use_w ? dw.cptr() : nullptr, rows, heads, hd, eps, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hout = dx.download();
        std::vector<double> ref(total);
        for (int rh = 0; rh < rows * heads; ++rh) {
            const size_t off = static_cast<size_t>(rh) * hd;
            double sq = 0.0;
            for (int d = 0; d < hd; ++d) { const double v = bf16_to_d(hx[off + d]); sq += v * v; }
            const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(hd) + static_cast<double>(eps));
            for (int d = 0; d < hd; ++d) {
                ref[off + d] = bf16_to_d(hx[off + d]) * rstd * (use_w ? bf16_to_d(hw[d]) : 1.0);
            }
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        report(names[ci], !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 && dx.verify_canaries(names[ci]),
               e, 0.04, 0.01, use_w ? "with_weight" : "null_weight");
    }
    if (!quick) {
        const int bm = 1024, bh = 32, hd = 128;
        const size_t bsz = static_cast<size_t>(bm) * bh * hd;
        GuardedBuf<__nv_bfloat16> bx(bsz), bw(hd);
        CUDA_CHECK(cudaMemsetAsync(bx.ptr(), 0x3C, bsz * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(bw.ptr(), 0x3C, hd * 2, stream));
        const double bytes = static_cast<double>(bsz) * 4.0 + static_cast<double>(hd) * 2.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_rmsnorm_per_head_bf16(bx.ptr(), bw.cptr(), bm, bh, hd, 1e-6f, reinterpret_cast<es_stream_t>(stream)));
        });
        Err eb;
        report_roofline("rmsnorm_per_head_1024x32x128_bench", rm.ms > 0.0, eb, 0.0, 0.0, rm, "single_read_u4");
    }
}

static void test_layernorm(bool quick, cudaStream_t stream) {
    Rng rng(0x9A030003u);
    const int rows = quick ? 16 : 64;
    const int dim = quick ? 256 : 1024;
    const float eps = 1e-5f;
    const size_t total = static_cast<size_t>(rows) * dim;
    std::vector<__nv_bfloat16> hx(total), hg(dim), hb(dim);
    fill_bf16(hx, rng, -3.0f, 3.0f);
    fill_bf16(hg, rng, 0.5f, 1.5f);
    fill_bf16(hb, rng, -0.5f, 0.5f);
    GuardedBuf<__nv_bfloat16> dx(total), dg(dim), db(dim), dout(total);
    dx.upload(hx);
    dg.upload(hg);
    db.upload(hb);
    ES_CHECK(es_diff_layernorm_bf16(dx.cptr(), dg.cptr(), db.cptr(), dout.ptr(), rows, dim, eps, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hout = dout.download();
    std::vector<double> ref(total);
    for (int r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r) * dim;
        double s = 0.0, s2 = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double v = bf16_to_d(hx[off + d]);
            s += v;
            s2 += v * v;
        }
        const double mean = s / dim;
        const double var = std::max(s2 / dim - mean * mean, 0.0);
        const double rstd = 1.0 / std::sqrt(var + eps);
        for (int d = 0; d < dim; ++d) {
            ref[off + d] = (bf16_to_d(hx[off + d]) - mean) * rstd * bf16_to_d(hg[d]) + bf16_to_d(hb[d]);
        }
    }
    const Err e = compare_bf16_vs_f64(hout, ref);
    report("layernorm_affine_vec8_bf16", !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 &&
           dout.verify_canaries("ln_out"), e, 0.04, 0.01, "gamma+beta");

    // Odd dim + NULL gamma/beta + in-place aliasing.
    const int odd_r = 5, odd_d = 97;
    const size_t odd_sz = static_cast<size_t>(odd_r) * odd_d;
    std::vector<__nv_bfloat16> hox(odd_sz);
    fill_bf16(hox, rng, -2.0f, 2.0f);
    GuardedBuf<__nv_bfloat16> dox(odd_sz);
    dox.upload(hox);
    ES_CHECK(es_diff_layernorm_bf16(dox.cptr(), nullptr, nullptr, dox.ptr(), odd_r, odd_d, eps, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto ho_got = dox.download();
    std::vector<double> ho_ref(odd_sz);
    for (int r = 0; r < odd_r; ++r) {
        const size_t off = static_cast<size_t>(r) * odd_d;
        double s = 0.0, s2 = 0.0;
        for (int d = 0; d < odd_d; ++d) {
            const double v = bf16_to_d(hox[off + d]);
            s += v;
            s2 += v * v;
        }
        const double mean = s / odd_d;
        const double rstd = 1.0 / std::sqrt(std::max(s2 / odd_d - mean * mean, 0.0) + eps);
        for (int d = 0; d < odd_d; ++d) ho_ref[off + d] = (bf16_to_d(hox[off + d]) - mean) * rstd;
    }
    const Err eo = compare_bf16_vs_f64(ho_got, ho_ref);
    report("layernorm_scalar_alias_null_bf16", !eo.has_nan_inf && eo.max_abs <= 0.04 && eo.rel_l2 <= 0.01 &&
           dox.verify_canaries("ln_odd"), eo, 0.04, 0.01, "odd_dim+alias");
}

static void test_swiglu_and_acts(cudaStream_t stream) {
    Rng rng(0x9A040004u);
    const int rows = 13, dim = 259;  // tests vec8 + odd tail
    const size_t total = static_cast<size_t>(rows) * dim;
    std::vector<__nv_bfloat16> hg(total), hu(total);
    fill_bf16(hg, rng, -4.0f, 4.0f);
    fill_bf16(hu, rng, -2.0f, 2.0f);
    hg[0] = f32_to_bf16(100.0f);
    hg[1] = f32_to_bf16(-100.0f);
    GuardedBuf<__nv_bfloat16> dg(total), du(total), dout(total);
    dg.upload(hg); du.upload(hu);

    for (int use_gelu = 0; use_gelu <= 1; ++use_gelu) {
        ES_CHECK(es_diff_swiglu_bf16(dg.cptr(), du.cptr(), dout.ptr(), rows, dim, use_gelu, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hout = dout.download();
        std::vector<double> ref(total);
        for (size_t i = 0; i < total; ++i) {
            const double g = bf16_to_d(hg[i]);
            const double u = bf16_to_d(hu[i]);
            ref[i] = (use_gelu ? ref_gelu_tanh(g) : ref_silu(g)) * u;
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        // Elements 0..1 test extreme ±100 inputs (BF16 ULP ~0.5-1.0); check normal slice tightly.
        const std::vector<__nv_bfloat16> got_norm(hout.begin() + 2, hout.end());
        const std::vector<double> ref_norm(ref.begin() + 2, ref.end());
        const Err en = compare_bf16_vs_f64(got_norm, ref_norm);
        const bool ok = !e.has_nan_inf && e.max_abs <= 1.0 && e.rel_l2 <= 0.01 &&
                        en.max_abs <= 0.05 && en.rel_l2 <= 0.01 && dout.verify_canaries("sw_out");
        report(use_gelu ? "swiglu_geglu_bf16" : "swiglu_silu_bf16", ok,
               en, 0.05, 0.01, "vec8+tail+extreme_100");
    }

    const char* anames[4] = {"act_silu_bf16", "act_gelu_tanh_bf16", "act_quick_gelu_bf16", "act_relu_bf16"};
    for (int ak = 0; ak < 4; ++ak) {
        dg.upload(hg);
        ES_CHECK(es_diff_act_bf16(dg.cptr(), dg.ptr(), static_cast<int64_t>(total), ak, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hout = dg.download();
        std::vector<double> ref(total);
        for (size_t i = 0; i < total; ++i) {
            const double x = bf16_to_d(hg[i]);
            if (ak == 0) {
                ref[i] = ref_silu(x);
            } else if (ak == 1) {
                ref[i] = ref_gelu_tanh(x);
            } else if (ak == 2) {
                ref[i] = ref_quick_gelu(x);
            } else {
                ref[i] = ref_relu(x);
            }
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        const double max_tol = (ak == 3) ? 0.0 : 0.8;
        const double l2_tol = (ak == 3) ? 0.0 : 0.01;
        report(anames[ak], !e.has_nan_inf && e.max_abs <= max_tol && e.rel_l2 <= l2_tol && dg.verify_canaries(anames[ak]),
               e, max_tol, l2_tol, "alias+extreme_100");
    }

    // ReLU (act_kind=3) NaN/Inf/signed-zero/odd-tail/poison edge check.
    constexpr int64_t edge_n = 11;
    std::vector<__nv_bfloat16> hre = {
        f32_to_bf16(-100.0f),
        f32_to_bf16(-3.5f),
        f32_to_bf16(-0.001f),
        __ushort_as_bfloat16(0x8000u),  // -0.0
        __ushort_as_bfloat16(0x0000u),  // +0.0
        f32_to_bf16(0.001f),
        f32_to_bf16(1.25f),
        f32_to_bf16(100.0f),
        __ushort_as_bfloat16(0xFF80u),  // -Inf (in tail)
        __ushort_as_bfloat16(0x7F80u),  // +Inf (in tail)
        __ushort_as_bfloat16(0x7FC1u),  // qNaN (in tail)
    };
    GuardedBuf<__nv_bfloat16> dre_in(edge_n), dre_out(edge_n);
    dre_in.upload(hre);
    dre_out.poison_and_verify(0xA5u);
    ES_CHECK(es_diff_act_bf16(dre_in.cptr(), dre_out.ptr(), edge_n, 3, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hre_out = dre_out.download();
    bool relu_edge_ok = true;
    for (int64_t i = 0; i <= 4; ++i) {
        if (bf16_to_d(hre_out[i]) != 0.0) relu_edge_ok = false;
    }
    for (int64_t i = 5; i <= 7; ++i) {
        if (std::memcmp(&hre_out[i], &hre[i], sizeof(uint16_t)) != 0) relu_edge_ok = false;
    }
    const float out_ninf = __bfloat162float(hre_out[8]);
    const float out_pinf = __bfloat162float(hre_out[9]);
    const float out_nan = __bfloat162float(hre_out[10]);
    if (out_ninf != 0.0f || std::isnan(out_ninf)) relu_edge_ok = false;
    if (!(std::isinf(out_pinf) && out_pinf > 0.0f)) relu_edge_ok = false;
    if (!std::isnan(out_nan)) relu_edge_ok = false;
    relu_edge_ok = relu_edge_ok && dre_out.verify_canaries("act_relu_edge");
    Err ere;
    ere.max_abs = relu_edge_ok ? 0.0 : 1.0;
    report("act_relu_nan_inf_edge_bf16", relu_edge_ok, ere, 0.0, 0.0, "neg+zero+pos+inf+qnan+tail");
}

static void test_add_bias(cudaStream_t stream) {
    Rng rng(0x9A050005u);
    const int rows = 17, dim = 256;
    const size_t total = static_cast<size_t>(rows) * dim;
    std::vector<__nv_bfloat16> ha(total), hb_full(total), hb_bcast(dim);
    fill_bf16(ha, rng, -2.0f, 2.0f);
    fill_bf16(hb_full, rng, -2.0f, 2.0f);
    fill_bf16(hb_bcast, rng, -2.0f, 2.0f);
    GuardedBuf<__nv_bfloat16> da(total), dbf(total), dbb(dim), dout(total);
    da.upload(ha);
    dbf.upload(hb_full);
    dbb.upload(hb_bcast);

    const float sb = 0.75f;
    ES_CHECK(es_diff_add_bias_bf16(da.cptr(), dbb.cptr(), dout.ptr(), rows, dim, 1, sb, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h1 = dout.download();
    std::vector<double> r1(total);
    for (size_t i = 0; i < total; ++i) r1[i] = bf16_to_d(ha[i]) + sb * bf16_to_d(hb_bcast[i % dim]);
    const Err e1 = compare_bf16_vs_f64(h1, r1);
    report("add_bias_broadcast_vec8_bf16", !e1.has_nan_inf && e1.max_abs <= 0.03 && e1.rel_l2 <= 0.01, e1, 0.03, 0.01, "scale=0.75");

    ES_CHECK(es_diff_add_bias_bf16(da.cptr(), dbf.cptr(), da.ptr(), rows, dim, 0, -0.5f, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h2 = da.download();
    std::vector<double> r2(total);
    for (size_t i = 0; i < total; ++i) r2[i] = bf16_to_d(ha[i]) - 0.5 * bf16_to_d(hb_full[i]);
    const Err e2 = compare_bf16_vs_f64(h2, r2);
    report("add_bias_full_alias_vec8_bf16", !e2.has_nan_inf && e2.max_abs <= 0.03 && e2.rel_l2 <= 0.01, e2, 0.03, 0.01, "alias+scale=-0.5");

    // Scalar odd dim path.
    const int od = 131;
    const size_t ot = static_cast<size_t>(5) * od;
    std::vector<__nv_bfloat16> hoa(ot), hob(od);
    fill_bf16(hoa, rng, -2.0f, 2.0f);
    fill_bf16(hob, rng, -1.0f, 1.0f);
    GuardedBuf<__nv_bfloat16> doa(ot), dob(od), doo(ot);
    doa.upload(hoa); dob.upload(hob);
    ES_CHECK(es_diff_add_bias_bf16(doa.cptr(), dob.cptr(), doo.ptr(), 5, od, 1, 1.25f, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h3 = doo.download();
    std::vector<double> r3(ot);
    for (size_t i = 0; i < ot; ++i) r3[i] = bf16_to_d(hoa[i]) + 1.25 * bf16_to_d(hob[i % od]);
    const Err e3 = compare_bf16_vs_f64(h3, r3);
    report("add_bias_broadcast_scalar_bf16", !e3.has_nan_inf && e3.max_abs <= 0.03 && e3.rel_l2 <= 0.01, e3, 0.03, 0.01, "odd_dim=131");
}

static void test_odd_heads_and_new_helpers(cudaStream_t stream) {
    Rng rng(0x9A080008u);
    // 1. Odd total_heads (rows*num_heads = 1, 3, 9) for head_dim=128 half-warp mask (REV-3 CRIT #1).
    for (int th : {1, 3, 9}) {
        const int hd = 128;
        const size_t total = static_cast<size_t>(th) * hd;
        std::vector<__nv_bfloat16> hx(total), hw(hd);
        fill_bf16(hx, rng, -2.0f, 2.0f);
        fill_bf16(hw, rng, 0.5f, 1.5f);
        GuardedBuf<__nv_bfloat16> dx(total), dw(hd);
        dx.upload(hx); dw.upload(hw);
        ES_CHECK(es_diff_rmsnorm_per_head_bf16(dx.ptr(), dw.cptr(), th, 1, hd, 1e-6f, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hout = dx.download();
        std::vector<double> ref(total);
        for (int rh = 0; rh < th; ++rh) {
            const size_t off = static_cast<size_t>(rh) * hd;
            double sq = 0.0;
            for (int d = 0; d < hd; ++d) { const double v = bf16_to_d(hx[off + d]); sq += v * v; }
            const double rstd = 1.0 / std::sqrt(sq / hd + 1e-6);
            for (int d = 0; d < hd; ++d) ref[off + d] = bf16_to_d(hx[off + d]) * rstd * bf16_to_d(hw[d]);
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "rmsnorm_per_head_hd128_odd_%d", th);
        report(lbl, !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.01 && dx.verify_canaries(lbl), e, 0.04, 0.01);
    }

    // 2. es_diff_tanh_bf16 including sub-0.00390625 region (0.001..0.003), aliasing, odd tail, bad args.
    {
        const int64_t n = 1027;
        std::vector<__nv_bfloat16> hx(n);
        for (int64_t i = 0; i < n; ++i) hx[i] = f32_to_bf16(rng.uniform(-5.0f, 5.0f));
        const float small_vals[] = {-0.003f, -0.002f, -0.001f, 0.0f, 0.001f, 0.002f, 0.003f, 10.0f, -10.0f};
        for (size_t i = 0; i < 9; ++i) hx[i] = f32_to_bf16(small_vals[i]);
        GuardedBuf<__nv_bfloat16> dx(n), dout(n);
        dx.upload(hx);
        const es_status_t bad_t = es_diff_tanh_bf16(nullptr, dout.ptr(), n, reinterpret_cast<es_stream_t>(stream));
        ES_CHECK(es_diff_tanh_bf16(dx.cptr(), dout.ptr(), n, reinterpret_cast<es_stream_t>(stream)));
        ES_CHECK(es_diff_tanh_bf16(dx.cptr(), dx.ptr(), n, reinterpret_cast<es_stream_t>(stream)));  // in-place alias
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_oop = dout.download();
        const auto h_inp = dx.download();
        std::vector<double> ref(n);
        for (int64_t i = 0; i < n; ++i) ref[i] = std::tanh(bf16_to_d(hx[i]));
        const Err e_oop = compare_bf16_vs_f64(h_oop, ref);
        const Err e_inp = compare_bf16_vs_f64(h_inp, ref);
        const bool small_nonzero = (std::fabs(bf16_to_d(h_oop[2])) > 5e-4) && (std::fabs(bf16_to_d(h_oop[4])) > 5e-4);
        report("tanh_bf16_small_and_alias",
               bad_t == ES_ERR_INVALID_ARG && small_nonzero && !e_oop.has_nan_inf && !e_inp.has_nan_inf &&
               e_oop.max_abs <= 0.01 && e_inp.max_abs <= 0.01 && dout.verify_canaries("tanh_o"),
               e_oop, 0.01, 0.01, "covers_0.001..0.003+tail+alias");
    }

    // 3. es_diff_sinusoidal_embed_ex_bf16 (denom_minus_one=0 and 1, flip=0 and 1, batch=3).
    {
        const int batch = 3, dim = 64, half = dim / 2;
        const float max_p = 10000.0f;
        std::vector<float> ht = {1.0f, 123.5f, 999.0f};
        GuardedBuf<float> dt(batch);
        GuardedBuf<__nv_bfloat16> dout(static_cast<size_t>(batch) * dim);
        dt.upload(ht);
        const es_status_t bad_d2 = es_diff_sinusoidal_embed_ex_bf16(dt.cptr(), dout.ptr(), batch, 2, max_p, 0, 1, reinterpret_cast<es_stream_t>(stream));
        for (int dmo = 0; dmo <= 1; ++dmo) {
            for (int flip = 0; flip <= 1; ++flip) {
                ES_CHECK(es_diff_sinusoidal_embed_ex_bf16(dt.cptr(), dout.ptr(), batch, dim, max_p, flip, dmo, reinterpret_cast<es_stream_t>(stream)));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto ho = dout.download();
                const double denom = dmo ? static_cast<double>(half - 1) : static_cast<double>(half);
                std::vector<double> ref(static_cast<size_t>(batch) * dim);
                for (int b = 0; b < batch; ++b) {
                    for (int i = 0; i < half; ++i) {
                        const double arg = static_cast<double>(ht[b]) * std::exp(-std::log(static_cast<double>(max_p)) * i / denom);
                        ref[b * dim + i] = flip ? std::cos(arg) : std::sin(arg);
                        ref[b * dim + i + half] = flip ? std::sin(arg) : std::cos(arg);
                    }
                }
                const Err e = compare_bf16_vs_f64(ho, ref);
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "sinusoidal_embed_ex_dmo%d_flip%d", dmo, flip);
                report(lbl, bad_d2 == ES_ERR_INVALID_ARG && !e.has_nan_inf && e.max_abs <= 0.02 &&
                       e.rel_l2 <= 0.01 && dout.verify_canaries(lbl), e, 0.02, 0.01);
            }
        }
    }
}

static void test_sinusoidal_embed_lookup_cast(cudaStream_t stream) {
    Rng rng(0x9A060006u);
    // 1. Sinusoidal embed (both flip=0 and flip=1).
    const int sdim = 256;
    const float t_val = 423.5f, max_period = 10000.0f, scale = 1.5f;
    GuardedBuf<__nv_bfloat16> dsout(sdim);
    for (int flip = 0; flip <= 1; ++flip) {
        ES_CHECK(es_diff_sinusoidal_embed_bf16(t_val, dsout.ptr(), sdim, max_period, scale, flip, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hout = dsout.download();
        const int half = sdim / 2;
        std::vector<double> ref(sdim);
        for (int i = 0; i < half; ++i) {
            const double freq = std::exp(-std::log(static_cast<double>(max_period)) * i / half);
            const double arg = static_cast<double>(t_val) * scale * freq;
            if (flip) { ref[i] = std::cos(arg); ref[i + half] = std::sin(arg); }
            else { ref[i] = std::sin(arg); ref[i + half] = std::cos(arg); }
        }
        const Err e = compare_bf16_vs_f64(hout, ref);
        report(flip ? "sinusoidal_embed_cos_sin_bf16" : "sinusoidal_embed_sin_cos_bf16",
               !e.has_nan_inf && e.max_abs <= 0.02 && e.rel_l2 <= 0.01 && dsout.verify_canaries("sin_out"),
               e, 0.02, 0.01, "dim=256");
    }

    // 2. Embed lookup with out-of-range ids emitting zeros.
    const int vocab = 64, seq = 6, hd = 128;
    std::vector<__nv_bfloat16> hew(static_cast<size_t>(vocab) * hd);
    fill_bf16(hew, rng, -2.0f, 2.0f);
    std::vector<int32_t> hids = {0, 17, -5, 63, 64, 5};
    GuardedBuf<__nv_bfloat16> dew(hew.size()), deout(static_cast<size_t>(seq) * hd);
    GuardedBuf<int32_t> dids(seq);
    dew.upload(hew); dids.upload(hids);
    deout.poison_and_verify(0x55u);
    ES_CHECK(es_diff_embed_lookup_bf16(dids.cptr(), dew.cptr(), deout.ptr(), seq, hd, vocab, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto heout = deout.download();
    std::vector<double> eref(static_cast<size_t>(seq) * hd, 0.0);
    for (int s = 0; s < seq; ++s) {
        if (hids[s] >= 0 && hids[s] < vocab) {
            for (int d = 0; d < hd; ++d) {
                eref[static_cast<size_t>(s) * hd + d] = bf16_to_d(hew[static_cast<size_t>(hids[s]) * hd + d]);
            }
        }
    }
    const Err ee = compare_bf16_vs_f64(heout, eref);
    report("embed_lookup_bounds_check_bf16", !ee.has_nan_inf && ee.max_abs == 0.0 &&
           deout.verify_canaries("emb_out"), ee, 0.0, 0.0, "oob_ids_emit_zero");

    // 3. Vectorized BF16 <-> FP32 cast with odd tail.
    const int64_t cn = 4099;
    std::vector<float> hcf(cn);
    for (int64_t i = 0; i < cn; ++i) hcf[i] = rng.uniform(-10.0f, 10.0f);
    GuardedBuf<float> dcf(cn), dcf_rt(cn);
    GuardedBuf<__nv_bfloat16> dcb(cn);
    dcf.upload(hcf);
    ES_CHECK(es_diff_cast_bf16_f32(dcf.cptr(), dcb.ptr(), cn, 1, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_diff_cast_bf16_f32(dcb.cptr(), dcf_rt.ptr(), cn, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hcb = dcb.download();
    const auto hcf_rt = dcf_rt.download();
    std::vector<double> cref(cn);
    for (int64_t i = 0; i < cn; ++i) cref[i] = bf16_to_d(hcb[i]);
    const Err ec = compare_f32_vs_f64(hcf_rt, cref);
    bool exact_rt = (ec.max_abs == 0.0);
    for (int64_t i = 0; i < cn; ++i) {
        const __nv_bfloat16 expected = f32_to_bf16(hcf[i]);
        if (std::memcmp(&hcb[i], &expected, sizeof(uint16_t)) != 0) exact_rt = false;
    }
    report("cast_bf16_f32_roundtrip", exact_rt && dcb.verify_canaries("cast_b") && dcf_rt.verify_canaries("cast_f"),
           ec, 0.0, 0.0, "n=4099_exact_rn");
}

static void test_linear_bf16(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0x9A070007u);
    // Parity check with non-multiple-of-8 dims and bias.
    const int rows = 37, k_dim = 131, n_dim = 67;
    std::vector<__nv_bfloat16> hx(rows * k_dim), hw(n_dim * k_dim), hb(n_dim);
    fill_bf16(hx, rng, -0.5f, 0.5f);
    fill_bf16(hw, rng, -0.25f, 0.25f);
    fill_bf16(hb, rng, -0.25f, 0.25f);
    GuardedBuf<__nv_bfloat16> dx(rows * k_dim), dw(n_dim * k_dim), db(n_dim), dout(rows * n_dim);
    dx.upload(hx);
    dw.upload(hw);
    db.upload(hb);
    ES_CHECK(es_diff_linear_bf16(dx.cptr(), dw.cptr(), db.cptr(), dout.ptr(), rows, k_dim, n_dim, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hout = dout.download();
    std::vector<double> ref(rows * n_dim);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = bf16_to_d(hb[n]);
            for (int k = 0; k < k_dim; ++k) acc += bf16_to_d(hx[r * k_dim + k]) * bf16_to_d(hw[n * k_dim + k]);
            ref[r * n_dim + n] = acc;
        }
    }
    const Err e = compare_bf16_vs_f64(hout, ref);
    report("linear_bf16_cublas_bias_parity", !e.has_nan_inf && e.max_abs <= 0.08 && e.rel_l2 <= 0.01 &&
           dout.verify_canaries("lin_out"), e, 0.08, 0.01, "37x131x67+bias");

    // Prod-scale TensorCore benchmark (no bias + fused cublasLt EPILOGUE_BIAS).
    if (!quick) {
        // Aligned bias parity check hitting cublasLt EPILOGUE_BIAS fast path.
        const int pm = 128, pk = 256, pn = 256;
        std::vector<__nv_bfloat16> px(pm * pk), pw(pn * pk), pb(pn);
        fill_bf16(px, rng, -0.5f, 0.5f);
        fill_bf16(pw, rng, -0.25f, 0.25f);
        fill_bf16(pb, rng, -0.25f, 0.25f);
        GuardedBuf<__nv_bfloat16> dpx(pm * pk), dpw(pn * pk), dpb(pn), dpo(pm * pn);
        dpx.upload(px);
        dpw.upload(pw);
        dpb.upload(pb);
        ES_CHECK(es_diff_linear_bf16(dpx.cptr(), dpw.cptr(), dpb.cptr(), dpo.ptr(), pm, pk, pn, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hpo = dpo.download();
        std::vector<double> pref(pm * pn);
        for (int r = 0; r < pm; ++r) {
            for (int n = 0; n < pn; ++n) {
                double acc = bf16_to_d(pb[n]);
                for (int k = 0; k < pk; ++k) acc += bf16_to_d(px[r * pk + k]) * bf16_to_d(pw[n * pk + k]);
                pref[r * pn + n] = acc;
            }
        }
        const Err ep = compare_bf16_vs_f64(hpo, pref);
        report("linear_bf16_cublaslt_bias_128x256x256", !ep.has_nan_inf && ep.max_abs <= 0.12 && ep.rel_l2 <= 0.01 &&
               dpo.verify_canaries("lin_lt_out"), ep, 0.12, 0.01, "cublasLt_EPILOGUE_BIAS");

        const int bm = 1024, bk = 4096, bn = 4096;
        GuardedBuf<__nv_bfloat16> bx(static_cast<size_t>(bm) * bk);
        GuardedBuf<__nv_bfloat16> bw(static_cast<size_t>(bn) * bk);
        GuardedBuf<__nv_bfloat16> bb(static_cast<size_t>(bn));
        GuardedBuf<__nv_bfloat16> bo(static_cast<size_t>(bm) * bn);
        CUDA_CHECK(cudaMemsetAsync(bx.ptr(), 0x3C, static_cast<size_t>(bm) * bk * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(bw.ptr(), 0x3C, static_cast<size_t>(bn) * bk * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(bb.ptr(), 0x3C, static_cast<size_t>(bn) * 2, stream));
        const double bytes = static_cast<double>(bm * bk + bn * bk + bm * bn) * 2.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_linear_bf16(bx.cptr(), bw.cptr(), nullptr, bo.ptr(), bm, bk, bn, reinterpret_cast<es_stream_t>(stream)));
        });
        const double tflops = (2.0 * bm * bk * bn / 1e12) / (rm.ms / 1e3);
        char note[96];
        std::snprintf(note, sizeof(note), "1024x4096x4096 %.1f TFLOPS", tflops);
        Err eb;
        report_roofline("linear_bf16_cublas_tc_bench", rm.ms > 0.0, eb, 0.0, 0.0, rm, note);

        const RooflineMetrics rmb = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_linear_bf16(bx.cptr(), bw.cptr(), bb.cptr(), bo.ptr(), bm, bk, bn, reinterpret_cast<es_stream_t>(stream)));
        });
        const double tflops_b = (2.0 * bm * bk * bn / 1e12) / (rmb.ms / 1e3);
        char noteb[96];
        std::snprintf(noteb, sizeof(noteb), "1024x4096x4096+bias %.1f TFLOPS", tflops_b);
        report_roofline("linear_bf16_cublaslt_bias_tc_bench", rmb.ms > 0.0, eb, 0.0, 0.0, rmb, noteb);
    }
}

static void test_check_finite_accum(bool quick, int warmup, int iters, cudaStream_t stream) {
    const int64_t n = 4099;
    std::vector<uint16_t> clean(n, 0x3F80u);
    std::vector<uint16_t> dirty1(n, 0x3F80u);
    dirty1[0] = 0x7FC1u;      // qNaN
    dirty1[7] = 0x7F80u;      // +Inf
    dirty1[4098] = 0xFF80u;   // -Inf (in tail)
    std::vector<uint16_t> dirty2(n, 0x3F80u);
    dirty2[1] = 0x7FC0u;
    dirty2[16] = 0x7F81u;

    GuardedBuf<uint16_t> d_clean(n), d_d1(n), d_d2(n);
    GuardedBuf<int32_t> d_cnt(1);
    d_clean.upload(clean);
    d_d1.upload(dirty1);
    d_d2.upload(dirty2);
    CUDA_CHECK(cudaMemsetAsync(d_cnt.ptr(), 0, sizeof(int32_t), stream));
    ES_CHECK(es_diff_check_finite_bf16_accum(d_clean.cptr(), n, d_cnt.ptr(), reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_diff_check_finite_bf16_accum(d_d1.cptr(), n, d_cnt.ptr(), reinterpret_cast<es_stream_t>(stream)));
    // Test unaligned pointer path by offsetting by 1 uint16_t (2 bytes).
    ES_CHECK(es_diff_check_finite_bf16_accum(d_d2.cptr() + 1, n - 1, d_cnt.ptr(), reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int32_t total_nf = d_cnt.download()[0];
    Err e;
    e.max_abs = std::fabs(static_cast<double>(total_nf - 5));
    report("check_finite_bf16_accum_single_sync", total_nf == 5 && d_cnt.verify_canaries("cf_cnt"),
           e, 0.0, 0.0, "expected=5 (0+3+2_unaligned)");
    if (!quick) {
        const int64_t bn = 4 * 1024 * 1024;
        GuardedBuf<uint16_t> bx(bn);
        CUDA_CHECK(cudaMemsetAsync(bx.ptr(), 0x3C, static_cast<size_t>(bn) * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(d_cnt.ptr(), 0, sizeof(int32_t), stream));
        const double bytes = static_cast<double>(bn) * 2.0;
        const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_check_finite_bf16_accum(bx.cptr(), bn, d_cnt.ptr(), reinterpret_cast<es_stream_t>(stream)));
        });
        Err eb;
        report_roofline("check_finite_bf16_accum_bench", rm.ms > 0.0, eb, 0.0, 0.0, rm, "4M_bf16_vec8_no_memset");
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

    print_vram_header(quick ? "diffusion_graph_ops --quick" : "diffusion_graph_ops");
    run_canary_self_test();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_invalid_args_and_poison();
    test_rmsnorm_and_residual(quick, warmup, iters, stream);
    test_rmsnorm_per_head(quick, warmup, iters, stream);
    test_layernorm(quick, stream);
    test_swiglu_and_acts(stream);
    test_add_bias(stream);
    test_sinusoidal_embed_lookup_cast(stream);
    test_odd_heads_and_new_helpers(stream);
    test_linear_bf16(quick, warmup, iters, stream);
    test_check_finite_accum(quick, warmup, iters, stream);

    // Exact 0-byte workspace-lifetime proof for GopsLtApi 32 MiB per-(dev, stream)
    // workspace. Uses the process-local diffusion workspace accounting oracle
    // (es_diff_live_workspace_bytes / es_diff_live_lt_handle_count) instead of
    // device-global cudaMemGetInfo, which is perturbed by concurrent processes
    // (live inference service, weight-keeper, parallel CUDA proof tests).
    {
        GuardedBuf<__nv_bfloat16> lx(64 * 128), lw(128 * 128), lb(128), lo(64 * 128);
        cudaStream_t ls = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&ls, cudaStreamNonBlocking));
        const size_t total_before = es_diff_live_workspace_bytes(nullptr);
        const size_t ws_before = es_diff_live_workspace_bytes(reinterpret_cast<es_stream_t>(ls));
        const uint32_t handles_before = es_diff_live_lt_handle_count(reinterpret_cast<es_stream_t>(ls));
        ES_CHECK(es_diff_linear_bf16(lx.cptr(), lw.cptr(), lb.cptr(), lo.ptr(), 64, 128, 128, reinterpret_cast<es_stream_t>(ls)));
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
        report("linear_bf16_stream_ws_zero_leak", leak_ok, el, 0.0, 0.0, lnote);
    }

    es_cublas_release_stream(reinterpret_cast<es_stream_t>(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return print_suite_summary("diffusion_graph_ops");
}
