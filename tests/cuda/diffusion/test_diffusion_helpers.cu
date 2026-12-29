// Scope: 5-pillar CUDA proof suite for diffusion helper kernels (gated_res_adaln,
//   fp8_e4m3_to_bf16, transpose_2d, patchify, unpatchify, softmax_rows, eps_v_to_x0,
//   edm_precond, ddim_x0_to_eps, fill_u16, broadcast_f32).
// Pillars: FP64/exact CPU oracles, real-scale dims + misaligned/tail branches, NaN poison
//   proven landed + 256B OOB canaries, sabotage negative controls, and HBM roofline timing.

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

static void fill_bf16(std::vector<__nv_bfloat16>& v, Rng& rng, float lo, float hi) {
    for (auto& x : v) x = f32_to_bf16(rng.uniform(lo, hi));
}

static void fill_f32(std::vector<float>& v, Rng& rng, float lo, float hi) {
    for (auto& x : v) x = rng.uniform(lo, hi);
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

static uint16_t ref_e4m3_to_bf16_bits(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 8;
    const uint32_t exp = (bits >> 3) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return static_cast<uint16_t>(sign | 0x7FC0u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign);
        }
        int lz = 0;
        uint32_t m = mant;
        while ((m & 0x08u) == 0u) {
            m <<= 1;
            ++lz;
        }
        const int shift = 3 - lz;
        const uint32_t bf_exp = static_cast<uint32_t>(127 - 9 + shift);
        const uint32_t bf_mant = (mant ^ (1u << shift)) << (7 - shift);
        return static_cast<uint16_t>(sign | (bf_exp << 7) | bf_mant);
    }
    const uint32_t bf_exp = exp + (127u - 7u);
    const uint32_t bf_mant = mant << 4;
    return static_cast<uint16_t>(sign | (bf_exp << 7) | bf_mant);
}

static void test_invalid_args_and_poison(cudaStream_t stream) {
    GuardedBuf<__nv_bfloat16> bf(64), bf_out(64), bf_res(64);
    GuardedBuf<uint8_t> u8(64);
    GuardedBuf<uint16_t> u16_out(64);
    GuardedBuf<float> f(64), f_out(64);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    bf_out.poison_and_verify(0x11u);
    bf_res.poison_and_verify(0x12u);
    u16_out.poison_and_verify(0x13u);
    f_out.poison_and_verify(0x14u);

    const bool ok_adaln =
        es_diff_gated_res_adaln_bf16(nullptr, bf.cptr(), bf.cptr(), nullptr, nullptr, bf_res.ptr(), bf_out.ptr(), 2, 8, 1e-5f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_gated_res_adaln_bf16(bf.cptr(), bf.cptr(), bf.cptr(), nullptr, nullptr, bf_res.ptr(), bf_out.ptr(), 2, 8, 0.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_gated_res_adaln_bf16(bf.cptr(), bf.cptr(), bf.cptr(), nullptr, nullptr, bf_res.ptr(), bf_out.ptr(), 2, 8, qnan, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_gated_res_adaln_bf16(bf.cptr(), bf.cptr(), bf.cptr(), nullptr, nullptr, bf_res.ptr(), bf_out.ptr(), 70000, 8, 1e-5f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_fp8 =
        es_diff_fp8_e4m3_to_bf16(nullptr, bf_out.ptr(), 8, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_fp8_e4m3_to_bf16(u8.cptr(), nullptr, 8, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_fp8_e4m3_to_bf16(u8.cptr(), bf_out.ptr(), 0, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_tr =
        es_diff_transpose_2d_bf16(bf_out.cptr(), bf_out.ptr(), 4, 4, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_transpose_2d_bf16(bf.cptr(), bf_out.ptr(), 0, 4, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_patch =
        es_diff_patchify_bf16(bf_out.cptr(), bf_out.ptr(), 1, 2, 4, 4, 2, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_patchify_bf16(bf.cptr(), bf_out.ptr(), 1, 2, 5, 4, 2, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_unpatchify_bf16(bf_out.cptr(), bf_out.ptr(), 1, 2, 4, 4, 2, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_unpatchify_bf16(bf.cptr(), bf_out.ptr(), 1, 2, 4, 5, 2, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_sm =
        es_diff_softmax_rows_bf16(nullptr, nullptr, bf_out.ptr(), 2, 4, 1, 1.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_softmax_rows_bf16(bf.cptr(), bf.cptr(), bf_out.ptr(), 5, 4, 2, 1.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_softmax_rows_bf16(bf.cptr(), nullptr, bf_out.ptr(), 2, 4, 1, pinf, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_ev =
        es_diff_eps_v_to_x0_f32(f.cptr(), f.cptr(), f_out.ptr(), 8, 0.0f, 0.5f, 0, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_eps_v_to_x0_f32(f.cptr(), f.cptr(), f_out.ptr(), 8, 0.8f, 0.5f, 3, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_eps_v_to_x0_f32(f.cptr(), f.cptr(), f_out.ptr(), 8, qnan, 0.5f, 1, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_edm =
        es_diff_edm_precond_f32(f.cptr(), f.cptr(), f_out.ptr(), 8, qnan, 1.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_edm_precond_f32(f.cptr(), f.cptr(), f_out.ptr(), 0, 1.0f, 1.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_ddim =
        es_diff_ddim_x0_to_eps_f32(f.cptr(), f.cptr(), f_out.ptr(), 8, pinf, 0.5f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_ddim_x0_to_eps_f32(nullptr, f.cptr(), f_out.ptr(), 8, 0.8f, 0.5f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_fill =
        es_diff_fill_u16(nullptr, 0x1234u, 8, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_fill_u16(u16_out.ptr(), 0x1234u, 0, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    const bool ok_bcast =
        es_diff_broadcast_f32(nullptr, 1.5f, 8, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG &&
        es_diff_broadcast_f32(f_out.ptr(), 1.5f, 0, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG;

    CUDA_CHECK(cudaStreamSynchronize(stream));
    const bool poison_ok =
        bf_out.verify_poison_intact(0x11u) &&
        bf_res.verify_poison_intact(0x12u) &&
        u16_out.verify_poison_intact(0x13u) &&
        f_out.verify_poison_intact(0x14u);
    const bool can_ok =
        bf_out.verify_canaries("inv_bf_out") &&
        bf_res.verify_canaries("inv_bf_res") &&
        u16_out.verify_canaries("inv_u16_out") &&
        f_out.verify_canaries("inv_f_out");

    const bool ok = ok_adaln && ok_fp8 && ok_tr && ok_patch && ok_sm &&
                    ok_ev && ok_edm && ok_ddim && ok_fill && ok_bcast &&
                    poison_ok && can_ok;
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("helpers_invalid_args_and_poison", ok, e, 0.0, 0.0,
           "all_11_exports=invalid_arg+poison_intact");
}

static void test_gated_res_adaln(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1701001u);
    const float eps = 1e-5f;

    auto run_case = [&](const char* name, int rows, int dim, bool with_shift_scale,
                        bool with_res_out, size_t misalign_bytes) {
        const size_t total = static_cast<size_t>(rows) * dim;
        std::vector<__nv_bfloat16> hres(total), hx(total), hg(dim), hsh(dim), hsc(dim);
        fill_bf16(hres, rng, -2.0f, 2.0f);
        fill_bf16(hx, rng, -2.0f, 2.0f);
        fill_bf16(hg, rng, -1.5f, 1.5f);
        fill_bf16(hsh, rng, -0.5f, 0.5f);
        fill_bf16(hsc, rng, -0.5f, 0.5f);

        GuardedBuf<__nv_bfloat16> dres(total, misalign_bytes);
        GuardedBuf<__nv_bfloat16> dx(total, misalign_bytes);
        GuardedBuf<__nv_bfloat16> dg(dim, misalign_bytes);
        GuardedBuf<__nv_bfloat16> dsh(dim, misalign_bytes);
        GuardedBuf<__nv_bfloat16> dsc(dim, misalign_bytes);
        GuardedBuf<__nv_bfloat16> dro(total, misalign_bytes);
        GuardedBuf<__nv_bfloat16> dno(total, misalign_bytes);
        dres.upload(hres);
        dx.upload(hx);
        dg.upload(hg);
        dsh.upload(hsh);
        dsc.upload(hsc);
        dro.poison_and_verify(0x21u);
        dno.poison_and_verify(0x22u);

        ES_CHECK(es_diff_gated_res_adaln_bf16(
            dres.cptr(), dx.cptr(), dg.cptr(),
            with_shift_scale ? dsh.cptr() : nullptr,
            with_shift_scale ? dsc.cptr() : nullptr,
            with_res_out ? dro.ptr() : nullptr,
            dno.ptr(), rows, dim, eps, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto hno = dno.download();
        std::vector<double> ref_res(total), ref_norm(total);
        for (int r = 0; r < rows; ++r) {
            const size_t off = static_cast<size_t>(r) * dim;
            double mean = 0.0;
            for (int d = 0; d < dim; ++d) {
                const double rv = bf16_to_d(hres[off + d]) + bf16_to_d(hg[d]) * bf16_to_d(hx[off + d]);
                ref_res[off + d] = rv;
                mean += rv;
            }
            mean /= static_cast<double>(dim);
            double var = 0.0;
            for (int d = 0; d < dim; ++d) {
                const double df = ref_res[off + d] - mean;
                var += df * df;
            }
            const double inv = 1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps));
            for (int d = 0; d < dim; ++d) {
                const double sc = with_shift_scale ? bf16_to_d(hsc[d]) : 0.0;
                const double sh = with_shift_scale ? bf16_to_d(hsh[d]) : 0.0;
                ref_norm[off + d] = (1.0 + sc) * ((ref_res[off + d] - mean) * inv) + sh;
            }
        }
        Err e = compare_bf16_vs_f64(hno, ref_norm);
        bool res_ok = true;
        if (with_res_out) {
            const auto hro = dro.download();
            const Err er = compare_bf16_vs_f64(hro, ref_res);
            res_ok = !er.has_nan_inf && er.max_abs <= 0.04 && er.rel_l2 <= 0.005;
        } else {
            res_ok = dro.verify_poison_intact(0x21u);
        }
        const bool can_ok = dro.verify_canaries(name) && dno.verify_canaries(name);
        const bool ok = !e.has_nan_inf && e.max_abs <= 0.04 && e.rel_l2 <= 0.005 && res_ok && can_ok;
        report(name, ok, e, 0.04, 0.005);
    };

    run_case("gated_res_adaln_vec8_full", quick ? 16 : 64, quick ? 512 : 4096, true, true, 0);
    run_case("gated_res_adaln_vec8_no_mod_no_res", quick ? 8 : 32, quick ? 256 : 1024, false, false, 0);
    run_case("gated_res_adaln_scalar_odd_dim", 13, 317, true, true, 2);

    const int brows = quick ? 256 : 1024;
    const int bdim = quick ? 1024 : 4096;
    const size_t btot = static_cast<size_t>(brows) * bdim;
    GuardedBuf<__nv_bfloat16> dres(btot), dx(btot), dg(bdim), dsh(bdim), dsc(bdim), dro(btot), dno(btot);
    CUDA_CHECK(cudaMemsetAsync(dres.ptr(), 0x3C, btot * 2, stream));
    CUDA_CHECK(cudaMemsetAsync(dx.ptr(), 0x3C, btot * 2, stream));
    CUDA_CHECK(cudaMemsetAsync(dg.ptr(), 0x3C, bdim * 2, stream));
    CUDA_CHECK(cudaMemsetAsync(dsh.ptr(), 0x00, bdim * 2, stream));
    CUDA_CHECK(cudaMemsetAsync(dsc.ptr(), 0x00, bdim * 2, stream));
    const double bytes = static_cast<double>(btot) * 2.0 * 4.0 + static_cast<double>(bdim) * 2.0 * 3.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_gated_res_adaln_bf16(
            dres.cptr(), dx.cptr(), dg.cptr(), dsh.cptr(), dsc.cptr(), dro.ptr(), dno.ptr(),
            brows, bdim, eps, reinterpret_cast<es_stream_t>(stream)));
    });
    Err eb;
    report_roofline("gated_res_adaln_bf16_roofline", rm.ms > 0.0, eb, 0.0, 0.0, rm, "vec8-welford");
}

static void test_fp8_e4m3_to_bf16(bool quick, int warmup, int iters, cudaStream_t stream) {
    // Exhaustive check of all 256 E4M3FN byte encodings (normals, subnormals, +-0, NaN).
    std::vector<uint8_t> h256(256);
    for (int i = 0; i < 256; ++i) h256[i] = static_cast<uint8_t>(i);

    for (int pass = 0; pass < 2; ++pass) {
        const size_t n = (pass == 0) ? 256u : 253u;
        const size_t shift = (pass == 0) ? 0u : 1u;
        std::vector<uint8_t> hin(h256.begin(), h256.begin() + static_cast<ptrdiff_t>(n));
        GuardedBuf<uint8_t> dsrc(n, shift);
        GuardedBuf<uint16_t> ddst(n, pass == 0 ? 0u : 2u);
        dsrc.upload(hin);
        ddst.poison_and_verify(static_cast<uint8_t>(0x30 + pass));

        ES_CHECK(es_diff_fp8_e4m3_to_bf16(dsrc.cptr(), ddst.ptr(), static_cast<int64_t>(n), reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hgot = ddst.download();
        size_t mismatches = 0;
        for (size_t i = 0; i < n; ++i) {
            if (hgot[i] != ref_e4m3_to_bf16_bits(hin[i])) ++mismatches;
        }
        Err e;
        e.max_abs = static_cast<double>(mismatches);
        const bool ok = (mismatches == 0) && dsrc.verify_canaries("fp8_src") && ddst.verify_canaries("fp8_dst");
        report(pass == 0 ? "fp8_e4m3_to_bf16_all256_vec8" : "fp8_e4m3_to_bf16_scalar_tail",
               ok, e, 0.0, 0.0, "exact_bit_match");
    }

    const int64_t bn = quick ? (1 << 20) : (1 << 24);
    GuardedBuf<uint8_t> bsrc(static_cast<size_t>(bn));
    GuardedBuf<uint16_t> bdst(static_cast<size_t>(bn));
    CUDA_CHECK(cudaMemsetAsync(bsrc.ptr(), 0x3C, static_cast<size_t>(bn), stream));
    const double bytes = static_cast<double>(bn) * 3.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_fp8_e4m3_to_bf16(bsrc.cptr(), bdst.ptr(), bn, reinterpret_cast<es_stream_t>(stream)));
    });
    Err eb;
    report_roofline("fp8_e4m3_to_bf16_roofline", rm.ms > 0.0, eb, 0.0, 0.0, rm, "vec8-lut");
}

static void test_transpose_2d_bf16(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1703003u);
    auto run_case = [&](const char* name, int rows, int cols) {
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<uint16_t> hsrc(n);
        for (size_t i = 0; i < n; ++i) hsrc[i] = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
        GuardedBuf<uint16_t> dsrc(n), ddst(n);
        dsrc.upload(hsrc);
        ddst.poison_and_verify(0x41u);
        ES_CHECK(es_diff_transpose_2d_bf16(dsrc.cptr(), ddst.ptr(), rows, cols, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hgot = ddst.download();
        size_t mismatches = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (hgot[static_cast<size_t>(c) * rows + r] != hsrc[static_cast<size_t>(r) * cols + c]) {
                    ++mismatches;
                }
            }
        }
        Err e;
        e.max_abs = static_cast<double>(mismatches);
        const bool ok = (mismatches == 0) && ddst.verify_canaries(name);
        report(name, ok, e, 0.0, 0.0, "exact_bit_match");
    };

    run_case("transpose_2d_bf16_odd_73x115", 73, 115);
    run_case("transpose_2d_bf16_tall_257x33", 257, 33);

    const int br = quick ? 1024 : 4096;
    const int bc = quick ? 1024 : 4096;
    const size_t bn = static_cast<size_t>(br) * bc;
    GuardedBuf<uint16_t> bsrc(bn), bdst(bn);
    CUDA_CHECK(cudaMemsetAsync(bsrc.ptr(), 0x3C, bn * 2, stream));
    const double bytes = static_cast<double>(bn) * 4.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_transpose_2d_bf16(bsrc.cptr(), bdst.ptr(), br, bc, reinterpret_cast<es_stream_t>(stream)));
    });
    Err eb;
    report_roofline("transpose_2d_bf16_roofline", rm.ms > 0.0, eb, 0.0, 0.0, rm, "tiled-32x32");
}

static void test_patchify_and_unpatchify(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1704004u);
    for (int p : {1, 2, 4}) {
        const int n = 2, c = 16, h = 16 * (p == 1 ? 1 : p / 2), w = 24 * (p == 1 ? 1 : p / 2);
        const size_t total = static_cast<size_t>(n) * c * h * w;
        std::vector<uint16_t> hsrc(total);
        for (size_t i = 0; i < total; ++i) hsrc[i] = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);

        GuardedBuf<uint16_t> dsrc(total), dtok(total), drt(total);
        dsrc.upload(hsrc);
        dtok.poison_and_verify(0x51u);
        drt.poison_and_verify(0x52u);

        ES_CHECK(es_diff_patchify_bf16(dsrc.cptr(), dtok.ptr(), n, c, h, w, p, reinterpret_cast<es_stream_t>(stream)));
        ES_CHECK(es_diff_unpatchify_bf16(dtok.cptr(), drt.ptr(), n, c, h, w, p, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto htok = dtok.download();
        const auto hrt = drt.download();
        const int gh = h / p, gw = w / p;
        const int64_t p2 = static_cast<int64_t>(p) * p;
        const int64_t tdim = static_cast<int64_t>(c) * p2;
        const int64_t ntok = static_cast<int64_t>(gh) * gw;
        size_t mis_p = 0, mis_u = 0;
        for (int ni = 0; ni < n; ++ni) {
            for (int ch = 0; ch < c; ++ch) {
                for (int ih = 0; ih < h; ++ih) {
                    for (int iw = 0; iw < w; ++iw) {
                        const int64_t nchw = ((static_cast<int64_t>(ni) * c + ch) * h + ih) * w + iw;
                        const int64_t tok = static_cast<int64_t>(ih / p) * gw + (iw / p);
                        const int64_t dim = (static_cast<int64_t>(ch) * p + (ih % p)) * p + (iw % p);
                        const int64_t toff = (static_cast<int64_t>(ni) * ntok + tok) * tdim + dim;
                        if (htok[toff] != hsrc[nchw]) ++mis_p;
                        if (hrt[nchw] != hsrc[nchw]) ++mis_u;
                    }
                }
            }
        }
        Err ep, eu;
        ep.max_abs = static_cast<double>(mis_p);
        eu.max_abs = static_cast<double>(mis_u);
        char np[64], nu[64];
        std::snprintf(np, sizeof(np), "patchify_bf16_p%d_exact", p);
        std::snprintf(nu, sizeof(nu), "unpatchify_bf16_p%d_roundtrip", p);
        report(np, mis_p == 0 && dtok.verify_canaries(np), ep, 0.0, 0.0, "exact_bit_match");
        report(nu, mis_u == 0 && drt.verify_canaries(nu), eu, 0.0, 0.0, "exact_bit_match");
    }

    const int bn = 2, bc = 16, bh = quick ? 128 : 256, bw = quick ? 128 : 256, bp = 2;
    const size_t btot = static_cast<size_t>(bn) * bc * bh * bw;
    GuardedBuf<uint16_t> bsrc(btot), bdst(btot);
    CUDA_CHECK(cudaMemsetAsync(bsrc.ptr(), 0x3C, btot * 2, stream));
    const double bytes = static_cast<double>(btot) * 4.0;
    const RooflineMetrics rm_p = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_patchify_bf16(bsrc.cptr(), bdst.ptr(), bn, bc, bh, bw, bp, reinterpret_cast<es_stream_t>(stream)));
    });
    const RooflineMetrics rm_u = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_unpatchify_bf16(bdst.cptr(), bsrc.ptr(), bn, bc, bh, bw, bp, reinterpret_cast<es_stream_t>(stream)));
    });
    Err eb;
    report_roofline("patchify_bf16_roofline", rm_p.ms > 0.0, eb, 0.0, 0.0, rm_p, "nchw->tok");
    report_roofline("unpatchify_bf16_roofline", rm_u.ms > 0.0, eb, 0.0, 0.0, rm_u, "tok->nchw");
}

static void test_softmax_rows_bf16(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1705005u);
    auto run_case = [&](const char* name, int rows, int cols, int bias_rows, float scale, bool all_neg_inf_row) {
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<__nv_bfloat16> hx(n), hb(static_cast<size_t>(std::max(1, bias_rows)) * cols);
        fill_bf16(hx, rng, -4.0f, 4.0f);
        fill_bf16(hb, rng, -1.5f, 1.5f);
        if (all_neg_inf_row) {
            const float ninf = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < cols; ++c) hx[c] = f32_to_bf16(ninf);
        }
        GuardedBuf<__nv_bfloat16> dx(n), db(hb.size()), dout(n);
        dx.upload(hx);
        db.upload(hb);
        dout.poison_and_verify(0x61u);
        ES_CHECK(es_diff_softmax_rows_bf16(
            dx.cptr(), bias_rows > 0 ? db.cptr() : nullptr, dout.ptr(),
            rows, cols, bias_rows, scale, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hgot = dout.download();
        std::vector<double> ref(n, 0.0);
        for (int r = 0; r < rows; ++r) {
            const size_t off = static_cast<size_t>(r) * cols;
            const int brow = (bias_rows > 0) ? (r % bias_rows) : 0;
            double m = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < cols; ++c) {
                double v = bf16_to_d(hx[off + c]) * static_cast<double>(scale);
                if (bias_rows > 0) v += bf16_to_d(hb[static_cast<size_t>(brow) * cols + c]);
                if (v > m) m = v;
            }
            if (!std::isfinite(m)) continue;
            double l = 0.0;
            for (int c = 0; c < cols; ++c) {
                double v = bf16_to_d(hx[off + c]) * static_cast<double>(scale);
                if (bias_rows > 0) v += bf16_to_d(hb[static_cast<size_t>(brow) * cols + c]);
                const double e = std::exp(v - m);
                ref[off + c] = e;
                l += e;
            }
            for (int c = 0; c < cols; ++c) ref[off + c] /= l;
        }
        const Err e = compare_bf16_vs_f64(hgot, ref);
        const bool ok = !e.has_nan_inf && e.max_abs <= 0.01 && e.rel_l2 <= 0.008 && dout.verify_canaries(name);
        report(name, ok, e, 0.01, 0.008);
    };

    run_case("softmax_rows_bf16_no_bias", 32, 257, 0, 0.125f, false);
    run_case("softmax_rows_bf16_bcast_bias", 24, 513, 6, 0.25f, false);
    run_case("softmax_rows_bf16_all_neginf_safe", 4, 128, 0, 1.0f, true);

    const int br = quick ? 512 : 2048;
    const int bc = quick ? 512 : 1024;
    const size_t bn = static_cast<size_t>(br) * bc;
    GuardedBuf<__nv_bfloat16> bx(bn), bo(bn);
    CUDA_CHECK(cudaMemsetAsync(bx.ptr(), 0x3C, bn * 2, stream));
    const double bytes = static_cast<double>(bn) * 4.0;
    const RooflineMetrics rm = measure_roofline_stream(stream, warmup, iters, bytes, [&]() {
        ES_CHECK(es_diff_softmax_rows_bf16(bx.cptr(), nullptr, bo.ptr(), br, bc, 1, 0.125f, reinterpret_cast<es_stream_t>(stream)));
    });
    Err eb;
    report_roofline("softmax_rows_bf16_roofline", rm.ms > 0.0, eb, 0.0, 0.0, rm, "online-softmax");
}

static void test_fp32_sampler_helpers(bool quick, int warmup, int iters, cudaStream_t stream) {
    Rng rng(0xD1706006u);
    const int64_t n_vec = quick ? 65536 : 262144;
    const int64_t n_tail = 1027;

    auto check_eps_v = [&](const char* name, int64_t n, size_t shift, int32_t kind, float alpha, float sigma) {
        std::vector<float> hx(n), hp(n);
        fill_f32(hx, rng, -2.0f, 2.0f);
        fill_f32(hp, rng, -2.0f, 2.0f);
        GuardedBuf<float> dx(n, shift), dp(n, shift), dout(n, shift);
        dx.upload(hx);
        dp.upload(hp);
        dout.poison_and_verify(0x71u);
        ES_CHECK(es_diff_eps_v_to_x0_f32(dx.cptr(), dp.cptr(), dout.ptr(), n, alpha, sigma, kind, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hgot = dout.download();
        std::vector<double> ref(n);
        for (int64_t i = 0; i < n; ++i) {
            if (kind == 0) ref[i] = (static_cast<double>(hx[i]) - sigma * hp[i]) / alpha;
            else if (kind == 1) ref[i] = static_cast<double>(alpha) * hx[i] - static_cast<double>(sigma) * hp[i];
            else ref[i] = static_cast<double>(hx[i]) - static_cast<double>(sigma) * hp[i];
        }
        const Err e = compare_f32_vs_f64(hgot, ref);
        const bool ok = !e.has_nan_inf && e.max_abs <= 1e-5 && e.rel_l2 <= 1e-6 && dout.verify_canaries(name);
        report(name, ok, e, 1e-5, 1e-6);
    };
    check_eps_v("eps_v_to_x0_eps_vec4", n_vec, 0, 0, 0.72f, 0.69f);
    check_eps_v("eps_v_to_x0_vpred_tail", n_tail, 4, 1, 0.6f, 0.8f);
    check_eps_v("eps_v_to_x0_flow_vec4", n_vec, 0, 2, 1.0f, 0.35f);

    // edm_precond_f32
    for (int pass = 0; pass < 2; ++pass) {
        const int64_t n = pass == 0 ? n_vec : n_tail;
        const size_t sh = pass == 0 ? 0u : 4u;
        const float c_skip = 0.42f, c_out = 0.91f;
        std::vector<float> hx(n), hm(n);
        fill_f32(hx, rng, -2.5f, 2.5f);
        fill_f32(hm, rng, -2.5f, 2.5f);
        GuardedBuf<float> dx(n, sh), dm(n, sh), dout(n, sh);
        dx.upload(hx);
        dm.upload(hm);
        dout.poison_and_verify(0x73u);
        ES_CHECK(es_diff_edm_precond_f32(dx.cptr(), dm.cptr(), dout.ptr(), n, c_skip, c_out, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hgot = dout.download();
        std::vector<double> ref(n);
        for (int64_t i = 0; i < n; ++i) ref[i] = static_cast<double>(c_skip) * hx[i] + static_cast<double>(c_out) * hm[i];
        const Err e = compare_f32_vs_f64(hgot, ref);
        const char* nm = pass == 0 ? "edm_precond_f32_vec4" : "edm_precond_f32_tail";
        report(nm, !e.has_nan_inf && e.max_abs <= 1e-5 && e.rel_l2 <= 1e-6 && dout.verify_canaries(nm), e, 1e-5, 1e-6);
    }

    // ddim_x0_to_eps_f32 (normal, zero-sigma, subnormal-sigma overflow guard, tail)
    for (int mode = 0; mode < 3; ++mode) {
        const int64_t n = (mode == 2) ? n_tail : n_vec;
        const size_t sh = (mode == 2) ? 4u : 0u;
        const float alpha = 0.85f;
        const float sigma = (mode == 1) ? 0.0f : 0.52f;
        std::vector<float> hx(n), hx0(n);
        fill_f32(hx, rng, -2.0f, 2.0f);
        fill_f32(hx0, rng, -2.0f, 2.0f);
        GuardedBuf<float> dx(n, sh), dx0(n, sh), dout(n, sh);
        dx.upload(hx);
        dx0.upload(hx0);
        dout.poison_and_verify(0x74u);
        ES_CHECK(es_diff_ddim_x0_to_eps_f32(dx.cptr(), dx0.cptr(), dout.ptr(), n, alpha, sigma, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hgot = dout.download();
        std::vector<double> ref(n, 0.0);
        if (sigma != 0.0f) {
            for (int64_t i = 0; i < n; ++i) ref[i] = (static_cast<double>(hx[i]) - static_cast<double>(alpha) * hx0[i]) / sigma;
        }
        const Err e = compare_f32_vs_f64(hgot, ref);
        const char* nm = (mode == 0) ? "ddim_x0_to_eps_f32_vec4"
                        : (mode == 1) ? "ddim_x0_to_eps_f32_sigma0"
                                      : "ddim_x0_to_eps_f32_tail";
        report(nm, !e.has_nan_inf && e.max_abs <= 1e-5 && e.rel_l2 <= 1e-6 && dout.verify_canaries(nm), e, 1e-5, 1e-6);
    }

    // Subnormal sigma whose reciprocal overflows to Inf must safely output zeros.
    {
        const int64_t n = 64;
        std::vector<float> hx(n, 1.0f), hx0(n, 0.5f);
        GuardedBuf<float> dx(n), dx0(n), dout(n);
        dx.upload(hx);
        dx0.upload(hx0);
        dout.poison_and_verify(0x75u);
        ES_CHECK(es_diff_ddim_x0_to_eps_f32(dx.cptr(), dx0.cptr(), dout.ptr(), n, 0.9f, 1e-42f, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hgot = dout.download();
        std::vector<double> ref(n, 0.0);
        const Err e = compare_f32_vs_f64(hgot, ref);
        report("ddim_x0_to_eps_f32_subnorm_safe", !e.has_nan_inf && e.max_abs == 0.0 && dout.verify_canaries("ddim_sub"), e, 0.0, 0.0);
    }

    // Roofline timing across all 3 FP32 elementwise kernels.
    const int64_t bn = quick ? (1 << 20) : (1 << 23);
    GuardedBuf<float> ba(bn), bb(bn), bo(bn);
    CUDA_CHECK(cudaMemsetAsync(ba.ptr(), 0x3F, bn * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(bb.ptr(), 0x3E, bn * 4, stream));
    const double bytes3 = static_cast<double>(bn) * 12.0;
    Err eb;
    report_roofline("eps_v_to_x0_f32_roofline", true, eb, 0.0, 0.0,
        measure_roofline_stream(stream, warmup, iters, bytes3, [&]() {
            ES_CHECK(es_diff_eps_v_to_x0_f32(ba.cptr(), bb.cptr(), bo.ptr(), bn, 0.7f, 0.7f, 1, reinterpret_cast<es_stream_t>(stream)));
        }), "vec4-fma");
    report_roofline("edm_precond_f32_roofline", true, eb, 0.0, 0.0,
        measure_roofline_stream(stream, warmup, iters, bytes3, [&]() {
            ES_CHECK(es_diff_edm_precond_f32(ba.cptr(), bb.cptr(), bo.ptr(), bn, 0.4f, 0.9f, reinterpret_cast<es_stream_t>(stream)));
        }), "vec4-fma");
    report_roofline("ddim_x0_to_eps_f32_roofline", true, eb, 0.0, 0.0,
        measure_roofline_stream(stream, warmup, iters, bytes3, [&]() {
            ES_CHECK(es_diff_ddim_x0_to_eps_f32(ba.cptr(), bb.cptr(), bo.ptr(), bn, 0.8f, 0.5f, reinterpret_cast<es_stream_t>(stream)));
        }), "vec4-fma");
}

static void test_fill_u16_and_broadcast_f32(bool quick, int warmup, int iters, cudaStream_t stream) {
    // fill_u16 (vec8 + misaligned tail)
    for (int pass = 0; pass < 2; ++pass) {
        const int64_t n = pass == 0 ? 4096 : 1031;
        const size_t sh = pass == 0 ? 0u : 2u;
        const uint16_t val = static_cast<uint16_t>(pass == 0 ? 0xBEEFu : 0x3C5Au);
        GuardedBuf<uint16_t> dst(n, sh);
        dst.poison_and_verify(static_cast<uint8_t>(0x80 + pass));
        ES_CHECK(es_diff_fill_u16(dst.ptr(), val, n, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h = dst.download();
        size_t mis = 0;
        for (int64_t i = 0; i < n; ++i) if (h[i] != val) ++mis;
        Err e;
        e.max_abs = static_cast<double>(mis);
        const char* nm = pass == 0 ? "fill_u16_vec8_exact" : "fill_u16_scalar_tail";
        report(nm, mis == 0 && dst.verify_canaries(nm), e, 0.0, 0.0, "exact_bit_match");
    }

    // broadcast_f32 (vec4 + misaligned tail)
    for (int pass = 0; pass < 2; ++pass) {
        const int64_t n = pass == 0 ? 4096 : 1027;
        const size_t sh = pass == 0 ? 0u : 4u;
        const float val = pass == 0 ? -3.1415925f : 0.0078125f;
        uint32_t vbits = 0;
        std::memcpy(&vbits, &val, 4);
        GuardedBuf<float> dst(n, sh);
        dst.poison_and_verify(static_cast<uint8_t>(0x90 + pass));
        ES_CHECK(es_diff_broadcast_f32(dst.ptr(), val, n, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h = dst.download();
        size_t mis = 0;
        for (int64_t i = 0; i < n; ++i) {
            uint32_t gb = 0;
            std::memcpy(&gb, &h[i], 4);
            if (gb != vbits) ++mis;
        }
        Err e;
        e.max_abs = static_cast<double>(mis);
        const char* nm = pass == 0 ? "broadcast_f32_vec4_exact" : "broadcast_f32_scalar_tail";
        report(nm, mis == 0 && dst.verify_canaries(nm), e, 0.0, 0.0, "exact_bit_match");
    }

    const int64_t bn = quick ? (1 << 20) : (1 << 24);
    GuardedBuf<uint16_t> bu16(bn);
    GuardedBuf<float> bf32(bn);
    Err eb;
    report_roofline("fill_u16_roofline", true, eb, 0.0, 0.0,
        measure_roofline_stream(stream, warmup, iters, static_cast<double>(bn) * 2.0, [&]() {
            ES_CHECK(es_diff_fill_u16(bu16.ptr(), 0x1234u, bn, reinterpret_cast<es_stream_t>(stream)));
        }), "vec8-store");
    report_roofline("broadcast_f32_roofline", true, eb, 0.0, 0.0,
        measure_roofline_stream(stream, warmup, iters, static_cast<double>(bn) * 4.0, [&]() {
            ES_CHECK(es_diff_broadcast_f32(bf32.ptr(), 1.25f, bn, reinterpret_cast<es_stream_t>(stream)));
        }), "vec4-store");
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    const int warmup = bench ? 10 : 3;
    const int iters = bench ? 50 : 10;

    print_vram_header("diffusion_helpers");
    run_canary_self_test();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_invalid_args_and_poison(stream);
    test_gated_res_adaln(quick, warmup, iters, stream);
    test_fp8_e4m3_to_bf16(quick, warmup, iters, stream);
    test_transpose_2d_bf16(quick, warmup, iters, stream);
    test_patchify_and_unpatchify(quick, warmup, iters, stream);
    test_softmax_rows_bf16(quick, warmup, iters, stream);
    test_fp32_sampler_helpers(quick, warmup, iters, stream);
    test_fill_u16_and_broadcast_f32(quick, warmup, iters, stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return print_suite_summary("diffusion_helpers");
}
