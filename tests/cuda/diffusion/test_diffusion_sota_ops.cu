// Scope: 5-pillar CUDA proof suite for diffusion SOTA quantized/FP8 kernels
//   (SVDQuant/Nunchaku W4A4 __dp4a + BF16 low-rank residual, and FP8 E4M3 linear
//   with native m16n8k32 E4M3 MMA and sm_87 BF16 m16n8k16 MMA fallback).
// Pillars: independent FP64 CPU oracles, real dims, NaN poison + 256B OOB canaries,
//   sabotage negative controls (null w_scale, bad group_size, NaN propagation,
//   force_sm87_path silicon proof), and HBM/TFLOP roofline timing.

#include "nc_proof_common.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
es_status_t es_diff_svdquant_pack_w4(
    const void* w_bf16,
    uint8_t* w_packed,
    float* w_scale,
    float* w_zero,
    int32_t n,
    int32_t k,
    int32_t group_size,
    es_stream_t stream);

es_status_t es_diff_svdquant_quant_act_w4(
    const void* x_bf16,
    uint8_t* x_packed,
    float* x_scale,
    float* x_zero,
    int32_t m,
    int32_t k,
    int32_t group_size,
    es_stream_t stream);

es_status_t es_diff_svdquant_w4a4_bf16(
    const void* x_bf16,
    const uint8_t* w_packed,
    const float* w_scale,
    const float* w_zero,
    const void* l1_bf16,
    const void* l2_bf16,
    const void* bias_bf16,
    void* out_bf16,
    uint8_t* x_packed_scratch,
    float* x_scale_scratch,
    float* x_zero_scratch,
    float* tmp_lr_scratch,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group_size,
    int32_t rank,
    int32_t symmetric,
    es_stream_t stream);

es_status_t es_diff_linear_fp8_e4m3_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const float* w_scale,
    const void* bias_bf16,
    void* out_bf16,
    uint8_t* x_fp8_scratch,
    float* x_scale_scratch,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t force_sm87_path,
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

static inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }
static inline float bf16_to_f32(__nv_bfloat16 b) { return __bfloat162float(b); }

static inline int32_t unpack_i4_lo(uint8_t byte) {
    int32_t v = static_cast<int32_t>(byte & 0x0Fu);
    return (v & 8) ? (v - 16) : v;
}

static inline int32_t unpack_i4_hi(uint8_t byte) {
    int32_t v = static_cast<int32_t>((byte >> 4) & 0x0Fu);
    return (v & 8) ? (v - 16) : v;
}

static inline double e4m3_to_f64_cpu(uint8_t bits) {
    const int sign = (bits & 0x80u) ? -1 : 1;
    const int exp = (bits >> 3) & 0x0Fu;
    const int mant = bits & 0x07u;
    if (exp == 15 && mant == 7) return std::numeric_limits<double>::quiet_NaN();
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
}

static inline uint8_t f32_to_e4m3_cpu_sat(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (mag >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (mag == 0u) return static_cast<uint8_t>(sign);
    const uint32_t e = (mag >> 23) & 0xFFu;
    const uint32_t m = mag & 0x7FFFFFu;
    if (e < 121u) {
        if (e < 117u) return static_cast<uint8_t>(sign);
        const uint32_t mant24 = (1u << 23) | m;
        const uint32_t rsh = 20u + (121u - e);
        uint32_t q = mant24 >> rsh;
        const uint32_t rem = mant24 & ((1u << rsh) - 1u);
        const uint32_t half = 1u << (rsh - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    uint32_t e4 = e - 120u;
    uint32_t q = m >> 20;
    const uint32_t rem = m & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
    if (q == 8u) {
        q = 0u;
        ++e4;
    }
    if (e4 > 15u || (e4 == 15u && q > 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (e4 << 3) | q);
}

static Err compare_bf16_vs_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
    Err e;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(bf16_to_f32(got[i]));
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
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

template <typename Fn>
static RooflineMetrics measure_stream(cudaStream_t stream, int warmup, int iters, double min_bytes, Fn&& fn) {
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

static void cpu_pack_i4_ref(
    const std::vector<__nv_bfloat16>& src,
    int rows,
    int k,
    int gs,
    bool asym,
    std::vector<uint8_t>& packed,
    std::vector<float>& scale,
    std::vector<float>& zero)
{
    const int ng = k / gs;
    packed.assign(static_cast<size_t>(rows) * (k / 2), 0u);
    scale.assign(static_cast<size_t>(rows) * ng, 0.0f);
    zero.assign(static_cast<size_t>(rows) * ng, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < ng; ++g) {
            const int gidx = r * ng + g;
            const int k0 = g * gs;
            double vmin = 0.0, vmax = 0.0, amax = 0.0;
            for (int j = 0; j < gs; ++j) {
                const double v = static_cast<double>(bf16_to_f32(src[static_cast<size_t>(r) * k + k0 + j]));
                if (j == 0) {
                    vmin = vmax = v;
                    amax = std::fabs(v);
                } else {
                    if (v < vmin) vmin = v;
                    if (v > vmax) vmax = v;
                    if (std::fabs(v) > amax) amax = std::fabs(v);
                }
            }
            double s = 0.0, zp = 0.0;
            if (asym) {
                const double range = vmax - vmin;
                s = (range > 0.0) ? (range / 15.0) : 0.0;
                zp = (s > 0.0) ? std::max(-8.0, std::min(7.0, std::rint(-8.0 - vmin / s))) : 0.0;
            } else {
                s = (amax > 0.0) ? (amax / 7.0) : 0.0;
                zp = 0.0;
            }
            scale[gidx] = static_cast<float>(s);
            zero[gidx] = static_cast<float>(zp);
            const double inv_s = (s > 0.0) ? (1.0 / s) : 0.0;
            for (int b = 0; b < gs / 2; ++b) {
                const double v0 = static_cast<double>(bf16_to_f32(src[static_cast<size_t>(r) * k + k0 + b * 2]));
                const double v1 = static_cast<double>(bf16_to_f32(src[static_cast<size_t>(r) * k + k0 + b * 2 + 1]));
                const int32_t q0 = static_cast<int32_t>(std::max(-8.0, std::min(7.0, std::rint(v0 * inv_s + zp))));
                const int32_t q1 = static_cast<int32_t>(std::max(-8.0, std::min(7.0, std::rint(v1 * inv_s + zp))));
                packed[static_cast<size_t>(r) * (k / 2) + (k0 / 2) + b] =
                    static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

static void test_invalid_args_and_poison(cudaStream_t stream) {
    GuardedBuf<__nv_bfloat16> x(256), l1(256), l2(256), out(256);
    GuardedBuf<uint8_t> wp(128), xp(128);
    GuardedBuf<float> ws(16), wz(16), xs(16), xz(16), lr(64);
    out.poison_and_verify(0x5Au);

    // FP8 strict null w_scale enforcement + other null/bad-dim checks.
    const es_status_t f1 = es_diff_linear_fp8_e4m3_bf16(
        x.cptr(), wp.cptr(), nullptr, nullptr, out.ptr(), xp.ptr(), xs.ptr(), 16, 32, 16, 0, reinterpret_cast<es_stream_t>(stream));
    const es_status_t f2 = es_diff_linear_fp8_e4m3_bf16(
        nullptr, wp.cptr(), ws.cptr(), nullptr, out.ptr(), xp.ptr(), xs.ptr(), 16, 32, 16, 0, reinterpret_cast<es_stream_t>(stream));
    const es_status_t f3 = es_diff_linear_fp8_e4m3_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), nullptr, out.ptr(), nullptr, xs.ptr(), 16, 32, 16, 0, reinterpret_cast<es_stream_t>(stream));
    const es_status_t f4 = es_diff_linear_fp8_e4m3_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), nullptr, out.ptr(), xp.ptr(), nullptr, 16, 32, 16, 0, reinterpret_cast<es_stream_t>(stream));
    const es_status_t f5 = es_diff_linear_fp8_e4m3_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), nullptr, out.ptr(), xp.ptr(), xs.ptr(), 0, 32, 16, 0, reinterpret_cast<es_stream_t>(stream));

    // SVDQuant group_size % 32 != 0, k % group_size != 0, missing asymmetric zero-points, missing lr mats.
    const es_status_t s1 = es_diff_svdquant_pack_w4(x.cptr(), wp.ptr(), ws.ptr(), nullptr, 4, 64, 16, reinterpret_cast<es_stream_t>(stream));
    const es_status_t s2 = es_diff_svdquant_pack_w4(x.cptr(), wp.ptr(), ws.ptr(), nullptr, 4, 64, 48, reinterpret_cast<es_stream_t>(stream));
    const es_status_t s3 = es_diff_svdquant_pack_w4(x.cptr(), wp.ptr(), ws.ptr(), nullptr, 4, 96, 64, reinterpret_cast<es_stream_t>(stream));
    const es_status_t s4 = es_diff_svdquant_w4a4_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), nullptr, nullptr, nullptr, nullptr, out.ptr(),
        xp.ptr(), xs.ptr(), xz.ptr(), nullptr, 8, 8, 64, 32, 0, 0, reinterpret_cast<es_stream_t>(stream));
    const es_status_t s5 = es_diff_svdquant_w4a4_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), wz.cptr(), nullptr, nullptr, nullptr, out.ptr(),
        xp.ptr(), xs.ptr(), nullptr, nullptr, 8, 8, 64, 32, 0, 0, reinterpret_cast<es_stream_t>(stream));
    const es_status_t s6 = es_diff_svdquant_w4a4_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), nullptr, nullptr, l2.cptr(), nullptr, out.ptr(),
        xp.ptr(), xs.ptr(), nullptr, nullptr, 8, 8, 64, 32, 4, 1, reinterpret_cast<es_stream_t>(stream));
    const es_status_t s7 = es_diff_svdquant_w4a4_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), nullptr, l1.cptr(), nullptr, nullptr, out.ptr(),
        xp.ptr(), xs.ptr(), nullptr, nullptr, 8, 8, 64, 32, 4, 1, reinterpret_cast<es_stream_t>(stream));
    const es_status_t s8 = es_diff_svdquant_w4a4_bf16(
        x.cptr(), wp.cptr(), ws.cptr(), nullptr, nullptr, nullptr, nullptr, out.ptr(),
        nullptr, xs.ptr(), nullptr, lr.ptr(), 8, 8, 64, 32, 0, 1, reinterpret_cast<es_stream_t>(stream));

    const bool ok =
        f1 == ES_ERR_INVALID_ARG && f2 == ES_ERR_INVALID_ARG && f3 == ES_ERR_INVALID_ARG &&
        f4 == ES_ERR_INVALID_ARG && f5 == ES_ERR_INVALID_ARG &&
        s1 == ES_ERR_INVALID_ARG && s2 == ES_ERR_INVALID_ARG && s3 == ES_ERR_INVALID_ARG &&
        s4 == ES_ERR_INVALID_ARG && s5 == ES_ERR_INVALID_ARG && s6 == ES_ERR_INVALID_ARG &&
        s7 == ES_ERR_INVALID_ARG && s8 == ES_ERR_INVALID_ARG &&
        out.verify_poison_intact(0x5Au);
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("sota_invalid_args_null_wscale_poison", ok, e, 0.0, 0.0,
           "sabotage=null_w_scale+bad_group+poison_intact");
}

static void test_nan_propagation(cudaStream_t stream) {
    const int m = 8, k = 64, n = 16, gs = 32;
    std::vector<__nv_bfloat16> hx(m * k, f32_to_bf16(1.0f));
    const uint16_t nan_bits = 0x7FC1u;
    hx[2 * k + 19] = *reinterpret_cast<const __nv_bfloat16*>(&nan_bits);

    GuardedBuf<__nv_bfloat16> dx(m * k), dout(m * n);
    GuardedBuf<uint8_t> dwp(n * k / 2), dxp(m * k / 2), dw8(n * k), dx8(m * k);
    GuardedBuf<float> dws(n * (k / gs)), dxs(m * (k / gs)), dw8s(n), dx8s(m);
    dx.upload(hx);

    std::vector<uint8_t> hw_p(n * k / 2, 0x22u), hw8(n * k, 0x38u);  // 0x38 = 1.0 in E4M3
    std::vector<float> hws(n * (k / gs), 0.5f), hw8s(n, 0.5f);
    dwp.upload(hw_p);
    dws.upload(hws);
    dw8.upload(hw8);
    dw8s.upload(hw8s);

    // SVDQuant NaN propagation.
    ES_CHECK(es_diff_svdquant_w4a4_bf16(
        dx.cptr(), dwp.cptr(), dws.cptr(), nullptr, nullptr, nullptr, nullptr, dout.ptr(),
        dxp.ptr(), dxs.ptr(), nullptr, nullptr, m, n, k, gs, 0, 1, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto hxs = dxs.download();
    auto ho_sq = dout.download();
    const bool sq_nan_ok = std::isnan(hxs[2 * (k / gs) + 0]) &&
                           !std::isnan(hxs[0]) &&
                           std::isnan(bf16_to_f32(ho_sq[2 * n + 0])) &&
                           std::isfinite(bf16_to_f32(ho_sq[0]));

    // FP8 E4M3 NaN propagation.
    ES_CHECK(es_diff_linear_fp8_e4m3_bf16(
        dx.cptr(), dw8.cptr(), dw8s.cptr(), nullptr, dout.ptr(), dx8.ptr(), dx8s.ptr(),
        m, k, n, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto hx8s = dx8s.download();
    auto ho_f8 = dout.download();
    const bool f8_nan_ok = std::isnan(hx8s[2]) &&
                           !std::isnan(hx8s[0]) &&
                           std::isnan(bf16_to_f32(ho_f8[2 * n + 0])) &&
                           std::isfinite(bf16_to_f32(ho_f8[0]));

    const bool ok = sq_nan_ok && f8_nan_ok;
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("sota_nan_propagation_loud_alarm", ok, e, 0.0, 0.0, "sabotage=injected_qNaN");
}

static void test_sota_edge_cases(cudaStream_t stream) {
    // 1. SVDQuant constant-nonzero asymmetric groups (+2.5 and -2.5) must decode to c, NOT 0.
    // 2. SVDQuant huge-range group (-2e38 .. +2e38) must keep finite scale & not collapse.
    // 3. Subnormal amax (~1e-38) must flush cleanly to scale=0, out=0 (zero NaN).
    const int n = 4, k = 64, gs = 32, ng = k / gs;
    std::vector<__nv_bfloat16> hw(n * k, f32_to_bf16(0.0f));
    for (int c = 0; c < k; ++c) {
        hw[0 * k + c] = f32_to_bf16(2.5f);
        hw[1 * k + c] = f32_to_bf16(-2.5f);
        hw[2 * k + c] = f32_to_bf16((c & 1) ? 2.0e38f : -2.0e38f);
        hw[3 * k + c] = f32_to_bf16(1.0e-38f);
    }
    GuardedBuf<__nv_bfloat16> dw(n * k);
    GuardedBuf<uint8_t> dwp(n * (k / 2));
    GuardedBuf<float> dws(n * ng), dwz(n * ng);
    dw.upload(hw);
    ES_CHECK(es_diff_svdquant_pack_w4(dw.cptr(), dwp.ptr(), dws.ptr(), dwz.ptr(), n, k, gs, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hp = dwp.download();
    const auto hs = dws.download();
    const auto hz = dwz.download();
    const float deq0 = (unpack_i4_lo(hp[0 * (k / 2)]) - hz[0 * ng]) * hs[0 * ng];
    const float deq1 = (unpack_i4_lo(hp[1 * (k / 2)]) - hz[1 * ng]) * hs[1 * ng];
    const bool const_ok = (std::fabs(deq0 - 2.5f) < 0.05f) && (std::fabs(deq1 - (-2.5f)) < 0.05f);
    const int q2_lo = unpack_i4_lo(hp[2 * (k / 2)]);
    const int q2_hi = unpack_i4_hi(hp[2 * (k / 2)]);
    const bool huge_ok = std::isfinite(hs[2 * ng]) && hs[2 * ng] > 1e36f && (q2_lo != q2_hi);
    const bool sub_sq_ok = (hs[3 * ng] == 0.0f) && (hz[3 * ng] == 0.0f) && (hp[3 * (k / 2)] == 0u);
    Err esq; esq.max_abs = (const_ok && huge_ok && sub_sq_ok) ? 0.0 : 1.0;
    report("svdquant_const_huge_subnormal_edges", const_ok && huge_ok && sub_sq_ok, esq, 0.0, 0.0,
           "const+2e38+1e-38");

    // 4. FP8 E4M3 subnormal amax (~1e-38) row flush + gridDim.y > 65535 rejection.
    const int fm = 4, fk = 64, fn = 16;
    std::vector<__nv_bfloat16> fx(fm * fk, f32_to_bf16(1.0e-38f));
    GuardedBuf<__nv_bfloat16> dfx(fm * fk), dfo(fm * fn);
    GuardedBuf<uint8_t> dw8(fn * fk), dx8(fm * fk);
    GuardedBuf<float> dws8(fn), dxs8(fm);
    dfx.upload(fx);
    std::vector<uint8_t> hw8(fn * fk, 0x38u);
    std::vector<float> hws8(fn, 1.0f);
    dw8.upload(hw8); dws8.upload(hws8);
    ES_CHECK(es_diff_linear_fp8_e4m3_bf16(dfx.cptr(), dw8.cptr(), dws8.cptr(), nullptr, dfo.ptr(),
                                           dx8.ptr(), dxs8.ptr(), fm, fk, fn, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto hxs8 = dxs8.download();
    const auto hx8 = dx8.download();
    const auto ho8 = dfo.download();
    bool sub_f8_ok = true;
    for (int i = 0; i < fm; ++i) if (hxs8[i] != 0.0f) sub_f8_ok = false;
    for (uint8_t b : hx8) if (b != 0u) sub_f8_ok = false;
    for (auto v : ho8) if (bf16_to_f32(v) != 0.0f) sub_f8_ok = false;
    dfo.poison_and_verify(0x63u);
    const es_status_t gy_sq = es_diff_svdquant_w4a4_bf16(
        dfx.cptr(), dwp.cptr(), dws.cptr(), nullptr, nullptr, nullptr, nullptr, dfo.ptr(),
        dx8.ptr(), dxs8.ptr(), nullptr, nullptr, 65536 * 64, fn, fk, 32, 0, 1, reinterpret_cast<es_stream_t>(stream));
    const es_status_t gy_sq_lr_null = es_diff_svdquant_w4a4_bf16(
        dfx.cptr(), dwp.cptr(), dws.cptr(), nullptr, dfx.cptr(), dfx.cptr(), nullptr, dfo.ptr(),
        dx8.ptr(), dxs8.ptr(), nullptr, nullptr, 65536 * 16, fn, fk, 32, 16, 1, reinterpret_cast<es_stream_t>(stream));
    const es_status_t gy_sq_lr_tmp = es_diff_svdquant_w4a4_bf16(
        dfx.cptr(), dwp.cptr(), dws.cptr(), nullptr, dfx.cptr(), dfx.cptr(), nullptr, dfo.ptr(),
        dx8.ptr(), dxs8.ptr(), nullptr, dws.ptr(), 65536 * 16, fn, fk, 32, 16, 1, reinterpret_cast<es_stream_t>(stream));
    const es_status_t gx_q_pack = es_diff_svdquant_pack_w4(
        dfx.cptr(), dx8.ptr(), dxs8.ptr(), nullptr, 1000000, 2000000, 32, reinterpret_cast<es_stream_t>(stream));
    const es_status_t gx_q_act = es_diff_svdquant_quant_act_w4(
        dfx.cptr(), dx8.ptr(), dxs8.ptr(), nullptr, 1000000, 2000000, 32, reinterpret_cast<es_stream_t>(stream));
    const es_status_t gx_w4_q = es_diff_svdquant_w4a4_bf16(
        dfx.cptr(), dwp.cptr(), dws.cptr(), nullptr, nullptr, nullptr, nullptr, dfo.ptr(),
        dx8.ptr(), dxs8.ptr(), nullptr, nullptr, 1000000, fn, 2000000, 32, 0, 1, reinterpret_cast<es_stream_t>(stream));
    const es_status_t gy_f8 = es_diff_linear_fp8_e4m3_bf16(
        dfx.cptr(), dw8.cptr(), dws8.cptr(), nullptr, dfo.ptr(),
        dx8.ptr(), dxs8.ptr(), 65536 * 64, fk, fn, 0, reinterpret_cast<es_stream_t>(stream));
    const bool gy_ok =
        (gy_sq == ES_ERR_INVALID_ARG) &&
        (gy_sq_lr_null == ES_ERR_INVALID_ARG) &&
        (gy_sq_lr_tmp == ES_ERR_INVALID_ARG) &&
        (gx_q_pack == ES_ERR_INVALID_ARG) &&
        (gx_q_act == ES_ERR_INVALID_ARG) &&
        (gx_w4_q == ES_ERR_INVALID_ARG) &&
        (gy_f8 == ES_ERR_INVALID_ARG) &&
        (cudaGetLastError() == cudaSuccess) &&
        dfo.verify_poison_intact(0x63u) &&
        dfo.verify_canaries("gy_out") &&
        dx8.verify_canaries("gy_x8") &&
        dxs8.verify_canaries("gy_xs8") &&
        dwp.verify_canaries("gy_wp") &&
        dws.verify_canaries("gy_ws");
    Err ef8;
    ef8.max_abs = (sub_f8_ok && gy_ok) ? 0.0 : 1.0;
    report("fp8_subnormal_flush_and_grid_y_guard", sub_f8_ok && gy_ok, ef8, 0.0, 0.0,
           "subnormal+w4_gy+lr_gy+q_gx+fp8_gy+poison");
}

static void test_svdquant_pack_and_quant(cudaStream_t stream) {
    Rng rng(0x50110001u);
    const int n = 64, k = 256;
    const int group_sizes[3] = {32, 64, 128};

    std::vector<__nv_bfloat16> hw(static_cast<size_t>(n) * k);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
            if (r == 7) {
                hw[static_cast<size_t>(r) * k + c] = f32_to_bf16(0.0f);  // zero-row edge case
            } else {
                const float shift = (r % 2 == 0) ? 1.5f : -0.75f;
                hw[static_cast<size_t>(r) * k + c] = f32_to_bf16(rng.uniform(-2.0f, 2.0f) + shift);
            }
        }
    }
    GuardedBuf<__nv_bfloat16> dw(hw.size());
    dw.upload(hw);

    for (int gi = 0; gi < 3; ++gi) {
        const int gs = group_sizes[gi];
        const int ng = k / gs;
        for (int asym = 0; asym <= 1; ++asym) {
            GuardedBuf<uint8_t> dwp(static_cast<size_t>(n) * (k / 2));
            GuardedBuf<float> dws(static_cast<size_t>(n) * ng), dwz(static_cast<size_t>(n) * ng);
            dwp.poison_and_verify(0xA5u);
            dws.poison_and_verify(0x5Au);
            dwz.poison_and_verify(0x3Cu);

            ES_CHECK(es_diff_svdquant_pack_w4(
                dw.cptr(), dwp.ptr(), dws.ptr(), asym ? dwz.ptr() : nullptr, n, k, gs, reinterpret_cast<es_stream_t>(stream)));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            auto hp = dwp.download();
            auto hs = dws.download();
            auto hz = dwz.download();

            std::vector<uint8_t> rp;
            std::vector<float> rs, rz;
            cpu_pack_i4_ref(hw, n, k, gs, asym != 0, rp, rs, rz);

            Err e;
            int nibble_diff = 0;
            for (size_t i = 0; i < rs.size(); ++i) {
                const double ds = std::fabs(static_cast<double>(hs[i]) - static_cast<double>(rs[i]));
                if (ds > e.max_abs) e.max_abs = ds;
                if (asym) {
                    const double dz = std::fabs(static_cast<double>(hz[i]) - static_cast<double>(rz[i]));
                    if (dz > e.max_abs) e.max_abs = dz;
                }
            }
            for (size_t i = 0; i < rp.size(); ++i) {
                if (unpack_i4_lo(hp[i]) != unpack_i4_lo(rp[i])) ++nibble_diff;
                if (unpack_i4_hi(hp[i]) != unpack_i4_hi(rp[i])) ++nibble_diff;
            }
            e.rel_l2 = static_cast<double>(nibble_diff) / static_cast<double>(rp.size() * 2);
            const bool ok = (e.max_abs <= 1e-5) && (e.rel_l2 <= 0.002) &&
                            dwp.verify_canaries("sq_p") && dws.verify_canaries("sq_s");
            char name[96];
            std::snprintf(name, sizeof(name), "svdquant_pack_w4_gs%d_%s", gs, asym ? "asym" : "sym");
            report(name, ok, e, 1e-5, 0.002);
        }
    }
}

static void run_svdquant_case(
    const char* name,
    int m, int n, int k, int gs, int rank,
    bool asym, bool with_bias, bool use_tmp_lr,
    cudaStream_t stream,
    bool bench, int warmup, int iters)
{
    Rng rng(0x50220001u ^ static_cast<uint32_t>(m * 131 + n * 17 + k + rank * 7 + (asym ? 3 : 0)));
    const int ng = k / gs;

    std::vector<__nv_bfloat16> hx(static_cast<size_t>(m) * k);
    std::vector<__nv_bfloat16> hw(static_cast<size_t>(n) * k);
    std::vector<__nv_bfloat16> hl1(static_cast<size_t>(k) * std::max(rank, 1));
    std::vector<__nv_bfloat16> hl2(static_cast<size_t>(std::max(rank, 1)) * n);
    std::vector<__nv_bfloat16> hb(n);

    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(rng.uniform(-1.5f, 2.0f) + (asym ? 1.0f : 0.0f));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(rng.uniform(-1.0f, 1.5f) + (asym ? -0.8f : 0.0f));
    for (size_t i = 0; i < hl1.size(); ++i) hl1[i] = f32_to_bf16(rng.uniform(-0.25f, 0.25f));
    for (size_t i = 0; i < hl2.size(); ++i) hl2[i] = f32_to_bf16(rng.uniform(-0.25f, 0.25f));
    for (int i = 0; i < n; ++i) hb[i] = f32_to_bf16(rng.uniform(-0.5f, 0.5f));

    GuardedBuf<__nv_bfloat16> dx(hx.size()), dw(hw.size()), dl1(hl1.size()), dl2(hl2.size()), db(n);
    GuardedBuf<__nv_bfloat16> dout(static_cast<size_t>(m) * n);
    GuardedBuf<uint8_t> dwp(static_cast<size_t>(n) * (k / 2)), dxp(static_cast<size_t>(m) * (k / 2));
    GuardedBuf<float> dws(static_cast<size_t>(n) * ng), dwz(static_cast<size_t>(n) * ng);
    GuardedBuf<float> dxs(static_cast<size_t>(m) * ng), dxz(static_cast<size_t>(m) * ng);
    GuardedBuf<float> dlr(static_cast<size_t>(m) * std::max(rank, 1));

    dx.upload(hx);
    dw.upload(hw);
    dl1.upload(hl1);
    dl2.upload(hl2);
    db.upload(hb);
    dout.poison_and_verify(0x77u);

    ES_CHECK(es_diff_svdquant_pack_w4(
        dw.cptr(), dwp.ptr(), dws.ptr(), asym ? dwz.ptr() : nullptr, n, k, gs, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_diff_svdquant_w4a4_bf16(
        dx.cptr(),
        dwp.cptr(),
        dws.cptr(),
        asym ? dwz.cptr() : nullptr,
        (rank > 0) ? dl1.cptr() : nullptr,
        (rank > 0) ? dl2.cptr() : nullptr,
        with_bias ? db.cptr() : nullptr,
        dout.ptr(),
        dxp.ptr(),
        dxs.ptr(),
        asym ? dxz.ptr() : nullptr,
        (rank > 0 && use_tmp_lr) ? dlr.ptr() : nullptr,
        m, n, k, gs, rank, asym ? 0 : 1, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto ho = dout.download();
    auto hwp = dwp.download();
    auto hws = dws.download();
    auto hwz = asym ? dwz.download() : std::vector<float>();
    auto hxp = dxp.download();
    auto hxs = dxs.download();
    auto hxz = asym ? dxz.download() : std::vector<float>();

    // Independent FP64 oracle using the exact quantized Q4 tensors + BF16 low-rank + bias.
    std::vector<double> tmp_lr(static_cast<size_t>(m) * std::max(rank, 1), 0.0);
    if (rank > 0) {
        for (int r = 0; r < m; ++r) {
            for (int rk = 0; rk < rank; ++rk) {
                double s = 0.0;
                for (int kk = 0; kk < k; ++kk) {
                    s += static_cast<double>(bf16_to_f32(hx[static_cast<size_t>(r) * k + kk])) *
                         static_cast<double>(bf16_to_f32(hl1[static_cast<size_t>(kk) * rank + rk]));
                }
                tmp_lr[static_cast<size_t>(r) * rank + rk] = s;
            }
        }
    }

    std::vector<double> ref(static_cast<size_t>(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            double acc = 0.0;
            for (int g = 0; g < ng; ++g) {
                const double sx = static_cast<double>(hxs[static_cast<size_t>(r) * ng + g]);
                const double sw = static_cast<double>(hws[static_cast<size_t>(c) * ng + g]);
                const double zx = asym ? static_cast<double>(hxz[static_cast<size_t>(r) * ng + g]) : 0.0;
                const double zw = asym ? static_cast<double>(hwz[static_cast<size_t>(c) * ng + g]) : 0.0;
                double gd = 0.0;
                const int k0 = g * gs;
                for (int j = 0; j < gs; j += 2) {
                    const uint8_t bx = hxp[static_cast<size_t>(r) * (k / 2) + (k0 + j) / 2];
                    const uint8_t bw = hwp[static_cast<size_t>(c) * (k / 2) + (k0 + j) / 2];
                    gd += (unpack_i4_lo(bx) - zx) * (unpack_i4_lo(bw) - zw);
                    gd += (unpack_i4_hi(bx) - zx) * (unpack_i4_hi(bw) - zw);
                }
                acc += gd * sx * sw;
            }
            if (rank > 0) {
                for (int rk = 0; rk < rank; ++rk) {
                    acc += tmp_lr[static_cast<size_t>(r) * rank + rk] *
                           static_cast<double>(bf16_to_f32(hl2[static_cast<size_t>(rk) * n + c]));
                }
            }
            if (with_bias) {
                acc += static_cast<double>(bf16_to_f32(hb[c]));
            }
            ref[static_cast<size_t>(r) * n + c] = acc;
        }
    }

    const Err e = compare_bf16_vs_f64(ho, ref);
    const bool can_ok = dout.verify_canaries("sq_out") && dxp.verify_canaries("sq_xp") && dwp.verify_canaries("sq_wp");
    const bool ok = !e.has_nan_inf && e.rel_l2 <= 0.008 && can_ok;

    if (bench) {
        const double bytes = static_cast<double>(m) * k * 2.0 +
                             static_cast<double>(n) * k * 0.5 +
                             static_cast<double>(m) * n * 2.0;
        const RooflineMetrics rm = measure_stream(stream, warmup, iters, bytes, [&]() {
            ES_CHECK(es_diff_svdquant_w4a4_bf16(
                dx.cptr(), dwp.cptr(), dws.cptr(), asym ? dwz.cptr() : nullptr,
                (rank > 0) ? dl1.cptr() : nullptr, (rank > 0) ? dl2.cptr() : nullptr,
                with_bias ? db.cptr() : nullptr, dout.ptr(),
                dxp.ptr(), dxs.ptr(), asym ? dxz.ptr() : nullptr,
                (rank > 0 && use_tmp_lr) ? dlr.ptr() : nullptr,
                m, n, k, gs, rank, asym ? 0 : 1, reinterpret_cast<es_stream_t>(stream)));
        });
        report_roofline(name, ok, e, 1e30, 0.008, rm, "dp4a-w4a4");
    } else {
        report(name, ok, e, 1e30, 0.008);
    }
}

static void test_fp8_e4m3_linear(bool quick, int warmup, int iters, cudaStream_t stream) {
    // 1. Exhaustive 256-byte software vs hardware __nv_fp8_e4m3 round-trip check.
    int conv_bad = 0;
    for (int i = 0; i < 256; ++i) {
        const uint8_t b = static_cast<uint8_t>(i);
        const double d_ref = e4m3_to_f64_cpu(b);
        __nv_fp8_e4m3 hw;
        hw.__x = b;
        const float f_hw = static_cast<float>(hw);
        if (std::isnan(d_ref)) {
            if (!std::isnan(f_hw)) ++conv_bad;
        } else {
            if (static_cast<double>(f_hw) != d_ref) ++conv_bad;
            if (f32_to_e4m3_cpu_sat(f_hw) != b) {
                if (!((b == 0x80u) && (f32_to_e4m3_cpu_sat(f_hw) == 0x00u))) ++conv_bad;
            }
        }
    }
    Err ec;
    ec.max_abs = conv_bad;
    report("fp8_e4m3_256_encoding_exact_parity", conv_bad == 0, ec, 0.0, 0.0);

    // 2. Non-aligned and production-scale cases, testing BOTH native m16n8k32 AND force_sm87_path.
    struct Case {
        const char* label;
        int m, k, n;
        bool bias;
        bool bench;
    };
    const Case cases[] = {
        {"fp8_e4m3_nonaligned_nobias", 71, 109, 83, false, false},
        {"fp8_e4m3_aligned_bias", 128, 256, 128, true, false},
        {quick ? "fp8_e4m3_prod_128x512x512" : "fp8_e4m3_prod_256x1024x1024",
         quick ? 128 : 256, quick ? 512 : 1024, quick ? 512 : 1024, true, true},
    };

    for (const auto& cs : cases) {
        Rng rng(0xF80001u ^ static_cast<uint32_t>(cs.m * 31 + cs.k * 7 + cs.n));
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(cs.m) * cs.k);
        std::vector<uint8_t> hw8(static_cast<size_t>(cs.n) * cs.k);
        std::vector<float> hws(cs.n);
        std::vector<__nv_bfloat16> hb(cs.n);

        for (int r = 0; r < cs.m; ++r) {
            for (int kk = 0; kk < cs.k; ++kk) {
                hx[static_cast<size_t>(r) * cs.k + kk] =
                    (r == 3 && cs.m > 4) ? f32_to_bf16(0.0f) : f32_to_bf16(rng.uniform(-3.0f, 3.0f));
            }
        }
        for (size_t i = 0; i < hw8.size(); ++i) {
            hw8[i] = f32_to_e4m3_cpu_sat(rng.uniform(-4.0f, 4.0f));
        }
        for (int c = 0; c < cs.n; ++c) {
            hws[c] = rng.uniform(0.05f, 0.5f);
            hb[c] = f32_to_bf16(rng.uniform(-1.0f, 1.0f));
        }

        GuardedBuf<__nv_bfloat16> dx(hx.size()), db(cs.n), dout_nat(static_cast<size_t>(cs.m) * cs.n),
                                  dout_s87(static_cast<size_t>(cs.m) * cs.n);
        GuardedBuf<uint8_t> dw8(hw8.size()), dx8(static_cast<size_t>(cs.m) * cs.k);
        GuardedBuf<float> dws(cs.n), dxs(cs.m);
        dx.upload(hx);
        dw8.upload(hw8);
        dws.upload(hws);
        db.upload(hb);
        dout_nat.poison_and_verify(0x41u);
        dout_s87.poison_and_verify(0x42u);

        ES_CHECK(es_diff_linear_fp8_e4m3_bf16(
            dx.cptr(), dw8.cptr(), dws.cptr(), cs.bias ? db.cptr() : nullptr,
            dout_nat.ptr(), dx8.ptr(), dxs.ptr(), cs.m, cs.k, cs.n, 0, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto hx8 = dx8.download();
        auto hxs = dxs.download();
        auto h_nat = dout_nat.download();

        ES_CHECK(es_diff_linear_fp8_e4m3_bf16(
            dx.cptr(), dw8.cptr(), dws.cptr(), cs.bias ? db.cptr() : nullptr,
            dout_s87.ptr(), dx8.ptr(), dxs.ptr(), cs.m, cs.k, cs.n, 1, reinterpret_cast<es_stream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto h_s87 = dout_s87.download();

        // Differential parity between native sm_120a E4M3 MMA and force_sm87_path BF16 MMA.
        Err e_diff;
        double d_num = 0.0, d_den = 0.0;
        for (size_t i = 0; i < h_nat.size(); ++i) {
            const double a = static_cast<double>(bf16_to_f32(h_nat[i]));
            const double b = static_cast<double>(bf16_to_f32(h_s87[i]));
            const double d = std::fabs(a - b);
            if (d > e_diff.max_abs) e_diff.max_abs = d;
            d_num += d * d;
            d_den += a * a;
        }
        e_diff.rel_l2 = std::sqrt(d_num / (d_den + 1e-24));

        // Independent FP64 oracle using the exact quantized FP8 activation & weight bytes.
        std::vector<double> ref(static_cast<size_t>(cs.m) * cs.n, 0.0);
        for (int r = 0; r < cs.m; ++r) {
            const double sx = static_cast<double>(hxs[r]);
            for (int c = 0; c < cs.n; ++c) {
                double acc = 0.0;
                for (int kk = 0; kk < cs.k; ++kk) {
                    acc += e4m3_to_f64_cpu(hx8[static_cast<size_t>(r) * cs.k + kk]) *
                           e4m3_to_f64_cpu(hw8[static_cast<size_t>(c) * cs.k + kk]);
                }
                double y = acc * (sx * static_cast<double>(hws[c]));
                if (cs.bias) y += static_cast<double>(bf16_to_f32(hb[c]));
                ref[static_cast<size_t>(r) * cs.n + c] = y;
            }
        }

        const Err e_nat = compare_bf16_vs_f64(h_nat, ref);
        const Err e_s87 = compare_bf16_vs_f64(h_s87, ref);
        const bool can_ok = dout_nat.verify_canaries("f8_nat") && dout_s87.verify_canaries("f8_s87") &&
                            dx8.verify_canaries("f8_x") && dxs.verify_canaries("f8_xs");

        char name_nat[96], name_s87[96], name_par[96];
        std::snprintf(name_nat, sizeof(name_nat), "%s_native_m16n8k32", cs.label);
        std::snprintf(name_s87, sizeof(name_s87), "%s_force_sm87_bf16", cs.label);
        std::snprintf(name_par, sizeof(name_par), "%s_native_vs_sm87_diff", cs.label);

        if (cs.bench) {
            const double bytes = static_cast<double>(cs.m) * cs.k * 2.0 +
                                 static_cast<double>(cs.n) * cs.k * 1.0 +
                                 static_cast<double>(cs.m) * cs.n * 2.0;
            const RooflineMetrics rm_nat = measure_stream(stream, warmup, iters, bytes, [&]() {
                ES_CHECK(es_diff_linear_fp8_e4m3_bf16(
                    dx.cptr(), dw8.cptr(), dws.cptr(), cs.bias ? db.cptr() : nullptr,
                    dout_nat.ptr(), dx8.ptr(), dxs.ptr(), cs.m, cs.k, cs.n, 0, reinterpret_cast<es_stream_t>(stream)));
            });
            const RooflineMetrics rm_s87 = measure_stream(stream, warmup, iters, bytes, [&]() {
                ES_CHECK(es_diff_linear_fp8_e4m3_bf16(
                    dx.cptr(), dw8.cptr(), dws.cptr(), cs.bias ? db.cptr() : nullptr,
                    dout_s87.ptr(), dx8.ptr(), dxs.ptr(), cs.m, cs.k, cs.n, 1, reinterpret_cast<es_stream_t>(stream)));
            });
            report_roofline(name_nat, !e_nat.has_nan_inf && e_nat.rel_l2 <= 0.008 && can_ok,
                            e_nat, 1e30, 0.008, rm_nat, "e4m3-mma");
            report_roofline(name_s87, !e_s87.has_nan_inf && e_s87.rel_l2 <= 0.008 && can_ok,
                            e_s87, 1e30, 0.008, rm_s87, "sm87-bf16-mma");
        } else {
            report(name_nat, !e_nat.has_nan_inf && e_nat.rel_l2 <= 0.008 && can_ok, e_nat, 1e30, 0.008);
            report(name_s87, !e_s87.has_nan_inf && e_s87.rel_l2 <= 0.008 && can_ok, e_s87, 1e30, 0.008);
        }
        report(name_par, e_diff.rel_l2 <= 0.008, e_diff, 1e30, 0.008, "silicon_parity=nat_vs_sm87");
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
    const int iters = bench ? 25 : 4;

    print_vram_header(quick ? "diffusion_sota_ops --quick" : "diffusion_sota_ops");
    run_canary_self_test();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_invalid_args_and_poison(stream);
    test_nan_propagation(stream);
    test_sota_edge_cases(stream);
    test_svdquant_pack_and_quant(stream);

    run_svdquant_case("svdquant_w4a4_sym_r0_nobias", 37, 53, 192, 64, 0, false, false, false, stream, false, warmup, iters);
    run_svdquant_case("svdquant_w4a4_sym_r32_bias_tmp", 64, 64, 256, 64, 32, false, true, true, stream, false, warmup, iters);
    run_svdquant_case("svdquant_w4a4_sym_r40_bias_fused", 37, 53, 192, 32, 40, false, true, false, stream, false, warmup, iters);
    run_svdquant_case("svdquant_w4a4_asym_r32_bias_tmp", 64, 64, 256, 64, 32, true, true, true, stream, false, warmup, iters);
    run_svdquant_case("svdquant_w4a4_asym_r19_bias_fused", 37, 53, 192, 64, 19, true, true, false, stream, false, warmup, iters);
    run_svdquant_case(quick ? "svdquant_w4a4_prod_128x512x512_r32" : "svdquant_w4a4_prod_256x1024x1024_r32",
                      quick ? 128 : 256, quick ? 512 : 1024, quick ? 512 : 1024,
                      64, 32, false, true, true, stream, true, warmup, iters);

    test_fp8_e4m3_linear(quick, warmup, iters, stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return print_suite_summary("diffusion_sota_ops");
}
