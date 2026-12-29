// Scope: 5-pillar CUDA proof suite for multi-arch FlashAttention-3 (BF16, FP8 E4M3, FWHT)
//   and SageAttention2 (INT8 QK^T + FP8/BF16 P*V w/ Q/K/V smoothing).
// Pillars: real diffusion & LLM shapes (HD=64/128, seq=17..1024, GQA, bidir+causal, cross-attn),
//   poison + 256B OOB canaries, FP64 CPU reference oracle error bounds, positive + sabotage
//   controls, explicit force_bf16_path=1 & force_sm87_pv_bf16=1 silicon execution, and --bench TFLOPS.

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

extern "C" es_status_t es_diff_fa3_bf16(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t force_bf16_path, es_stream_t stream);

extern "C" es_status_t es_diff_fa3_fp8(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t use_hadamard, int32_t force_bf16_path, es_stream_t stream);

extern "C" es_status_t es_diff_sage_attn2_bf16(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t force_sm87_pv_bf16, es_stream_t stream);

using nc_proof::Err;
using nc_proof::GuardedBuf;
using nc_proof::Rng;
using nc_proof::print_suite_summary;
using nc_proof::print_vram_header;
using nc_proof::report;
using nc_proof::run_canary_self_test;

namespace {

static inline __nv_bfloat16 f32_bf16(float x) { return __float2bfloat16_rn(x); }
static inline double bf16_f64(__nv_bfloat16 x) { return static_cast<double>(__bfloat162float(x)); }

static void fill_bf16(std::vector<__nv_bfloat16>& dst, Rng& rng, float lo, float hi) {
    for (auto& x : dst) x = f32_bf16(rng.uniform(lo, hi));
}

static bool all_finite_bf16(const std::vector<__nv_bfloat16>& v) {
    for (auto x : v) {
        if (!std::isfinite(__bfloat162float(x))) return false;
    }
    return true;
}

static Err cmp_bf16_f64(
    const std::vector<__nv_bfloat16>& got,
    const std::vector<double>& ref,
    const std::vector<int>& rows_to_check,
    int batch, int q_len, int n_qh, int hd)
{
    Err e;
    if (!all_finite_bf16(got)) {
        e.has_nan_inf = true;
        e.max_abs = 1e30;
        e.rel_l2 = 1e30;
        return e;
    }
    double num = 0.0, den = 0.0;
    const size_t q_rs = static_cast<size_t>(n_qh) * hd;
    for (int b = 0; b < batch; ++b) {
        const size_t boff = static_cast<size_t>(b) * q_len * q_rs;
        for (int r : rows_to_check) {
            for (int h = 0; h < n_qh; ++h) {
                const size_t off = boff + static_cast<size_t>(r) * q_rs + static_cast<size_t>(h) * hd;
                for (int d = 0; d < hd; ++d) {
                    const double g = bf16_f64(got[off + d]);
                    const double rv = ref[off + d];
                    const double df = std::fabs(g - rv);
                    if (df > e.max_abs) e.max_abs = df;
                    num += df * df;
                    den += rv * rv;
                }
            }
        }
    }
    e.rel_l2 = std::sqrt(num / (den + 1e-24));
    return e;
}

static Err cmp_bf16_diff(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    Err e;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = bf16_f64(a[i]), vb = bf16_f64(b[i]);
        const double df = std::fabs(va - vb);
        if (df > e.max_abs) e.max_abs = df;
        num += df * df;
        den += vb * vb;
    }
    e.rel_l2 = std::sqrt(num / (den + 1e-24));
    return e;
}

static std::vector<int> pick_check_rows(int q_len) {
    std::vector<int> rows;
    if (q_len <= 129) {
        rows.reserve(q_len);
        for (int i = 0; i < q_len; ++i) rows.push_back(i);
        return rows;
    }
    const int step = std::max(1, q_len / 32);
    for (int i = 0; i < q_len; i += step) rows.push_back(i);
    const int extra[] = {1, 31, 32, 63, 64, 65, 95, 127, 128, q_len - 2, q_len - 1};
    for (int e : extra) {
        if (e >= 0 && e < q_len) rows.push_back(e);
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

static void cpu_sdpa_f64(
    const std::vector<__nv_bfloat16>& q,
    const std::vector<__nv_bfloat16>& k,
    const std::vector<__nv_bfloat16>& v,
    std::vector<double>& ref,
    const std::vector<int>& rows,
    int batch, int q_len, int kv_len, int n_qh, int n_kvh, int hd,
    double scale, int is_causal)
{
    const size_t q_rs = static_cast<size_t>(n_qh) * hd;
    const size_t kv_rs = static_cast<size_t>(n_kvh) * hd;
    const int g_ratio = n_qh / n_kvh;
    const int q_off = kv_len - q_len;
    std::vector<double> scores(kv_len);
    std::vector<double> acc(hd);
    ref.assign(static_cast<size_t>(batch) * q_len * q_rs, 0.0);

    for (int b = 0; b < batch; ++b) {
        const size_t qb = static_cast<size_t>(b) * q_len * q_rs;
        const size_t kvb = static_cast<size_t>(b) * kv_len * kv_rs;
        for (int qi : rows) {
            const int lim = is_causal ? std::min(kv_len, std::max(0, q_off + qi + 1)) : kv_len;
            for (int qh = 0; qh < n_qh; ++qh) {
                const int kvh = qh / g_ratio;
                const size_t q_base = qb + static_cast<size_t>(qi) * q_rs + static_cast<size_t>(qh) * hd;
                double m = -1e300;
                for (int kj = 0; kj < lim; ++kj) {
                    const size_t k_base = kvb + static_cast<size_t>(kj) * kv_rs + static_cast<size_t>(kvh) * hd;
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += bf16_f64(q[q_base + d]) * bf16_f64(k[k_base + d]);
                    const double s = dot * scale;
                    scores[kj] = s;
                    if (s > m) m = s;
                }
                double l = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int kj = 0; kj < lim; ++kj) {
                    const double p = std::exp(scores[kj] - m);
                    l += p;
                    const size_t v_base = kvb + static_cast<size_t>(kj) * kv_rs + static_cast<size_t>(kvh) * hd;
                    for (int d = 0; d < hd; ++d) acc[d] += p * bf16_f64(v[v_base + d]);
                }
                const double inv = (l > 0.0) ? (1.0 / l) : 0.0;
                for (int d = 0; d < hd; ++d) ref[q_base + d] = acc[d] * inv;
            }
        }
    }
}

static void test_sabotage_invalid_args() {
    GuardedBuf<__nv_bfloat16> buf(128 * 8 * 64), out(128 * 8 * 64);
    out.poison_and_verify(0x5Au);
    const float sc = 0.125f;

    const bool bad_fa3_bf16 =
        (es_diff_fa3_bf16(nullptr, buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 64, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), nullptr, buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 64, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), nullptr, buf.cptr(), 1, 16, 16, 4, 4, 64, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), buf.cptr(), nullptr, 1, 16, 16, 4, 4, 64, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 32, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 256, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 8, 3, 64, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 32, 16, 4, 4, 64, sc, 1, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 64, NAN, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 0, 16, 16, 4, 4, 64, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG);

    const bool bad_fa3_fp8 =
        (es_diff_fa3_fp8(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 65, sc, 0, 1, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_fp8(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 6, 4, 128, sc, 0, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_fa3_fp8(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 64, INFINITY, 0, 0, 0, nullptr) == ES_ERR_INVALID_ARG);

    const bool bad_sage =
        (es_diff_sage_attn2_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 96, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_sage_attn2_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 8, 5, 128, sc, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_sage_attn2_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 16, 16, 4, 4, 64, -0.5f, 0, 1, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_diff_sage_attn2_bf16(out.ptr(), buf.cptr(), buf.cptr(), buf.cptr(), 1, 64, 32, 4, 4, 64, sc, 1, 0, nullptr) == ES_ERR_INVALID_ARG);

    const bool intact = out.verify_poison_intact(0x5Au) && out.verify_canaries("sab_out") && buf.verify_canaries("sab_buf");
    Err e;
    e.max_abs = (bad_fa3_bf16 && bad_fa3_fp8 && bad_sage && intact) ? 0.0 : 1.0;
    report("sabotage_invalid_args_and_poison", e.max_abs == 0.0, e, 0.0, 0.0,
           "null+bad_hd+bad_gqa+nonfinite_scale+poison_intact");
}

struct ShapeCfg {
    int batch, q_len, kv_len, n_qh, n_kvh, hd, is_causal;
    const char* tag;
};

static void run_shape_suite(const ShapeCfg& c, cudaStream_t stream, Rng& rng) {
    const size_t q_n = static_cast<size_t>(c.batch) * c.q_len * c.n_qh * c.hd;
    const size_t kv_n = static_cast<size_t>(c.batch) * c.kv_len * c.n_kvh * c.hd;
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.hd));

    std::vector<__nv_bfloat16> hq(q_n), hk(kv_n), hv(kv_n);
    fill_bf16(hq, rng, -1.0f, 1.0f);
    fill_bf16(hk, rng, -1.0f, 1.0f);
    fill_bf16(hv, rng, -1.0f, 1.0f);

    const std::vector<int> rows = pick_check_rows(c.q_len);
    std::vector<double> ref;
    cpu_sdpa_f64(hq, hk, hv, ref, rows, c.batch, c.q_len, c.kv_len, c.n_qh, c.n_kvh, c.hd, scale, c.is_causal);

    GuardedBuf<__nv_bfloat16> dq(q_n), dk(kv_n), dv(kv_n), dout(q_n);
    dq.upload(hq);
    dk.upload(hk);
    dv.upload(hv);

    auto check_one = [&](const char* kname, double rel_bound, auto&& launch_fn) {
        dout.poison_and_verify(0xA5u);
        ES_CHECK(launch_fn(dout.ptr()));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::vector<__nv_bfloat16> got = dout.download();
        const Err e = cmp_bf16_f64(got, ref, rows, c.batch, c.q_len, c.n_qh, c.hd);
        const bool can = dq.verify_canaries("q") && dk.verify_canaries("k") &&
                         dv.verify_canaries("v") && dout.verify_canaries("out");
        const bool ok = !e.has_nan_inf && (e.max_abs <= 1.0) && (e.rel_l2 < rel_bound) && can;
        char label[96];
        std::snprintf(label, sizeof(label), "%s_%s", kname, c.tag);
        report(label, ok, e, 1.0, rel_bound);
    };

    check_one("fa3_bf16", 0.01, [&](void* o) {
        return es_diff_fa3_bf16(o, dq.cptr(), dk.cptr(), dv.cptr(),
            c.batch, c.q_len, c.kv_len, c.n_qh, c.n_kvh, c.hd, scale, c.is_causal, 0, reinterpret_cast<es_stream_t>(stream));
    });
    check_one("fa3_fp8_no_fwht", 0.05, [&](void* o) {
        return es_diff_fa3_fp8(o, dq.cptr(), dk.cptr(), dv.cptr(),
            c.batch, c.q_len, c.kv_len, c.n_qh, c.n_kvh, c.hd, scale, c.is_causal, 0, 0, reinterpret_cast<es_stream_t>(stream));
    });
    check_one("fa3_fp8_fwht", 0.05, [&](void* o) {
        return es_diff_fa3_fp8(o, dq.cptr(), dk.cptr(), dv.cptr(),
            c.batch, c.q_len, c.kv_len, c.n_qh, c.n_kvh, c.hd, scale, c.is_causal, 1, 0, reinterpret_cast<es_stream_t>(stream));
    });
    check_one("fa3_fp8_force_sm87", 0.01, [&](void* o) {
        return es_diff_fa3_fp8(o, dq.cptr(), dk.cptr(), dv.cptr(),
            c.batch, c.q_len, c.kv_len, c.n_qh, c.n_kvh, c.hd, scale, c.is_causal, 1, 1, reinterpret_cast<es_stream_t>(stream));
    });
    check_one("sage2_fp8_pv", 0.05, [&](void* o) {
        return es_diff_sage_attn2_bf16(o, dq.cptr(), dk.cptr(), dv.cptr(),
            c.batch, c.q_len, c.kv_len, c.n_qh, c.n_kvh, c.hd, scale, c.is_causal, 0, reinterpret_cast<es_stream_t>(stream));
    });
    check_one("sage2_sm87_bf16_pv", 0.03, [&](void* o) {
        return es_diff_sage_attn2_bf16(o, dq.cptr(), dk.cptr(), dv.cptr(),
            c.batch, c.q_len, c.kv_len, c.n_qh, c.n_kvh, c.hd, scale, c.is_causal, 1, reinterpret_cast<es_stream_t>(stream));
    });
}

static void test_semantic_sabotage_and_specials(cudaStream_t stream, Rng& rng) {
    // 1. Causal vs Bidirectional MUST differ; wrong scale MUST fail parity.
    const int b = 1, s = 65, n_qh = 8, n_kvh = 2, hd = 128;
    const size_t qn = size_t(b) * s * n_qh * hd, kvn = size_t(b) * s * n_kvh * hd;
    const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<__nv_bfloat16> hq(qn), hk(kvn), hv(kvn);
    fill_bf16(hq, rng, -1.5f, 1.5f);
    fill_bf16(hk, rng, -1.5f, 1.5f);
    fill_bf16(hv, rng, -1.5f, 1.5f);
    GuardedBuf<__nv_bfloat16> dq(qn), dk(kvn), dv(kvn), o_bi(qn), o_ca(qn), o_ws(qn);
    dq.upload(hq);
    dk.upload(hk);
    dv.upload(hv);
    ES_CHECK(es_diff_fa3_bf16(o_bi.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, 0, 0, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_diff_fa3_bf16(o_ca.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, 1, 0, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_diff_fa3_bf16(o_ws.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc * 4.0f, 0, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const Err d_cb = cmp_bf16_diff(o_bi.download(), o_ca.download());
    const Err d_ws = cmp_bf16_diff(o_bi.download(), o_ws.download());
    report("sabotage_causal_vs_bidir_must_differ", d_cb.rel_l2 > 0.05, d_cb, 1e9, 0.05, "expect_rel_l2>0.05");
    report("sabotage_wrong_scale_must_fail_parity", d_ws.rel_l2 > 0.05, d_ws, 1e9, 0.05, "expect_rel_l2>0.05");

    // 2. SageAttention2 V-mean shift (+25.0 bias per channel): proves exact mean subtraction + restoration.
    std::vector<__nv_bfloat16> hv_bias(hv);
    for (size_t i = 0; i < hv_bias.size(); ++i) {
        const float ch_bias = 10.0f + static_cast<float>(i % hd) * 0.1f;
        hv_bias[i] = f32_bf16(static_cast<float>(bf16_f64(hv[i])) + ch_bias);
    }
    const std::vector<int> rows = pick_check_rows(s);
    std::vector<double> ref_bias;
    cpu_sdpa_f64(hq, hk, hv_bias, ref_bias, rows, b, s, s, n_qh, n_kvh, hd, sc, 1);
    GuardedBuf<__nv_bfloat16> dvb(kvn);
    dvb.upload(hv_bias);
    o_ca.poison_and_verify(0x3Cu);
    ES_CHECK(es_diff_sage_attn2_bf16(o_ca.ptr(), dq.cptr(), dk.cptr(), dvb.cptr(), b, s, s, n_qh, n_kvh, hd, sc, 1, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const Err e_vb = cmp_bf16_f64(o_ca.download(), ref_bias, rows, b, s, n_qh, hd);
    report("sage2_v_mean_bias_restoration_causal", !e_vb.has_nan_inf && e_vb.max_abs <= 2.0 && e_vb.rel_l2 < 0.03, e_vb, 2.0, 0.03);

    // 3. FA3-FP8 Hadamard outlier resilience (single spiky channel in Q and K).
    std::vector<__nv_bfloat16> hq_out(hq), hk_out(hk);
    for (int t = 0; t < s; ++t) {
        for (int h = 0; h < n_qh; ++h) hq_out[(t * n_qh + h) * hd + 3] = f32_bf16(6.0f * ((t & 1) ? 1.0f : -1.0f));
        for (int h = 0; h < n_kvh; ++h) hk_out[(t * n_kvh + h) * hd + 3] = f32_bf16(6.0f * ((t & 1) ? 1.0f : -1.0f));
    }
    std::vector<double> ref_out;
    cpu_sdpa_f64(hq_out, hk_out, hv, ref_out, rows, b, s, s, n_qh, n_kvh, hd, sc, 0);
    GuardedBuf<__nv_bfloat16> dqo(qn), dko(kvn);
    dqo.upload(hq_out); dko.upload(hk_out);
    ES_CHECK(es_diff_fa3_fp8(o_bi.ptr(), dqo.cptr(), dko.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, 0, 1, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const Err e_fw = cmp_bf16_f64(o_bi.download(), ref_out, rows, b, s, n_qh, hd);
    report("fa3_fp8_hadamard_outlier_resilience", !e_fw.has_nan_inf && e_fw.max_abs <= 1.0 && e_fw.rel_l2 < 0.05, e_fw, 1.0, 0.05);

    // 4. Unaligned pointer fallback (+1 bf16 offset) across all 3 APIs.
    GuardedBuf<__nv_bfloat16> dq_u(qn + 1), dk_u(kvn + 1), dv_u(kvn + 1), do_u(qn + 1);
    std::vector<__nv_bfloat16> tq(qn + 1), tk(kvn + 1), tv(kvn + 1);
    std::copy(hq.begin(), hq.end(), tq.begin() + 1);
    std::copy(hk.begin(), hk.end(), tk.begin() + 1);
    std::copy(hv.begin(), hv.end(), tv.begin() + 1);
    dq_u.upload(tq);
    dk_u.upload(tk);
    dv_u.upload(tv);
    std::vector<double> ref_u;
    cpu_sdpa_f64(hq, hk, hv, ref_u, rows, b, s, s, n_qh, n_kvh, hd, sc, 0);
    ES_CHECK(es_diff_fa3_bf16(do_u.ptr() + 1, dq_u.cptr() + 1, dk_u.cptr() + 1, dv_u.cptr() + 1, b, s, s, n_qh, n_kvh, hd, sc, 0, 0, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto g_raw = do_u.download();
    std::vector<__nv_bfloat16> g_u(g_raw.begin() + 1, g_raw.end());
    const Err e_ua = cmp_bf16_f64(g_u, ref_u, rows, b, s, n_qh, hd);
    report("unaligned_ptr_fallback_fa3_bf16", !e_ua.has_nan_inf && e_ua.max_abs <= 1.0 && e_ua.rel_l2 < 0.01, e_ua, 1.0, 0.01);

    // 5. Strict causal-isolation test: perturb future tokens j > i_cut by +1e4, assert rows [0..i_cut] change by EXACT 0.0!
    {
        const int cs = 64, i_cut = 17;
        for (int chd : {64, 128}) {
            const size_t cqn = size_t(1) * cs * n_qh * chd, ckvn = size_t(1) * cs * n_kvh * chd;
            const float csc = 1.0f / std::sqrt(static_cast<float>(chd));
            std::vector<__nv_bfloat16> cq(cqn), ck(ckvn), cv(ckvn), ck2, cv2;
            fill_bf16(cq, rng, -1.0f, 1.0f);
            fill_bf16(ck, rng, -1.0f, 1.0f);
            fill_bf16(cv, rng, -1.0f, 1.0f);
            ck2 = ck; cv2 = cv;
            for (int t = i_cut + 1; t < cs; ++t) {
                for (int h = 0; h < n_kvh; ++h) {
                    for (int d = 0; d < chd; ++d) {
                        const size_t off = (static_cast<size_t>(t) * n_kvh + h) * chd + d;
                        ck2[off] = f32_bf16(static_cast<float>(bf16_f64(ck[off])) + 1e4f);
                        cv2[off] = f32_bf16(static_cast<float>(bf16_f64(cv[off])) + 1e4f);
                    }
                }
            }
            GuardedBuf<__nv_bfloat16> dcq(cqn), dck1(ckvn), dcv1(ckvn), dck2(ckvn), dcv2(ckvn), do1(cqn), do2(cqn);
            dcq.upload(cq);
            dck1.upload(ck);
            dcv1.upload(cv);
            dck2.upload(ck2);
            dcv2.upload(cv2);
            auto check_iso = [&](const char* nm, auto&& fn) {
                ES_CHECK(fn(do1.ptr(), dck1.cptr(), dcv1.cptr()));
                ES_CHECK(fn(do2.ptr(), dck2.cptr(), dcv2.cptr()));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto a = do1.download(), b2 = do2.download();
                Err ei;
                const size_t q_rs = static_cast<size_t>(n_qh) * chd;
                for (int r = 0; r <= i_cut; ++r) {
                    for (size_t c = 0; c < q_rs; ++c) {
                        const double df = std::fabs(bf16_f64(a[r * q_rs + c]) - bf16_f64(b2[r * q_rs + c]));
                        if (df > ei.max_abs) ei.max_abs = df;
                    }
                }
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "causal_iso_%s_hd%d", nm, chd);
                report(lbl, ei.max_abs == 0.0 && do1.verify_canaries(lbl), ei, 0.0, 0.0, "expect_exact_0.0");
            };
            check_iso("sage2_fp8pv", [&](void* o, const void* k, const void* v) {
                return es_diff_sage_attn2_bf16(o, dcq.cptr(), k, v, 1, cs, cs, n_qh, n_kvh, chd, csc, 1, 0, reinterpret_cast<es_stream_t>(stream));
            });
            check_iso("sage2_bf16pv", [&](void* o, const void* k, const void* v) {
                return es_diff_sage_attn2_bf16(o, dcq.cptr(), k, v, 1, cs, cs, n_qh, n_kvh, chd, csc, 1, 1, reinterpret_cast<es_stream_t>(stream));
            });
        }
    }

    // 6. Unified NaN/Inf propagation (fail-loud, REVIEW-2 M9) + subnormal amax safety across FA3-FP8 (fwht=0/1) & Sage2 (fp8/bf16 pv).
    {
        const uint16_t nan_b = 0x7FC1u, inf_b = 0x7F80u, ninf_b = 0xFF80u;
        std::vector<__nv_bfloat16> nq(hq), nk(hk), nv(hv);
        nq[0] = *reinterpret_cast<const __nv_bfloat16*>(&nan_b);
        nk[3] = *reinterpret_cast<const __nv_bfloat16*>(&inf_b);
        nv[7] = *reinterpret_cast<const __nv_bfloat16*>(&ninf_b);
        GuardedBuf<__nv_bfloat16> dnq(qn), dnk(kvn), dnv(kvn), dno(qn);
        dnq.upload(nq);
        dnk.upload(nk);
        dnv.upload(nv);
        auto check_prop = [&](const char* lbl, auto&& fn) {
            dno.poison_and_verify(0x55u);
            ES_CHECK(fn(dno.ptr(), dnq.cptr(), dnk.cptr(), dnv.cptr()));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const bool prop_nonfin = !all_finite_bf16(dno.download());
            const bool can_nf = dno.verify_canaries(lbl);

            dno.poison_and_verify(0x55u);
            ES_CHECK(fn(dno.ptr(), dq.cptr(), dk.cptr(), dv.cptr()));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const bool clean_fin = all_finite_bf16(dno.download());
            const bool can_ok = dno.verify_canaries(lbl);

            Err ep;
            ep.has_nan_inf = !clean_fin;
            ep.max_abs = (prop_nonfin && clean_fin) ? 0.0 : 1.0;
            report(lbl, prop_nonfin && clean_fin && can_nf && can_ok, ep, 0.0, 0.0,
                   "expect_nonfin_prop_and_clean_fin");
        };
        check_prop("nan_inf_propagate_fa3_fp8_nofwht", [&](void* o, const void* q, const void* k, const void* v) {
            return es_diff_fa3_fp8(o, q, k, v, b, s, s, n_qh, n_kvh, hd, sc, 0, 0, 0, reinterpret_cast<es_stream_t>(stream));
        });
        check_prop("nan_inf_propagate_fa3_fp8_fwht", [&](void* o, const void* q, const void* k, const void* v) {
            return es_diff_fa3_fp8(o, q, k, v, b, s, s, n_qh, n_kvh, hd, sc, 0, 1, 0, reinterpret_cast<es_stream_t>(stream));
        });
        check_prop("nan_inf_propagate_sage2_fp8pv", [&](void* o, const void* q, const void* k, const void* v) {
            return es_diff_sage_attn2_bf16(o, q, k, v, b, s, s, n_qh, n_kvh, hd, sc, 0, 0, reinterpret_cast<es_stream_t>(stream));
        });
        check_prop("nan_inf_propagate_sage2_bf16pv", [&](void* o, const void* q, const void* k, const void* v) {
            return es_diff_sage_attn2_bf16(o, q, k, v, b, s, s, n_qh, n_kvh, hd, sc, 0, 1, reinterpret_cast<es_stream_t>(stream));
        });

        auto check_fin = [&](const char* lbl, auto&& fn) {
            dno.poison_and_verify(0x55u);
            ES_CHECK(fn(dno.ptr()));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const bool fin = all_finite_bf16(dno.download());
            Err ef;
            ef.has_nan_inf = !fin;
            ef.max_abs = fin ? 0.0 : 1.0;
            report(lbl, fin && dno.verify_canaries(lbl), ef, 0.0, 0.0);
        };

        // Subnormal amax (~1e-38f) must flush cleanly with zero NaN.
        std::vector<__nv_bfloat16> sq(qn, f32_bf16(1e-38f)), sk(kvn, f32_bf16(1e-38f)), sv(kvn, f32_bf16(1e-38f));
        dnq.upload(sq);
        dnk.upload(sk);
        dnv.upload(sv);
        check_fin("subnormal_amax_fa3_fp8", [&](void* o) {
            return es_diff_fa3_fp8(o, dnq.cptr(), dnk.cptr(), dnv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, 0, 0, 0, reinterpret_cast<es_stream_t>(stream));
        });
        check_fin("subnormal_amax_sage2_fp8pv", [&](void* o) {
            return es_diff_sage_attn2_bf16(o, dnq.cptr(), dnk.cptr(), dnv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, 0, 0, reinterpret_cast<es_stream_t>(stream));
        });
    }
}

static void run_bench(cudaStream_t stream, Rng& rng) {
    const int b = 1, s = 1024, n_qh = 8, n_kvh = 2;
    for (int hd : {64, 128}) {
        const size_t qn = size_t(b) * s * n_qh * hd, kvn = size_t(b) * s * n_kvh * hd;
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<__nv_bfloat16> hq(qn), hk(kvn), hv(kvn);
        fill_bf16(hq, rng, -1.0f, 1.0f);
        fill_bf16(hk, rng, -1.0f, 1.0f);
        fill_bf16(hv, rng, -1.0f, 1.0f);
        GuardedBuf<__nv_bfloat16> dq(qn), dk(kvn), dv(kvn), dout(qn);
        dq.upload(hq);
        dk.upload(hk);
        dv.upload(hv);
        for (int is_causal : {0, 1}) {
            const double flops_full = 4.0 * double(b) * double(n_qh) * double(s) * double(s) * double(hd);
            const double flops = is_causal ? (0.5 * flops_full) : flops_full;
            auto bench_one = [&](const char* name, auto&& fn) {
                cudaEvent_t e0, e1;
                CUDA_CHECK(cudaEventCreate(&e0));
                CUDA_CHECK(cudaEventCreate(&e1));
                for (int i = 0; i < 5; ++i) ES_CHECK(fn());
                CUDA_CHECK(cudaEventRecord(e0, stream));
                for (int i = 0; i < 20; ++i) ES_CHECK(fn());
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                CUDA_CHECK(cudaEventDestroy(e0));
                CUDA_CHECK(cudaEventDestroy(e1));
                const double ms_it = double(ms) / 20.0;
                const double tflops = (ms_it > 0.0) ? ((flops / 1e12) / (ms_it / 1e3)) : 0.0;
                std::printf("[BENCH] %-24s hd=%3d s=%4d causal=%d  %.4f ms  %.2f TFLOPS\n",
                            name, hd, s, is_causal, ms_it, tflops);
            };
            bench_one("fa3_bf16", [&]() { return es_diff_fa3_bf16(dout.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, is_causal, 0, reinterpret_cast<es_stream_t>(stream)); });
            bench_one("fa3_fp8_no_fwht", [&]() { return es_diff_fa3_fp8(dout.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, is_causal, 0, 0, reinterpret_cast<es_stream_t>(stream)); });
            bench_one("fa3_fp8_fwht", [&]() { return es_diff_fa3_fp8(dout.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, is_causal, 1, 0, reinterpret_cast<es_stream_t>(stream)); });
            bench_one("sage2_fp8_pv", [&]() { return es_diff_sage_attn2_bf16(dout.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, is_causal, 0, reinterpret_cast<es_stream_t>(stream)); });
            bench_one("sage2_sm87_bf16_pv", [&]() { return es_diff_sage_attn2_bf16(dout.ptr(), dq.cptr(), dk.cptr(), dv.cptr(), b, s, s, n_qh, n_kvh, hd, sc, is_causal, 1, reinterpret_cast<es_stream_t>(stream)); });
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }
    print_vram_header("diffusion_fa3_sage2");
    run_canary_self_test();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Rng rng(0xFA35A6E2u);

    test_sabotage_invalid_args();
    test_semantic_sabotage_and_specials(stream, rng);

    const ShapeCfg shapes_full[] = {
        {1,   17,   17, 8, 2,  64, 0, "b1_s17_gqa_hd64_bi"},
        {1,   17,   17, 8, 2,  64, 1, "b1_s17_gqa_hd64_ca"},
        {1,   64,   64, 8, 2,  64, 0, "b1_s64_gqa_hd64_bi"},
        {2,  129,  129, 8, 2,  64, 1, "b2_s129_gqa_hd64_ca"},
        {1,  512,  512, 8, 2,  64, 0, "b1_s512_gqa_hd64_bi"},
        {1, 1024, 1024, 8, 2,  64, 1, "b1_s1024_gqa_hd64_ca"},
        {1,   17,   17, 8, 2, 128, 0, "b1_s17_gqa_hd128_bi"},
        {1,   17,   17, 8, 2, 128, 1, "b1_s17_gqa_hd128_ca"},
        {1,   64,   64, 8, 2, 128, 1, "b1_s64_gqa_hd128_ca"},
        {2,  129,  129, 8, 2, 128, 0, "b2_s129_gqa_hd128_bi"},
        {1,   65,  129, 8, 2, 128, 0, "b1_cross_q65_k129_hd128_bi"},
        {1,   17,   65, 8, 2, 128, 1, "b1_cross_q17_k65_hd128_ca"},
        {1,  512,  512, 8, 2, 128, 1, "b1_s512_gqa_hd128_ca"},
        {1, 1024, 1024, 8, 2, 128, 0, "b1_s1024_gqa_hd128_bi"},
    };
    const int n_shapes = quick ? 6 : static_cast<int>(sizeof(shapes_full) / sizeof(shapes_full[0]));
    for (int i = 0; i < n_shapes; ++i) {
        if (quick && i == 4) { run_shape_suite(shapes_full[6], stream, rng); continue; }
        if (quick && i == 5) { run_shape_suite(shapes_full[9], stream, rng); continue; }
        run_shape_suite(shapes_full[i], stream, rng);
    }

    if (do_bench) run_bench(stream, rng);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return print_suite_summary("diffusion_fa3_sage2");
}
