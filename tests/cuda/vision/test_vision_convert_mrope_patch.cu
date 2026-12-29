// Scope: Vision encoder BF16->F16 cast, QKV split, 3D M-RoPE/YaRN, and resize-norm-patchify proofs.
// Targets: es_vision_{bf16_to_f16,split_qkv,resize_norm_patchify}_f16, es_rope_mrope_3d{,_yarn}_f16.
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


static void test_bf16_to_f16() {
    Rng rng(606);
    {
        GuardedBuf<__nv_bfloat16> s(64);
        GuardedBuf<half> d(64);
        d.poison_and_verify(0x02u);
        const bool ok = (es_vision_bf16_to_f16(nullptr, s.cptr(), 64, nullptr) == 1) &&
                        (es_vision_bf16_to_f16(d.ptr(), nullptr, 64, nullptr) == 1) &&
                        (es_vision_bf16_to_f16(d.ptr(), s.cptr(), -1, nullptr) == 1) &&
                        (es_vision_bf16_to_f16(d.ptr(), s.cptr(), 0, nullptr) == 0) &&
                        d.verify_poison_intact(0x02u) && d.verify_canaries("bf16_guard");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("bf16_to_f16_guards_and_zero_n", ok, e, 0.0, 0.0, "[rc==1 bad args, n=0 keeps poison]");
    }

    const size_t n = 1024u * 1152u + 3u;
    std::vector<__nv_bfloat16> h_src(n);
    std::vector<double> ref(n), ref_rawbits_sab(n);
    for (size_t i = 0; i < n; ++i) {
        h_src[i] = __float2bfloat16_rn(rng.uniform(-10.0f, 10.0f));
        ref[i] = static_cast<double>(__bfloat162float(h_src[i]));
        uint16_t bits = 0;
        std::memcpy(&bits, &h_src[i], 2);
        const double sab_v = h_to_d(__ushort_as_half(bits));
        ref_rawbits_sab[i] = std::isfinite(sab_v) ? sab_v : 0.0;
    }

    // Analytical bound: |x| <= 10 -> 0.5 ulp(f16) <= 3.91e-3 -> max_abs <= 4e-3, rel_l2 <= 1e-3.
    const double max_bound = 4e-3;
    const double rel_bound = 1e-3;

    GuardedBuf<__nv_bfloat16> d_src(n);
    GuardedBuf<half> d_dst(n);
    d_src.upload(h_src);
    d_dst.poison_and_verify(0x03u);

    const int rc = es_vision_bf16_to_f16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_dst.download();
    const bool can_ok = d_src.verify_canaries("bf16_s") && d_dst.verify_canaries("bf16_d");
    const Err e = compare_f16_vs_f64(got, ref);
    const double bytes = static_cast<double>(n) * (sizeof(__nv_bfloat16) + sizeof(half));
    const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
        (void)es_vision_bf16_to_f16(d_dst.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    });
    report_roofline("bf16_to_f16_1024x1152+3",
                    (rc == 0) && can_ok && all_finite_f16(got) && check_err_ok(e, max_bound, rel_bound),
                    e, max_bound, rel_bound, rm, "scalar 16b load/store without uint4 vec");

    // In-place conversion proof (matches VisionEncoder.load_dense_f16_into).
    const int rc_ip = es_vision_bf16_to_f16(d_src.ptr(), d_src.cptr(), static_cast<int>(n), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto raw_ip = d_src.download();
    std::vector<half> got_ip(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, &raw_ip[i], sizeof(bits));
        got_ip[i] = __ushort_as_half(bits);
    }
    const Err e_ip = compare_f16_vs_f64(got_ip, ref);
    report("bf16_to_f16_inplace_1024x1152+3",
           (rc_ip == 0) && d_src.verify_canaries("bf16_ip") && check_err_ok(e_ip, max_bound, rel_bound),
           e_ip, max_bound, rel_bound);
    check_sabotage("bf16_to_f16_sab_raw_bits", compare_f16_vs_f64(got, ref_rawbits_sab),
                   0.5, 0.5, "[req div > 0.5: convert != raw bit cast]");
}

// 10. es_vision_split_qkv_f16
static void test_split_qkv() {
    Rng rng(707);
    {
        GuardedBuf<half> qkv(96), q(32), k(32), v(32);
        q.poison_and_verify(0x04u);
        k.poison_and_verify(0x05u);
        v.poison_and_verify(0x06u);
        const bool ok =
            (es_vision_split_qkv_f16(nullptr, k.ptr(), v.ptr(), qkv.cptr(), 4, 8, nullptr) == 1) &&
            (es_vision_split_qkv_f16(q.ptr(), nullptr, v.ptr(), qkv.cptr(), 4, 8, nullptr) == 1) &&
            (es_vision_split_qkv_f16(q.ptr(), k.ptr(), nullptr, qkv.cptr(), 4, 8, nullptr) == 1) &&
            (es_vision_split_qkv_f16(q.ptr(), k.ptr(), v.ptr(), nullptr, 4, 8, nullptr) == 1) &&
            (es_vision_split_qkv_f16(q.ptr(), k.ptr(), v.ptr(), qkv.cptr(), -1, 8, nullptr) == 1) &&
            (es_vision_split_qkv_f16(q.ptr(), k.ptr(), v.ptr(), qkv.cptr(), 4, 0, nullptr) == 1) &&
            (es_vision_split_qkv_f16(q.ptr(), k.ptr(), v.ptr(), qkv.cptr(), 0, 8, nullptr) == 0) &&
            q.verify_poison_intact(0x04u) && k.verify_poison_intact(0x05u) && v.verify_poison_intact(0x06u);
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("split_qkv_guards_and_zero_seq", ok, e, 0.0, 0.0, "[rc==1 bad args, seq=0 keeps poison]");
    }

    struct SplitCase {
        const char* label;
        int seq_len;
        int hidden;
        bool do_roofline;
    };
    const SplitCase cases[] = {
        {"split_qkv_f16_qwen3_1024x1280", 1024, 1280, true},
        {"split_qkv_f16_qwen2_256x1152", 256, 1152, false},
    };
    for (const auto& c : cases) {
        const size_t total = static_cast<size_t>(c.seq_len) * static_cast<size_t>(c.hidden);
        std::vector<half> h_qkv(3 * total);
        for (auto& x : h_qkv) x = f32_to_h(rng.uniform(-2.0f, 2.0f));
        std::vector<double> ref_q(total), ref_k(total), ref_v(total);
        for (int s = 0; s < c.seq_len; ++s) {
            for (int d = 0; d < c.hidden; ++d) {
                const size_t dst = static_cast<size_t>(s) * c.hidden + d;
                const size_t src = static_cast<size_t>(s) * 3 * c.hidden + d;
                ref_q[dst] = h_to_d(h_qkv[src]);
                ref_k[dst] = h_to_d(h_qkv[src + c.hidden]);
                ref_v[dst] = h_to_d(h_qkv[src + 2 * c.hidden]);
            }
        }
        GuardedBuf<half> d_qkv(3 * total), d_q(total), d_k(total), d_v(total);
        d_qkv.upload(h_qkv);
        d_q.poison_and_verify(0x07u);
        d_k.poison_and_verify(0x08u);
        d_v.poison_and_verify(0x09u);
        const int rc = es_vision_split_qkv_f16(d_q.ptr(), d_k.ptr(), d_v.ptr(), d_qkv.cptr(),
                                               c.seq_len, c.hidden, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got_q = d_q.download();
        const auto got_k = d_k.download();
        const auto got_v = d_v.download();
        const bool can_ok = d_qkv.verify_canaries(c.label) && d_q.verify_canaries(c.label) &&
                            d_k.verify_canaries(c.label) && d_v.verify_canaries(c.label);
        const Err eq = compare_f16_vs_f64(got_q, ref_q);
        const Err ek = compare_f16_vs_f64(got_k, ref_k);
        const Err ev = compare_f16_vs_f64(got_v, ref_v);
        const bool ok_q = (rc == 0) && can_ok && check_err_ok(eq, 0.0, 0.0);
        const bool ok_k = (rc == 0) && can_ok && check_err_ok(ek, 0.0, 0.0);
        const bool ok_v = (rc == 0) && can_ok && check_err_ok(ev, 0.0, 0.0);

        if (c.do_roofline) {
            const double bytes = static_cast<double>(6 * total) * sizeof(half);
            const RooflineMetrics rm = measure_roofline(5, 30, bytes, [&]() {
                (void)es_vision_split_qkv_f16(d_q.ptr(), d_k.ptr(), d_v.ptr(), d_qkv.cptr(),
                                              c.seq_len, c.hidden, nullptr);
            });
            char nq[64];
            std::snprintf(nq, sizeof(nq), "%s(Q)", c.label);
            report_roofline(nq, ok_q, eq, 0.0, 0.0, rm, "scalar 16b copy + int64 div idx/hidden");
            report("split_qkv_f16_qwen3_1024x1280(K)", ok_k, ek, 0.0, 0.0);
            report("split_qkv_f16_qwen3_1024x1280(V)", ok_v, ev, 0.0, 0.0);
            check_sabotage("split_qkv_f16_sab_swap_kv", compare_f16_vs_f64(got_k, ref_v),
                           0.5, 0.5, "[req div > 0.5: K slice != V slice]");
        } else {
            const bool ok_all = ok_q && ok_k && ok_v;
            report(c.label, ok_all, eq, 0.0, 0.0);
        }
    }
}

static void test_rope_mrope_3d() {
    Rng rng(808);
    const int n_toks = 32;
    const int n_q_heads = 16;
    const int n_kv_heads = 4;
    const int head_dim = 128;
    const int rot_dim = 64;
    const int half_rot = rot_dim / 2;
    const int sec_t = 11, sec_h = 11, sec_w = 10;
    const float rope_theta = 1000000.0f;
    const float yarn_factor = 1.5f;
    const size_t q_total = static_cast<size_t>(n_toks) * n_q_heads * head_dim;
    const size_t k_total = static_cast<size_t>(n_toks) * n_kv_heads * head_dim;

    std::vector<half> h_q(q_total), h_k(k_total);
    for (auto& x : h_q) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_k) x = f32_to_h(rng.uniform(-1.5f, 1.5f));

    std::vector<int> pos_t(static_cast<size_t>(n_toks)), pos_h(static_cast<size_t>(n_toks)),
                     pos_w(static_cast<size_t>(n_toks));
    for (int i = 0; i < n_toks; ++i) {
        pos_t[static_cast<size_t>(i)] = 10 + i / 8;
        pos_h[static_cast<size_t>(i)] = 10 + (i % 8) / 2;
        pos_w[static_cast<size_t>(i)] = 10 + (i % 2) * 3 + (i % 5);
    }

    auto compute_ref = [&](const std::vector<int>& pt, const std::vector<int>& ph,
                           const std::vector<int>& pw, float yf,
                           std::vector<double>& ref_q, std::vector<double>& ref_k) {
        ref_q.resize(q_total);
        ref_k.resize(k_total);
        for (size_t i = 0; i < q_total; ++i) ref_q[i] = h_to_d(h_q[i]);
        for (size_t i = 0; i < k_total; ++i) ref_k[i] = h_to_d(h_k[i]);
        const double scale = (yf > 1.0f) ? static_cast<double>(yf) : 1.0;
        const double pi = 3.14159265358979323846;
        const double log_base = std::log(static_cast<double>(rope_theta));
        const double orig_f = 262144.0;
        double low_dim = std::floor((static_cast<double>(rot_dim) * std::log(orig_f / (32.0 * 2.0 * pi))) / (2.0 * log_base));
        double high_dim = std::ceil((static_cast<double>(rot_dim) * std::log(orig_f / (1.0 * 2.0 * pi))) / (2.0 * log_base));
        const double max_pair = static_cast<double>(half_rot - 1);
        low_dim = std::clamp(low_dim, 0.0, max_pair);
        high_dim = std::clamp(high_dim, 0.0, max_pair);
        for (int t = 0; t < n_toks; ++t) {
            for (int d = 0; d < half_rot; ++d) {
                int p = pt[static_cast<size_t>(t)];
                if ((d % 3) == 1 && d < 3 * sec_h) p = ph[static_cast<size_t>(t)];
                else if ((d % 3) == 2 && d < 3 * sec_w) p = pw[static_cast<size_t>(t)];
                double inv_freq = 1.0 / std::pow(static_cast<double>(rope_theta), (2.0 * d) / static_cast<double>(rot_dim));
                if (scale > 1.0) {
                    double ramp = (high_dim > low_dim) ? ((static_cast<double>(d) - low_dim) / (high_dim - low_dim)) : 1.0;
                    ramp = std::clamp(ramp, 0.0, 1.0);
                    inv_freq = inv_freq * (1.0 - ramp) + (inv_freq / scale) * ramp;
                }
                const double angle = static_cast<double>(p) * inv_freq;
                const double cs = std::cos(angle);
                const double sn = std::sin(angle);
                for (int h = 0; h < n_q_heads; ++h) {
                    const size_t base = (static_cast<size_t>(t) * n_q_heads + h) * head_dim;
                    const double x0 = ref_q[base + d], x1 = ref_q[base + d + half_rot];
                    ref_q[base + d] = x0 * cs - x1 * sn;
                    ref_q[base + d + half_rot] = x1 * cs + x0 * sn;
                }
                for (int h = 0; h < n_kv_heads; ++h) {
                    const size_t base = (static_cast<size_t>(t) * n_kv_heads + h) * head_dim;
                    const double x0 = ref_k[base + d], x1 = ref_k[base + d + half_rot];
                    ref_k[base + d] = x0 * cs - x1 * sn;
                    ref_k[base + d + half_rot] = x1 * cs + x0 * sn;
                }
            }
        }
    };

    std::vector<double> ref_q3d, ref_k3d;
    compute_ref(pos_t, pos_h, pos_w, yarn_factor, ref_q3d, ref_k3d);

    GuardedBuf<half> d_q(q_total), d_k(k_total);
    GuardedBuf<int> d_pt(static_cast<size_t>(n_toks)), d_ph(static_cast<size_t>(n_toks)),
                    d_pw(static_cast<size_t>(n_toks));
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_pt.upload(pos_t);
    d_ph.upload(pos_h);
    d_pw.upload(pos_w);
    const int rc3 = es_rope_mrope_3d_yarn_f16(
        d_q.ptr(), d_k.ptr(), d_pt.cptr(), d_ph.cptr(), d_pw.cptr(), n_toks, n_q_heads, n_kv_heads,
        head_dim, rot_dim, sec_t, sec_h, sec_w, rope_theta, yarn_factor,
        1.0f, 32.0f, 1.0f, 262144, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Err eq3 = compare_f16_vs_f64(d_q.download(), ref_q3d);
    const Err ek3 = compare_f16_vs_f64(d_k.download(), ref_k3d);
    const bool c3 = d_q.verify_canaries("mrope3d_q") && d_k.verify_canaries("mrope3d_k");
    report("rope_mrope_3d_f16(3D Q)", (rc3 == 0) && c3 && check_err_ok(eq3, 3e-3, 1e-3), eq3, 3e-3, 1e-3);
    report("rope_mrope_3d_f16(3D K)", (rc3 == 0) && c3 && check_err_ok(ek3, 3e-3, 1e-3), ek3, 3e-3, 1e-3);

    // Case 2: 1D degenerate equivalence (pos_t == pos_h == pos_w)
    std::vector<int> pos_1d(static_cast<size_t>(n_toks));
    for (int i = 0; i < n_toks; ++i) pos_1d[static_cast<size_t>(i)] = i * 7 + 3;
    std::vector<double> ref_q1d, ref_k1d;
    compute_ref(pos_1d, pos_1d, pos_1d, 1.0f, ref_q1d, ref_k1d);
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_pt.upload(pos_1d);
    d_ph.upload(pos_1d);
    d_pw.upload(pos_1d);
    const int rc1 = es_rope_mrope_3d_yarn_f16(
        d_q.ptr(), d_k.ptr(), d_pt.cptr(), d_ph.cptr(), d_pw.cptr(), n_toks, n_q_heads, n_kv_heads,
        head_dim, rot_dim, sec_t, sec_h, sec_w, rope_theta, 1.0f,
        1.0f, 32.0f, 1.0f, 262144, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Err eq1 = compare_f16_vs_f64(d_q.download(), ref_q1d);
    const Err ek1 = compare_f16_vs_f64(d_k.download(), ref_k1d);
    report("rope_mrope_3d_f16(1D Q)", (rc1 == 0) && check_err_ok(eq1, 3e-3, 1e-3), eq1, 3e-3, 1e-3);
    report("rope_mrope_3d_f16(1D K)", (rc1 == 0) && check_err_ok(ek1, 3e-3, 1e-3), ek1, 3e-3, 1e-3);

    // Case 3: Qwen4-VL exact [11, 11, 10] partition on a cudaStreamNonBlocking stream.
    {
        const int q4_toks = 48, q4_q_heads = 8, q4_kv_heads = 2, q4_hd = 256, q4_rot = 64;
        const int q4_half = q4_rot / 2, q4_st = 11, q4_sh = 11, q4_sw = 10;
        const float q4_theta = 10000000.0f;
        const size_t q4_qt = static_cast<size_t>(q4_toks) * q4_q_heads * q4_hd;
        const size_t q4_kt = static_cast<size_t>(q4_toks) * q4_kv_heads * q4_hd;
        std::vector<half> q4_hq(q4_qt), q4_hk(q4_kt);
        for (auto& x : q4_hq) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
        for (auto& x : q4_hk) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
        std::vector<int> q4_pt(static_cast<size_t>(q4_toks)), q4_ph(static_cast<size_t>(q4_toks)),
                         q4_pw(static_cast<size_t>(q4_toks));
        for (int i = 0; i < q4_toks; ++i) {
            q4_pt[static_cast<size_t>(i)] = 10 + (i / 12);
            q4_ph[static_cast<size_t>(i)] = 10 + ((i % 12) / 4);
            q4_pw[static_cast<size_t>(i)] = 10 + (i % 4);
        }
        std::vector<double> r_q(q4_qt), r_k(q4_kt);
        for (size_t i = 0; i < q4_qt; ++i) r_q[i] = h_to_d(q4_hq[i]);
        for (size_t i = 0; i < q4_kt; ++i) r_k[i] = h_to_d(q4_hk[i]);
        for (int t = 0; t < q4_toks; ++t) {
            for (int d = 0; d < q4_half; ++d) {
                int pos = q4_pt[static_cast<size_t>(t)];
                if ((d % 3) == 1 && d < 3 * q4_sh) pos = q4_ph[static_cast<size_t>(t)];
                else if ((d % 3) == 2 && d < 3 * q4_sw) pos = q4_pw[static_cast<size_t>(t)];
                const double inv_freq = 1.0 / std::pow(static_cast<double>(q4_theta), (2.0 * d) / static_cast<double>(q4_rot));
                const double angle = static_cast<double>(pos) * inv_freq;
                const double cs = std::cos(angle), sn = std::sin(angle);
                for (int h = 0; h < q4_q_heads; ++h) {
                    const size_t base = (static_cast<size_t>(t) * q4_q_heads + h) * q4_hd;
                    const double x0 = r_q[base + d], x1 = r_q[base + d + q4_half];
                    r_q[base + d] = x0 * cs - x1 * sn;
                    r_q[base + d + q4_half] = x1 * cs + x0 * sn;
                }
                for (int h = 0; h < q4_kv_heads; ++h) {
                    const size_t base = (static_cast<size_t>(t) * q4_kv_heads + h) * q4_hd;
                    const double x0 = r_k[base + d], x1 = r_k[base + d + q4_half];
                    r_k[base + d] = x0 * cs - x1 * sn;
                    r_k[base + d + q4_half] = x1 * cs + x0 * sn;
                }
            }
        }
        cudaStream_t nb_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking));
        GuardedBuf<half> dq(q4_qt), dk(q4_kt);
        GuardedBuf<int> dpt(static_cast<size_t>(q4_toks)), dph(static_cast<size_t>(q4_toks)),
                        dpw(static_cast<size_t>(q4_toks));
        dq.upload(q4_hq);
        dk.upload(q4_hk);
        dpt.upload(q4_pt);
        dph.upload(q4_ph);
        dpw.upload(q4_pw);
        const int rc4 = es_rope_mrope_3d_yarn_f16(
            dq.ptr(), dk.ptr(), dpt.cptr(), dph.cptr(), dpw.cptr(), q4_toks, q4_q_heads, q4_kv_heads,
            q4_hd, q4_rot, q4_st, q4_sh, q4_sw, q4_theta, 1.0f,
            1.0f, 32.0f, 1.0f, 262144, reinterpret_cast<es_stream_t>(nb_stream));
        CUDA_CHECK(cudaStreamSynchronize(nb_stream));
        CUDA_CHECK(cudaStreamDestroy(nb_stream));
        const Err eq4 = compare_f16_vs_f64(dq.download(), r_q);
        const Err ek4 = compare_f16_vs_f64(dk.download(), r_k);
        const bool c4 = dq.verify_canaries("mrope_q4_q") && dk.verify_canaries("mrope_q4_k");
        report("rope_mrope_3d_qwen4_11_11_10_Q", (rc4 == 0) && c4 && check_err_ok(eq4, 3e-3, 1e-3), eq4, 3e-3, 1e-3);
        report("rope_mrope_3d_qwen4_11_11_10_K", (rc4 == 0) && c4 && check_err_ok(ek4, 3e-3, 1e-3), ek4, 3e-3, 1e-3);
    }
}

static void test_rope_mrope_3d_yarn_parity_and_sabotage() {
    Rng rng(1201);
    const int n_toks = 16, n_q_heads = 16, n_kv_heads = 4, head_dim = 128, rot_dim = 64;
    const int half_rot = rot_dim / 2, sec_t = 11, sec_h = 11, sec_w = 10;
    const float rope_theta = 10000000.0f, yarn_factor = 1.5f, yarn_attn_factor = 1.0f;
    const float beta_fast = 32.0f, beta_slow = 1.0f;
    const int orig_max_pos = 262144;
    const size_t q_total = static_cast<size_t>(n_toks) * n_q_heads * head_dim;
    const size_t k_total = static_cast<size_t>(n_toks) * n_kv_heads * head_dim;

    std::vector<half> h_q(q_total), h_k(k_total);
    for (auto& x : h_q) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_k) x = f32_to_h(rng.uniform(-1.5f, 1.5f));
    std::vector<int32_t> pos(static_cast<size_t>(n_toks));
    for (int i = 0; i < n_toks; ++i) pos[static_cast<size_t>(i)] = 17 + i * 16384;

    GuardedBuf<half> d_qm(q_total), d_km(k_total), d_qy(q_total), d_ky(k_total);
    GuardedBuf<int32_t> d_pos(static_cast<size_t>(n_toks));
    d_qm.upload(h_q);
    d_km.upload(h_k);
    d_qy.upload(h_q);
    d_ky.upload(h_k);
    d_pos.upload(pos);

    const int rc_m = es_rope_mrope_3d_yarn_f16(
        d_qm.ptr(), d_km.ptr(), d_pos.cptr(), d_pos.cptr(), d_pos.cptr(),
        n_toks, n_q_heads, n_kv_heads, head_dim, rot_dim,
        sec_t, sec_h, sec_w, rope_theta, yarn_factor,
        yarn_attn_factor, beta_fast, beta_slow, orig_max_pos, nullptr);
    const int rc_y = es_rope_yarn_f16(
        d_qy.ptr(), d_ky.ptr(), d_pos.cptr(),
        n_toks, n_q_heads, n_kv_heads, head_dim, rot_dim,
        rope_theta, yarn_factor, yarn_attn_factor,
        beta_fast, beta_slow, orig_max_pos, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got_qm = d_qm.download(), got_km = d_km.download();
    const auto got_qy = d_qy.download(), got_ky = d_ky.download();
    const Err eq = nc_proof::compare_f16_bits(got_qm, got_qy);
    const Err ek = nc_proof::compare_f16_bits(got_km, got_ky);
    const bool ok_p = (rc_m == 0) && (rc_y == 0) && check_err_ok(eq, 1e-4, 1e-4) && check_err_ok(ek, 1e-4, 1e-4);
    report("mrope_3d_yarn_vs_rope_yarn", ok_p, eq, 1e-4, 1e-4);

    std::vector<double> naive_q(q_total);
    for (int t = 0; t < n_toks; ++t) {
        for (int d = 0; d < half_rot; ++d) {
            const double inv_freq = 1.0 / std::pow(static_cast<double>(rope_theta), (2.0 * d) / static_cast<double>(rot_dim));
            const double naive_angle = (static_cast<double>(pos[static_cast<size_t>(t)]) / static_cast<double>(yarn_factor)) * inv_freq;
            const double cs = std::cos(naive_angle), sn = std::sin(naive_angle);
            for (int h = 0; h < n_q_heads; ++h) {
                const size_t base = (static_cast<size_t>(t) * n_q_heads + h) * head_dim;
                const double x0 = h_to_d(h_q[base + d]), x1 = h_to_d(h_q[base + d + half_rot]);
                naive_q[base + d] = x0 * cs - x1 * sn;
                naive_q[base + d + half_rot] = x1 * cs + x0 * sn;
            }
        }
    }
    check_sabotage("mrope_3d_yarn_sabotage_linear", compare_f16_vs_f64(got_qm, naive_q),
                   0.5, 0.5, "[req max_abs > 0.5: YaRN != naive linear]");
}

static double cpu_bicubic_weight(double x) {
    const double ax = std::fabs(x);
    if (ax <= 1.0) return (1.5 * ax - 2.5) * ax * ax + 1.0;
    if (ax < 2.0) return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    return 0.0;
}

static void cpu_resize_norm_patchify_area_avg_ref(
    const std::vector<unsigned char>& h_rgb,
    int src_h, int src_w, int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    const float mean[3], const float inv_std[3],
    std::vector<double>& ref)
{
    const int num_patches = (dst_h / patch_size) * (dst_w / patch_size);
    const int patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    ref.assign(static_cast<size_t>(num_patches) * static_cast<size_t>(patch_dim), 0.0);

    const double scale_x = static_cast<double>(src_w) / static_cast<double>(dst_w);
    const double scale_y = static_cast<double>(src_h) / static_cast<double>(dst_h);
    std::vector<double> horiz(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3, 0.0);
    for (int ix = 0; ix < dst_w; ++ix) {
        const double x0 = static_cast<double>(ix) * scale_x;
        const double x1 = static_cast<double>(ix + 1) * scale_x;
        const int sx_start = std::max(0, static_cast<int>(std::floor(x0)));
        const int sx_end = std::max(sx_start, std::min(src_w - 1, static_cast<int>(std::ceil(x1)) - 1));
        double w_sum = 0.0;
        std::vector<double> wx(static_cast<size_t>(sx_end - sx_start + 1), 0.0);
        for (int sx = sx_start; sx <= sx_end; ++sx) {
            const double cov = std::max(0.0, std::min(static_cast<double>(sx + 1), x1) - std::max(static_cast<double>(sx), x0));
            wx[static_cast<size_t>(sx - sx_start)] = cov;
            w_sum += cov;
        }
        const double inv_w = (w_sum > 0.0) ? (1.0 / w_sum) : 1.0;
        for (int sy = 0; sy < src_h; ++sy) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            const size_t row_base = static_cast<size_t>(sy) * src_w;
            for (int sx = sx_start; sx <= sx_end; ++sx) {
                const double w = wx[static_cast<size_t>(sx - sx_start)];
                const size_t p = (row_base + sx) * 3;
                a0 += w * static_cast<double>(h_rgb[p]);
                a1 += w * static_cast<double>(h_rgb[p + 1]);
                a2 += w * static_cast<double>(h_rgb[p + 2]);
            }
            const size_t h_off = (static_cast<size_t>(sy) * dst_w + ix) * 3;
            horiz[h_off] = a0 * inv_w;
            horiz[h_off + 1] = a1 * inv_w;
            horiz[h_off + 2] = a2 * inv_w;
        }
    }

    const int gw_m = (dst_w / patch_size) / merge_size;
    const int ps_sq = patch_size * patch_size;
    for (int iy = 0; iy < dst_h; ++iy) {
        const double y0 = static_cast<double>(iy) * scale_y;
        const double y1 = static_cast<double>(iy + 1) * scale_y;
        const int sy_start = std::max(0, static_cast<int>(std::floor(y0)));
        const int sy_end = std::max(sy_start, std::min(src_h - 1, static_cast<int>(std::ceil(y1)) - 1));
        double w_sum = 0.0;
        std::vector<double> wy(static_cast<size_t>(sy_end - sy_start + 1), 0.0);
        for (int sy = sy_start; sy <= sy_end; ++sy) {
            const double cov = std::max(0.0, std::min(static_cast<double>(sy + 1), y1) - std::max(static_cast<double>(sy), y0));
            wy[static_cast<size_t>(sy - sy_start)] = cov;
            w_sum += cov;
        }
        const double inv_w = (w_sum > 0.0) ? (1.0 / w_sum) : 1.0;
        for (int ix = 0; ix < dst_w; ++ix) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int sy = sy_start; sy <= sy_end; ++sy) {
                const double w = wy[static_cast<size_t>(sy - sy_start)];
                const size_t h_off = (static_cast<size_t>(sy) * dst_w + ix) * 3;
                a0 += w * horiz[h_off];
                a1 += w * horiz[h_off + 1];
                a2 += w * horiz[h_off + 2];
            }
            const double rgb_v[3] = {
                std::clamp(a0 * inv_w, 0.0, 255.0),
                std::clamp(a1 * inv_w, 0.0, 255.0),
                std::clamp(a2 * inv_w, 0.0, 255.0),
            };
            const int gy = iy / patch_size, py = iy - gy * patch_size;
            const int gx = ix / patch_size, px = ix - gx * patch_size;
            const int bh = gy / merge_size, mh = gy - bh * merge_size;
            const int bw = gx / merge_size, mw = gx - bw * merge_size;
            const int row_idx = ((bh * gw_m + bw) * merge_size + mh) * merge_size + mw;
            const int row_base = row_idx * patch_dim;
            const int pix_in_patch = py * patch_size + px;
            for (int c = 0; c < 3; ++c) {
                const double norm_v = (rgb_v[c] / 255.0 - static_cast<double>(mean[c])) * static_cast<double>(inv_std[c]);
                const int c_base = row_base + c * temporal_patch_size * ps_sq + pix_in_patch;
                for (int t = 0; t < temporal_patch_size; ++t) ref[static_cast<size_t>(c_base + t * ps_sq)] = norm_v;
            }
        }
    }
}

static void cpu_resize_norm_patchify_bicubic_ref(
    const std::vector<unsigned char>& h_rgb,
    int src_h, int src_w, int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    const float mean[3], const float inv_std[3],
    std::vector<double>& ref)
{
    const int num_patches = (dst_h / patch_size) * (dst_w / patch_size);
    const int patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    ref.assign(static_cast<size_t>(num_patches) * static_cast<size_t>(patch_dim), 0.0);

    const int gw_m = (dst_w / patch_size) / merge_size;
    const int ps_sq = patch_size * patch_size;
    const double scale_y = static_cast<double>(src_h) / static_cast<double>(dst_h);
    const double scale_x = static_cast<double>(src_w) / static_cast<double>(dst_w);
    const double filter_scale_y = std::max(scale_y, 1.0);
    const double filter_scale_x = std::max(scale_x, 1.0);
    const double inv_fs_y = 1.0 / filter_scale_y;
    const double inv_fs_x = 1.0 / filter_scale_x;
    const int radius_y = std::min(24, static_cast<int>(std::ceil(2.0 * filter_scale_y)));
    const int radius_x = std::min(24, static_cast<int>(std::ceil(2.0 * filter_scale_x)));

    for (int iy = 0; iy < dst_h; ++iy) {
        const double cy = (static_cast<double>(iy) + 0.5) * scale_y - 0.5;
        const int yc = static_cast<int>(std::floor(cy));
        const int y_start = std::max(0, yc - radius_y);
        const int y_end = std::min(src_h - 1, yc + radius_y);

        for (int ix = 0; ix < dst_w; ++ix) {
            double rgb_v[3] = {0.0, 0.0, 0.0};
            if (dst_h == src_h && dst_w == src_w) {
                const size_t p = (static_cast<size_t>(iy) * src_w + ix) * 3;
                rgb_v[0] = static_cast<double>(h_rgb[p]);
                rgb_v[1] = static_cast<double>(h_rgb[p + 1]);
                rgb_v[2] = static_cast<double>(h_rgb[p + 2]);
            } else {
                const double cx = (static_cast<double>(ix) + 0.5) * scale_x - 0.5;
                const int xc = static_cast<int>(std::floor(cx));
                const int x_start = std::max(0, xc - radius_x);
                const int x_end = std::min(src_w - 1, xc + radius_x);

                double w_sum_x = 0.0;
                for (int sx = x_start; sx <= x_end; ++sx) {
                    w_sum_x += cpu_bicubic_weight((static_cast<double>(sx) - cx) * inv_fs_x);
                }
                double acc[3] = {0.0, 0.0, 0.0};
                double w_sum_y = 0.0;
                for (int sy = y_start; sy <= y_end; ++sy) {
                    const double wy = cpu_bicubic_weight((static_cast<double>(sy) - cy) * inv_fs_y);
                    w_sum_y += wy;
                    double row[3] = {0.0, 0.0, 0.0};
                    for (int sx = x_start; sx <= x_end; ++sx) {
                        const double wx = cpu_bicubic_weight((static_cast<double>(sx) - cx) * inv_fs_x);
                        const size_t p = (static_cast<size_t>(sy) * src_w + sx) * 3;
                        row[0] += wx * static_cast<double>(h_rgb[p]);
                        row[1] += wx * static_cast<double>(h_rgb[p + 1]);
                        row[2] += wx * static_cast<double>(h_rgb[p + 2]);
                    }
                    acc[0] += wy * row[0];
                    acc[1] += wy * row[1];
                    acc[2] += wy * row[2];
                }
                const double w_tot = w_sum_y * w_sum_x;
                for (int c = 0; c < 3; ++c) {
                    rgb_v[c] = std::clamp((w_tot != 0.0) ? (acc[c] / w_tot) : 0.0, 0.0, 255.0);
                }
            }
            const int gy = iy / patch_size, py = iy - gy * patch_size;
            const int gx = ix / patch_size, px = ix - gx * patch_size;
            const int bh = gy / merge_size, mh = gy - bh * merge_size;
            const int bw = gx / merge_size, mw = gx - bw * merge_size;
            const int row_idx = ((bh * gw_m + bw) * merge_size + mh) * merge_size + mw;
            const int row_base = row_idx * patch_dim;
            const int pix_in_patch = py * patch_size + px;
            for (int c = 0; c < 3; ++c) {
                const double norm_v = (rgb_v[c] / 255.0 - static_cast<double>(mean[c])) * static_cast<double>(inv_std[c]);
                const int c_base = row_base + c * temporal_patch_size * ps_sq + pix_in_patch;
                for (int t = 0; t < temporal_patch_size; ++t) ref[static_cast<size_t>(c_base + t * ps_sq)] = norm_v;
            }
        }
    }
}

// 11. es_vision_resize_norm_patchify_f16
static void test_resize_norm_patchify() {
    Rng rng(909);
    const int patch_size = 16;
    const int merge_size = 2;
    const int temporal_patch_size = 2;
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float inv_std[3] = {2.0f, 2.0f, 2.0f};

    // Guard check: non-divisible dst dims and null pointers.
    {
        GuardedBuf<unsigned char> rgb(32 * 32 * 3);
        GuardedBuf<half> out(32 * 32 * 6);
        out.poison_and_verify(0x0Au);
        const bool ok =
            (es_vision_resize_norm_patchify_f16(nullptr, rgb.cptr(), 32, 32, 32, 32, 16, 2, 2,
                                                0.5f, 0.5f, 0.5f, 2.0f, 2.0f, 2.0f, nullptr) == 1) &&
            (es_vision_resize_norm_patchify_f16(out.ptr(), nullptr, 32, 32, 32, 32, 16, 2, 2,
                                                0.5f, 0.5f, 0.5f, 2.0f, 2.0f, 2.0f, nullptr) == 1) &&
            (es_vision_resize_norm_patchify_f16(out.ptr(), rgb.cptr(), 32, 32, 48, 32, 16, 2, 2,
                                                0.5f, 0.5f, 0.5f, 2.0f, 2.0f, 2.0f, nullptr) == 1) &&
            out.verify_poison_intact(0x0Au) && out.verify_canaries("rnp_guard");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("resize_norm_patchify_guards", ok, e, 0.0, 0.0, "[rc==1 bad/indivisible dims, keeps poison]");
    }

    auto run_rnp = [&](const char* label, int sh, int sw, int dh, int dw, bool use_area,
                       double max_b, double rel_b, bool do_roofline, const char* cause) {
        std::vector<unsigned char> h_rgb(static_cast<size_t>(sh) * static_cast<size_t>(sw) * 3);
        for (auto& b : h_rgb) b = static_cast<unsigned char>(rng.next_u32() & 0xFFu);
        std::vector<double> ref;
        if (use_area && (sh != dh || sw != dw)) {
            cpu_resize_norm_patchify_area_avg_ref(h_rgb, sh, sw, dh, dw, patch_size, merge_size,
                                                  temporal_patch_size, mean, inv_std, ref);
        } else {
            cpu_resize_norm_patchify_bicubic_ref(h_rgb, sh, sw, dh, dw, patch_size, merge_size,
                                                 temporal_patch_size, mean, inv_std, ref);
        }
        GuardedBuf<unsigned char> d_rgb(h_rgb.size());
        GuardedBuf<half> d_out(ref.size());
        d_rgb.upload(h_rgb);
        d_out.poison_and_verify(0x0Bu);
        const int rc = es_vision_resize_norm_patchify_f16(
            d_out.ptr(), d_rgb.cptr(), sh, sw, dh, dw, patch_size, merge_size, temporal_patch_size,
            mean[0], mean[1], mean[2], inv_std[0], inv_std[1], inv_std[2], nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_out.download();
        const bool can_ok = d_rgb.verify_canaries(label) && d_out.verify_canaries(label);
        const Err e = compare_f16_vs_f64(got, ref);
        const bool ok = (rc == 0) && can_ok && all_finite_f16(got) && check_err_ok(e, max_b, rel_b);
        if (do_roofline) {
            const double bytes = static_cast<double>(h_rgb.size()) + static_cast<double>(ref.size()) * sizeof(half);
            const RooflineMetrics rm = measure_roofline(3, 15, bytes, [&]() {
                (void)es_vision_resize_norm_patchify_f16(
                    d_out.ptr(), d_rgb.cptr(), sh, sw, dh, dw, patch_size, merge_size, temporal_patch_size,
                    mean[0], mean[1], mean[2], inv_std[0], inv_std[1], inv_std[2], nullptr);
            });
            report_roofline(label, ok, e, max_b, rel_b, rm, cause);
        } else {
            report(label, ok, e, max_b, rel_b);
        }
    };

    run_rnp("resize_norm_patchify(up_45x53->64)", 45, 53, 64, 64, false, 1e-2, 2e-3, false, "");
    run_rnp("resize_norm_patchify(id_64)", 64, 64, 64, 64, false, 3e-3, 1e-3, false, "");
    run_rnp("resize_norm_patchify(dn_ni_97x83)", 97, 83, 64, 64, true, 3e-3, 1e-3, false, "");
    run_rnp("resize_norm_patchify(dn_1ax_96x64)", 96, 64, 64, 64, true, 3e-3, 1e-3, false, "");
    run_rnp("resize_norm_patchify(mixed_48x96)", 48, 96, 64, 64, false, 1e-2, 2e-3, false, "");
    // Real ViT 512x512 (1024 patches) identity & 640x640->512x512 area-avg downscale rooflines.
    run_rnp("resize_norm_patchify(id_512_1024p)", 512, 512, 512, 512, false, 3e-3, 1e-3, true,
            "byte RGB reads + strided patch scatter (temporal=2)");
    run_rnp("resize_norm_patchify(dn_640->512)", 640, 640, 512, 512, true, 3e-3, 1e-3, true,
            "2D nested area-avg tap loop + strided RGB/scatter");

    // Preserve 2x & 4x 1px thin white grid lines: area-avg proof, bicubic sabotage, and positive line energy.
    {
        const int g_src = 128;
        const int v_lines[4] = {17, 51, 89, 113};
        const int h_lines[4] = {19, 53, 91, 115};
        std::vector<unsigned char> grid_rgb(static_cast<size_t>(g_src) * g_src * 3, 0);
        for (int li = 0; li < 4; ++li) {
            for (int y = 0; y < g_src; ++y) {
                const size_t p = (static_cast<size_t>(y) * g_src + v_lines[li]) * 3;
                grid_rgb[p] = grid_rgb[p + 1] = grid_rgb[p + 2] = 255;
            }
            for (int x = 0; x < g_src; ++x) {
                const size_t p = (static_cast<size_t>(h_lines[li]) * g_src + x) * 3;
                grid_rgb[p] = grid_rgb[p + 1] = grid_rgb[p + 2] = 255;
            }
        }
        const float zero_mean[3] = {0.0f, 0.0f, 0.0f};
        const float unit_istd[3] = {1.0f, 1.0f, 1.0f};

        GuardedBuf<unsigned char> d_grid(grid_rgb.size());
        d_grid.upload(grid_rgb);

        const int scales[2] = {2, 4};
        for (int sc : scales) {
            const int g_dst = g_src / sc;
            std::vector<double> g_ref, g_bicubic_ref;
            cpu_resize_norm_patchify_area_avg_ref(
                grid_rgb, g_src, g_src, g_dst, g_dst,
                patch_size, merge_size, temporal_patch_size, zero_mean, unit_istd, g_ref);
            cpu_resize_norm_patchify_bicubic_ref(
                grid_rgb, g_src, g_src, g_dst, g_dst,
                patch_size, merge_size, temporal_patch_size, zero_mean, unit_istd, g_bicubic_ref);

            GuardedBuf<half> d_g_out(g_ref.size());
            d_g_out.poison_and_verify(0x0Cu);
            const int rc = es_vision_resize_norm_patchify_f16(
                d_g_out.ptr(), d_grid.cptr(), g_src, g_src, g_dst, g_dst,
                patch_size, merge_size, temporal_patch_size,
                zero_mean[0], zero_mean[1], zero_mean[2],
                unit_istd[0], unit_istd[1], unit_istd[2], nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto g_got = d_g_out.download();
            const bool can_ok = d_grid.verify_canaries("grid_src") && d_g_out.verify_canaries("grid_dst");

            char label[64];
            std::snprintf(label, sizeof(label), "area_avg_1px_grid(%dx_ref)", sc);
            const Err eg = compare_f16_vs_f64(g_got, g_ref);
            report(label, (rc == 0) && can_ok && check_err_ok(eg, 3e-3, 1e-3), eg, 3e-3, 1e-3);

            // Sabotage control: bicubic downscale ref must diverge from area-average GPU output.
            std::snprintf(label, sizeof(label), "area_avg_vs_bicubic(%dx_sab)", sc);
            const Err esab = compare_f16_vs_f64(g_got, g_bicubic_ref);
            report(label, !esab.has_nan_inf && esab.max_abs > 0.05, esab, 1e3, 1e3,
                   "[req max_abs > 0.05: area-avg != bicubic]");

            // Verify every expected patch intersecting each 1px line carries strictly positive energy.
            const int gw_m = (g_dst / patch_size) / merge_size;
            const int patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
            bool energy_ok = true;
            double min_line_peak = 1e9;
            for (int li = 0; li < 4; ++li) {
                const int dx = v_lines[li] / sc;
                const int gx = dx / patch_size, px = dx - gx * patch_size;
                const int bw = gx / merge_size, mw = gx - bw * merge_size;
                double v_peak = 0.0;
                for (int iy = 0; iy < g_dst; ++iy) {
                    const int gy = iy / patch_size, py = iy - gy * patch_size;
                    const int bh = gy / merge_size, mh = gy - bh * merge_size;
                    const int row_idx = ((bh * gw_m + bw) * merge_size + mh) * merge_size + mw;
                    const double val = h_to_d(g_got[static_cast<size_t>(row_idx) * patch_dim + py * patch_size + px]);
                    if (val > v_peak) v_peak = val;
                }
                min_line_peak = std::min(min_line_peak, v_peak);
                if (v_peak <= 0.05) energy_ok = false;

                const int dy = h_lines[li] / sc;
                const int gy = dy / patch_size, py = dy - gy * patch_size;
                const int bh = gy / merge_size, mh = gy - bh * merge_size;
                double h_peak = 0.0;
                for (int ix = 0; ix < g_dst; ++ix) {
                    const int gx2 = ix / patch_size, px2 = ix - gx2 * patch_size;
                    const int bw2 = gx2 / merge_size, mw2 = gx2 - bw2 * merge_size;
                    const int row_idx = ((bh * gw_m + bw2) * merge_size + mh) * merge_size + mw2;
                    const double val = h_to_d(g_got[static_cast<size_t>(row_idx) * patch_dim + py * patch_size + px2]);
                    if (val > h_peak) h_peak = val;
                }
                min_line_peak = std::min(min_line_peak, h_peak);
                if (h_peak <= 0.05) energy_ok = false;
            }
            std::snprintf(label, sizeof(label), "area_avg_1px_energy(%dx)", sc);
            Err ee;
            ee.max_abs = min_line_peak;
            char note[64];
            std::snprintf(note, sizeof(note), "[min_line_peak=%.4g, req > 0.05]", min_line_peak);
            report(label, energy_ok, ee, 1e3, 1e3, note);
        }
    }
}

int main() {
    print_vram_header("test_vision_convert_mrope_patch");
    run_canary_self_test();
    test_bf16_to_f16();
    test_split_qkv();
    test_rope_mrope_3d();
    test_rope_mrope_3d_yarn_parity_and_sabotage();
    test_resize_norm_patchify();
    return print_suite_summary("test_vision_convert_mrope_patch");
}
