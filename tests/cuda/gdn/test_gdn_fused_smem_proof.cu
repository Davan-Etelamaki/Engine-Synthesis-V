// Scope: Real-dim CUDA proofs for SMEM-only GDN WY prep, transposed decode, and Conv1D+RMSNorm piggyback.
// Targets: es_gdn_prepare_wy_wu_smem_f32, es_gdn_decode_transposed_f32, es_conv_rmsnorm_piggyback_f32.
// Invariants: FP64 CPU oracle parity, NaN poison + 256B OOB canaries, 2-stream isolation, invalid-arg guards.
#include "test_common.cuh"
#include "es_kernels/gdn.h"

namespace {

static void cpu_ref_wy_wu(
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& beta,
    const std::vector<float>& g_cum,
    std::vector<float>& w_ref,
    std::vector<float>& u_ref,
    int32_t bsz,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size)
{
    const int32_t bh_total = bsz * num_heads;
    const int32_t num_chunks = (seqlen + chunk_size - 1) / chunk_size;
    w_ref.assign(k.size(), 0.0f);
    u_ref.assign(v.size(), 0.0f);

    for (int32_t bh = 0; bh < bh_total; ++bh) {
        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t t0 = c * chunk_size;
            const int32_t len = std::min(chunk_size, seqlen - t0);
            const size_t seq_base = static_cast<size_t>(bh) * seqlen + t0;

            std::vector<double> A(static_cast<size_t>(len) * len, 0.0);
            std::vector<double> T(static_cast<size_t>(len) * len, 0.0);

            for (int32_t i = 1; i < len; ++i) {
                for (int32_t j = 0; j < i; ++j) {
                    double dot = 0.0;
                    for (int32_t d = 0; d < k_dim; ++d) {
                        dot += static_cast<double>(k[(seq_base + i) * k_dim + d]) *
                               static_cast<double>(k[(seq_base + j) * k_dim + d]);
                    }
                    double diff = static_cast<double>(g_cum[seq_base + i]) -
                                  static_cast<double>(g_cum[seq_base + j]);
                    if (diff < -80.0) diff = -80.0;
                    if (diff > 0.0) diff = 0.0;
                    A[i * len + j] = static_cast<double>(beta[seq_base + i]) * std::exp(diff) * dot;
                }
            }

            for (int32_t i = 0; i < len; ++i) {
                T[i * len + i] = 1.0;
                for (int32_t j = 0; j < i; ++j) {
                    double acc = 0.0;
                    for (int32_t m = j; m < i; ++m) {
                        acc += A[i * len + m] * T[m * len + j];
                    }
                    T[i * len + j] = -acc;
                }
            }

            for (int32_t i = 0; i < len; ++i) {
                for (int32_t d = 0; d < k_dim; ++d) {
                    double acc = 0.0;
                    for (int32_t j = 0; j <= i; ++j) {
                        double gj = static_cast<double>(g_cum[seq_base + j]);
                        if (gj < -80.0) gj = -80.0;
                        if (gj > 0.0) gj = 0.0;
                        double kj = static_cast<double>(k[(seq_base + j) * k_dim + d]) *
                                    static_cast<double>(beta[seq_base + j]) * std::exp(gj);
                        acc += T[i * len + j] * kj;
                    }
                    w_ref[(seq_base + i) * k_dim + d] = static_cast<float>(acc);
                }
                for (int32_t d = 0; d < v_dim; ++d) {
                    double acc = 0.0;
                    for (int32_t j = 0; j <= i; ++j) {
                        double vj = static_cast<double>(v[(seq_base + j) * v_dim + d]) *
                                    static_cast<double>(beta[seq_base + j]);
                        acc += T[i * len + j] * vj;
                    }
                    u_ref[(seq_base + i) * v_dim + d] = static_cast<float>(acc);
                }
            }
        }
    }
}

static bool test_wy_wu_case(
    const char* name,
    int32_t bsz,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0x51A10001u ^ static_cast<uint32_t>(seqlen * 17 + k_dim));
    const size_t n_tok = static_cast<size_t>(bsz) * num_heads * seqlen;
    std::vector<float> h_k(n_tok * k_dim);
    std::vector<float> h_v(n_tok * v_dim);
    std::vector<float> h_beta(n_tok);
    std::vector<float> h_gcum(n_tok);

    // Normalized-scale keys so (I+A) is well-conditioned
    const float k_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
    for (float& x : h_k) x = rng.next_f32(-k_scale, k_scale);
    fill_rand_f32(h_v, rng, -0.5f, 0.5f);
    for (float& x : h_beta) x = rng.next_f32(0.05f, 0.85f);

    // Build chunk-local non-increasing cumulative log-decay <= 0
    for (int32_t bh = 0; bh < bsz * num_heads; ++bh) {
        for (int32_t t = 0; t < seqlen; ++t) {
            const float step_g = rng.next_f32(-0.35f, -0.01f);
            if ((t % chunk_size) == 0) {
                h_gcum[static_cast<size_t>(bh) * seqlen + t] = step_g;
            } else {
                h_gcum[static_cast<size_t>(bh) * seqlen + t] =
                    h_gcum[static_cast<size_t>(bh) * seqlen + t - 1] + step_g;
            }
        }
    }

    std::vector<float> w_ref, u_ref;
    cpu_ref_wy_wu(h_k, h_v, h_beta, h_gcum, w_ref, u_ref,
                  bsz, num_heads, seqlen, k_dim, v_dim, chunk_size);

    law33::GuardedBuf<float> d_k(h_k.size()), d_v(h_v.size());
    law33::GuardedBuf<float> d_beta(h_beta.size()), d_gcum(h_gcum.size());
    law33::GuardedBuf<float> d_w(h_k.size()), d_u(h_v.size());

    d_k.upload(h_k);
    d_v.upload(h_v);
    d_beta.upload(h_beta);
    d_gcum.upload(h_gcum);
    d_w.poison_and_verify();
    d_u.poison_and_verify();

    es_status_t st = es_gdn_prepare_wy_wu_smem_f32(
        d_k.ptr(), d_v.ptr(), d_beta.ptr(), d_gcum.ptr(),
        d_w.ptr(), d_u.ptr(),
        bsz, num_heads, seqlen, k_dim, v_dim, chunk_size, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_w.verify_canaries(name) && d_u.verify_canaries(name) &&
                        d_k.verify_canaries(name) && d_v.verify_canaries(name);
    std::vector<float> h_w = d_w.download();
    std::vector<float> h_u = d_u.download();

    const ErrStats ew = compute_err_f32(h_w.data(), w_ref.data(), w_ref.size());
    const ErrStats eu = compute_err_f32(h_u.data(), u_ref.data(), u_ref.size());
    const float max_abs = std::max(ew.max_abs, eu.max_abs);
    const float rel_l2 = std::max(ew.rel_l2, eu.rel_l2);

    const double bytes = static_cast<double>(h_k.size() * 2 + h_v.size() * 2 + h_beta.size() * 2) * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_gdn_prepare_wy_wu_smem_f32(
            d_k.ptr(), d_v.ptr(), d_beta.ptr(), d_gcum.ptr(),
            d_w.ptr(), d_u.ptr(),
            bsz, num_heads, seqlen, k_dim, v_dim, chunk_size, nullptr));
    });

    const bool ok = (st == ES_OK) && can_ok && (max_abs < 1e-4f) && (rel_l2 < 1e-5f);
    law33::report_roofline(name, ok, max_abs, rel_l2, rm, "wy_wu_smem_f32", fails);
    return ok;
}

static bool test_decode_transposed_case(
    const char* name,
    int32_t bsz,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0xDEC0DE01u ^ static_cast<uint32_t>(k_dim * 31 + num_v_heads));
    const size_t qk_n = static_cast<size_t>(bsz) * num_k_heads * k_dim;
    const size_t v_n = static_cast<size_t>(bsz) * num_v_heads * v_dim;
    const size_t hv_n = static_cast<size_t>(bsz) * num_v_heads;
    const size_t s_n = hv_n * static_cast<size_t>(v_dim) * k_dim;

    std::vector<float> h_q(qk_n), h_k(qk_n), h_v(v_n), h_g(hv_n), h_beta(hv_n);
    std::vector<float> h_s0(s_n);
    const float k_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
    fill_rand_f32(h_q, rng, -k_scale, k_scale);
    fill_rand_f32(h_k, rng, -k_scale, k_scale);
    fill_rand_f32(h_v, rng, -0.5f, 0.5f);
    fill_rand_f32(h_g, rng, -0.5f, -0.02f);
    fill_rand_f32(h_beta, rng, 0.05f, 0.9f);
    fill_rand_f32(h_s0, rng, -0.25f, 0.25f);

    // FP64 CPU reference
    std::vector<float> s_ref = h_s0;
    std::vector<float> o_ref(v_n, 0.0f);
    const int32_t group = num_v_heads / num_k_heads;
    for (int32_t b = 0; b < bsz; ++b) {
        for (int32_t hv = 0; hv < num_v_heads; ++hv) {
            const int32_t hk = hv / group;
            const size_t qk_off = (static_cast<size_t>(b) * num_k_heads + hk) * k_dim;
            const size_t hv_idx = static_cast<size_t>(b) * num_v_heads + hv;
            const size_t v_off = hv_idx * v_dim;
            const size_t s_off = hv_idx * static_cast<size_t>(v_dim) * k_dim;

            const double decay = std::exp(static_cast<double>(h_g[hv_idx]));
            const double beta = static_cast<double>(h_beta[hv_idx]);

            for (int32_t vr = 0; vr < v_dim; ++vr) {
                double kv = 0.0;
                for (int32_t ki = 0; ki < k_dim; ++ki) {
                    const double sd = static_cast<double>(s_ref[s_off + vr * k_dim + ki]) * decay;
                    s_ref[s_off + vr * k_dim + ki] = static_cast<float>(sd);
                    kv += sd * static_cast<double>(h_k[qk_off + ki]);
                }
                const double delta = beta * (static_cast<double>(h_v[v_off + vr]) - kv);
                double o = 0.0;
                for (int32_t ki = 0; ki < k_dim; ++ki) {
                    const double sn = static_cast<double>(s_ref[s_off + vr * k_dim + ki]) +
                                      delta * static_cast<double>(h_k[qk_off + ki]);
                    s_ref[s_off + vr * k_dim + ki] = static_cast<float>(sn);
                    o += sn * static_cast<double>(h_q[qk_off + ki]);
                }
                o_ref[v_off + vr] = static_cast<float>(o);
            }
        }
    }

    law33::GuardedBuf<float> d_q(qk_n), d_k(qk_n), d_v(v_n), d_g(hv_n), d_beta(hv_n);
    law33::GuardedBuf<float> d_s(s_n), d_o(v_n);
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_g.upload(h_g);
    d_beta.upload(h_beta);
    d_s.upload(h_s0);
    d_o.poison_and_verify();

    es_status_t st = es_gdn_decode_transposed_f32(
        d_q.ptr(), d_k.ptr(), d_v.ptr(), d_g.ptr(), d_beta.ptr(),
        d_s.ptr(), d_o.ptr(),
        bsz, num_k_heads, num_v_heads, k_dim, v_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_s.verify_canaries(name) && d_o.verify_canaries(name);
    std::vector<float> h_s_got = d_s.download();
    std::vector<float> h_o_got = d_o.download();

    const ErrStats es = compute_err_f32(h_s_got.data(), s_ref.data(), s_ref.size());
    const ErrStats eo = compute_err_f32(h_o_got.data(), o_ref.data(), o_ref.size());
    const float max_abs = std::max(es.max_abs, eo.max_abs);
    const float rel_l2 = std::max(es.rel_l2, eo.rel_l2);

    const double bytes = static_cast<double>(s_n * 2 + qk_n * 2 + v_n * 2) * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_gdn_decode_transposed_f32(
            d_q.ptr(), d_k.ptr(), d_v.ptr(), d_g.ptr(), d_beta.ptr(),
            d_s.ptr(), d_o.ptr(),
            bsz, num_k_heads, num_v_heads, k_dim, v_dim, nullptr));
    });

    const bool ok = (st == ES_OK) && can_ok && (max_abs < 1e-4f) && (rel_l2 < 1e-5f);
    law33::report_roofline(name, ok, max_abs, rel_l2, rm, "gdn_decode_transposed", fails);
    return ok;
}

static bool test_conv_rmsnorm_case(
    const char* name,
    int32_t bsz,
    int32_t channels,
    int32_t apply_silu,
    bool with_bias_and_prefetch,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0xC04F0001u ^ static_cast<uint32_t>(channels * 7 + bsz));
    const size_t x_n = static_cast<size_t>(bsz) * channels;
    const size_t st_n = x_n * 4u;
    const size_t w_n = static_cast<size_t>(channels) * 4u;

    std::vector<float> h_x(x_n), h_cw(w_n), h_cb(channels), h_st0(st_n), h_nw(channels);
    fill_rand_f32(h_x, rng, -1.0f, 1.0f);
    fill_rand_f32(h_cw, rng, -0.5f, 0.5f);
    fill_rand_f32(h_cb, rng, -0.2f, 0.2f);
    fill_rand_f32(h_st0, rng, -1.0f, 1.0f);
    fill_rand_f32(h_nw, rng, 0.5f, 1.5f);

    const float eps = 1e-6f;
    std::vector<float> st_ref = h_st0;
    std::vector<float> out_ref(x_n, 0.0f);

    for (int32_t b = 0; b < bsz; ++b) {
        std::vector<double> tmp(channels, 0.0);
        double sum_sq = 0.0;
        for (int32_t c = 0; c < channels; ++c) {
            float* sc = st_ref.data() + (static_cast<size_t>(b) * channels + c) * 4u;
            const float* wc = h_cw.data() + static_cast<size_t>(c) * 4u;
            const double s0 = sc[1];
            const double s1 = sc[2];
            const double s2 = sc[3];
            const double s3 = h_x[static_cast<size_t>(b) * channels + c];
            sc[0] = static_cast<float>(s0);
            sc[1] = static_cast<float>(s1);
            sc[2] = static_cast<float>(s2);
            sc[3] = static_cast<float>(s3);
            double acc = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + s3 * wc[3];
            if (with_bias_and_prefetch) acc += h_cb[c];
            if (apply_silu) acc = acc / (1.0 + std::exp(-acc));
            tmp[c] = acc;
            sum_sq += acc * acc;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(channels) + eps);
        for (int32_t c = 0; c < channels; ++c) {
            out_ref[static_cast<size_t>(b) * channels + c] =
                static_cast<float>(tmp[c] * inv_rms * static_cast<double>(h_nw[c]));
        }
    }

    law33::GuardedBuf<float> d_x(x_n), d_cw(w_n), d_cb(channels), d_st(st_n), d_nw(channels), d_out(x_n);
    law33::GuardedBuf<float> d_prefetch(4096);
    d_x.upload(h_x);
    d_cw.upload(h_cw);
    d_cb.upload(h_cb);
    d_st.upload(h_st0);
    d_nw.upload(h_nw);
    d_out.poison_and_verify();

    es_status_t st = es_conv_rmsnorm_piggyback_f32(
        d_x.ptr(), d_cw.ptr(), with_bias_and_prefetch ? d_cb.ptr() : nullptr,
        d_st.ptr(), d_nw.ptr(), d_out.ptr(),
        with_bias_and_prefetch ? d_prefetch.ptr() : nullptr,
        with_bias_and_prefetch ? (4096u * sizeof(float)) : 0u,
        bsz, channels, apply_silu, eps, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_st.verify_canaries(name) && d_out.verify_canaries(name);
    std::vector<float> h_st_got = d_st.download();
    std::vector<float> h_out_got = d_out.download();

    const ErrStats es = compute_err_f32(h_st_got.data(), st_ref.data(), st_ref.size());
    const ErrStats eo = compute_err_f32(h_out_got.data(), out_ref.data(), out_ref.size());
    const float max_abs = std::max(es.max_abs, eo.max_abs);
    const float rel_l2 = std::max(es.rel_l2, eo.rel_l2);

    const double bytes = static_cast<double>(st_n * 2 + x_n * 2 + w_n + channels) * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_conv_rmsnorm_piggyback_f32(
            d_x.ptr(), d_cw.ptr(), with_bias_and_prefetch ? d_cb.ptr() : nullptr,
            d_st.ptr(), d_nw.ptr(), d_out.ptr(),
            with_bias_and_prefetch ? d_prefetch.ptr() : nullptr,
            with_bias_and_prefetch ? (4096u * sizeof(float)) : 0u,
            bsz, channels, apply_silu, eps, nullptr));
    });

    const bool ok = (st == ES_OK) && can_ok && (max_abs < 1e-4f) && (rel_l2 < 1e-5f);
    law33::report_roofline(name, ok, max_abs, rel_l2, rm, "conv_rmsnorm_piggyback", fails);
    return ok;
}

static bool test_two_stream_isolation(int& fails) {
    cudaStream_t s1 = nullptr, s2 = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));

    const int32_t bsz = 2, heads = 8, seqlen = 64, d = 128, bt = 16;
    const size_t n = static_cast<size_t>(bsz) * heads * seqlen;
    Xorshift32 rng1(0x11112222u), rng2(0x33334444u);
    std::vector<float> k1(n * d), v1(n * d), b1(n), g1(n);
    std::vector<float> k2(n * d), v2(n * d), b2(n), g2(n);
    fill_rand_f32(k1, rng1, -0.08f, 0.08f);
    fill_rand_f32(v1, rng1, -0.5f, 0.5f);
    fill_rand_f32(b1, rng1, 0.1f, 0.8f);
    fill_rand_f32(g1, rng1, -0.2f, -0.01f);
    fill_rand_f32(k2, rng2, -0.08f, 0.08f);
    fill_rand_f32(v2, rng2, -0.5f, 0.5f);
    fill_rand_f32(b2, rng2, 0.1f, 0.8f);
    fill_rand_f32(g2, rng2, -0.2f, -0.01f);

    std::vector<float> w1_ref, u1_ref, w2_ref, u2_ref;
    cpu_ref_wy_wu(k1, v1, b1, g1, w1_ref, u1_ref, bsz, heads, seqlen, d, d, bt);
    cpu_ref_wy_wu(k2, v2, b2, g2, w2_ref, u2_ref, bsz, heads, seqlen, d, d, bt);

    law33::GuardedBuf<float> dk1(k1.size()), dv1(v1.size()), db1(n), dg1(n), dw1(k1.size()), du1(v1.size());
    law33::GuardedBuf<float> dk2(k2.size()), dv2(v2.size()), db2(n), dg2(n), dw2(k2.size()), du2(v2.size());
    dk1.upload(k1);
    dv1.upload(v1);
    db1.upload(b1);
    dg1.upload(g1);
    dw1.poison_and_verify();
    du1.poison_and_verify();
    dk2.upload(k2);
    dv2.upload(v2);
    db2.upload(b2);
    dg2.upload(g2);
    dw2.poison_and_verify();
    du2.poison_and_verify();

    ES_CHECK(es_gdn_prepare_wy_wu_smem_f32(dk1.ptr(), dv1.ptr(), db1.ptr(), dg1.ptr(), dw1.ptr(), du1.ptr(),
                                           bsz, heads, seqlen, d, d, bt, reinterpret_cast<es_stream_t>(s1)));
    ES_CHECK(es_gdn_prepare_wy_wu_smem_f32(dk2.ptr(), dv2.ptr(), db2.ptr(), dg2.ptr(), dw2.ptr(), du2.ptr(),
                                           bsz, heads, seqlen, d, d, bt, reinterpret_cast<es_stream_t>(s2)));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaStreamSynchronize(s2));

    auto hw1 = dw1.download(); auto hu1 = du1.download();
    auto hw2 = dw2.download(); auto hu2 = du2.download();
    const float e1 = std::max(compute_err_f32(hw1.data(), w1_ref.data(), w1_ref.size()).max_abs,
                              compute_err_f32(hu1.data(), u1_ref.data(), u1_ref.size()).max_abs);
    const float e2 = std::max(compute_err_f32(hw2.data(), w2_ref.data(), w2_ref.size()).max_abs,
                              compute_err_f32(hu2.data(), u2_ref.data(), u2_ref.size()).max_abs);
    const bool ok = (e1 < 1e-4f) && (e2 < 1e-4f) &&
                    dw1.verify_canaries("stream1_w") && dw2.verify_canaries("stream2_w");

    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaStreamDestroy(s2));
    report_case("gdn_two_stream_isolation", ok, std::max(e1, e2), 0.0f, 0.0f, 0.0, 0.0, fails);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gdn_fused_smem_proof (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    // 1. SMEM-only WY T_inv -> W, U
    test_wy_wu_case("wy_wu_smem_b2_h16_s128_d128_bt16", 2, 16, 128, 128, 128, 16, args, fails);
    test_wy_wu_case("wy_wu_smem_b1_h32_s53_d128_tail", 1, 32, 53, 128, 128, 16, args, fails);
    test_wy_wu_case("wy_wu_smem_b2_h8_s64_d256_tiled", 2, 8, 64, 256, 192, 16, args, fails);

    // 2a. Transposed GDN decode S[hv][v_dim][k_dim]
    test_decode_transposed_case("decode_transp_b4_hk16_hv32_d128", 4, 16, 32, 128, 128, args, fails);
    test_decode_transposed_case("decode_transp_b2_hk8_hv16_d64", 2, 8, 16, 64, 128, args, fails);
    test_decode_transposed_case("decode_transp_b2_hk4_hv8_d96_gen", 2, 4, 8, 96, 96, args, fails);

    // 2b. Piggybacked Conv1D + RMSNorm + L2 prefetch
    test_conv_rmsnorm_case("conv_rmsnorm_b4_c4096_silu_pref", 4, 4096, 1, true, args, fails);
    test_conv_rmsnorm_case("conv_rmsnorm_b2_c6144_nosilu", 2, 6144, 0, false, args, fails);

    // 3. Two-stream isolation (Gate 17)
    test_two_stream_isolation(fails);

    // 4. Invalid argument guards
    law33::GuardedBuf<float> d_dummy(16);
    d_dummy.poison_and_verify();
    const bool guards_ok =
        (es_gdn_prepare_wy_wu_smem_f32(nullptr, d_dummy.ptr(), d_dummy.ptr(), d_dummy.ptr(),
                                       d_dummy.ptr(), d_dummy.ptr(), 1, 1, 16, 128, 128, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_gdn_prepare_wy_wu_smem_f32(d_dummy.ptr(), d_dummy.ptr(), d_dummy.ptr(), d_dummy.ptr(),
                                       d_dummy.ptr(), d_dummy.ptr(), 1, 1, 16, 128, 128, 32, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_gdn_decode_transposed_f32(d_dummy.ptr(), d_dummy.ptr(), d_dummy.ptr(), d_dummy.ptr(), d_dummy.ptr(),
                                      d_dummy.ptr(), d_dummy.ptr(), 1, 3, 4, 128, 128, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_conv_rmsnorm_piggyback_f32(nullptr, d_dummy.ptr(), nullptr, d_dummy.ptr(), nullptr,
                                       d_dummy.ptr(), nullptr, 0, 1, 16, 1, 1e-6f, nullptr) == ES_ERR_INVALID_ARG) &&
        d_dummy.verify_canaries("invalid_args_dummy");
    report_case("gdn_fused_smem_invalid_args", guards_ok, guards_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
