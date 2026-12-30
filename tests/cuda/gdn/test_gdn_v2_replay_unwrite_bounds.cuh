// Scope: Independent fp64 math oracle, beta*||k||^2<=2 contraction, and non-finite
// NaN/Inf/overflow propagation (no masking) proofs for es_gdn_unwrite_track_delta_f16,
// es_gdn_unwrite_apply_f16, and es_gdn_suffix_replay_f16.
// Extracted from tests/cuda/gdn/test_gdn_v2_replay_unwrite.cu to keep files <= 1500 statements.
#pragma once

void run_gdn_stability_and_bounds_tests(int& fails) {
    const int32_t kh = 16, vh = 48, d = 128, gf = vh / kh, rank = 4;
    const size_t u_n = (size_t)vh * d * rank, s_n = (size_t)vh * d * d;
    const float f_inf = std::numeric_limits<float>::infinity();
    const float f_nan = std::numeric_limits<float>::quiet_NaN();
    Xorshift32 rng(0x515253u);
    auto make_k = [&](double norm_k) {
        std::vector<half> hk((size_t)kh * d);
        std::vector<double> tmp(d);
        for (int kg = 0; kg < kh; ++kg) {
            double s2 = 0.0;
            for (int i = 0; i < d; ++i) {
                tmp[i] = rng.next_f32(-1.0f, 1.0f);
                s2 += tmp[i] * tmp[i];
            }
            double sc = norm_k / std::sqrt(s2 + 1e-12);
            for (int i = 0; i < d; ++i) {
                hk[(size_t)kg * d + i] = f32_to_f16((float)(tmp[i] * sc));
            }
        }
        return hk;
    };
    // Independent fp64 recurrence on finite inputs (zero mirroring of NaN/Inf/FP16 clamps).
    auto beta_contract_d = [&](const half* k_row, double b) -> double {
        double kn2 = 0.0;
        for (int i = 0; i < d; ++i) {
            double ki = f16_to_f32(k_row[i]);
            kn2 += ki * ki;
        }
        return (kn2 > 0.0 && b > 0.0) ? std::min(b, 2.0 / kn2) : 0.0;
    };
    auto ref_unw = [&](std::vector<double>& u, const std::vector<half>& hk, double a, double b) {
        for (int h = 0; h < vh; ++h) {
            const half* kr = hk.data() + (size_t)(h / gf) * d;
            double be = beta_contract_d(kr, b);
            for (int r = 0; r < rank; ++r) {
                double dot = 0.0;
                for (int i = 0; i < d; ++i) {
                    dot += f16_to_f32(kr[i]) * u[((size_t)h * d + i) * rank + r];
                }
                for (int i = 0; i < d; ++i) {
                    size_t idx = ((size_t)h * d + i) * rank + r;
                    u[idx] = a * (u[idx] - be * f16_to_f32(kr[i]) * dot);
                }
            }
        }
    };
    auto ref_sr = [&](const std::vector<half>& hk, const std::vector<half>& hv,
                      const std::vector<float>& ha, const std::vector<float>& hb, int steps) {
        std::vector<double> s(s_n, 0.0);
        for (int t = 0; t < steps; ++t) {
            for (int h = 0; h < vh; ++h) {
                const half* kr = hk.data() + ((size_t)t * kh + (h / gf)) * d;
                double a = ha[(size_t)t * vh + h];
                double be = beta_contract_d(kr, hb[(size_t)t * vh + h]);
                for (int j = 0; j < d; ++j) {
                    double vp = 0.0;
                    double vv = f16_to_f32(hv[((size_t)t * vh + h) * d + j]);
                    for (int i = 0; i < d; ++i) {
                        size_t si = ((size_t)h * d + i) * d + j;
                        s[si] *= a;
                        vp += s[si] * f16_to_f32(kr[i]);
                    }
                    double dl = be * (vv - vp);
                    for (int i = 0; i < d; ++i) {
                        s[((size_t)h * d + i) * d + j] += f16_to_f32(kr[i]) * dl;
                    }
                }
            }
        }
        std::vector<float> rf(s_n);
        for (size_t i = 0; i < s_n; ++i) {
            rf[i] = (float)s[i];
        }
        return rf;
    };

    bool unw_ok = true;
    float unw_mx = 0.0f, unw_rl2 = 0.0f;
    law33::GuardedBuf<float> g_u(u_n), g_v(u_n);
    law33::GuardedBuf<half> g_k((size_t)kh * d), g_s(s_n);
    auto hk_unit = make_k(1.0);
    g_k.upload(hk_unit);
    for (float a : {f_nan, -0.1f, 1.1f})
        unw_ok &= (es_gdn_unwrite_track_delta_f16(g_u.ptr(), g_k.cptr(), a, 0.5f, vh, kh, d, rank, nullptr) == (int)ES_ERR_INVALID_ARG);
    for (float b : {f_nan, -0.1f})
        unw_ok &= (es_gdn_unwrite_track_delta_f16(g_u.ptr(), g_k.cptr(), 0.5f, b, vh, kh, d, rank, nullptr) == (int)ES_ERR_INVALID_ARG);

    // Valid finite alpha == 0 zeroes finite U cleanly.
    std::vector<float> u0(u_n);
    fill_rand_f32(u0, rng, -0.5f, 0.5f);
    g_u.upload(u0);
    ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(g_u.ptr(), g_k.cptr(), 0.0f, 0.5f, vh, kh, d, rank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (float x : g_u.download()) unw_ok &= (x == 0.0f);

    // Negative: poisoned U (Inf/-Inf/NaN) must propagate NaN even when alpha == 0.0f (no masking).
    std::vector<float> u_poison(u_n);
    for (size_t i = 0; i < u_n; ++i)
        u_poison[i] = (i % 3 == 0) ? f_inf : ((i % 3 == 1) ? -f_inf : f_nan);
    g_u.upload(u_poison);
    ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(g_u.ptr(), g_k.cptr(), 0.0f, 0.5f, vh, kh, d, rank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (float x : g_u.download()) unw_ok &= std::isnan(x);

    // Negative: NaN in state with alpha = 0.5f must stay non-finite (never masked to 0).
    std::vector<float> u_state_nan = u0;
    u_state_nan[0] = f_nan;
    g_u.upload(u_state_nan);
    ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(g_u.ptr(), g_k.cptr(), 0.5f, 0.0f, vh, kh, d, rank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    unw_ok &= std::isnan(g_u.download()[0]);

    // Spectral contraction beta * ||k||^2 <= 2 against independent fp64 recurrence.
    const double norms[4] = {0.8, 1.0, 1.0, 1.5}, betas[4] = {1.5, 1.5, 2.0, 2.0};
    for (int ci = 0; ci < 4; ++ci) {
        auto hk = make_k(norms[ci]);
        g_k.upload(hk);
        g_u.upload(u0);
        std::vector<double> uref(u0.begin(), u0.end());
        double n0 = 0.0, n1 = 0.0;
        for (double x : uref) n0 += x * x;
        for (int st = 0; st < 16; ++st) {
            ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(g_u.ptr(), g_k.cptr(), 1.0f, (float)betas[ci], vh, kh, d, rank, nullptr));
            ref_unw(uref, hk, 1.0, betas[ci]);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = g_u.download();
        std::vector<float> rf(u_n);
        for (size_t i = 0; i < u_n; ++i) {
            rf[i] = (float)uref[i];
            n1 += (double)got[i] * got[i];
            unw_ok = unw_ok && std::isfinite(got[i]);
        }
        ErrStats e = compute_err_f32(got.data(), rf.data(), u_n);
        unw_mx = std::max(unw_mx, e.max_abs);
        unw_rl2 = std::max(unw_rl2, e.rel_l2);
        unw_ok = unw_ok && (e.rel_l2 <= 1e-5f && n1 <= n0 * 1.001);
    }

    // Negative: NaN/Inf in k anchor must propagate NaN to all rows of affected key-group heads.
    auto hk_nan = hk_unit;
    hk_nan[3] = f32_to_f16(f_nan);
    hk_nan[7] = f32_to_f16(f_inf);
    g_k.upload(hk_nan);
    g_u.upload(u0);
    ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(g_u.ptr(), g_k.cptr(), 0.5f, 1.5f, vh, kh, d, rank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_un = g_u.download();
    for (int h = 0; h < gf; ++h) {
        for (int i = 0; i < d * rank; ++i) {
            unw_ok &= std::isnan(got_un[(size_t)h * d * rank + i]);
        }
    }
    for (int h = gf; h < vh; ++h) {
        for (int i = 0; i < d * rank; ++i) {
            unw_ok &= std::isfinite(got_un[(size_t)h * d * rank + i]);
        }
    }

    // Negative: unwrite_apply must preserve FP16 overflow as +/-Inf and NaN as NaN (no clamp/zero mask).
    std::vector<half> hs(s_n, f32_to_f16(0.0f));
    std::vector<float> hu(u_n, 0.0f), hv(u_n, 0.0f);
    hs[0] = f32_to_f16(60000.0f);
    hu[0] = 200.0f;
    hv[0] = 100.0f;
    hs[1] = f32_to_f16(-60000.0f);
    hu[1] = -200.0f;
    hv[rank + 1] = 100.0f;
    hs[d + 2] = f32_to_f16(1.0f);
    hu[rank + 2] = f_nan;
    hv[2 * rank + 2] = 1.0f;
    g_s.upload(hs);
    g_u.upload(hu);
    g_v.upload(hv);
    ES_CHECK((es_status_t)es_gdn_unwrite_apply_f16(g_s.ptr(), g_u.cptr(), g_v.cptr(), vh, d, d, rank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto gs = g_s.download();
    const float g0 = f16_to_f32(gs[0]), g1 = f16_to_f32(gs[1]), g2 = f16_to_f32(gs[d + 2]);
    unw_ok = unw_ok && (std::isinf(g0) && g0 > 0.0f) && (std::isinf(g1) && g1 < 0.0f) && std::isnan(g2) &&
             g_u.verify_canaries("unw_u") && g_s.verify_canaries("unw_s");
    report_case("gdn_unwrite_fp64_contraction_and_nan_prop", unw_ok, unw_mx, unw_rl2, 0.0f, 0.0, 0.0, fails);

    // SuffixReplay: finite domain vs independent fp64 reference.
    bool sr_ok = true;
    std::vector<half> sr_k((size_t)8 * kh * d), sr_v((size_t)8 * vh * d);
    std::vector<float> sr_a((size_t)8 * vh), sr_b((size_t)8 * vh);
    for (int t = 0; t < 8; ++t) {
        auto hk = make_k((t & 1) ? 1.5 : 1.0);
        std::copy(hk.begin(), hk.end(), sr_k.begin() + (size_t)t * kh * d);
        std::fill_n(sr_a.begin() + (size_t)t * vh, vh, (t == 0) ? 0.0f : 0.95f);
        std::fill_n(sr_b.begin() + (size_t)t * vh, vh, (t & 1) ? 2.0f : 1.5f);
    }
    fill_rand_f16(sr_v, rng, -0.5f, 0.5f);
    law33::GuardedBuf<half> g_srk(sr_k.size()), g_srv(sr_v.size());
    law33::GuardedBuf<float> g_sra(sr_a.size()), g_srb(sr_b.size());
    g_srk.upload(sr_k);
    g_srv.upload(sr_v);
    g_sra.upload(sr_a);
    g_srb.upload(sr_b);
    g_s.poison_and_verify(7);
    ES_CHECK((es_status_t)es_gdn_suffix_replay_f16(nullptr, g_srk.cptr(), g_srv.cptr(), g_sra.cptr(), g_srb.cptr(), g_s.ptr(), 8, vh, kh, d, d, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto sr_ref = ref_sr(sr_k, sr_v, sr_a, sr_b, 8);
    ErrStats e_sr = compute_err_f16(g_s.download().data(), sr_ref.data(), s_n);
    sr_ok = (e_sr.rel_l2 <= 2e-3f) && g_s.verify_canaries("sr_fp64");

    // Negative: NaN in k, v (even with beta==0), alpha (NaN/-0.5/1.5), and beta (NaN/-0.5)
    // must propagate NaN (even across a subsequent alpha==0 anchor!).
    // Reset g_s to finite zero before each launch so a skipped write cannot false-pass on residual NaN.
    const std::vector<half> s_zero(s_n, f32_to_f16(0.0f));
    auto check_sr_nan_case = [&](std::vector<half> kk, std::vector<half> vv, std::vector<float> aa, std::vector<float> bb, int check_head, int check_col) {
        g_s.upload(s_zero);
        g_srk.upload(kk);
        g_srv.upload(vv);
        g_sra.upload(aa);
        g_srb.upload(bb);
        ES_CHECK((es_status_t)es_gdn_suffix_replay_f16(nullptr, g_srk.cptr(), g_srv.cptr(), g_sra.cptr(), g_srb.cptr(), g_s.ptr(), 8, vh, kh, d, d, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto out = g_s.download();
        return std::isnan(f16_to_f32(out[((size_t)check_head * d) * d + check_col]));
    };
    {
        auto kk = sr_k;
        kk[(size_t)4 * kh * d + 5] = f32_to_f16(f_nan);
        auto aa = sr_a;
        std::fill_n(aa.begin() + (size_t)7 * vh, vh, 0.0f);
        sr_ok &= check_sr_nan_case(kk, sr_v, aa, sr_b, 0, 0);
    }
    {
        auto vv = sr_v;
        vv[(size_t)3 * vh * d + 2 * d + 7] = f32_to_f16(f_nan);
        auto bb = sr_b;
        bb[(size_t)3 * vh + 2] = 0.0f;
        sr_ok &= check_sr_nan_case(sr_k, vv, sr_a, bb, 2, 7);
    }
    for (float bad_a : {f_nan, -0.5f, 1.5f}) {
        auto aa = sr_a;
        aa[(size_t)2 * vh + 1] = bad_a;
        sr_ok &= check_sr_nan_case(sr_k, sr_v, aa, sr_b, 1, 0);
    }
    for (float bad_b : {f_nan, -0.5f}) {
        auto bb = sr_b;
        bb[(size_t)2 * vh + 3] = bad_b;
        sr_ok &= check_sr_nan_case(sr_k, sr_v, sr_a, bb, 3, 0);
    }

    // Negative: FP16 overflow must emit +/-Inf, never clamped +/-65504.
    std::fill_n(sr_k.begin(), (size_t)kh * d, f32_to_f16(0.0f));
    for (int kg = 0; kg < kh; ++kg) {
        sr_k[(size_t)kg * d] = f32_to_f16(1.0f);
    }
    for (int h = 0; h < vh; ++h) {
        std::fill_n(sr_v.begin() + (size_t)h * d, d, f32_to_f16((h & 1) ? -65000.0f : 65000.0f));
    }
    std::fill_n(sr_a.begin(), vh, 1.0f);
    std::fill_n(sr_b.begin(), vh, 1.5f);
    g_srk.upload(sr_k);
    g_srv.upload(sr_v);
    g_sra.upload(sr_a);
    g_srb.upload(sr_b);
    g_s.poison_and_verify(8);
    ES_CHECK((es_status_t)es_gdn_suffix_replay_f16(nullptr, g_srk.cptr(), g_srv.cptr(), g_sra.cptr(), g_srb.cptr(), g_s.ptr(), 1, vh, kh, d, d, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ov_got = g_s.download();
    const float ov_p = f16_to_f32(ov_got[0]), ov_n = f16_to_f32(ov_got[(size_t)d * d]);
    sr_ok &= (std::isinf(ov_p) && ov_p > 0.0f) && (std::isinf(ov_n) && ov_n < 0.0f) && g_s.verify_canaries("sr_ov");
    report_case("gdn_suffix_replay_fp64_and_nan_inf_prop", sr_ok, e_sr.max_abs, e_sr.rel_l2, 0.0f, 0.0, 0.0, fails);
}
