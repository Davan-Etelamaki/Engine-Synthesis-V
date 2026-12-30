// Scope: Host FP32/FP64 sequential GDN reference oracles and S6/W257 edge-case proofs
// for es_gdn_deltalog_{step,flush_all}_{f16state,f32}.
// Extracted from tests/cuda/gdn/test_gdn_deltalog.cu to keep raw & effective statements <= 1500.
#pragma once

inline float silu_host(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_host(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void ref_gdn_step_seq(
    const std::vector<half>& qkv,
    const std::vector<half>& conv_w,
    const std::vector<half>& conv_b,
    std::vector<half>& conv_state,
    std::vector<float>& ssm_state,
    const std::vector<half>& a_proj,
    const std::vector<half>& b_proj,
    const std::vector<float>& A_log,
    const std::vector<float>& dt_bias,
    int32_t seqlen, int32_t k_heads, int32_t k_dim, int32_t v_heads, int32_t v_dim,
    int32_t gf,
    std::vector<float>& out_ref)
{
    constexpr int K = 4;
    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const float q_scale = 1.0f / std::sqrt((float)k_dim);
    out_ref.assign((size_t)seqlen * v_heads * v_dim, 0.0f);

    for (int t = 0; t < seqlen; ++t) {
        const half* row = qkv.data() + (size_t)t * width;
        std::vector<float> conv_act((size_t)width, 0.0f);
        for (int c = 0; c < width; ++c) {
            float win[K];
            for (int p = 0; p < K - 1; ++p) {
                win[p] = f16_to_f32(conv_state[(size_t)c * K + p + 1]);
            }
            win[K - 1] = f16_to_f32(row[c]);
            for (int p = 0; p < K; ++p) {
                conv_state[(size_t)c * K + p] = f32_to_f16(win[p]);
            }
            float acc = f16_to_f32(conv_b[c]);
            for (int p = 0; p < K; ++p) {
                acc += win[p] * f16_to_f32(conv_w[(size_t)c * K + p]);
            }
            conv_act[c] = silu_host(acc);
        }

        for (int h = 0; h < v_heads; ++h) {
            int kg = h / gf;
            float qn = 0.0f;
            float kn = 0.0f;
            std::vector<float> qv((size_t)k_dim);
            std::vector<float> kv((size_t)k_dim);
            for (int i = 0; i < k_dim; ++i) {
                qv[i] = conv_act[(size_t)kg * k_dim + i];
                kv[i] = conv_act[(size_t)(k_heads + kg) * k_dim + i];
                qn += qv[i] * qv[i];
                kn += kv[i] * kv[i];
            }
            float q_inv = (1.0f / std::sqrt(qn + 1e-6f)) * q_scale;
            float k_inv = 1.0f / std::sqrt(kn + 1e-6f);
            for (int i = 0; i < k_dim; ++i) {
                qv[i] *= q_inv;
                kv[i] *= k_inv;
            }

            float a_in = f16_to_f32(a_proj[(size_t)t * v_heads + h]);
            float b_in = f16_to_f32(b_proj[(size_t)t * v_heads + h]);
            float g = -std::exp(A_log[h]) * softplus_host(a_in + dt_bias[h]);
            float decay = std::exp(g);
            float beta = sigmoid_host(b_in);

            float* S = ssm_state.data() + (size_t)h * k_dim * v_dim;
            for (int j = 0; j < v_dim; ++j) {
                float vv = conv_act[(size_t)(2 * k_heads * k_dim) + (size_t)h * v_dim + j];
                float v_pred = 0.0f;
                for (int i = 0; i < k_dim; ++i) {
                    S[(size_t)i * v_dim + j] *= decay;
                    v_pred += S[(size_t)i * v_dim + j] * kv[i];
                }
                float delta = beta * (vv - v_pred);
                float o_val = 0.0f;
                for (int i = 0; i < k_dim; ++i) {
                    float s_new = S[(size_t)i * v_dim + j] + kv[i] * delta;
                    S[(size_t)i * v_dim + j] = s_new;
                    o_val += s_new * qv[i];
                }
                out_ref[((size_t)t * v_heads + h) * v_dim + j] = o_val;
            }
        }
    }
}

void ref_gdn_step_seq_fp64(
    const std::vector<half>& qkv, const std::vector<half>& conv_w, const std::vector<half>& conv_b,
    std::vector<half>& conv_state, std::vector<double>& ssm_state,
    const std::vector<half>& a_proj, const std::vector<half>& b_proj,
    const std::vector<float>& A_log, const std::vector<float>& dt_bias,
    int32_t seqlen, int32_t kh, int32_t dk, int32_t vh, int32_t dv, int32_t gf,
    std::vector<double>& out_ref)
{
    constexpr int K = 4;
    const int width = 2 * kh * dk + vh * dv;
    const double q_scale = 1.0 / std::sqrt((double)dk);
    out_ref.assign((size_t)seqlen * vh * dv, 0.0);
    for (int t = 0; t < seqlen; ++t) {
        const half* row = qkv.data() + (size_t)t * width;
        std::vector<double> conv_act((size_t)width, 0.0);
        for (int c = 0; c < width; ++c) {
            double win[K];
            for (int p = 0; p < K - 1; ++p) {
                win[p] = f16_to_f32(conv_state[(size_t)c * K + p + 1]);
            }
            win[K - 1] = f16_to_f32(row[c]);
            for (int p = 0; p < K; ++p) {
                conv_state[(size_t)c * K + p] = f32_to_f16((float)win[p]);
            }
            double acc = f16_to_f32(conv_b[c]);
            for (int p = 0; p < K; ++p) {
                acc += win[p] * f16_to_f32(conv_w[(size_t)c * K + p]);
            }
            conv_act[c] = acc / (1.0 + std::exp(-acc));
        }
        for (int h = 0; h < vh; ++h) {
            int kg = h / gf;
            double qn = 0.0;
            double kn = 0.0;
            std::vector<double> qv(dk);
            std::vector<double> kv(dk);
            for (int i = 0; i < dk; ++i) {
                qv[i] = conv_act[(size_t)kg * dk + i];
                kv[i] = conv_act[(size_t)(kh + kg) * dk + i];
                qn += qv[i] * qv[i];
                kn += kv[i] * kv[i];
            }
            double q_inv = (1.0 / std::sqrt(qn + 1e-6)) * q_scale;
            double k_inv = 1.0 / std::sqrt(kn + 1e-6);
            for (int i = 0; i < dk; ++i) {
                qv[i] *= q_inv;
                kv[i] *= k_inv;
            }
            double a_in = f16_to_f32(a_proj[(size_t)t * vh + h]);
            double b_in = f16_to_f32(b_proj[(size_t)t * vh + h]);
            double sp_in = a_in + (double)dt_bias[h];
            // Independent fp64 mathematical definition: g = -exp(A_log) * log(1 + exp(a_in + dt_bias)).
            double sp = (sp_in > 40.0) ? sp_in : std::log1p(std::exp(sp_in));
            double al = A_log[h];
            double g = -std::exp(al) * sp;
            double decay = std::exp(g);
            double beta = 1.0 / (1.0 + std::exp(-b_in));
            double* S = ssm_state.data() + (size_t)h * dk * dv;
            for (int j = 0; j < dv; ++j) {
                double vv = conv_act[(size_t)(2 * kh * dk) + (size_t)h * dv + j];
                double vp = 0.0;
                for (int i = 0; i < dk; ++i) {
                    S[(size_t)i * dv + j] *= decay;
                    vp += S[(size_t)i * dv + j] * kv[i];
                }
                double delta = beta * (vv - vp);
                double o_val = 0.0;
                for (int i = 0; i < dk; ++i) {
                    double sn = S[(size_t)i * dv + j] + kv[i] * delta;
                    S[(size_t)i * dv + j] = sn;
                    o_val += sn * qv[i];
                }
                out_ref[((size_t)t * vh + h) * dv + j] = o_val;
            }
        }
    }
}

void run_deltalog_s6_and_w257_tests(int& fails) {
    const int32_t kh = 16, vh = 48, d = 128, gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const size_t conv_n = (size_t)width * 4, ssm_n = (size_t)vh * d * d, out_n = (size_t)vh * d;
    const float f_inf = std::numeric_limits<float>::infinity();
    const float f_nan = std::numeric_limits<float>::quiet_NaN();
    Xorshift32 rng(0x56D1A1u);
    std::vector<half> h_qkv(width), h_cw(conv_n), h_cb(width), h_conv0(conv_n), h_ssm0_h(ssm_n), h_b(vh);
    fill_rand_f16(h_qkv, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cb, rng, -0.05f, 0.05f);
    fill_rand_f16(h_conv0, rng, -0.2f, 0.2f);
    fill_rand_f16(h_ssm0_h, rng, -0.1f, 0.1f);
    fill_rand_f16(h_b, rng, -0.4f, 0.4f);
    std::vector<float> h_ssm0_f(ssm_n);
    for (size_t i = 0; i < ssm_n; ++i) {
        h_ssm0_f[i] = f16_to_f32(h_ssm0_h[i]);
    }

    // S6a: Unclamped finite domain vs independent fp64 + overflow/NaN propagation (no masking to 0 or -104)
    bool s6a_ok = true;
    float s6a_mx = 0.0f;
    float s6a_rl2 = 0.0f;
    {
        const int32_t win = 4;
        std::vector<float> h_A(vh, 3.0f), h_dt(vh, 0.0f);
        std::vector<half> h_a(vh);
        for (int h = 0; h < vh; ++h) {
            if (h % 3 == 0) {
                h_A[h] = 5.0f;
                h_a[h] = f32_to_f16(-10.0f);
            } else if (h % 3 == 1) {
                h_A[h] = 3.0f;
                h_a[h] = f32_to_f16(10.0f);
            } else {
                h_A[h] = -2.0f;
                h_a[h] = f32_to_f16(0.5f);
            }
        }
        std::vector<half> ref_c = h_conv0;
        std::vector<double> ref_s(h_ssm0_f.begin(), h_ssm0_f.end()), ref_o;
        ref_gdn_step_seq_fp64(h_qkv, h_cw, h_cb, ref_c, ref_s, h_a, h_b, h_A, h_dt, 1, kh, d, vh, d, gf, ref_o);
        std::vector<float> ref_of(out_n), ref_sf(ssm_n);
        for (size_t i = 0; i < out_n; ++i) {
            ref_of[i] = (float)ref_o[i];
        }
        for (size_t i = 0; i < ssm_n; ++i) {
            ref_sf[i] = (float)ref_s[i];
        }
        law33::GuardedBuf<half> g_qkv(width), g_a(vh), g_b(vh), g_cw(conv_n), g_cb(width);
        law33::GuardedBuf<half> g_conv(conv_n), g_cring((size_t)win * conv_n), g_k((size_t)win * kh * d), g_out(out_n), g_s16(ssm_n);
        law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_d((size_t)win * vh * d), g_g((size_t)win * vh), g_s32(ssm_n);
        law33::GuardedBuf<int32_t> g_sl(1), g_ll(1);
        g_qkv.upload(h_qkv);
        g_a.upload(h_a);
        g_b.upload(h_b);
        g_cw.upload(h_cw);
        g_cb.upload(h_cb);
        g_A.upload(h_A);
        g_dt.upload(h_dt);
        g_sl.upload(std::vector<int32_t>{0});
        for (int m = 0; m < 2; ++m) {
            g_conv.upload(h_conv0);
            g_ll.upload(std::vector<int32_t>{0});
            g_out.poison_and_verify((uint8_t)(m + 1));
            if (m == 0) {
                g_s16.upload(h_ssm0_h);
                ES_CHECK(es_gdn_deltalog_step_f16state(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
                    g_conv.ptr(), g_s16.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
                g_ll.upload(std::vector<int32_t>{1});
                ES_CHECK(es_gdn_deltalog_flush_all_f16state(g_conv.ptr(), g_s16.ptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
            } else {
                g_s32.upload(h_ssm0_f);
                ES_CHECK(es_gdn_deltalog_step_f32(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
                    g_conv.ptr(), g_s32.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
                g_ll.upload(std::vector<int32_t>{1});
                ES_CHECK(es_gdn_deltalog_flush_all_f32(g_conv.ptr(), g_s32.ptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            auto go = g_out.download();
            auto gg = g_g.download();
            for (half x : go) {
                if (!std::isfinite(f16_to_f32(x))) s6a_ok = false;
            }
            for (int h = 0; h < vh; ++h) {
                double sp_in = f16_to_f32(h_a[h]) + (double)h_dt[h];
                double g_ref = -std::exp((double)h_A[h]) * ((sp_in > 40.0) ? sp_in : std::log1p(std::exp(sp_in)));
                if (!std::isfinite(gg[h]) || gg[h] >= 0.0f ||
                    std::fabs((double)gg[h] - g_ref) > 1e-2 * std::max(1e-4, std::fabs(g_ref))) {
                    s6a_ok = false;
                }
                if (h % 3 == 1 && gg[h] >= -150.0f) s6a_ok = false;
            }
            ErrStats eo = compute_err_f16(go.data(), ref_of.data(), out_n);
            ErrStats es = (m == 0) ? compute_err_f16(g_s16.download().data(), ref_sf.data(), ssm_n)
                                   : compute_err_f32(g_s32.download().data(), ref_sf.data(), ssm_n);
            s6a_mx = std::max(s6a_mx, std::max(eo.max_abs, es.max_abs));
            s6a_rl2 = std::max(s6a_rl2, std::max(eo.rel_l2, es.rel_l2));
            bool can_ok = g_out.verify_canaries("s6a_out") && ((m == 0) ? g_s16.verify_canaries("s6a_s16") : g_s32.verify_canaries("s6a_s32"));
            if (eo.rel_l2 > 1e-2f || es.rel_l2 > 1e-2f || !can_ok) s6a_ok = false;
        }
        auto h_bn = h_b;
        h_bn[0] = f32_to_f16(f_nan);
        for (int h = 0; h < vh; ++h) {
            if (h % 3 == 0) {
                h_A[h] = 90.0f;
                h_a[h] = f32_to_f16(-100.0f);
            } else if (h % 3 == 1) {
                h_A[h] = 90.0f;
                h_a[h] = f32_to_f16(100.0f);
            } else {
                h_A[h] = f_nan;
                h_a[h] = f32_to_f16(0.5f);
            }
        }
        g_A.upload(h_A);
        g_a.upload(h_a);
        g_b.upload(h_bn);
        g_conv.upload(h_conv0);
        g_s32.upload(h_ssm0_f);
        g_ll.upload(std::vector<int32_t>{0});
        g_out.poison_and_verify(11);
        ES_CHECK(es_gdn_deltalog_step_f32(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
            g_conv.ptr(), g_s32.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto gg_nf = g_g.download();
        auto go_nf = g_out.download();
        for (int h = 0; h < vh; ++h) {
            if (!std::isnan(gg_nf[h]) || !std::isnan(f16_to_f32(go_nf[(size_t)h * d]))) {
                s6a_ok = false;
            }
        }
        h_A.assign(vh, -2.0f);
        h_a.assign(vh, f32_to_f16(0.5f));
        g_A.upload(h_A);
        g_a.upload(h_a);
        g_conv.upload(h_conv0);
        g_s32.upload(h_ssm0_f);
        g_ll.upload(std::vector<int32_t>{0});
        g_out.poison_and_verify(12);
        ES_CHECK(es_gdn_deltalog_step_f32(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
            g_conv.ptr(), g_s32.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto go_bn = g_out.download();
        for (int j = 0; j < d; ++j) {
            if (!std::isnan(f16_to_f32(go_bn[j]))) s6a_ok = false;
        }
        s6a_ok = s6a_ok && g_out.verify_canaries("s6a_nf_out") && g_s32.verify_canaries("s6a_nf_s32");
    }
    report_case("deltalog_s6a_unclamped_fp64_and_nan_prop", s6a_ok, s6a_mx, s6a_rl2, 0.0f, 0.0, 0.0, fails);

    // S6b: finite g_end > g_j returns true exp(g_end - g_j) (not 1.0), -Inf decays to 0.0, NaN propagates
    bool s6b_ok = true;
    float s6b_mx = 0.0f;
    {
        const int32_t win = 4;
        std::vector<half> hk((size_t)win * kh * d, f32_to_f16(0.0f));
        for (int t = 0; t < 2; ++t) {
            for (int kg = 0; kg < kh; ++kg) {
                hk[((size_t)t * kh + kg) * d] = f32_to_f16(1.0f);
            }
        }
        std::vector<float> hd((size_t)win * vh * d, 0.5f), hg((size_t)win * vh, 0.0f);
        for (int h = 0; h < vh; ++h) {
            hg[h] = -2.0f;
            hg[vh + h] = -0.5f;
        }
        const double exp_s_gt = 0.5 * (std::exp(-0.5 - (-2.0)) + std::exp(0.0));
        std::vector<half> qkv2((size_t)2 * width, f32_to_f16(0.0f));
        std::vector<half> a2((size_t)2 * vh, f32_to_f16(-100.0f)), b2((size_t)2 * vh, f32_to_f16(0.0f));
        law33::GuardedBuf<half> g_qkv(qkv2.size()), g_a(a2.size()), g_b(b2.size()), g_cw(conv_n), g_cb(width);
        law33::GuardedBuf<half> g_conv(conv_n), g_cring((size_t)win * conv_n), g_k(hk.size()), g_out(out_n), g_out2((size_t)2 * out_n), g_s16(ssm_n);
        law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_d(hd.size()), g_g(hg.size()), g_s32(ssm_n);
        law33::GuardedBuf<int32_t> g_sl(1), g_ll(1);
        g_qkv.upload(qkv2);
        g_a.upload(a2);
        g_b.upload(b2);
        g_cw.upload(h_cw);
        g_cb.upload(h_cb);
        g_A.upload(std::vector<float>(vh, 0.0f));
        g_dt.upload(std::vector<float>(vh, 0.0f));
        g_conv.upload(h_conv0);
        g_s32.upload(std::vector<float>(ssm_n, 0.0f));
        g_sl.upload(std::vector<int32_t>{0});
        g_ll.upload(std::vector<int32_t>{0});
        ES_CHECK(es_gdn_deltalog_step_f32(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
            g_conv.ptr(), g_s32.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out2.ptr(), 1, 2, kh, vh, d, d, 1, win, 0, nullptr));
        g_k.upload(hk);
        g_d.upload(hd);
        g_g.upload(hg);
        g_s16.upload(std::vector<half>(ssm_n, f32_to_f16(0.0f)));
        g_ll.upload(std::vector<int32_t>{2});
        g_out.poison_and_verify(9);
        ES_CHECK(es_gdn_deltalog_step_f16state(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
            g_conv.ptr(), g_s16.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
        ES_CHECK(es_gdn_deltalog_flush_all_f32(nullptr, g_s32.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (half x : g_out.download()) {
            if (!std::isfinite(f16_to_f32(x))) s6b_ok = false;
        }
        auto s_gt = g_s32.download();
        for (int h = 0; h < vh; ++h) {
            for (int j = 0; j < d; ++j) {
                float val = s_gt[((size_t)h * d) * d + j];
                float err = (float)std::fabs((double)val - exp_s_gt);
                s6b_mx = std::max(s6b_mx, err);
                if (!std::isfinite(val) || err > 1e-4f) s6b_ok = false;
            }
        }
        std::fill(hg.begin(), hg.end(), -f_inf);
        g_g.upload(hg);
        g_s32.upload(std::vector<float>(ssm_n, 0.25f));
        g_ll.upload(std::vector<int32_t>{2});
        ES_CHECK(es_gdn_deltalog_flush_all_f32(nullptr, g_s32.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (float x : g_s32.download()) {
            if (x != 0.0f) {
                s6b_ok = false;
                break;
            }
        }
        std::fill(hg.begin(), hg.end(), f_nan);
        g_g.upload(hg);
        g_s32.upload(std::vector<float>(ssm_n, 0.25f));
        g_ll.upload(std::vector<int32_t>{2});
        ES_CHECK(es_gdn_deltalog_flush_all_f32(nullptr, g_s32.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (float x : g_s32.download()) {
            if (!std::isnan(x)) {
                s6b_ok = false;
                break;
            }
        }
        s6b_ok = s6b_ok && g_s32.verify_canaries("s6b_ssm") && g_out.verify_canaries("s6b_out") && g_out2.verify_canaries("s6b_out2");
    }
    report_case("deltalog_s6b_g_end_gt_gj_ninf_and_nan", s6b_ok, s6b_mx, 0.0f, 0.0f, 0.0, 0.0, fails);

    // S6c: OOB target_slot (-1 and max_slots) rejected cleanly without touching state or d_log_len
    bool s6c_ok = true;
    {
        const int32_t max_slots = 2, win = 4;
        law33::GuardedBuf<half> g_s16((size_t)max_slots * ssm_n), g_k((size_t)max_slots * win * kh * d);
        law33::GuardedBuf<float> g_s32((size_t)max_slots * ssm_n), g_d((size_t)max_slots * win * vh * d), g_g((size_t)max_slots * win * vh);
        law33::GuardedBuf<int32_t> g_ll(max_slots);
        g_s16.poison_and_verify(3);
        g_s32.poison_and_verify(4);
        g_ll.upload(std::vector<int32_t>{1, 2});
        const int32_t bad_slots[2] = {-1, max_slots};
        for (int32_t bs : bad_slots) {
            if (es_gdn_deltalog_flush_all_f16state(nullptr, g_s16.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), bs, max_slots, 1, kh, vh, d, d, win, nullptr) != ES_ERR_INVALID_ARG) s6c_ok = false;
            if (es_gdn_deltalog_flush_all_f32(nullptr, g_s32.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), bs, max_slots, 1, kh, vh, d, d, win, nullptr) != ES_ERR_INVALID_ARG) s6c_ok = false;
        }
        auto ll_after = g_ll.download();
        s6c_ok = s6c_ok && (ll_after[0] == 1 && ll_after[1] == 2) && g_s16.verify_poison_intact(3) && g_s32.verify_poison_intact(4) && g_ll.verify_canaries("s6c_ll");
    }
    report_case("deltalog_s6c_oob_target_slot_guard", s6c_ok, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    // S6d: W = 256 (chain_parent path) vs W = 257 (linear fallback past DL_CHAIN_MAX_W)
    bool s6d_ok = true;
    float s6d_mx = 0.0f;
    float s6d_rl2 = 0.0f;
    {
        const int32_t total = 257;
        std::vector<half> h_qkv_all((size_t)total * width), h_a_all((size_t)total * vh), h_b_all((size_t)total * vh);
        std::vector<float> h_A(vh), h_dt(vh);
        fill_rand_f16(h_qkv_all, rng, -0.25f, 0.25f);
        fill_rand_f16(h_a_all, rng, -0.4f, 0.4f);
        fill_rand_f16(h_b_all, rng, -0.4f, 0.4f);
        fill_rand_f32(h_A, rng, -2.0f, -0.8f);
        fill_rand_f32(h_dt, rng, -0.3f, 0.3f);
        std::vector<half> ref_c256 = h_conv0;
        std::vector<double> ref_s256(h_ssm0_f.begin(), h_ssm0_f.end()), ref_o256;
        ref_gdn_step_seq_fp64(h_qkv_all, h_cw, h_cb, ref_c256, ref_s256, h_a_all, h_b_all, h_A, h_dt, 256, kh, d, vh, d, gf, ref_o256);
        std::vector<half> ref_c257 = h_conv0;
        std::vector<double> ref_s257(h_ssm0_f.begin(), h_ssm0_f.end()), ref_o257;
        ref_gdn_step_seq_fp64(h_qkv_all, h_cw, h_cb, ref_c257, ref_s257, h_a_all, h_b_all, h_A, h_dt, 257, kh, d, vh, d, gf, ref_o257);

        const int32_t ws_cases[2] = {256, 257};
        for (int wi = 0; wi < 2; ++wi) {
            const int32_t W = ws_cases[wi];
            law33::GuardedBuf<half> g_qkv(h_qkv_all.size()), g_a(h_a_all.size()), g_b(h_b_all.size());
            law33::GuardedBuf<half> g_cw(conv_n), g_cb(width), g_conv(conv_n), g_s16(ssm_n);
            law33::GuardedBuf<half> g_cring((size_t)W * conv_n), g_k((size_t)W * kh * d), g_out((size_t)W * out_n);
            law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_d((size_t)W * vh * d), g_g((size_t)W * vh);
            law33::GuardedBuf<int32_t> g_sl(1), g_ll(1);
            g_qkv.upload(h_qkv_all);
            g_a.upload(h_a_all);
            g_b.upload(h_b_all);
            g_cw.upload(h_cw);
            g_cb.upload(h_cb);
            g_A.upload(h_A);
            g_dt.upload(h_dt);
            g_conv.upload(h_conv0);
            g_s16.upload(h_ssm0_h);
            g_sl.upload(std::vector<int32_t>{0});
            g_out.poison_and_verify((uint8_t)(5 + wi));
            for (int base = 0; base < W; base += 16) {
                int sl = std::min(16, W - base);
                g_ll.upload(std::vector<int32_t>{base});
                ES_CHECK(es_gdn_deltalog_step_f16state(
                    g_qkv.cptr() + (size_t)base * width, g_a.cptr() + (size_t)base * vh, g_b.cptr() + (size_t)base * vh,
                    g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(), g_conv.ptr(), g_s16.cptr(), g_cring.ptr(),
                    g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr() + (size_t)base * out_n,
                    1, sl, kh, vh, d, d, 1, W, 0, nullptr));
            }
            g_ll.upload(std::vector<int32_t>{W});
            ES_CHECK(es_gdn_deltalog_flush_all_f16state(
                g_conv.ptr(), g_s16.ptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, W, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto& rs = (W == 256) ? ref_s256 : ref_s257;
            std::vector<float> rsf(ssm_n);
            for (size_t i = 0; i < ssm_n; ++i) {
                rsf[i] = (float)rs[i];
            }
            ErrStats es = compute_err_f16(g_s16.download().data(), rsf.data(), ssm_n);
            s6d_mx = std::max(s6d_mx, es.max_abs);
            s6d_rl2 = std::max(s6d_rl2, es.rel_l2);
            if (es.rel_l2 > 2.0e-2f || !g_s16.verify_canaries("s6d_ssm") || !g_out.verify_canaries("s6d_out")) {
                s6d_ok = false;
            }
        }
    }
    report_case("deltalog_s6d_w256_vs_w257_fp64", s6d_ok, s6d_mx, s6d_rl2, 0.0f, 0.0, 0.0, fails);
}
