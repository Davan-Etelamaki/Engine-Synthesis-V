// Domain Proof Suite: NemoChonk Gated Delta Product (GDP) — nc_gdp_dsa.cu
//
// Mathematical spec (N_HH = 3, causal depthwise conv1d k = 4):
//   q_hat = L2norm(SiLU(conv1d_k4(q))) * (1 / sqrt(d_k))
//   k_j   = L2norm(SiLU(conv1d_k4(k_j))),   j in {0, 1, 2}
//   v_j   = SiLU(conv1d_k4(v_j)),           j in {0, 1, 2}
//   beta_j = sigmoid(w_beta_j)
//   decay = exp(-exp(A_log) * softplus(w_decay + dt_bias))
//   S <- decay * S;  for j = 0..2: S <- S + beta_j * (v_j - S k_j) k_j^T
//   o = RMSNorm(S q_hat * SiLU(wo_gate), eps = 1e-5) * o_norm
//   Covers: es_nc_gdp_step_f16 (generic, decode, WY prefill), es_nc_gdp_step_batched_f16,
//   and es_nc_gdp_step_verify_dpos_f16 (per-token checkpointing at ckpt_idx = sid * 8 + t).
//
// Analytical error-bound derivation:
//   - Inputs and conv states are stored in FP16 (eps_f16 = 2^-11 = 4.88e-4).
//   - State S is FP32, intermediate norms use rsqrtf(sum + 1e-6).
//   - Over T = 1..4 steps with o_norm in [0.5, 1.5], error amplification after
//     RMSNorm stays < 10x eps_f16, yielding max_abs <= 1.5e-2 and rel_l2 <= 5e-3
//     (single-step decode/batched: <= 1e-2 / 4e-3).
//   - Over WY prefill (seq=1024, chunk=16, FP16 W/U/M intermediates): max_abs <= 5e-2, rel_l2 <= 1.5e-2.
//
// Adversarial invariants:
//   - 2-byte-misaligned pointers force nc_gdp_step_generic_f16_kernel (Bug #1/#16).
//   - Sabotage control drops k_j for index >= 256 to prove full N_HH = 3 coverage.
//   - Extreme negative decay (A_log = dt_bias = 40 -> g_tok = -Inf) tests WY stage2/3
//     nc_safe_exp_diff((-Inf) - (-Inf)) = 0.0f with zero non-finite outputs (Bug #21).
//   - batched_f16 skips sid = -1 without touching poison/state and isolates per-slot state.
//   - verify_dpos_f16 rejects stride = 9 (ES_ERR_INVALID_ARG), skips sid = -1, matches FP64 on
//     outputs and every checkpoint t = 0..stride-1, and skips redundant final g_state store when
//     verify_ssm_ptrs[sid * 8 + stride - 1] is non-null (writing g_state when null).
//   - es_nc_gdp_{commit_verify,zero,copy}_slot: bit-exact across n_gdp=32 (CONV_S=3), unaligned
//     tail/misaligned fallbacks, negative pointer sabotage control, invalid-arg guards, 3x graph replay.
//
// Roofline formula (device-probed memory bandwidth roof):
//   min_bytes = state_rw + conv_state_rw + conv_w_r + io_rw (+ checkpoint_w for verify_dpos).

#include "nc_proof_common.cuh"

namespace {

using namespace nc_proof;

static std::vector<double> ref_gdp_step(
    const std::vector<half>& q_in,
    const std::vector<half>& k_in,
    const std::vector<half>& v_in,
    const std::vector<half>& w_beta,
    const std::vector<half>& w_decay,
    const std::vector<half>& wo_gate,
    const std::vector<half>& cw_q,
    const std::vector<half>& cw_k,
    const std::vector<half>& cw_v,
    const std::vector<float>& a_log,
    const std::vector<float>& dt_bias,
    const std::vector<half>& o_norm,
    std::vector<half> cs_q,
    std::vector<half> cs_k,
    std::vector<half> cs_v,
    std::vector<double> ssm,
    int32_t batch_size,
    int32_t seq_len,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    bool sabotage_drop_ge_256 = false) {
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    std::vector<double> out(static_cast<size_t>(batch_size) * seq_len * h_v * d_v, 0.0);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(d_k));

    auto conv_step = [](half* st, const half* w, half x_h) -> double {
        const double s0 = h_to_d(st[0]);
        const double s1 = h_to_d(st[1]);
        const double s2 = h_to_d(st[2]);
        const double x = h_to_d(x_h);
        const double y = s0 * h_to_d(w[0]) + s1 * h_to_d(w[1]) + s2 * h_to_d(w[2]) + x * h_to_d(w[3]);
        st[0] = f32_to_h(static_cast<float>(s1));
        st[1] = f32_to_h(static_cast<float>(s2));
        st[2] = x_h;
        return d_silu(y);
    };

    auto do_bh = [&](int32_t bh_i) {
        const int32_t b = bh_i / h_v;
        const int32_t h = bh_i % h_v;
        const int64_t bh = static_cast<int64_t>(b) * h_v + h;
        half* cq = cs_q.data() + bh * d_k * CONV_S;
        half* ck = cs_k.data() + bh * N_HH * d_k * CONV_S;
        half* cv = cs_v.data() + bh * N_HH * d_v * CONV_S;
        double* g_state = ssm.data() + bh * d_v * d_k;
        const half* wq = cw_q.data() + static_cast<int64_t>(h) * d_k * CONV_K;
        const half* wk = cw_k.data() + static_cast<int64_t>(h) * N_HH * d_k * CONV_K;
        const half* wv = cw_v.data() + static_cast<int64_t>(h) * N_HH * d_v * CONV_K;
        const half* on = o_norm.data() + static_cast<int64_t>(h) * d_v;
        const double a_exp = std::exp(static_cast<double>(a_log[h]));
        const double dt_b = static_cast<double>(dt_bias[h]);

        std::vector<double> q(d_k), k(N_HH * d_k, 0.0), v(N_HH * d_v, 0.0), o(d_v, 0.0);
        for (int32_t t = 0; t < seq_len; ++t) {
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + t) * h_v + h;
            for (int32_t i = 0; i < d_k; ++i) {
                q[i] = conv_step(cq + i * CONV_S, wq + i * CONV_K, q_in[bth * d_k + i]);
            }
            for (int32_t i = 0; i < N_HH * d_k; ++i) {
                if (sabotage_drop_ge_256 && i >= 256) {
                    k[i] = 0.0;
                } else {
                    k[i] = conv_step(ck + i * CONV_S, wk + i * CONV_K, k_in[bth * N_HH * d_k + i]);
                }
            }
            for (int32_t i = 0; i < N_HH * d_v; ++i) {
                v[i] = conv_step(cv + i * CONV_S, wv + i * CONV_K, v_in[bth * N_HH * d_v + i]);
            }
            double sq = 0.0;
            for (int32_t d = 0; d < d_k; ++d) sq += q[d] * q[d];
            const double inv_q = (1.0 / std::sqrt(sq + 1e-6)) * q_scale;
            for (int32_t d = 0; d < d_k; ++d) q[d] *= inv_q;
            for (int32_t j = 0; j < N_HH; ++j) {
                double sk = 0.0;
                for (int32_t d = 0; d < d_k; ++d) sk += k[j * d_k + d] * k[j * d_k + d];
                const double inv_k = 1.0 / std::sqrt(sk + 1e-6);
                for (int32_t d = 0; d < d_k; ++d) k[j * d_k + d] *= inv_k;
            }
            const double beta[N_HH] = {
                d_sigmoid(h_to_d(w_beta[bth * N_HH + 0])),
                d_sigmoid(h_to_d(w_beta[bth * N_HH + 1])),
                d_sigmoid(h_to_d(w_beta[bth * N_HH + 2])),
            };
            const double decay = std::exp(-a_exp * d_softplus(h_to_d(w_decay[bth]) + dt_b));
            for (int32_t r = 0; r < d_v; ++r) {
                double* row = g_state + r * d_k;
                for (int32_t d = 0; d < d_k; ++d) row[d] *= decay;
                for (int32_t j = 0; j < N_HH; ++j) {
                    double sk = 0.0;
                    for (int32_t d = 0; d < d_k; ++d) sk += row[d] * k[j * d_k + d];
                    const double dj = beta[j] * (v[j * d_v + r] - sk);
                    for (int32_t d = 0; d < d_k; ++d) row[d] += dj * k[j * d_k + d];
                }
                double ov = 0.0;
                for (int32_t d = 0; d < d_k; ++d) ov += row[d] * q[d];
                o[r] = ov * d_silu(h_to_d(wo_gate[bth * d_v + r]));
            }
            double sum_sq = 0.0;
            for (int32_t d = 0; d < d_v; ++d) sum_sq += o[d] * o[d];
            const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(d_v) + 1e-5);
            for (int32_t d = 0; d < d_v; ++d) {
                out[bth * d_v + d] = o[d] * inv_rms * h_to_d(on[d]);
            }
        }
    };
    const int32_t total_bh = batch_size * h_v;
    if (g_quick_mode && total_bh >= 4 && seq_len >= 16) {
        parallel_for(total_bh, do_bh, 8);
    } else {
        for (int32_t bh_i = 0; bh_i < total_bh; ++bh_i) do_bh(bh_i);
    }
    return out;
}

static void test_gdp_generic_and_wy_safe_exp() {
    Rng rng(1001);
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    const int32_t batch = 1;
    const int32_t seq_len = 3;
    const int32_t h_v = 4;
    const int32_t d_k = 128;
    const int32_t d_v = 64;

    const size_t n_q = static_cast<size_t>(batch) * seq_len * h_v * d_k;
    const size_t n_k = static_cast<size_t>(batch) * seq_len * h_v * N_HH * d_k;
    const size_t n_v = static_cast<size_t>(batch) * seq_len * h_v * N_HH * d_v;
    const size_t n_b = static_cast<size_t>(batch) * seq_len * h_v * N_HH;
    const size_t n_d = static_cast<size_t>(batch) * seq_len * h_v;
    const size_t n_o = static_cast<size_t>(batch) * seq_len * h_v * d_v;

    std::vector<half> q_in(n_q), k_in(n_k), v_in(n_v), wb(n_b), wd(n_d), wg(n_o);
    std::vector<half> cw_q(h_v * d_k * CONV_K), cw_k(h_v * N_HH * d_k * CONV_K), cw_v(h_v * N_HH * d_v * CONV_K);
    std::vector<half> o_norm(h_v * d_v);
    std::vector<float> a_log(h_v), dt_bias(h_v);
    std::vector<half> cs_q(batch * h_v * d_k * CONV_S), cs_k(batch * h_v * N_HH * d_k * CONV_S),
        cs_v(batch * h_v * N_HH * d_v * CONV_S);
    std::vector<float> ssm_f32(batch * h_v * d_v * d_k);
    std::vector<double> ssm_f64(ssm_f32.size());

    for (auto& x : q_in) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : k_in) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : v_in) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : wb) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : wd) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : wg) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : cw_q) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cw_k) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cw_v) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : o_norm) x = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& x : a_log) x = rng.uniform(-1.5f, 0.5f);
    for (auto& x : dt_bias) x = rng.uniform(-0.5f, 0.5f);
    for (auto& x : cs_q) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cs_k) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cs_v) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (size_t i = 0; i < ssm_f32.size(); ++i) {
        ssm_f32[i] = rng.uniform(-0.2f, 0.2f);
        ssm_f64[i] = static_cast<double>(ssm_f32[i]);
    }

    auto ref = ref_gdp_step(q_in, k_in, v_in, wb, wd, wg, cw_q, cw_k, cw_v, a_log, dt_bias, o_norm,
                            cs_q, cs_k, cs_v, ssm_f64, batch, seq_len, h_v, d_k, d_v, false);
    auto ref_sab = ref_gdp_step(q_in, k_in, v_in, wb, wd, wg, cw_q, cw_k, cw_v, a_log, dt_bias, o_norm,
                                cs_q, cs_k, cs_v, ssm_f64, batch, seq_len, h_v, d_k, d_v, true);

    GuardedBuf<half> gb_q(n_q, 2), gb_k(n_k), gb_v(n_v), gb_wb(n_b), gb_wd(n_d), gb_wg(n_o);
    GuardedBuf<half> gb_cwq(cw_q.size()), gb_cwk(cw_k.size()), gb_cwv(cw_v.size()), gb_on(o_norm.size());
    GuardedBuf<float> gb_al(a_log.size()), gb_dtb(dt_bias.size());
    GuardedBuf<half> gb_csq(cs_q.size()), gb_csk(cs_k.size()), gb_csv(cs_v.size());
    GuardedBuf<float> gb_ssm(ssm_f32.size());
    GuardedBuf<half> gb_out(n_o);

    gb_q.upload(q_in); gb_k.upload(k_in); gb_v.upload(v_in);
    gb_wb.upload(wb); gb_wd.upload(wd); gb_wg.upload(wg);
    gb_cwq.upload(cw_q); gb_cwk.upload(cw_k); gb_cwv.upload(cw_v); gb_on.upload(o_norm);
    gb_al.upload(a_log); gb_dtb.upload(dt_bias);
    gb_csq.upload(cs_q); gb_csk.upload(cs_k); gb_csv.upload(cs_v);
    gb_ssm.upload(ssm_f32);
    gb_out.poison_and_verify();

    ES_CHECK(es_nc_gdp_step_f16(
        gb_q.cptr(), gb_k.cptr(), gb_v.cptr(), gb_wb.cptr(), gb_wd.cptr(), gb_wg.cptr(),
        gb_cwq.cptr(), gb_cwk.cptr(), gb_cwv.cptr(), gb_al.cptr(), gb_dtb.cptr(), gb_on.cptr(),
        gb_csq.ptr(), gb_csk.ptr(), gb_csv.ptr(), gb_ssm.ptr(), gb_out.ptr(),
        batch, seq_len, h_v, d_k, d_v, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = gb_out.download();
    bool c_ok = gb_q.verify_canaries("gdp_generic_q") && gb_out.verify_canaries("gdp_generic_out");
    Err e = compare_f16_vs_f64(got, ref);
    Err esab = compare_f16_vs_f64(got, ref_sab);
    bool ok = c_ok && !e.has_nan_inf && e.max_abs <= 1.5e-2 && e.rel_l2 <= 5e-3 && esab.rel_l2 > 0.05;
    char extra[128];
    std::snprintf(extra, sizeof(extra), "[N_HH=3, 2B-misaligned, sab_drop_ge256_rel_l2=%.4g]", esab.rel_l2);
    report("bug1_16_gdp_step_generic_misaligned", ok, e, 1.5e-2, 5e-3, extra);

    // WY stage2/stage3: seq_len=64, extreme negative decay driving g_tok -> -Inf => (-Inf) - (-Inf)
    {
        const int32_t wy_seq = 64;
        const int32_t wy_hv = 2;
        const size_t wnq = static_cast<size_t>(wy_seq) * wy_hv * d_k;
        const size_t wnk = static_cast<size_t>(wy_seq) * wy_hv * N_HH * d_k;
        const size_t wnv = static_cast<size_t>(wy_seq) * wy_hv * N_HH * d_v;
        const size_t wnb = static_cast<size_t>(wy_seq) * wy_hv * N_HH;
        const size_t wnd = static_cast<size_t>(wy_seq) * wy_hv;
        const size_t wno = static_cast<size_t>(wy_seq) * wy_hv * d_v;

        std::vector<half> wq(wnq), wk(wnk), wv(wnv), wwb(wnb), wwd(wnd), wwg(wno);
        std::vector<half> wcwq(wy_hv * d_k * CONV_K), wcwk(wy_hv * N_HH * d_k * CONV_K),
            wcwv(wy_hv * N_HH * d_v * CONV_K), won(wy_hv * d_v);
        std::vector<float> wal(wy_hv, 40.0f), wdtb(wy_hv, 40.0f);
        std::vector<half> wcsq(wy_hv * d_k * CONV_S, f32_to_h(0.1f));
        std::vector<half> wcsk(wy_hv * N_HH * d_k * CONV_S, f32_to_h(0.1f));
        std::vector<half> wcsv(wy_hv * N_HH * d_v * CONV_S, f32_to_h(0.1f));
        std::vector<float> wssm(wy_hv * d_v * d_k, 0.0f);

        for (auto& x : wq) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& x : wk) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& x : wv) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& x : wwb) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& x : wwd) x = f32_to_h(5.0f);
        for (auto& x : wwg) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& x : wcwq) x = f32_to_h(rng.uniform(-0.2f, 0.2f));
        for (auto& x : wcwk) x = f32_to_h(rng.uniform(-0.2f, 0.2f));
        for (auto& x : wcwv) x = f32_to_h(rng.uniform(-0.2f, 0.2f));
        for (auto& x : won) x = f32_to_h(1.0f);

        GuardedBuf<half> gq(wnq), gk(wnk), gv(wnv), gwb(wnb), gwd(wnd), gwg(wno);
        GuardedBuf<half> gcwq(wcwq.size()), gcwk(wcwk.size()), gcwv(wcwv.size()), gon(won.size());
        GuardedBuf<float> gal(wal.size()), gdtb(wdtb.size());
        GuardedBuf<half> gcsq(wcsq.size()), gcsk(wcsk.size()), gcsv(wcsv.size());
        GuardedBuf<float> gssm(wssm.size());
        GuardedBuf<half> gout(wno);

        gq.upload(wq); gk.upload(wk); gv.upload(wv);
        gwb.upload(wwb); gwd.upload(wwd); gwg.upload(wwg);
        gcwq.upload(wcwq); gcwk.upload(wcwk); gcwv.upload(wcwv); gon.upload(won);
        gal.upload(wal); gdtb.upload(wdtb);
        gcsq.upload(wcsq); gcsk.upload(wcsk); gcsv.upload(wcsv);
        gssm.upload(wssm);
        gout.poison_and_verify();

        ES_CHECK(es_nc_gdp_step_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
            gcsq.ptr(), gcsk.ptr(), gcsv.ptr(), gssm.ptr(), gout.ptr(),
            1, wy_seq, wy_hv, d_k, d_v, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto wgot = gout.download();
        auto wssm_got = gssm.download();
        int nan_cnt = 0;
        for (auto h : wgot) {
            if (!std::isfinite(__half2float(h))) ++nan_cnt;
        }
        for (float f : wssm_got) {
            if (!std::isfinite(f)) ++nan_cnt;
        }
        bool wc_ok = gout.verify_canaries("gdp_wy_inf") && gssm.verify_canaries("gdp_wy_ssm");
        Err we;
        we.max_abs = static_cast<double>(nan_cnt);
        we.has_nan_inf = (nan_cnt > 0);
        char wextra[96];
        std::snprintf(wextra, sizeof(wextra), "[wy_seq=64, non_finite=%d]", nan_cnt);
        report("bug21_gdp_wy_safe_exp_diff_neg_inf", wc_ok && nan_cnt == 0, we, 0.0, 0.0, wextra);
    }
}

static void test_gdp_decode_16h_roofline() {
    Rng rng(1016);
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    const int32_t batch = 1;
    const int32_t seq_len = 1;
    const int32_t h_v = 16;
    const int32_t d_k = 128;
    const int32_t d_v = 64;

    const size_t n_q = static_cast<size_t>(h_v) * d_k;
    const size_t n_k = static_cast<size_t>(h_v) * N_HH * d_k;
    const size_t n_v = static_cast<size_t>(h_v) * N_HH * d_v;
    const size_t n_b = static_cast<size_t>(h_v) * N_HH;
    const size_t n_d = static_cast<size_t>(h_v);
    const size_t n_o = static_cast<size_t>(h_v) * d_v;

    std::vector<half> q_in(n_q), k_in(n_k), v_in(n_v), wb(n_b), wd(n_d), wg(n_o);
    std::vector<half> cw_q(h_v * d_k * CONV_K), cw_k(h_v * N_HH * d_k * CONV_K), cw_v(h_v * N_HH * d_v * CONV_K);
    std::vector<half> o_norm(h_v * d_v);
    std::vector<float> a_log(h_v), dt_bias(h_v);
    std::vector<half> cs_q(h_v * d_k * CONV_S), cs_k(h_v * N_HH * d_k * CONV_S), cs_v(h_v * N_HH * d_v * CONV_S);
    std::vector<float> ssm_f32(h_v * d_v * d_k);
    std::vector<double> ssm_f64(ssm_f32.size());

    for (auto& x : q_in) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : k_in) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : v_in) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : wb) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : wd) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : wg) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : cw_q) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cw_k) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cw_v) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : o_norm) x = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& x : a_log) x = rng.uniform(-1.5f, 0.5f);
    for (auto& x : dt_bias) x = rng.uniform(-0.5f, 0.5f);
    for (auto& x : cs_q) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cs_k) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : cs_v) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (size_t i = 0; i < ssm_f32.size(); ++i) {
        ssm_f32[i] = rng.uniform(-0.2f, 0.2f);
        ssm_f64[i] = static_cast<double>(ssm_f32[i]);
    }

    auto ref = ref_gdp_step(q_in, k_in, v_in, wb, wd, wg, cw_q, cw_k, cw_v, a_log, dt_bias, o_norm,
                            cs_q, cs_k, cs_v, ssm_f64, batch, seq_len, h_v, d_k, d_v, false);

    GuardedBuf<half> gb_q(n_q), gb_k(n_k), gb_v(n_v), gb_wb(n_b), gb_wd(n_d), gb_wg(n_o);
    GuardedBuf<half> gb_cwq(cw_q.size()), gb_cwk(cw_k.size()), gb_cwv(cw_v.size()), gb_on(o_norm.size());
    GuardedBuf<float> gb_al(a_log.size()), gb_dtb(dt_bias.size());
    GuardedBuf<half> gb_csq(cs_q.size()), gb_csk(cs_k.size()), gb_csv(cs_v.size());
    GuardedBuf<float> gb_ssm(ssm_f32.size());
    GuardedBuf<half> gb_out(n_o);

    gb_q.upload(q_in); gb_k.upload(k_in); gb_v.upload(v_in);
    gb_wb.upload(wb); gb_wd.upload(wd); gb_wg.upload(wg);
    gb_cwq.upload(cw_q); gb_cwk.upload(cw_k); gb_cwv.upload(cw_v); gb_on.upload(o_norm);
    gb_al.upload(a_log); gb_dtb.upload(dt_bias);
    gb_csq.upload(cs_q); gb_csk.upload(cs_k); gb_csv.upload(cs_v);
    gb_ssm.upload(ssm_f32);
    gb_out.poison_and_verify();

    ES_CHECK(es_nc_gdp_step_f16(
        gb_q.cptr(), gb_k.cptr(), gb_v.cptr(), gb_wb.cptr(), gb_wd.cptr(), gb_wg.cptr(),
        gb_cwq.cptr(), gb_cwk.cptr(), gb_cwv.cptr(), gb_al.cptr(), gb_dtb.cptr(), gb_on.cptr(),
        gb_csq.ptr(), gb_csk.ptr(), gb_csv.ptr(), gb_ssm.ptr(), gb_out.ptr(),
        batch, seq_len, h_v, d_k, d_v, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = gb_out.download();
    bool c_ok = gb_out.verify_canaries("gdp_16h_out") && gb_ssm.verify_canaries("gdp_16h_ssm");
    Err e = compare_f16_vs_f64(got, ref);

    // Roofline timing on 16-head decode (state is 512 KiB FP32 + conv state/weights ~160 KiB).
    const double state_bytes = static_cast<double>(ssm_f32.size()) * 4.0 * 2.0;
    const double cs_bytes = static_cast<double>(cs_q.size() + cs_k.size() + cs_v.size()) * 2.0 * 2.0;
    const double cw_bytes = static_cast<double>(cw_q.size() + cw_k.size() + cw_v.size()) * 2.0;
    const double io_bytes = static_cast<double>(n_q + n_k + n_v + n_b + n_d + n_o + o_norm.size() + n_o) * 2.0 +
                            static_cast<double>(a_log.size() + dt_bias.size()) * 4.0;
    const double min_bytes = state_bytes + cs_bytes + cw_bytes + io_bytes;
    RooflineMetrics rm = measure_roofline(10, 100, min_bytes, [&]() {
        ES_CHECK(es_nc_gdp_step_f16(
            gb_q.cptr(), gb_k.cptr(), gb_v.cptr(), gb_wb.cptr(), gb_wd.cptr(), gb_wg.cptr(),
            gb_cwq.cptr(), gb_cwk.cptr(), gb_cwv.cptr(), gb_al.cptr(), gb_dtb.cptr(), gb_on.cptr(),
            gb_csq.ptr(), gb_csk.ptr(), gb_csv.ptr(), gb_ssm.ptr(), gb_out.ptr(),
            batch, seq_len, h_v, d_k, d_v, nullptr));
    });

    report_roofline("gdp_step_decode_16h_dk128_dv64_roofline",
                    c_ok && !e.has_nan_inf && e.max_abs <= 1e-2 && e.rel_l2 <= 4e-3,
                    e, 1e-2, 4e-3, rm,
                    "16-CTA launch-bound; 1.2MB state+conv L2-hot");
    std::printf("BENCH nc_gdp_dec_16h_us %.4f\n", rm.ms * 1000.0);

    // Regression: short prefill (seq_len=4, h_v=24) must be 0-ULP bit-exact vs 4x seq_len=1 decode
    // on both output and final FP32 SSM state.
    {
        const int32_t s_seq = 4, s_hv = 24;
        const size_t snq = static_cast<size_t>(s_seq) * s_hv * d_k;
        const size_t snk = static_cast<size_t>(s_seq) * s_hv * N_HH * d_k;
        const size_t snv = static_cast<size_t>(s_seq) * s_hv * N_HH * d_v;
        const size_t snb = static_cast<size_t>(s_seq) * s_hv * N_HH;
        const size_t snd = static_cast<size_t>(s_seq) * s_hv;
        const size_t sno = static_cast<size_t>(s_seq) * s_hv * d_v;
        std::vector<half> sq(snq), sk(snk), sv(snv), swb(snb), swd(snd), swg(sno);
        std::vector<half> scwq(s_hv * d_k * CONV_K), scwk(s_hv * N_HH * d_k * CONV_K),
            scwv(s_hv * N_HH * d_v * CONV_K), son(s_hv * d_v);
        std::vector<float> sal(s_hv), sdt(s_hv);
        std::vector<half> scsq(s_hv * d_k * CONV_S), scsk(s_hv * N_HH * d_k * CONV_S),
            scsv(s_hv * N_HH * d_v * CONV_S);
        std::vector<float> sssm(s_hv * d_v * d_k);
        for (auto& x : sq) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
        for (auto& x : sk) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
        for (auto& x : sv) x = f32_to_h(rng.uniform(-0.35f, 0.35f));
        for (auto& x : swb) x = f32_to_h(rng.uniform(-1.2f, 1.2f));
        for (auto& x : swd) x = f32_to_h(rng.uniform(-0.8f, -0.2f));
        for (auto& x : swg) x = f32_to_h(rng.uniform(-0.2f, 1.0f));
        for (auto& x : scwq) x = f32_to_h(rng.uniform(-0.25f, 0.25f));
        for (auto& x : scwk) x = f32_to_h(rng.uniform(-0.25f, 0.25f));
        for (auto& x : scwv) x = f32_to_h(rng.uniform(-0.25f, 0.25f));
        for (auto& x : son) x = f32_to_h(rng.uniform(0.7f, 1.1f));
        for (auto& x : sal) x = rng.uniform(-2.4f, -1.2f);
        for (auto& x : sdt) x = rng.uniform(-0.4f, 0.32f);
        for (auto& x : scsq) x = f32_to_h(0.05f);
        for (auto& x : scsk) x = f32_to_h(-0.04f);
        for (auto& x : scsv) x = f32_to_h(0.03f);
        for (auto& x : sssm) x = rng.uniform(-0.02f, 0.02f);

        GuardedBuf<half> gq(snq), gk(snk), gv(snv), gwb(snb), gwd(snd), gwg(sno);
        GuardedBuf<half> gcwq(scwq.size()), gcwk(scwk.size()), gcwv(scwv.size()), gon(son.size());
        GuardedBuf<float> gal(sal.size()), gdt(sdt.size());
        GuardedBuf<half> gcsq(scsq.size()), gcsk(scsk.size()), gcsv(scsv.size());
        GuardedBuf<float> gssm(sssm.size());
        GuardedBuf<half> gout(sno);
        gq.upload(sq); gk.upload(sk); gv.upload(sv); gwb.upload(swb); gwd.upload(swd); gwg.upload(swg);
        gcwq.upload(scwq); gcwk.upload(scwk); gcwv.upload(scwv); gon.upload(son);
        gal.upload(sal); gdt.upload(sdt);
        gcsq.upload(scsq); gcsk.upload(scsk); gcsv.upload(scsv); gssm.upload(sssm);
        gout.poison_and_verify();

        ES_CHECK(es_nc_gdp_step_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdt.cptr(), gon.cptr(),
            gcsq.ptr(), gcsk.ptr(), gcsv.ptr(), gssm.ptr(), gout.ptr(),
            1, s_seq, s_hv, d_k, d_v, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto pre_out = gout.download();
        auto pre_ssm = gssm.download();
        bool sc_ok = gout.verify_canaries("gdp_short_pre_out") && gssm.verify_canaries("gdp_short_pre_ssm");

        gcsq.upload(scsq); gcsk.upload(scsk); gcsv.upload(scsv); gssm.upload(sssm);
        gout.poison_and_verify();
        for (int32_t t = 0; t < s_seq; ++t) {
            ES_CHECK(es_nc_gdp_step_f16(
                gq.cptr() + static_cast<size_t>(t) * s_hv * d_k,
                gk.cptr() + static_cast<size_t>(t) * s_hv * N_HH * d_k,
                gv.cptr() + static_cast<size_t>(t) * s_hv * N_HH * d_v,
                gwb.cptr() + static_cast<size_t>(t) * s_hv * N_HH,
                gwd.cptr() + static_cast<size_t>(t) * s_hv,
                gwg.cptr() + static_cast<size_t>(t) * s_hv * d_v,
                gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdt.cptr(), gon.cptr(),
                gcsq.ptr(), gcsk.ptr(), gcsv.ptr(), gssm.ptr(),
                gout.ptr() + static_cast<size_t>(t) * s_hv * d_v,
                1, 1, s_hv, d_k, d_v, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto dec_out = gout.download();
        auto dec_ssm = gssm.download();
        sc_ok = sc_ok && gout.verify_canaries("gdp_short_dec_out") && gssm.verify_canaries("gdp_short_dec_ssm");

        int32_t out_bit_diff = 0, ssm_bit_diff = 0;
        for (size_t i = 0; i < sno; ++i) {
            if (__half_as_ushort(pre_out[i]) != __half_as_ushort(dec_out[i])) ++out_bit_diff;
        }
        for (size_t i = 0; i < sssm.size(); ++i) {
            uint32_t pb = 0, db = 0;
            std::memcpy(&pb, &pre_ssm[i], sizeof(pb));
            std::memcpy(&db, &dec_ssm[i], sizeof(db));
            if (pb != db) ++ssm_bit_diff;
        }
        Err es;
        es.max_abs = static_cast<double>(out_bit_diff + ssm_bit_diff);
        char sextra[96];
        std::snprintf(sextra, sizeof(sextra), "[seq=4,hv=24, out_diff=%d, ssm_diff=%d]",
                      out_bit_diff, ssm_bit_diff);
        report("gdp_short_prefill_vs_decode_bit_exact",
               sc_ok && out_bit_diff == 0 && ssm_bit_diff == 0, es, 0.0, 0.0, sextra);
    }
}

static void ref_gdp_single_token_step(
    const half* q_t, const half* k_t, const half* v_t,
    const half* wb_t, const half* wd_t, const half* wg_t,
    const half* cw_q, const half* cw_k, const half* cw_v,
    const float* a_log, const float* dt_bias, const half* o_norm,
    half* cs_q, half* cs_k, half* cs_v, double* ssm,
    double* out_t, int32_t h_v, int32_t d_k, int32_t d_v) {
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(d_k));
    auto conv_step = [](half* st, const half* w, half x_h) -> double {
        const double y = h_to_d(st[0]) * h_to_d(w[0]) + h_to_d(st[1]) * h_to_d(w[1]) +
                         h_to_d(st[2]) * h_to_d(w[2]) + h_to_d(x_h) * h_to_d(w[3]);
        st[0] = st[1];
        st[1] = st[2];
        st[2] = x_h;
        return d_silu(y);
    };
    std::vector<double> q(d_k), k(N_HH * d_k), v(N_HH * d_v), o(d_v);
    for (int32_t h = 0; h < h_v; ++h) {
        half* cq = cs_q + static_cast<int64_t>(h) * d_k * CONV_S;
        half* ck = cs_k + static_cast<int64_t>(h) * N_HH * d_k * CONV_S;
        half* cv = cs_v + static_cast<int64_t>(h) * N_HH * d_v * CONV_S;
        double* gs = ssm + static_cast<int64_t>(h) * d_v * d_k;
        const half* wq = cw_q + static_cast<int64_t>(h) * d_k * CONV_K;
        const half* wk = cw_k + static_cast<int64_t>(h) * N_HH * d_k * CONV_K;
        const half* wv = cw_v + static_cast<int64_t>(h) * N_HH * d_v * CONV_K;
        const half* on = o_norm + static_cast<int64_t>(h) * d_v;
        for (int32_t i = 0; i < d_k; ++i) q[i] = conv_step(cq + i * CONV_S, wq + i * CONV_K, q_t[h * d_k + i]);
        for (int32_t i = 0; i < N_HH * d_k; ++i) k[i] = conv_step(ck + i * CONV_S, wk + i * CONV_K, k_t[h * N_HH * d_k + i]);
        for (int32_t i = 0; i < N_HH * d_v; ++i) v[i] = conv_step(cv + i * CONV_S, wv + i * CONV_K, v_t[h * N_HH * d_v + i]);
        double sq = 0.0;
        for (int32_t d = 0; d < d_k; ++d) sq += q[d] * q[d];
        const double inv_q = (1.0 / std::sqrt(sq + 1e-6)) * q_scale;
        for (int32_t d = 0; d < d_k; ++d) q[d] *= inv_q;
        for (int32_t j = 0; j < N_HH; ++j) {
            double sk = 0.0;
            for (int32_t d = 0; d < d_k; ++d) sk += k[j * d_k + d] * k[j * d_k + d];
            const double inv_k = 1.0 / std::sqrt(sk + 1e-6);
            for (int32_t d = 0; d < d_k; ++d) k[j * d_k + d] *= inv_k;
        }
        const double beta[N_HH] = {
            d_sigmoid(h_to_d(wb_t[h * N_HH + 0])),
            d_sigmoid(h_to_d(wb_t[h * N_HH + 1])),
            d_sigmoid(h_to_d(wb_t[h * N_HH + 2])),
        };
        const double decay = std::exp(-std::exp(static_cast<double>(a_log[h])) *
                                      d_softplus(h_to_d(wd_t[h]) + static_cast<double>(dt_bias[h])));
        for (int32_t r = 0; r < d_v; ++r) {
            double* row = gs + r * d_k;
            for (int32_t d = 0; d < d_k; ++d) row[d] *= decay;
            for (int32_t j = 0; j < N_HH; ++j) {
                double sk = 0.0;
                for (int32_t d = 0; d < d_k; ++d) sk += row[d] * k[j * d_k + d];
                const double dj = beta[j] * (v[j * d_v + r] - sk);
                for (int32_t d = 0; d < d_k; ++d) row[d] += dj * k[j * d_k + d];
            }
            double ov = 0.0;
            for (int32_t d = 0; d < d_k; ++d) ov += row[d] * q[d];
            o[r] = ov * d_silu(h_to_d(wg_t[h * d_v + r]));
        }
        double sum_sq = 0.0;
        for (int32_t d = 0; d < d_v; ++d) sum_sq += o[d] * o[d];
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(d_v) + 1e-5);
        for (int32_t d = 0; d < d_v; ++d) out_t[h * d_v + d] = o[d] * inv_rms * h_to_d(on[d]);
    }
}

static void test_gdp_batched_and_verify_dpos() {
    Rng rng(1204);
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    const int32_t h_v = 16, d_k = 128, d_v = 64;
    const int32_t num_slots = 4;

    const size_t cs_q_sz = static_cast<size_t>(h_v) * d_k * CONV_S;
    const size_t cs_k_sz = static_cast<size_t>(h_v) * N_HH * d_k * CONV_S;
    const size_t cs_v_sz = static_cast<size_t>(h_v) * N_HH * d_v * CONV_S;
    const size_t ssm_sz = static_cast<size_t>(h_v) * d_v * d_k;

    std::vector<half> cw_q(h_v * d_k * CONV_K), cw_k(h_v * N_HH * d_k * CONV_K), cw_v(h_v * N_HH * d_v * CONV_K);
    std::vector<half> o_norm(h_v * d_v);
    std::vector<float> a_log(h_v), dt_bias(h_v);
    for (auto& x : cw_q) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& x : cw_k) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& x : cw_v) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& x : o_norm) x = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& x : a_log) x = rng.uniform(-1.5f, 0.3f);
    for (auto& x : dt_bias) x = rng.uniform(-0.4f, 0.4f);

    GuardedBuf<half> gcwq(cw_q.size()), gcwk(cw_k.size()), gcwv(cw_v.size()), gon(o_norm.size());
    GuardedBuf<float> gal(a_log.size()), gdtb(dt_bias.size());
    gcwq.upload(cw_q); gcwk.upload(cw_k); gcwv.upload(cw_v); gon.upload(o_norm);
    gal.upload(a_log); gdtb.upload(dt_bias);

    auto make_ptr_table = [](const std::vector<void*>& hp) {
        void** dp = nullptr;
        CUDA_CHECK(cudaMalloc(&dp, hp.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dp, hp.data(), hp.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return dp;
    };

    // (a) es_nc_gdp_step_batched_f16: batch=4, slot_ids={3, 0, -1, 2}
    {
        const int32_t batch = 4;
        const std::vector<int32_t> slot_ids = {3, 0, -1, 2};
        std::vector<std::unique_ptr<GuardedBuf<half>>> gcsq, gcsk, gcsv;
        std::vector<std::unique_ptr<GuardedBuf<float>>> gssm;
        std::vector<std::vector<half>> hcsq(num_slots, std::vector<half>(cs_q_sz));
        std::vector<std::vector<half>> hcsk(num_slots, std::vector<half>(cs_k_sz));
        std::vector<std::vector<half>> hcsv(num_slots, std::vector<half>(cs_v_sz));
        std::vector<std::vector<float>> hssm(num_slots, std::vector<float>(ssm_sz));
        std::vector<void*> pq(num_slots), pk(num_slots), pv(num_slots), ps(num_slots);

        for (int32_t s = 0; s < num_slots; ++s) {
            for (auto& x : hcsq[s]) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
            for (auto& x : hcsk[s]) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
            for (auto& x : hcsv[s]) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
            for (auto& x : hssm[s]) x = rng.uniform(-0.15f, 0.15f);
            gcsq.emplace_back(new GuardedBuf<half>(cs_q_sz));
            gcsk.emplace_back(new GuardedBuf<half>(cs_k_sz));
            gcsv.emplace_back(new GuardedBuf<half>(cs_v_sz));
            gssm.emplace_back(new GuardedBuf<float>(ssm_sz));
            gcsq[s]->upload(hcsq[s]); gcsk[s]->upload(hcsk[s]); gcsv[s]->upload(hcsv[s]); gssm[s]->upload(hssm[s]);
            pq[s] = gcsq[s]->ptr(); pk[s] = gcsk[s]->ptr(); pv[s] = gcsv[s]->ptr(); ps[s] = gssm[s]->ptr();
        }
        void** dpq = make_ptr_table(pq);
        void** dpk = make_ptr_table(pk);
        void** dpv = make_ptr_table(pv);
        void** dps = make_ptr_table(ps);

        std::vector<half> q_in(batch * h_v * d_k), k_in(batch * h_v * N_HH * d_k), v_in(batch * h_v * N_HH * d_v);
        std::vector<half> wb(batch * h_v * N_HH), wd(batch * h_v), wg(batch * h_v * d_v);
        for (auto& x : q_in) x = f32_to_h(rng.uniform(-0.6f, 0.6f));
        for (auto& x : k_in) x = f32_to_h(rng.uniform(-0.6f, 0.6f));
        for (auto& x : v_in) x = f32_to_h(rng.uniform(-0.6f, 0.6f));
        for (auto& x : wb) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& x : wd) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& x : wg) x = f32_to_h(rng.uniform(-1.0f, 1.0f));

        GuardedBuf<half> gq(q_in.size()), gk(k_in.size()), gv(v_in.size()), gwb(wb.size()), gwd(wd.size()), gwg(wg.size());
        GuardedBuf<half> gout(batch * h_v * d_v);
        GuardedBuf<int32_t> gslots(batch);
        gq.upload(q_in); gk.upload(k_in); gv.upload(v_in); gwb.upload(wb); gwd.upload(wd); gwg.upload(wg);
        gslots.upload(slot_ids);
        gout.poison_and_verify();

        ES_CHECK(es_nc_gdp_step_batched_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
            dpq, dpk, dpv, dps, gout.ptr(), gslots.cptr(), batch, h_v, d_k, d_v, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto got_out = gout.download();
        bool cok = gout.verify_canaries("gdp_batched_out");
        Err e_all;
        bool sid_neg_intact = true;
        bool slot1_untouched = true;
        for (int32_t b = 0; b < batch; ++b) {
            const int32_t sid = slot_ids[b];
            if (sid < 0) {
                for (int32_t i = 0; i < h_v * d_v; ++i) {
                    uint16_t raw = 0;
                    std::memcpy(&raw, &got_out[b * h_v * d_v + i], 2);
                    if (raw != kPoisonNanF16) sid_neg_intact = false;
                }
                continue;
            }
            std::vector<double> ref_ssm(ssm_sz);
            for (size_t i = 0; i < ssm_sz; ++i) ref_ssm[i] = static_cast<double>(hssm[sid][i]);
            std::vector<half> rcq = hcsq[sid], rck = hcsk[sid], rcv = hcsv[sid];
            std::vector<double> ref_t(h_v * d_v);
            ref_gdp_single_token_step(
                q_in.data() + b * h_v * d_k, k_in.data() + b * h_v * N_HH * d_k,
                v_in.data() + b * h_v * N_HH * d_v, wb.data() + b * h_v * N_HH,
                wd.data() + b * h_v, wg.data() + b * h_v * d_v,
                cw_q.data(), cw_k.data(), cw_v.data(), a_log.data(), dt_bias.data(), o_norm.data(),
                rcq.data(), rck.data(), rcv.data(), ref_ssm.data(), ref_t.data(), h_v, d_k, d_v);
            std::vector<half> got_t(got_out.begin() + b * h_v * d_v, got_out.begin() + (b + 1) * h_v * d_v);
            Err eb = compare_f16_vs_f64(got_t, ref_t);
            if (eb.max_abs > e_all.max_abs) e_all.max_abs = eb.max_abs;
            if (eb.rel_l2 > e_all.rel_l2) e_all.rel_l2 = eb.rel_l2;
            if (eb.has_nan_inf) e_all.has_nan_inf = true;
            cok = cok && gssm[sid]->verify_canaries("gdp_batched_ssm");
        }
        // Unreferenced slot 1 must remain completely unchanged
        auto s1_after = gssm[1]->download();
        for (size_t i = 0; i < ssm_sz; ++i) {
            if (s1_after[i] != hssm[1][i]) { slot1_untouched = false; break; }
        }

        const int32_t active = 3;
        const double min_bytes = static_cast<double>(active) * (ssm_sz * 4.0 * 2.0 + (cs_q_sz + cs_k_sz + cs_v_sz) * 2.0 * 2.0) +
                                 static_cast<double>(cw_q.size() + cw_k.size() + cw_v.size()) * 2.0 +
                                 static_cast<double>(q_in.size() + k_in.size() + v_in.size() + wb.size() + wd.size() + wg.size() + got_out.size()) * 2.0;
        RooflineMetrics rm = measure_roofline(5, 50, min_bytes, [&]() {
            ES_CHECK(es_nc_gdp_step_batched_f16(
                gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
                gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
                dpq, dpk, dpv, dps, gout.ptr(), gslots.cptr(), batch, h_v, d_k, d_v, nullptr));
        });
        char note[96];
        std::snprintf(note, sizeof(note), "b=4(act=3),sid=-1_ok=%d,slot1_ok=%d",
                      sid_neg_intact ? 1 : 0, slot1_untouched ? 1 : 0);
        report_roofline("nc_gdp_step_batched_f16_roofline",
                        cok && sid_neg_intact && slot1_untouched &&
                            !e_all.has_nan_inf && e_all.max_abs <= 1e-2 && e_all.rel_l2 <= 4e-3,
                        e_all, 1e-2, 4e-3, rm, "48-CTA batched pointer-chase; 3.4MB L2-hot", note);
        CUDA_CHECK(cudaFree(dpq)); CUDA_CHECK(cudaFree(dpk)); CUDA_CHECK(cudaFree(dpv)); CUDA_CHECK(cudaFree(dps));
    }

    // (b) es_nc_gdp_step_verify_dpos_f16: stride=4, sid=1 (checkpoints at ckpt_idx = sid*8 + t)
    {
        const int32_t stride = 4;
        const int32_t sid = 1;
        const int32_t num_ckpts = 2 * 8;  // 2 slots * 8 max stride
        std::vector<std::unique_ptr<GuardedBuf<half>>> gcsq, gcsk, gcsv, gvcq, gvck, gvcv;
        std::vector<std::unique_ptr<GuardedBuf<float>>> gssm, gvssm;
        std::vector<void*> pq(2), pk(2), pv(2), ps(2);
        std::vector<void*> pvq(num_ckpts, nullptr), pvk(num_ckpts, nullptr), pvv(num_ckpts, nullptr), pvs(num_ckpts, nullptr);

        std::vector<half> init_csq(cs_q_sz), init_csk(cs_k_sz), init_csv(cs_v_sz);
        std::vector<float> init_ssm(ssm_sz);
        for (auto& x : init_csq) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
        for (auto& x : init_csk) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
        for (auto& x : init_csv) x = f32_to_h(rng.uniform(-0.4f, 0.4f));
        for (auto& x : init_ssm) x = rng.uniform(-0.15f, 0.15f);

        for (int32_t s = 0; s < 2; ++s) {
            gcsq.emplace_back(new GuardedBuf<half>(cs_q_sz));
            gcsk.emplace_back(new GuardedBuf<half>(cs_k_sz));
            gcsv.emplace_back(new GuardedBuf<half>(cs_v_sz));
            gssm.emplace_back(new GuardedBuf<float>(ssm_sz));
            gcsq[s]->upload(init_csq); gcsk[s]->upload(init_csk); gcsv[s]->upload(init_csv); gssm[s]->upload(init_ssm);
            pq[s] = gcsq[s]->ptr(); pk[s] = gcsk[s]->ptr(); pv[s] = gcsv[s]->ptr(); ps[s] = gssm[s]->ptr();
        }
        for (int32_t t = 0; t < stride; ++t) {
            gvcq.emplace_back(new GuardedBuf<half>(cs_q_sz));
            gvck.emplace_back(new GuardedBuf<half>(cs_k_sz));
            gvcv.emplace_back(new GuardedBuf<half>(cs_v_sz));
            gvssm.emplace_back(new GuardedBuf<float>(ssm_sz));
            gvcq[t]->poison_and_verify(); gvck[t]->poison_and_verify();
            gvcv[t]->poison_and_verify(); gvssm[t]->poison_and_verify();
            const int32_t ci = sid * 8 + t;
            pvq[ci] = gvcq[t]->ptr(); pvk[ci] = gvck[t]->ptr(); pvv[ci] = gvcv[t]->ptr(); pvs[ci] = gvssm[t]->ptr();
        }
        void** dpq = make_ptr_table(pq); void** dpk = make_ptr_table(pk); void** dpv = make_ptr_table(pv); void** dps = make_ptr_table(ps);
        void** dpvq = make_ptr_table(pvq); void** dpvk = make_ptr_table(pvk); void** dpvv = make_ptr_table(pvv); void** dpvs = make_ptr_table(pvs);

        std::vector<half> q_in(stride * h_v * d_k), k_in(stride * h_v * N_HH * d_k), v_in(stride * h_v * N_HH * d_v);
        std::vector<half> wb(stride * h_v * N_HH), wd(stride * h_v), wg(stride * h_v * d_v);
        for (auto& x : q_in) x = f32_to_h(rng.uniform(-0.6f, 0.6f));
        for (auto& x : k_in) x = f32_to_h(rng.uniform(-0.6f, 0.6f));
        for (auto& x : v_in) x = f32_to_h(rng.uniform(-0.6f, 0.6f));
        for (auto& x : wb) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& x : wd) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& x : wg) x = f32_to_h(rng.uniform(-1.0f, 1.0f));

        GuardedBuf<half> gq(q_in.size()), gk(k_in.size()), gv(v_in.size()), gwb(wb.size()), gwd(wd.size()), gwg(wg.size());
        GuardedBuf<half> gout(stride * h_v * d_v);
        GuardedBuf<int32_t> gslot(1);
        gq.upload(q_in); gk.upload(k_in); gv.upload(v_in); gwb.upload(wb); gwd.upload(wd); gwg.upload(wg);
        gslot.upload(std::vector<int32_t>{sid});
        gout.poison_and_verify();

        ES_CHECK(es_nc_gdp_step_verify_dpos_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
            dpq, dpk, dpv, dps, dpvq, dpvk, dpvv, dpvs,
            gout.ptr(), gslot.cptr(), stride, h_v, d_k, d_v, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto got_out = gout.download();
        bool cok = gout.verify_canaries("gdp_verify_out") && gssm[sid]->verify_canaries("gdp_verify_ssm");
        std::vector<half> rcq = init_csq, rck = init_csk, rcv = init_csv;
        std::vector<double> rssm(ssm_sz);
        for (size_t i = 0; i < ssm_sz; ++i) rssm[i] = static_cast<double>(init_ssm[i]);

        std::vector<double> ref_out(stride * h_v * d_v);
        double max_ckpt_err = 0.0;
        for (int32_t t = 0; t < stride; ++t) {
            ref_gdp_single_token_step(
                q_in.data() + t * h_v * d_k, k_in.data() + t * h_v * N_HH * d_k,
                v_in.data() + t * h_v * N_HH * d_v, wb.data() + t * h_v * N_HH,
                wd.data() + t * h_v, wg.data() + t * h_v * d_v,
                cw_q.data(), cw_k.data(), cw_v.data(), a_log.data(), dt_bias.data(), o_norm.data(),
                rcq.data(), rck.data(), rcv.data(), rssm.data(), ref_out.data() + t * h_v * d_v,
                h_v, d_k, d_v);
            auto vssm_t = gvssm[t]->download();
            for (size_t i = 0; i < ssm_sz; ++i) {
                const double df = std::fabs(static_cast<double>(vssm_t[i]) - rssm[i]);
                if (df > max_ckpt_err) max_ckpt_err = df;
            }
            cok = cok && gvssm[t]->verify_canaries("gdp_verify_ckpt_ssm") &&
                  gvcq[t]->verify_canaries("gdp_verify_ckpt_cq");
        }
        Err e = compare_f16_vs_f64(got_out, ref_out);

        // Guard: stride = 9 -> ES_ERR_INVALID_ARG; sid = -1 -> poison intact
        es_status_t st_s9 = es_nc_gdp_step_verify_dpos_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
            dpq, dpk, dpv, dps, dpvq, dpvk, dpvv, dpvs,
            gout.ptr(), gslot.cptr(), 9, h_v, d_k, d_v, nullptr);
        gslot.upload(std::vector<int32_t>{-1});
        gout.poison_and_verify();
        ES_CHECK(es_nc_gdp_step_verify_dpos_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
            dpq, dpk, dpv, dps, dpvq, dpvk, dpvv, dpvs,
            gout.ptr(), gslot.cptr(), stride, h_v, d_k, d_v, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok_guards = (st_s9 == ES_ERR_INVALID_ARG) && gout.verify_poison_intact();
        gslot.upload(std::vector<int32_t>{sid});

        // Guard: null last checkpoint falls back to writing live g_state matching FP64.
        bool ok_null_last_ssm = true;
        {
            std::vector<void*> pvq_null = pvq, pvk_null = pvk, pvv_null = pvv, pvs_null = pvs;
            pvs_null[sid * 8 + (stride - 1)] = nullptr;
            void** dpvs_null = make_ptr_table(pvs_null);
            gcsq[sid]->upload(init_csq); gcsk[sid]->upload(init_csk); gcsv[sid]->upload(init_csv);
            gssm[sid]->upload(init_ssm);
            gout.poison_and_verify();
            ES_CHECK(es_nc_gdp_step_verify_dpos_f16(
                gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
                gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
                dpq, dpk, dpv, dps, dpvq, dpvk, dpvv, dpvs_null,
                gout.ptr(), gslot.cptr(), stride, h_v, d_k, d_v, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto live_ssm = gssm[sid]->download();
            for (size_t i = 0; i < ssm_sz; ++i) {
                if (std::fabs(static_cast<double>(live_ssm[i]) - rssm[i]) > 5e-4) {
                    ok_null_last_ssm = false;
                    break;
                }
            }
            CUDA_CHECK(cudaFree(dpvs_null));
        }

        const double min_bytes = static_cast<double>(stride + 2) * ssm_sz * 4.0 +
                                 static_cast<double>(stride + 2) * (cs_q_sz + cs_k_sz + cs_v_sz) * 2.0 +
                                 static_cast<double>(cw_q.size() + cw_k.size() + cw_v.size() +
                                                     q_in.size() + k_in.size() + v_in.size() + got_out.size()) * 2.0;
        RooflineMetrics rm = measure_roofline(5, 50, min_bytes, [&]() {
            ES_CHECK(es_nc_gdp_step_verify_dpos_f16(
                gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
                gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
                dpq, dpk, dpv, dps, dpvq, dpvk, dpvv, dpvs,
                gout.ptr(), gslot.cptr(), stride, h_v, d_k, d_v, nullptr));
        });
        char note[128];
        std::snprintf(note, sizeof(note), "stride=4,max_ckpt_err=%.3g,guards=%d,null_last=%d",
                      max_ckpt_err, ok_guards ? 1 : 0, ok_null_last_ssm ? 1 : 0);
        report_roofline("nc_gdp_step_verify_dpos_f16_roofline",
                        cok && ok_guards && ok_null_last_ssm &&
                            !e.has_nan_inf && e.max_abs <= 1.5e-2 && e.rel_l2 <= 5e-3 &&
                            max_ckpt_err <= 5e-4,
                        e, 1.5e-2, 5e-3, rm, "16-CTA sequential verify + 4x SSM checkpoint writes", note);
        CUDA_CHECK(cudaFree(dpq)); CUDA_CHECK(cudaFree(dpk)); CUDA_CHECK(cudaFree(dpv)); CUDA_CHECK(cudaFree(dps));
        CUDA_CHECK(cudaFree(dpvq)); CUDA_CHECK(cudaFree(dpvk)); CUDA_CHECK(cudaFree(dpvv)); CUDA_CHECK(cudaFree(dpvs));
    }
}

static void test_gdp_prefill_wy_1024() {
    Rng rng(1400);
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    const int32_t batch = 1, seq_len = 1024, h_v = 16, d_k = 128, d_v = 64;

    const size_t n_q = static_cast<size_t>(seq_len) * h_v * d_k;
    const size_t n_k = static_cast<size_t>(seq_len) * h_v * N_HH * d_k;
    const size_t n_v = static_cast<size_t>(seq_len) * h_v * N_HH * d_v;
    const size_t n_b = static_cast<size_t>(seq_len) * h_v * N_HH;
    const size_t n_d = static_cast<size_t>(seq_len) * h_v;
    const size_t n_o = static_cast<size_t>(seq_len) * h_v * d_v;

    std::vector<half> q_in(n_q), k_in(n_k), v_in(n_v), wb(n_b), wd(n_d), wg(n_o);
    std::vector<half> cw_q(h_v * d_k * CONV_K), cw_k(h_v * N_HH * d_k * CONV_K), cw_v(h_v * N_HH * d_v * CONV_K);
    std::vector<half> o_norm(h_v * d_v);
    std::vector<float> a_log(h_v), dt_bias(h_v);
    std::vector<half> cs_q(h_v * d_k * CONV_S), cs_k(h_v * N_HH * d_k * CONV_S), cs_v(h_v * N_HH * d_v * CONV_S);
    std::vector<float> ssm_f32(h_v * d_v * d_k);
    std::vector<double> ssm_f64(ssm_f32.size());

    for (auto& x : q_in) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : k_in) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : v_in) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : wb) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : wd) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : wg) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : cw_q) x = f32_to_h(rng.uniform(-0.35f, 0.35f));
    for (auto& x : cw_k) x = f32_to_h(rng.uniform(-0.35f, 0.35f));
    for (auto& x : cw_v) x = f32_to_h(rng.uniform(-0.35f, 0.35f));
    for (auto& x : o_norm) x = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& x : a_log) x = rng.uniform(-1.5f, -0.2f);
    for (auto& x : dt_bias) x = rng.uniform(-0.5f, 0.2f);
    for (auto& x : cs_q) x = f32_to_h(rng.uniform(-0.3f, 0.3f));
    for (auto& x : cs_k) x = f32_to_h(rng.uniform(-0.3f, 0.3f));
    for (auto& x : cs_v) x = f32_to_h(rng.uniform(-0.3f, 0.3f));
    for (size_t i = 0; i < ssm_f32.size(); ++i) {
        ssm_f32[i] = rng.uniform(-0.1f, 0.1f);
        ssm_f64[i] = static_cast<double>(ssm_f32[i]);
    }

    auto ref = ref_gdp_step(q_in, k_in, v_in, wb, wd, wg, cw_q, cw_k, cw_v, a_log, dt_bias, o_norm,
                            cs_q, cs_k, cs_v, ssm_f64, batch, seq_len, h_v, d_k, d_v, false);

    GuardedBuf<half> gq(n_q), gk(n_k), gv(n_v), gwb(n_b), gwd(n_d), gwg(n_o);
    GuardedBuf<half> gcwq(cw_q.size()), gcwk(cw_k.size()), gcwv(cw_v.size()), gon(o_norm.size());
    GuardedBuf<float> gal(a_log.size()), gdtb(dt_bias.size());
    GuardedBuf<half> gcsq(cs_q.size()), gcsk(cs_k.size()), gcsv(cs_v.size());
    GuardedBuf<float> gssm(ssm_f32.size());
    GuardedBuf<half> gout(n_o);

    gq.upload(q_in); gk.upload(k_in); gv.upload(v_in);
    gwb.upload(wb); gwd.upload(wd); gwg.upload(wg);
    gcwq.upload(cw_q); gcwk.upload(cw_k); gcwv.upload(cw_v); gon.upload(o_norm);
    gal.upload(a_log); gdtb.upload(dt_bias);
    gcsq.upload(cs_q); gcsk.upload(cs_k); gcsv.upload(cs_v);
    gssm.upload(ssm_f32);
    gout.poison_and_verify();

    ES_CHECK(es_nc_gdp_step_f16(
        gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
        gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
        gcsq.ptr(), gcsk.ptr(), gcsv.ptr(), gssm.ptr(), gout.ptr(),
        batch, seq_len, h_v, d_k, d_v, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = gout.download();
    bool cok = gout.verify_canaries("gdp_wy_1024_out") && gssm.verify_canaries("gdp_wy_1024_ssm");
    Err e = compare_f16_vs_f64(got, ref);

    const double min_bytes = static_cast<double>(n_q + n_k + n_v + n_b + n_d + n_o + n_o +
                                                 cw_q.size() + cw_k.size() + cw_v.size() + o_norm.size()) * 2.0 +
                             static_cast<double>(ssm_f32.size()) * 4.0 * 2.0 +
                             static_cast<double>(cs_q.size() + cs_k.size() + cs_v.size()) * 2.0 * 2.0;
    RooflineMetrics rm = measure_roofline(3, 20, min_bytes, [&]() {
        ES_CHECK(es_nc_gdp_step_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
            gcsq.ptr(), gcsk.ptr(), gcsv.ptr(), gssm.ptr(), gout.ptr(),
            batch, seq_len, h_v, d_k, d_v, nullptr));
    });
    report_roofline("nc_gdp_prefill_wy_seq1024_16h_roofline",
                    cok && !e.has_nan_inf && e.max_abs <= 5e-2 && e.rel_l2 <= 1.5e-2,
                    e, 5e-2, 1.5e-2, rm,
                    "double-buffered WY stage3 + 35.6MB scratch",
                    "seq=1024,h=16,dk=128,dv=64");
}

static void test_gdp_prefill_wy_1024_24h() {
    Rng rng(1424);
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    const int32_t batch = 1, seq_len = 1024, h_v = 24, d_k = 128, d_v = 64;

    const size_t n_q = static_cast<size_t>(seq_len) * h_v * d_k;
    const size_t n_k = static_cast<size_t>(seq_len) * h_v * N_HH * d_k;
    const size_t n_v = static_cast<size_t>(seq_len) * h_v * N_HH * d_v;
    const size_t n_b = static_cast<size_t>(seq_len) * h_v * N_HH;
    const size_t n_d = static_cast<size_t>(seq_len) * h_v;
    const size_t n_o = static_cast<size_t>(seq_len) * h_v * d_v;

    std::vector<half> q_in(n_q), k_in(n_k), v_in(n_v), wb(n_b), wd(n_d), wg(n_o);
    std::vector<half> cw_q(h_v * d_k * CONV_K), cw_k(h_v * N_HH * d_k * CONV_K), cw_v(h_v * N_HH * d_v * CONV_K);
    std::vector<half> o_norm(h_v * d_v);
    std::vector<float> a_log(h_v), dt_bias(h_v);
    std::vector<half> cs_q(h_v * d_k * CONV_S), cs_k(h_v * N_HH * d_k * CONV_S), cs_v(h_v * N_HH * d_v * CONV_S);
    std::vector<float> ssm_f32(h_v * d_v * d_k);
    std::vector<double> ssm_f64(ssm_f32.size());

    for (auto& x : q_in) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : k_in) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : v_in) x = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& x : wb) x = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& x : wd) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : wg) x = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& x : cw_q) x = f32_to_h(rng.uniform(-0.35f, 0.35f));
    for (auto& x : cw_k) x = f32_to_h(rng.uniform(-0.35f, 0.35f));
    for (auto& x : cw_v) x = f32_to_h(rng.uniform(-0.35f, 0.35f));
    for (auto& x : o_norm) x = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& x : a_log) x = rng.uniform(-1.5f, -0.2f);
    for (auto& x : dt_bias) x = rng.uniform(-0.5f, 0.2f);
    for (auto& x : cs_q) x = f32_to_h(rng.uniform(-0.3f, 0.3f));
    for (auto& x : cs_k) x = f32_to_h(rng.uniform(-0.3f, 0.3f));
    for (auto& x : cs_v) x = f32_to_h(rng.uniform(-0.3f, 0.3f));
    for (size_t i = 0; i < ssm_f32.size(); ++i) {
        ssm_f32[i] = rng.uniform(-0.1f, 0.1f);
        ssm_f64[i] = static_cast<double>(ssm_f32[i]);
    }

    auto ref = ref_gdp_step(q_in, k_in, v_in, wb, wd, wg, cw_q, cw_k, cw_v, a_log, dt_bias, o_norm,
                            cs_q, cs_k, cs_v, ssm_f64, batch, seq_len, h_v, d_k, d_v, false);

    GuardedBuf<half> gq(n_q), gk(n_k), gv(n_v), gwb(n_b), gwd(n_d), gwg(n_o);
    GuardedBuf<half> gcwq(cw_q.size()), gcwk(cw_k.size()), gcwv(cw_v.size()), gon(o_norm.size());
    GuardedBuf<float> gal(a_log.size()), gdtb(dt_bias.size());
    GuardedBuf<half> gcsq(cs_q.size()), gcsk(cs_k.size()), gcsv(cs_v.size());
    GuardedBuf<float> gssm(ssm_f32.size());
    GuardedBuf<half> gout(n_o);

    gq.upload(q_in); gk.upload(k_in); gv.upload(v_in);
    gwb.upload(wb); gwd.upload(wd); gwg.upload(wg);
    gcwq.upload(cw_q); gcwk.upload(cw_k); gcwv.upload(cw_v); gon.upload(o_norm);
    gal.upload(a_log); gdtb.upload(dt_bias);
    gcsq.upload(cs_q); gcsk.upload(cs_k); gcsv.upload(cs_v);
    gssm.upload(ssm_f32);
    gout.poison_and_verify();

    ES_CHECK(es_nc_gdp_step_f16(
        gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
        gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
        gcsq.ptr(), gcsk.ptr(), gcsv.ptr(), gssm.ptr(), gout.ptr(),
        batch, seq_len, h_v, d_k, d_v, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = gout.download();
    bool cok = gout.verify_canaries("gdp_wy_1024_24h_out") && gssm.verify_canaries("gdp_wy_1024_24h_ssm");
    Err e = compare_f16_vs_f64(got, ref);

    const double min_bytes = static_cast<double>(n_q + n_k + n_v + n_b + n_d + n_o + n_o +
                                                 cw_q.size() + cw_k.size() + cw_v.size() + o_norm.size()) * 2.0 +
                             static_cast<double>(ssm_f32.size()) * 4.0 * 2.0 +
                             static_cast<double>(cs_q.size() + cs_k.size() + cs_v.size()) * 2.0 * 2.0;
    RooflineMetrics rm = measure_roofline(3, 20, min_bytes, [&]() {
        ES_CHECK(es_nc_gdp_step_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gwb.cptr(), gwd.cptr(), gwg.cptr(),
            gcwq.cptr(), gcwk.cptr(), gcwv.cptr(), gal.cptr(), gdtb.cptr(), gon.cptr(),
            gcsq.ptr(), gcsk.ptr(), gcsv.ptr(), gssm.ptr(), gout.ptr(),
            batch, seq_len, h_v, d_k, d_v, nullptr));
    });
    report_roofline("nc_gdp_prefill_wy_seq1024_24h_roofline",
                    cok && !e.has_nan_inf && e.max_abs <= 5e-2 && e.rel_l2 <= 1.5e-2,
                    e, 5e-2, 1.5e-2, rm,
                    "double-buffered WY stage3 (live h_v=24)",
                    "seq=1024,h=24,dk=128,dv=64");
    std::printf("BENCH nc_gdp_wy_1024_24h_ms %.4f\n", rm.ms);
}

static void test_gdp_state_batch_ops() {
    auto alloc_dev_ptrs = [](const std::vector<void*>& h) -> void** {
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return d;
    };

    auto run_state_case = [&](int32_t n_gdp, int32_t sid, int32_t t_idx,
                              uint64_t q_bytes, uint64_t k_bytes, uint64_t v_bytes, uint64_t ssm_bytes,
                              size_t misalign, bool measure_perf, const char* tag) {
        constexpr int32_t kMaxSlots = 2;
        constexpr int32_t kVStride = 8;
        const int32_t other_sid = (sid == 0) ? 1 : 0;
        const int32_t wrong_t = (t_idx == 0) ? 1 : 0;
        Rng rng(static_cast<uint32_t>(8100 + n_gdp * 17 + misalign * 131));

        std::vector<std::unique_ptr<GuardedBuf<uint8_t>>> dst_q(n_gdp), dst_k(n_gdp), dst_v(n_gdp), dst_s(n_gdp);
        std::vector<std::unique_ptr<GuardedBuf<uint8_t>>> src_q(n_gdp), src_k(n_gdp), src_v(n_gdp), src_s(n_gdp);
        std::vector<std::unique_ptr<GuardedBuf<uint8_t>>> ver_q(n_gdp), ver_k(n_gdp), ver_v(n_gdp), ver_s(n_gdp);
        std::vector<std::unique_ptr<GuardedBuf<uint8_t>>> wrong_s(n_gdp), oth_q(n_gdp);

        std::vector<std::vector<uint8_t>> h_src_q(n_gdp), h_src_k(n_gdp), h_src_v(n_gdp), h_src_s(n_gdp);
        std::vector<std::vector<uint8_t>> h_ver_q(n_gdp), h_ver_k(n_gdp), h_ver_v(n_gdp), h_ver_s(n_gdp);
        std::vector<uint8_t> h_oth_q(q_bytes, 0x3Cu);

        std::vector<void**> in_dq(n_gdp), in_dk(n_gdp), in_dv(n_gdp), in_ds(n_gdp);
        std::vector<void**> in_sq(n_gdp), in_sk(n_gdp), in_sv(n_gdp), in_ss(n_gdp);
        std::vector<void**> in_vq(n_gdp), in_vk(n_gdp), in_vv(n_gdp), in_vs(n_gdp);
        std::vector<void*> out_dq(n_gdp), out_dk(n_gdp), out_dv(n_gdp), out_ds(n_gdp);
        std::vector<void*> out_sq(n_gdp), out_sk(n_gdp), out_sv(n_gdp), out_ss(n_gdp);
        std::vector<void*> out_vq(n_gdp), out_vk(n_gdp), out_vv(n_gdp), out_vs(n_gdp);

        auto fill_rand = [&](std::vector<uint8_t>& buf, uint8_t tag_xor) {
            for (size_t i = 0; i < buf.size(); ++i) {
                uint8_t b = static_cast<uint8_t>((rng.next_u32() & 0xFFu) ^ tag_xor);
                buf[i] = (b == 0u) ? 0x5Au : b;
            }
        };

        for (int32_t g = 0; g < n_gdp; ++g) {
            dst_q[g] = std::make_unique<GuardedBuf<uint8_t>>(q_bytes, misalign);
            dst_k[g] = std::make_unique<GuardedBuf<uint8_t>>(k_bytes, misalign);
            dst_v[g] = std::make_unique<GuardedBuf<uint8_t>>(v_bytes, misalign);
            dst_s[g] = std::make_unique<GuardedBuf<uint8_t>>(ssm_bytes, misalign);
            src_q[g] = std::make_unique<GuardedBuf<uint8_t>>(q_bytes, misalign);
            src_k[g] = std::make_unique<GuardedBuf<uint8_t>>(k_bytes, misalign);
            src_v[g] = std::make_unique<GuardedBuf<uint8_t>>(v_bytes, misalign);
            src_s[g] = std::make_unique<GuardedBuf<uint8_t>>(ssm_bytes, misalign);
            ver_q[g] = std::make_unique<GuardedBuf<uint8_t>>(q_bytes, misalign);
            ver_k[g] = std::make_unique<GuardedBuf<uint8_t>>(k_bytes, misalign);
            ver_v[g] = std::make_unique<GuardedBuf<uint8_t>>(v_bytes, misalign);
            ver_s[g] = std::make_unique<GuardedBuf<uint8_t>>(ssm_bytes, misalign);
            wrong_s[g] = std::make_unique<GuardedBuf<uint8_t>>(ssm_bytes, misalign);
            oth_q[g] = std::make_unique<GuardedBuf<uint8_t>>(q_bytes, misalign);

            h_src_q[g].resize(q_bytes); h_src_k[g].resize(k_bytes);
            h_src_v[g].resize(v_bytes); h_src_s[g].resize(ssm_bytes);
            h_ver_q[g].resize(q_bytes); h_ver_k[g].resize(k_bytes);
            h_ver_v[g].resize(v_bytes); h_ver_s[g].resize(ssm_bytes);
            fill_rand(h_src_q[g], 0x11u); fill_rand(h_src_k[g], 0x22u);
            fill_rand(h_src_v[g], 0x33u); fill_rand(h_src_s[g], 0x44u);
            fill_rand(h_ver_q[g], 0x55u); fill_rand(h_ver_k[g], 0x66u);
            fill_rand(h_ver_v[g], 0x77u); fill_rand(h_ver_s[g], 0x88u);

            src_q[g]->upload(h_src_q[g]); src_k[g]->upload(h_src_k[g]);
            src_v[g]->upload(h_src_v[g]); src_s[g]->upload(h_src_s[g]);
            ver_q[g]->upload(h_ver_q[g]); ver_k[g]->upload(h_ver_k[g]);
            ver_v[g]->upload(h_ver_v[g]); ver_s[g]->upload(h_ver_s[g]);
            wrong_s[g]->poison_and_verify(0x55u);
            oth_q[g]->upload(h_oth_q);

            std::vector<void*> t_dq(kMaxSlots, nullptr), t_dk(kMaxSlots, nullptr), t_dv(kMaxSlots, nullptr), t_ds(kMaxSlots, nullptr);
            std::vector<void*> t_sq(kMaxSlots, nullptr), t_sk(kMaxSlots, nullptr), t_sv(kMaxSlots, nullptr), t_ss(kMaxSlots, nullptr);
            std::vector<void*> t_vq(kMaxSlots * kVStride, nullptr), t_vk(kMaxSlots * kVStride, nullptr);
            std::vector<void*> t_vv(kMaxSlots * kVStride, nullptr), t_vs(kMaxSlots * kVStride, nullptr);
            t_dq[sid] = dst_q[g]->ptr(); t_dq[other_sid] = oth_q[g]->ptr();
            t_dk[sid] = dst_k[g]->ptr(); t_dv[sid] = dst_v[g]->ptr(); t_ds[sid] = dst_s[g]->ptr();
            t_sq[sid] = src_q[g]->ptr(); t_sk[sid] = src_k[g]->ptr();
            t_sv[sid] = src_v[g]->ptr(); t_ss[sid] = src_s[g]->ptr();
            const int64_t v_idx = static_cast<int64_t>(sid) * kVStride + t_idx;
            const int64_t w_idx = static_cast<int64_t>(sid) * kVStride + wrong_t;
            t_vq[v_idx] = ver_q[g]->ptr(); t_vk[v_idx] = ver_k[g]->ptr();
            t_vv[v_idx] = ver_v[g]->ptr(); t_vs[v_idx] = ver_s[g]->ptr();
            t_vs[w_idx] = wrong_s[g]->ptr();

            in_dq[g] = alloc_dev_ptrs(t_dq); in_dk[g] = alloc_dev_ptrs(t_dk);
            in_dv[g] = alloc_dev_ptrs(t_dv); in_ds[g] = alloc_dev_ptrs(t_ds);
            in_sq[g] = alloc_dev_ptrs(t_sq); in_sk[g] = alloc_dev_ptrs(t_sk);
            in_sv[g] = alloc_dev_ptrs(t_sv); in_ss[g] = alloc_dev_ptrs(t_ss);
            in_vq[g] = alloc_dev_ptrs(t_vq); in_vk[g] = alloc_dev_ptrs(t_vk);
            in_vv[g] = alloc_dev_ptrs(t_vv); in_vs[g] = alloc_dev_ptrs(t_vs);

            out_dq[g] = in_dq[g]; out_dk[g] = in_dk[g]; out_dv[g] = in_dv[g]; out_ds[g] = in_ds[g];
            out_sq[g] = in_sq[g]; out_sk[g] = in_sk[g]; out_sv[g] = in_sv[g]; out_ss[g] = in_ss[g];
            out_vq[g] = in_vq[g]; out_vk[g] = in_vk[g]; out_vv[g] = in_vv[g]; out_vs[g] = in_vs[g];
        }

        void** d_dq = alloc_dev_ptrs(out_dq); void** d_dk = alloc_dev_ptrs(out_dk);
        void** d_dv = alloc_dev_ptrs(out_dv); void** d_ds = alloc_dev_ptrs(out_ds);
        void** d_sq = alloc_dev_ptrs(out_sq); void** d_sk = alloc_dev_ptrs(out_sk);
        void** d_sv = alloc_dev_ptrs(out_sv); void** d_ss = alloc_dev_ptrs(out_ss);
        void** d_vq = alloc_dev_ptrs(out_vq); void** d_vk = alloc_dev_ptrs(out_vk);
        void** d_vv = alloc_dev_ptrs(out_vv); void** d_vs = alloc_dev_ptrs(out_vs);

        auto poison_dst = [&](uint8_t ptag) {
            for (int32_t g = 0; g < n_gdp; ++g) {
                dst_q[g]->poison_and_verify(ptag); dst_k[g]->poison_and_verify(ptag);
                dst_v[g]->poison_and_verify(ptag); dst_s[g]->poison_and_verify(ptag);
            }
        };
        auto check_all_canaries = [&](const char* lbl) -> bool {
            bool ok = true;
            for (int32_t g = 0; g < n_gdp; ++g) {
                ok = ok && dst_q[g]->verify_canaries(lbl) && dst_k[g]->verify_canaries(lbl) &&
                     dst_v[g]->verify_canaries(lbl) && dst_s[g]->verify_canaries(lbl) &&
                     oth_q[g]->verify_canaries(lbl);
            }
            return ok;
        };
        auto count_mismatches = [&](const std::vector<std::vector<uint8_t>>& eq,
                                    const std::vector<std::vector<uint8_t>>& ek,
                                    const std::vector<std::vector<uint8_t>>& ev,
                                    const std::vector<std::vector<uint8_t>>& es) -> uint64_t {
            uint64_t mm = 0;
            for (int32_t g = 0; g < n_gdp; ++g) {
                auto gq = dst_q[g]->download(), gk = dst_k[g]->download();
                auto gv = dst_v[g]->download(), gs = dst_s[g]->download();
                auto go = oth_q[g]->download();
                if (std::memcmp(gq.data(), eq[g].data(), q_bytes) != 0) ++mm;
                if (std::memcmp(gk.data(), ek[g].data(), k_bytes) != 0) ++mm;
                if (std::memcmp(gv.data(), ev[g].data(), v_bytes) != 0) ++mm;
                if (std::memcmp(gs.data(), es[g].data(), ssm_bytes) != 0) ++mm;
                if (std::memcmp(go.data(), h_oth_q.data(), q_bytes) != 0) ++mm;
            }
            return mm;
        };

        // 1. copy_slot
        poison_dst(0x01u);
        ES_CHECK(es_nc_gdp_copy_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes,
                                     d_dq, d_dk, d_dv, d_ds, d_sq, d_sk, d_sv, d_ss, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t mm_copy = count_mismatches(h_src_q, h_src_k, h_src_v, h_src_s);
        bool cok_copy = check_all_canaries(tag);

        // 2. zero_slot
        ES_CHECK(es_nc_gdp_zero_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes,
                                     d_dq, d_dk, d_dv, d_ds, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<std::vector<uint8_t>> zq(n_gdp, std::vector<uint8_t>(q_bytes, 0u));
        std::vector<std::vector<uint8_t>> zk(n_gdp, std::vector<uint8_t>(k_bytes, 0u));
        std::vector<std::vector<uint8_t>> zv(n_gdp, std::vector<uint8_t>(v_bytes, 0u));
        std::vector<std::vector<uint8_t>> zs(n_gdp, std::vector<uint8_t>(ssm_bytes, 0u));
        uint64_t mm_zero = count_mismatches(zq, zk, zv, zs);
        bool cok_zero = check_all_canaries(tag);

        // 3. commit_verify_slot (sid * 8 + t_idx)
        poison_dst(0x02u);
        ES_CHECK(es_nc_gdp_commit_verify_slot(n_gdp, sid, t_idx, q_bytes, k_bytes, v_bytes, ssm_bytes,
                                              d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_vs, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t mm_ver = count_mismatches(h_ver_q, h_ver_k, h_ver_v, h_ver_s);
        bool cok_ver = check_all_canaries(tag);

        // 4. Negative sabotage control: point verify_ssm[g_sab] to wrong_t buffer -> must detect RED.
        const int32_t g_sab = n_gdp / 2;
        std::vector<void*> sab_vs = out_vs;
        std::vector<void*> t_sab_vs(kMaxSlots * kVStride, nullptr);
        t_sab_vs[static_cast<int64_t>(sid) * kVStride + t_idx] = wrong_s[g_sab]->ptr();
        void** d_sab_inner = alloc_dev_ptrs(t_sab_vs);
        sab_vs[g_sab] = d_sab_inner;
        void** d_sab_outer = alloc_dev_ptrs(sab_vs);
        ES_CHECK(es_nc_gdp_commit_verify_slot(n_gdp, sid, t_idx, q_bytes, k_bytes, v_bytes, ssm_bytes,
                                              d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_sab_outer, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t mm_sab = count_mismatches(h_ver_q, h_ver_k, h_ver_v, h_ver_s);
        CUDA_CHECK(cudaFree(d_sab_outer));
        CUDA_CHECK(cudaFree(d_sab_inner));

        // 5. Invalid-arg guards leave poisoned dst intact.
        poison_dst(0x03u);
        bool ok_guards =
            es_nc_gdp_zero_slot(0, sid, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gdp_zero_slot(n_gdp, -1, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gdp_zero_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, 0, d_dq, d_dk, d_dv, d_ds, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gdp_zero_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes, nullptr, d_dk, d_dv, d_ds, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gdp_copy_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, d_sq, d_sk, d_sv, nullptr, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gdp_commit_verify_slot(n_gdp, sid, 8, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_vs, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gdp_commit_verify_slot(n_gdp, sid, -1, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_vs, nullptr) == ES_ERR_INVALID_ARG;
        ok_guards = ok_guards && dst_q[0]->verify_poison_intact(0x03u) && dst_s[0]->verify_poison_intact(0x03u);

        // 6. 3x CUDA graph replay on non-blocking stream
        cudaStream_t nb = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
        cudaGraph_t gr_z = nullptr, gr_c = nullptr, gr_v = nullptr;
        cudaGraphExec_t ex_z = nullptr, ex_c = nullptr, ex_v = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_nc_gdp_zero_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, nb));
        CUDA_CHECK(cudaStreamEndCapture(nb, &gr_z));
        CUDA_CHECK(cudaGraphInstantiate(&ex_z, gr_z, nullptr, nullptr, 0));

        CUDA_CHECK(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_nc_gdp_copy_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, d_sq, d_sk, d_sv, d_ss, nb));
        CUDA_CHECK(cudaStreamEndCapture(nb, &gr_c));
        CUDA_CHECK(cudaGraphInstantiate(&ex_c, gr_c, nullptr, nullptr, 0));

        CUDA_CHECK(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_nc_gdp_commit_verify_slot(n_gdp, sid, t_idx, q_bytes, k_bytes, v_bytes, ssm_bytes, d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_vs, nb));
        CUDA_CHECK(cudaStreamEndCapture(nb, &gr_v));
        CUDA_CHECK(cudaGraphInstantiate(&ex_v, gr_v, nullptr, nullptr, 0));

        uint64_t mm_graph = 0;
        for (int rep = 0; rep < 3; ++rep) {
            poison_dst(static_cast<uint8_t>(0x10u + rep));
            CUDA_CHECK(cudaGraphLaunch(ex_z, nb));
            CUDA_CHECK(cudaStreamSynchronize(nb));
            mm_graph += count_mismatches(zq, zk, zv, zs);
            CUDA_CHECK(cudaGraphLaunch(ex_c, nb));
            CUDA_CHECK(cudaStreamSynchronize(nb));
            mm_graph += count_mismatches(h_src_q, h_src_k, h_src_v, h_src_s);
            CUDA_CHECK(cudaGraphLaunch(ex_v, nb));
            CUDA_CHECK(cudaStreamSynchronize(nb));
            mm_graph += count_mismatches(h_ver_q, h_ver_k, h_ver_v, h_ver_s);
        }
        bool cok_graph = check_all_canaries(tag);
        CUDA_CHECK(cudaGraphExecDestroy(ex_z)); CUDA_CHECK(cudaGraphDestroy(gr_z));
        CUDA_CHECK(cudaGraphExecDestroy(ex_c)); CUDA_CHECK(cudaGraphDestroy(gr_c));
        CUDA_CHECK(cudaGraphExecDestroy(ex_v)); CUDA_CHECK(cudaGraphDestroy(gr_v));
        CUDA_CHECK(cudaStreamDestroy(nb));

        Err e;
        e.max_abs = static_cast<double>(mm_copy + mm_zero + mm_ver + mm_graph);
        const bool ok = cok_copy && cok_zero && cok_ver && cok_graph && ok_guards &&
                        mm_copy == 0 && mm_zero == 0 && mm_ver == 0 && mm_graph == 0 && mm_sab > 0;
        if (measure_perf) {
            const double slot_bytes = static_cast<double>(n_gdp) *
                                      static_cast<double>(q_bytes + k_bytes + v_bytes + ssm_bytes);
            RooflineMetrics rm_copy = measure_roofline(3, 20, 2.0 * slot_bytes, [&]() {
                ES_CHECK(es_nc_gdp_copy_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes,
                                             d_dq, d_dk, d_dv, d_ds, d_sq, d_sk, d_sv, d_ss, nullptr));
            });
            RooflineMetrics rm_zero = measure_roofline(3, 20, slot_bytes, [&]() {
                ES_CHECK(es_nc_gdp_zero_slot(n_gdp, sid, q_bytes, k_bytes, v_bytes, ssm_bytes,
                                             d_dq, d_dk, d_dv, d_ds, nullptr));
            });
            RooflineMetrics rm_ver = measure_roofline(3, 20, 2.0 * slot_bytes, [&]() {
                ES_CHECK(es_nc_gdp_commit_verify_slot(n_gdp, sid, t_idx, q_bytes, k_bytes, v_bytes, ssm_bytes,
                                                      d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_vs, nullptr));
            });
            char note[128];
            std::snprintf(note, sizeof(note), "zero=%.1fGB/s ver=%.1fGB/s sab_mm=%llu",
                          rm_zero.gbs, rm_ver.gbs, static_cast<unsigned long long>(mm_sab));
            report_roofline(tag, ok, e, 0.0, 0.0, rm_copy,
                            "32-layer batched uint4 copy/zero/commit", note);
            std::printf("BENCH nc_gdp_state_batch_32l_us %.4f\n", rm_copy.ms * 1000.0);
        } else {
            char note[96];
            std::snprintf(note, sizeof(note), "[n_gdp=%d mis=%zu sab_mm=%llu guards=%d graph3x=ok]",
                          n_gdp, misalign, static_cast<unsigned long long>(mm_sab), ok_guards ? 1 : 0);
            report(tag, ok, e, 0.0, 0.0, note);
        }

        for (int32_t g = 0; g < n_gdp; ++g) {
            CUDA_CHECK(cudaFree(in_dq[g])); CUDA_CHECK(cudaFree(in_dk[g]));
            CUDA_CHECK(cudaFree(in_dv[g])); CUDA_CHECK(cudaFree(in_ds[g]));
            CUDA_CHECK(cudaFree(in_sq[g])); CUDA_CHECK(cudaFree(in_sk[g]));
            CUDA_CHECK(cudaFree(in_sv[g])); CUDA_CHECK(cudaFree(in_ss[g]));
            CUDA_CHECK(cudaFree(in_vq[g])); CUDA_CHECK(cudaFree(in_vk[g]));
            CUDA_CHECK(cudaFree(in_vv[g])); CUDA_CHECK(cudaFree(in_vs[g]));
        }
        CUDA_CHECK(cudaFree(d_dq)); CUDA_CHECK(cudaFree(d_dk)); CUDA_CHECK(cudaFree(d_dv)); CUDA_CHECK(cudaFree(d_ds));
        CUDA_CHECK(cudaFree(d_sq)); CUDA_CHECK(cudaFree(d_sk)); CUDA_CHECK(cudaFree(d_sv)); CUDA_CHECK(cudaFree(d_ss));
        CUDA_CHECK(cudaFree(d_vq)); CUDA_CHECK(cudaFree(d_vk)); CUDA_CHECK(cudaFree(d_vv)); CUDA_CHECK(cudaFree(d_vs));
    };

    // Real NemoChonk dimensions: n_gdp=32, hv=32, dk=128, dv=64, n_hh=3, CONV_S=3.
    run_state_case(32, 1, 5, 32u * 128u * 3u * 2u, 32u * 3u * 128u * 3u * 2u,
                   32u * 3u * 64u * 3u * 2u, 32u * 128u * 64u * 4u,
                   0, true, "nc_gdp_state_batch_32l_conv_s3_roofline");
    // Unaligned tail guard (uint4 + byte tail)
    run_state_case(4, 0, 3, 37u, 113u, 19u, 259u, 0, false, "nc_gdp_state_batch_tail_guard_aligned");
    // Misaligned pointer byte fallback
    run_state_case(4, 1, 7, 37u, 113u, 19u, 259u, 3, false, "nc_gdp_state_batch_tail_guard_misalign3");
}

}  // namespace

int main(int argc, char** argv) {
    nc_proof::parse_quick_arg(argc, argv);
    print_vram_header("test_nc_proofs_gdp");
    test_gdp_generic_and_wy_safe_exp();
    test_gdp_decode_16h_roofline();
    test_gdp_batched_and_verify_dpos();
    test_gdp_prefill_wy_1024();
    test_gdp_prefill_wy_1024_24h();
    test_gdp_state_batch_ops();
    return print_suite_summary("test_nc_proofs_gdp");
}
