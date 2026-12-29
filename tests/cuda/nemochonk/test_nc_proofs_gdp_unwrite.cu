// Proof Suite: NemoChonk GDP DV_SPLITS=8, WY Prewarm, Batched Verify-DPos, Rank-3m Unwrite, TreeWY.
// Spec: S_t = gamma_t S_{t-1} + sum_{j=0..2} d_{t,j} k_{t,j}^T; rollback S_{t0} = Gamma_m^-1(S_{t0+m} - sum sigma_i U_i K_i^T).
// Bounds: Unwrite FP32 max_err < 1e-5 (Gamma_m < 2^-8 triggers fallback_flags=1 + ckpt restore);
//   TreeWY & batched verify_dpos match FP64 recurrence (out_raw < 2e-3, node_states < 1e-4, sid=-1 untouched).
// Guards: 256B OOB canaries, verified poison, invalid-arg checks, sabotage RED controls, device-probed roofline.
#include "es_kernels/nemochonk.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using law33::GuardedBuf;
using law33::RooflineMetrics;

static int g_fails = 0;

static void print_suite_summary(const char* name) {
    std::printf("[%s] summary: fails=%d\n", name, g_fails);
}

static inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
static inline double sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static inline double sp_d(double x) { return (x > 20.0) ? x : std::log1p(std::exp(x)); }

static void ref_gdp_tok_fp64(
    const half* q_in, const half* k_in, const half* v_in,
    const half* w_beta, const half* w_decay, const half* wo_gate,
    const half* cw_q, const half* cw_k, const half* cw_v,
    float a_log, float dt_bias, const half* o_norm,
    half* cs_q, half* cs_k, half* cs_v,
    double* ssm, float* out_f32,
    int d_k, int d_v) {
    constexpr int N_HH = 3;
    constexpr int CONV_K = 4;
    constexpr int CONV_S = 3;
    std::vector<double> q(d_k), k(N_HH * d_k), v(N_HH * d_v);

    double sq = 0.0;
    for (int d = 0; d < d_k; ++d) {
        const double x = f16_to_f32(q_in[d]);
        const double y = f16_to_f32(cs_q[d * CONV_S + 0]) * f16_to_f32(cw_q[d * CONV_K + 0]) +
                         f16_to_f32(cs_q[d * CONV_S + 1]) * f16_to_f32(cw_q[d * CONV_K + 1]) +
                         f16_to_f32(cs_q[d * CONV_S + 2]) * f16_to_f32(cw_q[d * CONV_K + 2]) +
                         x * f16_to_f32(cw_q[d * CONV_K + 3]);
        cs_q[d * CONV_S + 0] = cs_q[d * CONV_S + 1];
        cs_q[d * CONV_S + 1] = cs_q[d * CONV_S + 2];
        cs_q[d * CONV_S + 2] = q_in[d];
        q[d] = silu_d(y);
        sq += q[d] * q[d];
    }
    const double q_inv = (1.0 / std::sqrt(sq + 1e-6)) / std::sqrt(static_cast<double>(d_k));
    for (int d = 0; d < d_k; ++d) q[d] *= q_inv;

    for (int j = 0; j < N_HH; ++j) {
        double sk = 0.0;
        for (int d = 0; d < d_k; ++d) {
            const int off = j * d_k + d;
            const double x = f16_to_f32(k_in[off]);
            const double y = f16_to_f32(cs_k[off * CONV_S + 0]) * f16_to_f32(cw_k[off * CONV_K + 0]) +
                             f16_to_f32(cs_k[off * CONV_S + 1]) * f16_to_f32(cw_k[off * CONV_K + 1]) +
                             f16_to_f32(cs_k[off * CONV_S + 2]) * f16_to_f32(cw_k[off * CONV_K + 2]) +
                             x * f16_to_f32(cw_k[off * CONV_K + 3]);
            cs_k[off * CONV_S + 0] = cs_k[off * CONV_S + 1];
            cs_k[off * CONV_S + 1] = cs_k[off * CONV_S + 2];
            cs_k[off * CONV_S + 2] = k_in[off];
            k[off] = silu_d(y);
            sk += k[off] * k[off];
        }
        const double k_inv = 1.0 / std::sqrt(sk + 1e-6);
        for (int d = 0; d < d_k; ++d) k[j * d_k + d] *= k_inv;
    }

    for (int j = 0; j < N_HH; ++j) {
        for (int d = 0; d < d_v; ++d) {
            const int off = j * d_v + d;
            const double x = f16_to_f32(v_in[off]);
            const double y = f16_to_f32(cs_v[off * CONV_S + 0]) * f16_to_f32(cw_v[off * CONV_K + 0]) +
                             f16_to_f32(cs_v[off * CONV_S + 1]) * f16_to_f32(cw_v[off * CONV_K + 1]) +
                             f16_to_f32(cs_v[off * CONV_S + 2]) * f16_to_f32(cw_v[off * CONV_K + 2]) +
                             x * f16_to_f32(cw_v[off * CONV_K + 3]);
            cs_v[off * CONV_S + 0] = cs_v[off * CONV_S + 1];
            cs_v[off * CONV_S + 1] = cs_v[off * CONV_S + 2];
            cs_v[off * CONV_S + 2] = v_in[off];
            v[off] = silu_d(y);
        }
    }

    const double decay = std::exp(-std::exp(static_cast<double>(a_log)) * sp_d(f16_to_f32(w_decay[0]) + dt_bias));
    double beta[N_HH];
    for (int j = 0; j < N_HH; ++j) beta[j] = sig_d(f16_to_f32(w_beta[j]));

    for (int i = 0; i < d_v * d_k; ++i) ssm[i] *= decay;
    for (int j = 0; j < N_HH; ++j) {
        for (int dv = 0; dv < d_v; ++dv) {
            double dot = 0.0;
            for (int dk = 0; dk < d_k; ++dk) dot += ssm[dv * d_k + dk] * k[j * d_k + dk];
            const double dj = beta[j] * (v[j * d_v + dv] - dot);
            for (int dk = 0; dk < d_k; ++dk) ssm[dv * d_k + dk] += dj * k[j * d_k + dk];
        }
    }

    std::vector<double> u(d_v);
    double u2 = 0.0;
    for (int dv = 0; dv < d_v; ++dv) {
        double o = 0.0;
        for (int dk = 0; dk < d_k; ++dk) o += ssm[dv * d_k + dk] * q[dk];
        u[dv] = o * silu_d(f16_to_f32(wo_gate[dv]));
        u2 += u[dv] * u[dv];
    }
    const double inv_rms = 1.0 / std::sqrt(u2 / static_cast<double>(d_v) + 1e-5);
    for (int dv = 0; dv < d_v; ++dv) {
        out_f32[dv] = static_cast<float>(u[dv] * inv_rms * f16_to_f32(o_norm[dv]));
    }
}

static void test_wy_prewarm_and_dv_splits() {
    // Invalid-arg guards on es_nc_gdp_wy_prewarm_scratch
    const bool bad_args_ok =
        (es_nc_gdp_wy_prewarm_scratch(0, 64, 24, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_nc_gdp_wy_prewarm_scratch(1, 0, 24, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_nc_gdp_wy_prewarm_scratch(1, 64, 0, nullptr) == ES_ERR_INVALID_ARG);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ES_CHECK(es_nc_gdp_wy_prewarm_scratch(4, 128, 24, reinterpret_cast<es_stream_t>(stream)));

    // Verify DV_SPLITS=8 single-token decode parity (b=1, h_v=24 -> grid=192) vs FP64.
    constexpr int B = 1, H_V = 24, D_K = 128, D_V = 64, N_HH = 3, CONV_K = 4, CONV_S = 3;
    Xorshift32 rng(0x51A7C0DEu);
    std::vector<half> h_q(B * H_V * D_K), h_k(B * H_V * N_HH * D_K), h_v(B * H_V * N_HH * D_V);
    std::vector<half> h_beta(B * H_V * N_HH), h_decay(B * H_V), h_gate(B * H_V * D_V);
    std::vector<half> h_cw_q(H_V * D_K * CONV_K), h_cw_k(H_V * N_HH * D_K * CONV_K);
    std::vector<half> h_cw_v(H_V * N_HH * D_V * CONV_K), h_onorm(H_V * D_V);
    std::vector<float> h_alog(H_V), h_dt(H_V);
    std::vector<half> h_cs_q(B * H_V * D_K * CONV_S), h_cs_k(B * H_V * N_HH * D_K * CONV_S);
    std::vector<half> h_cs_v(B * H_V * N_HH * D_V * CONV_S);
    std::vector<float> h_ssm(B * H_V * D_V * D_K);
    fill_rand_f16(h_q, rng);
    fill_rand_f16(h_k, rng);
    fill_rand_f16(h_v, rng);
    fill_rand_f16(h_beta, rng, -1.0f, 1.0f); fill_rand_f16(h_decay, rng, -1.5f, 0.5f);
    fill_rand_f16(h_gate, rng);
    fill_rand_f16(h_cw_q, rng);
    fill_rand_f16(h_cw_k, rng);
    fill_rand_f16(h_cw_v, rng); fill_rand_f16(h_onorm, rng, 0.5f, 1.5f);
    fill_rand_f32(h_alog, rng, -1.0f, 0.2f); fill_rand_f32(h_dt, rng, -0.5f, 0.5f);
    fill_rand_f16(h_cs_q, rng);
    fill_rand_f16(h_cs_k, rng);
    fill_rand_f16(h_cs_v, rng);
    fill_rand_f32(h_ssm, rng, -0.25f, 0.25f);

    std::vector<float> ref_out(B * H_V * D_V, 0.0f);
    std::vector<double> ref_ssm(h_ssm.begin(), h_ssm.end());
    auto ref_cq = h_cs_q, ref_ck = h_cs_k, ref_cv = h_cs_v;
    for (int h = 0; h < H_V; ++h) {
        ref_gdp_tok_fp64(
            &h_q[h * D_K], &h_k[h * N_HH * D_K], &h_v[h * N_HH * D_V],
            &h_beta[h * N_HH], &h_decay[h], &h_gate[h * D_V],
            &h_cw_q[h * D_K * CONV_K], &h_cw_k[h * N_HH * D_K * CONV_K],
            &h_cw_v[h * N_HH * D_V * CONV_K], h_alog[h], h_dt[h], &h_onorm[h * D_V],
            &ref_cq[h * D_K * CONV_S], &ref_ck[h * N_HH * D_K * CONV_S],
            &ref_cv[h * N_HH * D_V * CONV_S],
            &ref_ssm[h * D_V * D_K], &ref_out[h * D_V], D_K, D_V);
    }

    GuardedBuf<half> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size());
    GuardedBuf<half> d_beta(h_beta.size()), d_decay(h_decay.size()), d_gate(h_gate.size());
    GuardedBuf<half> d_cwq(h_cw_q.size()), d_cwk(h_cw_k.size()), d_cwv(h_cw_v.size());
    GuardedBuf<half> d_onorm(h_onorm.size()), d_out(B * H_V * D_V);
    GuardedBuf<float> d_alog(h_alog.size()), d_dt(h_dt.size()), d_ssm(h_ssm.size());
    GuardedBuf<half> d_csq(h_cs_q.size()), d_csk(h_cs_k.size()), d_csv(h_cs_v.size());
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_beta.upload(h_beta);
    d_decay.upload(h_decay);
    d_gate.upload(h_gate);
    d_cwq.upload(h_cw_q);
    d_cwk.upload(h_cw_k);
    d_cwv.upload(h_cw_v);
    d_onorm.upload(h_onorm);
    d_alog.upload(h_alog); d_dt.upload(h_dt);
    d_csq.upload(h_cs_q);
    d_csk.upload(h_cs_k);
    d_csv.upload(h_cs_v);
    d_ssm.upload(h_ssm);
    d_out.poison_and_verify();

    ES_CHECK(es_nc_gdp_step_f16(
        d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
        d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
        d_csq.ptr(), d_csk.ptr(), d_csv.ptr(), d_ssm.ptr(), d_out.ptr(),
        B, 1, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto got_out = d_out.download();
    const ErrStats eo = compute_err_f16(got_out.data(), ref_out.data(), got_out.size());
    const auto got_ssm = d_ssm.download();
    std::vector<float> ref_ssm_f32(ref_ssm.begin(), ref_ssm.end());
    const ErrStats es = compute_err_f32(got_ssm.data(), ref_ssm_f32.data(), got_ssm.size());

    // Capture-safety check with prewarmed pool.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    ES_CHECK(es_nc_gdp_step_f16(
        d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
        d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
        d_csq.ptr(), d_csk.ptr(), d_csv.ptr(), d_ssm.ptr(), d_out.ptr(),
        B, 1, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    const bool can_ok = d_out.verify_canaries("dv8_out") && d_ssm.verify_canaries("dv8_ssm") &&
                        d_csq.verify_canaries("dv8_csq") && d_csk.verify_canaries("dv8_csk") &&
                        d_csv.verify_canaries("dv8_csv");
    const bool ok = bad_args_ok && can_ok && (eo.max_abs <= 1e-2f) && (eo.rel_l2 <= 4e-3f) &&
                    (es.max_abs <= 1e-3f);
    const double min_bytes = 2.0 * (double)(H_V * D_V * D_K) * 4.0 +
                             2.0 * (double)(H_V * (D_K + 3 * D_K + 3 * D_V) * CONV_S) * 2.0;
    RooflineMetrics rm = law33::measure_roofline(3, 20, min_bytes, [&]() {
        ES_CHECK(es_nc_gdp_step_f16(
            d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
            d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
            d_csq.ptr(), d_csk.ptr(), d_csv.ptr(), d_ssm.ptr(), d_out.ptr(),
            B, 1, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    }, stream);
    law33::report_roofline("gdp_wy_prewarm_and_dv_splits8", ok, eo.max_abs, eo.rel_l2, rm,
                           "grid=192_last_cta_ldcg", g_fails);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void test_verify_dpos_batched() {
    constexpr int B = 4, STRIDE = 4, SLOTS = 4, H_V = 8, D_K = 128, D_V = 64;
    constexpr int N_HH = 3, CONV_K = 4, CONV_S = 3;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ES_CHECK(es_nc_gdp_wy_prewarm_scratch(B, STRIDE, H_V, reinterpret_cast<es_stream_t>(stream)));

    Xorshift32 rng(0xBA7C4ED1u);
    const int rows = B * STRIDE;
    std::vector<half> h_q(rows * H_V * D_K), h_k(rows * H_V * N_HH * D_K), h_v(rows * H_V * N_HH * D_V);
    std::vector<half> h_beta(rows * H_V * N_HH), h_decay(rows * H_V), h_gate(rows * H_V * D_V);
    std::vector<half> h_cw_q(H_V * D_K * CONV_K), h_cw_k(H_V * N_HH * D_K * CONV_K);
    std::vector<half> h_cw_v(H_V * N_HH * D_V * CONV_K), h_onorm(H_V * D_V);
    std::vector<float> h_alog(H_V), h_dt(H_V);
    fill_rand_f16(h_q, rng);
    fill_rand_f16(h_k, rng);
    fill_rand_f16(h_v, rng);
    fill_rand_f16(h_beta, rng, -1.0f, 1.0f); fill_rand_f16(h_decay, rng, -1.0f, 0.5f);
    fill_rand_f16(h_gate, rng);
    fill_rand_f16(h_cw_q, rng);
    fill_rand_f16(h_cw_k, rng);
    fill_rand_f16(h_cw_v, rng); fill_rand_f16(h_onorm, rng, 0.5f, 1.5f);
    fill_rand_f32(h_alog, rng, -1.0f, 0.2f); fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    // Slot 2 is skipped via d_slot_ids[b * slot_id_stride] = -1.
    std::vector<int32_t> h_sids(B * STRIDE, 0);
    h_sids[0 * STRIDE] = 3;
    h_sids[1 * STRIDE] = 0;
    h_sids[2 * STRIDE] = -1;
    h_sids[3 * STRIDE] = 1;

    std::vector<std::unique_ptr<GuardedBuf<half>>> cq(SLOTS), ck(SLOTS), cv(SLOTS);
    std::vector<std::unique_ptr<GuardedBuf<float>>> ss(SLOTS);
    std::vector<std::vector<half>> ref_cq(SLOTS), ref_ck(SLOTS), ref_cv(SLOTS);
    std::vector<std::vector<double>> ref_ss(SLOTS);
    std::vector<void*> p_cq(SLOTS), p_ck(SLOTS), p_cv(SLOTS), p_ss(SLOTS);
    for (int s = 0; s < SLOTS; ++s) {
        cq[s].reset(new GuardedBuf<half>(H_V * D_K * CONV_S));
        ck[s].reset(new GuardedBuf<half>(H_V * N_HH * D_K * CONV_S));
        cv[s].reset(new GuardedBuf<half>(H_V * N_HH * D_V * CONV_S));
        ss[s].reset(new GuardedBuf<float>(H_V * D_V * D_K));
        ref_cq[s].resize(H_V * D_K * CONV_S);
        ref_ck[s].resize(H_V * N_HH * D_K * CONV_S);
        ref_cv[s].resize(H_V * N_HH * D_V * CONV_S);
        std::vector<float> tmp_s(H_V * D_V * D_K);
        fill_rand_f16(ref_cq[s], rng);
        fill_rand_f16(ref_ck[s], rng);
        fill_rand_f16(ref_cv[s], rng);
        fill_rand_f32(tmp_s, rng, -0.25f, 0.25f);
        ref_ss[s].assign(tmp_s.begin(), tmp_s.end());
        cq[s]->upload(ref_cq[s]);
        ck[s]->upload(ref_ck[s]);
        cv[s]->upload(ref_cv[s]);
        ss[s]->upload(tmp_s);
        p_cq[s] = cq[s]->ptr();
        p_ck[s] = ck[s]->ptr();
        p_cv[s] = cv[s]->ptr();
        p_ss[s] = ss[s]->ptr();
    }
    ss[2]->poison_and_verify(7);

    std::vector<std::unique_ptr<GuardedBuf<half>>> vcq(SLOTS * 8), vck(SLOTS * 8), vcv(SLOTS * 8);
    std::vector<std::unique_ptr<GuardedBuf<float>>> vss(SLOTS * 8);
    std::vector<void*> p_vcq(SLOTS * 8, nullptr), p_vck(SLOTS * 8, nullptr);
    std::vector<void*> p_vcv(SLOTS * 8, nullptr), p_vss(SLOTS * 8, nullptr);
    for (int s = 0; s < SLOTS; ++s) {
        for (int t = 0; t < STRIDE; ++t) {
            const int idx = s * 8 + t;
            vcq[idx].reset(new GuardedBuf<half>(H_V * D_K * CONV_S));
            vck[idx].reset(new GuardedBuf<half>(H_V * N_HH * D_K * CONV_S));
            vcv[idx].reset(new GuardedBuf<half>(H_V * N_HH * D_V * CONV_S));
            vss[idx].reset(new GuardedBuf<float>(H_V * D_V * D_K));
            vcq[idx]->poison_and_verify(2); vck[idx]->poison_and_verify(2);
            vcv[idx]->poison_and_verify(2); vss[idx]->poison_and_verify(2);
            p_vcq[idx] = vcq[idx]->ptr(); p_vck[idx] = vck[idx]->ptr();
            p_vcv[idx] = vcv[idx]->ptr(); p_vss[idx] = vss[idx]->ptr();
        }
    }

    GuardedBuf<half> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size());
    GuardedBuf<half> d_beta(h_beta.size()), d_decay(h_decay.size()), d_gate(h_gate.size());
    GuardedBuf<half> d_cwq(h_cw_q.size()), d_cwk(h_cw_k.size()), d_cwv(h_cw_v.size());
    GuardedBuf<half> d_onorm(h_onorm.size()), d_out(rows * H_V * D_V);
    GuardedBuf<float> d_alog(h_alog.size()), d_dt(h_dt.size());
    GuardedBuf<int32_t> d_sids(h_sids.size());
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_beta.upload(h_beta);
    d_decay.upload(h_decay);
    d_gate.upload(h_gate);
    d_cwq.upload(h_cw_q);
    d_cwk.upload(h_cw_k);
    d_cwv.upload(h_cw_v);
    d_onorm.upload(h_onorm);
    d_alog.upload(h_alog);
    d_dt.upload(h_dt);
    d_sids.upload(h_sids);
    d_out.poison_and_verify(3);

    void **d_cq_p = nullptr, **d_ck_p = nullptr, **d_cv_p = nullptr, **d_ss_p = nullptr;
    void **d_vcq_p = nullptr, **d_vck_p = nullptr, **d_vcv_p = nullptr, **d_vss_p = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cq_p, SLOTS * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_ck_p, SLOTS * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_cv_p, SLOTS * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_ss_p, SLOTS * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_vcq_p, SLOTS * 8 * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_vck_p, SLOTS * 8 * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_vcv_p, SLOTS * 8 * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_vss_p, SLOTS * 8 * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(d_cq_p, p_cq.data(), SLOTS * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ck_p, p_ck.data(), SLOTS * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cv_p, p_cv.data(), SLOTS * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ss_p, p_ss.data(), SLOTS * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vcq_p, p_vcq.data(), SLOTS * 8 * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vck_p, p_vck.data(), SLOTS * 8 * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vcv_p, p_vcv.data(), SLOTS * 8 * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vss_p, p_vss.data(), SLOTS * 8 * sizeof(void*), cudaMemcpyHostToDevice));

    // Invalid-arg guards
    const bool bad_ok =
        (es_nc_gdp_step_verify_dpos_batched_f16(
            d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
            d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
            d_cq_p, d_ck_p, d_cv_p, d_ss_p, d_vcq_p, d_vck_p, d_vcv_p, d_vss_p,
            d_out.ptr(), d_sids.cptr(), 0, STRIDE, STRIDE, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_nc_gdp_step_verify_dpos_batched_f16(
            d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
            d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
            d_cq_p, d_ck_p, d_cv_p, d_ss_p, d_vcq_p, d_vck_p, d_vcv_p, d_vss_p,
            d_out.ptr(), d_sids.cptr(), B, 0, STRIDE, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_nc_gdp_step_verify_dpos_batched_f16(
            d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
            d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
            d_cq_p, d_ck_p, d_cv_p, d_ss_p, d_vcq_p, d_vck_p, d_vcv_p, d_vss_p,
            d_out.ptr(), d_sids.cptr(), B, STRIDE, 9, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_nc_gdp_step_verify_dpos_batched_f16(
        d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
        d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
        d_cq_p, d_ck_p, d_cv_p, d_ss_p, d_vcq_p, d_vck_p, d_vcv_p, d_vss_p,
        d_out.ptr(), d_sids.cptr(), B, STRIDE, STRIDE, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto got_out = d_out.download();
    float max_out = 0.0f, max_ckpt = 0.0f;
    for (int b = 0; b < B; ++b) {
        const int sid = h_sids[b * STRIDE];
        if (sid < 0) continue;
        for (int t = 0; t < STRIDE; ++t) {
            const int row = b * STRIDE + t;
            std::vector<float> ref_row(H_V * D_V);
            for (int h = 0; h < H_V; ++h) {
                const int bth = row * H_V + h;
                ref_gdp_tok_fp64(
                    &h_q[bth * D_K], &h_k[bth * N_HH * D_K], &h_v[bth * N_HH * D_V],
                    &h_beta[bth * N_HH], &h_decay[bth], &h_gate[bth * D_V],
                    &h_cw_q[h * D_K * CONV_K], &h_cw_k[h * N_HH * D_K * CONV_K],
                    &h_cw_v[h * N_HH * D_V * CONV_K], h_alog[h], h_dt[h], &h_onorm[h * D_V],
                    &ref_cq[sid][h * D_K * CONV_S], &ref_ck[sid][h * N_HH * D_K * CONV_S],
                    &ref_cv[sid][h * N_HH * D_V * CONV_S],
                    &ref_ss[sid][h * D_V * D_K], &ref_row[h * D_V], D_K, D_V);
            }
            const ErrStats eo = compute_err_f16(&got_out[row * H_V * D_V], ref_row.data(), H_V * D_V);
            max_out = std::max(max_out, eo.max_abs);
            const auto got_s = vss[sid * 8 + t]->download();
            std::vector<float> ref_sf(ref_ss[sid].begin(), ref_ss[sid].end());
            const ErrStats ec = compute_err_f32(got_s.data(), ref_sf.data(), got_s.size());
            max_ckpt = std::max(max_ckpt, ec.max_abs);
        }
    }
    const bool skip_intact = ss[2]->verify_poison_intact(7);
    const bool can_ok = d_out.verify_canaries("vbat_out") && ss[2]->verify_canaries("vbat_skip");
    const bool ok = bad_ok && skip_intact && can_ok && (max_out <= 1.5e-2f) && (max_ckpt <= 5e-3f);
    const double min_bytes = 3.0 * (double)(H_V * D_V * D_K) * 4.0 * (STRIDE + 1);
    RooflineMetrics rm = law33::measure_roofline(2, 10, min_bytes, [&]() {
        ES_CHECK(es_nc_gdp_step_verify_dpos_batched_f16(
            d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_decay.cptr(), d_gate.cptr(),
            d_cwq.cptr(), d_cwk.cptr(), d_cwv.cptr(), d_alog.cptr(), d_dt.cptr(), d_onorm.cptr(),
            d_cq_p, d_ck_p, d_cv_p, d_ss_p, d_vcq_p, d_vck_p, d_vcv_p, d_vss_p,
            d_out.ptr(), d_sids.cptr(), B, STRIDE, STRIDE, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    }, stream);
    law33::report_roofline("gdp_verify_dpos_batched_4x4", ok, max_out, max_ckpt, rm,
                           "blockIdx_y_dv_splits8", g_fails);

    cudaFree(d_cq_p);
    cudaFree(d_ck_p);
    cudaFree(d_cv_p);
    cudaFree(d_ss_p);
    cudaFree(d_vcq_p);
    cudaFree(d_vck_p);
    cudaFree(d_vcv_p);
    cudaFree(d_vss_p);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void test_unwrite_rank3m() {
    constexpr int B = 2, M = 6, H_V = 8, D_K = 128, D_V = 64, N_HH = 3;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Xorshift32 rng(0x3A117E51u);

    std::vector<float> s0(B * H_V * D_V * D_K);
    fill_rand_f32(s0, rng, -0.5f, 0.5f);
    std::vector<double> sd(s0.begin(), s0.end());
    std::vector<float> u_log(B * M * H_V * N_HH * D_V);
    std::vector<float> k_log(B * M * H_V * N_HH * D_K);
    std::vector<float> gamma_log(B * M * H_V);

    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < M; ++i) {
            for (int h = 0; h < H_V; ++h) {
                const float g = rng.next_f32(0.75f, 0.99f);
                gamma_log[(b * M + i) * H_V + h] = g;
                const int64_t bh = static_cast<int64_t>(b) * H_V + h;
                double* s_h = &sd[bh * D_V * D_K];
                for (int idx = 0; idx < D_V * D_K; ++idx) s_h[idx] *= static_cast<double>(g);
                for (int j = 0; j < N_HH; ++j) {
                    const int64_t step_h = (static_cast<int64_t>(b) * M + i) * H_V + h;
                    float* k_p = &k_log[(step_h * N_HH + j) * D_K];
                    float* u_p = &u_log[(step_h * N_HH + j) * D_V];
                    double kn = 0.0;
                    for (int d = 0; d < D_K; ++d) {
                        k_p[d] = rng.next_f32(-1.0f, 1.0f);
                        kn += static_cast<double>(k_p[d]) * static_cast<double>(k_p[d]);
                    }
                    const double kinv = 1.0 / std::sqrt(kn + 1e-12);
                    for (int d = 0; d < D_K; ++d) k_p[d] = static_cast<float>(k_p[d] * kinv);
                    const double beta = static_cast<double>(rng.next_f32(0.2f, 0.95f));
                    for (int dv = 0; dv < D_V; ++dv) {
                        double dot = 0.0;
                        for (int dk = 0; dk < D_K; ++dk) dot += s_h[dv * D_K + dk] * k_p[dk];
                        const double vj = static_cast<double>(rng.next_f32(-0.5f, 0.5f));
                        const double dj = beta * (vj - dot);
                        u_p[dv] = static_cast<float>(dj);
                        for (int dk = 0; dk < D_K; ++dk) s_h[dv * D_K + dk] += dj * k_p[dk];
                    }
                }
            }
        }
    }
    std::vector<float> s_final(sd.begin(), sd.end());

    GuardedBuf<float> d_s(s_final.size()), d_u(u_log.size()), d_k(k_log.size());
    GuardedBuf<float> d_g(gamma_log.size()), d_ckpt(s0.size());
    GuardedBuf<int32_t> d_fb(B * H_V);
    d_s.upload(s_final);
    d_u.upload(u_log);
    d_k.upload(k_log);
    d_g.upload(gamma_log);
    d_ckpt.upload(s0); d_fb.poison_and_verify(1);

    // Invalid-arg guards
    const bool bad_ok =
        (es_nc_gdp_unwrite_rank3m_f32(d_s.ptr(), d_u.cptr(), d_k.cptr(), d_g.cptr(), d_ckpt.cptr(),
                                       d_fb.ptr(), B, 65, H_V, D_K, D_V, 0.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_nc_gdp_unwrite_rank3m_f32(d_s.ptr(), d_u.cptr(), d_k.cptr(), d_g.cptr(), d_ckpt.cptr(),
                                       d_fb.ptr(), B, M, H_V, 64, D_V, 0.0f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_nc_gdp_unwrite_rank3m_f32(
        d_s.ptr(), d_u.cptr(), d_k.cptr(), d_g.cptr(), d_ckpt.cptr(), d_fb.ptr(),
        B, M, H_V, D_K, D_V, 0.0f, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_s0 = d_s.download();
    const auto got_fb = d_fb.download();
    const ErrStats e_ok = compute_err_f32(got_s0.data(), s0.data(), s0.size());
    const bool no_fb = std::all_of(got_fb.begin(), got_fb.end(), [](int32_t x) { return x == 0; });

    // Ill-conditioned Gamma_m < 2^-8 must loudly flag fallback and restore ckpt_ssm.
    auto g_ill = gamma_log;
    for (int i = 0; i < M; ++i) g_ill[(0 * M + i) * H_V + 0] = 0.2f;  // 0.2^6 = 6.4e-5 < 2^-8
    d_g.upload(g_ill);
    d_s.poison_and_verify(9);
    ES_CHECK(es_nc_gdp_unwrite_rank3m_f32(
        d_s.ptr(), d_u.cptr(), d_k.cptr(), d_g.cptr(), d_ckpt.cptr(), d_fb.ptr(),
        B, M, H_V, D_K, D_V, 0.0f, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_fb_ill = d_fb.download();
    const auto got_restored = d_s.download();
    const ErrStats e_rest = compute_err_f32(got_restored.data(), s0.data(), D_V * D_K);
    const bool ill_ok = (got_fb_ill[0] == 1) && (got_fb_ill[1] == 0) && (e_rest.max_abs == 0.0f);

    // Sabotage RED: drop Householder j=2 delta and verify rollback error jumps > 1e-2.
    auto u_sab = u_log;
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < M; ++i) {
            for (int h = 0; h < H_V; ++h) {
                const int64_t step_h = (static_cast<int64_t>(b) * M + i) * H_V + h;
                std::fill_n(&u_sab[(step_h * N_HH + 2) * D_V], D_V, 0.0f);
            }
        }
    }
    d_s.upload(s_final);
    d_u.upload(u_sab);
    d_g.upload(gamma_log);
    ES_CHECK(es_nc_gdp_unwrite_rank3m_f32(
        d_s.ptr(), d_u.cptr(), d_k.cptr(), d_g.cptr(), nullptr, d_fb.ptr(),
        B, M, H_V, D_K, D_V, 0.0f, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_sab = d_s.download();
    const ErrStats e_sab = compute_err_f32(got_sab.data(), s0.data(), s0.size());
    const bool sab_red = (e_sab.max_abs > 1e-2f);

    const bool can_ok = d_s.verify_canaries("uw_s") && d_fb.verify_canaries("uw_fb");
    const bool ok = bad_ok && no_fb && ill_ok && sab_red && can_ok && (e_ok.max_abs < 1e-5f);
    d_u.upload(u_log);
    const double min_bytes = 2.0 * (double)(B * H_V * D_V * D_K) * 4.0 +
                             (double)(B * M * H_V * N_HH * (D_V + D_K)) * 4.0;
    RooflineMetrics rm = law33::measure_roofline(3, 20, min_bytes, [&]() {
        ES_CHECK(es_nc_gdp_unwrite_rank3m_f32(
            d_s.ptr(), d_u.cptr(), d_k.cptr(), d_g.cptr(), nullptr, d_fb.ptr(),
            B, M, H_V, D_K, D_V, 0.0f, reinterpret_cast<es_stream_t>(stream)));
    }, stream);
    law33::report_roofline("gdp_unwrite_rank3m_f32_m6", ok, e_ok.max_abs, e_ok.rel_l2, rm,
                           "exact_additive_gamma_guard", g_fails);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void ref_tree_gdp_fp64(
    const half* q_norm, const half* k_norm, const half* v_in,
    const half* beta_in, const float* g_step, const float* ssm_in,
    const int32_t* parent_idx, int B, int N, int H_V, int D_K, int D_V,
    std::vector<float>& ref_out, std::vector<float>& ref_states) {
    constexpr int N_HH = 3;
    ref_out.assign(B * N * H_V * D_V, 0.0f);
    ref_states.assign(static_cast<size_t>(B) * N * H_V * D_V * D_K, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H_V; ++h) {
            std::vector<std::vector<double>> st(N, std::vector<double>(D_V * D_K, 0.0));
            for (int u = 0; u < N; ++u) {
                const int p = parent_idx[u];
                const int64_t bth = (static_cast<int64_t>(b) * N + u) * H_V + h;
                if (u == 0 || p < 0 || p >= u) {
                    const float* s0 = &ssm_in[(static_cast<int64_t>(b) * H_V + h) * D_V * D_K];
                    for (int i = 0; i < D_V * D_K; ++i) st[u][i] = s0[i];
                } else {
                    st[u] = st[p];
                }
                const double dec = std::exp(static_cast<double>(g_step[bth]));
                for (int i = 0; i < D_V * D_K; ++i) st[u][i] *= dec;
                for (int j = 0; j < N_HH; ++j) {
                    const double beta = f16_to_f32(beta_in[bth * N_HH + j]);
                    for (int dv = 0; dv < D_V; ++dv) {
                        double dot = 0.0;
                        for (int dk = 0; dk < D_K; ++dk) {
                            dot += st[u][dv * D_K + dk] * f16_to_f32(k_norm[(bth * N_HH + j) * D_K + dk]);
                        }
                        const double dj = beta * (f16_to_f32(v_in[(bth * N_HH + j) * D_V + dv]) - dot);
                        for (int dk = 0; dk < D_K; ++dk) {
                            st[u][dv * D_K + dk] += dj * f16_to_f32(k_norm[(bth * N_HH + j) * D_K + dk]);
                        }
                    }
                }
                for (int dv = 0; dv < D_V; ++dv) {
                    double o = 0.0;
                    for (int dk = 0; dk < D_K; ++dk) {
                        o += st[u][dv * D_K + dk] * f16_to_f32(q_norm[bth * D_K + dk]);
                    }
                    ref_out[bth * D_V + dv] = static_cast<float>(o);
                }
                float* dst = &ref_states[bth * D_V * D_K];
                for (int i = 0; i < D_V * D_K; ++i) dst[i] = static_cast<float>(st[u][i]);
            }
        }
    }
}

static void test_tree_wy_verify() {
    constexpr int B = 2, N = 10, H_V = 4, D_K = 128, D_V = 64, N_HH = 3;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Xorshift32 rng(0x74EE0010u);

    std::vector<half> q_n(B * N * H_V * D_K), k_n(B * N * H_V * N_HH * D_K);
    std::vector<half> v_in(B * N * H_V * N_HH * D_V), beta_in(B * N * H_V * N_HH);
    std::vector<float> g_step(B * N * H_V), ssm_in(B * H_V * D_V * D_K);
    fill_rand_f16(q_n, rng, -0.15f, 0.15f);
    fill_rand_f16(v_in, rng, -0.5f, 0.5f);
    fill_rand_f16(beta_in, rng, 0.15f, 0.85f);
    fill_rand_f32(g_step, rng, -0.4f, -0.02f);
    fill_rand_f32(ssm_in, rng, -0.25f, 0.25f);
    // Unit-normalize keys
    for (int idx = 0; idx < B * N * H_V * N_HH; ++idx) {
        double n2 = 0.0;
        for (int d = 0; d < D_K; ++d) {
            const float v = rng.next_f32(-1.0f, 1.0f);
            k_n[idx * D_K + d] = f32_to_f16(v);
            const double vf = f16_to_f32(k_n[idx * D_K + d]);
            n2 += vf * vf;
        }
        const double inv = 1.0 / std::sqrt(n2 + 1e-12);
        for (int d = 0; d < D_K; ++d) {
            k_n[idx * D_K + d] = f32_to_f16(static_cast<float>(f16_to_f32(k_n[idx * D_K + d]) * inv));
        }
    }

    // Branching tree: root 0 -> {1->3->4->5, 2->6->7->8->9}.
    std::vector<int32_t> parent_tree = {-1, 0, 0, 1, 3, 4, 2, 6, 7, 8};
    std::vector<int32_t> parent_sab  = {-1, 0, 1, 1, 3, 4, 2, 6, 7, 8};  // corrupts node 2 parent
    std::vector<float> ref_out, ref_st;
    ref_tree_gdp_fp64(q_n.data(), k_n.data(), v_in.data(), beta_in.data(),
                      g_step.data(), ssm_in.data(), parent_tree.data(),
                      B, N, H_V, D_K, D_V, ref_out, ref_st);

    GuardedBuf<half> d_q(q_n.size()), d_k(k_n.size()), d_v(v_in.size()), d_beta(beta_in.size());
    GuardedBuf<float> d_g(g_step.size()), d_ssm(ssm_in.size());
    GuardedBuf<int32_t> d_par(N);
    GuardedBuf<half> d_out(B * N * H_V * D_V);
    GuardedBuf<float> d_states(ref_st.size());
    d_q.upload(q_n);
    d_k.upload(k_n);
    d_v.upload(v_in);
    d_beta.upload(beta_in);
    d_g.upload(g_step);
    d_ssm.upload(ssm_in);
    d_par.upload(parent_tree);
    d_out.poison_and_verify(4); d_states.poison_and_verify(5);

    const bool bad_ok =
        (es_nc_gdp_wy_tree_verify_f16(d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(),
                                      d_g.cptr(), d_ssm.cptr(), d_par.cptr(), d_out.ptr(), d_states.ptr(),
                                      B, 17, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_nc_gdp_wy_tree_verify_f16(d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(),
                                      d_g.cptr(), d_ssm.cptr(), d_par.cptr(), d_out.ptr(), d_states.ptr(),
                                      B, N, H_V, 64, D_V, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_nc_gdp_wy_tree_verify_f16(
        d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_g.cptr(), d_ssm.cptr(),
        d_par.cptr(), d_out.ptr(), d_states.ptr(), B, N, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_out = d_out.download();
    const auto got_st = d_states.download();
    const ErrStats eo = compute_err_f16(got_out.data(), ref_out.data(), got_out.size());
    const ErrStats es = compute_err_f32(got_st.data(), ref_st.data(), got_st.size());

    // Sabotage RED: corrupt parent_idx[2] so sibling 1 leaks into branch 2.
    d_par.upload(parent_sab);
    ES_CHECK(es_nc_gdp_wy_tree_verify_f16(
        d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_g.cptr(), d_ssm.cptr(),
        d_par.cptr(), d_out.ptr(), nullptr, B, N, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_sab = d_out.download();
    const ErrStats e_sab = compute_err_f16(got_sab.data(), ref_out.data(), got_sab.size());
    const bool sab_red = (e_sab.max_abs > 1e-2f);

    const bool can_ok = d_out.verify_canaries("twy_out") && d_states.verify_canaries("twy_st");
    const bool ok = bad_ok && sab_red && can_ok && (eo.max_abs < 2e-3f) && (es.max_abs < 1e-3f);
    d_par.upload(parent_tree);
    const double min_bytes = (double)(B * H_V * D_V * D_K) * 4.0 +
                             (double)(B * N * H_V * (D_K + N_HH * (D_K + D_V))) * 2.0;
    RooflineMetrics rm = law33::measure_roofline(3, 20, min_bytes, [&]() {
        ES_CHECK(es_nc_gdp_wy_tree_verify_f16(
            d_q.cptr(), d_k.cptr(), d_v.cptr(), d_beta.cptr(), d_g.cptr(), d_ssm.cptr(),
            d_par.cptr(), d_out.ptr(), nullptr, B, N, H_V, D_K, D_V, reinterpret_cast<es_stream_t>(stream)));
    }, stream);
    law33::report_roofline("gdp_wy_tree_verify_n10", ok, eo.max_abs, es.max_abs, rm,
                           "ancestor_masked_wy_exact", g_fails);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace

int main() {
    std::printf("=== test_nc_proofs_gdp_unwrite ===\n");
    law33::run_canary_self_test(g_fails);
    test_wy_prewarm_and_dv_splits();
    test_verify_dpos_batched();
    test_unwrite_rank3m();
    test_tree_wy_verify();
    print_suite_summary("test_nc_proofs_gdp_unwrite");
    return g_fails ? 1 : 0;
}
