// Domain Proof Suite: NemoChonk Ops & Router — nc_ops.cu
//
// Mathematical spec:
//   - layernorm_bias: y = ((x - mean(x)) / sqrt(var(x) + eps)) * w + b (safe in-place x == out)
//   - wide_res_{init,read_rmsnorm,write,write_read_rmsnorm,write_read_shortcut_rmsnorm}: gated residual streams R=3/R=4
//     with w_s = 2*sig(wl[s]), r_s = 1 - max_forget*sig(-rl[s]), read = sig(rdl[s]), optional RMSNorm
//   - embed_lookup_int8_w32 / gemv_int8_w32: int8 group-32 scale dot product (decode + prefill)
//   - clamped_squared_relu(x, s): (x > 0) ? (s * tanh(x / s))^2 : 0; host requires scale > 0 (!NaN)
//   - router_norm_sigmoid_topk: p_e = sigmoid(dot(x, gate[e]) + bias[e]), top-k selects
//     highest finite p_e rejecting NaNs on both E >= 64 fast path and E < 64 fallback.
//
// Analytical error-bound derivation:
//   - In-place layernorm_bias bit-exact vs out-of-place (max_abs == 0.0); max_abs <= 5e-3, rel_l2 <= 1e-3 vs FP64.
//   - wide_res_*: FP16 state/io, FP32 gates/RMSNorm -> max_abs <= 5e-3, rel_l2 <= 2e-3 vs FP64;
//     fused write_read_rmsnorm matches unfused write + read_rmsnorm within FP16 rounding (<= 5e-3, 2e-3).
//   - embed_lookup_int8_w32 exact to FP16 rounding (max_abs == 0.0) across rows > 65,535.
//   - gemv_int8_w32: int8 weights * FP16 group-32 scales, k=3072 -> max_abs <= 5e-2, rel_l2 <= 2e-3 vs FP64.
//
// Adversarial invariants:
//   - Law 33 canary poison + 1-byte tail sabotage self-test fires RED.
//   - rows = 70,000 tests gridDim.y > 65,535 swap; grid_y > 65,535 returns ES_ERR_INVALID_ARG.
//   - 2B-misaligned wide_res and gemv_int8_w32 pointers exercise scalar fallbacks cleanly.
//   - 4 concurrent non-blocking streams isolate router scratch (Bug #14).
//   - NaN router biases rejected on both E=128 and fallback E=63 (Bug #19).
//   - NaN input to clamped_squared_relu outputs 0.0; NaN scale returns ES_ERR_INVALID_ARG
//     leaving output poison and canaries intact (Bug #17, nc_ops.cu:1379).
//
// Roofline formula (device-probed memory bandwidth roof):
//   layernorm_bias (rows=16, dim=3072): min_bytes = (rows*dim*2 + dim*2) * 2.
//   wide_res (rows=16, R=3, dim=3072): state R/W + u/out/norm_w bytes.
//   gemv_int8_w32 (rows in {1,64}, k=3072, n=1024): weight_i8 + scales_f16 + x + y.

#include "es_kernels/nemochonk.h"
#include "nc_proof_common.cuh"

namespace {

using namespace nc_proof;

static void test_layernorm_inplace() {
    Rng rng(5005);
    const int32_t rows = 16;
    const int32_t dim = 3072;
    const float eps = 1e-5f;

    std::vector<half> hx(rows * dim), hw(dim), hb(dim);
    for (auto& v : hx) v = f32_to_h(rng.uniform(-2.0f, 2.0f));
    for (auto& v : hw) v = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& v : hb) v = f32_to_h(rng.uniform(-0.5f, 0.5f));

    std::vector<double> ref(rows * dim);
    for (int32_t r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (int32_t d = 0; d < dim; ++d) mean += h_to_d(hx[r * dim + d]);
        mean /= static_cast<double>(dim);
        double var = 0.0;
        for (int32_t d = 0; d < dim; ++d) {
            const double df = h_to_d(hx[r * dim + d]) - mean;
            var += df * df;
        }
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps));
        for (int32_t d = 0; d < dim; ++d) {
            ref[r * dim + d] = (h_to_d(hx[r * dim + d]) - mean) * inv * h_to_d(hw[d]) + h_to_d(hb[d]);
        }
    }

    GuardedBuf<half> gx_oop(rows * dim), gx_ip(rows * dim), gw(dim), gb(dim), gout_oop(rows * dim);
    gx_oop.upload(hx);
    gx_ip.upload(hx);
    gw.upload(hw);
    gb.upload(hb);
    gout_oop.poison_and_verify();

    ES_CHECK(es_nc_layernorm_bias_f16(gx_oop.cptr(), gw.cptr(), gb.cptr(), gout_oop.ptr(),
                                      rows, dim, eps, nullptr));
    ES_CHECK(es_nc_layernorm_bias_f16(gx_ip.cptr(), gw.cptr(), gb.cptr(), gx_ip.ptr(),
                                      rows, dim, eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto oop = gout_oop.download();
    auto ip = gx_ip.download();
    Err e_bit = compare_f16_bits(ip, oop);
    Err e_ref = compare_f16_vs_f64(ip, ref);
    bool cok = gout_oop.verify_canaries("ln_oop") && gx_ip.verify_canaries("ln_inplace");
    const double min_bytes = static_cast<double>(rows * dim * 2 + dim * 2) * 2.0;
    RooflineMetrics rm = measure_roofline(10, 100, min_bytes, [&]() {
        ES_CHECK(es_nc_layernorm_bias_f16(gx_oop.cptr(), gw.cptr(), gb.cptr(), gout_oop.ptr(),
                                          rows, dim, eps, nullptr));
    });
    char note[80];
    std::snprintf(note, sizeof(note), "vs_f64 max_abs=%.4g rel_l2=%.4g", e_ref.max_abs, e_ref.rel_l2);
    report_roofline("bug5_layernorm_bias_inplace_bit_exact",
                    cok && !e_bit.has_nan_inf && e_bit.max_abs == 0.0 &&
                        e_ref.max_abs <= 5e-3 && e_ref.rel_l2 <= 1e-3,
                    e_bit, 0.0, 0.0, rm, "208KB L2-hot/16-CTA launch-bound", note);
}

static void test_grid_dim_70000_rows() {
    Rng rng(7007);
    const int32_t rows = 70000;
    const int32_t dim = 128;
    const int32_t vocab = 64;
    const int32_t groups = dim / 32;

    std::vector<int32_t> tids(rows);
    for (int32_t r = 0; r < rows; ++r) tids[r] = rng.randint(0, vocab);
    std::vector<int8_t> wi8(vocab * dim);
    std::vector<half> sc(vocab * groups);
    for (auto& v : wi8) v = static_cast<int8_t>(rng.randint(-120, 121));
    for (auto& v : sc) v = f32_to_h(rng.uniform(0.01f, 0.25f));

    GuardedBuf<int32_t> gtids(rows);
    GuardedBuf<int8_t> gwi8(wi8.size());
    GuardedBuf<half> gsc(sc.size()), gout(static_cast<size_t>(rows) * dim);
    gtids.upload(tids);
    gwi8.upload(wi8);
    gsc.upload(sc);
    gout.poison_and_verify();

    ES_CHECK(es_nc_embed_lookup_int8_w32_f16(
        gtids.cptr(), gwi8.cptr(), gsc.cptr(), gout.ptr(), rows, dim, vocab, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto got = gout.download();
    bool cok = gout.verify_canaries("embed_70k");
    const int32_t check_rows[3] = {0, 65535, 69999};
    Err e;
    for (int32_t cr : check_rows) {
        const int32_t tid = tids[cr];
        for (int32_t d = 0; d < dim; ++d) {
            const float expected = static_cast<float>(wi8[tid * dim + d]) *
                                   __half2float(sc[tid * groups + (d >> 5)]);
            const float got_f = __half2float(got[static_cast<size_t>(cr) * dim + d]);
            const double diff = std::fabs(static_cast<double>(got_f - __half2float(f32_to_h(expected))));
            if (diff > e.max_abs) e.max_abs = diff;
        }
    }
    es_status_t st_oob = es_nc_wide_res_init_f16(gout.cptr(), gout.ptr(), 1, 1, 65536 * 256, nullptr);
    bool neg_ok = (st_oob == ES_ERR_INVALID_ARG);
    report("bug11_grid_rows_70000_embed_lookup",
           cok && neg_ok && e.max_abs == 0.0, e, 0.0, 0.0,
           "[rows=0,65535,69999 exact; grid_y>65535 rejected]");
}

static void test_router_and_clamped_sq_relu() {
    Rng rng(9009);

    // (a) Concurrent 4-stream router scratch isolation
    {
        constexpr int kStreams = 4;
        cudaStream_t streams[kStreams];
        for (int s = 0; s < kStreams; ++s) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking));
        }

        const int32_t rows = 2, hidden = 256, experts = 128, topk = 8;
        std::vector<std::unique_ptr<GuardedBuf<half>>> gx, gg;
        std::vector<std::unique_ptr<GuardedBuf<int32_t>>> gi_ref, gi_par;
        std::vector<std::unique_ptr<GuardedBuf<float>>> gw_ref, gw_par;
        std::vector<std::vector<int32_t>> bi(kStreams);
        std::vector<std::vector<float>> bw(kStreams);

        for (int s = 0; s < kStreams; ++s) {
            std::vector<half> hx(rows * hidden), hg(experts * hidden);
            for (auto& v : hx) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
            for (auto& v : hg) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
            gx.emplace_back(new GuardedBuf<half>(hx.size()));
            gg.emplace_back(new GuardedBuf<half>(hg.size()));
            gi_ref.emplace_back(new GuardedBuf<int32_t>(rows * topk));
            gw_ref.emplace_back(new GuardedBuf<float>(rows * topk));
            gi_par.emplace_back(new GuardedBuf<int32_t>(rows * topk));
            gw_par.emplace_back(new GuardedBuf<float>(rows * topk));
            gx[s]->upload(hx); gg[s]->upload(hg);
            ES_CHECK(es_nc_router_norm_sigmoid_topk_f32(
                gx[s]->cptr(), gg[s]->cptr(), nullptr, gi_ref[s]->ptr(), gw_ref[s]->ptr(),
                rows, hidden, experts, topk, 1.0f, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            bi[s] = gi_ref[s]->download();
            bw[s] = gw_ref[s]->download();
        }

        int id_mismatch = 0;
        double max_w_diff = 0.0;
        bool cok = true;
        for (int iter = 0; iter < 8; ++iter) {
            for (int s = 0; s < kStreams; ++s) {
                gi_par[s]->poison_and_verify();
                gw_par[s]->poison_and_verify();
            }
            for (int s = 0; s < kStreams; ++s) {
                ES_CHECK(es_nc_router_norm_sigmoid_topk_f32(
                    gx[s]->cptr(), gg[s]->cptr(), nullptr, gi_par[s]->ptr(), gw_par[s]->ptr(),
                    rows, hidden, experts, topk, 1.0f, reinterpret_cast<es_stream_t>(streams[s])));
            }
            for (int s = 0; s < kStreams; ++s) CUDA_CHECK(cudaStreamSynchronize(streams[s]));
            for (int s = 0; s < kStreams; ++s) {
                auto gi = gi_par[s]->download();
                auto gw = gw_par[s]->download();
                for (size_t i = 0; i < gi.size(); ++i) {
                    if (gi[i] != bi[s][i]) ++id_mismatch;
                    const double d = std::fabs(static_cast<double>(gw[i] - bw[s][i]));
                    if (d > max_w_diff) max_w_diff = d;
                }
                cok = cok && gi_par[s]->verify_canaries("ms_router_i") &&
                      gw_par[s]->verify_canaries("ms_router_w");
            }
        }
        Err e;
        e.max_abs = max_w_diff;
        char extra[96];
        std::snprintf(extra, sizeof(extra), "[4 streams, 8x, id_mismatch=%d]", id_mismatch);
        report("bug14_multistream_router_isolation",
               cok && id_mismatch == 0 && max_w_diff == 0.0, e, 0.0, 0.0, extra);

        for (int s = 0; s < kStreams; ++s) CUDA_CHECK(cudaStreamDestroy(streams[s]));
    }

    // (b) nc_router_topk_only_f32_kernel (E=128) NaN rejection
    {
        const int32_t hidden = 128, experts = 128, topk = 8;
        std::vector<half> hx(hidden), hg(experts * hidden);
        std::vector<float> hb(experts, 0.0f);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& v : hg) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        hb[0] = std::numeric_limits<float>::quiet_NaN();
        hb[17] = std::numeric_limits<float>::quiet_NaN();
        hb[64] = std::numeric_limits<float>::quiet_NaN();

        GuardedBuf<half> gx(hidden), gg(hg.size());
        GuardedBuf<float> gb(experts), gw(topk);
        GuardedBuf<int32_t> gi(topk);
        gx.upload(hx);
        gg.upload(hg);
        gb.upload(hb);
        gi.poison_and_verify(); gw.poison_and_verify();

        ES_CHECK(es_nc_router_norm_sigmoid_topk_f32(
            gx.cptr(), gg.cptr(), gb.cptr(), gi.ptr(), gw.ptr(),
            1, hidden, experts, topk, 1.0f, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_id = gi.download();
        auto got_w = gw.download();
        int nan_picked = 0;
        for (int32_t id : got_id) {
            if (id == 0 || id == 17 || id == 64 || id < 0) ++nan_picked;
        }
        bool finite_w = true;
        for (float w : got_w) {
            if (!std::isfinite(w)) finite_w = false;
        }
        Err e;
        e.max_abs = static_cast<double>(nan_picked);
        e.has_nan_inf = !finite_w;
        report("bug19_router_topk_only_rejects_nan", nan_picked == 0 && finite_w, e, 0.0, 0.0,
               "[rows=1,E=128, NaN biases at {0,17,64}]");
    }

    // (c) Fallback path nc_router_norm_sigmoid_topk_f32_kernel (E=63) NaN shadowing check
    {
        const int32_t hidden = 64, experts = 63, topk = 4;
        std::vector<half> hx(hidden), hg(experts * hidden);
        std::vector<float> hb(experts, 0.0f);
        for (auto& v : hx) v = f32_to_h(0.25f);
        for (auto& v : hg) v = f32_to_h(0.05f);
        hb[0] = std::numeric_limits<float>::quiet_NaN();
        for (int32_t i = 1; i < experts; ++i) hb[i] = static_cast<float>(i) * 1e-3f;
        hb[32] = 5.0f;

        GuardedBuf<half> gx(hidden), gg(hg.size());
        GuardedBuf<float> gb(experts), gw(topk);
        GuardedBuf<int32_t> gi(topk);
        gx.upload(hx);
        gg.upload(hg);
        gb.upload(hb);
        ES_CHECK(es_nc_router_norm_sigmoid_topk_f32(
            gx.cptr(), gg.cptr(), gb.cptr(), gi.ptr(), gw.ptr(),
            1, hidden, experts, topk, 1.0f, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_id = gi.download();
        int nan_picked = 0;
        bool picked_32 = false;
        for (int32_t id : got_id) {
            if (id == 0 || id < 0) ++nan_picked;
            if (id == 32) picked_32 = true;
        }
        Err e;
        e.max_abs = (nan_picked == 0 && picked_32) ? 0.0 : 1.0;
        report("bug19_router_fallback_E63_nan_shadow", nan_picked == 0 && picked_32, e, 0.0, 0.0,
               "[rows=1,E=63, e=32 preserved]");
    }

    // (d) Standalone es_nc_clamped_squared_relu_f16 device NaN input -> 0.0
    {
        std::vector<half> hx = {nan_h(), f32_to_h(-1.0f), f32_to_h(0.0f), f32_to_h(-0.0f), f32_to_h(2.0f)};
        GuardedBuf<half> gx(hx.size()), gout(hx.size());
        gx.upload(hx); gout.poison_and_verify();
        ES_CHECK(es_nc_clamped_squared_relu_f16(gx.cptr(), gout.ptr(), hx.size(), 7.0f, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        const float g0 = __half2float(got[0]);
        const bool ok_nan = std::isfinite(g0) && g0 == 0.0f && gout.verify_canaries("relu_nan_in");
        Err e;
        e.max_abs = std::isfinite(g0) ? std::fabs(static_cast<double>(g0)) : std::numeric_limits<double>::infinity();
        e.has_nan_inf = !std::isfinite(g0);
        report("bug17_nc_ops_clamped_sq_relu_nan_check", ok_nan, e, 0.0, 0.0, "[NaN->0.0]");
    }

    // (e) Positive control for nc_ops.cu:1379 — NaN scale returns ES_ERR_INVALID_ARG, poison intact
    {
        std::vector<half> hx = {f32_to_h(1.0f), f32_to_h(2.0f), f32_to_h(3.0f), f32_to_h(4.0f)};
        GuardedBuf<half> gx(hx.size()), gout(hx.size());
        gx.upload(hx);
        gout.poison_and_verify();
        const float nan_scale = std::numeric_limits<float>::quiet_NaN();
        es_status_t st = es_nc_clamped_squared_relu_f16(gx.cptr(), gout.ptr(), hx.size(), nan_scale, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = (st == ES_ERR_INVALID_ARG) && gout.verify_poison_intact() &&
                  gout.verify_canaries("relu_nan_scale");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("bug17_nc_ops_clamped_sq_relu_nan_scale_host", ok, e, 0.0, 0.0,
               "[ES_ERR_INVALID_ARG, poison & canary intact]");
    }
}

static void test_wide_res_ops() {
    Rng rng(5101);
    const float eps = 1e-5f;
    const float max_forget = 0.35f;

    auto ref_read_rmsnorm = [&](const std::vector<half>& st, const std::vector<float>& rlogit,
                                const std::vector<half>* nw, int32_t rows, int32_t R, int32_t H) {
        std::vector<double> out(static_cast<size_t>(rows) * H, 0.0);
        for (int32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int32_t h = 0; h < H; ++h) {
                double y = 0.0;
                for (int32_t s = 0; s < R; ++s) {
                    y += d_sigmoid(rlogit[s]) * h_to_d(st[(static_cast<size_t>(r) * R + s) * H + h]);
                }
                out[static_cast<size_t>(r) * H + h] = y;
                ss += y * y;
            }
            if (nw) {
                const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
                for (int32_t h = 0; h < H; ++h) {
                    out[static_cast<size_t>(r) * H + h] *= inv * h_to_d((*nw)[h]);
                }
            }
        }
        return out;
    };

    auto ref_write = [&](std::vector<half>& st, const std::vector<half>& u,
                         const std::vector<float>& wlogit, const std::vector<float>& rlogit,
                         int32_t rows, int32_t R, int32_t H) {
        std::vector<double> out_d(st.size(), 0.0);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t s = 0; s < R; ++s) {
                const double ws = 2.0 * d_sigmoid(wlogit[s]);
                const double rs = 1.0 - static_cast<double>(max_forget) * d_sigmoid(-rlogit[s]);
                for (int32_t h = 0; h < H; ++h) {
                    const size_t idx = (static_cast<size_t>(r) * R + s) * H + h;
                    const double nv = rs * h_to_d(st[idx]) + ws * h_to_d(u[static_cast<size_t>(r) * H + h]);
                    out_d[idx] = nv;
                    st[idx] = f32_to_h(static_cast<float>(nv));
                }
            }
        }
        return out_d;
    };

    // (a) es_nc_wide_res_read_rmsnorm_f16: R=3, H=3072, rows=16 (vec8 multi-pass + roofline) + null norm_weight + R=4 misaligned
    {
        const int32_t rows = 16, R = 3, H = 3072;
        std::vector<half> hst(static_cast<size_t>(rows) * R * H), hnw(H);
        std::vector<float> hrl = {-0.4f, 0.25f, 1.1f};
        for (auto& v : hst) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hnw) v = f32_to_h(rng.uniform(0.5f, 1.5f));

        GuardedBuf<half> gst(hst.size()), gnw(H), gout(static_cast<size_t>(rows) * H);
        GuardedBuf<float> grl(R);
        gst.upload(hst);
        gnw.upload(hnw);
        grl.upload(hrl);
        gout.poison_and_verify();

        ES_CHECK(es_nc_wide_res_read_rmsnorm_f16(
            gst.cptr(), grl.cptr(), gnw.cptr(), gout.ptr(), rows, R, H, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        auto ref = ref_read_rmsnorm(hst, hrl, &hnw, rows, R, H);
        Err e = compare_f16_vs_f64(got, ref);
        bool cok = gout.verify_canaries("wr_read_3072");

        const double min_bytes = static_cast<double>(rows * R * H + H + rows * H) * 2.0 + R * 4.0;
        RooflineMetrics rm = measure_roofline(10, 100, min_bytes, [&]() {
            ES_CHECK(es_nc_wide_res_read_rmsnorm_f16(
                gst.cptr(), grl.cptr(), gnw.cptr(), gout.ptr(), rows, R, H, eps, nullptr));
        });

        // Raw read (norm_weight == nullptr)
        gout.poison_and_verify();
        ES_CHECK(es_nc_wide_res_read_rmsnorm_f16(
            gst.cptr(), grl.cptr(), nullptr, gout.ptr(), rows, R, H, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e_raw = compare_f16_vs_f64(gout.download(), ref_read_rmsnorm(hst, hrl, nullptr, rows, R, H));
        cok = cok && gout.verify_canaries("wr_read_raw");

        // R=3, H=2048 single-pass register-resident path (n_vec=256 <= stride)
        const int32_t H2 = 2048;
        std::vector<half> hst2(static_cast<size_t>(rows) * R * H2), hnw2(H2);
        for (auto& v : hst2) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hnw2) v = f32_to_h(rng.uniform(0.5f, 1.5f));
        GuardedBuf<half> gst2(hst2.size()), gnw2(H2), gout2(static_cast<size_t>(rows) * H2);
        gst2.upload(hst2);
        gnw2.upload(hnw2);
        gout2.poison_and_verify();
        ES_CHECK(es_nc_wide_res_read_rmsnorm_f16(
            gst2.cptr(), grl.cptr(), gnw2.cptr(), gout2.ptr(), rows, R, H2, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e_sp = compare_f16_vs_f64(gout2.download(), ref_read_rmsnorm(hst2, hrl, &hnw2, rows, R, H2));
        cok = cok && gout2.verify_canaries("wr_read_2048");

        // Generic scalar fallback: R=4, 2B misaligned
        const int32_t R4 = 4, H4 = 259;
        std::vector<half> hst4(static_cast<size_t>(rows) * R4 * H4), hnw4(H4);
        std::vector<float> hrl4 = {-0.7f, 0.1f, 0.6f, 1.4f};
        for (auto& v : hst4) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hnw4) v = f32_to_h(rng.uniform(0.5f, 1.5f));
        GuardedBuf<half> gst4(hst4.size(), 2), gnw4(H4, 2), gout4(static_cast<size_t>(rows) * H4, 2);
        GuardedBuf<float> grl4(R4);
        gst4.upload(hst4);
        gnw4.upload(hnw4);
        grl4.upload(hrl4);
        gout4.poison_and_verify();
        ES_CHECK(es_nc_wide_res_read_rmsnorm_f16(
            gst4.cptr(), grl4.cptr(), gnw4.cptr(), gout4.ptr(), rows, R4, H4, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e_gen = compare_f16_vs_f64(gout4.download(), ref_read_rmsnorm(hst4, hrl4, &hnw4, rows, R4, H4));
        cok = cok && gout4.verify_canaries("wr_read_gen");

        // Invalid-arg guard
        gout.poison_and_verify();
        es_status_t st_bad = es_nc_wide_res_read_rmsnorm_f16(
            gst.cptr(), grl.cptr(), gnw.cptr(), gout.ptr(), 0, R, H, eps, nullptr);
        bool ok_bad = (st_bad == ES_ERR_INVALID_ARG) && gout.verify_poison_intact();

        char note[128];
        std::snprintf(note, sizeof(note), "raw=%.3g sp2048=%.3g genR4=%.3g", e_raw.max_abs, e_sp.max_abs, e_gen.max_abs);
        report_roofline("nc_wide_res_read_rmsnorm_f16_roofline",
                        cok && ok_bad && !e.has_nan_inf && e.max_abs <= 5e-3 && e.rel_l2 <= 2e-3 &&
                            !e_raw.has_nan_inf && e_raw.max_abs <= 5e-3 &&
                            !e_sp.has_nan_inf && e_sp.max_abs <= 5e-3 &&
                            !e_gen.has_nan_inf && e_gen.max_abs <= 5e-3,
                        e, 5e-3, 2e-3, rm, "368KB L2-hot/16-CTA launch-bound", note);
    }

    // (b) es_nc_wide_res_write_f16: vec8 aligned (rows=16, R=3, H=3072) + 2B misaligned + grid_y>65535 guard
    {
        const int32_t rows = 16, R = 3, H = 3072;
        std::vector<half> hst(static_cast<size_t>(rows) * R * H), hu(static_cast<size_t>(rows) * H);
        std::vector<float> hwl = {-0.8f, 0.3f, 0.9f}, hrl = {-0.2f, 0.5f, 1.3f};
        for (auto& v : hst) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hu) v = f32_to_h(rng.uniform(-1.0f, 1.0f));

        GuardedBuf<half> gst(hst.size()), gu(hu.size());
        GuardedBuf<float> gwl(R), grl(R);
        gst.upload(hst);
        gu.upload(hu);
        gwl.upload(hwl);
        grl.upload(hrl);

        ES_CHECK(es_nc_wide_res_write_f16(
            gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, rows, R, H, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> ref_st = hst;
        auto ref_d = ref_write(ref_st, hu, hwl, hrl, rows, R, H);
        Err e = compare_f16_vs_f64(gst.download(), ref_d);
        bool cok = gst.verify_canaries("wr_write_3072");

        const double min_bytes = static_cast<double>(rows * R * H * 2 + rows * H) * 2.0 + 2 * R * 4.0;
        RooflineMetrics rm = measure_roofline(10, 100, min_bytes, [&]() {
            ES_CHECK(es_nc_wide_res_write_f16(
                gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, rows, R, H, nullptr));
        });

        // 2B-misaligned scalar fallback
        GuardedBuf<half> gst_m(hst.size(), 2), gu_m(hu.size(), 2);
        gst_m.upload(hst); gu_m.upload(hu);
        ES_CHECK(es_nc_wide_res_write_f16(
            gst_m.ptr(), gu_m.cptr(), gwl.cptr(), grl.cptr(), max_forget, rows, R, H, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e_m = compare_f16_vs_f64(gst_m.download(), ref_d);
        cok = cok && gst_m.verify_canaries("wr_write_misalign");

        // grid_y > 65535 guard
        es_status_t st_oob = es_nc_wide_res_write_f16(
            gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, 1, 1, 65536 * 256 * 8, nullptr);
        bool ok_oob = (st_oob == ES_ERR_INVALID_ARG);

        char note[96];
        std::snprintf(note, sizeof(note), "2B_misalign=%.3g gridy_guard=%d", e_m.max_abs, ok_oob ? 1 : 0);
        report_roofline("nc_wide_res_write_f16_roofline",
                        cok && ok_oob && !e.has_nan_inf && e.max_abs <= 5e-3 && e.rel_l2 <= 2e-3 &&
                            !e_m.has_nan_inf && e_m.max_abs <= 5e-3,
                        e, 5e-3, 2e-3, rm, "672KB L2-hot/32-CTA launch-bound", note);

        // Regression: CUDA graph replay on a non-blocking stream with stream-ordered H2D
        // (rows=8, num_res=4, hidden=256) must be bit-exact across all replays with canaries intact.
        {
            const int32_t gr_rows = 8, gr_R = 4, gr_H = 256;
            const size_t gr_n = static_cast<size_t>(gr_rows) * gr_R * gr_H;
            std::vector<half> gr_init(gr_n), gr_u(static_cast<size_t>(gr_rows) * gr_H);
            std::vector<float> gr_wl = {-0.4f, 0.6f, -1.1f, 0.3f};
            std::vector<float> gr_rl = {0.5f, -0.8f, 1.2f, 0.0f};
            for (auto& v : gr_init) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
            for (auto& v : gr_u) v = f32_to_h(rng.uniform(-0.6f, 0.6f));
            GuardedBuf<half> g_st(gr_n), g_u(gr_u.size());
            GuardedBuf<float> g_wl(gr_R), g_rl(gr_R);
            g_u.upload(gr_u);
            g_wl.upload(gr_wl);
            g_rl.upload(gr_rl);

            cudaStream_t nb_stream = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaMemcpyAsync(g_st.ptr(), gr_init.data(), gr_n * sizeof(half),
                                       cudaMemcpyHostToDevice, nb_stream));
            ES_CHECK(es_nc_wide_res_write_f16(
                g_st.ptr(), g_u.cptr(), g_wl.cptr(), g_rl.cptr(), 0.5f, gr_rows, gr_R, gr_H, reinterpret_cast<es_stream_t>(nb_stream)));
            CUDA_CHECK(cudaStreamSynchronize(nb_stream));
            auto eager = g_st.download();
            bool gr_cok = g_st.verify_canaries("wr_write_graph_eager");

            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(nb_stream, cudaStreamCaptureModeGlobal));
            ES_CHECK(es_nc_wide_res_write_f16(
                g_st.ptr(), g_u.cptr(), g_wl.cptr(), g_rl.cptr(), 0.5f, gr_rows, gr_R, gr_H, reinterpret_cast<es_stream_t>(nb_stream)));
            CUDA_CHECK(cudaStreamEndCapture(nb_stream, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

            int32_t drift_cnt = 0;
            for (int32_t rep = 0; rep < 10; ++rep) {
                CUDA_CHECK(cudaMemcpyAsync(g_st.ptr(), gr_init.data(), gr_n * sizeof(half),
                                           cudaMemcpyHostToDevice, nb_stream));
                CUDA_CHECK(cudaGraphLaunch(ex, nb_stream));
                CUDA_CHECK(cudaStreamSynchronize(nb_stream));
                auto rep_out = g_st.download();
                gr_cok = gr_cok && g_st.verify_canaries("wr_write_graph_rep");
                for (size_t i = 0; i < gr_n; ++i) {
                    if (__half_as_ushort(rep_out[i]) != __half_as_ushort(eager[i])) ++drift_cnt;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(ex));
            CUDA_CHECK(cudaGraphDestroy(gr));
            CUDA_CHECK(cudaStreamDestroy(nb_stream));
            Err eg;
            eg.max_abs = static_cast<double>(drift_cnt);
            report("nc_wide_res_write_f16_graph_nonblocking_r8",
                   gr_cok && drift_cnt == 0, eg, 0.0, 0.0,
                   "[rows=8,R=4,H=256, 10x graph replays, stream-ordered H2D]");
        }
    }

    // (c) es_nc_wide_res_write_read_rmsnorm_f16: fused fast path (H=2048) + multi-pass (H=3072) + 2B misaligned
    {
        const int32_t rows = 16, R = 3;
        auto run_case = [&](int32_t H, size_t misalign, const char* tag, double* out_ms, double* out_gbs,
                            double* out_pct, Err* out_e_norm, Err* out_e_st, bool* out_cok) {
            std::vector<half> hst(static_cast<size_t>(rows) * R * H), hu(static_cast<size_t>(rows) * H), hnw(H);
            std::vector<float> hwl = {-0.6f, 0.2f, 0.8f}, hrl = {-0.3f, 0.4f, 1.2f}, hnrl = {0.1f, -0.5f, 0.9f};
            for (auto& v : hst) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
            for (auto& v : hu) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
            for (auto& v : hnw) v = f32_to_h(rng.uniform(0.5f, 1.5f));

            GuardedBuf<half> gst(hst.size(), misalign), gu(hu.size(), misalign), gnw(H, misalign);
            GuardedBuf<half> gout(static_cast<size_t>(rows) * H, misalign);
            GuardedBuf<float> gwl(R), grl(R), gnrl(R);
            gst.upload(hst);
            gu.upload(hu);
            gnw.upload(hnw);
            gwl.upload(hwl);
            grl.upload(hrl);
            gnrl.upload(hnrl);
            gout.poison_and_verify();

            ES_CHECK(es_nc_wide_res_write_read_rmsnorm_f16(
                gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
                gnrl.cptr(), gnw.cptr(), gout.ptr(), rows, R, H, eps, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> ref_st = hst;
            auto ref_st_d = ref_write(ref_st, hu, hwl, hrl, rows, R, H);
            auto ref_norm = ref_read_rmsnorm(ref_st, hnrl, &hnw, rows, R, H);
            *out_e_st = compare_f16_vs_f64(gst.download(), ref_st_d);
            *out_e_norm = compare_f16_vs_f64(gout.download(), ref_norm);
            *out_cok = gst.verify_canaries(tag) && gout.verify_canaries(tag);

            if (out_ms) {
                const double min_bytes = static_cast<double>(rows * R * H * 2 + rows * H * 2 + H) * 2.0 + 3 * R * 4.0;
                RooflineMetrics rm = measure_roofline(10, 100, min_bytes, [&]() {
                    ES_CHECK(es_nc_wide_res_write_read_rmsnorm_f16(
                        gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
                        gnrl.cptr(), gnw.cptr(), gout.ptr(), rows, R, H, eps, nullptr));
                });
                *out_ms = rm.ms;
                *out_gbs = rm.gbs;
                *out_pct = rm.pct_roof;
            }
        };

        Err en2, es2, en3, es3, enm, esm;
        bool c2 = false, c3 = false, cm = false;
        double ms = 0.0, gbs = 0.0, pct = 0.0;
        run_case(2048, 0, "wr_fused_2048", nullptr, nullptr, nullptr, &en2, &es2, &c2);
        run_case(3072, 0, "wr_fused_3072", &ms, &gbs, &pct, &en3, &es3, &c3);
        run_case(3072, 2, "wr_fused_misalign", nullptr, nullptr, nullptr, &enm, &esm, &cm);

        RooflineMetrics rm{ms, gbs, pct};
        char note[128];
        std::snprintf(note, sizeof(note), "h2048=%.3g st3072=%.3g 2B=%.3g", en2.max_abs, es3.max_abs, enm.max_abs);
        report_roofline("nc_wide_res_write_read_rmsnorm_f16_roofline",
                        c2 && c3 && cm &&
                            !en2.has_nan_inf && en2.max_abs <= 5e-3 && en2.rel_l2 <= 2e-3 &&
                            !en3.has_nan_inf && en3.max_abs <= 5e-3 && en3.rel_l2 <= 2e-3 &&
                            !es3.has_nan_inf && es3.max_abs <= 5e-3 &&
                            !enm.has_nan_inf && enm.max_abs <= 5e-3,
                        en3, 5e-3, 2e-3, rm, "768KB L2-hot/16-CTA launch-bound", note);
    }
}

static void test_gemv_int8_w32() {
    Rng rng(5202);
    auto ref_gemv = [](const std::vector<half>& hx, const std::vector<int8_t>& hw,
                       const std::vector<half>& hs, int32_t rows, int32_t K, int32_t N) {
        const int32_t ng = K / 32;
        std::vector<double> out(static_cast<size_t>(rows) * N, 0.0);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int32_t g = 0; g < ng; ++g) {
                    const double sc = h_to_d(hs[static_cast<size_t>(n) * ng + g]);
                    double dsum = 0.0;
                    for (int32_t i = 0; i < 32; ++i) {
                        const int32_t k = g * 32 + i;
                        dsum += h_to_d(hx[static_cast<size_t>(r) * K + k]) *
                                static_cast<double>(hw[static_cast<size_t>(n) * K + k]);
                    }
                    acc += dsum * sc;
                }
                out[static_cast<size_t>(r) * N + n] = acc;
            }
        }
        return out;
    };

    auto run_gemv = [&](int32_t rows, int32_t K, int32_t N, size_t misalign, const char* name, const char* cause) {
        const int32_t ng = K / 32;
        std::vector<half> hx(static_cast<size_t>(rows) * K);
        std::vector<int8_t> hw(static_cast<size_t>(N) * K);
        std::vector<half> hs(static_cast<size_t>(N) * ng);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.25f, 0.25f));
        for (auto& v : hw) v = static_cast<int8_t>(rng.randint(-120, 121));
        for (auto& v : hs) v = f32_to_h(rng.uniform(0.002f, 0.02f));

        GuardedBuf<half> gx(hx.size(), misalign), gs(hs.size(), misalign), gy(static_cast<size_t>(rows) * N, misalign);
        GuardedBuf<int8_t> gw(hw.size(), misalign);
        gx.upload(hx);
        gw.upload(hw);
        gs.upload(hs);
        gy.poison_and_verify();

        ES_CHECK(es_nc_gemv_int8_w32_f16(
            gx.cptr(), gw.cptr(), gs.cptr(), gy.ptr(), rows, K, N, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gy.download();
        auto ref = ref_gemv(hx, hw, hs, rows, K, N);
        Err e = compare_f16_vs_f64(got, ref);
        bool cok = gy.verify_canaries(name);

        const double min_bytes = static_cast<double>(hw.size()) + static_cast<double>(hs.size()) * 2.0 +
                                 static_cast<double>(hx.size() + got.size()) * 2.0;
        RooflineMetrics rm = measure_roofline(5, 50, min_bytes, [&]() {
            ES_CHECK(es_nc_gemv_int8_w32_f16(
                gx.cptr(), gw.cptr(), gs.cptr(), gy.ptr(), rows, K, N, nullptr));
        });
        char note[64];
        std::snprintf(note, sizeof(note), "rows=%d,K=%d,N=%d,mis=%zu", rows, K, N, misalign);
        report_roofline(name, cok && !e.has_nan_inf && e.max_abs <= 5e-2 && e.rel_l2 <= 2e-3,
                        e, 5e-2, 2e-3, rm, cause, note);
    };

    run_gemv(1, 3072, 1024, 0, "nc_gemv_int8_w32_decode_1x3072x1024", "3.3MB L2-hot/1-row warp-per-n");
    run_gemv(64, 3072, 1024, 0, "nc_gemv_int8_w32_prefill_64x3072x1024", "weight re-read per row (no WMMA tiling)");

    // Boundary & adversarial: minimal k=32, 2B misaligned scalar fallback, invalid k=30, grid_y>65535
    {
        const int32_t rows = 2, K = 32, N = 7;
        std::vector<half> hx(rows * K), hs(N);
        std::vector<int8_t> hw(N * K);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& v : hw) v = static_cast<int8_t>(rng.randint(-120, 121));
        for (auto& v : hs) v = f32_to_h(rng.uniform(0.005f, 0.02f));
        GuardedBuf<half> gx(hx.size(), 2), gs(hs.size(), 2), gy(rows * N, 2);
        GuardedBuf<int8_t> gw(hw.size(), 1);
        gx.upload(hx);
        gw.upload(hw);
        gs.upload(hs);
        gy.poison_and_verify();
        ES_CHECK(es_nc_gemv_int8_w32_f16(
            gx.cptr(), gw.cptr(), gs.cptr(), gy.ptr(), rows, K, N, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e = compare_f16_vs_f64(gy.download(), ref_gemv(hx, hw, hs, rows, K, N));
        bool cok = gy.verify_canaries("gemv_i8_min_mis");

        gy.poison_and_verify();
        es_status_t st_k = es_nc_gemv_int8_w32_f16(
            gx.cptr(), gw.cptr(), gs.cptr(), gy.ptr(), 1, 30, 4, nullptr);
        es_status_t st_gy = es_nc_gemv_int8_w32_f16(
            gx.cptr(), gw.cptr(), gs.cptr(), gy.ptr(), 1, 32, 65536 * 4, nullptr);
        bool ok_guards = (st_k == ES_ERR_INVALID_ARG) && (st_gy == ES_ERR_INVALID_ARG) && gy.verify_poison_intact();
        report("nc_gemv_int8_w32_misaligned_k32_guards",
               cok && ok_guards && !e.has_nan_inf && e.max_abs <= 1e-2 && e.rel_l2 <= 2e-3,
               e, 1e-2, 2e-3, "[k=32,n=7,1B/2B-misaligned; k=30 & grid_y>65535 rejected]");
    }
}

static void test_wide_res_write_read_shortcut_rmsnorm() {
    Rng rng(6101);
    const float max_forget = 0.5f;
    const float eps = 1e-5f;

    auto sig_d = [](double x) -> double { return 1.0 / (1.0 + std::exp(-x)); };
    auto ref_step = [&](const std::vector<half>& st_in, const std::vector<half>& u,
                        const std::vector<float>& wl, const std::vector<float>& rl,
                        const std::vector<float>& scl, const std::vector<half>* sc_nw,
                        const std::vector<float>* nrl, const std::vector<half>* nw,
                        int32_t rows, int32_t R, int32_t H,
                        std::vector<double>& st_ref, std::vector<double>& sc_ref, std::vector<double>& n_ref) {
        st_ref.assign(static_cast<size_t>(rows) * R * H, 0.0);
        sc_ref.assign(static_cast<size_t>(rows) * H, 0.0);
        n_ref.assign(nrl ? static_cast<size_t>(rows) * H : 0u, 0.0);
        std::vector<double> ws(R), rs(R), scs(R), nrs(R, 0.0);
        for (int32_t s = 0; s < R; ++s) {
            ws[s] = 2.0 * sig_d(wl[s]);
            rs[s] = 1.0 - static_cast<double>(max_forget) * sig_d(-rl[s]);
            scs[s] = sig_d(scl[s]);
            if (nrl) nrs[s] = sig_d((*nrl)[s]);
        }
        std::vector<double> ysc(H), yn(H);
        for (int32_t r = 0; r < rows; ++r) {
            const int64_t sb = static_cast<int64_t>(r) * R * H;
            const int64_t ob = static_cast<int64_t>(r) * H;
            double ss_sc = 0.0, ss_n = 0.0;
            for (int32_t h = 0; h < H; ++h) {
                const double uv = h_to_d(u[ob + h]);
                double a_sc = 0.0, a_n = 0.0;
                for (int32_t s = 0; s < R; ++s) {
                    const int64_t idx = sb + static_cast<int64_t>(s) * H + h;
                    const double pv = h_to_d(st_in[idx]);
                    a_sc += scs[s] * pv;
                    const double nv = rs[s] * pv + ws[s] * uv;
                    st_ref[idx] = nv;
                    if (nrl) a_n += nrs[s] * nv;
                }
                ysc[h] = a_sc;
                ss_sc += a_sc * a_sc;
                if (nrl) {
                    yn[h] = a_n;
                    ss_n += a_n * a_n;
                }
            }
            const double inv_sc = sc_nw ? (1.0 / std::sqrt(ss_sc / H + eps)) : 1.0;
            const double inv_n = (nrl && nw) ? (1.0 / std::sqrt(ss_n / H + eps)) : 1.0;
            for (int32_t h = 0; h < H; ++h) {
                sc_ref[ob + h] = sc_nw ? (ysc[h] * inv_sc * h_to_d((*sc_nw)[h])) : ysc[h];
                if (nrl && nw) n_ref[ob + h] = yn[h] * inv_n * h_to_d((*nw)[h]);
            }
        }
    };

    auto run_case = [&](int32_t rows, int32_t R, int32_t H, size_t misalign,
                        bool has_sc_nw, bool has_next, bool check_unfused,
                        bool measure_perf, const char* tag) {
        const size_t n_st = static_cast<size_t>(rows) * R * H;
        const size_t n_out = static_cast<size_t>(rows) * H;
        std::vector<half> hst(n_st), hu(n_out), hsc_nw(H), hnw(H);
        std::vector<float> hwl(R), hrl(R), hscl(R), hnrl(R);
        for (auto& v : hst) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hu) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hsc_nw) v = f32_to_h(rng.uniform(0.5f, 1.5f));
        for (auto& v : hnw) v = f32_to_h(rng.uniform(0.5f, 1.5f));
        for (int32_t s = 0; s < R; ++s) {
            hwl[s] = rng.uniform(-0.8f, 0.8f);
            hrl[s] = rng.uniform(-0.6f, 0.9f);
            hscl[s] = rng.uniform(-0.7f, 0.7f);
            hnrl[s] = rng.uniform(-0.5f, 0.8f);
        }

        GuardedBuf<half> gst(n_st, misalign), gu(n_out, misalign);
        GuardedBuf<half> gsc_nw(H, misalign), gnw(H, misalign);
        GuardedBuf<half> gsc_out(n_out, misalign), gn_out(n_out, misalign);
        GuardedBuf<float> gwl(R), grl(R), gscl(R), gnrl(R);
        gst.upload(hst);
        gu.upload(hu);
        gsc_nw.upload(hsc_nw);
        gnw.upload(hnw);
        gwl.upload(hwl);
        grl.upload(hrl);
        gscl.upload(hscl);
        gnrl.upload(hnrl);
        gsc_out.poison_and_verify(); gn_out.poison_and_verify();

        ES_CHECK(es_nc_wide_res_write_read_shortcut_rmsnorm_f16(
            gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
            gscl.cptr(), has_sc_nw ? gsc_nw.cptr() : nullptr, gsc_out.ptr(),
            has_next ? gnrl.cptr() : nullptr,
            has_next ? gnw.cptr() : nullptr,
            has_next ? gn_out.ptr() : nullptr,
            rows, R, H, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto got_st = gst.download();
        auto got_sc = gsc_out.download();
        auto got_n = has_next ? gn_out.download() : std::vector<half>{};
        bool cok = gst.verify_canaries(tag) && gsc_out.verify_canaries(tag) && gn_out.verify_canaries(tag);

        std::vector<double> st_ref, sc_ref, n_ref;
        ref_step(hst, hu, hwl, hrl, hscl, has_sc_nw ? &hsc_nw : nullptr,
                 has_next ? &hnrl : nullptr, has_next ? &hnw : nullptr,
                 rows, R, H, st_ref, sc_ref, n_ref);
        Err e_st = compare_f16_vs_f64(got_st, st_ref);
        Err e_sc = compare_f16_vs_f64(got_sc, sc_ref);
        Err e_n = has_next ? compare_f16_vs_f64(got_n, n_ref) : Err{};
        Err e_sep;
        if (check_unfused && has_next && has_sc_nw) {
            GuardedBuf<half> ust(n_st, misalign), usc(n_out, misalign), un(n_out, misalign);
            ust.upload(hst);
            usc.poison_and_verify();
            un.poison_and_verify();
            ES_CHECK(es_nc_wide_res_read_rmsnorm_f16(
                ust.cptr(), gscl.cptr(), gsc_nw.cptr(), usc.ptr(), rows, R, H, eps, nullptr));
            ES_CHECK(es_nc_wide_res_write_read_rmsnorm_f16(
                ust.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
                gnrl.cptr(), gnw.cptr(), un.ptr(), rows, R, H, eps, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            Err es1 = compare_f16_bits(got_sc, usc.download());
            Err es2 = compare_f16_bits(got_n, un.download());
            Err es3 = compare_f16_bits(got_st, ust.download());
            e_sep.max_abs = std::max(es1.max_abs, std::max(es2.max_abs, es3.max_abs));
            e_sep.rel_l2 = std::max(es1.rel_l2, std::max(es2.rel_l2, es3.rel_l2));
            e_sep.has_nan_inf = es1.has_nan_inf || es2.has_nan_inf || es3.has_nan_inf;
            cok = cok && ust.verify_canaries(tag) && usc.verify_canaries(tag) && un.verify_canaries(tag);
        }

        Err e_worst;
        e_worst.max_abs = std::max(e_st.max_abs, std::max(e_sc.max_abs, std::max(e_n.max_abs, e_sep.max_abs)));
        e_worst.rel_l2 = std::max(e_st.rel_l2, std::max(e_sc.rel_l2, std::max(e_n.rel_l2, e_sep.rel_l2)));
        e_worst.has_nan_inf = e_st.has_nan_inf || e_sc.has_nan_inf || e_n.has_nan_inf || e_sep.has_nan_inf;

        // Analytical FP16 bound: for |y| in [2, 4) (RMSNorm * nw with nw<=1.5, outliers > 2.0),
        // 1 ULP of IEEE-754 half is 2^-9 = 1.953e-3 (existing wide_res_* uses 5e-3 / 2e-3).
        // We assert max_abs <= 2.5e-3, strict rel_l2 <= 1e-3, and bit-exact sep == 0 on vec8 fast path.
        const double max_abs_bound = 2.5e-3;
        const bool sep_ok = (!check_unfused) || (R == 3 && misalign == 0 ? (e_sep.max_abs == 0.0) : (e_sep.max_abs <= 2.5e-3));
        const bool ok = cok && sep_ok && !e_worst.has_nan_inf && e_worst.max_abs <= max_abs_bound && e_worst.rel_l2 <= 1e-3 &&
                        (has_next || gn_out.verify_poison_intact());
        if (measure_perf) {
            const double min_bytes = static_cast<double>(n_st * 2 + n_out * (has_next ? 3 : 2) +
                                                         H * ((has_sc_nw ? 1 : 0) + (has_next ? 1 : 0))) * 2.0 +
                                     static_cast<double>((has_next ? 4 : 3) * R) * 4.0;
            RooflineMetrics rm = measure_roofline(3, 20, min_bytes, [&]() {
                ES_CHECK(es_nc_wide_res_write_read_shortcut_rmsnorm_f16(
                    gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
                    gscl.cptr(), has_sc_nw ? gsc_nw.cptr() : nullptr, gsc_out.ptr(),
                    has_next ? gnrl.cptr() : nullptr,
                    has_next ? gnw.cptr() : nullptr,
                    has_next ? gn_out.ptr() : nullptr,
                    rows, R, H, eps, nullptr));
            });
            char note[128];
            std::snprintf(note, sizeof(note), "st=%.3g sc=%.3g n=%.3g sep=%.3g",
                          e_st.max_abs, e_sc.max_abs, e_n.max_abs, e_sep.max_abs);
            report_roofline(tag, ok, e_worst, max_abs_bound, 1e-3, rm,
                            "single-pass vec8 register fusion", note);
            if (rows == 4096 && H == 4096 && has_next) std::printf("BENCH nc_wide_res_shortcut_r4096_gbs %.4f\n", rm.gbs);
        } else {
            char note[128];
            std::snprintf(note, sizeof(note), "[rows=%d,R=%d,H=%d,mis=%zu,sc_nw=%d,next=%d,sep=%.3g]",
                          rows, R, H, misalign, has_sc_nw ? 1 : 0, has_next ? 1 : 0, e_sep.max_abs);
            report(tag, ok, e_worst, max_abs_bound, 1e-3, note);
        }
    };

    run_case(1, 3, 4096, 0, true, true, true, false, "nc_wr_shortcut_r1_h4096");
    run_case(8, 3, 4096, 0, true, true, true, false, "nc_wr_shortcut_r8_h4096");
    run_case(512, 3, 4096, 0, true, true, true, true, "nc_wr_shortcut_r512_h4096_roofline");
    run_case(4096, 3, 4096, 0, true, true, false, true, "nc_wr_shortcut_r4096_h4096_roofline");
    // Generic fallback paths (R=4 odd H, 2B misaligned, next==nullptr, shortcut_norm_w==nullptr)
    run_case(8, 4, 1029, 0, true, true, true, false, "nc_wr_shortcut_generic_r4_h1029");
    run_case(8, 3, 3072, 2, true, true, true, false, "nc_wr_shortcut_generic_misalign2");
    run_case(8, 3, 4096, 0, true, false, false, false, "nc_wr_shortcut_no_next_h4096");
    run_case(8, 3, 4096, 0, false, true, false, false, "nc_wr_shortcut_raw_sc_h4096");

    // Invalid-arg guards + sabotage negative control + 3x CUDA graph replay
    {
        const int32_t rows = 8, R = 3, H = 4096;
        const size_t n_st = static_cast<size_t>(rows) * R * H;
        const size_t n_out = static_cast<size_t>(rows) * H;
        std::vector<half> hst(n_st), hu(n_out), hnw(H);
        std::vector<float> hwl = {-0.6f, 0.2f, 0.8f}, hrl = {-0.3f, 0.4f, 1.2f};
        std::vector<float> hscl = {-0.5f, 0.3f, 0.9f}, hnrl = {0.1f, -0.5f, 0.9f};
        for (auto& v : hst) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hu) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hnw) v = f32_to_h(rng.uniform(0.5f, 1.5f));
        GuardedBuf<half> gst(n_st), gu(n_out), gnw(H), gsc(n_out), gn(n_out);
        GuardedBuf<float> gwl(R), grl(R), gscl(R), gnrl(R);
        gst.upload(hst);
        gu.upload(hu);
        gnw.upload(hnw);
        gwl.upload(hwl);
        grl.upload(hrl);
        gscl.upload(hscl);
        gnrl.upload(hnrl);
        gsc.poison_and_verify(); gn.poison_and_verify();

        const float nan_eps = std::numeric_limits<float>::quiet_NaN();
        bool ok_guards =
            es_nc_wide_res_write_read_shortcut_rmsnorm_f16(nullptr, gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, gscl.cptr(), gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(), rows, R, H, eps, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_wide_res_write_read_shortcut_rmsnorm_f16(gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, nullptr, gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(), rows, R, H, eps, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_wide_res_write_read_shortcut_rmsnorm_f16(gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, gscl.cptr(), gnw.cptr(), nullptr, gnrl.cptr(), gnw.cptr(), gn.ptr(), rows, R, H, eps, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_wide_res_write_read_shortcut_rmsnorm_f16(gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, gscl.cptr(), gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(), 0, R, H, eps, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_wide_res_write_read_shortcut_rmsnorm_f16(gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, gscl.cptr(), gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(), rows, R, H, nan_eps, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_wide_res_write_read_shortcut_rmsnorm_f16(gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget, gscl.cptr(), gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(), rows, R, H, -1e-5f, nullptr) == ES_ERR_INVALID_ARG;
        ok_guards = ok_guards && gsc.verify_poison_intact() && gn.verify_poison_intact();

        // Eager + sabotage negative control
        ES_CHECK(es_nc_wide_res_write_read_shortcut_rmsnorm_f16(
            gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
            gscl.cptr(), gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(),
            rows, R, H, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto eager_sc = gsc.download();
        auto eager_n = gn.download();

        std::vector<float> sab_scl = hscl;
        sab_scl[2] += 2.0f;
        GuardedBuf<float> gsab_scl(R);
        gsab_scl.upload(sab_scl);
        gst.upload(hst);
        ES_CHECK(es_nc_wide_res_write_read_shortcut_rmsnorm_f16(
            gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
            gsab_scl.cptr(), gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(),
            rows, R, H, eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e_sab = compare_f16_bits(gsc.download(), eager_sc);

        // 3x CUDA graph replay on non-blocking stream
        cudaStream_t nb = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_nc_wide_res_write_read_shortcut_rmsnorm_f16(
            gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
            gscl.cptr(), gnw.cptr(), gsc.ptr(), gnrl.cptr(), gnw.cptr(), gn.ptr(),
            rows, R, H, eps, reinterpret_cast<es_stream_t>(nb)));
        CUDA_CHECK(cudaStreamEndCapture(nb, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        int32_t drift = 0;
        for (int rep = 0; rep < 3; ++rep) {
            CUDA_CHECK(cudaMemcpyAsync(gst.ptr(), hst.data(), n_st * sizeof(half), cudaMemcpyHostToDevice, nb));
            CUDA_CHECK(cudaGraphLaunch(ex, nb));
            CUDA_CHECK(cudaStreamSynchronize(nb));
            auto rs = gsc.download();
            auto rn = gn.download();
            for (size_t i = 0; i < n_out; ++i) {
                if (__half_as_ushort(rs[i]) != __half_as_ushort(eager_sc[i])) ++drift;
                if (__half_as_ushort(rn[i]) != __half_as_ushort(eager_n[i])) ++drift;
            }
        }
        bool cok = gst.verify_canaries("wr_sc_graph") && gsc.verify_canaries("wr_sc_graph") && gn.verify_canaries("wr_sc_graph");
        CUDA_CHECK(cudaGraphExecDestroy(ex)); CUDA_CHECK(cudaGraphDestroy(gr));
        CUDA_CHECK(cudaStreamDestroy(nb));

        Err eg; eg.max_abs = static_cast<double>(drift);
        char note[96];
        std::snprintf(note, sizeof(note), "[guards=%d sab_diff=%.3g graph3x_drift=%d]",
                      ok_guards ? 1 : 0, e_sab.max_abs, drift);
        report("nc_wr_shortcut_guards_sabotage_graph3x",
               ok_guards && cok && drift == 0 && e_sab.max_abs > 1e-2, eg, 0.0, 0.0, note);
    }
}

void test_nc_ops_pdl_chain_graph3x() {
    // 5-pillar check for PDL-wired nc_ops_wide_res + nc_ops chain:
    // init -> write_read_rmsnorm -> router_norm_sigmoid_topk -> layernorm_bias -> clamped_sq_relu
    // Checks bit-exact 3x CUDA graph replay vs eager, poison+OOB canaries, and sabotage control.
    const int32_t rows = 4, R = 3, H = 512, E = 128, top_k = 4;
    const float max_forget = 0.5f, eps = 1e-5f, routed_scale = 2.0f, clamp_scale = 25.0f;
    const size_t n_rh = static_cast<size_t>(rows) * H;
    const size_t n_st = static_cast<size_t>(rows) * R * H;
    const size_t n_gate = static_cast<size_t>(E) * H;
    const size_t n_tk = static_cast<size_t>(rows) * top_k;

    Rng rng(0x10A9D1C7ULL);
    std::vector<half> hemb(n_rh), hu(n_rh), hnw(H), hln_w(H), hln_b(H), hgate(n_gate);
    std::vector<float> hwl = {-0.4f, 0.1f, 0.6f}, hrl = {-0.2f, 0.3f, 0.9f};
    std::vector<float> hnrl = {0.2f, -0.3f, 0.7f}, hbias(E);
    for (auto& v : hemb) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& v : hu) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& v : hnw) v = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& v : hln_w) v = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& v : hln_b) v = f32_to_h(rng.uniform(-0.2f, 0.2f));
    for (auto& v : hgate) v = f32_to_h(rng.uniform(-0.08f, 0.08f));
    for (auto& v : hbias) v = rng.uniform(-0.1f, 0.1f);

    GuardedBuf<half> gemb(n_rh), gu(n_rh), gnw(H), gln_w(H), gln_b(H), ggate(n_gate);
    GuardedBuf<float> gwl(R), grl(R), gnrl(R), gbias(E);
    GuardedBuf<half> gst(n_st), gnorm(n_rh), gln_out(n_rh), gact(n_rh);
    GuardedBuf<int32_t> gids(n_tk);
    GuardedBuf<float> gweights(n_tk);
    gemb.upload(hemb);
    gu.upload(hu);
    gnw.upload(hnw);
    gln_w.upload(hln_w);
    gln_b.upload(hln_b);
    ggate.upload(hgate);
    gwl.upload(hwl);
    grl.upload(hrl);
    gnrl.upload(hnrl);
    gbias.upload(hbias);
    gst.poison_and_verify(); gnorm.poison_and_verify();
    gln_out.poison_and_verify(); gact.poison_and_verify();
    gids.poison_and_verify(); gweights.poison_and_verify();

    cudaStream_t nb = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    auto launch_chain = [&](cudaStream_t s) {
        ES_CHECK(es_nc_wide_res_init_f16(gemb.cptr(), gst.ptr(), rows, R, H, reinterpret_cast<es_stream_t>(s)));
        ES_CHECK(es_nc_wide_res_write_read_rmsnorm_f16(
            gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
            gnrl.cptr(), gnw.cptr(), gnorm.ptr(), rows, R, H, eps, reinterpret_cast<es_stream_t>(s)));
        ES_CHECK(es_nc_router_norm_sigmoid_topk_f32(
            gnorm.cptr(), ggate.cptr(), gbias.cptr(), gids.ptr(), gweights.ptr(),
            rows, H, E, top_k, routed_scale, reinterpret_cast<es_stream_t>(s)));
        ES_CHECK(es_nc_layernorm_bias_f16(
            gnorm.cptr(), gln_w.cptr(), gln_b.cptr(), gln_out.ptr(), rows, H, eps, reinterpret_cast<es_stream_t>(s)));
        ES_CHECK(es_nc_clamped_squared_relu_f16(
            gln_out.cptr(), gact.ptr(), static_cast<int64_t>(n_rh), clamp_scale, reinterpret_cast<es_stream_t>(s)));
    };

    launch_chain(nb);
    CUDA_CHECK(cudaStreamSynchronize(nb));
    auto eager_act = gact.download();
    auto eager_ids = gids.download();
    auto eager_w = gweights.download();

    // Sabotage negative control: mutate one embed element, confirm chain output changes.
    std::vector<half> hemb_sab = hemb;
    hemb_sab[0] = f32_to_h(__half2float(hemb[0]) + 3.0f);
    GuardedBuf<half> gemb_sab(n_rh);
    gemb_sab.upload(hemb_sab);
    ES_CHECK(es_nc_wide_res_init_f16(gemb_sab.cptr(), gst.ptr(), rows, R, H, reinterpret_cast<es_stream_t>(nb)));
    ES_CHECK(es_nc_wide_res_write_read_rmsnorm_f16(
        gst.ptr(), gu.cptr(), gwl.cptr(), grl.cptr(), max_forget,
        gnrl.cptr(), gnw.cptr(), gnorm.ptr(), rows, R, H, eps, reinterpret_cast<es_stream_t>(nb)));
    ES_CHECK(es_nc_layernorm_bias_f16(
        gnorm.cptr(), gln_w.cptr(), gln_b.cptr(), gln_out.ptr(), rows, H, eps, reinterpret_cast<es_stream_t>(nb)));
    ES_CHECK(es_nc_clamped_squared_relu_f16(
        gln_out.cptr(), gact.ptr(), static_cast<int64_t>(n_rh), clamp_scale, reinterpret_cast<es_stream_t>(nb)));
    CUDA_CHECK(cudaStreamSynchronize(nb));
    Err e_sab = compare_f16_bits(gact.download(), eager_act);

    // 3x CUDA graph replay on non-blocking stream.
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    launch_chain(nb);
    CUDA_CHECK(cudaStreamEndCapture(nb, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

    int32_t drift = 0;
    bool finite_ok = true;
    for (int rep = 0; rep < 3; ++rep) {
        gst.poison_and_verify();
        gact.poison_and_verify();
        gids.poison_and_verify();
        gweights.poison_and_verify();
        CUDA_CHECK(cudaGraphLaunch(ex, nb));
        CUDA_CHECK(cudaStreamSynchronize(nb));
        auto ra = gact.download();
        auto ri = gids.download();
        auto rw = gweights.download();
        for (size_t i = 0; i < n_rh; ++i) {
            if (!std::isfinite(__half2float(ra[i]))) finite_ok = false;
            if (__half_as_ushort(ra[i]) != __half_as_ushort(eager_act[i])) ++drift;
        }
        for (size_t i = 0; i < n_tk; ++i) {
            if (ri[i] != eager_ids[i]) ++drift;
            if (!std::isfinite(rw[i]) || rw[i] != eager_w[i]) ++drift;
        }
    }
    const bool cok =
        gemb.verify_canaries("pdl_chain") && gst.verify_canaries("pdl_chain") &&
        gnorm.verify_canaries("pdl_chain") && gln_out.verify_canaries("pdl_chain") &&
        gact.verify_canaries("pdl_chain") && gids.verify_canaries("pdl_chain") &&
        gweights.verify_canaries("pdl_chain");

    CUDA_CHECK(cudaGraphExecDestroy(ex));
    CUDA_CHECK(cudaGraphDestroy(gr));
    CUDA_CHECK(cudaStreamDestroy(nb));

    Err eg;
    eg.max_abs = static_cast<double>(drift);
    char note[96];
    std::snprintf(note, sizeof(note), "[finite=%d sab_diff=%.3g graph3x_drift=%d]",
                  finite_ok ? 1 : 0, e_sab.max_abs, drift);
    report("nc_ops_pdl_chain_graph3x",
           cok && finite_ok && drift == 0 && e_sab.max_abs > 1e-2, eg, 0.0, 0.0, note);
}

static void test_router_defer_sigmoid_and_extremes() {
    Rng rng(9512);
    auto run_router_case = [&](const char* name, int32_t rows, int32_t hidden,
                               int32_t experts, int32_t topk, bool with_bias) {
        std::vector<half> hx(static_cast<size_t>(rows) * hidden);
        std::vector<half> hg(static_cast<size_t>(experts) * hidden);
        std::vector<float> hb(with_bias ? static_cast<size_t>(experts) : 0u, 0.0f);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
        for (auto& v : hg) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
        if (with_bias) {
            for (int32_t e = 0; e < experts; ++e) hb[e] = rng.uniform(-0.25f, 0.25f);
        }

        GuardedBuf<half> gx(hx.size()), gg(hg.size());
        GuardedBuf<float> gb(with_bias ? hb.size() : 1u);
        GuardedBuf<int32_t> gi(static_cast<size_t>(rows) * topk);
        GuardedBuf<float> gw(static_cast<size_t>(rows) * topk);
        gx.upload(hx); gg.upload(hg);
        if (with_bias) gb.upload(hb);
        gi.poison_and_verify(); gw.poison_and_verify();

        ES_CHECK(es_nc_router_norm_sigmoid_topk_f32(
            gx.cptr(), gg.cptr(), with_bias ? gb.cptr() : nullptr,
            gi.ptr(), gw.ptr(), rows, hidden, experts, topk, 1.5f, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_id = gi.download();
        auto got_w = gw.download();
        bool cok = gi.verify_canaries(name) && gw.verify_canaries(name);

        int id_mismatch = 0;
        double max_w_err = 0.0;
        bool finite_ok = true;
        std::vector<double> probs(experts), keys(experts);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t e = 0; e < experts; ++e) {
                double acc = 0.0;
                for (int32_t d = 0; d < hidden; ++d) {
                    acc += h_to_d(hx[static_cast<size_t>(r) * hidden + d]) *
                           h_to_d(hg[static_cast<size_t>(e) * hidden + d]);
                }
                const double p = d_sigmoid(acc);
                probs[e] = p;
                keys[e] = with_bias ? (p + static_cast<double>(hb[e])) : p;
            }
            std::vector<int32_t> sel(topk, -1);
            std::vector<double> sel_p(topk, 0.0);
            double sum_p = 0.0;
            for (int32_t k = 0; k < topk; ++k) {
                int32_t best = -1;
                double best_v = -1e300;
                for (int32_t e = 0; e < experts; ++e) {
                    if (keys[e] > best_v) {
                        best_v = keys[e];
                        best = e;
                    }
                }
                sel[k] = best;
                sel_p[k] = probs[best];
                sum_p += probs[best];
                keys[best] = -1e300;
            }
            const double inv_sum = 1.5 / (sum_p + 1e-20);
            for (int32_t k = 0; k < topk; ++k) {
                const size_t idx = static_cast<size_t>(r) * topk + k;
                if (got_id[idx] != sel[k]) ++id_mismatch;
                if (!std::isfinite(got_w[idx])) finite_ok = false;
                const double err = std::fabs(static_cast<double>(got_w[idx]) - sel_p[k] * inv_sum);
                if (err > max_w_err) max_w_err = err;
            }
        }
        Err e;
        e.max_abs = max_w_err;
        e.has_nan_inf = !finite_ok;
        char note[96];
        std::snprintf(note, sizeof(note), "[r=%d E=%d k=%d bias=%d id_mis=%d]",
                      rows, experts, topk, with_bias ? 1 : 0, id_mismatch);
        report(name, cok && finite_ok && id_mismatch == 0 && max_w_err <= 5e-3,
               e, 5e-3, 0.0, note);
    };
    run_router_case("router_defer_sig_topk_only_e128", 1, 64, 128, 8, false);
    run_router_case("router_defer_sig_fallback_e63", 1, 64, 63, 4, false);
    run_router_case("router_defer_sig_logits_e512", 16, 64, 512, 10, false);
    run_router_case("router_biased_sig_logits_e512", 16, 64, 512, 10, true);
}

}  // namespace

int main(int argc, char** argv) {
    nc_proof::parse_quick_arg(argc, argv);
    print_vram_header("test_nc_proofs_ops");
    run_canary_self_test();
    test_layernorm_inplace();
    test_grid_dim_70000_rows();
    test_router_and_clamped_sq_relu();
    test_router_defer_sigmoid_and_extremes();
    test_wide_res_ops();
    test_wide_res_write_read_shortcut_rmsnorm();
    test_nc_ops_pdl_chain_graph3x();
    test_gemv_int8_w32();
    return print_suite_summary("test_nc_proofs_ops");
}
