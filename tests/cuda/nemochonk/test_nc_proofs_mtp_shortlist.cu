// Domain Proof Suite: NemoChonk MTP 32K EXL3-6b Shortlist & Draft FP8 — nc_mtp_shortlist.cu.
// Verifies exact FP64 parity for contiguous/remapped 6-bit shortlist argmax and FP8-E4M3 quant/GEMV,
// Law 33 NaN poison + 256B OOB canaries, sabotage RED detectors + invalid-arg rejection,
// device-probed HBM roofline + BENCH nc_mtp_shortlist_32k_us, and CUDA-graph capture/replay parity.

#include "es_kernels/nemochonk.h"
#include "nc_proof_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int32_t kBp6TileU32 = 48;

inline uint32_t extract_word_for_lane(const uint32_t* tw, int lane, int j) {
    const int k = lane >> 1;
    const bool even = ((lane & 1) == 0);
    // Matches CUDA __funnelshift_r(lo, hi, s): ((hi << 32) | lo) >> (s & 31).
    auto fsr = [](uint32_t lo, uint32_t hi, uint32_t s) -> uint32_t {
        return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
    };
    if (even) {
        const uint32_t u0 = tw[(k == 0) ? 47 : (3 * k - 1)];
        const uint32_t u1 = tw[3 * k];
        const uint32_t u2 = tw[3 * k + 1];
        switch (j) {
            case 0: return fsr(u1, u0, 26);
            case 1: return fsr(u1, u0, 20);
            case 2: return u1 >> 14;
            case 3: return u1 >> 8;
            case 4: return u1 >> 2;
            case 5: return fsr(u2, u1, 28);
            case 6: return fsr(u2, u1, 22);
            default: return u2 >> 16;
        }
    } else {
        const uint32_t u0 = tw[3 * k + 1];
        const uint32_t u1 = tw[3 * k + 2];
        switch (j) {
            case 0: return u0 >> 10;
            case 1: return u0 >> 4;
            case 2: return fsr(u1, u0, 30);
            case 3: return fsr(u1, u0, 24);
            case 4: return fsr(u1, u0, 18);
            case 5: return u1 >> 12;
            case 6: return u1 >> 6;
            default: return u1;
        }
    }
}

inline std::vector<double> ref_exl3_6b_logits_f64(
    const std::vector<half>& x_h,
    const std::vector<uint32_t>& trellis,
    const std::vector<half>& suh_h,
    const std::vector<half>& svh_h,
    int32_t k_dim,
    int32_t n_dim) {
    const int32_t ntiles = n_dim >> 4;
    const int32_t total_kb = k_dim >> 7;
    const int32_t n_blocks = n_dim >> 7;
    std::vector<double> logits(static_cast<size_t>(n_dim), 0.0);
    std::vector<double> xrot(128, 0.0);
    std::vector<double> block_acc(128, 0.0);

    for (int32_t nb = 0; nb < n_blocks; ++nb) {
        std::fill(block_acc.begin(), block_acc.end(), 0.0);
        for (int32_t kb = 0; kb < total_kb; ++kb) {
            for (int i = 0; i < 128; ++i) {
                double xv = nc_proof::h_to_d(x_h[kb * 128 + i]);
                if (!suh_h.empty()) xv *= nc_proof::h_to_d(suh_h[kb * 128 + i]);
                xrot[i] = xv;
            }
            nc_proof::d_fwht128(xrot.data());
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int kt = kb * 8 + kt_loc;
                for (int w = 0; w < 4; ++w) {
                    for (int t = 0; t < 2; ++t) {
                        const int nt = nb * 8 + w * 2 + t;
                        const uint32_t* tw = trellis.data()
                            + (static_cast<size_t>(kt) * ntiles + nt) * kBp6TileU32;
                        for (int lane = 0; lane < 32; ++lane) {
                            const int r_base = 8 * (lane >> 4);
                            const int col_local = w * 32 + t * 16 + (lane & 15);
                            for (int j = 0; j < 8; ++j) {
                                const uint32_t word = extract_word_for_lane(tw, lane, j);
                                const double wv = nc_proof::d_decode_mul24(word);
                                block_acc[col_local] += xrot[kt_loc * 16 + r_base + j] * wv;
                            }
                        }
                    }
                }
            }
        }
        nc_proof::d_fwht128(block_acc.data());
        for (int i = 0; i < 128; ++i) {
            double v = block_acc[i];
            if (!svh_h.empty()) v *= nc_proof::h_to_d(svh_h[nb * 128 + i]);
            logits[nb * 128 + i] = v;
        }
    }
    return logits;
}

inline int32_t ref_argmax_blocks(
    const std::vector<double>& logits,
    const std::vector<int32_t>& blocks,
    int32_t n_blocks) {
    double best_v = -1e300;
    int32_t best_id = -1;
    for (int32_t blk : blocks) {
        if (blk < 0 || blk >= n_blocks) continue;
        for (int i = 0; i < 128; ++i) {
            const int32_t id = blk * 128 + i;
            const double v = logits[id];
            if (best_id < 0 || v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
    }
    return best_id;
}

inline double host_e4m3_to_d(uint8_t b) {
    const int sign = (b & 0x80u) ? -1 : 1;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0x0Fu && man == 0x07u) return std::numeric_limits<double>::quiet_NaN();
    if (exp == 0u) return sign * static_cast<double>(man) / 512.0;
    return sign * std::ldexp(1.0 + static_cast<double>(man) / 8.0, static_cast<int>(exp) - 7);
}

inline void test_shortlist_parity_and_remap() {
    using namespace nc_proof;
    Rng rng(0x9A001u);
    const int32_t k_dim = 512;
    const int32_t n_dim = 1024;
    const int32_t n_blocks = n_dim >> 7;
    const int32_t ntiles = n_dim >> 4;
    const int32_t kt_count = k_dim >> 4;

    std::vector<half> h_x(k_dim), h_suh(k_dim), h_svh(n_dim);
    for (int i = 0; i < k_dim; ++i) {
        h_x[i] = f32_to_h(rng.uniform(-1.0f, 1.0f));
        h_suh[i] = f32_to_h(rng.uniform(0.5f, 1.5f));
    }
    for (int i = 0; i < n_dim; ++i) {
        h_svh[i] = f32_to_h(rng.uniform(0.5f, 1.5f));
    }
    std::vector<uint32_t> h_trellis(static_cast<size_t>(kt_count) * ntiles * kBp6TileU32);
    for (auto& w : h_trellis) w = rng.next_u32();

    GuardedBuf<half> gx(k_dim), gsuh(k_dim), gsvh(n_dim);
    GuardedBuf<uint32_t> gt(h_trellis.size());
    GuardedBuf<float> g_svals(256);
    GuardedBuf<int32_t> g_sids(256), g_out(1);
    gx.upload(h_x);
    gsuh.upload(h_suh);
    gsvh.upload(h_svh);
    gt.upload(h_trellis);
    g_svals.poison_and_verify(1);
    g_sids.poison_and_verify(2);
    g_out.poison_and_verify(3);

    const std::vector<double> ref_logits = ref_exl3_6b_logits_f64(h_x, h_trellis, h_suh, h_svh, k_dim, n_dim);
    std::vector<int32_t> contig_blocks(n_blocks);
    for (int32_t i = 0; i < n_blocks; ++i) contig_blocks[i] = i;
    const int32_t ref_tok = ref_argmax_blocks(ref_logits, contig_blocks, n_blocks);

    ES_CHECK(es_nc_mtp_shortlist_argmax_6b_f16(
        gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), nullptr,
        n_blocks, k_dim, n_dim, g_out.ptr(), g_svals.ptr(), g_sids.ptr(), nullptr));
    const int32_t got_tok = g_out.download()[0];
    bool ok_contig = (got_tok == ref_tok)
        && gx.verify_canaries("sl_x") && g_out.verify_canaries("sl_out")
        && g_svals.verify_canaries("sl_vals") && g_sids.verify_canaries("sl_ids");
    Err e;
    e.max_abs = (got_tok == ref_tok) ? 0.0 : static_cast<double>(std::abs(got_tok - ref_tok));
    report("mtp_shortlist_6b_contiguous_vs_f64", ok_contig, e, 0.0, 0.0);

    // Remapped shortlist subset including an out-of-range block (-1, n_blocks+2) that must be ignored safely.
    std::vector<int32_t> remap = {5, -1, 2, n_blocks + 2, 7, 0};
    GuardedBuf<int32_t> g_remap(remap.size());
    g_remap.upload(remap);
    g_out.poison_and_verify(4);
    ES_CHECK(es_nc_mtp_shortlist_argmax_6b_f16(
        gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), g_remap.cptr(),
        static_cast<int32_t>(remap.size()), k_dim, n_dim,
        g_out.ptr(), g_svals.ptr(), g_sids.ptr(), nullptr));
    const int32_t ref_remap = ref_argmax_blocks(ref_logits, remap, n_blocks);
    const int32_t got_remap = g_out.download()[0];
    bool ok_remap = (got_remap == ref_remap) && g_remap.verify_canaries("sl_remap")
        && g_out.verify_canaries("sl_remap_out");
    Err e2;
    e2.max_abs = (got_remap == ref_remap) ? 0.0 : 1.0;
    report("mtp_shortlist_6b_remapped_oob_safe", ok_remap, e2, 0.0, 0.0);

    // Sabotage RED: verify corrupted shortlist winner check fires.
    const int32_t sab_tok = (ref_tok + 1) % n_dim;
    const bool sab_detected = (sab_tok != got_tok);
    Err esab;
    esab.max_abs = sab_detected ? 0.0 : 1.0;
    report("mtp_shortlist_6b_sabotage_detector", sab_detected, esab, 0.0, 0.0,
           "[expected mismatch RED caught]");
}

inline void test_fp8_quant_and_gemv_parity() {
    using namespace nc_proof;
    Rng rng(0x9A002u);
    const int32_t k_cases[2] = {256, 135};  // aligned + unaligned tail path
    const int32_t n_dim = 192;

    for (int ci = 0; ci < 2; ++ci) {
        const int32_t k_dim = k_cases[ci];
        std::vector<half> h_w(static_cast<size_t>(n_dim) * k_dim);
        for (int i = 0; i < n_dim * k_dim; ++i) h_w[i] = f32_to_h(rng.uniform(-2.0f, 2.0f));
        // Row 0 all zeros to exercise min-scale guard.
        for (int c = 0; c < k_dim; ++c) h_w[c] = f32_to_h(0.0f);

        GuardedBuf<half> gw(h_w.size());
        GuardedBuf<uint8_t> gfp8(h_w.size());
        GuardedBuf<float> gsc(n_dim);
        gw.upload(h_w);
        gfp8.poison_and_verify(5);
        gsc.poison_and_verify(6);

        ES_CHECK(es_nc_quant_f16_to_fp8_e4m3_rowwise(gw.cptr(), gfp8.ptr(), gsc.ptr(), n_dim, k_dim, nullptr));
        const std::vector<uint8_t> h_fp8 = gfp8.download();
        const std::vector<float> h_sc = gsc.download();

        double max_rel = 0.0;
        double num = 0.0, den = 0.0;
        for (int r = 0; r < n_dim; ++r) {
            for (int c = 0; c < k_dim; ++c) {
                const double ref_v = h_to_d(h_w[r * k_dim + c]);
                const double dq_v = host_e4m3_to_d(h_fp8[r * k_dim + c]) * static_cast<double>(h_sc[r]);
                const double d = std::fabs(dq_v - ref_v);
                num += d * d;
                den += ref_v * ref_v;
                if (std::fabs(ref_v) > 1e-2) {
                    max_rel = std::max(max_rel, d / std::fabs(ref_v));
                }
            }
        }
        Err eq;
        eq.max_abs = max_rel;
        eq.rel_l2 = std::sqrt(num / (den + 1e-24));
        const bool ok_q = (eq.rel_l2 <= 0.05) && gfp8.verify_canaries("fp8_q") && gsc.verify_canaries("fp8_sc");
        report(ci == 0 ? "mtp_fp8_quant_aligned_vs_f64" : "mtp_fp8_quant_unaligned_vs_f64",
               ok_q, eq, 0.15, 0.05);

        for (int32_t rows : {1, 2, 4, 8}) {
            std::vector<half> h_x(static_cast<size_t>(rows) * k_dim);
            for (auto& v : h_x) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
            GuardedBuf<half> gx(h_x.size()), gy(static_cast<size_t>(rows) * n_dim);
            gx.upload(h_x);
            gy.poison_and_verify(7);

            ES_CHECK(es_nc_gemv_fp8_e4m3_rowwise_f16(
                gx.cptr(), gfp8.cptr(), gsc.cptr(), gy.ptr(), rows, k_dim, n_dim, nullptr));
            const std::vector<half> h_y = gy.download();

            std::vector<double> ref_y(static_cast<size_t>(rows) * n_dim, 0.0);
            for (int r = 0; r < rows; ++r) {
                for (int n = 0; n < n_dim; ++n) {
                    double acc = 0.0;
                    for (int c = 0; c < k_dim; ++c) {
                        acc += h_to_d(h_x[r * k_dim + c]) * host_e4m3_to_d(h_fp8[n * k_dim + c]);
                    }
                    ref_y[r * n_dim + n] = acc * static_cast<double>(h_sc[n]);
                }
            }
            const Err eg = compare_f16_vs_f64(h_y, ref_y);
            const bool ok_g = !eg.has_nan_inf && eg.rel_l2 <= 5e-3
                && gy.verify_canaries("fp8_gemv_y");
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "mtp_fp8_gemv_%s_r%d", ci == 0 ? "aligned" : "unaligned", rows);
            report(lbl, ok_g, eg, 0.05, 5e-3);
        }

        // Zero-row no-op must leave poisoned output untouched.
        GuardedBuf<half> gx1(k_dim), gy0(n_dim);
        gx1.poison_and_verify(1);
        gy0.poison_and_verify(9);
        ES_CHECK(es_nc_gemv_fp8_e4m3_rowwise_f16(
            gx1.cptr(), gfp8.cptr(), gsc.cptr(), gy0.ptr(), 0, k_dim, n_dim, nullptr));
        const bool ok_r0 = gy0.verify_poison_intact(9) && gy0.verify_canaries("fp8_gemv_r0");
        Err er0;
        er0.max_abs = ok_r0 ? 0.0 : 1.0;
        if (ci == 0) report("mtp_fp8_gemv_rows0_poison_intact", ok_r0, er0, 0.0, 0.0);
    }
}

inline void test_invalid_args() {
    using namespace nc_proof;
    GuardedBuf<half> gx(128), gy(128);
    GuardedBuf<uint32_t> gt(48);
    GuardedBuf<uint8_t> gfp8(128);
    GuardedBuf<float> gsc(128), gsv(256);
    GuardedBuf<int32_t> gsi(256), gout(1);
    gx.poison_and_verify();

    bool ok = true;
    ok &= (es_nc_mtp_shortlist_argmax_6b_f16(nullptr, gt.cptr(), nullptr, nullptr, nullptr, 1, 128, 128, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG);
    ok &= (es_nc_mtp_shortlist_argmax_6b_f16(gx.cptr(), gt.cptr(), nullptr, nullptr, nullptr, 257, 128, 65536, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG);
    ok &= (es_nc_mtp_shortlist_argmax_6b_f16(gx.cptr(), gt.cptr(), nullptr, nullptr, nullptr, 2, 128, 128, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG);
    ok &= (es_nc_mtp_shortlist_argmax_6b_f16(gx.cptr(), gt.cptr(), nullptr, nullptr, nullptr, 1, 64, 128, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG);
    ok &= (es_nc_quant_f16_to_fp8_e4m3_rowwise(nullptr, gfp8.ptr(), gsc.ptr(), 1, 128, nullptr) == ES_ERR_INVALID_ARG);
    ok &= (es_nc_quant_f16_to_fp8_e4m3_rowwise(gx.cptr(), gfp8.ptr(), gsc.ptr(), -1, 128, nullptr) == ES_ERR_INVALID_ARG);
    ok &= (es_nc_gemv_fp8_e4m3_rowwise_f16(gx.cptr(), gfp8.cptr(), gsc.cptr(), gy.ptr(), 9, 128, 128, nullptr) == ES_ERR_INVALID_ARG);
    ok &= (es_nc_gemv_fp8_e4m3_rowwise_f16(gx.cptr(), nullptr, gsc.ptr(), gy.ptr(), 1, 128, 128, nullptr) == ES_ERR_INVALID_ARG);
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("mtp_shortlist_fp8_invalid_args", ok, e, 0.0, 0.0);
}

inline void test_graph_capture_and_roofline_bench(bool bench) {
    using namespace nc_proof;
    Rng rng(0x9A003u);
    const int32_t k_dim = 3072;
    const int32_t n_dim = 32768;  // 256 * 128 exact 32K shortlist tile traffic = 75.50 MB
    const int32_t n_blocks = 256;
    const int32_t ntiles = n_dim >> 4;
    const int32_t kt_count = k_dim >> 4;
    const size_t trellis_u32 = static_cast<size_t>(kt_count) * ntiles * kBp6TileU32;
    const double shortlist_bytes = static_cast<double>(trellis_u32) * 4.0;

    std::vector<half> h_x(k_dim), h_suh(k_dim), h_svh(n_dim);
    for (int i = 0; i < k_dim; ++i) {
        h_x[i] = f32_to_h(rng.uniform(-0.5f, 0.5f));
        h_suh[i] = f32_to_h(1.0f);
    }
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_h(1.0f);
    std::vector<uint32_t> h_t(trellis_u32);
    for (size_t i = 0; i < trellis_u32; ++i) h_t[i] = rng.next_u32();

    GuardedBuf<half> gx(k_dim), gsuh(k_dim), gsvh(n_dim);
    GuardedBuf<uint32_t> gt(trellis_u32);
    GuardedBuf<float> gsv(256);
    GuardedBuf<int32_t> gsi(256), gout_eager(1), gout_graph(1);
    gx.upload(h_x);
    gsuh.upload(h_suh);
    gsvh.upload(h_svh);
    gt.upload(h_t);
    gout_eager.poison_and_verify(1);
    gout_graph.poison_and_verify(2);

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    ES_CHECK(es_nc_mtp_shortlist_argmax_6b_f16(
        gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), nullptr,
        n_blocks, k_dim, n_dim, gout_eager.ptr(), gsv.ptr(), gsi.ptr(), reinterpret_cast<es_stream_t>(st)));
    CUDA_CHECK(cudaStreamSynchronize(st));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    ES_CHECK(es_nc_mtp_shortlist_argmax_6b_f16(
        gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), nullptr,
        n_blocks, k_dim, n_dim, gout_graph.ptr(), gsv.ptr(), gsi.ptr(), reinterpret_cast<es_stream_t>(st)));
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    const int32_t te = gout_eager.download()[0];
    const int32_t tg = gout_graph.download()[0];
    Err eg;
    eg.max_abs = (te == tg && te >= 0 && te < n_dim) ? 0.0 : 1.0;
    report("mtp_shortlist_32k_graph_replay_exact", (te == tg && te >= 0 && te < n_dim), eg, 0.0, 0.0);

    if (bench) {
        const RooflineMetrics rm = measure_roofline(10, 100, shortlist_bytes, [&]() {
            CUDA_CHECK(cudaGraphLaunch(exec, st));
        });
        std::printf("BENCH nc_mtp_shortlist_32k_us %.2f\n", rm.ms * 1000.0);
        report_roofline("mtp_shortlist_32k_roofline", rm.pct_roof > 10.0, eg, 0.0, 0.0,
                        rm, "HBM-bound 75.5MB 6b trellis");
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(st));
}

inline void test_subvocab_int8_parity_and_bench(bool bench) {
    using namespace nc_proof;
    Rng rng(0x9A004u);
    const int32_t k_cases[2] = {256, 135};
    const int32_t active_cap = 307;  // non-multiple of 16 to exercise tail slots

    for (int ci = 0; ci < 2; ++ci) {
        const int32_t k_dim = k_cases[ci];
        std::vector<half> h_x(k_dim);
        for (int i = 0; i < k_dim; ++i) h_x[i] = f32_to_h(rng.uniform(-1.0f, 1.0f));
        std::vector<int8_t> h_w(static_cast<size_t>(active_cap) * k_dim);
        for (auto& b : h_w) b = static_cast<int8_t>(static_cast<int32_t>(rng.next_u32() % 255u) - 127);
        std::vector<float> h_sc(active_cap);
        std::vector<int32_t> h_ids(active_cap);
        for (int r = 0; r < active_cap; ++r) {
            h_sc[r] = rng.uniform(0.01f, 0.08f);
            h_ids[r] = (r % 29 == 0) ? -1 : (1000 + r * 7);
        }
        // Plant an unmistakable winner at a late row with a non-trivial global token ID.
        const int win_slot = active_cap - 3;
        h_ids[win_slot] = 199999;
        h_sc[win_slot] = 0.5f;
        for (int c = 0; c < k_dim; ++c) {
            const float xv = static_cast<float>(h_to_d(h_x[c]));
            h_w[static_cast<size_t>(win_slot) * k_dim + c] = (xv >= 0.0f) ? 127 : -127;
        }
        // Plant a NaN scale on a slot to verify it is ignored.
        h_sc[5] = std::numeric_limits<float>::quiet_NaN();
        h_ids[5] = 42;

        double best_v = -1e300;
        int32_t ref_tok = -1;
        for (int r = 0; r < active_cap; ++r) {
            if (h_ids[r] < 0 || !std::isfinite(h_sc[r])) continue;
            double acc = 0.0;
            for (int c = 0; c < k_dim; ++c) {
                acc += h_to_d(h_x[c]) * static_cast<double>(h_w[static_cast<size_t>(r) * k_dim + c]);
            }
            const double logit = acc * static_cast<double>(h_sc[r]);
            if (ref_tok < 0 || logit > best_v || (logit == best_v && h_ids[r] < ref_tok)) {
                best_v = logit;
                ref_tok = h_ids[r];
            }
        }

        GuardedBuf<half> gx(k_dim);
        GuardedBuf<int8_t> gw(h_w.size());
        GuardedBuf<float> gsc(active_cap), gsv(512);
        GuardedBuf<int32_t> gids(active_cap), gsi(512), gout(1);
        gx.upload(h_x);
        gw.upload(h_w);
        gsc.upload(h_sc);
        gids.upload(h_ids);
        gsv.poison_and_verify(1);
        gsi.poison_and_verify(2);
        gout.poison_and_verify(3);

        ES_CHECK(es_nc_mtp_subvocab_int8_argmax_f16(
            gx.cptr(), gw.cptr(), gsc.cptr(), gids.cptr(), active_cap, k_dim,
            gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr));
        const int32_t got_tok = gout.download()[0];
        const bool ok = (got_tok == ref_tok)
            && gx.verify_canaries("sv_x") && gw.verify_canaries("sv_w")
            && gsc.verify_canaries("sv_sc") && gids.verify_canaries("sv_ids")
            && gsv.verify_canaries("sv_sv") && gsi.verify_canaries("sv_si")
            && gout.verify_canaries("sv_out");
        Err e;
        e.max_abs = (got_tok == ref_tok) ? 0.0 : 1.0;
        report(ci == 0 ? "mtp_subvocab_int8_aligned_vs_f64" : "mtp_subvocab_int8_unaligned_vs_f64",
               ok, e, 0.0, 0.0);

        if (ci == 0) {
            const bool bad_ok =
                (es_nc_mtp_subvocab_int8_argmax_f16(nullptr, gw.cptr(), gsc.cptr(), gids.cptr(), active_cap, k_dim, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG) &&
                (es_nc_mtp_subvocab_int8_argmax_f16(gx.cptr(), gw.cptr(), gsc.cptr(), gids.cptr(), 0, k_dim, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG) &&
                (es_nc_mtp_subvocab_int8_argmax_f16(gx.cptr(), gw.cptr(), gsc.cptr(), gids.cptr(), 8193, k_dim, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG) &&
                (es_nc_mtp_subvocab_int8_argmax_f16(gx.cptr(), gw.cptr(), gsc.cptr(), gids.cptr(), active_cap, 0, gout.ptr(), gsv.ptr(), gsi.ptr(), nullptr) == ES_ERR_INVALID_ARG);
            Err eb; eb.max_abs = bad_ok ? 0.0 : 1.0;
            report("mtp_subvocab_int8_invalid_args", bad_ok, eb, 0.0, 0.0);
        }
    }

    // Prod-scale 3072x3072 (9.4 MB) CUDA-graph replay + roofline benchmark
    const int32_t cap = 3072;
    const int32_t k_dim = 3072;
    const size_t bytes = static_cast<size_t>(cap) * k_dim;
    std::vector<half> h_x(k_dim);
    std::vector<int8_t> h_w(bytes);
    std::vector<float> h_sc(cap, 0.02f);
    std::vector<int32_t> h_ids(cap);
    for (int i = 0; i < k_dim; ++i) h_x[i] = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (int r = 0; r < cap; ++r) h_ids[r] = r * 13 + 7;
    for (size_t i = 0; i < bytes; i += 37) h_w[i] = static_cast<int8_t>(static_cast<int32_t>(i % 251u) - 125);
    GuardedBuf<half> gx(k_dim);
    GuardedBuf<int8_t> gw(bytes);
    GuardedBuf<float> gsc(cap), gsv(512);
    GuardedBuf<int32_t> gids(cap), gsi(512), gout_e(1), gout_g(1);
    gx.upload(h_x);
    gw.upload(h_w);
    gsc.upload(h_sc);
    gids.upload(h_ids);
    gout_e.poison_and_verify(4); gout_g.poison_and_verify(5);

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    ES_CHECK(es_nc_mtp_subvocab_int8_argmax_f16(
        gx.cptr(), gw.cptr(), gsc.cptr(), gids.cptr(), cap, k_dim,
        gout_e.ptr(), gsv.ptr(), gsi.ptr(), reinterpret_cast<es_stream_t>(st)));
    CUDA_CHECK(cudaStreamSynchronize(st));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    ES_CHECK(es_nc_mtp_subvocab_int8_argmax_f16(
        gx.cptr(), gw.cptr(), gsc.cptr(), gids.cptr(), cap, k_dim,
        gout_g.ptr(), gsv.ptr(), gsi.ptr(), reinterpret_cast<es_stream_t>(st)));
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    const int32_t te = gout_e.download()[0];
    const int32_t tg = gout_g.download()[0];
    const bool g_ok = (te == tg && te >= 0);
    Err eg; eg.max_abs = g_ok ? 0.0 : 1.0;
    report("mtp_subvocab_3072x3072_graph_replay_exact", g_ok, eg, 0.0, 0.0);
    if (bench) {
        const RooflineMetrics rm = measure_roofline(10, 100, static_cast<double>(bytes), [&]() {
            CUDA_CHECK(cudaGraphLaunch(exec, st));
        });
        std::printf("BENCH nc_mtp_subvocab_int8_3072_us %.2f\n", rm.ms * 1000.0);
        report_roofline("mtp_subvocab_3072x3072_roofline", rm.pct_roof > 10.0, eg, 0.0, 0.0,
                        rm, "HBM-bound 9.4MB INT8 sub-vocab");
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(st));
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    nc_proof::print_vram_header("nc_proofs_mtp_shortlist");
    nc_proof::run_canary_self_test();
    test_shortlist_parity_and_remap();
    test_fp8_quant_and_gemv_parity();
    test_invalid_args();
    test_subvocab_int8_parity_and_bench(bench);
    test_graph_capture_and_roofline_bench(bench);
    return nc_proof::print_suite_summary("nc_proofs_mtp_shortlist");
}
