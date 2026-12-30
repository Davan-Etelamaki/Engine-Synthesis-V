// Real-dim CUDA proof for per-token intrinsic entropy-matched MoE router
// temperature T*(x), 8-round warp-shuffle warp_max_idx top-8 selector with
// deterministic lowest-ID tie-breaking, and hardware-exact branchless E2M1 quant.
// Validates independent CPU FP64 oracles, Law 33 NaN poison + 256B OOB canaries,
// tie-break/NaN/-0.0 edge cases, E2M1 round-trip parity, and roofline throughput.

#include "es_kernels/gemv.h"
#include "test_common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

// Independent CPU FP64 reference for 10-step entropy-matched temperature bisection.
static void ref_entropy_temp_route_token(
    const float* logits,
    int32_t num_experts,
    float k_target,
    float& out_t_star,
    float& out_eff_k,
    float* out_probs)
{
    double r_max = -std::numeric_limits<double>::infinity();
    for (int32_t e = 0; e < num_experts; ++e) {
        if (std::isfinite(logits[e]) && static_cast<double>(logits[e]) > r_max) {
            r_max = static_cast<double>(logits[e]);
        }
    }

    const double h_target = std::log(static_cast<double>(k_target));
    double lo = 0.05;
    double hi = 2.50;
    for (int step = 0; step < 10; ++step) {
        const double t_mid = 0.5 * (lo + hi);
        double sum_w = 0.0;
        double sum_wz = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) {
            if (!std::isfinite(logits[e])) continue;
            const double z = (static_cast<double>(logits[e]) - r_max) / t_mid;
            const double w = std::exp(z);
            sum_w += w;
            if (w > 0.0) sum_wz += w * z;
        }
        const double h_cur = (sum_w > 0.0) ? (std::log(sum_w) - sum_wz / sum_w) : 0.0;
        if (h_cur < h_target) lo = t_mid;
        else hi = t_mid;
    }

    const double t_star = 0.5 * (lo + hi);
    double sum_w = 0.0;
    double sum_wz = 0.0;
    for (int32_t e = 0; e < num_experts; ++e) {
        if (!std::isfinite(logits[e])) continue;
        const double z = (static_cast<double>(logits[e]) - r_max) / t_star;
        const double w = std::exp(z);
        sum_w += w;
        if (w > 0.0) sum_wz += w * z;
    }
    out_t_star = static_cast<float>(t_star);
    out_eff_k = static_cast<float>(std::exp((sum_w > 0.0) ? (std::log(sum_w) - sum_wz / sum_w) : 0.0));
    if (out_probs != nullptr) {
        for (int32_t e = 0; e < num_experts; ++e) {
            if (!std::isfinite(logits[e]) || sum_w <= 0.0) {
                out_probs[e] = 0.0f;
            } else {
                const double z = (static_cast<double>(logits[e]) - r_max) / t_star;
                out_probs[e] = static_cast<float>(std::exp(z) / sum_w);
            }
        }
    }
}

void test_moe_entropy_temp_route(const TestArgs& args, int& fails) {
    struct Case {
        const char* name;
        int32_t tokens;
        int32_t experts;
        float k_target;
    };
    const Case cases[] = {
        {"moe_entropy_temp_512x128_k8", 512, 128, 8.0f},
        {"moe_entropy_temp_128x256_k6", 128, 256, 6.0f},
    };
    Xorshift32 rng(0xE170F200u);

    for (const auto& c : cases) {
        std::vector<float> h_logits(static_cast<size_t>(c.tokens) * static_cast<size_t>(c.experts));
        for (int32_t t = 0; t < c.tokens; ++t) {
            float* row = h_logits.data() + static_cast<size_t>(t) * c.experts;
            if (t == 0) {
                // Strongly peaked distribution -> hits upper temperature bound.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = (e == 3) ? 40.0f : -10.0f;
            } else if (t == 1) {
                // Nearly flat distribution -> hits lower temperature bound.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = 0.001f * static_cast<float>(e % 4);
            } else if (t == 2) {
                // Masked -Inf experts mixed with finite logits.
                for (int32_t e = 0; e < c.experts; ++e) {
                    row[e] = (e % 5 == 0) ? -std::numeric_limits<float>::infinity()
                                          : rng.next_f32(-3.0f, 3.0f);
                }
            } else {
                for (int32_t e = 0; e < c.experts; ++e) row[e] = rng.next_f32(-3.5f, 3.5f);
            }
        }

        std::vector<float> h_ref_t(static_cast<size_t>(c.tokens));
        std::vector<float> h_ref_k(static_cast<size_t>(c.tokens));
        std::vector<float> h_ref_p(h_logits.size());
        parallel_for(c.tokens, [&](int32_t t) {
            ref_entropy_temp_route_token(
                h_logits.data() + static_cast<size_t>(t) * c.experts,
                c.experts, c.k_target,
                h_ref_t[static_cast<size_t>(t)],
                h_ref_k[static_cast<size_t>(t)],
                h_ref_p.data() + static_cast<size_t>(t) * c.experts);
        });

        law33::GuardedBuf<float> d_logits(h_logits.size());
        law33::GuardedBuf<float> d_t(static_cast<size_t>(c.tokens));
        law33::GuardedBuf<float> d_k(static_cast<size_t>(c.tokens));
        law33::GuardedBuf<float> d_p(h_logits.size());
        d_logits.upload(h_logits);
        d_t.poison_and_verify(1);
        d_k.poison_and_verify(1);
        d_p.poison_and_verify(1);

        ES_CHECK(es_moe_entropy_temp_route_f32(d_logits.cptr(), d_t.ptr(), d_k.ptr(), d_p.ptr(),
                                               c.tokens, c.experts, c.k_target, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_t.verify_canaries("entropy_t") &&
                            d_k.verify_canaries("entropy_k") &&
                            d_p.verify_canaries("entropy_p") &&
                            d_logits.verify_canaries("entropy_logits");
        const auto h_got_t = d_t.download();
        const auto h_got_k = d_k.download();
        const auto h_got_p = d_p.download();

        const ErrStats err_t = compute_err_f32(h_got_t.data(), h_ref_t.data(), h_ref_t.size());
        const ErrStats err_k = compute_err_f32(h_got_k.data(), h_ref_k.data(), h_ref_k.size());
        const ErrStats err_p = compute_err_f32(h_got_p.data(), h_ref_p.data(), h_ref_p.size());

        // Verify interior tokens actually converge close to k_target (within 10-step bracket).
        int interior_bad = 0;
        for (int32_t t = 3; t < c.tokens; ++t) {
            const float ts = h_got_t[static_cast<size_t>(t)];
            if (ts > 0.06f && ts < 2.49f) {
                if (std::fabs(h_got_k[static_cast<size_t>(t)] - c.k_target) > 0.25f) {
                    ++interior_bad;
                }
            }
        }

        const double bytes = static_cast<double>(h_logits.size() * 2u + static_cast<size_t>(c.tokens) * 2u) * 4.0;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_moe_entropy_temp_route_f32(d_logits.cptr(), d_t.ptr(), d_k.ptr(), d_p.ptr(),
                                                   c.tokens, c.experts, c.k_target, nullptr));
        });
        const float max_err = std::max(err_t.max_abs, std::max(err_k.max_abs, err_p.max_abs));
        const bool ok = can_ok && err_t.max_abs < 1e-4f && err_k.max_abs < 1e-3f &&
                        err_p.max_abs < 1e-4f && interior_bad == 0;
        law33::report_roofline(c.name, ok, max_err, err_p.rel_l2, rm, "moe_entropy_temp", fails);
    }
}

void test_moe_warp_top8(const TestArgs& args, int& fails) {
    struct Case {
        const char* name;
        int32_t tokens;
        int32_t experts;
        int32_t renorm;
    };
    const Case cases[] = {
        {"moe_warp_top8_512x128_renorm", 512, 128, 1},
        {"moe_warp_top8_256x256_raw", 256, 256, 0},
    };
    Xorshift32 rng(0x7098BEEFu);

    for (const auto& c : cases) {
        std::vector<float> h_scores(static_cast<size_t>(c.tokens) * static_cast<size_t>(c.experts));
        for (int32_t t = 0; t < c.tokens; ++t) {
            float* row = h_scores.data() + static_cast<size_t>(t) * c.experts;
            if (t == 0) {
                // Complete tie across all experts -> MUST pick exact [0, 1, 2, 3, 4, 5, 6, 7].
                for (int32_t e = 0; e < c.experts; ++e) row[e] = 1.25f;
            } else if (t == 1) {
                // Grouped ties across different warp lanes + NaN scores that must be ignored.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = 0.1f;
                row[100] = 5.0f;
                row[37] = 5.0f;
                row[5] = 5.0f;  // tie: 5, 37, 100
                row[99] = 4.0f;
                row[64] = 4.0f;
                row[12] = 4.0f;  // tie: 12, 64, 99
                row[77] = 3.0f;  row[2] = 3.0f;                   // tie: 2, 77
                row[0] = std::numeric_limits<float>::quiet_NaN();
                row[1] = std::numeric_limits<float>::quiet_NaN();
            } else if (c.renorm != 0 && t == 2) {
                // Subnormal positive row -> continuous sum / (sum + 1e-20f), NO 0.125f jump or Inf/NaN.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = (e == 11) ? 2e-40f : 1e-40f;
            } else if (c.renorm != 0 && t == 3) {
                // Near-floor positive row (sum = 8e-20f) -> continuous 1/9 weights.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = 1e-20f;
            } else if (c.renorm != 0 && t == 4) {
                // Exact zero row -> explicit 0.125f uniform fallback.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = 0.0f;
            } else if (c.renorm != 0 && t == 5) {
                // All-NaN row -> explicit 0.125f uniform fallback, zero NaN/Inf.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = std::numeric_limits<float>::quiet_NaN();
            } else if (c.renorm != 0 && t == 6) {
                // Partial +Inf row -> non-finite slot gets 0.0f, 7 finite positive slots normalize to 1/7.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = (e == 7) ? std::numeric_limits<float>::infinity() : 1.0f;
            } else if (c.renorm != 0 && t == 7) {
                // All-negative row -> sum <= 0 -> explicit 0.125f uniform fallback.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = -1.0f;
            } else if (c.renorm != 0 && t == 8) {
                // Exact FLT_MAX row -> avoids subnormal inv_sum truncation.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = (e == 5) ? FLT_MAX : 0.0f;
            } else if (c.renorm != 0 && t == 9) {
                // Above-floor positive row (sum = 8e-19f) -> monotonic continuity check vs t=2, t=3.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = 1e-19f;
            } else if (c.renorm != 0 && t == 10) {
                // Mixed-sign cancellation #1: {1,1,1,1,-1,-1,-1,-0.99999994f} -> 0.125f fallback.
                const float vals[8] = {1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -0.99999994f};
                for (int32_t e = 0; e < c.experts; ++e) row[e] = (e < 8) ? vals[e] : -10.0f;
            } else if (c.renorm != 0 && t == 11) {
                // Mixed-sign cancellation #2: {0.7,0.7,0.7,0.7,-0.09,-0.9,-0.9,-0.9} -> 0.125f fallback.
                const float vals[8] = {0.7f, 0.7f, 0.7f, 0.7f, -0.09f, -0.9f, -0.9f, -0.9f};
                for (int32_t e = 0; e < c.experts; ++e) row[e] = (e < 8) ? vals[e] : -10.0f;
            } else if (c.renorm != 0 && t == 12) {
                // Partial-NaN row: 5 finite positive + 3 NaNs in top-8 -> NaN slots get 0.0f, never 0.125f.
                for (int32_t e = 0; e < c.experts; ++e) {
                    row[e] = (e < 5) ? static_cast<float>(5 - e) : std::numeric_limits<float>::quiet_NaN();
                }
            } else if (c.renorm != 0 && t == 13) {
                // Partial-NaN row with 5 finite zeros + 3 NaNs -> finite get 0.2f, NaN slots get 0.0f.
                for (int32_t e = 0; e < c.experts; ++e) {
                    row[e] = (e < 5) ? 0.0f : std::numeric_limits<float>::quiet_NaN();
                }
            } else if (c.renorm != 0 && t == 14) {
                // Finite-overflowing sum: 8 x 5e37f -> FP32 sum overflows to +Inf -> 0.125f fallback.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = (e < 8) ? 5.0e37f : 0.0f;
            } else if (c.renorm != 0 && t == 15) {
                // Near FLT_MIN positive row -> continuous damped weights, no 0.125f jump.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = FLT_MIN;
            } else if (c.renorm != 0 && t == 16) {
                // -0.0f row -> explicit 0.125f uniform fallback.
                for (int32_t e = 0; e < c.experts; ++e) row[e] = -0.0f;
            } else if (c.renorm != 0 && t == 17) {
                // Partial-NaN + negative finite entries -> finite get 0.2f, NaN slots get 0.0f.
                const float vals[5] = {1.0f, 2.0f, -1.0f, -2.0f, -3.0f};
                for (int32_t e = 0; e < c.experts; ++e) {
                    row[e] = (e < 5) ? vals[e] : std::numeric_limits<float>::quiet_NaN();
                }
            } else {
                for (int32_t e = 0; e < c.experts; ++e) row[e] = rng.next_f32(0.01f, 4.0f);
            }
        }

        std::vector<int32_t> h_ref_ids(static_cast<size_t>(c.tokens) * 8u);
        std::vector<float> h_ref_w(static_cast<size_t>(c.tokens) * 8u);
        for (int32_t t = 0; t < c.tokens; ++t) {
            const float* row = h_scores.data() + static_cast<size_t>(t) * c.experts;
            std::vector<int32_t> idx(static_cast<size_t>(c.experts));
            std::iota(idx.begin(), idx.end(), 0);
            auto score_of = [&](int32_t e) -> float {
                return std::isnan(row[e]) ? -std::numeric_limits<float>::infinity() : row[e];
            };
            std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int32_t a, int32_t b) {
                const float sa = score_of(a);
                const float sb = score_of(b);
                if (sa != sb) return sa > sb;
                return a < b;
            });
            bool any_bad = false;
            bool any_neg = false;
            int fin_cnt = 0;
            double sum = 0.0;
            for (int r = 0; r < 8; ++r) {
                const int32_t eid = idx[static_cast<size_t>(r)];
                const float v = score_of(eid);
                h_ref_ids[static_cast<size_t>(t) * 8u + r] = eid;
                if (!std::isfinite(v)) {
                    any_bad = true;
                } else {
                    ++fin_cnt;
                    if (v < 0.0f) any_neg = true;
                    else sum += static_cast<double>(v);
                }
            }
            const bool pos_sum_ok = (!any_neg) && (sum > 0.0) && std::isfinite(static_cast<float>(sum));
            const double denom = sum + 1e-20;
            for (int r = 0; r < 8; ++r) {
                const float v = score_of(idx[static_cast<size_t>(r)]);
                float ref_w = v;
                if (c.renorm != 0) {
                    if (pos_sum_ok) {
                        ref_w = (std::isfinite(v) && v > 0.0f) ? static_cast<float>(static_cast<double>(v) / denom) : 0.0f;
                    } else if (any_bad && fin_cnt > 0) {
                        ref_w = std::isfinite(v) ? (1.0f / static_cast<float>(fin_cnt)) : 0.0f;
                    } else {
                        ref_w = 0.125f;
                    }
                }
                h_ref_w[static_cast<size_t>(t) * 8u + r] = ref_w;
            }
        }

        law33::GuardedBuf<float> d_scores(h_scores.size());
        law33::GuardedBuf<int32_t> d_ids(h_ref_ids.size());
        law33::GuardedBuf<float> d_w(h_ref_w.size());
        d_scores.upload(h_scores);
        d_ids.poison_and_verify(1);
        d_w.poison_and_verify(1);

        ES_CHECK(es_moe_warp_top8_f32(d_scores.cptr(), d_ids.ptr(), d_w.ptr(),
                                      c.tokens, c.experts, c.renorm, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_ids.verify_canaries("top8_ids") &&
                            d_w.verify_canaries("top8_w") &&
                            d_scores.verify_canaries("top8_scores");
        const auto h_got_ids = d_ids.download();
        const auto h_got_w = d_w.download();

        int id_mismatches = 0;
        for (size_t i = 0; i < h_ref_ids.size(); ++i) {
            if (h_got_ids[i] != h_ref_ids[i]) ++id_mismatches;
        }
        bool edge_ok = true;
        if (c.renorm != 0) {
            const float exp_fmin = static_cast<float>(static_cast<double>(FLT_MIN) / (8.0 * static_cast<double>(FLT_MIN) + 1e-20));
            for (int r = 0; r < 8; ++r) {
                const float ws = h_got_w[2u * 8u + r];
                const float exp_ws = (r == 0) ? 2e-20f : 1e-20f;
                if (!std::isfinite(ws) || ws <= 0.0f || ws >= 1e-15f || std::fabs(ws - exp_ws) > 1e-24f) {
                    edge_ok = false;
                }
                const float wf = h_got_w[3u * 8u + r];
                if (!std::isfinite(wf) || std::fabs(wf - (1.0f / 9.0f)) > 1e-6f) {
                    edge_ok = false;
                }
                for (int t_fb : {4, 5, 7, 10, 11, 14, 16}) {
                    const float wu = h_got_w[static_cast<size_t>(t_fb) * 8u + r];
                    if (!std::isfinite(wu) || wu != 0.125f) edge_ok = false;
                }
                const float wp_inf = h_got_w[6u * 8u + r];
                const float exp_inf = (r == 0) ? 0.0f : (1.0f / 7.0f);
                if (!std::isfinite(wp_inf) || std::fabs(wp_inf - exp_inf) > 1e-6f) edge_ok = false;
                const float wl = h_got_w[8u * 8u + r];
                const float exp_wl = (r == 0) ? 1.0f : 0.0f;
                if (!std::isfinite(wl) || std::fabs(wl - exp_wl) > 1e-6f) edge_ok = false;
                const float wa = h_got_w[9u * 8u + r];
                if (!std::isfinite(wa) || std::fabs(wa - (10.0f / 81.0f)) > 1e-6f) edge_ok = false;
                const float wn12 = h_got_w[12u * 8u + r];
                const float exp_n12 = (r < 5) ? (static_cast<float>(5 - r) / 15.0f) : 0.0f;
                if (!std::isfinite(wn12) || std::fabs(wn12 - exp_n12) > 1e-6f) edge_ok = false;
                if (r >= 5 && wn12 != 0.0f) edge_ok = false;
                for (int t_pn : {13, 17}) {
                    const float wn = h_got_w[static_cast<size_t>(t_pn) * 8u + r];
                    const float exp_n = (r < 5) ? 0.2f : 0.0f;
                    if (!std::isfinite(wn) || std::fabs(wn - exp_n) > 1e-6f) edge_ok = false;
                    if (r >= 5 && wn != 0.0f) edge_ok = false;
                }
                const float wfm = h_got_w[15u * 8u + r];
                if (!std::isfinite(wfm) || wfm <= 0.0f || wfm >= 1e-17f || std::fabs(wfm - exp_fmin) > 1e-22f) {
                    edge_ok = false;
                }
            }
            const float w_sub_ratio = h_got_w[2u * 8u + 0] / h_got_w[2u * 8u + 1];
            if (!std::isfinite(w_sub_ratio) || std::fabs(w_sub_ratio - 2.0f) > 1e-4f) edge_ok = false;
            if (!(h_got_w[2u * 8u + 1] < h_got_w[15u * 8u + 0] &&
                  h_got_w[15u * 8u + 0] < h_got_w[3u * 8u + 0] &&
                  h_got_w[3u * 8u + 0] < h_got_w[9u * 8u + 0] &&
                  h_got_w[9u * 8u + 0] < 0.125f)) {
                edge_ok = false;
            }
        }
        const ErrStats err_w = compute_err_f32(h_got_w.data(), h_ref_w.data(), h_ref_w.size());

        const double bytes = static_cast<double>(h_scores.size() + h_ref_ids.size() + h_ref_w.size()) * 4.0;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_moe_warp_top8_f32(d_scores.cptr(), d_ids.ptr(), d_w.ptr(),
                                          c.tokens, c.experts, c.renorm, nullptr));
        });
        const bool ok = can_ok && id_mismatches == 0 && edge_ok && err_w.max_abs < 1e-6f;
        law33::report_roofline(c.name, ok,
                               id_mismatches > 0 ? static_cast<float>(id_mismatches) : err_w.max_abs,
                               err_w.rel_l2, rm, "moe_warp_top8", fails);
    }
}

// Independent CPU IEEE-RNE reference for E2M1 quantization (with NaN -> 7, -0.0 preserved).
static uint8_t ref_quant_e2m1(float x) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 28) & 8u);
    if (std::isnan(x) || std::isinf(x)) return static_cast<uint8_t>(sign | 7u);
    const float ax = std::fabs(x);
    static constexpr float kVals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t best = 0u;
    float best_dist = std::fabs(ax - kVals[0]);
    for (uint8_t c = 1u; c < 8u; ++c) {
        const float d = std::fabs(ax - kVals[c]);
        if (d < best_dist || (d == best_dist && ((c & 1u) == 0u))) {
            best_dist = d;
            best = c;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

void test_quant_e2m1_branchless(const TestArgs& args, int& fails) {
    // 1. Exhaustive midpoints, +-eps perturbations, -0.0, +-NaN, +-Inf.
    {
        const float special[] = {
            +0.0f, -0.0f,
            std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            0.25f, std::nextafter(0.25f, 1.0f), -0.25f, std::nextafter(-0.25f, -1.0f),
            0.75f, std::nextafter(0.75f, 0.0f), -0.75f, std::nextafter(-0.75f, 0.0f),
            1.25f, std::nextafter(1.25f, 2.0f), -1.25f, std::nextafter(-1.25f, -2.0f),
            1.75f, std::nextafter(1.75f, 1.0f), -1.75f, std::nextafter(-1.75f, -1.0f),
            2.50f, std::nextafter(2.50f, 3.0f), -2.50f, std::nextafter(-2.50f, -3.0f),
            3.50f, std::nextafter(3.50f, 2.0f), -3.50f, std::nextafter(-3.50f, -2.0f),
            5.00f, std::nextafter(5.00f, 6.0f), -5.00f, std::nextafter(-5.00f, -6.0f),
            100.0f, -100.0f
        };
        const int32_t n = static_cast<int32_t>(sizeof(special) / sizeof(special[0]));
        std::vector<float> h_in(special, special + n);
        std::vector<uint8_t> h_ref(static_cast<size_t>(n / 2));
        for (int32_t i = 0; i < n / 2; ++i) {
            h_ref[static_cast<size_t>(i)] = static_cast<uint8_t>(
                ref_quant_e2m1(h_in[static_cast<size_t>(2 * i)]) |
                (ref_quant_e2m1(h_in[static_cast<size_t>(2 * i + 1)]) << 4));
        }

        law33::GuardedBuf<float> d_in(h_in.size());
        law33::GuardedBuf<uint8_t> d_out(h_ref.size());
        d_in.upload(h_in);
        d_out.poison_and_verify(1);

        ES_CHECK(es_quant_e2m1_branchless_u8(d_in.cptr(), d_out.ptr(), n, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("quant_e2m1_special_out") &&
                            d_in.verify_canaries("quant_e2m1_special_in");
        const auto h_got = d_out.download();
        int mismatches = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_got[i] != h_ref[i]) ++mismatches;
        }
        // Explicitly assert -0.0 -> 0x8 and +NaN -> 0x7, -NaN -> 0xF.
        const bool neg_zero_ok = ((h_got[0] >> 4) == 0x8u) && ((h_got[0] & 0xFu) == 0x0u);
        const bool nan_ok = ((h_got[1] & 0xFu) == 0x7u) && ((h_got[1] >> 4) == 0xFu);
        const bool ok = can_ok && mismatches == 0 && neg_zero_ok && nan_ok;
        report_case("quant_e2m1_branchless_edge_midpoints", ok,
                    static_cast<float>(mismatches), 0.0f, 0.0f, 0.0, 0.0, fails);
    }

    // 2. Real-dim throughput & parity.
    {
        const int32_t n = (args.iters <= 10) ? 262144 : 1048576;
        Xorshift32 rng(0xE2110001u);
        std::vector<float> h_in(static_cast<size_t>(n));
        for (auto& v : h_in) v = rng.next_f32(-8.0f, 8.0f);

        std::vector<uint8_t> h_ref(static_cast<size_t>(n / 2));
        for (int32_t i = 0; i < n / 2; ++i) {
            h_ref[static_cast<size_t>(i)] = static_cast<uint8_t>(
                ref_quant_e2m1(h_in[static_cast<size_t>(2 * i)]) |
                (ref_quant_e2m1(h_in[static_cast<size_t>(2 * i + 1)]) << 4));
        }

        law33::GuardedBuf<float> d_in(h_in.size());
        law33::GuardedBuf<uint8_t> d_out(h_ref.size());
        d_in.upload(h_in);
        d_out.poison_and_verify(1);

        ES_CHECK(es_quant_e2m1_branchless_u8(d_in.cptr(), d_out.ptr(), n, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("quant_e2m1_realdim_out");
        const auto h_got = d_out.download();
        int mismatches = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_got[i] != h_ref[i]) ++mismatches;
        }
        const double bytes = static_cast<double>(n) * 4.5;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_quant_e2m1_branchless_u8(d_in.cptr(), d_out.ptr(), n, nullptr));
        });
        const bool ok = can_ok && mismatches == 0;
        law33::report_roofline("quant_e2m1_branchless_realdim", ok,
                               static_cast<float>(mismatches), 0.0f, rm, "quant_e2m1", fails);
    }
}

void test_invalid_args(int& fails) {
    float f = 0.0f;
    int32_t i32 = 0;
    uint8_t u8 = 0u;
    const bool ok =
        (es_moe_entropy_temp_route_f32(nullptr, &f, nullptr, nullptr, 1, 16, 4.0f, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_moe_entropy_temp_route_f32(&f, nullptr, nullptr, nullptr, 1, 16, 4.0f, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_moe_entropy_temp_route_f32(&f, &f, nullptr, nullptr, 1, 16, 1.0f, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_moe_warp_top8_f32(&f, &i32, &f, 1, 7, 1, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_moe_warp_top8_f32(nullptr, &i32, &f, 1, 16, 1, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_quant_e2m1_branchless_u8(&f, &u8, 3, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_quant_e2m1_branchless_u8(nullptr, &u8, 16, nullptr) == ES_ERR_INVALID_ARG);
    report_case("moe_gap_fail_closed_invalid_args", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int fails = 0;
    law33::run_canary_self_test(fails);
    test_moe_entropy_temp_route(args, fails);
    test_moe_warp_top8(args, fails);
    test_quant_e2m1_branchless(args, fails);
    test_invalid_args(fails);
    std::printf("\nSummary: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
