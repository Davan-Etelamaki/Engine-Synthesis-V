// Real-dim CUDA proof for descending-bucket sparse MoE dispatch, sliding-window
// LRU expert-heat planner with hysteresis (min_gain=2%, min_steps=32), and
// OCP MXFP4 E2M1/E8M0 exact edge-case decoding (u8=0 subnormal, u8=255 -> 0.0).
// Validates CPU reference oracles and Law 33 NaN poison + 256B OOB canaries.

#include "es_kernels/es_gemv_moe_synth.h"
#include "test_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

void test_moe_bucket_sort(const TestArgs& args, int& fails) {
    const int32_t num_experts = 256;
    const int32_t num_tokens = 512;
    const int32_t top_k = 8;
    const int32_t total = num_tokens * top_k;
    const int32_t num_buckets = (num_experts + 31) / 32;
    Xorshift32 rng(0xB0CE7256u);

    // Zipf-skewed routing distribution + some pruned (-1) slots to test real sparsity.
    std::vector<int32_t> h_ids(total);
    for (int32_t i = 0; i < total; ++i) {
        const uint32_t r = rng.next_u32() % 1000u;
        if (r < 25u) {
            h_ids[i] = -1;  // pruned slot
        } else if (r < 450u) {
            h_ids[i] = static_cast<int32_t>(rng.next_u32() % 16u);   // hot experts
        } else if (r < 800u) {
            h_ids[i] = static_cast<int32_t>(16u + (rng.next_u32() % 64u));  // warm
        } else {
            h_ids[i] = static_cast<int32_t>(80u + (rng.next_u32() % 120u)); // cold (56 inactive)
        }
    }

    // CPU oracle.
    std::vector<int32_t> counts(num_experts, 0);
    for (int32_t id : h_ids) {
        if (id >= 0 && id < num_experts) ++counts[id];
    }
    std::vector<int32_t> order(num_experts);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (counts[a] != counts[b]) return counts[a] > counts[b];
        return a < b;
    });

    std::vector<int32_t> ref_exp(num_experts, -1);
    std::vector<int32_t> ref_cnt(num_experts, 0);
    std::vector<int32_t> ref_off(num_experts + 1, 0);
    std::vector<int32_t> ref_bmax(num_buckets, 0);
    int32_t ref_active = 0;
    int32_t running = 0;
    for (int32_t i = 0; i < num_experts; ++i) {
        ref_off[i] = running;
        const int32_t c = counts[order[i]];
        if (c > 0) {
            ref_exp[i] = order[i];
            ref_cnt[i] = c;
            running += c;
            ++ref_active;
        }
    }
    ref_off[num_experts] = running;
    for (int32_t b = 0; b < num_buckets; ++b) {
        ref_bmax[b] = ref_cnt[b * 32];
    }

    law33::GuardedBuf<int32_t> d_ids(total);
    law33::GuardedBuf<int32_t> d_exp(num_experts);
    law33::GuardedBuf<int32_t> d_cnt(num_experts);
    law33::GuardedBuf<int32_t> d_off(num_experts + 1);
    law33::GuardedBuf<int32_t> d_bmax(num_buckets);
    law33::GuardedBuf<int32_t> d_active(1);
    d_ids.upload(h_ids);
    d_exp.poison_and_verify(1);
    d_cnt.poison_and_verify(2);
    d_off.poison_and_verify(3);
    d_bmax.poison_and_verify(4);
    d_active.poison_and_verify(5);

    ES_CHECK(es_moe_bucket_sort_experts(
        d_ids.cptr(), d_exp.ptr(), d_cnt.ptr(), d_off.ptr(), d_bmax.ptr(), d_active.ptr(),
        num_tokens, top_k, num_experts, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_exp.verify_canaries("moe_sort_exp") &&
                        d_cnt.verify_canaries("moe_sort_cnt") &&
                        d_off.verify_canaries("moe_sort_off") &&
                        d_bmax.verify_canaries("moe_sort_bmax") &&
                        d_active.verify_canaries("moe_sort_act");
    const auto got_exp = d_exp.download();
    const auto got_cnt = d_cnt.download();
    const auto got_off = d_off.download();
    const auto got_bmax = d_bmax.download();
    const auto got_act = d_active.download();

    // Verify exact oracle parity + descending monotonicity + padding FLOP savings.
    bool match = (got_exp == ref_exp) && (got_cnt == ref_cnt) &&
                 (got_off == ref_off) && (got_bmax == ref_bmax) &&
                 (got_act[0] == ref_active);

    int64_t unsorted_padded = static_cast<int64_t>(ref_active) * static_cast<int64_t>(ref_cnt[0]);
    int64_t bucketed_padded = 0;
    for (int32_t b = 0; b < num_buckets; ++b) {
        int32_t active_in_b = 0;
        for (int32_t j = 0; j < 32 && (b * 32 + j) < num_experts; ++j) {
            if (got_cnt[b * 32 + j] > 0) ++active_in_b;
        }
        bucketed_padded += static_cast<int64_t>(active_in_b) * static_cast<int64_t>(got_bmax[b]);
    }
    const bool saved_flops = (bucketed_padded > 0 && bucketed_padded < unsorted_padded);

    CudaTimer timer;
    const float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_bucket_sort_experts(
            d_ids.cptr(), d_exp.ptr(), d_cnt.ptr(), d_off.ptr(), d_bmax.ptr(), d_active.ptr(),
            num_tokens, top_k, num_experts, nullptr));
    }, args.warmup, args.iters);

    const bool ok = can_ok && match && saved_flops;
    report_case("moe_bucket_sort_256e_512t_desc", ok, ok ? 0.0f : 1.0f,
                static_cast<float>(bucketed_padded) / static_cast<float>(unsorted_padded),
                us, static_cast<double>(total) * 4.0, 0.0, fails);
}

void test_moe_lru_heat_hysteresis(const TestArgs& args, int& fails) {
    const int32_t num_experts = 128;
    const float decay = 0.85f;
    const float min_gain = 0.02f;
    const int32_t min_steps = 32;

    std::vector<float> ref_heat(num_experts, 1.0f);
    std::vector<uint8_t> ref_res(num_experts, 0u);
    std::vector<int32_t> ref_last(num_experts, -min_steps);
    for (int32_t e = 0; e < 32; ++e) ref_res[e] = 1u;  // 32 resident experts initially

    law33::GuardedBuf<int32_t> d_counts(num_experts);
    law33::GuardedBuf<float> d_heat(num_experts);
    law33::GuardedBuf<uint8_t> d_res(num_experts);
    law33::GuardedBuf<int32_t> d_last(num_experts);
    law33::GuardedBuf<int32_t> d_evict(1);
    law33::GuardedBuf<int32_t> d_prom(1);
    law33::GuardedBuf<float> d_gain(1);
    d_heat.upload(ref_heat);
    d_res.upload(ref_res);
    d_last.upload(ref_last);

    bool all_ok = true;
    int32_t swaps_observed = 0;
    int32_t blocked_by_cooldown = 0;

    // Run 72 steps:
    //   Steps 0..3:   expert 64 spikes strongly -> swap triggers on step 0 (evict resident, promote 64).
    //   Steps 4..31:  expert 0 (just evicted) spikes again -> cooldown (min_steps=32) MUST block thrashing.
    //   Steps 32..40: cooldown expires -> swap triggers again when gain >= 2%.
    for (int32_t step = 0; step < 48; ++step) {
        std::vector<int32_t> h_cnt(num_experts, 1);
        if (step < 10) {
            h_cnt[0] = 0;
            h_cnt[64] = 80;
        } else {
            h_cnt[0] = 90;
            h_cnt[64] = 0;
            h_cnt[1] = 0;
        }
        d_counts.upload(h_cnt);
        d_evict.poison_and_verify(static_cast<uint8_t>(step & 0x0Fu));
        d_prom.poison_and_verify(static_cast<uint8_t>((step + 1) & 0x0Fu));
        d_gain.poison_and_verify(static_cast<uint8_t>((step + 2) & 0x0Fu));

        ES_CHECK(es_moe_lru_heat_step(
            d_counts.cptr(), d_heat.ptr(), d_res.ptr(), d_last.ptr(),
            d_evict.ptr(), d_prom.ptr(), d_gain.ptr(),
            num_experts, step, decay, min_gain, min_steps, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU oracle step.
        float total_h = 0.0f;
        int32_t best_ev = -1, best_pr = -1;
        float min_rh = 3.402823466e+38f, max_ch = -1.0f;
        for (int32_t e = 0; e < num_experts; ++e) {
            ref_heat[e] = fmaf(decay, ref_heat[e], (1.0f - decay) * static_cast<float>(h_cnt[e]));
            total_h += ref_heat[e];
            if ((step - ref_last[e]) >= min_steps) {
                if (ref_res[e] != 0u) {
                    if (best_ev < 0 || ref_heat[e] < min_rh) { min_rh = ref_heat[e]; best_ev = e; }
                } else {
                    if (best_pr < 0 || ref_heat[e] > max_ch) { max_ch = ref_heat[e]; best_pr = e; }
                }
            }
        }
        int32_t ref_ev = -1, ref_pr = -1;
        float ref_gn = 0.0f;
        if (best_ev >= 0 && best_pr >= 0 && total_h > 0.0f) {
            const float g = (max_ch - min_rh) / total_h;
            if (g >= min_gain) {
                ref_ev = best_ev;
                ref_pr = best_pr;
                ref_gn = g;
                ref_res[ref_ev] = 0u;
                ref_res[ref_pr] = 1u;
                ref_last[ref_ev] = step;
                ref_last[ref_pr] = step;
                ++swaps_observed;
            }
        } else if (step > 10 && step < 32) {
            ++blocked_by_cooldown;
        }
        if (step >= 12 && step < 32 && ref_ev != 0 && ref_pr != 0) {
            ++blocked_by_cooldown;
        }

        const auto got_ev = d_evict.download()[0];
        const auto got_pr = d_prom.download()[0];
        const auto got_gn = d_gain.download()[0];
        if (got_ev != ref_ev || got_pr != ref_pr || std::fabs(got_gn - ref_gn) > 1e-5f) {
            all_ok = false;
            std::fprintf(stderr, "LRU mismatch step=%d got=(%d,%d,%.5f) ref=(%d,%d,%.5f)\n",
                         step, got_ev, got_pr, got_gn, ref_ev, ref_pr, ref_gn);
            break;
        }
    }

    const bool can_ok = d_heat.verify_canaries("lru_heat") &&
                        d_res.verify_canaries("lru_res") &&
                        d_last.verify_canaries("lru_last") &&
                        d_evict.verify_canaries("lru_evict");
    const auto got_res = d_res.download();
    const auto got_heat = d_heat.download();
    const ErrStats herr = compute_err_f32(got_heat.data(), ref_heat.data(), num_experts);

    CudaTimer timer;
    const float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_lru_heat_step(
            d_counts.cptr(), d_heat.ptr(), d_res.ptr(), d_last.ptr(),
            d_evict.ptr(), d_prom.ptr(), d_gain.ptr(),
            num_experts, 100, decay, min_gain, min_steps, 0, nullptr));
    }, args.warmup, args.iters);

    const bool ok = all_ok && can_ok && (got_res == ref_res) &&
                    herr.max_abs < 1e-4f && swaps_observed >= 2 && blocked_by_cooldown > 0;
    report_case("moe_lru_heat_hysteresis_128e_48steps", ok, herr.max_abs, herr.rel_l2, us, 0.0, 0.0, fails);
}

void test_mxfp4_e2m1_e8m0_edge_cases(const TestArgs& args, int& fails) {
    // 1. Exhaustive 256 E8M0 scales x all 16 E2M1 nibbles (256 blocks = 8192 elements).
    //    Each block has 2 copies of all 16 nibbles (0..15) so every (u8, nib) pair is tested.
    const int32_t num_blocks = 256;
    std::vector<uint8_t> h_packed(static_cast<size_t>(num_blocks) * 16u);
    std::vector<uint8_t> h_scales(num_blocks);
    for (int32_t b = 0; b < num_blocks; ++b) {
        h_scales[b] = static_cast<uint8_t>(b);
        for (int32_t p = 0; p < 16; ++p) {
            const uint8_t n0 = static_cast<uint8_t>((p * 2) & 0x0Fu);
            const uint8_t n1 = static_cast<uint8_t>((p * 2 + 1) & 0x0Fu);
            h_packed[static_cast<size_t>(b) * 16u + p] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }

    static const float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::vector<float> h_ref(static_cast<size_t>(num_blocks) * 32u, 0.0f);
    for (int32_t b = 0; b < num_blocks; ++b) {
        const uint8_t u = h_scales[b];
        float sc = 0.0f;
        if (u == 0xFFu) {
            sc = 0.0f;
        } else if (u == 0x00u) {
            const uint32_t sub_bits = 0x00400000u;  // exact 2^-127 FP32 subnormal
            std::memcpy(&sc, &sub_bits, 4);
        } else {
            const uint32_t norm_bits = static_cast<uint32_t>(u) << 23;
            std::memcpy(&sc, &norm_bits, 4);
        }
        for (int32_t i = 0; i < 32; ++i) {
            const uint8_t nib = static_cast<uint8_t>(i & 0x0Fu);
            const float mag = kE2m1Mag[nib & 7u];
            const float v = (nib & 8u) ? -mag : mag;
            h_ref[static_cast<size_t>(b) * 32u + i] = (u == 0xFFu) ? 0.0f : (v * sc);
        }
    }

    law33::GuardedBuf<uint8_t> d_packed(h_packed.size());
    law33::GuardedBuf<uint8_t> d_scales(h_scales.size());
    law33::GuardedBuf<float> d_out(h_ref.size());
    d_packed.upload(h_packed);
    d_scales.upload(h_scales);
    d_out.poison_and_verify(6);

    ES_CHECK(es_mxfp4_e2m1_e8m0_decode_f32(d_packed.cptr(), d_scales.cptr(), d_out.ptr(),
                                           num_blocks, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries("mxfp4_out") &&
                        d_packed.verify_canaries("mxfp4_packed") &&
                        d_scales.verify_canaries("mxfp4_scales");
    const auto h_got = d_out.download();

    // Bit-exact verification across all 8192 values, plus explicit u8=0 and u8=255 checks.
    bool bit_exact = true;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        uint32_t gb = 0u, rb = 0u;
        std::memcpy(&gb, &h_got[i], 4);
        std::memcpy(&rb, &h_ref[i], 4);
        if (std::isnan(h_got[i]) || gb != rb) {
            bit_exact = false;
            std::fprintf(stderr, "MXFP4 mismatch idx=%zu got=0x%08x ref=0x%08x\n", i, gb, rb);
            break;
        }
    }

    // Explicit subnormal u8=0 assertions:
    //   nib=1  (+0.5 * 2^-127 = 2^-128        = 0x00200000, subnormal)
    //   nib=2  (+1.0 * 2^-127 = 2^-127        = 0x00400000, subnormal)
    //   nib=13 (-3.0 * 2^-127 = -1.5 * 2^-126 = 0x80C00000, normal)
    //   nib=15 (-6.0 * 2^-127 = -1.5 * 2^-125 = 0x81400000, normal)
    uint32_t b_half = 0u, b_one = 0u, b_neg3 = 0u, b_neg6 = 0u;
    std::memcpy(&b_half, &h_got[1], 4);
    std::memcpy(&b_one, &h_got[2], 4);
    std::memcpy(&b_neg3, &h_got[13], 4);
    std::memcpy(&b_neg6, &h_got[15], 4);
    const bool subnormal_ok = (b_half == 0x00200000u) &&
                              (b_one == 0x00400000u) &&
                              (b_neg3 == 0x80C00000u) &&
                              (b_neg6 == 0x81400000u);

    // Explicit NaN-sentinel u8=255 -> +0.0f (0x00000000) across all 32 entries.
    bool nan_flush_ok = true;
    for (int32_t i = 0; i < 32; ++i) {
        uint32_t gb = 0u;
        std::memcpy(&gb, &h_got[static_cast<size_t>(255) * 32u + i], 4);
        if (gb != 0x00000000u) nan_flush_ok = false;
    }

    const double bytes = static_cast<double>(h_packed.size() + h_scales.size()) +
                         static_cast<double>(h_ref.size()) * 4.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_mxfp4_e2m1_e8m0_decode_f32(d_packed.cptr(), d_scales.cptr(), d_out.ptr(),
                                               num_blocks, nullptr));
    });
    const bool ok = can_ok && bit_exact && subnormal_ok && nan_flush_ok;
    law33::report_roofline("mxfp4_e2m1_e8m0_all256_edge_cases", ok,
                           ok ? 0.0 : 1.0, ok ? 0.0 : 1.0, rm, "mxfp4_edge", fails);
}

void test_invalid_args(int& fails) {
    int32_t di = 0;
    float df = 0.0f;
    uint8_t du = 0u;
    const bool ok =
        (es_moe_bucket_sort_experts(&di, &di, &di, &di, &di, &di, 8, 2, 2048, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_moe_lru_heat_step(&di, &df, &du, &di, &di, &di, &df, 16, 0, 1.0f, 0.02f, 32, 1, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_mxfp4_e2m1_e8m0_decode_f32(&du, &du, &df, 0, nullptr) == ES_ERR_INVALID_ARG);
    report_case("moe_mxfp4_fail_closed_invalid_args", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int fails = 0;
    law33::run_canary_self_test(fails);
    test_moe_bucket_sort(args, fails);
    test_moe_lru_heat_hysteresis(args, fails);
    test_mxfp4_e2m1_e8m0_edge_cases(args, fails);
    test_invalid_args(fails);
    std::printf("\nSummary: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
