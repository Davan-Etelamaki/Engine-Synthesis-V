// Scope: Ops sampler, MTP draft, NaN-poison determinism, uniprefill compact, decode graph, and EXL3 Hadamard dequant proofs.
// Targets: es_sample_top_k_p*, es_ops_mtp_*, es_uniprefill_*, es_dequant_exl3_had*.
// Invariants: Exact determinism, NaN poison/readback, OOB canary sabotage, and CUDA-event roofline.
#include "es_kernels/eg2.h"
#include "es_kernels/ops.h"
#include "test_common.cuh"
#include "exl3_ref.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

namespace {

// ============================================================================

struct SamplerBenchResult {
    float sample_top_k_p_us = 0.0f;
    float sampler_topk_speedup = 0.0f;
};

SamplerBenchResult run_ops_sampler_tests(const TestArgs& args, int& fails) {
    // 3f. Greedy + logprobs (both small vocab=1024 and multi-CTA vocab=16384)
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t bsz = 2;
        const int32_t vocab = (ci == 0) ? 1024 : 16384;
        Xorshift32 rng(0x5A01u + (uint32_t)ci);
        std::vector<float> h_logits((size_t)bsz * vocab);
        fill_rand_f32(h_logits, rng, -4.0f, 4.0f);
        h_logits[0 * vocab + 317] = 9.25f;
        h_logits[1 * vocab + (vocab - 13)] = 10.5f;

        std::vector<int32_t> ref_tok(bsz);
        std::vector<float> ref_lp(bsz);
        for (int32_t b = 0; b < bsz; ++b) {
            const float* row = h_logits.data() + (size_t)b * vocab;
            int32_t best = 0;
            float max_v = row[0];
            for (int32_t v = 1; v < vocab; ++v) {
                if (row[v] > max_v) { max_v = row[v]; best = v; }
            }
            double sum_e = 0.0;
            for (int32_t v = 0; v < vocab; ++v) sum_e += std::exp((double)row[v] - max_v);
            ref_tok[b] = best;
            ref_lp[b] = max_v - (max_v + (float)std::log(sum_e));
        }

        float *d_logits = nullptr, *d_lp = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lp, (size_t)bsz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                       bsz, vocab, 0, 0.0f, 20, 0.9f, 1.0f, 0.0f, 0.0f, 42ULL, nullptr));
        }, args.warmup, args.iters);

        std::vector<int32_t> got_tok(bsz);
        std::vector<float> got_lp(bsz);
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_lp.data(), d_lp, (size_t)bsz * sizeof(float), cudaMemcpyDeviceToHost));

        float lp_err = 0.0f;
        bool tok_ok = true;
        for (int32_t b = 0; b < bsz; ++b) {
            if (got_tok[b] != ref_tok[b]) tok_ok = false;
            lp_err = std::max(lp_err, std::fabs(got_lp[b] - ref_lp[b]));
        }

        // Also test top_k == 1 greedy path with temperature > 0
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   bsz, vocab, 0, 0.8f, 1, 0.9f, 1.0f, 0.0f, 0.0f, 42ULL, nullptr));
        std::vector<int32_t> got_tok_k1(bsz);
        CUDA_CHECK(cudaMemcpy(got_tok_k1.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int32_t b = 0; b < bsz; ++b) {
            if (got_tok_k1[b] != ref_tok[b]) tok_ok = false;
        }

        bool pass = tok_ok && (lp_err < 1e-4f);
        char label[64];
        std::snprintf(label, sizeof(label), "ops_sample_greedy_v%d", vocab);
        report_case(label, pass, lp_err, 0.0f, us, (double)h_logits.size() * sizeof(float), 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_lp));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3g. Stochastic temperature + top_k + top_p nucleus validity (multi-CTA vocab=16384)
    {
        const int32_t vocab = 16384;
        const float temp = 0.8f;
        const int32_t top_k = 16;
        const float top_p = 0.85f;
        Xorshift32 rng(0x5A02u);
        std::vector<float> h_logits((size_t)vocab);
        fill_rand_f32(h_logits, rng, -5.0f, -1.0f);
        // Plant 10 competing top tokens with clear margin above background
        for (int i = 0; i < 10; ++i) {
            h_logits[(size_t)(100 + i * 73)] = 5.0f - 0.18f * (float)i;
        }

        std::vector<int32_t> order((size_t)vocab);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
            return (h_logits[a] != h_logits[b]) ? (h_logits[a] > h_logits[b]) : (a < b);
        });
        float max_s = h_logits[order[0]] / temp;
        std::vector<double> probs((size_t)top_k);
        double p_sum = 0.0;
        for (int i = 0; i < top_k; ++i) {
            probs[i] = std::exp((double)h_logits[order[i]] / temp - max_s);
            p_sum += probs[i];
        }
        std::set<int32_t> nucleus;
        double cdf = 0.0;
        for (int i = 0; i < top_k; ++i) {
            if (i == 0 || cdf < (double)top_p) nucleus.insert(order[i]);
            cdf += probs[i] / p_sum;
        }
        // Full vocab logsumexp for logprob check
        double full_sum = 0.0;
        for (int32_t v = 0; v < vocab; ++v) full_sum += std::exp((double)h_logits[v] / temp - max_s);
        float full_logz = max_s + (float)std::log(full_sum);

        float *d_logits = nullptr, *d_lp = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lp, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

        int invalid = 0;
        float max_lp_err = 0.0f;
        std::set<int32_t> seen;
        for (uint64_t s = 1; s <= 64; ++s) {
            ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                       1, vocab, 0, temp, top_k, top_p,
                                       1.0f, 0.0f, 0.0f, s * 0x9E3779B97F4A7C15ULL + 11ULL, nullptr));
            int32_t tok = -1;
            float lp = 0.0f;
            CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&lp, d_lp, sizeof(float), cudaMemcpyDeviceToHost));
            if (!nucleus.count(tok)) ++invalid;
            seen.insert(tok);
            float exp_lp = h_logits[tok] / temp - full_logz;
            max_lp_err = std::max(max_lp_err, std::fabs(lp - exp_lp));
        }

        // Also exercise pure temperature (top_k=0, top_p=1.0) and pure top_p (top_k=0, top_p=0.85)
        int32_t tok_pt = -1, tok_tp = -1;
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   1, vocab, 0, temp, 0, 1.0f, 1.0f, 0.0f, 0.0f, 777ULL, nullptr));
        CUDA_CHECK(cudaMemcpy(&tok_pt, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   1, vocab, 0, temp, 0, top_p, 1.0f, 0.0f, 0.0f, 888ULL, nullptr));
        CUDA_CHECK(cudaMemcpy(&tok_tp, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool aux_ok = (tok_pt >= 0 && tok_pt < vocab) && (tok_tp >= 0 && tok_tp < vocab);

        bool pass = (invalid == 0) && (seen.size() >= 2) && (max_lp_err < 1e-3f) && aux_ok;
        report_case("ops_sample_topk_topp_temp_v16k", pass, max_lp_err, (float)invalid, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_lp));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3h. Repetition / presence / frequency penalties
    {
        const int32_t vocab = 4096;
        const int32_t hist_stride = 16;
        const float rep_p = 1.5f, freq_p = 0.8f, pres_p = 0.5f;
        Xorshift32 rng(0x5A03u);
        std::vector<float> h_logits((size_t)vocab);
        fill_rand_f32(h_logits, rng, -2.0f, 2.0f);
        h_logits[100] = 6.0f;   // in history 3 times -> 6/1.5 - 0.5 - 3*0.8 = 1.1
        h_logits[200] = -2.0f;  // in history 1 time  -> -2*1.5 - 0.5 - 0.8 = -4.3
        h_logits[300] = 4.5f;   // not in history -> becomes new argmax!

        std::vector<int32_t> h_hist = {100, 200, 100, 100};
        h_hist.resize((size_t)hist_stride, -1);
        int32_t h_hlen = 4;

        std::vector<float> ref_logits = h_logits;
        auto apply_ref = [&](int32_t tok, int32_t cnt) {
            float cur = ref_logits[tok];
            cur = (cur > 0.0f) ? (cur / rep_p) : (cur * rep_p);
            cur -= pres_p;
            cur -= freq_p * (float)cnt;
            ref_logits[tok] = cur;
        };
        apply_ref(100, 3);
        apply_ref(200, 1);

        float* d_logits = nullptr;
        int32_t *d_hist = nullptr, *d_hlen = nullptr, *d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hlen, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hlen, &h_hlen, sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_sample_top_k_p(d_logits, d_hist, d_hlen, d_tok, nullptr,
                                   1, vocab, hist_stride, 0.0f, 1, 1.0f,
                                   rep_p, freq_p, pres_p, 1ULL, nullptr));

        int32_t got_tok = -1;
        std::vector<float> got_logits((size_t)vocab);
        CUDA_CHECK(cudaMemcpy(&got_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(got_logits.data(), ref_logits.data(), (size_t)vocab);
        bool pass = (got_tok == 300) && (e.max_abs < 1e-5f);
        report_case("ops_sample_rep_freq_pres_penalties", pass, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_hlen));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3i. es_min_p_filter_f32 (both small vocab=1024 and multi-CTA vocab=16384)
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 2;
        const int32_t vocab = (ci == 0) ? 1024 : 16384;
        const float min_p = 0.1f;
        const float inv_temp = 1.25f;
        Xorshift32 rng(0x5A04u + (uint32_t)ci);
        std::vector<float> h_logits((size_t)rows * vocab);
        fill_rand_f32(h_logits, rng, -5.0f, 5.0f);

        std::vector<float> ref = h_logits;
        for (int32_t r = 0; r < rows; ++r) {
            float* row = ref.data() + (size_t)r * vocab;
            float max_v = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < vocab; ++v) max_v = std::max(max_v, row[v]);
            float thresh = max_v + std::log(min_p) / inv_temp;
            for (int32_t v = 0; v < vocab; ++v) {
                if (row[v] < thresh) row[v] = -std::numeric_limits<float>::infinity();
            }
        }

        float* d_logits = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_min_p_filter_f32(d_logits, vocab, rows, min_p, inv_temp, nullptr));

        std::vector<float> got(h_logits.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_logits, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        int mismatches = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            bool g_inf = std::isinf(got[i]) && (got[i] < 0.0f);
            bool r_inf = std::isinf(ref[i]) && (ref[i] < 0.0f);
            if (g_inf != r_inf) {
                ++mismatches;
            } else if (!g_inf && std::fabs(got[i] - ref[i]) > 1e-6f) {
                ++mismatches;
            }
        }

        char label[64];
        std::snprintf(label, sizeof(label), "ops_min_p_filter_f32_v%d", vocab);
        report_case(label, mismatches == 0, (float)mismatches, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
    }

    // 3j. es_apply_logit_bias_f32
    {
        const int32_t vocab = 4096;
        Xorshift32 rng(0x5A05u);
        std::vector<float> h_logits((size_t)vocab);
        fill_rand_f32(h_logits, rng, -3.0f, 3.0f);
        std::vector<int32_t> h_ids = {0, 17, 512, 4095, -1, 4096};  // last two OOB -> ignored
        std::vector<float> h_deltas = {2.5f, -10.0f, 4.25f, 1.75f, 99.0f, 99.0f};

        std::vector<float> ref = h_logits;
        for (size_t i = 0; i < h_ids.size(); ++i) {
            if (h_ids[i] >= 0 && h_ids[i] < vocab) ref[(size_t)h_ids[i]] += h_deltas[i];
        }

        float *d_logits = nullptr, *d_deltas = nullptr;
        int32_t* d_ids = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_deltas, h_deltas.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_deltas, h_deltas.data(), h_deltas.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_apply_logit_bias_f32(d_logits, d_ids, d_deltas, (int32_t)h_ids.size(), vocab, nullptr));

        std::vector<float> got((size_t)vocab);
        CUDA_CHECK(cudaMemcpy(got.data(), d_logits, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f32(got.data(), ref.data(), (size_t)vocab);
        report_case("ops_apply_logit_bias_f32", e.max_abs < 1e-6f, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_deltas));
    }

    // 3k. es_apply_token_bitmask_f32 (grammar bitmask, non-multiple-of-32 vocab)
    {
        const int32_t rows = 3;
        const int32_t vocab = 1000;
        const int32_t words = (vocab + 31) >> 5;
        Xorshift32 rng(0x5A06u);
        std::vector<float> h_logits((size_t)rows * vocab);
        fill_rand_f32(h_logits, rng, -2.0f, 2.0f);
        std::vector<uint32_t> h_mask((size_t)rows * words, 0u);
        // Allow only specific tokens per row
        const int32_t allowed[3] = {42, 511, 999};
        for (int32_t r = 0; r < rows; ++r) {
            int32_t t = allowed[r];
            h_mask[(size_t)r * words + (t >> 5)] |= (1u << (t & 31));
            h_logits[(size_t)r * vocab + 0] = 99.0f;  // disallowed decoy
            h_logits[(size_t)r * vocab + t] = 1.5f;   // allowed winner
        }

        float* d_logits = nullptr;
        uint32_t* d_mask = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)rows * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_apply_token_bitmask_f32(d_logits, d_mask, vocab, rows, nullptr));
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr,
                                   rows, vocab, 0, 0.0f, 1, 1.0f, 1.0f, 0.0f, 0.0f, 1ULL, nullptr));

        std::vector<float> got_l(h_logits.size());
        std::vector<int32_t> got_t((size_t)rows);
        CUDA_CHECK(cudaMemcpy(got_l.data(), d_logits, got_l.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_t.data(), d_tok, got_t.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        int mismatches = 0;
        for (int32_t r = 0; r < rows; ++r) {
            if (got_t[r] != allowed[r]) ++mismatches;
            for (int32_t v = 0; v < vocab; ++v) {
                float gv = got_l[(size_t)r * vocab + v];
                if (v == allowed[r]) {
                    if (std::fabs(gv - 1.5f) > 1e-6f) ++mismatches;
                } else {
                    if (!(std::isinf(gv) && gv < 0.0f)) ++mismatches;
                }
            }
        }
        report_case("ops_apply_token_bitmask_f32_r3_v1000", mismatches == 0,
                    (float)mismatches, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_mask));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3l. Benchmark: es_sample_top_k_p (FP32) vs es_sample_top_k_p_raw_f16 (FP16) at 248320 vocab
    SamplerBenchResult bench{};
    {
        const int32_t vocab = 248320;
        const int32_t top_k = 20;
        const float top_p = 0.9f;
        const float temp = 0.8f;
        Xorshift32 rng(0x5A07u);
        std::vector<half> h_f16((size_t)vocab);
        std::vector<float> h_f32((size_t)vocab);
        for (int32_t v = 0; v < vocab; ++v) {
            half hv = f32_to_f16(rng.next_f32(-6.0f, 1.0f));
            h_f16[v] = hv;
            h_f32[v] = f16_to_f32(hv);
        }
        for (int i = 0; i < 12; ++i) {
            half hv = f32_to_f16(6.0f - 0.15f * (float)i);
            h_f16[(size_t)(1000 + i * 197)] = hv;
            h_f32[(size_t)(1000 + i * 197)] = f16_to_f32(hv);
        }

        half* d_f16 = nullptr;
        float* d_f32 = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_f16, h_f16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_f32, h_f32.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_f16, h_f16.data(), h_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_f32, h_f32.data(), h_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float old_us = timer.measure_us([&]() {
            ES_CHECK(es_sample_top_k_p(d_f32, nullptr, nullptr, d_tok, nullptr,
                                       1, vocab, 0, temp, top_k, top_p,
                                       1.0f, 0.0f, 0.0f, 42ULL, nullptr));
        }, args.warmup, args.iters);
        float raw_us = timer.measure_us([&]() {
            ES_CHECK(es_sample_top_k_p_raw_f16(d_f16, vocab, temp, top_k, top_p, 42ULL, d_tok, nullptr));
        }, args.warmup, args.iters);

        bench.sample_top_k_p_us = old_us;
        bench.sampler_topk_speedup = (raw_us > 0.0f) ? (old_us / raw_us) : 0.0f;

        report_case("ops_sample_topk_bench_v248320", bench.sampler_topk_speedup > 0.0f,
                    0.0f, bench.sampler_topk_speedup, raw_us, (double)vocab * sizeof(half), 0.0, fails);

        CUDA_CHECK(cudaFree(d_f16));
        CUDA_CHECK(cudaFree(d_f32));
        CUDA_CHECK(cudaFree(d_tok));
    }

    // 3m. All-NaN fail-closed sentinel (-1) proof for raw FP16 greedy and top-k paths (incl. scalar tail 5000..5002)
    {
        const int32_t vocabs[2] = {4096, 5003};
        for (int vi = 0; vi < 2; ++vi) {
            const int32_t v = vocabs[vi];
            std::vector<half> h_nan((size_t)v, __ushort_as_half(0x7E00u));
            law33::GuardedBuf<half> d_nan((size_t)v);
            law33::GuardedBuf<int32_t> d_out(1);
            d_nan.upload(h_nan);

            d_out.poison_and_verify();
            es_status_t st0 = es_sample_top_k_p_raw_f16(d_nan.ptr(), v, 0.0f, 0, 1.0f, 42ULL, d_out.ptr(), nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int32_t got0 = d_out.download()[0];

            d_out.poison_and_verify(1);
            es_status_t st1 = es_sample_top_k_p_raw_f16(d_nan.ptr(), v, 0.8f, 1, 0.9f, 42ULL, d_out.ptr(), nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int32_t got1 = d_out.download()[0];

            d_out.poison_and_verify(2);
            es_status_t st2 = es_sample_top_k_p_raw_f16(d_nan.ptr(), v, 0.8f, 8, 0.9f, 42ULL, d_out.ptr(), nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int32_t got2 = d_out.download()[0];

            // Positive control: one finite element among NaNs (use scalar tail index v-1 for unaligned vocab).
            const int32_t want_pos = (v == 5003) ? 5002 : (v - 19);
            h_nan[(size_t)want_pos] = f32_to_f16(-10.0f);
            d_nan.upload(h_nan);
            d_out.poison_and_verify(3);
            es_status_t stp0 = es_sample_top_k_p_raw_f16(d_nan.ptr(), v, 0.0f, 0, 1.0f, 42ULL, d_out.ptr(), nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int32_t got_pos0 = d_out.download()[0];

            d_out.poison_and_verify(4);
            es_status_t stp2 = es_sample_top_k_p_raw_f16(d_nan.ptr(), v, 0.8f, 8, 0.9f, 42ULL, d_out.ptr(), nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int32_t got_pos2 = d_out.download()[0];

            const bool can_ok = d_nan.verify_canaries("raw_f16_all_nan_in") && d_out.verify_canaries("raw_f16_all_nan_out");
            const bool ok = can_ok && st0 == ES_OK && st1 == ES_OK && st2 == ES_OK &&
                            stp0 == ES_OK && stp2 == ES_OK &&
                            got0 == -1 && got1 == -1 && got2 == -1 &&
                            got_pos0 == want_pos && got_pos2 == want_pos;
            char name_buf[64];
            std::snprintf(name_buf, sizeof(name_buf), "ops_raw_f16_all_nan_v%d", v);
            report_case(name_buf, ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
        }
    }

    return bench;
}

void run_ops_mtp_draft_tests(const TestArgs& args, int& fails) {
    // Test both small vocab (fallback argmax) and large vocab (fast argmax)
    const int32_t vocabs[2] = {1024, 8192};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t bsz = 2;
        const int32_t hidden_dim = 256;
        const int32_t vocab_size = vocabs[ci];
        const float rms_eps = 1e-6f;
        Xorshift32 rng(0x117F01u + (uint32_t)ci);

        std::vector<half> h_hidden((size_t)bsz * hidden_dim);
        std::vector<half> h_emb((size_t)bsz * hidden_dim);
        std::vector<half> h_norm((size_t)hidden_dim);
        std::vector<half> h_proj((size_t)hidden_dim * 2 * hidden_dim);
        std::vector<half> h_lm((size_t)vocab_size * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.5f, 0.5f);
        fill_rand_f16(h_emb, rng, -0.5f, 0.5f);
        fill_rand_f16(h_norm, rng, 0.5f, 1.5f);
        fill_rand_f16(h_proj, rng, -0.25f, 0.25f);
        fill_rand_f16(h_lm, rng, -0.25f, 0.25f);

        // CPU reference matching mtp_fusion_proj_kernel + mtp_lm_head_kernel + argmax
        std::vector<float> ref_next((size_t)bsz * hidden_dim, 0.0f);
        std::vector<float> ref_logits((size_t)bsz * vocab_size, 0.0f);
        std::vector<int32_t> ref_tok((size_t)bsz, 0);

        for (int32_t b = 0; b < bsz; ++b) {
            const half* hr = h_hidden.data() + (size_t)b * hidden_dim;
            const half* er = h_emb.data() + (size_t)b * hidden_dim;
            double h_sq = 0.0, e_sq = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float hv = f16_to_f32(hr[d]);
                float ev = f16_to_f32(er[d]);
                h_sq += (double)hv * hv;
                e_sq += (double)ev * ev;
            }
            float inv_h = 1.0f / std::sqrt((float)(h_sq / hidden_dim) + rms_eps);
            float inv_e = 1.0f / std::sqrt((float)(e_sq / hidden_dim) + rms_eps);

            std::vector<float> nh((size_t)hidden_dim), ne((size_t)hidden_dim);
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float nw = f16_to_f32(h_norm[d]);
                nh[d] = f16_to_f32(f32_to_f16(f16_to_f32(hr[d]) * inv_h * nw));
                ne[d] = f16_to_f32(f32_to_f16(f16_to_f32(er[d]) * inv_e * nw));
            }
            for (int32_t col = 0; col < hidden_dim; ++col) {
                const half* wc = h_proj.data() + (size_t)col * 2 * hidden_dim;
                double acc = 0.0;
                for (int32_t k = 0; k < hidden_dim; ++k) {
                    acc += (double)nh[k] * f16_to_f32(wc[k]) + (double)ne[k] * f16_to_f32(wc[hidden_dim + k]);
                }
                ref_next[(size_t)b * hidden_dim + col] = f16_to_f32(f32_to_f16((float)acc));
            }

            float best_v = -std::numeric_limits<float>::infinity();
            int32_t best_i = 0;
            for (int32_t v = 0; v < vocab_size; ++v) {
                const half* lw = h_lm.data() + (size_t)v * hidden_dim;
                double acc = 0.0;
                for (int32_t k = 0; k < hidden_dim; ++k) {
                    acc += (double)ref_next[(size_t)b * hidden_dim + k] * f16_to_f32(lw[k]);
                }
                float lv = (float)acc;
                ref_logits[(size_t)b * vocab_size + v] = lv;
                if (lv > best_v) {
                    best_v = lv;
                    best_i = v;
                }
            }
            ref_tok[b] = best_i;
        }

        half *d_hidden = nullptr, *d_emb = nullptr, *d_norm = nullptr, *d_proj = nullptr, *d_lm = nullptr, *d_next = nullptr;
        float* d_logits = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_norm, h_norm.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_lm, h_lm.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_next, ref_next.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_logits, ref_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lm, h_lm.data(), h_lm.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_mtp_draft_step(d_hidden, d_emb, d_proj, d_norm, d_lm,
                                       d_next, d_logits, d_tok,
                                       bsz, hidden_dim, vocab_size, rms_eps, nullptr));
        }, args.warmup, args.iters);

        std::vector<half> got_next(ref_next.size());
        std::vector<float> got_logits(ref_logits.size());
        std::vector<int32_t> got_tok((size_t)bsz);
        CUDA_CHECK(cudaMemcpy(got_next.data(), d_next, got_next.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        ErrStats en = compute_err_f16(got_next.data(), ref_next.data(), ref_next.size());
        ErrStats el = compute_err_f32(got_logits.data(), ref_logits.data(), ref_logits.size());
        bool tok_ok = (got_tok == ref_tok);
        bool pass = tok_ok && (en.max_abs < 1e-2f && en.rel_l2 < 5e-3f) &&
                    (el.max_abs < 5e-2f && el.rel_l2 < 5e-3f);

        char label[64];
        std::snprintf(label, sizeof(label), "ops_mtp_draft_step_b%d_d%d_v%d", bsz, hidden_dim, vocab_size);
        report_case(label, pass, std::max(en.max_abs, el.max_abs), std::max(en.rel_l2, el.rel_l2),
                    us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_hidden));
        CUDA_CHECK(cudaFree(d_emb));
        CUDA_CHECK(cudaFree(d_norm));
        CUDA_CHECK(cudaFree(d_proj));
        CUDA_CHECK(cudaFree(d_lm));
        CUDA_CHECK(cudaFree(d_next));
        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_tok));
    }
}

void run_ops_sampler_determinism_and_nan_poison(int& fails) {
    constexpr int kRuns = 10;
    bool ok = true;

    auto poison_f16 = [&](half* d_ptr, size_t n, bool verify_landed) -> bool {
        std::vector<uint16_t> h_nan(n, 0x7E00u);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        half probe;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(half), cudaMemcpyDeviceToHost));
        return std::isnan(f16_to_f32(probe));
    };
    auto poison_f32 = [&](float* d_ptr, size_t n, bool verify_landed) -> bool {
        uint32_t nan_bits = 0x7FC00000u;
        float nan_f = 0.0f;
        std::memcpy(&nan_f, &nan_bits, sizeof(nan_f));
        std::vector<float> h_nan(n, nan_f);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        float probe = 0.0f;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(float), cudaMemcpyDeviceToHost));
        return std::isnan(probe);
    };
    auto has_nan_or_inf_f16 = [&](const std::vector<half>& v) -> bool {
        for (half h : v) {
            float f = f16_to_f32(h);
            if (std::isnan(f) || std::isinf(f)) return true;
        }
        return false;
    };

    // 1. es_rmsnorm_f16: 10-run bit-exact determinism + NaN poison
    {
        const int32_t rows = 4, hidden_dim = 1024;
        const float eps = 1e-6f;
        Xorshift32 rng(0xDE7E10u);
        std::vector<half> h_x((size_t)rows * hidden_dim), h_w((size_t)hidden_dim);
        fill_rand_f16(h_x, rng, -0.8f, 0.8f);
        fill_rand_f16(h_w, rng, -0.4f, 0.4f);

        half *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

        std::vector<half> ref_out(h_x.size()), cur_out(h_x.size());
        for (int run = 0; run < kRuns; ++run) {
            if (!poison_f16(d_out, cur_out.size(), run == 0)) ok = false;
            ES_CHECK(es_rmsnorm_f16(d_x, d_w, nullptr, d_out, rows, hidden_dim, eps, 0, 1, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_out.data(), d_out, cur_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
            if (has_nan_or_inf_f16(cur_out)) ok = false;
            if (run == 0) {
                ref_out = cur_out;
            } else if (std::memcmp(cur_out.data(), ref_out.data(), cur_out.size() * sizeof(half)) != 0) {
                ok = false;
            }
        }
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 2. es_rope_yarn_f16: 10-run bit-exact determinism + NaN poison
    {
        const int32_t rows = 4, num_q_heads = 8, num_kv_heads = 2, head_dim = 128, rotary_dim = 64;
        Xorshift32 rng(0xDE7E11u);
        std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
        std::vector<half> h_k((size_t)rows * num_kv_heads * head_dim);
        fill_rand_f16(h_q, rng, -0.8f, 0.8f);
        fill_rand_f16(h_k, rng, -0.8f, 0.8f);
        std::vector<int32_t> h_pos = {17, 330, 1024, 4097};

        half *d_q = nullptr, *d_k = nullptr;
        int32_t* d_pos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<half> ref_q(h_q.size()), ref_k(h_k.size()), cur_q(h_q.size()), cur_k(h_k.size());
        for (int run = 0; run < kRuns; ++run) {
            if (!poison_f16(d_q, h_q.size(), run == 0)) ok = false;
            if (!poison_f16(d_k, h_k.size(), run == 0)) ok = false;
            CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
            ES_CHECK(es_rope_yarn_f16(d_q, d_k, d_pos, rows, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                                      1000000.0f, 4.0f, 1.1386f, 32.0f, 1.0f, 32768, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_q.data(), d_q, cur_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_k.data(), d_k, cur_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
            if (has_nan_or_inf_f16(cur_q) || has_nan_or_inf_f16(cur_k)) ok = false;
            if (run == 0) {
                ref_q = cur_q; ref_k = cur_k;
            } else if (std::memcmp(cur_q.data(), ref_q.data(), cur_q.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_k.data(), ref_k.data(), cur_k.size() * sizeof(half)) != 0) {
                ok = false;
            }
        }
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_pos));
    }

    // 3. es_sample_top_k_p (greedy): 10-run bit-exact determinism + NaN poison
    {
        const int32_t bsz = 4, vocab = 4096;
        Xorshift32 rng(0xDE7E12u);
        std::vector<float> h_logits((size_t)bsz * vocab);
        fill_rand_f32(h_logits, rng, -5.0f, 2.0f);
        for (int32_t b = 0; b < bsz; ++b) {
            h_logits[(size_t)b * vocab + (size_t)(123 + b * 777)] = 9.5f;
        }

        float *d_logits = nullptr, *d_lp = nullptr;
        int32_t* d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lp, (size_t)bsz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));

        std::vector<int32_t> ref_tok((size_t)bsz), cur_tok((size_t)bsz);
        std::vector<float> ref_lp((size_t)bsz), cur_lp((size_t)bsz);
        std::vector<int32_t> h_bad_tok((size_t)bsz, -999999);
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tok, h_bad_tok.data(), h_bad_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            if (!poison_f32(d_lp, (size_t)bsz, run == 0)) ok = false;
            ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                       bsz, vocab, 0, 0.0f, 1, 1.0f, 1.0f, 0.0f, 0.0f, 12345ULL, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_tok.data(), d_tok, cur_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_lp.data(), d_lp, cur_lp.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int32_t b = 0; b < bsz; ++b) {
                if (cur_tok[b] < 0 || cur_tok[b] >= vocab) ok = false;
                if (std::isnan(cur_lp[b]) || std::isinf(cur_lp[b])) ok = false;
            }
            if (run == 0) {
                ref_tok = cur_tok; ref_lp = cur_lp;
            } else if (std::memcmp(cur_tok.data(), ref_tok.data(), cur_tok.size() * sizeof(int32_t)) != 0 ||
                       std::memcmp(cur_lp.data(), ref_lp.data(), cur_lp.size() * sizeof(float)) != 0) {
                ok = false;
            }
        }
        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_lp));
        CUDA_CHECK(cudaFree(d_tok));
    }

    report_case("ops_sampler_determinism_and_nan_poison", ok, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

void run_ops_mtp_draft_all_nan_sentinel(int& fails) {
    // 1. es_mtp_draft_step at vocab=4096 hits es_ops_try_fast_argmax_f32 -> argmax_stage2_kernel<false>.
    {
        constexpr int32_t kBsz = 2;
        constexpr int32_t kHidden = 64;
        constexpr int32_t kVocab = 4096;
        constexpr int32_t kTarget = 4077;
        std::vector<half> h_hidden((size_t)kBsz * kHidden);
        for (int32_t d = 0; d < kHidden; ++d) {
            h_hidden[(size_t)d] = __ushort_as_half(0x7E00u);
            h_hidden[(size_t)kHidden + (size_t)d] = f32_to_f16(1.0f);
        }
        std::vector<half> h_proj((size_t)kHidden * 2 * kHidden, f32_to_f16(0.125f));
        std::vector<half> h_lm((size_t)kVocab * kHidden, f32_to_f16(-0.25f));
        for (int32_t d = 0; d < kHidden; ++d) {
            h_lm[(size_t)kTarget * kHidden + (size_t)d] = f32_to_f16(1.0f);
        }

        law33::GuardedBuf<half> d_hidden(h_hidden.size());
        law33::GuardedBuf<half> d_proj(h_proj.size());
        law33::GuardedBuf<half> d_lm(h_lm.size());
        law33::GuardedBuf<half> d_next((size_t)kBsz * kHidden);
        law33::GuardedBuf<float> d_logits((size_t)kBsz * kVocab);
        law33::GuardedBuf<int32_t> d_tok((size_t)kBsz);

        d_hidden.upload(h_hidden);
        d_proj.upload(h_proj);
        d_lm.upload(h_lm);
        d_next.poison_and_verify();
        d_logits.poison_and_verify();
        d_tok.poison_and_verify();

        half probe_h;
        CUDA_CHECK(cudaMemcpy(&probe_h, d_hidden.ptr(), sizeof(half), cudaMemcpyDeviceToHost));
        const bool nan_landed = std::isnan(f16_to_f32(probe_h));

        const es_status_t st = es_mtp_draft_step(
            d_hidden.ptr(), nullptr, d_proj.ptr(), nullptr, d_lm.ptr(),
            d_next.ptr(), d_logits.ptr(), d_tok.ptr(),
            kBsz, kHidden, kVocab, 1e-5f, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_hidden.verify_canaries("mtp_all_nan_hidden") &&
                            d_proj.verify_canaries("mtp_all_nan_proj") &&
                            d_lm.verify_canaries("mtp_all_nan_lm") &&
                            d_next.verify_canaries("mtp_all_nan_next") &&
                            d_logits.verify_canaries("mtp_all_nan_logits") &&
                            d_tok.verify_canaries("mtp_all_nan_tok");
        const std::vector<int32_t> got_tok = d_tok.download();
        const std::vector<float> got_logits = d_logits.download();
        bool row0_all_nan = true;
        for (int32_t v = 0; v < kVocab; ++v) {
            if (!std::isnan(got_logits[(size_t)v])) {
                row0_all_nan = false;
                break;
            }
        }
        const bool ok = nan_landed && (st == ES_OK) && can_ok && row0_all_nan &&
                        (got_tok[0] == -1) && (got_tok[1] == kTarget);
        report_case("ops_mtp_draft_all_nan_v4096", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    }

    // 2. es_sample_top_k_p greedy with logprobs hits argmax_stage2_kernel<true> (vocab=4096)
    //    and sample_top_k_p_kernel fallback (vocab=256).
    auto check_sample_all_nan = [&](const char* label, int32_t vocab, int32_t target) {
        constexpr int32_t kBsz = 2;
        uint32_t nan_bits = 0x7FC00000u;
        float nan_f = 0.0f;
        std::memcpy(&nan_f, &nan_bits, sizeof(nan_f));
        std::vector<float> h_logits((size_t)kBsz * vocab, -1.0f);
        for (int32_t v = 0; v < vocab; ++v) {
            h_logits[(size_t)v] = nan_f;
        }
        h_logits[(size_t)vocab + (size_t)target] = 4.0f;

        law33::GuardedBuf<float> d_logits(h_logits.size());
        law33::GuardedBuf<int32_t> d_tok((size_t)kBsz);
        law33::GuardedBuf<float> d_lp((size_t)kBsz);
        d_logits.upload(h_logits);
        d_tok.poison_and_verify();
        d_lp.poison_and_verify();

        const es_status_t st = es_sample_top_k_p(
            d_logits.ptr(), nullptr, nullptr, d_tok.ptr(), d_lp.ptr(),
            kBsz, vocab, 0, 0.0f, 1, 1.0f, 1.0f, 0.0f, 0.0f, 0ULL, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_logits.verify_canaries(label) &&
                            d_tok.verify_canaries(label) &&
                            d_lp.verify_canaries(label);
        const std::vector<int32_t> got_tok = d_tok.download();
        const std::vector<float> got_lp = d_lp.download();
        const bool ok = (st == ES_OK) && can_ok && (got_tok[0] == -1) &&
                        (got_tok[1] == target) && std::isfinite(got_lp[1]);
        report_case(label, ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    };
    check_sample_all_nan("ops_sample_argmax_lse_all_nan_v4096", 4096, 3999);
    check_sample_all_nan("ops_sample_fallback_all_nan_v256", 256, 211);
}

void run_ops_leviathan_verify_f16_all_nan_sentinel(int& fails) {
    constexpr int32_t kDraftLen = 3;
    constexpr int32_t kVocab = 513;  // odd tail exercises scalar path
    constexpr int32_t kRows = kDraftLen + 1;
    const half nan_h = __ushort_as_half(0x7E00u);
    const int32_t peaks[kRows] = {17, 211, 512, 333};

    auto make_finite_logits = [&]() {
        std::vector<half> h((size_t)kRows * kVocab, f32_to_f16(-4.0f));
        for (int32_t r = 0; r < kRows; ++r) {
            h[(size_t)r * kVocab + (size_t)peaks[r]] = f32_to_f16(8.0f);
        }
        return h;
    };

    law33::GuardedBuf<half> d_logits((size_t)kRows * kVocab);
    law33::GuardedBuf<int32_t> d_draft((size_t)kDraftLen);
    law33::GuardedBuf<float> d_probs((size_t)kDraftLen);
    law33::GuardedBuf<int32_t> d_acc(1);
    law33::GuardedBuf<int32_t> d_bonus(1);

    auto run_case = [&](const char* label, const std::vector<half>& h_logits,
                        const std::vector<int32_t>& h_draft, const std::vector<float>& h_probs,
                        float temp, int32_t want_acc, int32_t want_bonus, bool check_nan_at_row, int32_t nan_row) {
        d_logits.upload(h_logits);
        d_draft.upload(h_draft);
        d_probs.upload(h_probs);
        d_acc.poison_and_verify();
        d_bonus.poison_and_verify(1);
        bool nan_landed = true;
        if (check_nan_at_row) {
            half probe;
            CUDA_CHECK(cudaMemcpy(&probe, d_logits.ptr() + (size_t)nan_row * kVocab, sizeof(half), cudaMemcpyDeviceToHost));
            nan_landed = std::isnan(f16_to_f32(probe));
        }
        const int rc = es_spec_leviathan_verify_f16(
            d_acc.ptr(), d_bonus.ptr(), d_logits.ptr(), d_draft.ptr(), d_probs.ptr(),
            kDraftLen, kVocab, temp, 1.0f, 0, 0x11B001ULL, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const int32_t got_acc = d_acc.download()[0];
        const int32_t got_bonus = d_bonus.download()[0];
        const bool can_ok = d_logits.verify_canaries(label) && d_draft.verify_canaries(label) &&
                            d_probs.verify_canaries(label) && d_acc.verify_canaries(label) &&
                            d_bonus.verify_canaries(label);
        const bool bonus_ok = (want_bonus == -2) ? (got_bonus >= 0 && got_bonus < kVocab) : (got_bonus == want_bonus);
        const bool ok = nan_landed && rc == ES_OK && can_ok && got_acc == want_acc && bonus_ok;
        report_case(label, ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    };

    const std::vector<int32_t> match_draft = {peaks[0], peaks[1], peaks[2]};
    const std::vector<int32_t> neg1_draft = {-1, peaks[1], peaks[2]};
    const std::vector<float> tiny_probs(kDraftLen, 1e-6f);

    // 1. Greedy reject on all-NaN row 0 even when draft_tokens[0] == -1.
    auto h_rej_nan = make_finite_logits();
    std::fill(h_rej_nan.begin(), h_rej_nan.begin() + kVocab, nan_h);
    run_case("ops_lev_f16_greedy_reject_all_nan", h_rej_nan, neg1_draft, tiny_probs, 0.0f, 0, -1, true, 0);

    // 2. Greedy bonus row all-NaN after accepting all draft tokens.
    auto h_bon_nan = make_finite_logits();
    std::fill(h_bon_nan.begin() + (size_t)kDraftLen * kVocab, h_bon_nan.end(), nan_h);
    run_case("ops_lev_f16_greedy_bonus_all_nan", h_bon_nan, match_draft, tiny_probs, 0.0f, kDraftLen, -1, true, kDraftLen);

    // 3. Stochastic reject on all-NaN row 0.
    run_case("ops_lev_f16_stoch_reject_all_nan", h_rej_nan, match_draft, tiny_probs, 0.8f, 0, -1, true, 0);

    // 4. Stochastic bonus row all-NaN after accepting all draft tokens.
    run_case("ops_lev_f16_stoch_bonus_all_nan", h_bon_nan, match_draft, tiny_probs, 0.8f, kDraftLen, -1, true, kDraftLen);

    // 5. Positive controls: greedy and stochastic all-finite rows.
    const auto h_pos = make_finite_logits();
    run_case("ops_lev_f16_greedy_all_finite_pos", h_pos, match_draft, tiny_probs, 0.0f, kDraftLen, peaks[kDraftLen], false, 0);
    run_case("ops_lev_f16_stoch_all_finite_pos", h_pos, match_draft, tiny_probs, 0.8f, kDraftLen, -2, false, 0);
}

void run_ops_uniprefill_compact_test(int& fails) {
    const int32_t rows = 100;  // 6 full blocks of 16 + 1 tail block of 4 (n_blocks = 7)
    const int32_t hidden_dim = 64;
    const int32_t hc_mult = 4;
    const int32_t row_stride = hc_mult * hidden_dim;
    const int32_t block_size = 16;
    const int32_t sink_blocks = 1;
    const int32_t tail_blocks = 1;
    const float keep_ratio = 0.6f;  // lroundf(7 * 0.6f) = 4 kept blocks -> 1 sink + 2 mid + 1 tail = 52 rows
    const int32_t n_blocks = (rows + block_size - 1) / block_size;

    Xorshift32 rng(0x091F11u);
    std::vector<float> h_streams((size_t)rows * row_stride);
    fill_rand_f32(h_streams, rng, -2.0f, 2.0f);
    std::vector<int32_t> h_pos((size_t)rows);
    for (int32_t r = 0; r < rows; ++r) h_pos[r] = 1000 + r;

    // Middle blocks are 1..5. Put NaN on block 3 to verify NaN -> -inf handling; top-2 mid should be {4, 2} -> sorted {2, 4}.
    uint32_t nan_bits = 0x7FC00000u;
    float nan_f = 0.0f;
    std::memcpy(&nan_f, &nan_bits, sizeof(nan_f));
    std::vector<float> h_scores = {0.1f, 1.5f, 4.2f, nan_f, 7.8f, 2.1f, 0.2f};

    // CPU reference
    const std::vector<int32_t> ref_blocks = {0, 2, 4, 6};
    const int32_t ref_kept_rows = (int32_t)(ref_blocks.size() - 1) * block_size + (rows - (n_blocks - 1) * block_size);
    std::vector<float> ref_streams((size_t)ref_kept_rows * row_stride);
    std::vector<int32_t> ref_pos((size_t)ref_kept_rows);
    for (size_t dst_b = 0; dst_b < ref_blocks.size(); ++dst_b) {
        int32_t src_b = ref_blocks[dst_b];
        int32_t src_base = src_b * block_size;
        int32_t dst_base = (int32_t)dst_b * block_size;
        int32_t len = std::min(block_size, std::min(rows - src_base, ref_kept_rows - dst_base));
        for (int32_t r = 0; r < len; ++r) {
            std::memcpy(ref_streams.data() + (size_t)(dst_base + r) * row_stride,
                        h_streams.data() + (size_t)(src_base + r) * row_stride,
                        (size_t)row_stride * sizeof(float));
            ref_pos[dst_base + r] = h_pos[src_base + r];
        }
    }

    float *d_scores = nullptr, *d_streams = nullptr;
    int32_t* d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    int32_t got_kept_rows = -1;
    ES_CHECK(es_uniprefill_select_and_compact_f32(
        d_scores, d_streams, d_pos, &got_kept_rows,
        rows, hidden_dim, hc_mult, block_size, sink_blocks, tail_blocks, keep_ratio, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_streams((size_t)ref_kept_rows * row_stride);
    std::vector<int32_t> got_pos((size_t)ref_kept_rows);
    CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_pos.data(), d_pos, got_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    ErrStats e = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
    bool pos_ok = (got_pos == ref_pos);
    bool bytes_ok = (std::memcmp(got_streams.data(), ref_streams.data(), ref_streams.size() * sizeof(float)) == 0);
    bool pass = (got_kept_rows == ref_kept_rows) && pos_ok && bytes_ok && (e.max_abs == 0.0f);
    report_case("ops_uniprefill_select_and_compact_f32", pass, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_streams));
    CUDA_CHECK(cudaFree(d_pos));
}

void run_ops_decode_graph_cross_phase(int& fails) {
    Xorshift32 rng(0x6BA943u);
    const int32_t dec_rows = 1, pre_rows = 256;
    const int32_t hidden_dim = 1024, inter_dim = 1024;
    const int32_t num_q_heads = 8, num_kv_heads = 2, head_dim = 128, rotary_dim = 64;
    const int32_t vocab = 4096;

    std::vector<half> h_x((size_t)pre_rows * hidden_dim);
    std::vector<half> h_w((size_t)hidden_dim);
    std::vector<half> h_q((size_t)pre_rows * num_q_heads * head_dim);
    std::vector<half> h_k((size_t)pre_rows * num_kv_heads * head_dim);
    std::vector<half> h_gate((size_t)pre_rows * inter_dim);
    std::vector<half> h_up((size_t)pre_rows * inter_dim);
    std::vector<float> h_logits((size_t)vocab);
    std::vector<int32_t> h_pos((size_t)pre_rows);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_w, rng, 0.5f, 1.5f);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_gate, rng, -0.5f, 0.5f);
    fill_rand_f16(h_up, rng, -0.5f, 0.5f);
    fill_rand_f32(h_logits, rng, -4.0f, 2.0f);
    h_logits[1337] = 10.0f;
    for (int i = 0; i < pre_rows; ++i) h_pos[i] = 100 + i;

    half *d_x = nullptr, *d_w = nullptr, *d_norm_dec = nullptr, *d_norm_pre = nullptr;
    half *d_q_src = nullptr, *d_k_src = nullptr, *d_q = nullptr, *d_k = nullptr;
    half *d_gate = nullptr, *d_up = nullptr, *d_swi_dec = nullptr, *d_swi_pre = nullptr;
    float *d_logits_src = nullptr, *d_logits = nullptr, *d_lp = nullptr;
    int32_t *d_pos = nullptr, *d_tok = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_dec, (size_t)dec_rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_pre, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_src, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_src, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_swi_dec, (size_t)dec_rows * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_swi_pre, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits_src, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lp, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_src, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_src, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits_src, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = true;

    const size_t dec_norm_bytes = (size_t)dec_rows * hidden_dim * sizeof(half);
    const size_t dec_q_bytes = (size_t)dec_rows * num_q_heads * head_dim * sizeof(half);
    const size_t dec_k_bytes = (size_t)dec_rows * num_kv_heads * head_dim * sizeof(half);
    const size_t dec_swi_bytes = (size_t)dec_rows * inter_dim * sizeof(half);

    auto run_decode_ops = [&](cudaStream_t s) -> bool {
        if (cudaMemcpyAsync(d_q, d_q_src, dec_q_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d_k, d_k_src, dec_k_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d_logits, d_logits_src, (size_t)vocab * sizeof(float), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (es_rmsnorm_f16(d_x, d_w, nullptr, d_norm_dec, dec_rows, hidden_dim, 1e-6f, 0, 1, (es_stream_t)s) != ES_OK) return false;
        if (es_rope_yarn_f16(d_q, d_k, d_pos, dec_rows, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                             1000000.0f, 4.0f, 1.1386f, 32.0f, 1.0f, 32768, (es_stream_t)s) != ES_OK) return false;
        if (es_swiglu_f16(d_gate, d_up, d_swi_dec, dec_rows, inter_dim, (es_stream_t)s) != ES_OK) return false;
        if (es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                              1, vocab, 0, 0.0f, 1, 1.0f, 1.0f, 0.0f, 0.0f, 42ULL, (es_stream_t)s) != ES_OK) return false;
        return true;
    };

    if (!run_decode_ops(stream) || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    std::vector<half> ref_norm(hidden_dim), got_norm(hidden_dim);
    std::vector<half> ref_q(num_q_heads * head_dim), got_q(num_q_heads * head_dim);
    std::vector<half> ref_swi(inter_dim), got_swi(inter_dim);
    int32_t ref_tok = -1, got_tok = -2;
    CUDA_CHECK(cudaMemcpy(ref_norm.data(), d_norm_dec, dec_norm_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_q.data(), d_q, dec_q_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_swi.data(), d_swi_dec, dec_swi_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&ref_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok && !run_decode_ops(stream)) ok = false;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) ok = false;
    if (ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;

    // Run larger prefill shapes between capture and replay
    if (ok) {
        if (es_rmsnorm_f16(d_x, d_w, nullptr, d_norm_pre, pre_rows, hidden_dim, 1e-6f, 0, 1, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaMemcpyAsync(d_q, d_q_src, h_q.size() * sizeof(half), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) ok = false;
        if (cudaMemcpyAsync(d_k, d_k_src, h_k.size() * sizeof(half), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) ok = false;
        if (es_rope_yarn_f16(d_q, d_k, d_pos, pre_rows, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                             1000000.0f, 4.0f, 1.1386f, 32.0f, 1.0f, 32768, (es_stream_t)stream) != ES_OK) ok = false;
        if (es_swiglu_f16(d_gate, d_up, d_swi_pre, pre_rows, inter_dim, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    }

    // Replay captured decode graph & verify memcmp == 0
    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_norm_dec, 0x7E, dec_norm_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_swi_dec, 0x7E, dec_swi_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_tok, 0xFF, sizeof(int32_t), stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(got_norm.data(), d_norm_dec, dec_norm_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, dec_q_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_swi.data(), d_swi_dec, dec_swi_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (std::memcmp(got_norm.data(), ref_norm.data(), dec_norm_bytes) != 0) ok = false;
        if (std::memcmp(got_q.data(), ref_q.data(), dec_q_bytes) != 0) ok = false;
        if (std::memcmp(got_swi.data(), ref_swi.data(), dec_swi_bytes) != 0) ok = false;
        if (got_tok != ref_tok || got_tok != 1337) ok = false;
    }

    report_case("ops_decode_graph_cross_phase", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_norm_dec));
    CUDA_CHECK(cudaFree(d_norm_pre));
    CUDA_CHECK(cudaFree(d_q_src));
    CUDA_CHECK(cudaFree(d_k_src));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_swi_dec));
    CUDA_CHECK(cudaFree(d_swi_pre));
    CUDA_CHECK(cudaFree(d_logits_src));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_lp));
    CUDA_CHECK(cudaFree(d_pos)); CUDA_CHECK(cudaFree(d_tok));
}

void run_sample_topp_hist_det10(int& fails) {
    constexpr int kRuns = 10;
    const int32_t bsz = 4, vocab = 32768;
    Xorshift32 rng(0x5A0709u);
    std::vector<float> h_logits((size_t)bsz * vocab);
    fill_rand_f32(h_logits, rng, -3.0f, 3.0f);

    float *d_logits = nullptr, *d_lp = nullptr;
    int32_t* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lp, (size_t)bsz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)bsz * sizeof(int32_t)));

    bool ok = true;
    std::vector<int32_t> ref_tok((size_t)bsz), cur_tok((size_t)bsz);
    std::vector<float> ref_lp((size_t)bsz), cur_lp((size_t)bsz);
    for (int run = 0; run < kRuns; ++run) {
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_tok, 0xFF, (size_t)bsz * sizeof(int32_t)));
        ES_CHECK(es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, d_lp,
                                   bsz, vocab, 0, 0.8f, 0, 0.9f, 1.0f, 0.0f, 0.0f, 987654321ULL, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_tok.data(), d_tok, (size_t)bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_lp.data(), d_lp, (size_t)bsz * sizeof(float), cudaMemcpyDeviceToHost));
        if (run == 0) {
            ref_tok = cur_tok;
            ref_lp = cur_lp;
        } else if (std::memcmp(cur_tok.data(), ref_tok.data(), (size_t)bsz * sizeof(int32_t)) != 0 ||
                   std::memcmp(cur_lp.data(), ref_lp.data(), (size_t)bsz * sizeof(float)) != 0) {
            ok = false;
        }
    }
    report_case("ops_sample_topp_hist_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_lp));
    CUDA_CHECK(cudaFree(d_tok));
}

void run_eg2_dequant_exl3_had_tests(const TestArgs& args, int& fails) {
    const int32_t k_dim = 256, n_dim = 256;
    const int32_t bpws[3] = {3, 4, 5};
    Xorshift32 rng(0xE62E31u);

    for (int bi = 0; bi < 3; ++bi) {
        const int32_t bpw = bpws[bi];
        const size_t trellis_u32 = (size_t)(k_dim / 16) * (size_t)(n_dim / 16) * (size_t)(8 * bpw);
        std::vector<uint32_t> h_trellis(trellis_u32);
        exl3_ref::fill_rand_trellis(h_trellis, rng);
        std::vector<half> h_suh((size_t)k_dim), h_svh((size_t)n_dim);
        fill_rand_f16(h_suh, rng, -1.5f, 1.5f);
        fill_rand_f16(h_svh, rng, -1.5f, 1.5f);

        // Independent CPU reference: Q = dequant_exl3_cb0, FWHT-128 on N, FWHT-128 on K, scale suh[k]*svh[n], transpose to [n_dim, k_dim]
        std::vector<float> q_kn;
        exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, q_kn);
        for (int k = 0; k < k_dim; ++k) {
            exl3_ref::fwht128_f32(q_kn.data() + (size_t)k * n_dim, n_dim);
        }
        std::vector<float> col((size_t)k_dim);
        std::vector<float> ref_nk((size_t)n_dim * k_dim);
        for (int n = 0; n < n_dim; ++n) {
            for (int k = 0; k < k_dim; ++k) col[(size_t)k] = q_kn[(size_t)k * n_dim + n];
            exl3_ref::fwht128_f32(col.data(), k_dim);
            const float sv = f16_to_f32(h_svh[(size_t)n]);
            for (int k = 0; k < k_dim; ++k) {
                ref_nk[(size_t)n * k_dim + k] = col[(size_t)k] * sv * f16_to_f32(h_suh[(size_t)k]);
            }
        }

        uint32_t* d_trellis = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr;
        float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_trellis, trellis_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, (size_t)n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, ref_nk.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out, 0x7F, ref_nk.size() * sizeof(float)));

        int rc = es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, bpw, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_nk(ref_nk.size());
        CUDA_CHECK(cudaMemcpy(got_nk.data(), d_out, ref_nk.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats es = compute_err_f32(got_nk.data(), ref_nk.data(), ref_nk.size());

        CudaTimer timer;
        float us = 0.0f;
        if (args.bench) {
            us = timer.measure_us([&]() {
                (void)es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, bpw, 0, nullptr);
            }, args.warmup, args.iters);
        }
        char name[64];
        std::snprintf(name, sizeof(name), "eg2_dequant_exl3_had_f32_bpw%d", bpw);
        bool ok = (rc == 0) && (es.max_abs < 1e-4f) && (es.rel_l2 < 1e-4f);
        report_case(name, ok, es.max_abs, es.rel_l2, us, 0.0, 0.0, fails);

        // Invalid-arg guards on first iteration
        if (bi == 0) {
            bool guard_ok = (es_eg2_dequant_exl3_had_f32(nullptr, d_suh, d_svh, d_out, k_dim, n_dim, 4, 0, nullptr) != 0) &&
                            (es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, 192, n_dim, 4, 0, nullptr) != 0) &&
                            (es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, 7, 0, nullptr) != 0) &&
                            (es_eg2_dequant_exl3_had_f32(d_trellis, d_suh, d_svh, d_out, k_dim, n_dim, 4, 9, nullptr) != 0);
            report_case("eg2_dequant_exl3_had_invalid_args", guard_ok, guard_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
        }
        CUDA_CHECK(cudaFree(d_trellis));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_svh));
        CUDA_CHECK(cudaFree(d_out));
    }
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_ops_sampling_graph_dequant (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;
    const SamplerBenchResult samp = run_ops_sampler_tests(args, fails);
    run_ops_mtp_draft_tests(args, fails);
    run_ops_mtp_draft_all_nan_sentinel(fails);
    run_ops_leviathan_verify_f16_all_nan_sentinel(fails);
    run_ops_sampler_determinism_and_nan_poison(fails);
    run_ops_uniprefill_compact_test(fails);
    run_ops_decode_graph_cross_phase(fails);
    run_sample_topp_hist_det10(fails);
    run_eg2_dequant_exl3_had_tests(args, fails);
    {
        law33::GuardedBuf<float> gbuf(128);
        gbuf.poison_and_verify();
        bool poison_landed = gbuf.verify_poison_intact();
        bool guard_ok = gbuf.verify_canaries("ops_sampling_graph_guard");
        const double bytes_moved = 2.0 * (double)gbuf.payload_bytes;
        const law33::RooflineMetrics rm = law33::measure_roofline(1, 5, bytes_moved, [&]() {
            CUDA_CHECK(cudaMemsetAsync(gbuf.ptr(), 0, gbuf.payload_bytes, nullptr));
        });
        law33::report_roofline("ops_sampling_graph_law33_guard", poison_landed && guard_ok, 0.0, 0.0, rm, "law33_guard", fails);
    }
    (void)law33::run_canary_self_test(fails);
    if (args.bench) {
        std::printf("BENCH sample_top_k_p_us %.3f\n", samp.sample_top_k_p_us);
        std::printf("BENCH sampler_topk_speedup %.3f\n", samp.sampler_topk_speedup);
    }
    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
