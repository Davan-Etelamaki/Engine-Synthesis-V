#include "test_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

__global__ void cast_f32_to_f16_kernel(half* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) {
        dst[i] = __float2half_rn(src[i]);
    }
}

struct DistRef {
    std::vector<double> prob;
    std::vector<uint8_t> in_support;
    int support_size = 0;
    int top1_id = 0;
    double top1_prob = 0.0;
};

// Exact FP64 reference matching:
//   1. optional min_p filter on raw logits at temperature T
//   2. optional history penalties (rep, pres, freq) on finite logits
//   3. top_k + top_p filter at temperature T
//   4. softmax over surviving support at temperature T
static DistRef compute_fp64_target_dist(
    const std::vector<float>& raw_logits,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    const std::vector<int32_t>* history = nullptr,
    float rep_penalty = 1.0f,
    float freq_penalty = 0.0f,
    float pres_penalty = 0.0f)
{
    const int V = (int)raw_logits.size();
    std::vector<double> logits(V);
    for (int i = 0; i < V; ++i) {
        logits[i] = (double)raw_logits[i];
    }

    // Step 1: min_p filter (matches es_min_p_filter_f32)
    if (min_p > 0.0f) {
        double max_l = -INFINITY;
        for (int i = 0; i < V; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > max_l) {
                max_l = logits[i];
            }
        }
        if (std::isfinite(max_l)) {
            const double thresh = max_l + std::log((double)min_p) * (double)temperature;
            for (int i = 0; i < V; ++i) {
                if (std::isfinite(logits[i]) && logits[i] < thresh) {
                    logits[i] = -INFINITY;
                }
            }
        }
    }

    // Step 2: penalties (matches apply_penalty_to_logit in es_sample_top_k_p)
    if (history && !history->empty() &&
        (rep_penalty != 1.0f || freq_penalty != 0.0f || pres_penalty != 0.0f)) {
        std::vector<int32_t> counts(V, 0);
        for (int32_t tok : *history) {
            if (tok >= 0 && tok < V) {
                counts[tok]++;
            }
        }
        for (int tok = 0; tok < V; ++tok) {
            const int32_t c = counts[tok];
            if (c > 0 && std::isfinite(logits[tok])) {
                double cur = logits[tok];
                if (rep_penalty != 1.0f && rep_penalty > 0.0f) {
                    cur = (cur > 0.0) ? (cur / (double)rep_penalty) : (cur * (double)rep_penalty);
                }
                if (pres_penalty != 0.0f) {
                    cur -= (double)pres_penalty;
                }
                if (freq_penalty != 0.0f) {
                    cur -= (double)freq_penalty * (double)c;
                }
                logits[tok] = cur;
            }
        }
    }

    // Gather finite candidates sorted descending by (logit, -id)
    std::vector<std::pair<double, int>> cands;
    cands.reserve(V);
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(logits[i])) {
            cands.push_back({logits[i], i});
        }
    }

    DistRef out;
    out.prob.assign(V, 0.0);
    out.in_support.assign(V, 0u);
    if (cands.empty()) {
        return out;
    }

    auto cmp_desc = [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };

    const int finite_n = (int)cands.size();
    int k_eff = finite_n;
    if (top_k > 0 && top_k < finite_n) {
        k_eff = top_k;
        std::partial_sort(cands.begin(), cands.begin() + k_eff, cands.end(), cmp_desc);
        cands.resize(k_eff);
    } else {
        std::sort(cands.begin(), cands.end(), cmp_desc);
    }

    const double inv_t = 1.0 / (double)temperature;
    const double max_l = cands[0].first;
    std::vector<double> w(k_eff);
    double sum_w = 0.0;
    for (int i = 0; i < k_eff; ++i) {
        w[i] = std::exp((cands[i].first - max_l) * inv_t);
        sum_w += w[i];
    }

    int keep_n = k_eff;
    if (top_p > 0.0f && top_p < 1.0f) {
        const double p_cut = (double)top_p * sum_w;
        double cum = 0.0;
        keep_n = 0;
        for (int i = 0; i < k_eff; ++i) {
            if (i == 0 || cum < p_cut) {
                cum += w[i];
                keep_n = i + 1;
            } else {
                break;
            }
        }
        // Include exact logit ties at the boundary (matches threshold-based top_p mask when top_k == 0)
        if (top_k == 0 && keep_n < k_eff) {
            const double bnd_val = cands[keep_n - 1].first;
            while (keep_n < k_eff && cands[keep_n].first == bnd_val) {
                keep_n++;
            }
        }
    }

    double kept_sum = 0.0;
    for (int i = 0; i < keep_n; ++i) {
        kept_sum += w[i];
    }

    out.support_size = keep_n;
    out.top1_id = cands[0].second;
    for (int i = 0; i < keep_n; ++i) {
        const int id = cands[i].second;
        out.prob[id] = w[i] / kept_sum;
        out.in_support[id] = 1u;
    }
    out.top1_prob = out.prob[out.top1_id];
    return out;
}

struct EmpiricalStats {
    double tvd = 0.0;
    double emp_top1 = 0.0;
    int oos_count = 0;
};

static EmpiricalStats eval_empirical(
    const std::vector<int>& counts,
    int total_n,
    const DistRef& ref)
{
    EmpiricalStats s;
    const int V = (int)ref.prob.size();
    double l1 = 0.0;
    for (int v = 0; v < V; ++v) {
        const double p_emp = (double)counts[v] / (double)total_n;
        l1 += std::fabs(p_emp - ref.prob[v]);
        if (counts[v] > 0 && !ref.in_support[v]) {
            s.oos_count += counts[v];
        }
    }
    s.tvd = 0.5 * l1;
    s.emp_top1 = (double)counts[ref.top1_id] / (double)total_n;
    return s;
}

// Realistic V=65536 logit distribution with peaked head + heavy tail at high T.
static std::vector<float> make_heavy_tail_logits(int V) {
    std::vector<float> h(V, -2.0f);
    // Distinct peaked top-10 (tokens 100..109)
    const float top10[10] = {18.0f, 17.2f, 16.5f, 15.8f, 15.0f, 14.4f, 13.8f, 13.2f, 12.6f, 12.0f};
    for (int i = 0; i < 10; ++i) {
        h[100 + i] = top10[i];
    }
    // Moderate mid-tier (tokens 110..139)
    for (int i = 10; i < 40; ++i) {
        h[100 + i] = 11.4f - 0.16f * (float)(i - 10);
    }
    // Heavy tail of ~65,496 tokens in [-2.45, 2.50]: negligible at T<=1.0, dominates unfiltered softmax at T=2.0
    for (int i = 0; i < V; ++i) {
        if (i >= 100 && i < 140) continue;
        h[i] = 2.50f - (float)(i % 100) * 0.05f;
    }
    return h;
}

static void report_proof(const char* name, bool pass, const char* detail, int& fails) {
    if (!pass) fails++;
    std::printf("[%s] %-52s %s\n", pass ? "PASS" : "FAIL", name, detail);
}

// ---------------------------------------------------------------------------
// Proof 1: Composed Leviathan Zero-Bias TVD Proof
//   es_min_p_filter_f32 -> es_top_k_p_filter_f32 -> es_spec_leviathan_accept_f32
//   -> bonus es_sample_top_k_p(k=0, p=1.0)
// ---------------------------------------------------------------------------
static void proof1_composed_leviathan_tvd(
    int N,
    const std::vector<float>& h_base,
    const float* d_base,
    float* d_logits,
    int32_t* d_draft,
    int32_t* d_acc,
    int32_t* d_tok,
    int& fails)
{
    const int V = (int)h_base.size();
    const int32_t h_draft = 100; // top1 token
    CUDA_CHECK(cudaMemcpy(d_draft, &h_draft, sizeof(int32_t), cudaMemcpyHostToDevice));

    struct Config {
        float T;
        int top_k;
        float top_p;
        float min_p;
    };

    // Covers all T in {0.3, 0.6, 0.85, 1.0, 1.5, 2.0}, top_k in {0, 20, 40},
    // top_p in {0.5, 0.8, 0.95}, min_p in {0.0, 0.05} across finite-sample tractable supports.
    const Config cfgs[] = {
        {0.30f,  0, 0.95f, 0.00f},
        {0.30f, 20, 0.80f, 0.05f},
        {0.60f,  0, 0.95f, 0.00f},
        {0.60f, 20, 0.50f, 0.00f},
        {0.60f, 40, 0.80f, 0.05f},
        {0.85f,  0, 0.80f, 0.00f},
        {0.85f,  0, 0.95f, 0.05f},
        {0.85f, 20, 0.50f, 0.00f},
        {0.85f, 40, 0.80f, 0.00f},
        {1.00f,  0, 0.50f, 0.00f},
        {1.00f,  0, 0.95f, 0.05f},
        {1.00f, 20, 0.80f, 0.05f},
        {1.00f, 40, 0.95f, 0.00f},
        {1.50f,  0, 0.80f, 0.05f},
        {1.50f, 20, 0.95f, 0.00f},
        {1.50f, 40, 0.50f, 0.05f},
        {1.50f, 40, 0.80f, 0.00f},
        {2.00f,  0, 0.80f, 0.05f},
        {2.00f,  0, 0.95f, 0.05f},
        {2.00f, 20, 0.50f, 0.00f},
        {2.00f, 20, 0.80f, 0.00f},
        {2.00f, 40, 0.80f, 0.00f},
        {2.00f, 40, 0.95f, 0.00f},
    };

    std::vector<int> counts(V, 0);
    for (const Config& c : cfgs) {
        const DistRef ref = compute_fp64_target_dist(h_base, c.T, c.top_k, c.top_p, c.min_p);
        std::fill(counts.begin(), counts.end(), 0);

        for (int s = 1; s <= N; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(d_logits, d_base, (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            if (c.min_p > 0.0f) {
                ES_CHECK(es_min_p_filter_f32(d_logits, V, 1, c.min_p, 1.0f / c.T, nullptr));
            }
            ES_CHECK(es_top_k_p_filter_f32(d_logits, V, 1, c.T, c.top_k, c.top_p, nullptr));
            if (es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, 1, V, c.T, (unsigned long long)s, nullptr) != 0) {
                std::fprintf(stderr, "es_spec_leviathan_accept_f32 failed\n");
                std::exit(1);
            }
            int32_t acc = 0;
            CUDA_CHECK(cudaMemcpy(&acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
            int32_t emitted = h_draft;
            if (acc == 0) {
                const uint64_t bseed = (uint64_t)s ^ 0x9E3779B97F4A7C15ULL;
                ES_CHECK(es_sample_top_k_p(
                    d_logits, nullptr, nullptr, d_tok, nullptr,
                    1, V, 0, c.T, 0, 1.0f, 1.0f, 0.0f, 0.0f, bseed, nullptr));
                CUDA_CHECK(cudaMemcpy(&emitted, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
            if (emitted >= 0 && emitted < V) {
                counts[emitted]++;
            }
        }

        const EmpiricalStats st = eval_empirical(counts, N, ref);
        const double top1_err = std::fabs(st.emp_top1 - ref.top1_prob);
        const bool ok = (st.tvd < 0.06) && (top1_err < 0.05) && (st.oos_count == 0);
        char name[96];
        char detail[192];
        std::snprintf(name, sizeof(name), "P1_lev T=%.2f k=%d p=%.2f minp=%.2f",
                      c.T, c.top_k, c.top_p, c.min_p);
        std::snprintf(detail, sizeof(detail),
                      "TVD=%.4f top1=%.3f(ref=%.3f err=%.4f) oos=%d |S|=%d N=%d",
                      st.tvd, st.emp_top1, ref.top1_prob, top1_err, st.oos_count, ref.support_size, N);
        report_proof(name, ok, detail, fails);
    }
}

// ---------------------------------------------------------------------------
// Proof 2: Multi-Token Draft Chain Composition Proof (draft_len = 4)
// ---------------------------------------------------------------------------
static void proof2_draft_chain_composition(
    int N,
    float* d_logits,
    int32_t* d_draft,
    int32_t* d_acc,
    int32_t* d_tok,
    int& fails)
{
    const int V = 8192;
    const int draft_len = 4;
    const int rows = draft_len + 1;
    const float T = 1.0f;
    const double p_accept[draft_len] = {0.8, 0.7, 0.6, 0.5};
    const int32_t h_draft[draft_len] = {100, 110, 120, 130};

    std::vector<float> h_rows((size_t)rows * (size_t)V, -20.0f);
    for (int r = 0; r < draft_len; ++r) {
        float* row = h_rows.data() + (size_t)r * (size_t)V;
        const int32_t d = h_draft[r];
        row[d] = (float)(std::log(p_accept[r]) + 10.0);
        const float other_l = (float)(std::log((1.0 - p_accept[r]) / 3.0) + 10.0);
        row[d + 1] = other_l;
        row[d + 2] = other_l;
        row[d + 3] = other_l;
    }
    // Row 4 (all-accepted bonus row): 4 finite tokens
    float* bonus_row = h_rows.data() + (size_t)draft_len * (size_t)V;
    bonus_row[500] = 10.0f;
    bonus_row[501] = 9.5f;
    bonus_row[502] = 9.0f;
    bonus_row[503] = 8.5f;

    float* d_chain_base = nullptr;
    CUDA_CHECK(cudaMalloc(&d_chain_base, h_rows.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_chain_base, h_rows.data(), h_rows.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_draft, h_draft, sizeof(h_draft), cudaMemcpyHostToDevice));

    // Exact analytical P(acc == k)
    double p_exact[draft_len + 1];
    double prod = 1.0;
    for (int k = 0; k < draft_len; ++k) {
        p_exact[k] = prod * (1.0 - p_accept[k]);
        prod *= p_accept[k];
    }
    p_exact[draft_len] = prod;

    int acc_hist[draft_len + 1] = {0, 0, 0, 0, 0};
    int reemit_violations = 0;
    int bonus_oos = 0;

    for (int s = 1; s <= N; ++s) {
        CUDA_CHECK(cudaMemcpyAsync(d_logits, d_chain_base, h_rows.size() * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        ES_CHECK(es_top_k_p_filter_f32(d_logits, V, rows, T, 4, 1.0f, nullptr));
        if (es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, draft_len, V, T, (unsigned long long)s, nullptr) != 0) {
            std::fprintf(stderr, "es_spec_leviathan_accept_f32 failed in Proof 2\n");
            std::exit(1);
        }
        int32_t acc = -1;
        CUDA_CHECK(cudaMemcpy(&acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (acc < 0 || acc > draft_len) {
            reemit_violations++;
            continue;
        }
        acc_hist[acc]++;

        const uint64_t bseed = (uint64_t)s ^ 0x517CC1B727220A95ULL;
        ES_CHECK(es_sample_top_k_p(
            d_logits + (size_t)acc * (size_t)V, nullptr, nullptr, d_tok, nullptr,
            1, V, 0, T, 0, 1.0f, 1.0f, 0.0f, 0.0f, bseed, nullptr));
        int32_t btok = -1;
        CUDA_CHECK(cudaMemcpy(&btok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (acc < draft_len) {
            if (btok == h_draft[acc]) {
                reemit_violations++;
            }
            if (btok < h_draft[acc] + 1 || btok > h_draft[acc] + 3) {
                bonus_oos++;
            }
        } else {
            if (btok < 500 || btok > 503) {
                bonus_oos++;
            }
        }
    }

    double max_err = 0.0;
    for (int k = 0; k <= draft_len; ++k) {
        const double emp = (double)acc_hist[k] / (double)N;
        const double err = std::fabs(emp - p_exact[k]);
        if (err > max_err) max_err = err;
    }

    const bool ok = (max_err < 0.05) && (reemit_violations == 0) && (bonus_oos == 0);
    char detail[256];
    std::snprintf(detail, sizeof(detail),
                  "P(acc)=[%.3f,%.3f,%.3f,%.3f,%.3f] ref=[%.3f,%.3f,%.3f,%.3f,%.3f] max_err=%.4f reemit=%d oos=%d N=%d",
                  (double)acc_hist[0] / N, (double)acc_hist[1] / N, (double)acc_hist[2] / N,
                  (double)acc_hist[3] / N, (double)acc_hist[4] / N,
                  p_exact[0], p_exact[1], p_exact[2], p_exact[3], p_exact[4],
                  max_err, reemit_violations, bonus_oos, N);
    report_proof("P2_draft_chain_len4_composition", ok, detail, fails);
    cudaFree(d_chain_base);
}

// ---------------------------------------------------------------------------
// Proof 3: es_spec_leviathan_verify_f16 Composition Parity
//   es_top_k_p_filter_f32 -> cast f32->f16 -> es_spec_leviathan_verify_f16
//   at T = 0.85 and T = 2.0 with top_p = 0.8, top_k = 40
// ---------------------------------------------------------------------------
static void proof3_verify_f16_parity(
    int N,
    const std::vector<float>& h_base,
    const float* d_base,
    float* d_logits,
    half* d_logits_f16,
    int32_t* d_draft,
    float* d_draft_probs,
    int32_t* d_acc,
    int32_t* d_tok,
    int& fails)
{
    const int V = (int)h_base.size();
    const int32_t h_draft = 100;
    const float h_q = 1.0f; // Dirac drafter q(d_0)=1.0
    CUDA_CHECK(cudaMemcpy(d_draft, &h_draft, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_draft_probs, &h_q, sizeof(float), cudaMemcpyHostToDevice));

    const float temps[2] = {0.85f, 2.00f};
    const int top_k = 40;
    const float top_p = 0.80f;
    std::vector<int> counts(V, 0);

    for (float T : temps) {
        const DistRef ref = compute_fp64_target_dist(h_base, T, top_k, top_p, 0.0f);

        // Pre-filter row 0 and row 1 (bonus row) once into d_logits_f16 (verify_f16 is read-only on logits)
        CUDA_CHECK(cudaMemcpyAsync(d_logits, d_base, (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        CUDA_CHECK(cudaMemcpyAsync(d_logits + V, d_base, (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        ES_CHECK(es_top_k_p_filter_f32(d_logits, V, 2, T, top_k, top_p, nullptr));
        const int total_elems = 2 * V;
        cast_f32_to_f16_kernel<<<(unsigned)((total_elems + 255) / 256), 256, 0, nullptr>>>(
            d_logits_f16, d_logits, total_elems);
        CUDA_CHECK(cudaGetLastError());

        std::fill(counts.begin(), counts.end(), 0);
        for (int s = 1; s <= N; ++s) {
            if (es_spec_leviathan_verify_f16(
                    d_acc, d_tok, d_logits_f16, d_draft, d_draft_probs,
                    1, V, T, top_p, top_k, (unsigned long long)s, nullptr) != 0) {
                std::fprintf(stderr, "es_spec_leviathan_verify_f16 failed\n");
                std::exit(1);
            }
            int32_t acc = 0, btok = -1;
            CUDA_CHECK(cudaMemcpy(&acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&btok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            const int32_t emitted = (acc == 1) ? h_draft : btok;
            if (emitted >= 0 && emitted < V) {
                counts[emitted]++;
            }
        }

        const EmpiricalStats st = eval_empirical(counts, N, ref);
        const double top1_err = std::fabs(st.emp_top1 - ref.top1_prob);
        const bool ok = (st.tvd < 0.06) && (top1_err < 0.05) && (st.oos_count == 0);
        char name[96];
        char detail[192];
        std::snprintf(name, sizeof(name), "P3_verify_f16_parity T=%.2f k=%d p=%.2f", T, top_k, top_p);
        std::snprintf(detail, sizeof(detail),
                      "TVD=%.4f top1=%.3f(ref=%.3f err=%.4f) oos=%d |S|=%d N=%d",
                      st.tvd, st.emp_top1, ref.top1_prob, top1_err, st.oos_count, ref.support_size, N);
        report_proof(name, ok, detail, fails);
    }
}

// ---------------------------------------------------------------------------
// Proof 4: Composed Penalty + Temperature + Min-P + Top-K/P Proof
//   es_min_p_filter_f32 -> es_sample_top_k_p(rep=1.25, freq=0.4, pres=0.3)
//   at T = 0.6, 0.85, 1.0, 2.0
// ---------------------------------------------------------------------------
static void proof4_penalty_minp_topkp_composition(
    int N,
    const std::vector<float>& h_base,
    const float* d_base,
    float* d_logits,
    int32_t* d_tok,
    int& fails)
{
    const int V = (int)h_base.size();
    const float rep_p = 1.25f;
    const float freq_p = 0.40f;
    const float pres_p = 0.30f;
    const float min_p = 0.05f;
    const int top_k = 40;
    const float top_p = 0.85f;

    // History penalizes top tokens 100..105 so penalized and unpenalized tokens interleave
    // closely near the mode (ensuring multi-token support |S| >= 3 at all tested T >= 0.6)
    const std::vector<int32_t> h_hist = {
        100, 100,       // 18.0 -> 13.30 (2x)
        101,            // 17.2 -> 13.06 (1x)
        102,            // 16.5 -> 12.50 (1x)
        103,            // 15.8 -> 11.94 (1x)
        104,            // 15.0 -> 11.30 (1x)
        105,            // 14.4 -> 10.82 (1x)
        50              // tail token (tests low/negative logit penalty branch)
    };
    const int32_t hlen = (int32_t)h_hist.size();

    int32_t* d_hist = nullptr;
    int32_t* d_hlen = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hlen, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hlen, &hlen, sizeof(int32_t), cudaMemcpyHostToDevice));

    const float temps[4] = {0.60f, 0.85f, 1.00f, 2.00f};
    std::vector<int> counts(V, 0);

    for (float T : temps) {
        const DistRef ref = compute_fp64_target_dist(
            h_base, T, top_k, top_p, min_p, &h_hist, rep_p, freq_p, pres_p);
        std::fill(counts.begin(), counts.end(), 0);

        for (int s = 1; s <= N; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(d_logits, d_base, (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            ES_CHECK(es_min_p_filter_f32(d_logits, V, 1, min_p, 1.0f / T, nullptr));
            ES_CHECK(es_sample_top_k_p(
                d_logits, d_hist, d_hlen, d_tok, nullptr,
                1, V, hlen, T, top_k, top_p, rep_p, freq_p, pres_p,
                (uint64_t)s ^ 0xA24BAED4963EE407ULL, nullptr));
            int32_t tok = -1;
            CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (tok >= 0 && tok < V) {
                counts[tok]++;
            }
        }

        const EmpiricalStats st = eval_empirical(counts, N, ref);
        const double top1_err = std::fabs(st.emp_top1 - ref.top1_prob);
        const bool ok = (st.tvd < 0.06) && (top1_err < 0.05) && (st.oos_count == 0);
        char name[96];
        char detail[192];
        std::snprintf(name, sizeof(name), "P4_penalty+minp+topkp T=%.2f", T);
        std::snprintf(detail, sizeof(detail),
                      "TVD=%.4f top1_id=%d top1=%.3f(ref=%.3f err=%.4f) oos=%d |S|=%d N=%d",
                      st.tvd, ref.top1_id, st.emp_top1, ref.top1_prob, top1_err, st.oos_count, ref.support_size, N);
        report_proof(name, ok, detail, fails);
    }

    cudaFree(d_hist);
    cudaFree(d_hlen);
}

// ---------------------------------------------------------------------------
// Proof 5: Two Mandatory Sabotage Arms
//   Sabotage 1: Omitting es_top_k_p_filter_f32 at T=2.0, k=40, p=0.8, min_p=0.0
//               MUST fail (TVD > 0.15 AND ref_top1 - emp_top1 > 0.15).
//   Sabotage 2: Double-applying top_p=0.5 on bonus es_sample_top_k_p AFTER
//               es_top_k_p_filter_f32 MUST distort residual distribution
//               (TVD_double > TVD_exact + 0.05 on 4-token residual test case).
// ---------------------------------------------------------------------------
static void proof5_sabotage_arms(
    int N,
    const std::vector<float>& h_base,
    const float* d_base,
    float* d_logits,
    int32_t* d_draft,
    int32_t* d_acc,
    int32_t* d_tok,
    int& fails)
{
    // --- Sabotage 1 ---
    {
        const int V = (int)h_base.size();
        const float T = 2.0f;
        const int top_k = 40;
        const float top_p = 0.80f;
        const int32_t h_draft = 100;
        CUDA_CHECK(cudaMemcpy(d_draft, &h_draft, sizeof(int32_t), cudaMemcpyHostToDevice));

        const DistRef ref = compute_fp64_target_dist(h_base, T, top_k, top_p, 0.0f);
        std::vector<int> counts(V, 0);

        for (int s = 1; s <= N; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(d_logits, d_base, (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            // SABOTAGE: deliberately OMIT es_top_k_p_filter_f32!
            if (es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, 1, V, T, (unsigned long long)s, nullptr) != 0) {
                std::fprintf(stderr, "es_spec_leviathan_accept_f32 failed in Sabotage 1\n");
                std::exit(1);
            }
            int32_t acc = 0;
            CUDA_CHECK(cudaMemcpy(&acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
            int32_t emitted = h_draft;
            if (acc == 0) {
                const uint64_t bseed = (uint64_t)s ^ 0x9E3779B97F4A7C15ULL;
                ES_CHECK(es_sample_top_k_p(
                    d_logits, nullptr, nullptr, d_tok, nullptr,
                    1, V, 0, T, top_k, top_p, 1.0f, 0.0f, 0.0f, bseed, nullptr));
                CUDA_CHECK(cudaMemcpy(&emitted, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
            if (emitted >= 0 && emitted < V) {
                counts[emitted]++;
            }
        }

        const EmpiricalStats st = eval_empirical(counts, N, ref);
        const double top1_drop = ref.top1_prob - st.emp_top1;
        const bool ok = (st.tvd > 0.15) && (top1_drop > 0.15);
        char detail[192];
        std::snprintf(detail, sizeof(detail),
                      "TVD=%.4f(>0.15) ref_top1=%.3f emp_top1=%.3f drop=%.4f(>0.15) N=%d",
                      st.tvd, ref.top1_prob, st.emp_top1, top1_drop, N);
        report_proof("P5_sabotage1_omit_topk_p_filter_T2.0", ok, detail, fails);
    }

    // --- Sabotage 2 ---
    {
        const int V = 8192;
        const float T = 1.0f;
        const int32_t h_draft = 10;
        CUDA_CHECK(cudaMemcpy(d_draft, &h_draft, sizeof(int32_t), cudaMemcpyHostToDevice));

        // 5-token support -> after rejecting draft token 10, 4-token residual {11, 12, 13, 14}
        std::vector<float> h_res(V, -100.0f);
        h_res[10] = 10.0f; // draft token
        h_res[11] = 9.5f;  // residual #1
        h_res[12] = 9.2f;  // residual #2
        h_res[13] = 8.9f;  // residual #3
        h_res[14] = 8.6f;  // residual #4

        float* d_res_base = nullptr;
        CUDA_CHECK(cudaMalloc(&d_res_base, (size_t)V * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_res_base, h_res.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));

        const DistRef ref = compute_fp64_target_dist(h_res, T, 5, 0.95f, 0.0f);

        auto run_bonus = [&](float bonus_top_p) -> double {
            std::vector<int> counts(V, 0);
            for (int s = 1; s <= N; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(d_logits, d_res_base, (size_t)V * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                ES_CHECK(es_top_k_p_filter_f32(d_logits, V, 1, T, 5, 0.95f, nullptr));
                if (es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, 1, V, T, (unsigned long long)s, nullptr) != 0) {
                    std::fprintf(stderr, "es_spec_leviathan_accept_f32 failed in Sabotage 2\n");
                    std::exit(1);
                }
                int32_t acc = 0;
                CUDA_CHECK(cudaMemcpy(&acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
                int32_t emitted = h_draft;
                if (acc == 0) {
                    const uint64_t bseed = (uint64_t)s ^ 0x9E3779B97F4A7C15ULL;
                    ES_CHECK(es_sample_top_k_p(
                        d_logits, nullptr, nullptr, d_tok, nullptr,
                        1, V, 0, T, 0, bonus_top_p, 1.0f, 0.0f, 0.0f, bseed, nullptr));
                    CUDA_CHECK(cudaMemcpy(&emitted, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
                }
                if (emitted >= 0 && emitted < V) {
                    counts[emitted]++;
                }
            }
            return eval_empirical(counts, N, ref).tvd;
        };

        const double tvd_exact = run_bonus(1.0f);
        const double tvd_double = run_bonus(0.5f);
        const bool ok = (tvd_exact < 0.06) && (tvd_double > tvd_exact + 0.05);
        char detail[192];
        std::snprintf(detail, sizeof(detail),
                      "TVD_exact=%.4f TVD_double=%.4f delta=%.4f(>0.05) N=%d",
                      tvd_exact, tvd_double, tvd_double - tvd_exact, N);
        report_proof("P5_sabotage2_double_top_p_bonus_distortion", ok, detail, fails);
        cudaFree(d_res_base);
    }
}

} // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    const int N = args.bench ? 3000 : 1500; // >= 1000 seeds in all modes
    int fails = 0;

    std::printf("=== Composed Speculative Sampling & Distribution Equivalence GPU Proof (N=%d) ===\n", N);

    const int V = 65536;
    const std::vector<float> h_base = make_heavy_tail_logits(V);

    // Total GPU memory < 2 MiB
    float* d_base = nullptr;
    float* d_logits = nullptr;
    half* d_logits_f16 = nullptr;
    int32_t* d_draft = nullptr;
    float* d_draft_probs = nullptr;
    int32_t* d_acc = nullptr;
    int32_t* d_tok = nullptr;

    CUDA_CHECK(cudaMalloc(&d_base, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)5 * (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)2 * (size_t)V * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_draft, 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_draft_probs, 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));

    proof1_composed_leviathan_tvd(N, h_base, d_base, d_logits, d_draft, d_acc, d_tok, fails);
    proof2_draft_chain_composition(N, d_logits, d_draft, d_acc, d_tok, fails);
    proof3_verify_f16_parity(N, h_base, d_base, d_logits, d_logits_f16, d_draft, d_draft_probs, d_acc, d_tok, fails);
    proof4_penalty_minp_topkp_composition(N, h_base, d_base, d_logits, d_tok, fails);
    proof5_sabotage_arms(N, h_base, d_base, d_logits, d_draft, d_acc, d_tok, fails);

    cudaFree(d_base);
    cudaFree(d_logits);
    cudaFree(d_logits_f16);
    cudaFree(d_draft);
    cudaFree(d_draft_probs);
    cudaFree(d_acc);
    cudaFree(d_tok);

    std::printf("=== Summary: %s (fails=%d) ===\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
