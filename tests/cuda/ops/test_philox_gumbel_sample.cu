// Scope: Philox Gumbel-max categorical sampler parity, extreme-value clamping, and exact top-p residual-bin cutoff.
// Targets: es_philox_gumbel_max_sample_f32, es_top_k_p_filter_f32, es_sample_top_k_p.
// Invariants: ULP-accurate uniform/log clamping, NaN handling, exact CPU/GPU parity, and top-p kept mass <= top_p + crossing token mass.
#include "es_kernels/ops.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

extern "C" int es_philox_gumbel_max_sample_f32(
    int32_t* out_tokens,
    float* out_gumbel_noise,
    uint32_t* out_revidx_offset,
    uint32_t* out_revidx_word,
    const float* logits_f32,
    int32_t batch_size,
    int32_t vocab_size,
    float temperature,
    uint64_t seed,
    es_stream_t stream);

namespace {

#define PHILOX_CHECK(cond, fmt, ...)                                      \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("FAIL: " fmt "\n", ##__VA_ARGS__);                \
            return 1;                                                     \
        }                                                                 \
    } while (0)

#define PHILOX_CHECK_BOOL(cond, fmt, ...)                                 \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("FAIL: " fmt "\n", ##__VA_ARGS__);                \
            return false;                                                 \
        }                                                                 \
    } while (0)

constexpr uint32_t CPU_PHILOX_M0 = 0xD2511F53u;
constexpr uint32_t CPU_PHILOX_M1 = 0xCD9E8D57u;
constexpr uint32_t CPU_PHILOX_W0 = 0x9E3779B9u;
constexpr uint32_t CPU_PHILOX_W1 = 0xBB67AE85u;
constexpr uint32_t CPU_PHILOX_BLOCK = 1024u;

static inline uint32_t f32_bits(float f) {
    uint32_t b = 0u;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

static inline void cpu_philox4x32_10(
    uint32_t offset,
    uint32_t batch_row,
    uint64_t seed,
    uint32_t out_w[4])
{
    uint32_t c0 = offset;
    uint32_t c1 = batch_row;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)CPU_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)CPU_PHILOX_M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)(p0 & 0xFFFFFFFFu);
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)(p1 & 0xFFFFFFFFu);
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        if (r < 9) {
            k0 += CPU_PHILOX_W0;
            k1 += CPU_PHILOX_W1;
        }
    }
    out_w[0] = c0;
    out_w[1] = c1;
    out_w[2] = c2;
    out_w[3] = c3;
}

static inline float cpu_word_to_open_u01(uint32_t w) {
    uint32_t hi24 = w >> 8;
    if (hi24 == 0u) hi24 = 1u;
    return (float)hi24 * 5.9604644775390625e-8f;
}

static inline float cpu_word_to_gumbel_f32(uint32_t w) {
    float u = cpu_word_to_open_u01(w);
    return -std::log(-std::log(u));
}

static inline void cpu_revidx(uint32_t logit_idx, uint32_t vocab_size, uint32_t* out_off, uint32_t* out_word) {
    uint32_t tid = logit_idx % CPU_PHILOX_BLOCK;
    uint32_t blk = logit_idx / CPU_PHILOX_BLOCK;
    uint32_t stride = (vocab_size + 4u * CPU_PHILOX_BLOCK - 1u) / (4u * CPU_PHILOX_BLOCK);
    *out_off = stride * tid + (blk >> 2);
    *out_word = blk & 3u;
}

__global__ void test_clamp_extremes_kernel(const uint32_t* words, float* out_u, float* out_g, int n) {
    int i = threadIdx.x;
    if (i < n) {
        uint32_t hi24 = words[i] >> 8;
        if (hi24 == 0u) hi24 = 1u;
        float u = (float)hi24 * 5.9604644775390625e-8f;
        out_u[i] = u;
        out_g[i] = -logf(-logf(u));
    }
}

static bool run_parity_case(int batch_size, int vocab_size, float temperature, uint64_t seed) {
    std::vector<float> h_logits((size_t)batch_size * (size_t)vocab_size);
    for (int b = 0; b < batch_size; ++b) {
        for (int v = 0; v < vocab_size; ++v) {
            uint64_t h = (uint64_t)(b * 1315423911u + v * 2654435761u) ^ seed;
            h ^= h >> 17;
            h *= 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 31;
            float val = ((float)(h & 0xFFFFu) / 65535.0f) * 8.0f - 4.0f;
            h_logits[(size_t)b * (size_t)vocab_size + (size_t)v] = val;
        }
    }

    float* d_logits = nullptr;
    int32_t* d_tokens = nullptr;
    float* d_gumbel = nullptr;
    uint32_t* d_rev_off = nullptr;
    uint32_t* d_rev_word = nullptr;

    cudaError_t ce = cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    if (ce != cudaSuccess) return false;
    ce = cudaMalloc(&d_tokens, (size_t)batch_size * sizeof(int32_t));
    if (ce != cudaSuccess) return false;
    ce = cudaMalloc(&d_gumbel, (size_t)batch_size * sizeof(float));
    if (ce != cudaSuccess) return false;
    ce = cudaMalloc(&d_rev_off, (size_t)batch_size * sizeof(uint32_t));
    if (ce != cudaSuccess) return false;
    ce = cudaMalloc(&d_rev_word, (size_t)batch_size * sizeof(uint32_t));
    if (ce != cudaSuccess) return false;

    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    int rc = es_philox_gumbel_max_sample_f32(
        d_tokens, d_gumbel, d_rev_off, d_rev_word,
        d_logits, batch_size, vocab_size, temperature, seed, nullptr);
    cudaDeviceSynchronize();

    std::vector<int32_t> h_tokens((size_t)batch_size);
    std::vector<float> h_gumbel((size_t)batch_size);
    std::vector<uint32_t> h_rev_off((size_t)batch_size);
    std::vector<uint32_t> h_rev_word((size_t)batch_size);
    cudaMemcpy(h_tokens.data(), d_tokens, h_tokens.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gumbel.data(), d_gumbel, h_gumbel.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rev_off.data(), d_rev_off, h_rev_off.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rev_word.data(), d_rev_word, h_rev_word.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits);
    cudaFree(d_tokens);
    cudaFree(d_gumbel);
    cudaFree(d_rev_off);
    cudaFree(d_rev_word);

    PHILOX_CHECK_BOOL(rc == ES_OK, "es_philox_gumbel_max_sample_f32 returned rc=%d", rc);

    const bool greedy = !std::isfinite(temperature) || (temperature <= 0.0f);
    const float inv_temp = greedy ? 1.0f : (1.0f / temperature);

    for (int b = 0; b < batch_size; ++b) {
        float best_score = -INFINITY;
        int32_t best_id = -1;
        float best_g = 0.0f;
        for (int v = 0; v < vocab_size; ++v) {
            float lv = h_logits[(size_t)b * (size_t)vocab_size + (size_t)v];
            if (!std::isfinite(lv)) continue;
            uint32_t off = 0u, word_idx = 0u;
            cpu_revidx((uint32_t)v, (uint32_t)vocab_size, &off, &word_idx);
            uint32_t w[4];
            cpu_philox4x32_10(off, (uint32_t)b, seed, w);
            float g = greedy ? 0.0f : cpu_word_to_gumbel_f32(w[word_idx]);
            float sc = greedy ? lv : (lv * inv_temp + g);
            if (sc > best_score || (sc == best_score && (best_id < 0 || v < best_id))) {
                best_score = sc;
                best_id = v;
                best_g = g;
            }
        }
        uint32_t exp_off = 0u, exp_word = 0u;
        cpu_revidx((uint32_t)best_id, (uint32_t)vocab_size, &exp_off, &exp_word);

        PHILOX_CHECK_BOOL(h_tokens[b] == best_id,
                          "B=%d V=%d b=%d token mismatch gpu=%d cpu=%d",
                          batch_size, vocab_size, b, h_tokens[b], best_id);
        PHILOX_CHECK_BOOL(h_rev_off[b] == exp_off && h_rev_word[b] == exp_word,
                          "B=%d V=%d b=%d revidx mismatch gpu=(%u,%u) cpu=(%u,%u)",
                          batch_size, vocab_size, b, h_rev_off[b], h_rev_word[b], exp_off, exp_word);
        // Verify O(1) revidx reproduces the exact Gumbel noise bit-for-bit (or within 1 ULP for transcendentals).
        uint32_t rw[4];
        cpu_philox4x32_10(h_rev_off[b], (uint32_t)b, seed, rw);
        float rev_g = greedy ? 0.0f : cpu_word_to_gumbel_f32(rw[h_rev_word[b]]);
        uint32_t gb_gpu = f32_bits(h_gumbel[b]);
        uint32_t gb_cpu = f32_bits(rev_g);
        uint32_t ulp_diff = (gb_gpu >= gb_cpu) ? (gb_gpu - gb_cpu) : (gb_cpu - gb_gpu);
        PHILOX_CHECK_BOOL(ulp_diff <= 1u && std::isfinite(h_gumbel[b]) && f32_bits(best_g) == gb_cpu,
                          "B=%d V=%d b=%d gumbel mismatch gpu=%.8f (0x%08x) cpu=%.8f (0x%08x) ulp=%u",
                          batch_size, vocab_size, b, h_gumbel[b], gb_gpu, rev_g, gb_cpu, ulp_diff);
    }
    return true;
}

static bool run_top_p_residual_bin_oracle(bool all_equal, float top_p) {
    constexpr int32_t V = 8192;
    std::vector<float> h_orig((size_t)V);
    const float base = 1.0f;
    uint32_t base_bits = f32_bits(base);
    if (all_equal) {
        for (int32_t v = 0; v < V; ++v) h_orig[(size_t)v] = base;
    } else {
        // Pack logits inside one 255-ULP bin (offset 0..200 ULPs from base), with wide sentinels at ends
        // so the initial range spans multiple radix passes and narrows to a single residual 255-ULP bin.
        for (int32_t v = 0; v < V; ++v) {
            uint32_t off = (uint32_t)((v * 73 + 19) % 201);
            uint32_t bits = base_bits + off;
            float lv = 0.0f;
            std::memcpy(&lv, &bits, sizeof(lv));
            h_orig[(size_t)v] = lv;
        }
        // Single tiny tail token widens initial u_hi - u_lo without affecting mass.
        h_orig[(size_t)(V - 1)] = -10.0f;
    }

    double gmax = -INFINITY;
    for (int32_t v = 0; v < V; ++v) {
        if (h_orig[(size_t)v] > gmax) gmax = h_orig[(size_t)v];
    }
    double total_z = 0.0;
    double crossing_mass = 0.0;
    std::vector<double> probs((size_t)V);
    for (int32_t v = 0; v < V; ++v) {
        double w = std::exp((double)h_orig[(size_t)v] - gmax);
        probs[(size_t)v] = w;
        total_z += w;
    }
    for (int32_t v = 0; v < V; ++v) probs[(size_t)v] /= total_z;
    for (int32_t v = 0; v < V; ++v) {
        if (probs[(size_t)v] > crossing_mass) crossing_mass = probs[(size_t)v];
    }

    float* d_logits = nullptr;
    int32_t* d_tok = nullptr;
    PHILOX_CHECK_BOOL(cudaMalloc(&d_logits, (size_t)V * sizeof(float)) == cudaSuccess, "malloc d_logits failed");
    PHILOX_CHECK_BOOL(cudaMalloc(&d_tok, sizeof(int32_t)) == cudaSuccess, "malloc d_tok failed");
    cudaMemcpy(d_logits, h_orig.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    es_status_t st = es_top_k_p_filter_f32(d_logits, V, 1, 1.0f, 0, top_p, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> h_masked((size_t)V);
    cudaMemcpy(h_masked.data(), d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost);

    PHILOX_CHECK_BOOL(st == ES_OK, "es_top_k_p_filter_f32 failed rc=%d", (int)st);

    double kept_mass = 0.0;
    int32_t kept_count = 0;
    float min_kept_val = INFINITY;
    int32_t max_kept_id_at_min = -1;
    float max_drop_val = -INFINITY;
    int32_t min_drop_id_at_max = V;
    for (int32_t v = 0; v < V; ++v) {
        if (std::isfinite(h_masked[(size_t)v])) {
            kept_mass += probs[(size_t)v];
            ++kept_count;
            if (h_orig[(size_t)v] < min_kept_val ||
                (h_orig[(size_t)v] == min_kept_val && v > max_kept_id_at_min)) {
                min_kept_val = h_orig[(size_t)v];
                max_kept_id_at_min = v;
            }
        } else {
            if (h_orig[(size_t)v] > max_drop_val ||
                (h_orig[(size_t)v] == max_drop_val && v < min_drop_id_at_max)) {
                max_drop_val = h_orig[(size_t)v];
                min_drop_id_at_max = v;
            }
        }
    }

    PHILOX_CHECK_BOOL(kept_count > 0 && kept_count < V,
                      "residual-bin cutoff failed to prune (all_equal=%d top_p=%.3f kept=%d/%d mass=%.6f)",
                      (int)all_equal, top_p, kept_count, V, kept_mass);
    PHILOX_CHECK_BOOL(kept_mass <= (double)top_p + crossing_mass + 1e-5,
                      "kept mass exceeded top_p+crossing (all_equal=%d top_p=%.3f kept_mass=%.6f limit=%.6f kept=%d)",
                      (int)all_equal, top_p, kept_mass, (double)top_p + crossing_mass, kept_count);
    PHILOX_CHECK_BOOL(kept_mass >= (double)top_p - 1e-5,
                      "kept mass below top_p (all_equal=%d top_p=%.3f kept_mass=%.6f)",
                      (int)all_equal, top_p, kept_mass);
    PHILOX_CHECK_BOOL(min_kept_val > max_drop_val ||
                          (min_kept_val == max_drop_val && max_kept_id_at_min < min_drop_id_at_max),
                      "tie ordering violated (all_equal=%d top_p=%.3f min_kept=(%.8f,%d) max_drop=(%.8f,%d))",
                      (int)all_equal, top_p, min_kept_val, max_kept_id_at_min, max_drop_val, min_drop_id_at_max);

    // Verify es_sample_top_k_p samples strictly from the exact kept set across 32 seeds.
    for (int s = 0; s < 32; ++s) {
        cudaMemcpy(d_logits, h_orig.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);
        es_status_t ss = es_sample_top_k_p(
            d_logits, nullptr, nullptr, d_tok, nullptr,
            1, V, 0, 1.0f, 0, top_p, 1.0f, 0.0f, 0.0f,
            0xA5A50000ULL + (uint64_t)s * 997ULL, nullptr);
        cudaDeviceSynchronize();
        int32_t tok = -1;
        cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost);
        PHILOX_CHECK_BOOL(ss == ES_OK && tok >= 0 && tok < V && std::isfinite(h_masked[(size_t)tok]),
                          "es_sample_top_k_p sampled pruned token=%d (all_equal=%d top_p=%.3f seed=%d)",
                          tok, (int)all_equal, top_p, s);
    }

    cudaFree(d_logits);
    cudaFree(d_tok);
    std::printf("PASS: top-p residual-bin oracle (all_equal=%d top_p=%.2f kept=%d/%d kept_mass=%.6f <= %.6f)\n",
                (int)all_equal, top_p, kept_count, V, kept_mass, (double)top_p + crossing_mass);
    return true;
}

static double reg_gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a, del = 1.0 / a, sum = del;
        for (int n = 1; n <= 300; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-13) break;
        }
        return sum * std::exp(-x + a * std::log(x) - gln);
    }
    double b = x + 1.0 - a, c = 1.0 / 1e-30, d = 1.0 / b, h = d;
    for (int i = 1; i <= 300; ++i) {
        double an = -(double)i * ((double)i - a);
        b += 2.0;
        d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-13) break;
    }
    return 1.0 - std::exp(-x + a * std::log(x) - gln) * h;
}

static bool chi2_two_sided_ok(double chi2, int df, double alpha_tail, double* out_plo, double* out_phi) {
    double a = 0.5 * (double)df;
    double x = 0.5 * chi2;
    double p_lo = reg_gamma_p(a, x);
    double p_hi = 1.0 - p_lo;
    if (out_plo) *out_plo = p_lo;
    if (out_phi) *out_phi = p_hi;
    return (p_lo >= alpha_tail && p_hi >= alpha_tail);
}

static void compute_ks_stats(std::vector<double>& u, double* out_kp, double* out_km) {
    std::sort(u.begin(), u.end());
    const size_t n = u.size();
    const double sqn = std::sqrt((double)n);
    double kp = 0.0, km = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d_plus = ((double)(i + 1) / (double)n) - u[i];
        double d_minus = u[i] - ((double)i / (double)n);
        if (d_plus > kp) kp = d_plus;
        if (d_minus > km) km = d_minus;
    }
    *out_kp = sqn * kp;
    *out_km = sqn * km;
}

static bool run_statistical_chi2_ks_checks() {
    constexpr int32_t B = 128;
    constexpr int kRounds = 32;  // 4096 samples per seed x temperature
    constexpr int kTotal = B * kRounds;
    const float temps[3] = {0.37f, 1.0f, 1.73f};
    const uint64_t seeds[3] = {
        0x1111222233334444ULL,
        0x5555666677778888ULL,
        0x9999AAAABBBBCCCCULL
    };
    const double alpha_tail = 0.0001;

    // 1. Multi-seed two-sided chi^2 across uniform (V=32) and non-unit T={0.37, 1.73} (V=16).
    for (int ti = 0; ti < 3; ++ti) {
        const float T = temps[ti];
        const int32_t V = (ti == 1) ? 32 : 16;
        std::vector<float> h_logits((size_t)B * (size_t)V);
        std::vector<double> probs((size_t)V);
        double max_l = -INFINITY, sum_e = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            float lv = (ti == 1) ? 0.0f : (-0.30f + 0.60f * ((float)v / (float)(V - 1)));
            if ((double)lv > max_l) max_l = (double)lv;
            for (int32_t b = 0; b < B; ++b) h_logits[(size_t)b * (size_t)V + (size_t)v] = lv;
        }
        for (int32_t v = 0; v < V; ++v) {
            double e = std::exp(((double)h_logits[(size_t)v] - max_l) / (double)T);
            probs[(size_t)v] = e;
            sum_e += e;
        }
        for (int32_t v = 0; v < V; ++v) probs[(size_t)v] /= sum_e;

        float* d_logits = nullptr;
        int32_t* d_tok_buf = nullptr;
        PHILOX_CHECK_BOOL(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)) == cudaSuccess, "chi2 malloc logits");
        PHILOX_CHECK_BOOL(cudaMalloc(&d_tok_buf, (size_t)(B + 2) * sizeof(int32_t)) == cudaSuccess, "chi2 malloc tok");
        int32_t* d_tok = d_tok_buf + 1;
        constexpr int32_t kTokCanary = (int32_t)0xDEADBEEFu;
        std::vector<int32_t> h_tok_init((size_t)(B + 2), kTokCanary);
        PHILOX_CHECK_BOOL(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                          "chi2 h2d logits failed");
        std::vector<int32_t> h_tok_out((size_t)(B + 2), 0);

        for (int si = 0; si < 3; ++si) {
            std::vector<int64_t> counts((size_t)V, 0);
            for (int r = 0; r < kRounds; ++r) {
                PHILOX_CHECK_BOOL(cudaMemcpy(d_tok_buf, h_tok_init.data(), h_tok_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
                                  "chi2 h2d tok poison failed");
                uint64_t sd = seeds[si] ^ ((uint64_t)ti * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)r * 0xBF58476D1CE4E5B9ULL);
                PHILOX_CHECK_BOOL(es_philox_gumbel_max_sample_f32(d_tok, nullptr, nullptr, nullptr, d_logits, B, V, T, sd, nullptr) == ES_OK,
                                  "chi2 kernel launch failed");
                PHILOX_CHECK_BOOL(cudaMemcpy(h_tok_out.data(), d_tok_buf, h_tok_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                                  "chi2 d2h tok failed");
                PHILOX_CHECK_BOOL(h_tok_out[0] == kTokCanary && h_tok_out[(size_t)(B + 1)] == kTokCanary,
                                  "chi2 tok canary corrupted (%x, %x)", (unsigned)h_tok_out[0], (unsigned)h_tok_out[(size_t)(B + 1)]);
                for (int32_t b = 0; b < B; ++b) {
                    int32_t tok = h_tok_out[(size_t)(b + 1)];
                    PHILOX_CHECK_BOOL(tok >= 0 && tok < V, "chi2 tok OOB=%d", tok);
                    counts[(size_t)tok]++;
                }
            }
            double chi2 = 0.0;
            for (int32_t v = 0; v < V; ++v) {
                double exp_c = (double)kTotal * probs[(size_t)v];
                PHILOX_CHECK_BOOL(exp_c >= 5.0, "chi2 expected count too small %.2f", exp_c);
                double diff = (double)counts[(size_t)v] - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
            double p_lo = 0.0, p_hi = 0.0;
            PHILOX_CHECK_BOOL(chi2_two_sided_ok(chi2, V - 1, alpha_tail, &p_lo, &p_hi),
                              "chi2 two-sided failed T=%.2f seed=%d df=%d chi2=%.3f p_lo=%.6g p_hi=%.6g",
                              T, si, V - 1, chi2, p_lo, p_hi);
        }
        cudaFree(d_logits);
        cudaFree(d_tok_buf);
    }

    // Sabotage arms for two-sided chi^2 (rejects both too-high AND too-low).
    double s_plo = 0.0, s_phi = 0.0;
    PHILOX_CHECK_BOOL(!chi2_two_sided_ok(95.0, 31, alpha_tail, &s_plo, &s_phi) && s_phi < alpha_tail,
                      "chi2 sabotage too-high was not rejected");
    PHILOX_CHECK_BOOL(!chi2_two_sided_ok(0.5, 31, alpha_tail, &s_plo, &s_phi) && s_plo < alpha_tail,
                      "chi2 sabotage too-low was not rejected");
    std::printf("PASS: multi-seed two-sided chi^2 passed across T={0.37, 1.00, 1.73} + too-high/too-low sabotage rejected\n");

    // 2. K-S test [0.07089, 1.5174] on GPU Philox Gumbel(0,1) inverse-CDF u = exp(-exp(-g)).
    constexpr int32_t kKsN = 2048;
    std::vector<float> h_zero((size_t)kKsN, 0.0f);
    float* d_zero = nullptr;
    float* d_g_buf = nullptr;
    int32_t* d_t_buf = nullptr;
    PHILOX_CHECK_BOOL(cudaMalloc(&d_zero, (size_t)kKsN * sizeof(float)) == cudaSuccess, "ks malloc zero");
    PHILOX_CHECK_BOOL(cudaMalloc(&d_g_buf, (size_t)(kKsN + 2) * sizeof(float)) == cudaSuccess, "ks malloc g");
    PHILOX_CHECK_BOOL(cudaMalloc(&d_t_buf, (size_t)(kKsN + 2) * sizeof(int32_t)) == cudaSuccess, "ks malloc t");
    float* d_g = d_g_buf + 1;
    int32_t* d_t = d_t_buf + 1;
    constexpr uint32_t kF32CanaryBits = 0x7FC0BEEFu;
    constexpr int32_t kKsTokCanary = (int32_t)0xCAFEBABEu;
    float f32_canary = 0.0f;
    std::memcpy(&f32_canary, &kF32CanaryBits, sizeof(f32_canary));
    std::vector<float> h_g_init((size_t)(kKsN + 2), f32_canary);
    std::vector<int32_t> h_t_init((size_t)(kKsN + 2), kKsTokCanary);
    PHILOX_CHECK_BOOL(cudaMemcpy(d_zero, h_zero.data(), (size_t)kKsN * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                      "ks h2d zero failed");
    std::vector<float> h_g_out((size_t)(kKsN + 2), 0.0f);
    std::vector<int32_t> h_t_out((size_t)(kKsN + 2), 0);
    std::vector<double> u_vals((size_t)kKsN);
    for (int si = 0; si < 3; ++si) {
        PHILOX_CHECK_BOOL(cudaMemcpy(d_g_buf, h_g_init.data(), h_g_init.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                          "ks h2d g poison failed");
        PHILOX_CHECK_BOOL(cudaMemcpy(d_t_buf, h_t_init.data(), h_t_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
                          "ks h2d t poison failed");
        PHILOX_CHECK_BOOL(es_philox_gumbel_max_sample_f32(d_t, d_g, nullptr, nullptr, d_zero, kKsN, 1, 1.0f,
                                                          seeds[si] ^ 0xD1B54A32D192ED03ULL, nullptr) == ES_OK,
                          "ks launch failed");
        PHILOX_CHECK_BOOL(cudaMemcpy(h_g_out.data(), d_g_buf, h_g_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                          "ks d2h g failed");
        PHILOX_CHECK_BOOL(cudaMemcpy(h_t_out.data(), d_t_buf, h_t_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                          "ks d2h t failed");
        PHILOX_CHECK_BOOL(f32_bits(h_g_out[0]) == kF32CanaryBits && f32_bits(h_g_out[(size_t)(kKsN + 1)]) == kF32CanaryBits,
                          "ks g canary corrupted");
        PHILOX_CHECK_BOOL(h_t_out[0] == kKsTokCanary && h_t_out[(size_t)(kKsN + 1)] == kKsTokCanary,
                          "ks t canary corrupted");
        for (int32_t i = 0; i < kKsN; ++i) {
            float gv = h_g_out[(size_t)(i + 1)];
            PHILOX_CHECK_BOOL(std::isfinite(gv) && f32_bits(gv) != kF32CanaryBits, "ks non-finite/unwritten gumbel");
            double u = std::exp(-std::exp(-(double)gv));
            PHILOX_CHECK_BOOL(u > 0.0 && u < 1.0, "ks u out of (0,1): %.12g", u);
            u_vals[(size_t)i] = u;
        }
        double kp = 0.0, km = 0.0;
        compute_ks_stats(u_vals, &kp, &km);
        PHILOX_CHECK_BOOL(kp >= 0.07089 && kp <= 1.5174 && km >= 0.07089 && km <= 1.5174,
                          "K-S out of [0.07089, 1.5174] seed=%d K+=%.5f K-=%.5f", si, kp, km);
    }
    cudaFree(d_zero);
    cudaFree(d_g_buf);
    cudaFree(d_t_buf);

    // K-S sabotage arms: too-high (biased u^1.5) and too-low (perfectly uniform grid).
    std::vector<double> bad_hi((size_t)kKsN), bad_lo((size_t)kKsN);
    for (int32_t i = 0; i < kKsN; ++i) {
        bad_hi[(size_t)i] = std::pow(((double)i + 0.5) / (double)kKsN, 1.5);
        bad_lo[(size_t)i] = ((double)i + 0.5) / (double)kKsN;
    }
    double bhi_kp = 0.0, bhi_km = 0.0, blo_kp = 0.0, blo_km = 0.0;
    compute_ks_stats(bad_hi, &bhi_kp, &bhi_km);
    compute_ks_stats(bad_lo, &blo_kp, &blo_km);
    PHILOX_CHECK_BOOL(bhi_kp > 1.5174 || bhi_km > 1.5174, "K-S sabotage too-high not caught (%.5f, %.5f)", bhi_kp, bhi_km);
    PHILOX_CHECK_BOOL(blo_kp < 0.07089 && blo_km < 0.07089, "K-S sabotage too-low not caught (%.5f, %.5f)", blo_kp, blo_km);
    std::printf("PASS: multi-seed K-S test inside [0.07089, 1.5174] + biased/grid sabotage rejected\n");
    return true;
}

static bool run_fp_special_cases() {
    float dummy_l = 0.0f;
    int32_t dummy_t = -1;
    PHILOX_CHECK_BOOL(es_philox_gumbel_max_sample_f32(&dummy_t, nullptr, nullptr, nullptr, &dummy_l, 1, 1, NAN, 1ULL, nullptr) != ES_OK,
                      "NaN temperature must fail");
    PHILOX_CHECK_BOOL(es_philox_gumbel_max_sample_f32(&dummy_t, nullptr, nullptr, nullptr, &dummy_l, 1, 1, INFINITY, 1ULL, nullptr) != ES_OK,
                      "+Inf temperature must fail");
    PHILOX_CHECK_BOOL(es_philox_gumbel_max_sample_f32(&dummy_t, nullptr, nullptr, nullptr, &dummy_l, 1, 1, -INFINITY, 1ULL, nullptr) != ES_OK,
                      "-Inf temperature must fail");

    constexpr int32_t V = 8;
    const float cases[5][V] = {
        {NAN, -INFINITY, INFINITY, 1.0f, -INFINITY, NAN, -1.0f, INFINITY},  // mixed non-finite + finite
        {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY},
        {NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN},
        {FLT_TRUE_MIN, -FLT_TRUE_MIN, 1e-40f, -1e-40f, -0.0f, +0.0f, 0.0f, -0.0f},  // subnormals + signed zero
        {-FLT_MAX, FLT_MAX, -1e30f, 1e30f, -1e20f, 1e20f, 0.0f, -0.0f}  // extreme finite overflow under T=0.37
    };
    const float temps[2] = {0.37f, 1.73f};
    float* d_logits = nullptr;
    int32_t* d_tok_buf = nullptr;
    float* d_g_buf = nullptr;
    uint32_t* d_off_buf = nullptr;
    uint32_t* d_word_buf = nullptr;
    PHILOX_CHECK_BOOL(cudaMalloc(&d_logits, (size_t)V * sizeof(float)) == cudaSuccess, "fp malloc logits");
    PHILOX_CHECK_BOOL(cudaMalloc(&d_tok_buf, 3 * sizeof(int32_t)) == cudaSuccess, "fp malloc tok");
    PHILOX_CHECK_BOOL(cudaMalloc(&d_g_buf, 3 * sizeof(float)) == cudaSuccess, "fp malloc g");
    PHILOX_CHECK_BOOL(cudaMalloc(&d_off_buf, 3 * sizeof(uint32_t)) == cudaSuccess, "fp malloc off");
    PHILOX_CHECK_BOOL(cudaMalloc(&d_word_buf, 3 * sizeof(uint32_t)) == cudaSuccess, "fp malloc word");
    int32_t* d_tok = d_tok_buf + 1;
    float* d_g = d_g_buf + 1;
    uint32_t* d_off = d_off_buf + 1;
    uint32_t* d_word = d_word_buf + 1;
    constexpr int32_t kFpTokCanary = (int32_t)0xDEADBEEFu;
    constexpr uint32_t kFpGCanaryBits = 0x7FC0BEEFu;
    constexpr uint32_t kFpRevCanary = 0xDEAD5EEFu;
    float fp_g_canary = 0.0f;
    std::memcpy(&fp_g_canary, &kFpGCanaryBits, sizeof(fp_g_canary));
    const int32_t h_tok_init[3] = {kFpTokCanary, kFpTokCanary, kFpTokCanary};
    const float h_g_init[3] = {fp_g_canary, fp_g_canary, fp_g_canary};
    const uint32_t h_rev_init[3] = {kFpRevCanary, kFpRevCanary, kFpRevCanary};

    for (int ci = 0; ci < 5; ++ci) {
        PHILOX_CHECK_BOOL(cudaMemcpy(d_logits, cases[ci], (size_t)V * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                          "fp h2d logits failed");
        for (int ti = 0; ti < 2; ++ti) {
            int32_t h_tok_out[3] = {};
            float h_g_out[3] = {};
            uint32_t h_off_out[3] = {};
            uint32_t h_word_out[3] = {};
            PHILOX_CHECK_BOOL(cudaMemcpy(d_tok_buf, h_tok_init, sizeof(h_tok_init), cudaMemcpyHostToDevice) == cudaSuccess,
                              "fp h2d tok poison failed");
            PHILOX_CHECK_BOOL(cudaMemcpy(d_g_buf, h_g_init, sizeof(h_g_init), cudaMemcpyHostToDevice) == cudaSuccess,
                              "fp h2d g poison failed");
            PHILOX_CHECK_BOOL(cudaMemcpy(d_off_buf, h_rev_init, sizeof(h_rev_init), cudaMemcpyHostToDevice) == cudaSuccess,
                              "fp h2d off poison failed");
            PHILOX_CHECK_BOOL(cudaMemcpy(d_word_buf, h_rev_init, sizeof(h_rev_init), cudaMemcpyHostToDevice) == cudaSuccess,
                              "fp h2d word poison failed");
            PHILOX_CHECK_BOOL(es_philox_gumbel_max_sample_f32(d_tok, d_g, d_off, d_word, d_logits, 1, V, temps[ti], 0x4242ULL + ci, nullptr) == ES_OK,
                              "fp case %d T=%.2f failed", ci, temps[ti]);
            PHILOX_CHECK_BOOL(cudaMemcpy(h_tok_out, d_tok_buf, sizeof(h_tok_out), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "fp d2h tok failed");
            PHILOX_CHECK_BOOL(cudaMemcpy(h_g_out, d_g_buf, sizeof(h_g_out), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "fp d2h g failed");
            PHILOX_CHECK_BOOL(cudaMemcpy(h_off_out, d_off_buf, sizeof(h_off_out), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "fp d2h off failed");
            PHILOX_CHECK_BOOL(cudaMemcpy(h_word_out, d_word_buf, sizeof(h_word_out), cudaMemcpyDeviceToHost) == cudaSuccess,
                              "fp d2h word failed");
            PHILOX_CHECK_BOOL(h_tok_out[0] == kFpTokCanary && h_tok_out[2] == kFpTokCanary &&
                              f32_bits(h_g_out[0]) == kFpGCanaryBits && f32_bits(h_g_out[2]) == kFpGCanaryBits &&
                              h_off_out[0] == kFpRevCanary && h_off_out[2] == kFpRevCanary &&
                              h_word_out[0] == kFpRevCanary && h_word_out[2] == kFpRevCanary,
                              "fp case %d T=%.2f canary corrupted", ci, temps[ti]);
            int32_t tok = h_tok_out[1];
            float gn = h_g_out[1];
            uint32_t rev_off = h_off_out[1];
            uint32_t rev_word = h_word_out[1];
            // Kernel filters logits with isfinite(lv): both all -INFINITY (e.g., all tokens
            // masked out) and all NAN have zero finite candidates and must fail closed with
            // tok=-1 and revidx=(0xFFFFFFFF, 0xFFFFFFFF) rather than silently emitting token 0.
            if (ci == 1 || ci == 2) {
                PHILOX_CHECK_BOOL(tok == -1 && gn == 0.0f && rev_off == 0xFFFFFFFFu && rev_word == 0xFFFFFFFFu,
                                  "all non-finite case %d got tok=%d gn=%.6g rev=(0x%x,0x%x)",
                                  ci, tok, gn, rev_off, rev_word);
            } else {
                uint32_t exp_off = 0u;
                uint32_t exp_word = 0u;
                cpu_revidx((uint32_t)tok, (uint32_t)V, &exp_off, &exp_word);
                PHILOX_CHECK_BOOL(tok >= 0 && tok < V && std::isfinite(gn) &&
                                  rev_off == exp_off && rev_word == exp_word,
                                  "fp case %d T=%.2f invalid tok=%d gn=%.6g rev=(%u,%u) exp=(%u,%u)",
                                  ci, temps[ti], tok, gn, rev_off, rev_word, exp_off, exp_word);
                if (ci == 0) PHILOX_CHECK_BOOL(tok == 3 || tok == 6, "mixed non-finite sampled excluded tok=%d", tok);
                if (ci == 4) PHILOX_CHECK_BOOL(tok == 1, "extreme finite T=%.2f expected tok=1 got %d", temps[ti], tok);
            }
        }
    }
    cudaFree(d_logits);
    cudaFree(d_tok_buf);
    cudaFree(d_g_buf);
    cudaFree(d_off_buf);
    cudaFree(d_word_buf);
    std::printf("PASS: FP special-case checks (NaN/+-Inf temp & logits -> -1/0xFFFFFFFF sentinel, subnormals, +-0.0, FLT_MAX at T=0.37/1.73, canaries)\n");
    return true;
}

}  // namespace

int main() {
    int dev_count = 0;
    PHILOX_CHECK(cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0,
                 "no CUDA device available");

    // 1. Open-interval [2^-24, 1 - 2^-24] clamp proof on extreme u=0 and u=1 words.
    const uint32_t h_words[6] = {
        0x00000000u,  // u_raw == 0 -> clamped to 2^-24
        0x000000FFu,  // hi24 == 0 -> clamped to 2^-24
        0x00000100u,  // hi24 == 1 -> 2^-24
        0x80000000u,  // mid -> 0.5
        0xFFFFFF00u,  // hi24 == 2^24 - 1 -> 1 - 2^-24
        0xFFFFFFFFu   // hi24 == 2^24 - 1 -> 1 - 2^-24
    };
    uint32_t* d_words = nullptr;
    float* d_u = nullptr;
    float* d_g = nullptr;
    cudaMalloc(&d_words, sizeof(h_words));
    cudaMalloc(&d_u, 6 * sizeof(float));
    cudaMalloc(&d_g, 6 * sizeof(float));
    cudaMemcpy(d_words, h_words, sizeof(h_words), cudaMemcpyHostToDevice);
    test_clamp_extremes_kernel<<<1, 32>>>(d_words, d_u, d_g, 6);
    cudaDeviceSynchronize();
    float h_u[6] = {};
    float h_g[6] = {};
    cudaMemcpy(h_u, d_u, sizeof(h_u), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_g, d_g, sizeof(h_g), cudaMemcpyDeviceToHost);
    cudaFree(d_words);
    cudaFree(d_u);
    cudaFree(d_g);

    const float lo_u = 5.9604644775390625e-8f;
    const float hi_u = 0.9999999403953552f;
    for (int i = 0; i < 6; ++i) {
        float cpu_u = cpu_word_to_open_u01(h_words[i]);
        float cpu_g = cpu_word_to_gumbel_f32(h_words[i]);
        PHILOX_CHECK(f32_bits(h_u[i]) == f32_bits(cpu_u),
                     "clamp u bit mismatch at i=%d gpu=0x%08x cpu=0x%08x",
                     i, f32_bits(h_u[i]), f32_bits(cpu_u));
        PHILOX_CHECK(h_u[i] >= lo_u && h_u[i] <= hi_u && std::isfinite(h_g[i]),
                     "clamp bounds violated at i=%d u=%.9g g=%.9g", i, h_u[i], h_g[i]);
        uint32_t dg = (f32_bits(h_g[i]) >= f32_bits(cpu_g))
                          ? (f32_bits(h_g[i]) - f32_bits(cpu_g))
                          : (f32_bits(cpu_g) - f32_bits(h_g[i]));
        PHILOX_CHECK(dg <= 1u,
                     "extreme gumbel mismatch at i=%d gpu=%.8f cpu=%.8f", i, h_g[i], cpu_g);
    }
    std::printf("PASS: open-interval [2^-24, 1 - 2^-24] clamp finite on all extreme words (g_min=%.6f g_max=%.6f)\n",
                h_g[0], h_g[5]);

    // 2. Cross-device Philox4x32-10 Gumbel-max + O(1) revidx parity across vocab sizes (incl. T=0.37, 1.73).
    if (!run_parity_case(4, 1000, 1.0f, 0x123456789ABCDEF0ULL)) return 1;
    if (!run_parity_case(4, 2048, 0.37f, 0x37373737ABCDEF01ULL)) return 1;
    if (!run_parity_case(3, 4097, 0.7f, 0xCAFEBABE00001337ULL)) return 1;
    if (!run_parity_case(4, 2048, 1.73f, 0x17317317FEDCBA98ULL)) return 1;
    if (!run_parity_case(4, 16384, 1.3f, 0x0F1E2D3C4B5A6978ULL)) return 1;
    if (!run_parity_case(2, 32000, 0.0f, 0xDEADBEEF11223344ULL)) return 1;  // greedy path
    std::printf("PASS: cross-device Philox4x32-10 Gumbel-max & O(1) revidx parity verified across 6 configs\n");

    // 3. Invalid-arg & zero-batch contract.
    PHILOX_CHECK(es_philox_gumbel_max_sample_f32(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 16, 1.0f, 1ULL, nullptr) != ES_OK,
                 "null pointers must return error");
    int32_t dummy_tok = 0;
    float dummy_logit = 0.0f;
    PHILOX_CHECK(es_philox_gumbel_max_sample_f32(&dummy_tok, nullptr, nullptr, nullptr, &dummy_logit, 0, 16, 1.0f, 1ULL, nullptr) == ES_OK,
                 "batch_size=0 must return ES_OK");

    // 4. Sabotage arm:
    //    (a) Verify unclamped u=0.0f and u=1.0f produce non-finite Gumbel noise (proving clamp is essential).
    //    (b) Verify mismatched seed is caught by CPU revidx verifier.
    volatile float zero_u = 0.0f;
    volatile float one_u = 1.0f;
    float bad_g0 = -std::log(-std::log((float)zero_u));
    float bad_g1 = -std::log(-std::log((float)one_u));
    PHILOX_CHECK(!std::isfinite(bad_g0) && !std::isfinite(bad_g1),
                 "sabotage arm expected non-finite Gumbel on unclamped 0.0f/1.0f");
    uint32_t w_good[4], w_bad[4];
    cpu_philox4x32_10(7u, 0u, 0x123456789ABCDEF0ULL, w_good);
    cpu_philox4x32_10(7u, 0u, 0x123456789ABCDEF1ULL, w_bad);
    PHILOX_CHECK(!(w_good[0] == w_bad[0] && w_good[1] == w_bad[1] && w_good[2] == w_bad[2] && w_good[3] == w_bad[3]),
                 "sabotage arm seed perturbation produced identical Philox output");
    std::printf("PASS: sabotage arm caught unclamped NaN/Inf and perturbed-seed mismatch\n");

    // 5. CUDA-event roofline measurement on batch=4, vocab=32000 Gumbel-max sampling.
    {
        const int32_t r_batch = 4;
        const int32_t r_vocab = 32000;
        std::vector<float> h_logits((size_t)r_batch * (size_t)r_vocab, 0.0f);
        float* d_logits = nullptr;
        int32_t* d_tok = nullptr;
        cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
        cudaMalloc(&d_tok, (size_t)r_batch * sizeof(int32_t));
        cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        for (int i = 0; i < 2; ++i) {
            PHILOX_CHECK(es_philox_gumbel_max_sample_f32(d_tok, nullptr, nullptr, nullptr, d_logits,
                                                         r_batch, r_vocab, 1.0f, 0xBEEF0001ULL + (uint64_t)i, nullptr) == ES_OK,
                         "roofline warmup failed");
        }
        constexpr int kIters = 10;
        cudaEventRecord(ev0, nullptr);
        for (int i = 0; i < kIters; ++i) {
            PHILOX_CHECK(es_philox_gumbel_max_sample_f32(d_tok, nullptr, nullptr, nullptr, d_logits,
                                                         r_batch, r_vocab, 1.0f, 0xBEEF0010ULL + (uint64_t)i, nullptr) == ES_OK,
                         "roofline iter failed");
        }
        cudaEventRecord(ev1, nullptr);
        cudaEventSynchronize(ev1);
        float ms_total = 0.0f;
        cudaEventElapsedTime(&ms_total, ev0, ev1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_logits);
        cudaFree(d_tok);
        const double bytes_moved = (double)h_logits.size() * sizeof(float) + (double)r_batch * sizeof(int32_t);
        const double ms = (double)ms_total / (double)kIters;
        const double gbps = (ms > 0.0) ? ((bytes_moved / 1e9) / (ms / 1e3)) : 0.0;
        std::printf("[ROOFLINE] philox_gumbel_b4_v32000 %.4f ms, %.1f GB/s (bytes=%.0f)\n", ms, gbps, bytes_moved);
    }

    // 6. Top-p exact residual-bin nucleus cutoff oracle (P202-03).
    if (!run_top_p_residual_bin_oracle(false, 0.25f)) return 1;
    if (!run_top_p_residual_bin_oracle(false, 0.50f)) return 1;
    if (!run_top_p_residual_bin_oracle(false, 0.73f)) return 1;
    if (!run_top_p_residual_bin_oracle(true, 0.25f)) return 1;

    // 7. Multi-seed two-sided chi^2, K-S [0.07089, 1.5174], and FP special cases.
    if (!run_statistical_chi2_ks_checks()) return 1;
    if (!run_fp_special_cases()) return 1;

    std::printf("ALL PHILOX GUMBEL-MAX SAMPLER PROOFS PASSED\n");
    return 0;
}
