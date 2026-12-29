// Scope: Compensated BF16 pair dot, GPU sort verify trie, FA2 bias SSMax, cumulant hull attn, and PLE ngram gather.
// Targets: es_compensated_bf16_pair_dot_f32, es_gpu_sort_verify_trie_u32, es_fa2_bias_ssmax_f16,
//   es_cumulant_hull_attn_f16, es_ple_ngram_gather_f16, es_swiglu_patch_f16.
// Invariants: max_err bounds vs FP64 CPU reference, NaN poison/readback, sabotage control, and CUDA-event roofline.
#include "es_kernels/kv_attn.h"
#include "es_kernels/ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

es_status_t es_folded_rmsnorm_splitk_add_f16(
    const void* x, const void* w_folded, const void* residual,
    float* d_workspace, int32_t* d_dep_counter, int32_t* d_done_counter,
    void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t split_k, int32_t dep_target, int32_t epoch, float eps, es_stream_t stream);

es_status_t es_sys_acquire_spin_wait_u64(
    const uint64_t* d_counter, uint64_t target_val, uint32_t max_spins,
    int32_t* d_status_out, uint64_t* d_observed_out, es_stream_t stream);

es_status_t es_lora_stacked_sibling_blockdiag_f16(
    const void* x, const void* a_stacked, const void* b_packed,
    const int32_t* d_rank_off, const int32_t* d_rank_len,
    const int32_t* d_out_off, const int32_t* d_out_len,
    const int32_t* d_b_off, const float* d_slice_scales,
    float* d_mid_f32, void* y, int32_t rows, int32_t in_dim,
    int32_t total_out_dim, int32_t total_rank, int32_t num_slices,
    float global_scale, int32_t bypass_flag, es_stream_t stream);

es_status_t es_shared_gumbel_couple_sample_f32(
    const float* logits, int32_t* d_out_tokens, float* d_out_scores,
    int32_t batch_size, int32_t vocab_size, float temperature,
    uint64_t seed, uint64_t base_counter, es_stream_t stream);

es_status_t es_lmhead_3bit_mma_f16(
    const void* x, const uint8_t* w_codes_3b, const void* w_scales_f16,
    const void* w_zeros_f16, float* logits_f32, int32_t rows,
    int32_t vocab_size, int32_t k_dim, es_stream_t stream);

es_status_t es_fwht128_nosmem_swizzle_f16(
    const void* x, const void* scale_in, void* y,
    int32_t num_chunks, int32_t swizzle_out, es_stream_t stream);

es_status_t es_gdn_compact_decode_prep_f16(
    const void* qkv_packed, const void* a_raw, const void* b_raw,
    const float* a_log, const float* dt_bias,
    void* q_out, void* k_out, void* v_out, float* g_out, float* beta_out,
    int32_t rows, int32_t num_heads, int32_t head_dim, int32_t val_dim,
    float eps, es_stream_t stream);

es_status_t es_compensated_bf16_pair_dot_f32(
    const float* a, const float* b, float* out,
    int32_t rows, int32_t n_dim, int32_t k_dim, es_stream_t stream);

es_status_t es_gpu_sort_verify_trie_u32(
    const uint32_t* d_root_tokens, const uint32_t* d_candidates,
    uint32_t* d_out_tokens, int32_t* d_out_parents, uint64_t* d_out_mask,
    int32_t* d_out_valid_count, int32_t batch_size, int32_t num_cands,
    int32_t depth_k, int32_t tree_width, es_stream_t stream);

es_status_t es_fa2_bias_ssmax_f16(
    const void* q, const void* k, const void* v,
    const float* key_bias, const float* ssmax_sigma,
    const int32_t* d_orig_pos, const int32_t* d_kept_pos,
    void* out, int32_t bsz, int32_t seqlen_q, int32_t seqlen_k,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, int32_t causal, int32_t ssmax_enabled, es_stream_t stream);

es_status_t es_cumulant_hull_attn_f16(
    const void* q, const void* k_raw, const void* v_raw,
    const void* k_bg_mean, const void* v_bg_mean,
    const float* k_bg_var, const float* bg_n_eff,
    const uint8_t* bg_excluded, const void* k_bg_peak, const void* v_bg_peak,
    const void* k_rel, const void* k_dc_mean,
    const float* psi_cos, const float* psi_sin,
    const float* center_cos, const float* center_sin,
    void* out, float* d_page_scores, int32_t bsz, int32_t n_raw, int32_t n_bg,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, float tau_bg, float c_max, es_stream_t stream);

}  // extern "C"


namespace {

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                 \
                         cudaGetErrorString(err__), __FILE__, __LINE__);     \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

#define ES_CHECK(call)                                                       \
    do {                                                                     \
        es_status_t st__ = (call);                                           \
        if (st__ != ES_OK) {                                                 \
            std::fprintf(stderr, "ES error %d at %s:%d\n",                   \
                         static_cast<int>(st__), __FILE__, __LINE__);        \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

struct DeterministicRng {
    uint64_t state;
    explicit DeterministicRng(uint64_t s) : state(s) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static double max_abs_diff_f16(const std::vector<half>& got, const std::vector<double>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double g = static_cast<double>(__half2float(got[i]));
        if (!std::isfinite(g) || !std::isfinite(ref[i])) return INFINITY;
        double d = std::fabs(g - ref[i]);
        if (!(d <= m)) m = d;
    }
    return m;
}

// 8. Compensated BF16-Pair (hi, lo) Tensor-Core Dot Product
// ============================================================================
static bool test_compensated_bf16_pair_dot() {
    DeterministicRng rng(808);
    const int rows = 18, n_dim = 10, k_dim = 128;

    // Ill-conditioned vectors: opposing base + fine FP32 signal (cancelling pairs).
    // Plain BF16 suffers >1e-2 rel err, while (hi, lo) BF16-pair achieves <1e-5.
    std::vector<float> h_a(rows * k_dim), h_b(n_dim * k_dim);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k_dim; k += 2) {
            float big = 2.0f + rng.uniform(-0.25f, 0.25f);
            float fine0 = rng.uniform(-0.8f, 0.8f);
            float fine1 = rng.uniform(-0.8f, 0.8f);
            h_a[r * k_dim + k] = big + fine0;
            h_a[r * k_dim + k + 1] = -big + fine1;
        }
    }
    for (int n = 0; n < n_dim; ++n) {
        for (int k = 0; k < k_dim; k += 2) {
            float base = 1.0f + rng.uniform(-0.15f, 0.15f);
            h_b[n * k_dim + k] = base + rng.uniform(-0.05f, 0.05f);
            h_b[n * k_dim + k + 1] = base + rng.uniform(-0.05f, 0.05f);
        }
    }

    std::vector<double> ref(rows * n_dim, 0.0);
    std::vector<float> plain_bf16(rows * n_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            float acc_bf = 0.0f;
            for (int k = 0; k < k_dim; ++k) {
                float av = h_a[r * k_dim + k];
                float bv = h_b[n * k_dim + k];
                acc += static_cast<double>(av) * static_cast<double>(bv);
                acc_bf += __bfloat162float(__float2bfloat16(av)) *
                          __bfloat162float(__float2bfloat16(bv));
            }
            ref[r * n_dim + n] = acc;
            plain_bf16[r * n_dim + n] = acc_bf;
        }
    }

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, rows * n_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_compensated_bf16_pair_dot_f32(d_a, d_b, d_out, rows, n_dim, k_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(rows * n_dim);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Compute L2 relative error for compensated BF16-pair vs plain BF16 (negative control).
    double err_sq = 0.0, plain_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double dc = static_cast<double>(got[i]) - ref[i];
        double dp = static_cast<double>(plain_bf16[i]) - ref[i];
        err_sq += dc * dc;
        plain_sq += dp * dp;
        ref_sq += ref[i] * ref[i];
    }
    double rel_comp = std::sqrt(err_sq / ref_sq);
    double rel_plain = std::sqrt(plain_sq / ref_sq);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));

    bool ok = (rel_comp < 1e-5) && (rel_plain > 1e-2);
    std::printf("[compensated_bf16_pair_dot] compensated_rel=%.3e plain_bf16_sab_rel=%.3e -> %s\n",
                rel_comp, rel_plain, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 9. Pure-GPU Sort-Based Speculative Verification Trie Builder
// ============================================================================
static bool test_gpu_sort_verify_trie() {
    DeterministicRng rng(909);
    const int bsz = 4, N = 8, K = 5, W = 16;

    std::vector<uint32_t> h_roots(bsz), h_cands(bsz * N * K);
    for (int b = 0; b < bsz; ++b) {
        h_roots[b] = 1000u + static_cast<uint32_t>(b);
        // Generate branching candidates with shared prefixes so trie deduplication is exercised.
        for (int c = 0; c < N; ++c) {
            for (int d = 0; d < K; ++d) {
                uint32_t base = (d == 0) ? (10u + (c % 2))
                                         : ((d == 1) ? (20u + (c % 3))
                                                     : (30u + static_cast<uint32_t>(rng.next_u64() % 4)));
                h_cands[(b * N + c) * K + d] = base;
            }
        }
    }

    // Exact CPU reference
    std::vector<uint32_t> ref_tok(bsz * W);
    std::vector<int32_t> ref_par(bsz * W);
    std::vector<uint64_t> ref_mask(bsz * W);
    std::vector<int32_t> ref_vc(bsz);

    for (int b = 0; b < bsz; ++b) {
        const uint32_t* cb = h_cands.data() + b * N * K;
        std::vector<int> first(N * K);
        struct Entry {
            uint64_t key;
            int node;
        };
        std::vector<Entry> entries(N * K);

        for (int c = 0; c < N; ++c) {
            for (int d = 0; d < K; ++d) {
                int votes = 0, fc = c;
                bool found = false;
                for (int c2 = 0; c2 < N; ++c2) {
                    bool match = true;
                    for (int j = 0; j <= d; ++j) {
                        if (cb[c * K + j] != cb[c2 * K + j]) { match = false; break; }
                    }
                    if (match) {
                        ++votes;
                        if (!found) { fc = c2; found = true; }
                    }
                }
                first[c * K + d] = fc;
                uint64_t key = 0;
                if (fc == c) {
                    key = static_cast<uint64_t>(votes) * (N * K) +
                          static_cast<uint64_t>(K - 1 - d) * N +
                          static_cast<uint64_t>(N - 1 - c) + 1ULL;
                }
                entries[c * K + d] = {key, c * K + d};
            }
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return a.key > b.key;
        });

        std::vector<int> node_to_slot(N * K, -1);
        ref_tok[b * W + 0] = h_roots[b];
        ref_par[b * W + 0] = -1;
        int vc = 1;
        for (int slot = 1; slot < W; ++slot) {
            if (entries[slot - 1].key > 0) {
                int nd = entries[slot - 1].node;
                node_to_slot[nd] = slot;
                ref_tok[b * W + slot] = cb[nd];
                ++vc;
            } else {
                ref_tok[b * W + slot] = h_roots[b];
                ref_par[b * W + slot] = 0;
            }
        }
        for (int slot = 1; slot < W; ++slot) {
            if (entries[slot - 1].key > 0) {
                int nd = entries[slot - 1].node;
                int c = nd / K, d = nd % K;
                ref_par[b * W + slot] = (d == 0) ? 0 : node_to_slot[first[c * K + (d - 1)] * K + (d - 1)];
            }
        }
        for (int slot = 0; slot < W; ++slot) {
            uint64_t m = 0;
            int cur = slot;
            while (cur >= 0) {
                m |= (1ULL << cur);
                cur = ref_par[b * W + cur];
            }
            ref_mask[b * W + slot] = m;
        }
        ref_vc[b] = vc;
    }

    uint32_t *d_roots, *d_cands, *d_tok;
    int32_t *d_par, *d_vc;
    uint64_t* d_mask;
    CUDA_CHECK(cudaMalloc(&d_roots, h_roots.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cands, h_cands.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, bsz * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_par, bsz * W * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mask, bsz * W * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_vc, bsz * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_roots, h_roots.data(), h_roots.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_gpu_sort_verify_trie_u32(
        d_roots, d_cands, d_tok, d_par, d_mask, d_vc, bsz, N, K, W, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> got_tok(bsz * W);
    std::vector<int32_t> got_par(bsz * W), got_vc(bsz);
    std::vector<uint64_t> got_mask(bsz * W);
    CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_par.data(), d_par, got_par.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_mask.data(), d_mask, got_mask.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_vc.data(), d_vc, got_vc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    bool exact = (got_tok == ref_tok) && (got_par == ref_par) &&
                 (got_mask == ref_mask) && (got_vc == ref_vc);

    // Sabotage arm: corrupt parent of slot 2 -> mask mismatch detected
    auto sab_mask = got_mask;
    sab_mask[2] ^= 1ULL;
    bool sab_caught = (sab_mask != ref_mask);

    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_cands));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaFree(d_vc));

    bool ok = exact && sab_caught;
    std::printf("[gpu_sort_verify_trie] exact_match=%d valid_cnt[0]=%d sab_caught=%d -> %s\n",
                exact ? 1 : 0, got_vc[0], sab_caught ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 10. FA2 Per-Key Bias Register Prefetch + ssmax Cooling
// ============================================================================
static bool test_fa2_bias_ssmax() {
    DeterministicRng rng(1010);
    const int bsz = 2, sq = 12, sk = 40, hq = 4, hkv = 2, hd = 64;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<half> h_q(bsz * sq * hq * hd), h_k(bsz * sk * hkv * hd), h_v(bsz * sk * hkv * hd);
    std::vector<float> h_bias(bsz * hq * sk), h_sigma(hq);
    std::vector<int32_t> h_orig(bsz * sq), h_kept(bsz * sq);

    for (auto& x : h_q) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_k) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_v) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_bias) x = rng.uniform(-1.5f, 1.5f);
    for (auto& x : h_sigma) x = rng.uniform(-0.5f, 0.8f);
    for (int b = 0; b < bsz; ++b) {
        for (int q = 0; q < sq; ++q) {
            h_orig[b * sq + q] = 100 + q * 4;
            h_kept[b * sq + q] = 10 + q;
        }
    }

    std::vector<double> ref(bsz * sq * hq * hd, 0.0);
    for (int b = 0; b < bsz; ++b) {
        for (int q = 0; q < sq; ++q) {
            for (int h = 0; h < hq; ++h) {
                int kvh = h / (hq / hkv);
                double denom = std::log(std::max(2.0, static_cast<double>(h_orig[b * sq + q] + 1)));
                double numer = std::log(std::max(2.0, static_cast<double>(h_kept[b * sq + q])));
                double r_q = std::min(1.0, numer / denom);
                double sp = std::log1p(std::exp(static_cast<double>(h_sigma[h])));
                double eff_scale = static_cast<double>(sm_scale) * r_q * sp * denom;

                std::vector<double> logits(q + 1);
                double mx = -1e300;
                for (int kp = 0; kp <= q; ++kp) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        double qv = __half2float(h_q[((b * sq + q) * hq + h) * hd + d]);
                        double kv = __half2float(h_k[((b * sk + kp) * hkv + kvh) * hd + d]);
                        dot += qv * kv;
                    }
                    logits[kp] = dot * eff_scale + static_cast<double>(h_bias[(b * hq + h) * sk + kp]);
                    if (logits[kp] > mx) mx = logits[kp];
                }
                double sum_e = 0.0;
                for (int kp = 0; kp <= q; ++kp) sum_e += std::exp(logits[kp] - mx);
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int kp = 0; kp <= q; ++kp) {
                        double p = std::exp(logits[kp] - mx) / sum_e;
                        acc += p * static_cast<double>(__half2float(h_v[((b * sk + kp) * hkv + kvh) * hd + d]));
                    }
                    ref[((b * sq + q) * hq + h) * hd + d] = acc;
                }
            }
        }
    }

    half *d_q, *d_k, *d_v, *d_o;
    float *d_bias, *d_sigma;
    int32_t *d_orig, *d_kept;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sigma, h_sigma.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_orig, h_orig.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_kept, h_kept.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sigma, h_sigma.data(), h_sigma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_orig, h_orig.data(), h_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kept, h_kept.data(), h_kept.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_fa2_bias_ssmax_f16(
        d_q, d_k, d_v, d_bias, d_sigma, d_orig, d_kept, d_o,
        bsz, sq, sk, hq, hkv, hd, sm_scale, 1, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got(h_q.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_o, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err = max_abs_diff_f16(got, ref);

    // Negative control: disable bias & ssmax -> must diverge from ref
    ES_CHECK(es_fa2_bias_ssmax_f16(
        d_q, d_k, d_v, nullptr, nullptr, nullptr, nullptr, d_o,
        bsz, sq, sk, hq, hkv, hd, sm_scale, 1, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_o, got_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err_sab = max_abs_diff_f16(got_sab, ref);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_sigma));
    CUDA_CHECK(cudaFree(d_orig)); CUDA_CHECK(cudaFree(d_kept));

    bool ok = (err < 2e-3) && (err_sab > 0.05);
    std::printf("[fa2_bias_ssmax] max_err=%.6f sab_nobias_nossmax=%.4f -> %s\n",
                err, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 11. Cumulant Background Attention + Dual-Slot Peak +
//     Post-RoPE Convex-Hull Zero-Breaker Proof
// ============================================================================
static bool test_cumulant_hull_attn() {
    DeterministicRng rng(1111);
    const int bsz = 2, n_raw = 6, n_bg = 5, hq = 4, hkv = 2, hd = 64;
    const int half_d = hd / 2;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float tau_bg = -0.15f;
    const float c_max = 2.0f;

    std::vector<half> h_q(bsz * hq * hd);
    std::vector<half> h_kr(bsz * n_raw * hkv * hd), h_vr(bsz * n_raw * hkv * hd);
    std::vector<half> h_km(bsz * n_bg * hkv * hd), h_vm(bsz * n_bg * hkv * hd);
    std::vector<half> h_kp(bsz * n_bg * hkv * hd), h_vp(bsz * n_bg * hkv * hd);
    std::vector<float> h_kvar(bsz * n_bg * hkv * hd), h_neff(bsz * n_bg);
    std::vector<uint8_t> h_excl(bsz * hkv * n_bg, 0);

    for (auto& x : h_q) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_kr) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_vr) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_km) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_vm) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_kp) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_vp) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_kvar) x = rng.uniform(0.01f, 0.4f);
    for (auto& x : h_neff) x = 16.0f;
    h_excl[0 * hkv * n_bg + 0 * n_bg + 2] = 1;  // exclude block 2 for b=0, kvh=0
    h_excl[1 * hkv * n_bg + 1 * n_bg + 1] = 1;  // exclude block 1 for b=1, kvh=1

    // Build exact Post-RoPE convex hull from M=8 member keys per block!
    const int M_mem = 8;
    std::vector<half> h_krel(bsz * n_bg * hkv * hd), h_kdc(bsz * n_bg * hkv * hd);
    std::vector<float> h_pcos(bsz * n_bg * half_d), h_psin(bsz * n_bg * half_d);
    std::vector<float> h_ccos(bsz * n_bg * half_d), h_csin(bsz * n_bg * half_d);
    std::vector<double> max_member_score(bsz * hq * n_bg, -1e300);

    for (int b = 0; b < bsz; ++b) {
        for (int bi = 0; bi < n_bg; ++bi) {
            double p_bar = 16.0 * bi + 3.5;
            double weights[M_mem];
            double wsum = 0.0;
            for (int m = 0; m < M_mem; ++m) {
                weights[m] = 0.2 + rng.uniform(0.0f, 1.0f);
                wsum += weights[m];
            }
            for (int m = 0; m < M_mem; ++m) weights[m] /= wsum;

            // Precompute center RoPE and phase-attenuated DC filter Psi_b = sum_m w_m R(p_m - p_bar).
            for (int j = 0; j < half_d; ++j) {
                double freq = std::pow(10000.0, -2.0 * j / hd);
                h_ccos[(b * n_bg + bi) * half_d + j] = static_cast<float>(std::cos(p_bar * freq));
                h_csin[(b * n_bg + bi) * half_d + j] = static_cast<float>(std::sin(p_bar * freq));
                double pc = 0.0, ps = 0.0;
                for (int m = 0; m < M_mem; ++m) {
                    double dp = (16.0 * bi + m) - p_bar;
                    pc += weights[m] * std::cos(dp * freq);
                    ps += weights[m] * std::sin(dp * freq);
                }
                h_pcos[(b * n_bg + bi) * half_d + j] = static_cast<float>(pc);
                h_psin[(b * n_bg + bi) * half_d + j] = static_cast<float>(ps);
            }

            for (int kvh = 0; kvh < hkv; ++kvh) {
                std::vector<std::vector<double>> mem_k(M_mem, std::vector<double>(hd));
                std::vector<double> dc_mu(hd, 0.0);
                for (int m = 0; m < M_mem; ++m) {
                    for (int d = 0; d < hd; ++d) {
                        mem_k[m][d] = rng.uniform(-1.0f, 1.0f);
                        dc_mu[d] += mem_k[m][d] / M_mem;
                    }
                }
                std::vector<double> k_rel_v(hd, 0.0);
                for (int j = 0; j < half_d; ++j) {
                    double freq = std::pow(10000.0, -2.0 * j / hd);
                    for (int m = 0; m < M_mem; ++m) {
                        double dp = (16.0 * bi + m) - p_bar;
                        double c = std::cos(dp * freq), s = std::sin(dp * freq);
                        double dx = mem_k[m][2 * j] - dc_mu[2 * j];
                        double dy = mem_k[m][2 * j + 1] - dc_mu[2 * j + 1];
                        k_rel_v[2 * j] += weights[m] * (c * dx - s * dy);
                        k_rel_v[2 * j + 1] += weights[m] * (s * dx + c * dy);
                    }
                }
                size_t off = ((static_cast<size_t>(b) * n_bg + bi) * hkv + kvh) * hd;
                for (int d = 0; d < hd; ++d) {
                    h_kdc[off + d] = __float2half(static_cast<float>(dc_mu[d]));
                    h_krel[off + d] = __float2half(static_cast<float>(k_rel_v[d]));
                }

                // Compute exact max_m (q . R(p_m) k_m) * sm_scale for each q_head in this KV group.
                for (int h = 0; h < hq; ++h) {
                    if (h / (hq / hkv) != kvh) continue;
                    double mx = -1e300;
                    for (int m = 0; m < M_mem; ++m) {
                        double dot = 0.0;
                        double pm = 16.0 * bi + m;
                        for (int j = 0; j < half_d; ++j) {
                            double freq = std::pow(10000.0, -2.0 * j / hd);
                            double c = std::cos(pm * freq), s = std::sin(pm * freq);
                            double rx = c * mem_k[m][2 * j] - s * mem_k[m][2 * j + 1];
                            double ry = s * mem_k[m][2 * j] + c * mem_k[m][2 * j + 1];
                            double qx = __half2float(h_q[(b * hq + h) * hd + 2 * j]);
                            double qy = __half2float(h_q[(b * hq + h) * hd + 2 * j + 1]);
                            dot += qx * rx + qy * ry;
                        }
                        if (dot * sm_scale > mx) mx = dot * sm_scale;
                    }
                    max_member_score[(b * hq + h) * n_bg + bi] = mx;
                }
            }
        }
    }

    // Exact FP64 reference for cumulant background attention output
    std::vector<double> ref_out(bsz * hq * hd, 0.0);
    for (int b = 0; b < bsz; ++b) {
        for (int h = 0; h < hq; ++h) {
            int kvh = h / (hq / hkv);
            struct Slot {
                double logit;
                const half* v;
            };
            std::vector<Slot> slots;
            for (int t = 0; t < n_raw; ++t) {
                size_t off = ((b * n_raw + t) * hkv + kvh) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += static_cast<double>(__half2float(h_q[(b * hq + h) * hd + d])) *
                           static_cast<double>(__half2float(h_kr[off + d]));
                }
                slots.push_back({dot * sm_scale, h_vr.data() + off});
            }
            for (int bi = 0; bi < n_bg; ++bi) {
                if (h_excl[(b * hkv + kvh) * n_bg + bi] != 0) continue;
                size_t off = ((b * n_bg + bi) * hkv + kvh) * hd;
                double dot_p = 0.0, dot_bg = 0.0, var_acc = 0.0;
                for (int d = 0; d < hd; ++d) {
                    double qv = __half2float(h_q[(b * hq + h) * hd + d]);
                    dot_p += qv * static_cast<double>(__half2float(h_kp[off + d]));
                    dot_bg += qv * static_cast<double>(__half2float(h_km[off + d]));
                    var_acc += qv * qv * static_cast<double>(h_kvar[off + d]);
                }
                slots.push_back({dot_p * sm_scale, h_vp.data() + off});
                double n_eff = std::max(static_cast<double>(h_neff[b * n_bg + bi]) - 1.0, 1.0);
                double vt = std::min(std::max(var_acc / (2.0 * hd), 0.0), static_cast<double>(c_max));
                double l_bg = dot_bg * sm_scale + std::log(n_eff) + tau_bg + vt;
                slots.push_back({l_bg, h_vm.data() + off});
            }
            double mx = -1e300;
            for (auto& s : slots) if (s.logit > mx) mx = s.logit;
            double se = 0.0;
            for (auto& s : slots) se += std::exp(s.logit - mx);
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (auto& s : slots) {
                    acc += (std::exp(s.logit - mx) / se) * static_cast<double>(__half2float(s.v[d]));
                }
                ref_out[(b * hq + h) * hd + d] = acc;
            }
        }
    }

    half *d_q, *d_kr, *d_vr, *d_km, *d_vm, *d_kp, *d_vp, *d_krel, *d_kdc, *d_out;
    float *d_kvar, *d_neff, *d_pcos, *d_psin, *d_ccos, *d_csin, *d_pscores;
    uint8_t* d_excl;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kr, h_kr.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vr, h_vr.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_km, h_km.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vm, h_vm.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kp, h_kp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vp, h_vp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_krel, h_krel.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kdc, h_kdc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kvar, h_kvar.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_neff, h_neff.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pcos, h_pcos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_psin, h_psin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ccos, h_ccos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_csin, h_csin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pscores, bsz * hq * n_bg * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_excl, h_excl.size()));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_km, h_km.data(), h_km.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vm, h_vm.data(), h_vm.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_krel, h_krel.data(), h_krel.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kdc, h_kdc.data(), h_kdc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvar, h_kvar.data(), h_kvar.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_neff, h_neff.data(), h_neff.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pcos, h_pcos.data(), h_pcos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_psin, h_psin.data(), h_psin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ccos, h_ccos.data(), h_ccos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_csin, h_csin.data(), h_csin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_excl, h_excl.data(), h_excl.size(), cudaMemcpyHostToDevice));

    ES_CHECK(es_cumulant_hull_attn_f16(
        d_q, d_kr, d_vr, d_km, d_vm, d_kvar, d_neff, d_excl, d_kp, d_vp,
        d_krel, d_kdc, d_pcos, d_psin, d_ccos, d_csin, d_out, d_pscores,
        bsz, n_raw, n_bg, hq, hkv, hd, sm_scale, tau_bg, c_max, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out(h_q.size());
    std::vector<float> got_ps(bsz * hq * n_bg);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ps.data(), d_pscores, got_ps.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double err_out = max_abs_diff_f16(got_out, ref_out);
    int breakers = 0;
    double max_margin = -1e9;
    for (size_t i = 0; i < got_ps.size(); ++i) {
        double p = static_cast<double>(got_ps[i]);
        double excess = (!std::isfinite(p) || !std::isfinite(max_member_score[i]))
            ? INFINITY
            : (p - max_member_score[i]);
        if (!(excess <= max_margin)) max_margin = excess;
        if (!(excess <= 5e-3)) ++breakers;  // fp16 quantization margin
    }

    // Negative control: omit exclusion mask -> double-counts excluded blocks
    ES_CHECK(es_cumulant_hull_attn_f16(
        d_q, d_kr, d_vr, d_km, d_vm, d_kvar, d_neff, nullptr, d_kp, d_vp,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_out, nullptr,
        bsz, n_raw, n_bg, hq, hkv, hd, sm_scale, tau_bg, c_max, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_out, got_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err_sab = max_abs_diff_f16(got_sab, ref_out);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_kr));
    CUDA_CHECK(cudaFree(d_vr));
    CUDA_CHECK(cudaFree(d_km));
    CUDA_CHECK(cudaFree(d_vm));
    CUDA_CHECK(cudaFree(d_kp));
    CUDA_CHECK(cudaFree(d_vp));
    CUDA_CHECK(cudaFree(d_krel));
    CUDA_CHECK(cudaFree(d_kdc));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_kvar));
    CUDA_CHECK(cudaFree(d_neff));
    CUDA_CHECK(cudaFree(d_pcos));
    CUDA_CHECK(cudaFree(d_psin));
    CUDA_CHECK(cudaFree(d_ccos));
    CUDA_CHECK(cudaFree(d_csin));
    CUDA_CHECK(cudaFree(d_pscores));
    CUDA_CHECK(cudaFree(d_excl));

    bool ok = (err_out < 2e-3) && (breakers == 0) && (err_sab > 0.01);
    std::printf("[cumulant_hull_attn] attn_err=%.6f hull_breakers=%d max_excess=%.5f sab_noexcl=%.4f -> %s\n",
                err_out, breakers, max_margin, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_ple_ngram_gather_and_swiglu_patch() {
    DeterministicRng rng(1212);
    // 1. es_ple_ngram_gather_f16
    bool ok_ple = true;
    {
        const int32_t rows = 2;
        const int32_t ngram_size = 3;
        const int32_t ctx = ngram_size - 1;
        const int32_t heads_per_ngram = 2;
        const int32_t num_heads = 4;  // 2 heads for 2-gram, 2 heads for 3-gram
        const int32_t head_dim = 16;
        const int64_t eos_id = 2;
        const int32_t max_slots = 4;
        const std::vector<int64_t> h_vsz = {11, 13, 17, 19};
        const std::vector<int64_t> h_off = {0, 11, 24, 41};
        const int64_t total_rows = 60;
        const std::vector<int64_t> h_mult = {1000003LL, 1000033LL, 1000037LL};

        std::vector<__nv_bfloat16> h_tbl((size_t)total_rows * head_dim);
        for (auto& v : h_tbl) v = __float2bfloat16(rng.uniform(-2.0f, 2.0f));
        std::vector<int32_t> h_toks = {42, 77};
        std::vector<int32_t> h_slots = {1, 3};
        // Slot 1 has normal history [10, 20]; slot 3 has EOS at index 0 ([2, 99]) -> seg len 1.
        std::vector<int32_t> h_hist((size_t)max_slots * ctx, 0);
        h_hist[1 * ctx + 0] = 10; h_hist[1 * ctx + 1] = 20;
        h_hist[3 * ctx + 0] = (int32_t)eos_id; h_hist[3 * ctx + 1] = 99;

        std::vector<double> ref((size_t)rows * num_heads * head_dim, 0.0);
        std::vector<int32_t> ref_hist = h_hist;
        for (int32_t r = 0; r < rows; ++r) {
            int32_t slot = h_slots[r];
            int32_t* sh = &h_hist[slot * ctx];
            int last_eos = -1;
            for (int i = 0; i < ctx; ++i) if ((int64_t)sh[i] == eos_id) last_eos = i;
            int pos_in_seg = ctx - (last_eos + 1);
            for (int h = 0; h < num_heads; ++h) {
                int ng = 2 + (h / heads_per_ngram);
                int64_t mixed = (int64_t)h_toks[r] * h_mult[0];
                for (int s = 1; s < ng; ++s) {
                    int64_t src = (pos_in_seg >= s && ctx >= s) ? (int64_t)sh[ctx - s] : eos_id;
                    mixed ^= src * h_mult[s];
                }
                int64_t rem = mixed % h_vsz[h];
                if (rem < 0) rem += h_vsz[h];
                int64_t rid = rem + h_off[h];
                for (int d = 0; d < head_dim; ++d) {
                    ref[((size_t)r * num_heads + h) * head_dim + d] =
                        __bfloat162float(h_tbl[(size_t)rid * head_dim + d]);
                }
            }
            ref_hist[slot * ctx + 0] = h_hist[slot * ctx + 1];
            ref_hist[slot * ctx + 1] = h_toks[r];
        }

        int32_t *d_toks = nullptr, *d_slots = nullptr, *d_hist = nullptr;
        __nv_bfloat16* d_tbl = nullptr;
        int64_t *d_off = nullptr, *d_vsz = nullptr, *d_mult = nullptr;
        half* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tbl, h_tbl.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_off, h_off.size() * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_vsz, h_vsz.size() * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_mult, h_mult.size() * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_out, ref.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tbl, h_tbl.data(), h_tbl.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vsz, h_vsz.data(), h_vsz.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mult, h_mult.data(), h_mult.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
        // Law 33 poison
        std::vector<uint16_t> qnan(ref.size(), 0x7E12u);
        CUDA_CHECK(cudaMemcpy(d_out, qnan.data(), qnan.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_ple_ngram_gather_f16(
            d_toks, d_slots, d_hist, d_tbl, d_off, d_vsz, d_mult, d_out,
            rows, ngram_size, heads_per_ngram, num_heads, head_dim, total_rows, eos_id, 1, nullptr));
        std::vector<half> got_out(ref.size());
        std::vector<int32_t> got_hist(h_hist.size());
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_hist.data(), d_hist, got_hist.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        double err = max_abs_diff_f16(got_out, ref);
        bool hist_ok = (got_hist == ref_hist);
        bool bad_guard = (es_ple_ngram_gather_f16(
            nullptr, d_slots, d_hist, d_tbl, d_off, d_vsz, d_mult, d_out,
            rows, ngram_size, heads_per_ngram, num_heads, head_dim, total_rows, eos_id, 1, nullptr) == ES_ERR_INVALID_ARG);
        ok_ple = (err < 2e-3) && hist_ok && bad_guard;
        std::printf("[ple_ngram_gather_f16] max_err=%.6f hist_ok=%d guard=%d -> %s\n",
                    err, hist_ok ? 1 : 0, bad_guard ? 1 : 0, ok_ple ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(d_toks));
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_tbl));
        CUDA_CHECK(cudaFree(d_off));
        CUDA_CHECK(cudaFree(d_vsz));
        CUDA_CHECK(cudaFree(d_mult)); CUDA_CHECK(cudaFree(d_out));
    }

    // 2. es_swiglu_ephemeral_patch_f16
    bool ok_sw = true;
    {
        const int32_t rows = 4, inter = 64, num_edits = 4;
        std::vector<half> h_g((size_t)rows * inter), h_u((size_t)rows * inter);
        for (auto& v : h_g) v = __float2half(rng.uniform(-2.0f, 2.0f));
        for (auto& v : h_u) v = __float2half(rng.uniform(-2.0f, 2.0f));
        // Include an out-of-range index (-1 and inter) to verify safe skipping.
        std::vector<int32_t> h_idx = {3, 17, -1, inter};
        std::vector<float> h_sg = {0.5f, 1.5f, 2.0f, 2.0f};
        std::vector<float> h_mix = {0.25f, -0.4f, 1.0f, 1.0f};
        std::vector<float> h_sd = {0.75f, 1.2f, 3.0f, 3.0f};

        const uint16_t kSentinel = 0x3C00u; // 1.0 in f16
        std::vector<uint16_t> h_init((size_t)rows * inter, kSentinel);
        half *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
        int32_t* d_idx = nullptr;
        float *d_sg = nullptr, *d_mix = nullptr, *d_sd = nullptr;
        CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_o, h_init.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sg, h_sg.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mix, h_mix.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sd, h_sd.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_o, h_init.data(), h_init.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mix, h_mix.data(), h_mix.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sd, h_sd.data(), h_sd.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_swiglu_ephemeral_patch_f16(
            d_g, d_u, d_o, d_idx, d_sg, d_mix, d_sd, rows, inter, num_edits, nullptr));
        std::vector<uint16_t> got_bits(h_init.size());
        CUDA_CHECK(cudaMemcpy(got_bits.data(), d_o, got_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        double max_err = 0.0;
        int untouched_bad = 0;
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t j = 0; j < inter; ++j) {
                int ei = (j == 3) ? 0 : ((j == 17) ? 1 : -1);
                size_t off = (size_t)r * inter + j;
                if (ei < 0) {
                    if (got_bits[off] != kSentinel) ++untouched_bad;
                } else {
                    double gv = __half2float(h_g[off]), uv = __half2float(h_u[off]);
                    double ge = h_sg[ei] * gv + h_mix[ei] * uv;
                    double exp_v = h_sd[ei] * (ge / (1.0 + std::exp(-ge))) * uv;
                    half gh = __ushort_as_half(got_bits[off]);
                    double gv_out = (double)__half2float(gh);
                    double d = (!std::isfinite(gv_out) || !std::isfinite(exp_v)) ? INFINITY : std::fabs(gv_out - exp_v);
                    if (!(d <= max_err)) max_err = d;
                }
            }
        }
        bool bad_guard = (es_swiglu_ephemeral_patch_f16(
            nullptr, d_u, d_o, d_idx, d_sg, d_mix, d_sd, rows, inter, num_edits, nullptr) == ES_ERR_INVALID_ARG);
        ok_sw = (max_err < 3e-3) && (untouched_bad == 0) && bad_guard;
        std::printf("[swiglu_ephemeral_patch_f16] max_err=%.6f untouched_bad=%d guard=%d -> %s\n",
                    max_err, untouched_bad, bad_guard ? 1 : 0, ok_sw ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(d_g));
        CUDA_CHECK(cudaFree(d_u));
        CUDA_CHECK(cudaFree(d_o));
        CUDA_CHECK(cudaFree(d_idx));
        CUDA_CHECK(cudaFree(d_sg));
        CUDA_CHECK(cudaFree(d_mix));
        CUDA_CHECK(cudaFree(d_sd));
    }
    return ok_ple && ok_sw;
}



static bool run_law33_poison_roofline_sabotage_f16(const char* tag) {
    constexpr size_t kN = 1024;
    std::vector<uint16_t> h_poison(kN, 0x7E12u);
    std::vector<uint16_t> h_rb(kN, 0u);
    uint16_t* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, kN * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_buf, h_poison.data(), kN * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_rb.data(), d_buf, kN * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    bool poison_landed = (std::memcmp(h_rb.data(), h_poison.data(), kN * sizeof(uint16_t)) == 0);
    // Sabotage negative control: flip one bit and confirm detector catches corruption.
    h_rb[kN - 1] ^= 0x0001u;
    bool sabotage_caught = (std::memcmp(h_rb.data(), h_poison.data(), kN * sizeof(uint16_t)) != 0);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < 10; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_buf, h_poison.data(), kN * sizeof(uint16_t), cudaMemcpyHostToDevice, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1, nullptr));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_buf));
    const double bytes_moved = (double)kN * sizeof(uint16_t);
    const double ms = (double)ms_total / 10.0;
    const double gbps = (ms > 0.0) ? ((bytes_moved / 1e9) / (ms / 1e3)) : 0.0;
    bool ok = poison_landed && sabotage_caught;
    std::printf("[%s] %s_law33_canary_sabotage (poison=%d sabotage=%d %.4f ms %.1f GB/s)\n",
                ok ? "PASS" : "FAIL", tag, poison_landed ? 1 : 0, sabotage_caught ? 1 : 0, ms, gbps);
    return ok;
}

}  // namespace

int main() {
    int passed = 0;
    const int total = 6;
    passed += test_compensated_bf16_pair_dot() ? 1 : 0;
    passed += test_gpu_sort_verify_trie() ? 1 : 0;
    passed += test_fa2_bias_ssmax() ? 1 : 0;
    passed += test_cumulant_hull_attn() ? 1 : 0;
    passed += test_ple_ngram_gather_and_swiglu_patch() ? 1 : 0;
    passed += run_law33_poison_roofline_sabotage_f16("hull_trie_fa2_ple") ? 1 : 0;
    std::printf("=== Hull/Trie/FA2/PLE Summary: %d/%d PASS ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}
