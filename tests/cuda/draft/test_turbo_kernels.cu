// Scope: Speculative drafting/verification, LM-head screen top-k, Loop-CD, LoRA, and batch DMA.
// Targets: es_lm_head_screen_topk_batch_f16, es_spec_leviathan_{verify_f16,accept_f32},
//   es_loopcd_extrapolate_f16, es_lora_apply_f16, es_memcpy_batch_async, es_gemv_exl3_had_f16_scratch.
// Invariants: max_abs/max_err/rel_l2 vs CPU ref, 36-slice DMA integrity, boundary/sabotage checks.
#include "es_kernels/common.h"
#include "es_kernels/gemv.h"
#include "es_kernels/ops.h"
#include "test_common.cuh"
#include <algorithm>
#include <numeric>
#include <utility>

extern "C" {
int es_lm_head_screen_topk_batch_f16(
    int* out_ids, float* out_logits,
    const void* x_f16, const void* w_f16,
    int rows, int vocab, int hidden, int top_k, es_stream_t stream);

int es_spec_leviathan_verify_f16(
    int* out_accepted_count, int* out_bonus_token,
    const void* target_logits_f16, const int* draft_tokens, const float* draft_probs,
    int draft_len, int vocab, float temperature, float top_p, int top_k,
    unsigned long long seed, es_stream_t stream);

int es_spec_leviathan_accept_f32(
    int* out_accepted_count, float* logits_f32, const int* draft_tokens,
    int draft_len, int vocab, float temperature, unsigned long long seed, es_stream_t stream);

int es_loopcd_extrapolate_f16(
    void* dst_f16, const void* h_cur_f16, const void* h_ref_f16,
    int n_rows, int dim, float omega, int preserve_rms, es_stream_t stream);

int es_lora_apply_f16(
    void* y_f16, const void* x_f16, const void* lora_a_f16, const void* lora_b_f16,
    int rows, int in_dim, int out_dim, int rank, float scale, es_stream_t stream);

int es_memcpy_batch_async(
    void** dsts, const void** srcs, const uint64_t* sizes,
    int count, int kind, es_stream_t stream);
}

namespace {

inline float host_splitmix64_u01(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

inline float host_leviathan_u01(uint64_t seed, uint64_t counter) {
    return host_splitmix64_u01(seed ^ ((counter + 1ULL) * 0x9E3779B97F4A7C15ULL));
}

void test_lm_head_screen_topk_batch(int rows, int vocab, int hidden, int top_k,
                                    const char* name, int& fail_count) {
    Xorshift32 rng(0x1001u + (uint32_t)(rows * 31 + top_k));
    std::vector<half> h_x((size_t)rows * hidden);
    std::vector<half> h_w((size_t)vocab * hidden);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_w, rng, -0.4f, 0.4f);

    // FP64 reference
    std::vector<int> ref_ids((size_t)rows * top_k);
    std::vector<float> ref_logits((size_t)rows * top_k);
    for (int r = 0; r < rows; ++r) {
        std::vector<std::pair<double, int>> scores(vocab);
        for (int v = 0; v < vocab; ++v) {
            double acc = 0.0;
            for (int h = 0; h < hidden; ++h) {
                acc += (double)f16_to_f32(h_x[(size_t)r * hidden + h]) *
                       (double)f16_to_f32(h_w[(size_t)v * hidden + h]);
            }
            scores[v] = {acc, v};
        }
        std::partial_sort(
            scores.begin(), scores.begin() + top_k, scores.end(),
            [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
        for (int k = 0; k < top_k; ++k) {
            ref_logits[(size_t)r * top_k + k] = (float)scores[k].first;
            ref_ids[(size_t)r * top_k + k] = scores[k].second;
        }
    }

    half *d_x = nullptr, *d_w = nullptr;
    int* d_ids = nullptr;
    float* d_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)rows * top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)rows * top_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    int st = es_lm_head_screen_topk_batch_f16(
        d_ids, d_logits, d_x, d_w, rows, vocab, hidden, top_k, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> got_ids((size_t)rows * top_k);
    std::vector<float> got_logits((size_t)rows * top_k);
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int id_mismatches = 0;
    float max_err = 0.0f;
    for (size_t i = 0; i < got_ids.size(); ++i) {
        if (got_ids[i] != ref_ids[i]) ++id_mismatches;
        float d = std::fabs(got_logits[i] - ref_logits[i]);
        if (d > max_err) max_err = d;
    }

    ErrStats e = compute_err_f32(got_logits.data(), ref_logits.data(), got_logits.size());
    bool pass = (st == 0) && (id_mismatches == 0) && (max_err < 1e-3f);
    report_case(name, pass, max_err, e.rel_l2, 0.0f, 0.0, 0.0, fail_count);
    if (!pass) {
        std::fprintf(stderr, "  DETAIL %s: st=%d id_mismatches=%d max_err=%g\n",
                     name, st, id_mismatches, max_err);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_logits));
}

void test_leviathan_verify(int& fail_count) {
    const int vocab = 1024;
    const int draft_len = 4;
    Xorshift32 rng(0x2002u);

    std::vector<half> h_logits((size_t)(draft_len + 1) * vocab);
    fill_rand_f16(h_logits, rng, -2.0f, 2.0f);

    // Plant distinct peaks per row so greedy argmax is unambiguous.
    const int peaks[5] = {17, 203, 511, 777, 901};
    for (int r = 0; r <= draft_len; ++r) {
        h_logits[(size_t)r * vocab + peaks[r]] = f32_to_f16(6.0f);
    }

    half* d_logits = nullptr;
    int *d_draft = nullptr, *d_acc = nullptr, *d_bonus = nullptr;
    float* d_probs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_draft, draft_len * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_probs, draft_len * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_bonus, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Case 1: Greedy (temp=0), all accepted
    {
        int h_draft[4] = {peaks[0], peaks[1], peaks[2], peaks[3]};
        CUDA_CHECK(cudaMemcpy(d_draft, h_draft, sizeof(h_draft), cudaMemcpyHostToDevice));
        int st = es_spec_leviathan_verify_f16(
            d_acc, d_bonus, d_logits, d_draft, nullptr,
            draft_len, vocab, 0.0f, 1.0f, 0, 12345ULL, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int got_acc = -1, got_bonus = -1;
        CUDA_CHECK(cudaMemcpy(&got_acc, d_acc, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_bonus, d_bonus, sizeof(int), cudaMemcpyDeviceToHost));
        bool pass = (st == 0) && (got_acc == draft_len) && (got_bonus == peaks[4]);
        report_case("leviathan_greedy_accept_all", pass, pass ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }

    // Case 2: Greedy (temp=0), reject at pos 2
    {
        int h_draft[4] = {peaks[0], peaks[1], 42, peaks[3]};
        CUDA_CHECK(cudaMemcpy(d_draft, h_draft, sizeof(h_draft), cudaMemcpyHostToDevice));
        int st = es_spec_leviathan_verify_f16(
            d_acc, d_bonus, d_logits, d_draft, nullptr,
            draft_len, vocab, 0.0f, 1.0f, 0, 12345ULL, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int got_acc = -1, got_bonus = -1;
        CUDA_CHECK(cudaMemcpy(&got_acc, d_acc, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_bonus, d_bonus, sizeof(int), cudaMemcpyDeviceToHost));
        bool pass = (st == 0) && (got_acc == 2) && (got_bonus == peaks[2]);
        report_case("leviathan_greedy_reject_pos2", pass, pass ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }

    // FP64 softmax helper
    auto row_softmax_f64 = [&](int r, double temp) {
        std::vector<double> p(vocab);
        double mx = -1e300;
        for (int v = 0; v < vocab; ++v) {
            double lv = (double)f16_to_f32(h_logits[(size_t)r * vocab + v]);
            if (lv > mx) mx = lv;
        }
        double sum = 0.0;
        for (int v = 0; v < vocab; ++v) {
            double lv = (double)f16_to_f32(h_logits[(size_t)r * vocab + v]);
            p[v] = std::exp((lv - mx) / temp);
            sum += p[v];
        }
        for (int v = 0; v < vocab; ++v) p[v] /= sum;
        return p;
    };

    // Case 3: Stochastic accept-all (draft_probs <= p_target(d_i))
    {
        const float temp = 0.8f;
        const uint64_t seed = 0xCAFEBABE1234ULL;
        int h_draft[4] = {peaks[0], peaks[1], peaks[2], peaks[3]};
        float h_probs[4] = {1e-4f, 1e-4f, 1e-4f, 1e-4f};
        CUDA_CHECK(cudaMemcpy(d_draft, h_draft, sizeof(h_draft), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_probs, h_probs, sizeof(h_probs), cudaMemcpyHostToDevice));

        int st = es_spec_leviathan_verify_f16(
            d_acc, d_bonus, d_logits, d_draft, d_probs,
            draft_len, vocab, temp, 1.0f, 0, seed, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int got_acc = -1, got_bonus = -1;
        CUDA_CHECK(cudaMemcpy(&got_acc, d_acc, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_bonus, d_bonus, sizeof(int), cudaMemcpyDeviceToHost));

        // FP64 reference bonus sample from row draft_len
        auto p4 = row_softmax_f64(draft_len, (double)temp);
        double u_bonus = (double)host_leviathan_u01(seed, (uint64_t)(draft_len + 1));
        double pref = 0.0;
        int ref_bonus = vocab - 1;
        for (int v = 0; v < vocab; ++v) {
            pref += p4[v];
            if (pref >= u_bonus) {
                ref_bonus = v;
                break;
            }
        }
        bool pass = (st == 0) && (got_acc == draft_len) && (got_bonus == ref_bonus);
        report_case("leviathan_stoch_accept_all", pass, pass ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
        if (!pass) {
            std::fprintf(stderr, "  DETAIL leviathan_stoch_accept_all: acc=%d bonus=%d ref_bonus=%d\n",
                         got_acc, got_bonus, ref_bonus);
        }
    }

    // Case 4: Stochastic reject at pos 1 + exact residual distribution sample
    {
        const float temp = 0.8f;
        const uint64_t seed = 0xDEADBEEF5678ULL;
        const int bad_tok = 33;  // non-peak token at row 1
        int h_draft[4] = {peaks[0], bad_tok, peaks[2], peaks[3]};
        float h_probs[4] = {1e-4f, 0.9999f, 1e-4f, 1e-4f};
        CUDA_CHECK(cudaMemcpy(d_draft, h_draft, sizeof(h_draft), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_probs, h_probs, sizeof(h_probs), cudaMemcpyHostToDevice));

        int st = es_spec_leviathan_verify_f16(
            d_acc, d_bonus, d_logits, d_draft, d_probs,
            draft_len, vocab, temp, 1.0f, 0, seed, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int got_acc = -1, got_bonus = -1;
        CUDA_CHECK(cudaMemcpy(&got_acc, d_acc, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_bonus, d_bonus, sizeof(int), cudaMemcpyDeviceToHost));

        // FP64 reference residual sample on row 1
        auto p1 = row_softmax_f64(1, (double)temp);
        std::vector<double> res(vocab);
        double rsum = 0.0;
        for (int v = 0; v < vocab; ++v) {
            res[v] = std::max(0.0, p1[v] - ((v == bad_tok) ? (double)h_probs[1] : 0.0));
            rsum += res[v];
        }
        double u_bonus = (double)host_leviathan_u01(seed, (uint64_t)(draft_len + 1)) * rsum;
        double pref = 0.0;
        int ref_bonus = vocab - 1;
        for (int v = 0; v < vocab; ++v) {
            if (res[v] > 0.0) {
                pref += res[v];
                if (pref >= u_bonus) {
                    ref_bonus = v;
                    break;
                }
            }
        }
        bool pass = (st == 0) && (got_acc == 1) && (got_bonus != bad_tok) && (got_bonus == ref_bonus);
        report_case("leviathan_stoch_reject_residual", pass, pass ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
        if (!pass) {
            std::fprintf(stderr, "  DETAIL leviathan_stoch_reject_residual: acc=%d bonus=%d ref_bonus=%d\n",
                         got_acc, got_bonus, ref_bonus);
        }
    }

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_draft));
    CUDA_CHECK(cudaFree(d_probs));
    CUDA_CHECK(cudaFree(d_acc));
    CUDA_CHECK(cudaFree(d_bonus));
}

void test_loopcd_extrapolate(int& fail_count) {
    const int n_rows = 8;
    const int dim = 1024;
    Xorshift32 rng(0x3003u);
    std::vector<half> h_cur((size_t)n_rows * dim);
    std::vector<half> h_ref((size_t)n_rows * dim);
    fill_rand_f16(h_cur, rng, -1.0f, 1.0f);
    fill_rand_f16(h_ref, rng, -1.0f, 1.0f);

    half *d_cur = nullptr, *d_ref = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cur, h_cur.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref, h_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dst, h_cur.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref, h_ref.data(), h_ref.size() * sizeof(half), cudaMemcpyHostToDevice));

    std::vector<half> got(h_cur.size());

    // Case 1: omega=0.0f exact bitwise identity
    {
        int st = es_loopcd_extrapolate_f16(d_dst, d_cur, d_ref, n_rows, dim, 0.0f, 1, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        bool exact = (std::memcmp(got.data(), h_cur.data(), got.size() * sizeof(half)) == 0);
        bool pass = (st == 0) && exact;
        report_case("loopcd_omega0_exact_identity", pass, pass ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }

    // Case 2: omega=0.2f without preserve_rms
    {
        const float omega = 0.2f;
        std::vector<float> ref(h_cur.size());
        for (size_t i = 0; i < h_cur.size(); ++i) {
            double c = (double)f16_to_f32(h_cur[i]);
            double r = (double)f16_to_f32(h_ref[i]);
            ref[i] = (float)(c + (double)omega * (c - r));
        }
        int st = es_loopcd_extrapolate_f16(d_dst, d_cur, d_ref, n_rows, dim, omega, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(got.data(), ref.data(), ref.size());
        bool pass = (st == 0) && (e.max_abs < 2e-3f) && (e.rel_l2 < 1e-3f);
        report_case("loopcd_omega02_no_rms", pass, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fail_count);
    }

    // Case 3: omega=0.2f with preserve_rms=1
    {
        const float omega = 0.2f;
        std::vector<float> ref(h_cur.size());
        std::vector<double> cur_rms(n_rows, 0.0);
        for (int r = 0; r < n_rows; ++r) {
            double sc2 = 0.0, se2 = 0.0;
            for (int j = 0; j < dim; ++j) {
                double c = (double)f16_to_f32(h_cur[(size_t)r * dim + j]);
                double rf = (double)f16_to_f32(h_ref[(size_t)r * dim + j]);
                double ex = c + (double)omega * (c - rf);
                sc2 += c * c;
                se2 += ex * ex;
            }
            cur_rms[r] = std::sqrt(sc2 / (double)dim);
            double scale = (se2 > 1e-24) ? std::sqrt(sc2 / se2) : 1.0;
            for (int j = 0; j < dim; ++j) {
                double c = (double)f16_to_f32(h_cur[(size_t)r * dim + j]);
                double rf = (double)f16_to_f32(h_ref[(size_t)r * dim + j]);
                double ex = c + (double)omega * (c - rf);
                ref[(size_t)r * dim + j] = (float)(ex * scale);
            }
        }
        int st = es_loopcd_extrapolate_f16(d_dst, d_cur, d_ref, n_rows, dim, omega, 1, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(got.data(), ref.data(), ref.size());
        float max_rms_diff = 0.0f;
        for (int r = 0; r < n_rows; ++r) {
            double s2 = 0.0;
            for (int j = 0; j < dim; ++j) {
                double g = (double)f16_to_f32(got[(size_t)r * dim + j]);
                s2 += g * g;
            }
            double got_rms = std::sqrt(s2 / (double)dim);
            float diff = (float)std::fabs(got_rms - cur_rms[r]);
            if (diff > max_rms_diff) max_rms_diff = diff;
        }
        bool pass = (st == 0) && (e.max_abs < 2e-3f) && (e.rel_l2 < 1e-3f) && (max_rms_diff < 1e-3f);
        report_case("loopcd_omega02_preserve_rms", pass, std::max(e.max_abs, max_rms_diff), e.rel_l2, 0.0f, 0.0, 0.0, fail_count);
    }

    CUDA_CHECK(cudaFree(d_cur));
    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_dst));
}

void test_lora_apply(int rows, int in_dim, int out_dim, int rank, float scale,
                     const char* name, int& fail_count) {
    Xorshift32 rng(0x4004u + (uint32_t)rank);
    std::vector<half> h_y((size_t)rows * out_dim);
    std::vector<half> h_x((size_t)rows * in_dim);
    std::vector<half> h_a((size_t)rank * in_dim);
    std::vector<half> h_b((size_t)out_dim * rank);
    fill_rand_f16(h_y, rng, -0.5f, 0.5f);
    fill_rand_f16(h_x, rng, -0.3f, 0.3f);
    fill_rand_f16(h_a, rng, -0.3f, 0.3f);
    fill_rand_f16(h_b, rng, -0.3f, 0.3f);

    // FP64 reference
    std::vector<float> ref_y((size_t)rows * out_dim);
    for (int r = 0; r < rows; ++r) {
        std::vector<double> mid(rank, 0.0);
        for (int k = 0; k < rank; ++k) {
            double acc = 0.0;
            for (int i = 0; i < in_dim; ++i) {
                acc += (double)f16_to_f32(h_x[(size_t)r * in_dim + i]) *
                       (double)f16_to_f32(h_a[(size_t)k * in_dim + i]);
            }
            mid[k] = acc * (double)scale;
        }
        for (int o = 0; o < out_dim; ++o) {
            double acc = (double)f16_to_f32(h_y[(size_t)r * out_dim + o]);
            for (int k = 0; k < rank; ++k) {
                acc += mid[k] * (double)f16_to_f32(h_b[(size_t)o * rank + k]);
            }
            ref_y[(size_t)r * out_dim + o] = (float)acc;
        }
    }

    half *d_y = nullptr, *d_x = nullptr, *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y, h_y.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));

    int st = es_lora_apply_f16(d_y, d_x, d_a, d_b, rows, in_dim, out_dim, rank, scale, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_y(h_y.size());
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(got_y.data(), ref_y.data(), ref_y.size());
    bool pass = (st == 0) && (e.max_abs < 5e-3f) && (e.rel_l2 < 2e-3f);
    report_case(name, pass, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
}

void test_batch_dma_36_slices(int& fail_count) {
    const int N = 36;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::vector<uint64_t> sizes(N);
    std::vector<uint8_t*> h_src(N, nullptr);
    std::vector<uint8_t*> h_dst(N, nullptr);
    std::vector<uint8_t*> d_buf(N, nullptr);

    Xorshift32 rng(0x5005u);
    for (int i = 0; i < N; ++i) {
        sizes[i] = (unsigned long long)(256 + (i * 197));
        CUDA_CHECK(cudaHostAlloc(&h_src[i], (size_t)sizes[i], cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_dst[i], (size_t)sizes[i], cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&d_buf[i], (size_t)sizes[i]));
        for (size_t b = 0; b < (size_t)sizes[i]; ++b) {
            h_src[i][b] = (uint8_t)(rng.next_u32() & 0xFFu);
            h_dst[i][b] = 0u;
        }
    }

    std::vector<void*> dsts_h2d(N);
    std::vector<const void*> srcs_h2d(N);
    std::vector<void*> dsts_d2h(N);
    std::vector<const void*> srcs_d2h(N);
    for (int i = 0; i < N; ++i) {
        dsts_h2d[i] = d_buf[i];
        srcs_h2d[i] = h_src[i];
        dsts_d2h[i] = h_dst[i];
        srcs_d2h[i] = d_buf[i];
    }

    int st_h2d = es_memcpy_batch_async(dsts_h2d.data(), srcs_h2d.data(), sizes.data(), N, 1, reinterpret_cast<es_stream_t>(stream));
    int st_d2h = es_memcpy_batch_async(dsts_d2h.data(), srcs_d2h.data(), sizes.data(), N, 2, reinterpret_cast<es_stream_t>(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int bad_slices = 0;
    for (int i = 0; i < N; ++i) {
        if (std::memcmp(h_src[i], h_dst[i], (size_t)sizes[i]) != 0) {
            ++bad_slices;
        }
    }
    bool pass = (st_h2d == 0) && (st_d2h == 0) && (bad_slices == 0);
    report_case("batch_dma_36_h2d_d2h_roundtrip", pass, (float)bad_slices, 0.0f, 0.0f, 0.0, 0.0, fail_count);

    for (int i = 0; i < N; ++i) {
        CUDA_CHECK(cudaFree(d_buf[i]));
        CUDA_CHECK(cudaFreeHost(h_src[i]));
        CUDA_CHECK(cudaFreeHost(h_dst[i]));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_leviathan_accept_f32(int& fail_count) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Proof 1: Peaked distribution accepts all 4 drafts
    {
        const int draft_len = 4;
        const int vocab = 4096;
        std::vector<float> h_logits((draft_len + 1) * vocab, -20.0f);
        std::vector<int> h_draft = {17, 1023, 2048, 3999};
        for (int i = 0; i < draft_len; ++i) {
            h_logits[i * vocab + h_draft[i]] = 12.0f;
        }
        float* d_logits = nullptr;
        int *d_draft = nullptr, *d_acc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_draft, h_draft.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_draft, h_draft.data(), h_draft.size() * sizeof(int), cudaMemcpyHostToDevice));
        int rc = es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, draft_len, vocab, 0.7f, 12345ULL, reinterpret_cast<es_stream_t>(stream));
        int h_acc = -1;
        CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bool ok = (rc == 0) && (h_acc == draft_len);
        report_case("leviathan_accept_f32_peaked_all", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_draft));
        CUDA_CHECK(cudaFree(d_acc));
    }

    // Proof 2: Rejection at pos 1 masks logits[1, d_1] == -INF and preserves others
    {
        const int draft_len = 3;
        const int vocab = 2048;
        std::vector<float> h_logits((draft_len + 1) * vocab, -20.0f);
        std::vector<int> h_draft = {5, 10, 15};
        h_logits[0 * vocab + 5] = 12.0f;   // pos 0: p(5) ~ 1.0 -> accept
        h_logits[1 * vocab + 10] = -20.0f; // pos 1: p(10) ~ 0.0 -> reject & mask
        h_logits[1 * vocab + 99] = 12.0f;
        float* d_logits = nullptr;
        int *d_draft = nullptr, *d_acc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_draft, h_draft.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_draft, h_draft.data(), h_draft.size() * sizeof(int), cudaMemcpyHostToDevice));
        int rc = es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, draft_len, vocab, 0.8f, 999ULL, reinterpret_cast<es_stream_t>(stream));
        int h_acc = -1;
        std::vector<float> h_after(vocab);
        CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_after.data(), d_logits + vocab, vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bool ok = (rc == 0) && (h_acc == 1) && std::isinf(h_after[10]) && (h_after[10] < 0.0f) && (h_after[99] == 12.0f);
        report_case("leviathan_accept_f32_reject_mask", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_draft));
        CUDA_CHECK(cudaFree(d_acc));
    }

    // Proof 3: 4,000-trial Monte Carlo proving zero distributional bias for Dirac drafter
    {
        const int vocab = 64;
        const float temp = 0.8f;
        const double l_vals[4] = {1.2, 0.7, 0.2, -0.3};
        double p_exact[4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) {
            p_exact[k] = std::exp(l_vals[k] / (double)temp);
            z += p_exact[k];
        }
        for (int k = 0; k < 4; ++k) p_exact[k] /= z;

        std::vector<float> h_logits(2 * vocab, -INFINITY);
        for (int k = 0; k < 4; ++k) h_logits[k] = (float)l_vals[k];
        int h_draft = 1; // Draft token 1 (non-mode)
        float* d_logits = nullptr;
        int *d_draft = nullptr, *d_acc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_draft, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_draft, &h_draft, sizeof(int), cudaMemcpyHostToDevice));

        const int trials = 4000;
        int counts[4] = {0, 0, 0, 0};
        std::vector<float> h_row(4);
        for (int t = 0; t < trials; ++t) {
            CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            int rc = es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, 1, vocab, temp, (unsigned long long)(t + 1) * 0x9E3779B97F4A7C15ULL, reinterpret_cast<es_stream_t>(stream));
            int h_acc = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_row.data(), d_logits, 4 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (rc != 0) { ++fail_count; break; }
            if (h_acc == 1) {
                counts[h_draft]++;
            } else {
                // Sample from residual logits h_row (where h_row[h_draft] == -INF)
                double r_sum = 0.0;
                double r_w[4] = {0, 0, 0, 0};
                for (int k = 0; k < 4; ++k) {
                    if (std::isfinite(h_row[k])) {
                        r_w[k] = std::exp((double)h_row[k] / (double)temp);
                        r_sum += r_w[k];
                    }
                }
                double u = (double)host_splitmix64_u01((uint64_t)(t + 1) * 0xBF58476D1CE4E5B9ULL) * r_sum;
                double acc_w = 0.0;
                int picked = 0;
                for (int k = 0; k < 4; ++k) {
                    acc_w += r_w[k];
                    if (acc_w >= u) { picked = k; break; }
                }
                counts[picked]++;
            }
        }
        double max_diff = 0.0;
        for (int k = 0; k < 4; ++k) {
            double emp = (double)counts[k] / (double)trials;
            double d = std::fabs(emp - p_exact[k]);
            if (d > max_diff) max_diff = d;
        }
        bool ok = max_diff < 0.025;
        report_case("leviathan_accept_f32_unbiased_mc4000", ok, (float)max_diff, 0.0f, 0.0f, 0.0, 0.0, fail_count);
        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_draft));
        CUDA_CHECK(cudaFree(d_acc));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void test_gemv_exl3_had_f16_scratch(int& fail_count) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const int rows = 32;
    const int k_dim = 128;
    const int n_dim = 128;
    const int bpw = 5;
    const int cb = 2;
    const size_t trellis_u32 = (size_t)(k_dim / 16) * (size_t)(n_dim / 16) * (size_t)(8 * bpw);

    std::vector<half> h_x((size_t)rows * k_dim);
    std::vector<half> h_suh(k_dim);
    std::vector<half> h_svh(n_dim);
    std::vector<uint32_t> h_trellis(trellis_u32);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = __float2half((float)((int)(i % 19) - 9) * 0.05f);
    }
    for (int i = 0; i < k_dim; ++i) {
        h_suh[i] = __float2half((i & 1) ? 1.0f : -1.0f);
    }
    for (int i = 0; i < n_dim; ++i) {
        h_svh[i] = __float2half((i % 3 == 0) ? -1.0f : 1.0f);
    }
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < h_trellis.size(); ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        h_trellis[i] = (uint32_t)(rng >> 32);
    }

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr;
    half *d_w_recon = nullptr, *d_y_ref = nullptr, *d_y_priv = nullptr;
    uint32_t* d_trellis = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w_recon, (size_t)k_dim * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y_priv, (size_t)rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    int rc1 = es_gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y_ref, rows, k_dim, n_dim, bpw, cb, reinterpret_cast<es_stream_t>(stream));
    int rc2 = es_gemv_exl3_had_f16_scratch(d_x, d_trellis, d_suh, d_svh, d_work, d_w_recon, d_y_priv, rows, k_dim, n_dim, bpw, cb, reinterpret_cast<es_stream_t>(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<half> h_ref((size_t)rows * n_dim);
    std::vector<half> h_priv((size_t)rows * n_dim);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_priv.data(), d_y_priv, h_priv.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    double l2_err = 0.0;
    double l2_ref = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        double a = (double)__half2float(h_ref[i]);
        double b = (double)__half2float(h_priv[i]);
        double d = std::fabs(a - b);
        if (d > max_err) max_err = d;
        l2_err += d * d;
        l2_ref += a * a;
    }
    double rel_l2 = (l2_ref > 0.0) ? std::sqrt(l2_err / l2_ref) : 0.0;
    bool ok = (rc1 == 0) && (rc2 == 0) && (rel_l2 < 0.05);
    report_case("gemv_exl3_had_f16_scratch_r32_b5_cb2", ok, (float)max_err, (float)rel_l2, 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_w_recon));
    CUDA_CHECK(cudaFree(d_y_ref));
    CUDA_CHECK(cudaFree(d_y_priv));
    CUDA_CHECK(cudaFree(d_trellis));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ============================================================================
// Boundary & Sabotage Proofs for Turbo Kernels:
//   - es_loopcd_extrapolate_f16: n_rows=1 odd dim=37 omega=1.5 FP64 parity
//     and omega=0.0 sabotage divergence against the omega=1.5 reference.
//   - es_lora_apply_f16: rows=1 odd dims (19, 17, rank=2), bitwise no-op
//     under scale=0.0, and FP64 parity under scale=1.5.
//   - es_spec_leviathan_accept_f32: greedy (temp=0.0) all-accept (3) vs
//     draft[0] sabotage (0 accepted).
//   - es_memcpy_batch_async: count=0 boundary and 2-buffer D2D (kind=3) exact
//     byte parity (64B and odd 33B).
// ============================================================================
static void test_turbo_boundaries_and_sabotage(int& fail_count) {
    Xorshift32 rng(0xA0090001u);
    auto err_f16_vs_f64 = [](const half* got, const double* ref, size_t n) -> ErrStats {
        double num = 0.0, den = 0.0;
        float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            double g = (double)f16_to_f32(got[i]);
            double d = std::fabs(g - ref[i]);
            if (std::isnan(g) || std::isinf(g)) mx = 1e30f;
            else if ((float)d > mx) mx = (float)d;
            num += d * d;
            den += ref[i] * ref[i];
        }
        ErrStats e;
        e.max_abs = mx;
        e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
        return e;
    };

    // 1. es_loopcd_extrapolate_f16: rows=1 odd dim=37 + omega sabotage
    {
        const int ldim = 37;
        std::vector<half> h_cur(ldim), h_ref(ldim);
        fill_rand_f16(h_cur, rng, -0.5f, 0.5f);
        fill_rand_f16(h_ref, rng, -0.5f, 0.5f);
        half *d_cur, *d_ref, *d_dst;
        CUDA_CHECK(cudaMalloc(&d_cur, ldim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ref, ldim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dst, ldim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_cur, h_cur.data(), ldim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref, h_ref.data(), ldim * sizeof(half), cudaMemcpyHostToDevice));
        bool ok_lc = (es_loopcd_extrapolate_f16(d_dst, d_cur, d_ref, 1, ldim, 1.5f, 0, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_lc(ldim);
        CUDA_CHECK(cudaMemcpy(got_lc.data(), d_dst, ldim * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<double> ref_lc(ldim);
        for (int i = 0; i < ldim; ++i)
            ref_lc[i] = (double)f16_to_f32(h_cur[i]) + 1.5 * ((double)f16_to_f32(h_cur[i]) - (double)f16_to_f32(h_ref[i]));
        ErrStats elc = err_f16_vs_f64(got_lc.data(), ref_lc.data(), ldim);
        ok_lc &= (es_loopcd_extrapolate_f16(d_dst, d_cur, d_ref, 1, ldim, 0.0f, 0, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got_lc.data(), d_dst, ldim * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats elc_sab = err_f16_vs_f64(got_lc.data(), ref_lc.data(), ldim);
        ok_lc &= (elc.rel_l2 < 2e-3f && elc_sab.max_abs > 0.1f);
        report_case("loopcd_extrapolate_r1_oddD37_sab", ok_lc, elc.max_abs, elc.rel_l2, 0.0f, 0.0, 0.0, fail_count);
        cudaFree(d_cur);
        cudaFree(d_ref);
        cudaFree(d_dst);
    }

    // 2. es_lora_apply_f16: rows=1 odd dims + scale=0 no-op + scale=1.5 FP64
    {
        const int in_d = 19, out_d = 17, rank = 2;
        std::vector<half> h_lx(in_d), h_la(rank * in_d), h_lb(out_d * rank), h_ly(out_d);
        fill_rand_f16(h_lx, rng, -0.5f, 0.5f);
        fill_rand_f16(h_la, rng, -0.5f, 0.5f);
        fill_rand_f16(h_lb, rng, -0.5f, 0.5f);
        fill_rand_f16(h_ly, rng, -0.5f, 0.5f);
        half *d_lx, *d_la, *d_lb, *d_ly;
        CUDA_CHECK(cudaMalloc(&d_lx, in_d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_la, h_la.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_lb, h_lb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ly, out_d * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_lx, h_lx.data(), in_d * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_la, h_la.data(), h_la.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lb, h_lb.data(), h_lb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ly, h_ly.data(), out_d * sizeof(half), cudaMemcpyHostToDevice));
        bool ok_lora = (es_lora_apply_f16(d_ly, d_lx, d_la, d_lb, 1, in_d, out_d, rank, 0.0f, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_ly(out_d);
        CUDA_CHECK(cudaMemcpy(got_ly.data(), d_ly, out_d * sizeof(half), cudaMemcpyDeviceToHost));
        ok_lora &= (std::memcmp(got_ly.data(), h_ly.data(), out_d * sizeof(half)) == 0);

        std::vector<double> mid(rank, 0.0), ref_ly(out_d, 0.0);
        for (int r = 0; r < rank; ++r)
            for (int k = 0; k < in_d; ++k) mid[r] += (double)f16_to_f32(h_lx[k]) * (double)f16_to_f32(h_la[r * in_d + k]);
        for (int o = 0; o < out_d; ++o) {
            double acc = (double)f16_to_f32(h_ly[o]);
            for (int r = 0; r < rank; ++r) acc += 1.5 * mid[r] * (double)f16_to_f32(h_lb[o * rank + r]);
            ref_ly[o] = acc;
        }
        ok_lora &= (es_lora_apply_f16(d_ly, d_lx, d_la, d_lb, 1, in_d, out_d, rank, 1.5f, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got_ly.data(), d_ly, out_d * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats elora = err_f16_vs_f64(got_ly.data(), ref_ly.data(), out_d);
        ok_lora &= (elora.rel_l2 < 3e-3f);
        report_case("lora_apply_r1_odd_scale0_noop", ok_lora, elora.max_abs, elora.rel_l2, 0.0f, 0.0, 0.0, fail_count);
        cudaFree(d_lx);
        cudaFree(d_la);
        cudaFree(d_lb);
        cudaFree(d_ly);
    }

    // 3. es_spec_leviathan_accept_f32: greedy temp=0 all-accept vs draft[0] sabotage
    {
        const int dlen = 3, vocab = 16;
        std::vector<float> h_log((dlen + 1) * vocab, -5.0f);
        h_log[0 * vocab + 2] = 10.0f;
        h_log[1 * vocab + 5] = 10.0f;
        h_log[2 * vocab + 9] = 10.0f;
        h_log[3 * vocab + 1] = 10.0f;
        int32_t h_dt[3] = {2, 5, 9};
        float* d_log; int32_t *d_dt, *d_acc;
        CUDA_CHECK(cudaMalloc(&d_log, h_log.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, sizeof(h_dt)));
        CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt, sizeof(h_dt), cudaMemcpyHostToDevice));
        bool ok_lev = (es_spec_leviathan_accept_f32(d_acc, d_log, d_dt, dlen, vocab, 0.0f, 42ULL, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t acc_all = -1, acc_sab = -1;
        CUDA_CHECK(cudaMemcpy(&acc_all, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
        h_dt[0] = 7;
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt, sizeof(h_dt), cudaMemcpyHostToDevice));
        ok_lev &= (es_spec_leviathan_accept_f32(d_acc, d_log, d_dt, dlen, vocab, 0.0f, 42ULL, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&acc_sab, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
        ok_lev &= (acc_all == 3 && acc_sab == 0);
        const double bytes_moved = (double)h_log.size() * sizeof(float) + sizeof(h_dt) + sizeof(int32_t);
        const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, [&]() {
            (void)es_spec_leviathan_accept_f32(d_acc, d_log, d_dt, dlen, vocab, 0.0f, 42ULL, nullptr);
        });
        law33::report_roofline("leviathan_accept_f32_greedy_sab0", ok_lev,
                               (acc_all == 3 && acc_sab == 0) ? 0.0 : 1.0, 0.0, rm, "leviathan_accept", fail_count);
        cudaFree(d_log);
        cudaFree(d_dt);
        cudaFree(d_acc);
    }

    // 4. es_memcpy_batch_async: count=0 boundary + 2-buffer D2D exact parity
    {
        uint8_t *d_s1, *d_s2, *d_d1, *d_d2;
        CUDA_CHECK(cudaMalloc(&d_s1, 64)); CUDA_CHECK(cudaMalloc(&d_s2, 33));
        CUDA_CHECK(cudaMalloc(&d_d1, 64)); CUDA_CHECK(cudaMalloc(&d_d2, 33));
        CUDA_CHECK(cudaMemset(d_s1, 0xAB, 64)); CUDA_CHECK(cudaMemset(d_s2, 0xCD, 33));
        CUDA_CHECK(cudaMemset(d_d1, 0x00, 64)); CUDA_CHECK(cudaMemset(d_d2, 0x00, 33));
        void* dsts[2] = {d_d1, d_d2};
        const void* srcs[2] = {d_s1, d_s2};
        uint64_t sizes[2] = {64, 33};
        bool ok_mb = (es_memcpy_batch_async(dsts, srcs, sizes, 0, 3, nullptr) == 0) &&
                     (es_memcpy_batch_async(dsts, srcs, sizes, 2, 3, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> h1(64), h2(33);
        CUDA_CHECK(cudaMemcpy(h1.data(), d_d1, 64, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h2.data(), d_d2, 33, cudaMemcpyDeviceToHost));
        for (auto b : h1) if (b != 0xAB) ok_mb = false;
        for (auto b : h2) if (b != 0xCD) ok_mb = false;
        report_case("batch_dma_count0_2buf_d2d_parity", ok_mb, ok_mb ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
        cudaFree(d_s1);
        cudaFree(d_s2);
        cudaFree(d_d1);
        cudaFree(d_d2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    (void)parse_test_args(argc, argv);
    int fail_count = 0;

    test_lm_head_screen_topk_batch(4, 2048, 512, 16, "lm_head_topk_batch_r4_k16", fail_count);
    test_lm_head_screen_topk_batch(16, 4096, 256, 64, "lm_head_topk_batch_r16_k64", fail_count);
    test_leviathan_verify(fail_count);
    test_leviathan_accept_f32(fail_count);
    test_gemv_exl3_had_f16_scratch(fail_count);
    test_loopcd_extrapolate(fail_count);
    test_lora_apply(4, 512, 768, 16, 0.25f, "lora_apply_r16", fail_count);
    test_lora_apply(8, 384, 512, 64, 0.125f, "lora_apply_r64", fail_count);
    test_batch_dma_36_slices(fail_count);
    test_turbo_boundaries_and_sabotage(fail_count);

    std::printf("test_turbo_kernels: %d failures\n", fail_count);
    return fail_count == 0 ? 0 : 1;
}
