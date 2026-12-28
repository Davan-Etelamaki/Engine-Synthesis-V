// Scope: Standalone CUDA proof for closed-form bounded-mixture logit bias kernel.
// Targets: es_draft_bounded_mixture_bias_f32.
// Invariants: mixture probability parity <= 1e-5, max log-ratio <= -log(1-alpha)+1e-5,
//   alpha>0.5 argmax dominance, extreme d regimes, vocab=152064, 256B OOB canaries,
//   NaN poison, bitmask/stop skip, and overflow/resurrection sabotage checks.

#include "es_kernels/draft.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(_e));                               \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

constexpr size_t kCanaryBytes = 256;
constexpr uint8_t kCanaryVal = 0xA7u;

static uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static bool vec_bits_eq(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) return false;
    }
    return true;
}

static std::vector<double> ref_softmax(
    const std::vector<float>& z,
    const std::vector<uint32_t>& bm)
{
    double m = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < z.size(); ++i) {
        if (!bm.empty() && ((bm[i >> 5] >> (i & 31)) & 1u) == 0u) continue;
        if (std::isfinite(z[i]) && static_cast<double>(z[i]) > m) m = static_cast<double>(z[i]);
    }
    double sum_e = 0.0;
    std::vector<double> p(z.size(), 0.0);
    for (size_t i = 0; i < z.size(); ++i) {
        if (!bm.empty() && ((bm[i >> 5] >> (i & 31)) & 1u) == 0u) continue;
        if (std::isfinite(z[i])) {
            double e = std::exp(static_cast<double>(z[i]) - m);
            p[i] = e;
            sum_e += e;
        }
    }
    for (double& v : p) v /= sum_e;
    return p;
}

static void run_case_with_canaries(
    const std::vector<float>& base,
    int32_t cand_id,
    float alpha,
    const std::vector<uint32_t>& bm,
    const std::vector<int32_t>& stops,
    std::vector<float>& out_logits,
    int32_t& out_skipped,
    float out_stats[5])
{
    const size_t nbytes = base.size() * sizeof(float);
    uint8_t* d_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, kCanaryBytes + nbytes + kCanaryBytes));
    CUDA_CHECK(cudaMemset(d_raw, kCanaryVal, kCanaryBytes + nbytes + kCanaryBytes));
    float* d_logits = reinterpret_cast<float*>(d_raw + kCanaryBytes);
    CUDA_CHECK(cudaMemcpy(d_logits, base.data(), nbytes, cudaMemcpyHostToDevice));

    uint32_t* d_bm = nullptr;
    if (!bm.empty()) {
        CUDA_CHECK(cudaMalloc(&d_bm, bm.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_bm, bm.data(), bm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    int32_t* d_stops = nullptr;
    if (!stops.empty()) {
        CUDA_CHECK(cudaMalloc(&d_stops, stops.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_stops, stops.data(), stops.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    int32_t* d_skip = nullptr;
    float* d_stats = nullptr;
    CUDA_CHECK(cudaMalloc(&d_skip, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_stats, 5 * sizeof(float)));
    // Poison output buffers with NaN/sentinel before launch to prove kernel writes land.
    const int32_t skip_poison = -999;
    float stats_poison[5];
    for (int i = 0; i < 5; ++i) stats_poison[i] = std::numeric_limits<float>::quiet_NaN();
    CUDA_CHECK(cudaMemcpy(d_skip, &skip_poison, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_stats, stats_poison, sizeof(stats_poison), cudaMemcpyHostToDevice));

    es_status_t st = es_draft_bounded_mixture_bias_f32(
        d_logits, d_bm, d_stops, static_cast<int32_t>(stops.size()),
        static_cast<int32_t>(base.size()), cand_id, alpha, d_skip, d_stats, nullptr);
    REQUIRE(st == ES_OK, "es_draft_bounded_mixture_bias_f32 returned non-OK");
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> head(kCanaryBytes), tail(kCanaryBytes);
    out_logits.resize(base.size());
    CUDA_CHECK(cudaMemcpy(head.data(), d_raw, kCanaryBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_logits.data(), d_logits, nbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tail.data(), d_raw + kCanaryBytes + nbytes, kCanaryBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&out_skipped, d_skip, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_stats, d_stats, 5 * sizeof(float), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < kCanaryBytes; ++i) {
        REQUIRE(head[i] == kCanaryVal && tail[i] == kCanaryVal, "256B OOB canary corrupted");
    }
    REQUIRE(out_skipped == 0 || out_skipped == 1, "skip flag sentinel not overwritten");
    for (int i = 0; i < 5; ++i) {
        REQUIRE(!std::isnan(out_stats[i]), "NaN poison survived in out_stats");
    }

    CUDA_CHECK(cudaFree(d_stats));
    CUDA_CHECK(cudaFree(d_skip));
    if (d_stops) CUDA_CHECK(cudaFree(d_stops));
    if (d_bm) CUDA_CHECK(cudaFree(d_bm));
    CUDA_CHECK(cudaFree(d_raw));
}

static void check_applied(
    const std::vector<float>& base,
    int32_t cand_id,
    float alpha,
    const std::vector<uint32_t>& bm,
    const std::vector<int32_t>& stops)
{
    std::vector<float> got;
    int32_t skipped = -1;
    float stats[5] = {};
    run_case_with_canaries(base, cand_id, alpha, bm, stops, got, skipped, stats);
    REQUIRE(skipped == 0, "expected bias to be applied");
    for (size_t i = 0; i < base.size(); ++i) {
        if (static_cast<int32_t>(i) != cand_id) {
            REQUIRE(f32_bits(got[i]) == f32_bits(base[i]), "non-candidate logit modified");
        }
    }
    auto p0 = ref_softmax(base, bm);
    auto pa = ref_softmax(got, bm);
    double max_p_err = 0.0;
    double max_log_ratio = -std::numeric_limits<double>::infinity();
    int32_t argmax_i = 0;
    double argmax_v = -1.0;
    for (size_t i = 0; i < base.size(); ++i) {
        if (pa[i] > argmax_v) {
            argmax_v = pa[i];
            argmax_i = static_cast<int32_t>(i);
        }
        double target = (1.0 - static_cast<double>(alpha)) * p0[i] +
                        ((static_cast<int32_t>(i) == cand_id) ? static_cast<double>(alpha) : 0.0);
        max_p_err = std::fmax(max_p_err, std::fabs(pa[i] - target));
        if (p0[i] > 1e-18 && pa[i] > 1e-18) {
            max_log_ratio = std::fmax(max_log_ratio, -std::log(pa[i]) + std::log(p0[i]));
        }
    }
    REQUIRE(max_p_err <= 1e-5, "mixture probability parity > 1e-5");
    REQUIRE(max_log_ratio <= -std::log(1.0 - static_cast<double>(alpha)) + 1e-5,
            "max log-ratio exceeded -log(1-alpha) + 1e-5");
    if (alpha > 0.5f) {
        REQUIRE(argmax_i == cand_id, "alpha > 0.5 failed argmax dominance");
    }

    double ref_ent = 0.0;
    float ref_t1 = -std::numeric_limits<float>::infinity();
    float ref_t2 = -std::numeric_limits<float>::infinity();
    double ref_pstop = 0.0;
    for (size_t i = 0; i < base.size(); ++i) {
        if (!bm.empty() && ((bm[i >> 5] >> (i & 31)) & 1u) == 0u) continue;
        if (!std::isfinite(base[i])) continue;
        if (p0[i] > 0.0) ref_ent += -p0[i] * std::log(p0[i]);
        if (base[i] > ref_t1) {
            ref_t2 = ref_t1;
            ref_t1 = base[i];
        } else if (base[i] > ref_t2) {
            ref_t2 = base[i];
        }
        for (int32_t s : stops) {
            if (static_cast<int32_t>(i) == s) {
                ref_pstop += p0[i];
                break;
            }
        }
    }
    REQUIRE(std::fabs(static_cast<double>(stats[0]) - ref_ent) <= 1e-4, "entropy_h mismatch");
    REQUIRE(stats[1] == ref_t1 && stats[2] == ref_t2, "top1/top2 mismatch");
    REQUIRE(std::fabs(static_cast<double>(stats[3]) - ref_pstop) <= 1e-4, "p_stop mismatch");
}

}  // namespace

int main() {
    float dummy = 0.0f;
    REQUIRE(es_draft_bounded_mixture_bias_f32(nullptr, nullptr, nullptr, 0, 8, 0, 0.5f, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "null logits");
    REQUIRE(es_draft_bounded_mixture_bias_f32(&dummy, nullptr, nullptr, 0, 0, 0, 0.5f, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "vocab<=0");
    REQUIRE(es_draft_bounded_mixture_bias_f32(&dummy, nullptr, nullptr, 0, 8, -1, 0.5f, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "cand<0");
    REQUIRE(es_draft_bounded_mixture_bias_f32(&dummy, nullptr, nullptr, 0, 8, 8, 0.5f, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "cand>=vocab");
    REQUIRE(es_draft_bounded_mixture_bias_f32(&dummy, nullptr, nullptr, 0, 8, 0, 0.0f, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "alpha=0");
    REQUIRE(es_draft_bounded_mixture_bias_f32(&dummy, nullptr, nullptr, 0, 8, 0, 1.0f, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "alpha=1");
    REQUIRE(es_draft_bounded_mixture_bias_f32(&dummy, nullptr, nullptr, 0, 8, 0, std::numeric_limits<float>::quiet_NaN(), nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "alpha=NaN");
    REQUIRE(es_draft_bounded_mixture_bias_f32(&dummy, nullptr, nullptr, 1, 8, 0, 0.5f, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG, "null stops");

    // Alpha grid across post-temperature logits.
    std::vector<float> post = {-2.0f / 0.7f, 0.5f / 0.7f, 3.25f / 0.7f, 1.75f / 0.7f, -0.4f / 0.7f, 2.1f / 0.7f, -3.5f / 0.7f, 0.0f};
    std::vector<int32_t> stops = {2, 7};
    for (float a : {0.01f, 0.51f, 0.60f, 0.75f, 0.99f}) {
        check_applied(post, 4, a, {}, stops);
    }

    // Extreme d regimes: d in {-80, -40, -1, 0, 1, 40, 80}.
    for (double d : {-80.0, -40.0, -1.0, 0.0, 1.0, 40.0, 80.0}) {
        std::vector<float> z = {0.0f, static_cast<float>(-d)};
        std::vector<float> got;
        int32_t skipped = -1;
        float stats[5] = {};
        run_case_with_canaries(z, 1, 0.5f, {}, {}, got, skipped, stats);
        REQUIRE(skipped == 0 && std::isfinite(got[1]) && std::isfinite(stats[4]), "extreme d failed");
    }

    // Sabotage (a): raw log(1 + exp(d)) overflows to Inf at d=100 (f32) and d=800 (f64).
    REQUIRE(std::isinf(std::log(1.0f + std::exp(100.0f))), "expected naive f32 softplus overflow at d=100");
    REQUIRE(std::isinf(std::log(1.0 + std::exp(800.0))), "expected naive f64 softplus overflow at d=800");

    // Skip masked, stop, -inf, NaN bit-identically + sabotage (b) check.
    std::vector<float> edge = {1.0f, 2.5f, -1.0f, 0.25f, -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    std::vector<uint32_t> bm = {0b00111101u};  // token 1 masked
    for (auto tc : std::vector<std::pair<int32_t, std::vector<int32_t>>>{
             {1, {}}, {2, {2}}, {4, {}}, {5, {}}}) {
        std::vector<float> got;
        int32_t skipped = -1;
        float stats[5] = {};
        run_case_with_canaries(edge, tc.first, 0.75f, bm, tc.second, got, skipped, stats);
        REQUIRE(skipped == 1 && vec_bits_eq(got, edge), "expected bit-identical skip");
    }
    // Sabotage (b): without bitmask, masked token 1 is mutated (resurrected).
    std::vector<float> sab_got;
    int32_t sab_skip = -1;
    float sab_stats[5] = {};
    run_case_with_canaries(edge, 1, 0.75f, {}, {}, sab_got, sab_skip, sab_stats);
    REQUIRE(sab_skip == 0 && !vec_bits_eq(sab_got, edge), "sabotage resurrection must be detected");

    // Realistic vocab = 152064 with bitmask + stop tokens + >64 stops path.
    const int32_t vocab = 152064;
    std::vector<float> big(vocab);
    for (int32_t i = 0; i < vocab; ++i) {
        big[i] = static_cast<float>(((i * 37) % 101) - 50) * 0.15f;
    }
    big[1234] = 9.5f;
    big[5678] = 8.25f;
    std::vector<uint32_t> big_bm((vocab + 31) / 32, 0xFFFFFFFFu);
    big_bm[42 >> 5] &= ~(1u << (42 & 31));
    std::vector<int32_t> big_stops = {151643, 151645};
    check_applied(big, 90000, 0.60f, big_bm, big_stops);

    std::vector<int32_t> many_stops;
    for (int32_t i = 0; i < 80; ++i) many_stops.push_back(150000 + i);
    check_applied(big, 90000, 0.60f, big_bm, many_stops);
    std::vector<float> ms_got;
    int32_t ms_skip = -1;
    float ms_stats[5] = {};
    run_case_with_canaries(big, 150075, 0.60f, big_bm, many_stops, ms_got, ms_skip, ms_stats);
    REQUIRE(ms_skip == 1 && vec_bits_eq(ms_got, big), ">64 stop token skip failed");

    std::printf("PASS test_bounded_mixture_bias: all alpha/extreme-d/vocab=152064/canary/poison/sabotage checks passed\n");
    return 0;
}
