// Concurrent 2-stream regression proof for es_gemv_exl3_had across rows=2..64 (incl. rows=64 NVFP4 prefill).
// Verifies zero cross-stream scratch/handle corruption on two non-default cudaStreamNonBlocking streams (sA, sB)
// and exact post-64 rows=2..46 clean-state parity vs pre-64 single-stream reference.
// Includes Law 33 NaN poison, 256B OOB canaries, roofline throughput, and sabotage RED self-check.

#include "es_kernels/gemv.h"
#include "exl3_ref.cuh"
#include "test_common.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" int32_t es_get_prefill_nvfp4_enabled(void);

namespace {

static constexpr int32_t kDimK = 256;
static constexpr int32_t kDimN = 256;
static constexpr int32_t kBpw = 4;
static constexpr int32_t kCodebook = 0;
static constexpr int32_t kMinRows = 2;
static constexpr int32_t kCleanMaxRows = 46;
static constexpr int32_t kMaxRows = 64;

struct BitDiff {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    bool has_nan_inf = false;
    bool exact = true;
};

static size_t trellis_words(int32_t k_dim, int32_t n_dim, int32_t bpw) {
    return static_cast<size_t>(k_dim >> 4) * static_cast<size_t>(n_dim >> 4) *
           static_cast<size_t>(8 * bpw);
}

static double exl3_min_bytes(int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bpw) {
    return static_cast<double>(trellis_words(k_dim, n_dim, bpw)) * 4.0 +
           static_cast<double>(rows) * static_cast<double>(k_dim + n_dim) * 2.0 +
           static_cast<double>(k_dim + n_dim) * 2.0;
}

static bool has_nonfinite_f16(const std::vector<half>& v) {
    for (half h : v) {
        if (!std::isfinite(f16_to_f32(h))) {
            return true;
        }
    }
    return false;
}

static BitDiff compare_f16_exact(const std::vector<half>& got, const std::vector<half>& ref) {
    BitDiff d;
    if (got.size() != ref.size()) {
        d.exact = false;
        d.max_abs = 1.0;
        return d;
    }
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint16_t bg = 0;
        uint16_t br = 0;
        std::memcpy(&bg, &got[i], sizeof(bg));
        std::memcpy(&br, &ref[i], sizeof(br));
        const double vg = static_cast<double>(f16_to_f32(got[i]));
        const double vr = static_cast<double>(f16_to_f32(ref[i]));
        if (bg != br) {
            d.exact = false;
            if (!std::isfinite(vg) || !std::isfinite(vr)) {
                d.has_nan_inf = true;
                d.max_abs = 1e30;
            } else {
                const double diff = std::fabs(vg - vr);
                if (diff > d.max_abs) d.max_abs = diff;
                num += diff * diff;
            }
        }
        if (std::isfinite(vr)) den += vr * vr;
    }
    d.rel_l2 = std::sqrt(num / (den + 1e-24));
    return d;
}

static bool run_sabotage_self_check(int& fails) {
    std::vector<half> ref(128);
    for (size_t i = 0; i < ref.size(); ++i) {
        ref[i] = f32_to_f16(static_cast<float>(i % 13) * 0.1f - 0.5f);
    }
    std::vector<half> sab_flip = ref;
    uint16_t bits = 0;
    std::memcpy(&bits, &sab_flip[19], sizeof(bits));
    bits ^= 0x0001u;
    std::memcpy(static_cast<void*>(&sab_flip[19]), &bits, sizeof(bits));

    std::vector<half> sab_nan = ref;
    uint16_t nan_bits = law33::kPoisonNanF16;
    std::memcpy(static_cast<void*>(&sab_nan[5]), &nan_bits, sizeof(nan_bits));

    const BitDiff d_clean = compare_f16_exact(ref, ref);
    const BitDiff d_flip = compare_f16_exact(sab_flip, ref);
    const BitDiff d_nan = compare_f16_exact(sab_nan, ref);
    const bool ok = d_clean.exact && !d_clean.has_nan_inf && !d_flip.exact && d_nan.has_nan_inf;
    report_case("sabotage_bitflip_and_nan_detector", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    return ok;
}

template <typename Fn>
static law33::RooflineMetrics measure_dual_stream_roofline(
    int warmup,
    int iters,
    double min_bytes,
    cudaStream_t s_a,
    cudaStream_t s_b,
    Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        CUDA_CHECK(cudaStreamSynchronize(s_a));
        CUDA_CHECK(cudaStreamSynchronize(s_b));
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(s_a));
    CUDA_CHECK(cudaStreamSynchronize(s_b));
    const double ms_total =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    law33::RooflineMetrics rm;
    rm.ms = ms_total / static_cast<double>(iters);
    rm.gbs = (rm.ms > 0.0) ? ((min_bytes / 1e9) / (rm.ms / 1e3)) : 0.0;
    rm.pct_roof = 100.0 * rm.gbs / law33::device_peak_bw_gbs();
    return rm;
}

static std::vector<half> slice_prefix(const std::vector<half>& full, int32_t rows, int32_t cols) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    return std::vector<half>(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(n));
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    const int32_t nvfp4_on = es_get_prefill_nvfp4_enabled();
    std::printf("=== test_gemv_exl3_had_concurrent_streams | k=%d n=%d bpw=%d cb=%d nvfp4_enabled=%d ===\n",
                kDimK, kDimN, kBpw, kCodebook, nvfp4_on);

    int fails = 0;
    law33::run_canary_self_test(fails);
    run_sabotage_self_check(fails);

    Xorshift32 rng(0x52C00041u);
    const size_t max_x_elems = static_cast<size_t>(kMaxRows) * static_cast<size_t>(kDimK);
    const size_t max_y_elems = static_cast<size_t>(kMaxRows) * static_cast<size_t>(kDimN);
    const size_t t_elems = trellis_words(kDimK, kDimN, kBpw);

    std::vector<half> hx_a(max_x_elems), hx_b(max_x_elems);
    std::vector<half> hsuh_a(kDimK), hsuh_b(kDimK), hsvh_a(kDimN), hsvh_b(kDimN);
    std::vector<uint32_t> ht_a(t_elems), ht_b(t_elems);

    fill_rand_f16(hx_a, rng, -0.35f, 0.35f);
    fill_rand_f16(hx_b, rng, -0.30f, 0.30f);
    for (int32_t i = 0; i < kDimK; ++i) {
        hsuh_a[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        hsuh_b[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    }
    for (int32_t i = 0; i < kDimN; ++i) {
        hsvh_a[i] = f32_to_f16(((rng.next_u32() & 1u) ? 0.25f : -0.25f));
        hsvh_b[i] = f32_to_f16(((rng.next_u32() & 1u) ? 0.20f : -0.20f));
    }
    exl3_ref::fill_rand_trellis(ht_a, rng);
    exl3_ref::fill_rand_trellis(ht_b, rng);

    law33::GuardedBuf<half> gx_a(max_x_elems), gsuh_a(kDimK), gsvh_a(kDimN);
    law33::GuardedBuf<half> gwx_a(max_x_elems), gy_a(max_y_elems);
    law33::GuardedBuf<uint32_t> gt_a(t_elems);

    law33::GuardedBuf<half> gx_b(max_x_elems), gsuh_b(kDimK), gsvh_b(kDimN);
    law33::GuardedBuf<half> gwx_b(max_x_elems), gy_b(max_y_elems);
    law33::GuardedBuf<uint32_t> gt_b(t_elems);

    gx_a.upload(hx_a);
    gsuh_a.upload(hsuh_a);
    gsvh_a.upload(hsvh_a);
    gt_a.upload(ht_a);
    gx_b.upload(hx_b);
    gsuh_b.upload(hsuh_b);
    gsvh_b.upload(hsvh_b);
    gt_b.upload(ht_b);

    cudaStream_t s_a = nullptr;
    cudaStream_t s_b = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_a, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_b, cudaStreamNonBlocking));

    // Phase 1: Pre-64 single-stream reference across rows = 2..64 (poisoned before every launch).
    std::vector<std::vector<half>> ref_a(kMaxRows + 1);
    std::vector<std::vector<half>> ref_b(kMaxRows + 1);
    bool ref_finite = true;
    for (int32_t r = kMinRows; r <= kMaxRows; ++r) {
        gwx_a.poison_and_verify(static_cast<uint8_t>(r & 0x0Fu));
        gy_a.poison_and_verify(static_cast<uint8_t>((r + 3) & 0x0Fu));
        ES_CHECK(es_gemv_exl3_had(
            gx_a.cptr(), gt_a.cptr(), gsuh_a.cptr(), gsvh_a.cptr(),
            gwx_a.ptr(), gy_a.ptr(), r, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_a)));
        CUDA_CHECK(cudaStreamSynchronize(s_a));
        ref_a[r] = slice_prefix(gy_a.download(), r, kDimN);

        gwx_b.poison_and_verify(static_cast<uint8_t>((r + 5) & 0x0Fu));
        gy_b.poison_and_verify(static_cast<uint8_t>((r + 7) & 0x0Fu));
        ES_CHECK(es_gemv_exl3_had(
            gx_b.cptr(), gt_b.cptr(), gsuh_b.cptr(), gsvh_b.cptr(),
            gwx_b.ptr(), gy_b.ptr(), r, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_b)));
        CUDA_CHECK(cudaStreamSynchronize(s_b));
        ref_b[r] = slice_prefix(gy_b.download(), r, kDimN);

        if (has_nonfinite_f16(ref_a[r]) || has_nonfinite_f16(ref_b[r])) {
            ref_finite = false;
        }
    }
    const bool ref_canaries =
        gwx_a.verify_canaries("ref_wx_a") && gy_a.verify_canaries("ref_y_a") &&
        gwx_b.verify_canaries("ref_wx_b") && gy_b.verify_canaries("ref_y_b");
    report_case("pre64_single_stream_ref_r2_64", ref_finite && ref_canaries,
                (ref_finite && ref_canaries) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    // Phase 2: Concurrent 2-stream overlap across rows = 2..64 (matching rows + mixed with rows=64).
    const int sweep_reps = args.bench ? 4 : 2;
    bool overlap_ok = true;
    BitDiff overlap_worst;
    int overlap_bad_pairs = 0;

    for (int rep = 0; rep < sweep_reps; ++rep) {
        for (int32_t r_a = kMinRows; r_a <= kMaxRows; ++r_a) {
            // Pair each r_a with r_a (same-shape overlap) and r_b=64 (NVFP4 prefill contention).
            const int32_t r_b_list[2] = {r_a, kMaxRows};
            for (int p = 0; p < 2; ++p) {
                const int32_t r_b = r_b_list[p];
                const uint8_t tag = static_cast<uint8_t>((rep * 7 + r_a + p) & 0x0Fu);
                gwx_a.poison_and_verify(tag);
                gy_a.poison_and_verify(static_cast<uint8_t>((tag + 1) & 0x0Fu));
                gwx_b.poison_and_verify(static_cast<uint8_t>((tag + 2) & 0x0Fu));
                gy_b.poison_and_verify(static_cast<uint8_t>((tag + 3) & 0x0Fu));

                ES_CHECK(es_gemv_exl3_had(
                    gx_a.cptr(), gt_a.cptr(), gsuh_a.cptr(), gsvh_a.cptr(),
                    gwx_a.ptr(), gy_a.ptr(), r_a, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_a)));
                ES_CHECK(es_gemv_exl3_had(
                    gx_b.cptr(), gt_b.cptr(), gsuh_b.cptr(), gsvh_b.cptr(),
                    gwx_b.ptr(), gy_b.ptr(), r_b, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_b)));
                CUDA_CHECK(cudaStreamSynchronize(s_a));
                CUDA_CHECK(cudaStreamSynchronize(s_b));

                const BitDiff da = compare_f16_exact(slice_prefix(gy_a.download(), r_a, kDimN), ref_a[r_a]);
                const BitDiff db = compare_f16_exact(slice_prefix(gy_b.download(), r_b, kDimN), ref_b[r_b]);
                overlap_worst.max_abs = std::max(overlap_worst.max_abs, std::max(da.max_abs, db.max_abs));
                overlap_worst.rel_l2 = std::max(overlap_worst.rel_l2, std::max(da.rel_l2, db.rel_l2));
                overlap_worst.has_nan_inf = overlap_worst.has_nan_inf || da.has_nan_inf || db.has_nan_inf;
                if (!da.exact || !db.exact || da.has_nan_inf || db.has_nan_inf) {
                    overlap_ok = false;
                    ++overlap_bad_pairs;
                }
            }
        }
    }
    const bool overlap_canaries =
        gwx_a.verify_canaries("ov_wx_a") && gy_a.verify_canaries("ov_y_a") &&
        gwx_b.verify_canaries("ov_wx_b") && gy_b.verify_canaries("ov_y_b");
    overlap_ok = overlap_ok && overlap_canaries && !overlap_worst.has_nan_inf;
    std::printf("[INFO] concurrent_r2_64_bad_pairs=%d\n", overlap_bad_pairs);
    report_case("concurrent_2s_r2_64_incl_nvfp4_r64", overlap_ok,
                static_cast<float>(overlap_worst.max_abs),
                static_cast<float>(overlap_worst.rel_l2),
                0.0f, 0.0, 0.0, fails);

    // Phase 3: Post-64 rows=2..46 clean-state verification vs pre-64 single-stream reference.
    bool post64_ok = true;
    BitDiff post64_worst;
    int post64_bad_rows = 0;
    for (int32_t r = kMinRows; r <= kCleanMaxRows; ++r) {
        const uint8_t tag = static_cast<uint8_t>((r + 9) & 0x0Fu);
        gwx_a.poison_and_verify(tag);
        gy_a.poison_and_verify(static_cast<uint8_t>((tag + 2) & 0x0Fu));
        gwx_b.poison_and_verify(static_cast<uint8_t>((tag + 4) & 0x0Fu));
        gy_b.poison_and_verify(static_cast<uint8_t>((tag + 6) & 0x0Fu));

        ES_CHECK(es_gemv_exl3_had(
            gx_a.cptr(), gt_a.cptr(), gsuh_a.cptr(), gsvh_a.cptr(),
            gwx_a.ptr(), gy_a.ptr(), r, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_a)));
        ES_CHECK(es_gemv_exl3_had(
            gx_b.cptr(), gt_b.cptr(), gsuh_b.cptr(), gsvh_b.cptr(),
            gwx_b.ptr(), gy_b.ptr(), r, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_b)));
        CUDA_CHECK(cudaStreamSynchronize(s_a));
        CUDA_CHECK(cudaStreamSynchronize(s_b));

        const BitDiff da = compare_f16_exact(slice_prefix(gy_a.download(), r, kDimN), ref_a[r]);
        const BitDiff db = compare_f16_exact(slice_prefix(gy_b.download(), r, kDimN), ref_b[r]);
        post64_worst.max_abs = std::max(post64_worst.max_abs, std::max(da.max_abs, db.max_abs));
        post64_worst.rel_l2 = std::max(post64_worst.rel_l2, std::max(da.rel_l2, db.rel_l2));
        post64_worst.has_nan_inf = post64_worst.has_nan_inf || da.has_nan_inf || db.has_nan_inf;
        if (!da.exact || !db.exact || da.has_nan_inf || db.has_nan_inf) {
            post64_ok = false;
            ++post64_bad_rows;
        }
    }
    const bool post64_canaries =
        gwx_a.verify_canaries("post_wx_a") && gy_a.verify_canaries("post_y_a") &&
        gwx_b.verify_canaries("post_wx_b") && gy_b.verify_canaries("post_y_b");
    post64_ok = post64_ok && post64_canaries && !post64_worst.has_nan_inf;
    std::printf("[INFO] post64_r2_46_bad_rows=%d\n", post64_bad_rows);
    report_case("post64_clean_state_r2_46_vs_pre64", post64_ok,
                static_cast<float>(post64_worst.max_abs),
                static_cast<float>(post64_worst.rel_l2),
                0.0f, 0.0, 0.0, fails);

    // Phase 4: Dual-stream roofline measurement (rows=48 on sA + rows=64 on sB).
    const double min_bytes = exl3_min_bytes(48, kDimK, kDimN, kBpw) +
                             exl3_min_bytes(64, kDimK, kDimN, kBpw);
    const law33::RooflineMetrics rm = measure_dual_stream_roofline(
        args.warmup, args.iters, min_bytes, s_a, s_b, [&]() {
            ES_CHECK(es_gemv_exl3_had(
                gx_a.cptr(), gt_a.cptr(), gsuh_a.cptr(), gsvh_a.cptr(),
                gwx_a.ptr(), gy_a.ptr(), 48, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_a)));
            ES_CHECK(es_gemv_exl3_had(
                gx_b.cptr(), gt_b.cptr(), gsuh_b.cptr(), gsvh_b.cptr(),
                gwx_b.ptr(), gy_b.ptr(), 64, kDimK, kDimN, kBpw, kCodebook, reinterpret_cast<es_stream_t>(s_b)));
        });
    law33::report_roofline("roofline_2s_r48_plus_r64", overlap_ok && post64_ok,
                           post64_worst.max_abs, post64_worst.rel_l2, rm,
                           "2-stream EXL3 + r64 prefill", fails);

    CUDA_CHECK(cudaStreamDestroy(s_a));
    CUDA_CHECK(cudaStreamDestroy(s_b));

    std::printf("--- test_gemv_exl3_had_concurrent_streams Summary: %d failed ---\n", fails);
    return (fails == 0) ? 0 : 1;
}
