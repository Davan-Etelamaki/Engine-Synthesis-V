// Concurrent 2-stream regression proof for es_nc_gemm_4b6b_prefill_f16 (cb=5 mul24, bpw={4,6}).
// Launches normal-magnitude (row_exp==0) and wide-magnitude (|x|>5789.8f, row_exp>0) workloads
// concurrently on two non-default cudaStreamNonBlocking streams (sA, sB) and verifies zero
// cross-stream row_exp corruption vs single-stream reference across repeated iterations.
// Includes Law 33 NaN poison, 256B OOB canaries, roofline throughput, and sabotage RED self-check.

#include "es_kernels/nemochonk.h"
#include "nc_proof_common.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace nc_proof;

static constexpr float kWideSpike = 12000.0f;  // > kFp16FwhtSafeMax (5789.8f) -> row_exp > 0
static constexpr size_t kBurstDepth = 4;

struct StreamTestArgs {
    bool bench = false;
    int iters = 16;
    int bench_warmup = 4;
    int bench_iters = 20;
};

static StreamTestArgs parse_stream_args(int argc, char** argv) {
    StreamTestArgs a;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            a.bench = true;
            a.iters = 48;
            a.bench_warmup = 8;
            a.bench_iters = 40;
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            a.bench = false;
            a.iters = 16;
            a.bench_warmup = 4;
            a.bench_iters = 16;
        }
    }
    return a;
}

static size_t trellis_words(int32_t k_dim, int32_t n_dim, int32_t bpw) {
    return static_cast<size_t>(k_dim / 16) * static_cast<size_t>(n_dim / 16) *
           static_cast<size_t>(8 * bpw);
}

static double gemm_min_bytes(int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bpw) {
    return static_cast<double>(trellis_words(k_dim, n_dim, bpw)) * 4.0 +
           static_cast<double>(rows) * static_cast<double>(k_dim + n_dim) * 2.0 +
           static_cast<double>(k_dim + n_dim) * 2.0;
}

static void fill_normal_x(Rng& rng, std::vector<half>& hx) {
    for (auto& v : hx) {
        v = f32_to_h(rng.uniform(-0.25f, 0.25f));
    }
}

static void fill_wide_x(Rng& rng, std::vector<half>& hx, int32_t rows, int32_t k_dim) {
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t spike_col = (r * 7) % k_dim;
        for (int32_t j = 0; j < k_dim; ++j) {
            const float val = (j == spike_col)
                ? ((r & 1) ? -kWideSpike : kWideSpike)
                : rng.uniform(-0.20f, 0.20f);
            hx[static_cast<size_t>(r) * static_cast<size_t>(k_dim) + static_cast<size_t>(j)] =
                f32_to_h(val);
        }
    }
}

static void fill_trellis_and_scales(
    Rng& rng,
    std::vector<uint32_t>& trellis,
    std::vector<half>& suh,
    std::vector<half>& svh,
    float svh_scale) {
    for (auto& w : trellis) {
        w = rng.next_u32();
    }
    for (auto& s : suh) {
        s = f32_to_h(1.0f);
    }
    for (auto& s : svh) {
        s = f32_to_h(svh_scale);
    }
}

static bool has_nonfinite_f16(const std::vector<half>& v) {
    for (half h : v) {
        if (!std::isfinite(__half2float(h))) {
            return true;
        }
    }
    return false;
}

template <typename Fn>
static RooflineMetrics measure_dual_stream_roofline(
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
    RooflineMetrics rm;
    rm.ms = ms_total / static_cast<double>(iters);
    rm.gbs = (rm.ms > 0.0) ? ((min_bytes / 1e9) / (rm.ms / 1e3)) : 0.0;
    rm.pct_roof = 100.0 * rm.gbs / device_peak_bw_gbs();
    return rm;
}

static void run_sabotage_self_check() {
    std::vector<half> ref(256);
    for (size_t i = 0; i < ref.size(); ++i) {
        ref[i] = f32_to_h(static_cast<float>(i % 17) * 0.125f - 1.0f);
    }
    std::vector<half> sab_scale = ref;
    sab_scale[13] = f32_to_h(__half2float(sab_scale[13]) * 4.0f);  // mimics leaked row_exp=2
    std::vector<half> sab_nan = ref;
    sab_nan[7] = nan_h();

    const Err e_clean = compare_f16_bits(ref, ref);
    const Err e_scale = compare_f16_bits(sab_scale, ref);
    const Err e_nan = compare_f16_bits(sab_nan, ref);
    const bool ok =
        (!e_clean.has_nan_inf && e_clean.max_abs == 0.0) &&
        (e_scale.max_abs > 0.0) &&
        (e_nan.has_nan_inf);
    Err summary;
    summary.max_abs = ok ? 0.0 : 1.0;
    report("sabotage_row_exp_and_nan_detector", ok, summary, 0.0, 0.0,
           "[catches 4x row_exp leak + NaN]");
}

static void run_concurrent_case(
    const char* name,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    cudaStream_t s_a,
    cudaStream_t s_b,
    const StreamTestArgs& args,
    uint32_t seed) {
    Rng rng(seed);
    const size_t x_elems = static_cast<size_t>(rows) * static_cast<size_t>(k_dim);
    const size_t y_elems = static_cast<size_t>(rows) * static_cast<size_t>(n_dim);
    const size_t t_elems = trellis_words(k_dim, n_dim, bpw);

    std::vector<half> hx_a(x_elems), hx_b(x_elems);
    std::vector<uint32_t> ht_a(t_elems), ht_b(t_elems);
    std::vector<half> hsuh_a(k_dim), hsuh_b(k_dim), hsvh_a(n_dim), hsvh_b(n_dim);

    fill_normal_x(rng, hx_a);
    fill_wide_x(rng, hx_b, rows, k_dim);
    fill_trellis_and_scales(rng, ht_a, hsuh_a, hsvh_a, 1.0f);
    fill_trellis_and_scales(rng, ht_b, hsuh_b, hsvh_b, 0.02f);  // keeps wide output finite in FP16

    GuardedBuf<half> gx_a(x_elems), gsuh_a(k_dim), gsvh_a(n_dim), gwx_a(x_elems), gy_a(y_elems);
    GuardedBuf<half> gx_b(x_elems), gsuh_b(k_dim), gsvh_b(n_dim), gwx_b(x_elems), gy_b(y_elems);
    GuardedBuf<uint32_t> gt_a(t_elems), gt_b(t_elems);
    gx_a.upload(hx_a);
    gsuh_a.upload(hsuh_a);
    gsvh_a.upload(hsvh_a);
    gt_a.upload(ht_a);
    gx_b.upload(hx_b);
    gsuh_b.upload(hsuh_b);
    gsvh_b.upload(hsvh_b);
    gt_b.upload(ht_b);

    // Single-stream reference on each stream independently.
    gwx_a.poison_and_verify(1);
    gy_a.poison_and_verify(2);
    ES_CHECK(es_nc_gemm_4b6b_prefill_f16(
        gx_a.cptr(), gt_a.cptr(), gsuh_a.cptr(), gsvh_a.cptr(),
        gwx_a.ptr(), gy_a.ptr(), rows, k_dim, n_dim, bpw, reinterpret_cast<es_stream_t>(s_a)));
    CUDA_CHECK(cudaStreamSynchronize(s_a));
    const std::vector<half> ref_a = gy_a.download();

    gwx_b.poison_and_verify(3);
    gy_b.poison_and_verify(4);
    ES_CHECK(es_nc_gemm_4b6b_prefill_f16(
        gx_b.cptr(), gt_b.cptr(), gsuh_b.cptr(), gsvh_b.cptr(),
        gwx_b.ptr(), gy_b.ptr(), rows, k_dim, n_dim, bpw, reinterpret_cast<es_stream_t>(s_b)));
    CUDA_CHECK(cudaStreamSynchronize(s_b));
    const std::vector<half> ref_b = gy_b.download();

    const bool ref_finite = !has_nonfinite_f16(ref_a) && !has_nonfinite_f16(ref_b);

    // Concurrent 2-stream overlap loop with per-iteration rotating NaN poison.
    Err worst;
    bool all_ok = ref_finite;
    int mismatch_iters = 0;

    std::vector<GuardedBuf<half>*> burst_ya;
    std::vector<GuardedBuf<half>*> burst_yb;
    std::vector<GuardedBuf<half>*> burst_wxa;
    std::vector<GuardedBuf<half>*> burst_wxb;
    burst_ya.reserve(kBurstDepth);
    burst_yb.reserve(kBurstDepth);
    burst_wxa.reserve(kBurstDepth);
    burst_wxb.reserve(kBurstDepth);
    for (size_t k = 0; k < kBurstDepth; ++k) {
        burst_ya.push_back(new GuardedBuf<half>(y_elems));
        burst_yb.push_back(new GuardedBuf<half>(y_elems));
        burst_wxa.push_back(new GuardedBuf<half>(x_elems));
        burst_wxb.push_back(new GuardedBuf<half>(x_elems));
    }

    for (int it = 0; it < args.iters; ++it) {
        for (size_t k = 0; k < kBurstDepth; ++k) {
            const uint8_t tag = static_cast<uint8_t>((it * 5 + static_cast<int>(k)) & 0x0Fu);
            burst_wxa[k]->poison_and_verify(tag);
            burst_ya[k]->poison_and_verify(static_cast<uint8_t>((tag + 1) & 0x0Fu));
            burst_wxb[k]->poison_and_verify(static_cast<uint8_t>((tag + 2) & 0x0Fu));
            burst_yb[k]->poison_and_verify(static_cast<uint8_t>((tag + 3) & 0x0Fu));
        }

        for (size_t k = 0; k < kBurstDepth; ++k) {
            ES_CHECK(es_nc_gemm_4b6b_prefill_f16(
                gx_a.cptr(), gt_a.cptr(), gsuh_a.cptr(), gsvh_a.cptr(),
                burst_wxa[k]->ptr(), burst_ya[k]->ptr(), rows, k_dim, n_dim, bpw, reinterpret_cast<es_stream_t>(s_a)));
            ES_CHECK(es_nc_gemm_4b6b_prefill_f16(
                gx_b.cptr(), gt_b.cptr(), gsuh_b.cptr(), gsvh_b.cptr(),
                burst_wxb[k]->ptr(), burst_yb[k]->ptr(), rows, k_dim, n_dim, bpw, reinterpret_cast<es_stream_t>(s_b)));
        }
        CUDA_CHECK(cudaStreamSynchronize(s_a));
        CUDA_CHECK(cudaStreamSynchronize(s_b));

        bool iter_ok = true;
        for (size_t k = 0; k < kBurstDepth; ++k) {
            const Err ea = compare_f16_bits(burst_ya[k]->download(), ref_a);
            const Err eb = compare_f16_bits(burst_yb[k]->download(), ref_b);
            worst.max_abs = std::max(worst.max_abs, std::max(ea.max_abs, eb.max_abs));
            worst.rel_l2 = std::max(worst.rel_l2, std::max(ea.rel_l2, eb.rel_l2));
            worst.has_nan_inf = worst.has_nan_inf || ea.has_nan_inf || eb.has_nan_inf;
            if (ea.has_nan_inf || eb.has_nan_inf || ea.max_abs != 0.0 || eb.max_abs != 0.0) {
                iter_ok = false;
            }
            if (!burst_ya[k]->verify_canaries(name) || !burst_yb[k]->verify_canaries(name) ||
                !burst_wxa[k]->verify_canaries(name) || !burst_wxb[k]->verify_canaries(name)) {
                iter_ok = false;
            }
        }
        if (!iter_ok) {
            all_ok = false;
            ++mismatch_iters;
        }
    }

    const bool guard_ok =
        gwx_a.verify_canaries("gwx_a") && gy_a.verify_canaries("gy_a") &&
        gwx_b.verify_canaries("gwx_b") && gy_b.verify_canaries("gy_b");
    all_ok = all_ok && guard_ok && !worst.has_nan_inf && worst.max_abs == 0.0;

    const double min_bytes = 2.0 * gemm_min_bytes(rows, k_dim, n_dim, bpw);
    const RooflineMetrics rm = measure_dual_stream_roofline(
        args.bench_warmup, args.bench_iters, min_bytes, s_a, s_b, [&]() {
            ES_CHECK(es_nc_gemm_4b6b_prefill_f16(
                gx_a.cptr(), gt_a.cptr(), gsuh_a.cptr(), gsvh_a.cptr(),
                gwx_a.ptr(), gy_a.ptr(), rows, k_dim, n_dim, bpw, reinterpret_cast<es_stream_t>(s_a)));
            ES_CHECK(es_nc_gemm_4b6b_prefill_f16(
                gx_b.cptr(), gt_b.cptr(), gsuh_b.cptr(), gsvh_b.cptr(),
                gwx_b.ptr(), gy_b.ptr(), rows, k_dim, n_dim, bpw, reinterpret_cast<es_stream_t>(s_b)));
        });

    for (size_t k = 0; k < kBurstDepth; ++k) {
        delete burst_ya[k];
        delete burst_yb[k];
        delete burst_wxa[k];
        delete burst_wxb[k];
    }

    char note[128];
    std::snprintf(note, sizeof(note), "iters=%d burst=%zu bad=%d ref_finite=%d",
                  args.iters, kBurstDepth, mismatch_iters, ref_finite ? 1 : 0);
    report_roofline(name, all_ok, worst, 0.0, 0.0, rm, "2-stream row_exp overlap", note);
}

}  // namespace

int main(int argc, char** argv) {
    const StreamTestArgs args = parse_stream_args(argc, argv);
    print_vram_header("test_nc_gemm_4b6b_concurrent_streams");

    run_canary_self_test();
    run_sabotage_self_check();

    cudaStream_t s_a = nullptr;
    cudaStream_t s_b = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_a, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_b, cudaStreamNonBlocking));

    run_concurrent_case("nc_gemm_2s_b4_r16_k256_n256", 16, 256, 256, 4, s_a, s_b, args, 1001u);
    run_concurrent_case("nc_gemm_2s_b6_r16_k256_n256", 16, 256, 256, 6, s_a, s_b, args, 1002u);
    run_concurrent_case("nc_gemm_2s_b4_r64_k512_n256", 64, 512, 256, 4, s_a, s_b, args, 1003u);
    run_concurrent_case("nc_gemm_2s_b6_r64_k512_n256", 64, 512, 256, 6, s_a, s_b, args, 1004u);
    run_concurrent_case("nc_gemm_2s_b4_r128_k256_n512", 128, 256, 512, 4, s_a, s_b, args, 1005u);
    run_concurrent_case("nc_gemm_2s_b6_r128_k256_n512", 128, 256, 512, 6, s_a, s_b, args, 1006u);

    CUDA_CHECK(cudaStreamDestroy(s_a));
    CUDA_CHECK(cudaStreamDestroy(s_b));

    return print_suite_summary("test_nc_gemm_4b6b_concurrent_streams");
}
