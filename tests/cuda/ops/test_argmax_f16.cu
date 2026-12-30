// Scope: Row-wise FP16 argmax verification with tie-breaking, NaN immunity, and all-NaN fail-closed sentinel.
// Targets: es_argmax_f16_rows.
// Invariants: exact index match across rows/vocab sizes; all-NaN rows emit -1 sentinel instead of silent token 0.
#include "es_kernels/ops.h"
#include "test_common.cuh"

namespace {

static bool check_case(const char* name, int rows, int vocab, bool inject_tie_and_nan, const TestArgs& args, int& fails) {
    Xorshift32 rng(0xA16F1601u ^ (uint32_t)(rows * 131 + vocab));
    std::vector<half> h_logits((size_t)rows * (size_t)vocab);
    std::vector<int32_t> expected(rows, 0);

    auto build_row = [&](int r, Xorshift32& rrng) {
        half* row = h_logits.data() + (size_t)r * (size_t)vocab;
        for (int v = 0; v < vocab; ++v) {
            row[v] = f32_to_f16(rrng.next_f32(-6.0f, 6.0f));
        }
        int target = (int)(rrng.next_u32() % (uint32_t)vocab);
        row[target] = f32_to_f16(12.5f);
        if (inject_tie_and_nan && vocab >= 16) {
            int tie_hi = (target + 7) % vocab;
            row[tie_hi] = f32_to_f16(12.5f);
            int nan_pos = (target + 3) % vocab;
            row[nan_pos] = f32_to_f16(NAN);
            if (tie_hi == nan_pos) {
                row[target] = f32_to_f16(12.5f);
            }
        }
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (int v = 0; v < vocab; ++v) {
            float fv = f16_to_f32(row[v]);
            if (fv > best_v || (fv == best_v && (best_i < 0 || v < best_i))) {
                best_v = fv;
                best_i = v;
            }
        }
        expected[r] = (best_i >= 0) ? best_i : 0;
    };

    if (!args.bench && rows >= 8) {
        parallel_for(rows, [&](int32_t r) {
            Xorshift32 rrng(0xA16F1601u ^ (uint32_t)(rows * 131 + vocab) ^ ((uint32_t)(r + 1) * 0x9E3779B9u));
            build_row(r, rrng);
        }, 8);
    } else {
        for (int r = 0; r < rows; ++r) {
            build_row(r, rng);
        }
    }

    law33::GuardedBuf<half> d_logits(h_logits.size());
    law33::GuardedBuf<int32_t> d_out(static_cast<size_t>(rows));
    d_logits.upload(h_logits);
    d_out.poison_and_verify();

    es_status_t st = es_argmax_f16_rows(d_logits.ptr(), d_out.ptr(), rows, vocab, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool canary_ok = d_out.verify_canaries(name) && d_logits.verify_canaries(name);
    std::vector<int32_t> h_out = d_out.download();

    int mism = 0;
    for (int r = 0; r < rows; ++r) {
        if (h_out[r] != expected[r]) {
            ++mism;
        }
    }
    const double bytes_moved = (double)h_logits.size() * sizeof(half) + (double)rows * sizeof(int32_t);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.bench ? 2 : 1, args.bench ? 5 : 2, bytes_moved, [&]() {
        ES_CHECK(es_argmax_f16_rows(d_logits.ptr(), d_out.ptr(), rows, vocab, nullptr));
    });
    const bool bench_canary_ok = d_out.verify_canaries(name);

    bool ok = (st == ES_OK) && (mism == 0) && canary_ok && bench_canary_ok;
    law33::report_roofline(name, ok, (double)mism, 0.0, rm, "argmax_f16_scan", fails);
    return ok;
}

static bool check_all_nan_case(const char* name, int vocab, int nan_row, int& fails) {
    constexpr int kRows = 2;
    const int valid_row = 1 - nan_row;
    const int expected_idx = (vocab > 19) ? (vocab - 19) : (vocab / 2);
    std::vector<half> h_logits((size_t)kRows * (size_t)vocab);
    for (int v = 0; v < vocab; ++v) {
        h_logits[(size_t)nan_row * (size_t)vocab + (size_t)v] = __ushort_as_half(0x7E00u);
        h_logits[(size_t)valid_row * (size_t)vocab + (size_t)v] = f32_to_f16(-1.0f);
    }
    h_logits[(size_t)valid_row * (size_t)vocab + (size_t)expected_idx] = f32_to_f16(3.5f);

    law33::GuardedBuf<half> d_logits(h_logits.size());
    law33::GuardedBuf<int32_t> d_out(static_cast<size_t>(kRows));
    d_logits.upload(h_logits);
    d_out.poison_and_verify();

    es_status_t st = es_argmax_f16_rows(d_logits.ptr(), d_out.ptr(), kRows, vocab, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool canary_ok = d_out.verify_canaries(name) && d_logits.verify_canaries(name);
    std::vector<int32_t> h_out = d_out.download();
    int mism = 0;
    if (h_out[nan_row] != -1) ++mism;
    if (h_out[valid_row] != expected_idx) ++mism;
    const bool ok = (st == ES_OK) && (mism == 0) && canary_ok;
    report_case(name, ok, (float)mism, 0.0f, 0.0f, 0.0, 0.0, fails);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_argmax_f16 (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    check_case("argmax_f16_rows1_v248320", 1, 248320, true, args, fails);
    check_case("argmax_f16_rows4_v248320", 4, 248320, true, args, fails);
    check_case("argmax_f16_rows8_v248320", 8, 248320, false, args, fails);
    check_case("argmax_f16_rows128_v248320", 128, 248320, true, args, fails);
    check_case("argmax_f16_rows256_v248320", 256, 248320, true, args, fails);
    check_case("argmax_f16_rows512_v248320", 512, 248320, true, args, fails);
    check_case("argmax_f16_rows4_v5003_unaligned", 4, 5003, true, args, fails);
    check_case("argmax_f16_rows4_v127_small", 4, 127, true, args, fails);
    check_all_nan_case("argmax_f16_all_nan_stage2_v4096", 4096, 0, fails);
    check_all_nan_case("argmax_f16_all_nan_single_v127", 127, 1, fails);

    law33::GuardedBuf<int32_t> d_dummy(1);
    d_dummy.poison_and_verify();
    bool guard_ok =
        (es_argmax_f16_rows(nullptr, d_dummy.ptr(), 1, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_argmax_f16_rows(d_dummy.ptr(), nullptr, 1, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_argmax_f16_rows(d_dummy.ptr(), d_dummy.ptr(), 1, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_argmax_f16_rows(d_dummy.ptr(), d_dummy.ptr(), 0, 16, nullptr) == ES_OK) &&
        d_dummy.verify_canaries("argmax_f16_invalid_args");
    report_case("argmax_f16_invalid_args", guard_ok, guard_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
