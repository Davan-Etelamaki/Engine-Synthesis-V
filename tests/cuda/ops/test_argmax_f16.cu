// Scope: Row-wise FP16 argmax verification with tie-breaking and NaN immunity.
// Targets: es_argmax_f16_rows.
// Invariants: exact index match across rows/vocab sizes including injected ties and NaN logits.
#include "test_common.cuh"

namespace {

static bool check_case(const char* name, int rows, int vocab, bool inject_tie_and_nan, int& fails) {
    Xorshift32 rng(0xA16F1601u ^ (uint32_t)(rows * 131 + vocab));
    std::vector<half> h_logits((size_t)rows * (size_t)vocab);
    std::vector<int32_t> expected(rows, 0);

    for (int r = 0; r < rows; ++r) {
        half* row = h_logits.data() + (size_t)r * (size_t)vocab;
        for (int v = 0; v < vocab; ++v) {
            row[v] = f32_to_f16(rng.next_f32(-6.0f, 6.0f));
        }
        int target = (int)(rng.next_u32() % (uint32_t)vocab);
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
    }

    half* d_logits = nullptr;
    int32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(half), cudaMemcpyHostToDevice));

    es_status_t st = es_argmax_f16_rows(d_logits, d_out, rows, vocab, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_out(rows, -1);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)rows * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int mism = 0;
    for (int r = 0; r < rows; ++r) {
        if (h_out[r] != expected[r]) {
            ++mism;
        }
    }
    const double bytes_moved = (double)h_logits.size() * sizeof(half) + (double)rows * sizeof(int32_t);
    const law33::RooflineMetrics rm = law33::measure_roofline(2, 5, bytes_moved, [&]() {
        ES_CHECK(es_argmax_f16_rows(d_logits, d_out, rows, vocab, nullptr));
    });
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_out));

    bool ok = (st == ES_OK) && (mism == 0);
    law33::report_roofline(name, ok, (double)mism, 0.0, rm, "argmax_f16_scan", fails);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_argmax_f16 (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    check_case("argmax_f16_rows1_v248320", 1, 248320, true, fails);
    check_case("argmax_f16_rows4_v248320", 4, 248320, true, fails);
    check_case("argmax_f16_rows8_v248320", 8, 248320, false, fails);
    check_case("argmax_f16_rows128_v248320", 128, 248320, true, fails);
    check_case("argmax_f16_rows256_v248320", 256, 248320, true, fails);
    check_case("argmax_f16_rows512_v248320", 512, 248320, true, fails);
    check_case("argmax_f16_rows4_v5003_unaligned", 4, 5003, true, fails);
    check_case("argmax_f16_rows4_v127_small", 4, 127, true, fails);

    int32_t* d_dummy = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dummy, sizeof(int32_t)));
    bool guard_ok =
        (es_argmax_f16_rows(nullptr, d_dummy, 1, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_argmax_f16_rows(d_dummy, nullptr, 1, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_argmax_f16_rows(d_dummy, d_dummy, 1, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_argmax_f16_rows(d_dummy, d_dummy, 0, 16, nullptr) == ES_OK);
    CUDA_CHECK(cudaFree(d_dummy));
    report_case("argmax_f16_invalid_args", guard_ok, guard_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
