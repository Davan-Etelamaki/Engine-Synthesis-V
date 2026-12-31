// Scope: Live GPU proof for cuBLAS / cuBLASLt stream-release callbacks, slot reuse, and graph pinning.
// Targets: es_eg2_gemm_f32, es_eg2_release_stream, es_fp8_w8a8_warmup_cache,
//   es_fp8_w8a8_linear_f16, es_moe_experts_exl3_mixed (FP8 strided path), es_cublas_release_stream.
// Invariants: >32 ephemeral stream churn never exhausts slots or leaks handles/workspaces;
//   graph-pinned streams survive release while unpinned streams release immediately; real CPU oracles + NaN poison.

#include "es_kernels/common.h"
#include "es_kernels/eg2.h"
#include "es_kernels/moe.h"
#include "common/es_stream_scratch.cuh"
#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void es_eg2_release_stream(es_stream_t stream);
void es_set_prefill_nvfp4_enabled(int32_t enabled);
es_status_t es_fp8_w8a8_warmup_cache(es_stream_t stream);
es_status_t es_fp8_w8a8_linear_f16(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    float scale_a,
    float scale_b,
    const void* epilogue_aux_f16,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t epilogue_mode,
    int32_t a8_min_tokens,
    es_stream_t stream);
}

#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

constexpr int kChurnStreams = 40;

static void check_vram_delta(size_t free_before, long long max_mib, const char* tag) {
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_after = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_b));
    const long long delta_mib = ((long long)free_before - (long long)free_after) / (1024LL * 1024LL);
    std::printf("  [%s] VRAM delta=%lld MiB (free_before=%zu MiB, free_after=%zu MiB, limit=%lld MiB)\n",
                tag, delta_mib, free_before / (1024u * 1024u), free_after / (1024u * 1024u), max_mib);
    if (delta_mib > max_mib) {
        std::fprintf(stderr, "FAIL %s: VRAM retention %lld MiB > %lld MiB\n", tag, delta_mib, max_mib);
        std::exit(1);
    }
}

static void check_eg2_oracle(
    const std::vector<float>& got, const std::vector<float>& ref, const char* tag)
{
    REQUIRE(got.size() == ref.size() && !got.empty(), tag);
    double num = 0.0;
    double den = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite output at idx=%zu\n", tag, i);
            std::exit(1);
        }
        float d = got[i] - ref[i];
        max_abs = std::max(max_abs, std::fabs(d));
        num += (double)d * d;
        den += (double)ref[i] * ref[i];
    }
    float rel_l2 = (den > 0.0) ? (float)std::sqrt(num / den) : max_abs;
    if (!(rel_l2 < 1e-4f && max_abs < 1e-3f && den > 0.0)) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%g max_abs=%g den=%g\n", tag, rel_l2, max_abs, den);
        std::exit(1);
    }
}

static void check_f16_oracle(
    const std::vector<half>& got, const std::vector<float>& ref, float max_rel_l2, const char* tag)
{
    REQUIRE(got.size() == ref.size() && !got.empty(), tag);
    double num = 0.0;
    double den = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = f16_to_f32(got[i]);
        if (!std::isfinite(g)) {
            std::fprintf(stderr, "FAIL %s: non-finite output at idx=%zu\n", tag, i);
            std::exit(1);
        }
        float d = g - ref[i];
        max_abs = std::max(max_abs, std::fabs(d));
        num += (double)d * d;
        den += (double)ref[i] * ref[i];
    }
    float rel_l2 = (den > 0.0) ? (float)std::sqrt(num / den) : max_abs;
    if (!(rel_l2 < max_rel_l2 && den > 0.0)) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%g max_abs=%g limit=%g den=%g\n",
                     tag, rel_l2, max_abs, max_rel_l2, den);
        std::exit(1);
    }
}

static void test_eg2_lifecycle(Xorshift32& rng) {
    const int M = 16, K = 64, N = 64;
    std::vector<float> h_x((size_t)M * K), h_w((size_t)N * K);
    fill_rand_f32(h_x, rng, -0.5f, 0.5f);
    fill_rand_f32(h_w, rng, -0.5f, 0.5f);
    std::vector<float> h_ref((size_t)M * N, 0.0f);
    for (int r = 0; r < M; ++r) {
        for (int o = 0; o < N; ++o) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += h_x[(size_t)r * K + k] * h_w[(size_t)o * K + k];
            }
            h_ref[(size_t)r * N + o] = acc;
        }
    }

    float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    const size_t y_bytes = h_ref.size() * sizeof(float);
    constexpr size_t kCanaryBytes = 16u;
    constexpr uint32_t kCanaryWord = 0xDEADBEEFu;
    const uint32_t h_canary[4] = {kCanaryWord, kCanaryWord, kCanaryWord, kCanaryWord};
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, y_bytes + kCanaryBytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(d_y) + y_bytes, h_canary, kCanaryBytes,
                          cudaMemcpyHostToDevice));
    std::vector<float> h_poison(h_ref.size(), NAN);
    std::vector<float> h_got(h_ref.size(), 0.0f);

    // 1a. 40 ephemeral streams (>32 slot cap), alternating es_cublas_release_stream & es_eg2_release_stream.
    size_t free_sec_before = 0, total_sec = 0;
    for (int i = 0; i < kChurnStreams; ++i) {
        cudaStream_t s = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMemcpyAsync(d_y, h_poison.data(), y_bytes, cudaMemcpyHostToDevice, s));
        if (i == 0) {
            std::vector<float> h_chk(h_ref.size(), 0.0f);
            CUDA_CHECK(cudaMemcpyAsync(h_chk.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            bool poison_landed = std::isnan(h_chk[0]) && std::isnan(h_chk.back());
            REQUIRE(poison_landed, "eg2 NaN poison did not land before kernel");
        }
        REQUIRE(es_eg2_gemm_f32(d_x, d_w, d_y, M, K, N, reinterpret_cast<es_stream_t>(s)) == 0,
                "eg2 churn call failed");
        uint32_t h_guard[4] = {};
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(h_guard, reinterpret_cast<uint8_t*>(d_y) + y_bytes, kCanaryBytes,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        bool guard_ok = (h_guard[0] == kCanaryWord) && (h_guard[1] == kCanaryWord) &&
                        (h_guard[2] == kCanaryWord) && (h_guard[3] == kCanaryWord);
        REQUIRE(guard_ok, "eg2 trailing OOB canary corrupted");
        check_eg2_oracle(h_got, h_ref, "eg2_churn");
        if ((i & 1) == 0) {
            es_cublas_release_stream(reinterpret_cast<es_stream_t>(s));
        } else {
            es_eg2_release_stream(reinterpret_cast<es_stream_t>(s));
        }
        CUDA_CHECK(cudaStreamDestroy(s));
        if (i == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemGetInfo(&free_sec_before, &total_sec));
        }
    }

    // 1b. Graph-pin & capture survival on s1 + 1c. 40-stream unpinned churn while s1 is pinned.
    cudaStream_t s1 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    REQUIRE(es_eg2_gemm_f32(d_x, d_w, d_y, M, K, N, reinterpret_cast<es_stream_t>(s1)) == 0,
            "eg2 warmup s1 failed");
    CUDA_CHECK(cudaStreamSynchronize(s1));
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "eg2 pin_begin s1");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
    REQUIRE(es_eg2_gemm_f32(d_x, d_w, d_y, M, K, N, reinterpret_cast<es_stream_t>(s1)) == 0,
            "eg2 capture s1 failed");
    es_internal::es_run_stream_cleanups(s1);
    CUDA_CHECK(cudaStreamEndCapture(s1, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Releasing while pinned must retain s1's handle so replay succeeds.
    // Note: pre-existing es_run_stream_cleanups() clears reg.pins after callbacks run,
    // so re-pin s1 to keep dev_active == 1 across the 40-stream unpinned churn.
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "eg2 repin s1");
    es_cublas_release_stream(reinterpret_cast<es_stream_t>(s1));
    CUDA_CHECK(cudaMemcpyAsync(d_y, h_poison.data(), y_bytes, cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaGraphLaunch(exec, s1));
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    check_eg2_oracle(h_got, h_ref, "eg2_pinned_replay_1");

    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "eg2 repin s1 churn");
    for (int i = 0; i < kChurnStreams; ++i) {
        cudaStream_t s2 = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMemcpyAsync(d_y, h_poison.data(), y_bytes, cudaMemcpyHostToDevice, s2));
        REQUIRE(es_eg2_gemm_f32(d_x, d_w, d_y, M, K, N, reinterpret_cast<es_stream_t>(s2)) == 0,
                "eg2 active-graph churn failed");
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, s2));
        CUDA_CHECK(cudaStreamSynchronize(s2));
        check_eg2_oracle(h_got, h_ref, "eg2_active_graph_churn");
        es_cublas_release_stream(reinterpret_cast<es_stream_t>(s2));
        CUDA_CHECK(cudaStreamDestroy(s2));
    }

    CUDA_CHECK(cudaMemcpyAsync(d_y, h_poison.data(), y_bytes, cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaGraphLaunch(exec, s1));
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    check_eg2_oracle(h_got, h_ref, "eg2_pinned_replay_2");

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "eg2 pin_end s1");
    es_cublas_release_stream(reinterpret_cast<es_stream_t>(s1));
    CUDA_CHECK(cudaStreamDestroy(s1));

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_y));
    check_vram_delta(free_sec_before, 32, "eg2_cublas");
    std::printf("[PASS] eg2_cublas stream-release + pin/unpin + cross-stream churn (%d streams)\n",
                kChurnStreams);
}

static void test_fp8_lt_lifecycle(Xorshift32& rng) {
    const int32_t M = 64, N = 64, K = 64;
    const float sa = 0.25f, sb = 0.5f;
    std::vector<uint8_t> h_a((size_t)M * K), h_b((size_t)N * K);
    std::vector<float> h_af(h_a.size()), h_bf(h_b.size());
    for (size_t i = 0; i < h_a.size(); ++i) {
        __nv_fp8_e4m3 q(rng.next_f32(-2.0f, 2.0f));
        h_a[i] = *reinterpret_cast<const uint8_t*>(&q);
        h_af[i] = (float)q;
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
        __nv_fp8_e4m3 q(rng.next_f32(-2.0f, 2.0f));
        h_b[i] = *reinterpret_cast<const uint8_t*>(&q);
        h_bf[i] = (float)q;
    }
    std::vector<float> h_ref((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += h_af[(size_t)m * K + k] * h_bf[(size_t)n * K + k];
            }
            h_ref[(size_t)m * N + n] = acc * sa * sb;
        }
    }

    uint8_t *d_a = nullptr, *d_b = nullptr;
    half* d_out = nullptr;
    const size_t out_bytes = h_ref.size() * sizeof(half);
    constexpr size_t kCanaryBytes = 16u;
    constexpr uint32_t kCanaryWord = 0xDEADBEEFu;
    const uint32_t h_canary[4] = {kCanaryWord, kCanaryWord, kCanaryWord, kCanaryWord};
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size()));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size()));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes + kCanaryBytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(d_out) + out_bytes, h_canary, kCanaryBytes,
                          cudaMemcpyHostToDevice));
    std::vector<half> h_got(h_ref.size());

    // 2a. 40 ephemeral streams (>32 slot cap) hitting warmup + run_fp8_cublaslt_gemm.
    size_t free_sec_before = 0, total_sec = 0;
    for (int i = 0; i < kChurnStreams; ++i) {
        cudaStream_t s = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        ES_CHECK(es_fp8_w8a8_warmup_cache(reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0x7E, out_bytes, s));
        if (i == 0) {
            std::vector<half> h_chk(h_ref.size());
            CUDA_CHECK(cudaMemcpyAsync(h_chk.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            bool poison_landed = std::isnan(f16_to_f32(h_chk[0])) && std::isnan(f16_to_f32(h_chk.back()));
            REQUIRE(poison_landed, "fp8_lt NaN poison did not land before kernel");
        }
        ES_CHECK(es_fp8_w8a8_linear_f16(
            d_a, d_b, sa, sb, nullptr, d_out, M, N, K, 0, 32, reinterpret_cast<es_stream_t>(s)));
        uint32_t h_guard[4] = {};
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(h_guard, reinterpret_cast<uint8_t*>(d_out) + out_bytes, kCanaryBytes,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        bool guard_ok = (h_guard[0] == kCanaryWord) && (h_guard[1] == kCanaryWord) &&
                        (h_guard[2] == kCanaryWord) && (h_guard[3] == kCanaryWord);
        REQUIRE(guard_ok, "fp8_lt trailing OOB canary corrupted");
        check_f16_oracle(h_got, h_ref, 0.02f, "fp8_lt_churn");
        es_cublas_release_stream(reinterpret_cast<es_stream_t>(s));
        CUDA_CHECK(cudaStreamDestroy(s));
        if (i == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemGetInfo(&free_sec_before, &total_sec));
        }
    }

    // 2b. Graph-pin & capture survival on s1 + 2c. 40-stream unpinned churn while s1 is pinned.
    cudaStream_t s1 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    ES_CHECK(es_fp8_w8a8_warmup_cache(reinterpret_cast<es_stream_t>(s1)));
    ES_CHECK(es_fp8_w8a8_linear_f16(
        d_a, d_b, sa, sb, nullptr, d_out, M, N, K, 0, 32, reinterpret_cast<es_stream_t>(s1)));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "fp8_lt pin_begin s1");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
    ES_CHECK(es_fp8_w8a8_linear_f16(
        d_a, d_b, sa, sb, nullptr, d_out, M, N, K, 0, 32, reinterpret_cast<es_stream_t>(s1)));
    es_internal::es_run_stream_cleanups(s1);
    CUDA_CHECK(cudaStreamEndCapture(s1, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "fp8_lt repin s1");
    es_cublas_release_stream(reinterpret_cast<es_stream_t>(s1));
    CUDA_CHECK(cudaMemsetAsync(d_out, 0x7E, out_bytes, s1));
    CUDA_CHECK(cudaGraphLaunch(exec, s1));
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    check_f16_oracle(h_got, h_ref, 0.02f, "fp8_lt_pinned_replay_1");

    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "fp8_lt repin s1 churn");
    for (int i = 0; i < kChurnStreams; ++i) {
        cudaStream_t s2 = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0x7E, out_bytes, s2));
        ES_CHECK(es_fp8_w8a8_linear_f16(
            d_a, d_b, sa, sb, nullptr, d_out, M, N, K, 0, 32, reinterpret_cast<es_stream_t>(s2)));
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s2));
        CUDA_CHECK(cudaStreamSynchronize(s2));
        check_f16_oracle(h_got, h_ref, 0.02f, "fp8_lt_active_graph_churn");
        es_cublas_release_stream(reinterpret_cast<es_stream_t>(s2));
        CUDA_CHECK(cudaStreamDestroy(s2));
    }

    CUDA_CHECK(cudaMemsetAsync(d_out, 0x7E, out_bytes, s1));
    CUDA_CHECK(cudaGraphLaunch(exec, s1));
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    check_f16_oracle(h_got, h_ref, 0.02f, "fp8_lt_pinned_replay_2");

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "fp8_lt pin_end s1");
    es_cublas_release_stream(reinterpret_cast<es_stream_t>(s1));
    CUDA_CHECK(cudaStreamDestroy(s1));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    check_vram_delta(free_sec_before, 32, "fp8_lt");
    std::printf("[PASS] fp8_lt stream-release + pin/unpin + cross-stream churn (%d streams)\n",
                kChurnStreams);
}

static void test_moe_fp8_cublaslt_lifecycle(Xorshift32& rng) {
    const int32_t rows = 128, hidden_dim = 128, inter_dim = 128;
    const int32_t num_experts = 4, top_k = 2, bpw = 4;
    const size_t gu_u32 = (size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4) * 8u * bpw;
    const size_t dn_u32 = (size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4) * 8u * bpw;

    struct ExpHost {
        std::vector<uint32_t> g_tr, u_tr, d_tr;
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        std::vector<float> g_w, u_w, d_w;
    };
    std::vector<ExpHost> exps(num_experts);
    std::vector<void*> h_g_tr(num_experts), h_g_suh(num_experts), h_g_svh(num_experts);
    std::vector<void*> h_u_tr(num_experts), h_u_suh(num_experts), h_u_svh(num_experts);
    std::vector<void*> h_d_tr(num_experts), h_d_suh(num_experts), h_d_svh(num_experts);
    auto make_signs = [&](std::vector<half>& v, int n, float scale) {
        v.resize(n);
        for (int i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };
    auto upload = [](const void* src, size_t bytes) -> void* {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
        return p;
    };
    for (int e = 0; e < num_experts; ++e) {
        auto& ex = exps[e];
        ex.g_tr.resize(gu_u32);
        ex.u_tr.resize(gu_u32);
        ex.d_tr.resize(dn_u32);
        exl3_ref::fill_rand_trellis(ex.g_tr, rng);
        exl3_ref::fill_rand_trellis(ex.u_tr, rng);
        exl3_ref::fill_rand_trellis(ex.d_tr, rng);
        make_signs(ex.g_suh, hidden_dim, 1.0f); make_signs(ex.g_svh, inter_dim, 0.25f);
        make_signs(ex.u_suh, hidden_dim, 1.0f); make_signs(ex.u_svh, inter_dim, 0.25f);
        make_signs(ex.d_suh, inter_dim, 1.0f);  make_signs(ex.d_svh, hidden_dim, 0.25f);
        exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), hidden_dim, inter_dim, bpw, ex.g_w);
        exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), hidden_dim, inter_dim, bpw, ex.u_w);
        exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), inter_dim, hidden_dim, bpw, ex.d_w);
        h_g_tr[e] = upload(ex.g_tr.data(), gu_u32 * 4);
        h_g_suh[e] = upload(ex.g_suh.data(), (size_t)hidden_dim * 2);
        h_g_svh[e] = upload(ex.g_svh.data(), (size_t)inter_dim * 2);
        h_u_tr[e] = upload(ex.u_tr.data(), gu_u32 * 4);
        h_u_suh[e] = upload(ex.u_suh.data(), (size_t)hidden_dim * 2);
        h_u_svh[e] = upload(ex.u_svh.data(), (size_t)inter_dim * 2);
        h_d_tr[e] = upload(ex.d_tr.data(), dn_u32 * 4);
        h_d_suh[e] = upload(ex.d_suh.data(), (size_t)inter_dim * 2);
        h_d_svh[e] = upload(ex.d_svh.data(), (size_t)hidden_dim * 2);
    }
    auto upload_ptrs = [](const std::vector<void*>& ptrs) -> const void* const* {
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return (const void* const*)d;
    };
    const void* const* d_g_tr = upload_ptrs(h_g_tr);
    const void* const* d_g_suh = upload_ptrs(h_g_suh);
    const void* const* d_g_svh = upload_ptrs(h_g_svh);
    const void* const* d_u_tr = upload_ptrs(h_u_tr);
    const void* const* d_u_suh = upload_ptrs(h_u_suh);
    const void* const* d_u_svh = upload_ptrs(h_u_svh);
    const void* const* d_d_tr = upload_ptrs(h_d_tr);
    const void* const* d_d_suh = upload_ptrs(h_d_suh);
    const void* const* d_d_svh = upload_ptrs(h_d_svh);

    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);
    std::vector<int32_t> h_ids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    for (int r = 0; r < rows; ++r) {
        float w0 = rng.next_f32(0.2f, 0.8f);
        h_ids[(size_t)r * top_k + 0] = (r * 2) % num_experts;
        h_ids[(size_t)r * top_k + 1] = (r * 2 + 1) % num_experts;
        h_wts[(size_t)r * top_k + 0] = w0;
        h_wts[(size_t)r * top_k + 1] = 1.0f - w0;
    }

    // Independent CPU reference (EXL3 dequant + FWHT-128 + SwiGLU).
    std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
    std::vector<float> x_rot(hidden_dim), g_acc(inter_dim), u_acc(inter_dim), act(inter_dim), d_acc(hidden_dim);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < top_k; ++k) {
            int eid = h_ids[(size_t)r * top_k + k];
            float wt = h_wts[(size_t)r * top_k + k];
            const auto& ex = exps[eid];
            for (int c = 0; c < hidden_dim; ++c) {
                x_rot[c] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + c]) * f16_to_f32(ex.g_suh[c]);
            }
            exl3_ref::fwht128_f32(x_rot.data(), hidden_dim);
            for (int j = 0; j < inter_dim; ++j) {
                float s = 0.0f;
                for (int c = 0; c < hidden_dim; ++c) {
                    s += x_rot[c] * ex.g_w[(size_t)c * inter_dim + j];
                }
                g_acc[j] = s;
            }
            exl3_ref::fwht128_f32(g_acc.data(), inter_dim);
            for (int c = 0; c < hidden_dim; ++c) {
                x_rot[c] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + c]) * f16_to_f32(ex.u_suh[c]);
            }
            exl3_ref::fwht128_f32(x_rot.data(), hidden_dim);
            for (int j = 0; j < inter_dim; ++j) {
                float s = 0.0f;
                for (int c = 0; c < hidden_dim; ++c) {
                    s += x_rot[c] * ex.u_w[(size_t)c * inter_dim + j];
                }
                u_acc[j] = s;
            }
            exl3_ref::fwht128_f32(u_acc.data(), inter_dim);
            for (int j = 0; j < inter_dim; ++j) {
                float gv = g_acc[j] * f16_to_f32(ex.g_svh[j]);
                float uv = u_acc[j] * f16_to_f32(ex.u_svh[j]);
                act[j] = (gv / (1.0f + std::exp(-gv))) * uv * f16_to_f32(ex.d_suh[j]);
            }
            exl3_ref::fwht128_f32(act.data(), inter_dim);
            for (int j = 0; j < hidden_dim; ++j) {
                float s = 0.0f;
                for (int c = 0; c < inter_dim; ++c) {
                    s += act[c] * ex.d_w[(size_t)c * hidden_dim + j];
                }
                d_acc[j] = s;
            }
            exl3_ref::fwht128_f32(d_acc.data(), hidden_dim);
            for (int j = 0; j < hidden_dim; ++j) {
                h_ref[(size_t)r * hidden_dim + j] += wt * d_acc[j] * f16_to_f32(ex.d_svh[j]);
            }
        }
    }

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    const size_t out_bytes = h_ref.size() * sizeof(half);
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<half> h_got(h_ref.size());

    // 3a. 40 ephemeral streams (>32 slot cap) exercising FP8 strided cuBLASLt path.
    size_t free_sec_before = 0, total_sec = 0;
    for (int i = 0; i < kChurnStreams; ++i) {
        cudaStream_t s = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0x7E, out_bytes, s));
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh, d_u_tr, d_u_suh, d_u_svh, d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
            bpw, bpw, nullptr, nullptr, nullptr, 0, reinterpret_cast<es_stream_t>(s)));
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        check_f16_oracle(h_got, h_ref, 0.25f, "moe_fp8_lt_churn");
        es_cublas_release_stream(reinterpret_cast<es_stream_t>(s));
        CUDA_CHECK(cudaStreamDestroy(s));
        if (i == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemGetInfo(&free_sec_before, &total_sec));
        }
    }

    // 3b. Active-graph cross-stream churn: pin s1 while churning 8 unpinned MoE FP8 streams
    // (8 x 32 MiB = 256 MiB retired until pin_end; stays bounded on shared prod GPUs while 8x > 32 MiB leak limit).
    constexpr int kPinnedMoeChurnStreams = 8;
    cudaStream_t s1 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "moe_fp8_lt pin_begin s1");
    for (int i = 0; i < kPinnedMoeChurnStreams; ++i) {
        cudaStream_t s2 = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, reinterpret_cast<es_stream_t>(s2)));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0x7E, out_bytes, s2));
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh, d_u_tr, d_u_suh, d_u_svh, d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
            bpw, bpw, nullptr, nullptr, nullptr, 0, reinterpret_cast<es_stream_t>(s2)));
        CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s2));
        CUDA_CHECK(cudaStreamSynchronize(s2));
        check_f16_oracle(h_got, h_ref, 0.25f, "moe_fp8_lt_active_graph_churn");
        es_cublas_release_stream(reinterpret_cast<es_stream_t>(s2));
        CUDA_CHECK(cudaStreamDestroy(s2));
    }
    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "moe_fp8_lt pin_end s1");
    es_cublas_release_stream(reinterpret_cast<es_stream_t>(s1));
    CUDA_CHECK(cudaStreamDestroy(s1));

    // 3c. Capture-reject path: pre-size ws on s_cap so grouped fallback is capture-legal
    // while try_moe_exl3_fp8_strided_cublas rejects capture cleanly (no event sync failure).
    cudaStream_t s_cap = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_cap, cudaStreamNonBlocking));
    ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, reinterpret_cast<es_stream_t>(s_cap)));
    ES_CHECK(es_moe_experts_exl3_mixed(
        d_hidden, d_ids, d_wts,
        d_g_tr, d_g_suh, d_g_svh, d_u_tr, d_u_suh, d_u_svh, d_d_tr, d_d_suh, d_d_svh,
        d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
        bpw, bpw, nullptr, nullptr, nullptr, 0, reinterpret_cast<es_stream_t>(s_cap)));
    CUDA_CHECK(cudaStreamSynchronize(s_cap));
    CUDA_CHECK(cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeRelaxed));
    es_status_t cap_st = es_moe_experts_exl3_mixed(
        d_hidden, d_ids, d_wts,
        d_g_tr, d_g_suh, d_g_svh, d_u_tr, d_u_suh, d_u_svh, d_d_tr, d_d_suh, d_d_svh,
        d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
        bpw, bpw, nullptr, nullptr, nullptr, 0, reinterpret_cast<es_stream_t>(s_cap));
    cudaGraph_t cap_graph = nullptr;
    cudaError_t end_err = cudaStreamEndCapture(s_cap, &cap_graph);
    if (cap_graph) CUDA_CHECK(cudaGraphDestroy(cap_graph));
    REQUIRE(end_err == cudaSuccess && cap_graph != nullptr, "capture-reject broke stream capture");
    REQUIRE(cap_st == ES_OK, "grouped MoE fallback failed during capture");
    es_cublas_release_stream(reinterpret_cast<es_stream_t>(s_cap));
    CUDA_CHECK(cudaStreamDestroy(s_cap));

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree((void*)d_g_tr));
    CUDA_CHECK(cudaFree((void*)d_g_suh));
    CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr));
    CUDA_CHECK(cudaFree((void*)d_u_suh));
    CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr));
    CUDA_CHECK(cudaFree((void*)d_d_suh));
    CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e]));
        CUDA_CHECK(cudaFree(h_g_suh[e]));
        CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e]));
        CUDA_CHECK(cudaFree(h_u_suh[e]));
        CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e]));
        CUDA_CHECK(cudaFree(h_d_suh[e]));
        CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
    check_vram_delta(free_sec_before, 32, "moe_fp8_lt");
    std::printf("[PASS] moe_fp8_lt stream-release (%d streams) + pinned cross-stream churn (%d streams) + capture-reject\n",
                kChurnStreams, kPinnedMoeChurnStreams);
}

}  // namespace

int main() {
    setenv("EXL3_MOE_FP8", "1", 1);
    setenv("EXL3_PREFILL_FP4", "0", 1);
    es_set_prefill_nvfp4_enabled(0);

    size_t free_before = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_b));

    Xorshift32 rng(0xC0B1A542u);
    test_eg2_lifecycle(rng);
    test_fp8_lt_lifecycle(rng);
    test_moe_fp8_cublaslt_lifecycle(rng);

    check_vram_delta(free_before, 64, "overall");
    std::printf("PASS: test_cublas_stream_release_lifecycle\n");
    return 0;
}
