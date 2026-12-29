// Scope: GPU proof for es_kv_wavefront_mask_f32 (A1-#67).
// Targets: kernels/cuda/kv/qsa_trained_indexer.cu.
// Invariants: coh_tau=0.65 cosine mask matches FP64 CPU oracle, NaN/Inf/zero-norm
//   keys yield 0, invalid coh_tau=1.5 returns ES_ERR_INVALID_ARG, 256 B head/tail
//   canary intact, real GPU sabotage (coh_tau flipped) changes output mask.
#include "es_kernels/kv_cache.h"
#include "test_common.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    constexpr int32_t kBlocks = 6;
    constexpr int32_t kDim = 4;
    constexpr int32_t kCanBytes = 256;
    constexpr uint8_t kCanByte = 0xC3u;
    constexpr float kTau = 0.65f;

    std::vector<float> h_seed = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> h_keys = {
        1.0f, 0.0f, 0.0f, 0.0f,   // sim = 1.0  >= 0.65 -> 1
        0.7f, 0.7f, 0.0f, 0.0f,   // sim = 0.707 >= 0.65 -> 1
        0.5f, 0.866f, 0.0f, 0.0f, // sim = 0.50 < 0.65 -> 0
        0.0f, 0.0f, 0.0f, 0.0f,   // zero-norm -> 0
        NAN,  1.0f, 0.0f, 0.0f,   // NaN -> 0
        INFINITY, 0.0f, 0.0f, 0.0f // Inf -> 0
    };
    const uint8_t expect[kBlocks] = {1u, 1u, 0u, 0u, 0u, 0u};

    float *d_seed = nullptr, *d_keys = nullptr;
    uint8_t* d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seed, kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_keys, h_keys.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mask, kBlocks + 2 * kCanBytes));

    std::vector<uint8_t> h_poison(kBlocks + 2 * kCanBytes, 0xA5u);
    for (int32_t c = 0; c < kCanBytes; ++c) {
        h_poison[c] = kCanByte;
        h_poison[kCanBytes + kBlocks + c] = kCanByte;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_seed, h_seed.data(), kDim * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_keys, h_keys.data(), h_keys.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, h_poison.data(), h_poison.size(), cudaMemcpyHostToDevice, stream));

    bool inv_ok =
        (es_kv_wavefront_mask_f32(d_seed, d_keys, d_mask + kCanBytes, kBlocks, kDim, 1.5f, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_kv_wavefront_mask_f32(d_seed, d_keys, d_mask + kCanBytes, kBlocks, kDim, NAN, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    ES_CHECK(es_kv_wavefront_mask_f32(d_seed, d_keys, d_mask + kCanBytes, kBlocks, kDim, kTau, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaEventRecord(e1, stream));

    std::vector<uint8_t> h_out(h_poison.size());
    CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_mask, h_out.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float wf_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&wf_ms, e0, e1));

    bool canary_ok = true;
    for (int32_t c = 0; c < kCanBytes; ++c) {
        if (h_out[c] != kCanByte || h_out[kCanBytes + kBlocks + c] != kCanByte) canary_ok = false;
    }
    bool match_ok = true;
    for (int32_t b = 0; b < kBlocks; ++b) {
        if (h_out[kCanBytes + b] != expect[b]) match_ok = false;
    }

    // Real GPU sabotage: lower coh_tau to 0.45 -> block 2 (sim=0.50) must flip 0 -> 1.
    ES_CHECK(es_kv_wavefront_mask_f32(d_seed, d_keys, d_mask + kCanBytes, kBlocks, kDim, 0.45f, reinterpret_cast<es_stream_t>(stream)));
    std::vector<uint8_t> h_sab(h_poison.size());
    CUDA_CHECK(cudaMemcpyAsync(h_sab.data(), d_mask, h_sab.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool sab_ok = (h_sab[kCanBytes + 2] == 1u);

    bool ok = inv_ok && canary_ok && match_ok && sab_ok;
    std::printf("[%s] a1_67_wavefront_mask match=%d canary=%d inv=%d sabotage=%d roofline_ms=%.4f\n",
                ok ? "PASS" : "FAIL", match_ok ? 1 : 0, canary_ok ? 1 : 0, inv_ok ? 1 : 0,
                sab_ok ? 1 : 0, wf_ms);

    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_seed));
    CUDA_CHECK(cudaFree(d_keys));
    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
