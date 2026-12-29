// Scope: Multi-block/multi-warp GPU proof for opt-in 2.25 bpw 8-coord lattice codec
//   (EsLat8Block64) and packed lut32 BFE.S32 decoder.
// Targets: kernels/cuda/ops/ops_lat8_codec_internal.cuh.
// Invariants: sizeof==18 (2.25 bpw), multi-block/multi-warp decode and dot parity vs
//   CPU FP64 oracle, valid scaled lattice point check, NaN/Inf scale clamped to 0.0f
//   on NaN-poisoned outputs, OOB canaries intact, real GPU re-run sabotage detected.
#include "ops/core/ops_lat8_codec_internal.cuh"
#include "test_common.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

__global__ void test_lat8_decode_and_dot_kernel(
    const es_lat8::EsLat8Block64* blks,
    const es_lat8::EsLat8Block64* blks_nan,
    int32_t n_blocks,
    const uint32_t* lut32,
    uint32_t lut_size,
    const float* x_f32,
    float* out_dec,
    float* out_nan_dec,
    float* out_dots,
    int32_t* out_valid_cnt)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (idx == 0) {
        int32_t vc = 0;
        for (uint32_t i = 0; i < lut_size; ++i) {
            if (es_lat8::is_valid_scaled_point(lut32[i])) ++vc;
        }
        *out_valid_cnt = vc;
    }
    if (idx >= n_blocks) return;
    const size_t off = static_cast<size_t>(idx) * es_lat8::kBlockWeights;
    es_lat8::decode_block64_f32(blks + idx, lut32, lut_size, out_dec + off);
    es_lat8::decode_block64_f32(blks_nan + idx, lut32, lut_size, out_nan_dec + off);
    out_dots[idx] = es_lat8::dot_block64_lut32(blks + idx, lut32, lut_size, x_f32 + off);
}

}  // namespace

int main() {
    // Build a deterministic 8-entry valid scaled lattice lut32 codebook (all pass parity/sum/norm).
    std::vector<uint32_t> h_lut;
    const int32_t zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    h_lut.push_back(es_lat8::pack_lut32_8(zero));
    const int32_t half_pos[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    h_lut.push_back(es_lat8::pack_lut32_8(half_pos));
    const int32_t half_neg[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    h_lut.push_back(es_lat8::pack_lut32_8(half_neg));
    const int32_t d8_pairs[5][8] = {
        {2, 2, 0, 0, 0, 0, 0, 0},
        {-2, 2, 0, 0, 0, 0, 0, 0},
        {0, 0, 2, -2, 0, 0, 0, 0},
        {0, 0, 0, 0, 2, 2, 0, 0},
        {0, 0, 0, 0, 0, 0, -2, -2}
    };
    for (int i = 0; i < 5; ++i) {
        h_lut.push_back(es_lat8::pack_lut32_8(d8_pairs[i]));
    }
    const int32_t invalid_pt[8] = {1, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t invalid_word = es_lat8::pack_lut32_8(invalid_pt);
    const bool invalid_rejected = !es_lat8::is_valid_scaled_point(invalid_word);

    // Multi-block, multi-warp batch: 4 blocks x 32 threads = 128 EsLat8Block64 blocks (8192 weights).
    constexpr int32_t kGrid = 4;
    constexpr int32_t kBlock = 32;
    constexpr int32_t kNumBlocks = kGrid * kBlock;
    constexpr size_t kTotalWeights = static_cast<size_t>(kNumBlocks) * es_lat8::kBlockWeights;
    constexpr int32_t kCanaryF32 = 64;  // 256 B head & tail canary
    constexpr float kCanary = -654321.5f;
    const float scales[4] = {0.25f, 0.5f, 0.75f, 1.0f};

    std::vector<es_lat8::EsLat8Block64> h_blks(kNumBlocks);
    std::vector<es_lat8::EsLat8Block64> h_blks_nan(kNumBlocks);
    std::vector<float> h_x(kTotalWeights);
    for (int32_t b = 0; b < kNumBlocks; ++b) {
        for (int g = 0; g < es_lat8::kGroupsPerBlock; ++g) {
            h_blks[b].codes[g] = static_cast<uint16_t>((b + g) % static_cast<int32_t>(h_lut.size()));
        }
        h_blks[b].scale_f16_bits = __half_as_ushort(f32_to_f16(scales[b & 3]));
        h_blks_nan[b] = h_blks[b];
        h_blks_nan[b].scale_f16_bits = 0x7E00u;  // FP16 NaN
        for (int i = 0; i < es_lat8::kBlockWeights; ++i) {
            h_x[static_cast<size_t>(b) * es_lat8::kBlockWeights + i] =
                0.25f * static_cast<float>(((b + i) % 7) - 3);
        }
    }

    // Independent FP64 CPU oracle.
    std::vector<double> ref_dec(kTotalWeights, 0.0);
    std::vector<double> ref_dots(kNumBlocks, 0.0);
    for (int32_t b = 0; b < kNumBlocks; ++b) {
        const double sc = static_cast<double>(scales[b & 3]);
        double acc = 0.0;
        for (int g = 0; g < es_lat8::kGroupsPerBlock; ++g) {
            const uint32_t w = h_lut[h_blks[b].codes[g]];
            for (int i = 0; i < es_lat8::kCoordsPerGroup; ++i) {
                const size_t idx = static_cast<size_t>(b) * es_lat8::kBlockWeights +
                                   static_cast<size_t>(g) * es_lat8::kCoordsPerGroup + i;
                const double v = static_cast<double>(es_lat8::unpack_lut32_coord(w, i)) * sc;
                ref_dec[idx] = v;
                acc += v * static_cast<double>(h_x[idx]);
            }
        }
        ref_dots[b] = acc;
    }

    es_lat8::EsLat8Block64 *d_blks = nullptr, *d_blks_nan = nullptr;
    uint32_t* d_lut = nullptr;
    float *d_x = nullptr, *d_dec = nullptr, *d_nan_dec = nullptr, *d_dots = nullptr;
    int32_t* d_vc = nullptr;
    const size_t dec_span = kTotalWeights + 2u * kCanaryF32;
    const size_t dot_span = static_cast<size_t>(kNumBlocks) + 2u * kCanaryF32;
    CUDA_CHECK(cudaMalloc(&d_blks, h_blks.size() * sizeof(es_lat8::EsLat8Block64)));
    CUDA_CHECK(cudaMalloc(&d_blks_nan, h_blks_nan.size() * sizeof(es_lat8::EsLat8Block64)));
    CUDA_CHECK(cudaMalloc(&d_lut, h_lut.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dec, dec_span * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nan_dec, dec_span * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots, dot_span * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vc, sizeof(int32_t)));

    std::vector<float> h_dec_poison(dec_span, NAN);
    std::vector<float> h_dot_poison(dot_span, NAN);
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        h_dec_poison[c] = kCanary;
        h_dec_poison[kCanaryF32 + kTotalWeights + c] = kCanary;
        h_dot_poison[c] = kCanary;
        h_dot_poison[kCanaryF32 + kNumBlocks + c] = kCanary;
    }
    CUDA_CHECK(cudaMemcpy(d_dec, h_dec_poison.data(), dec_span * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nan_dec, h_dec_poison.data(), dec_span * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dots, h_dot_poison.data(), dot_span * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blks, h_blks.data(), h_blks.size() * sizeof(es_lat8::EsLat8Block64), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blks_nan, h_blks_nan.data(), h_blks_nan.size() * sizeof(es_lat8::EsLat8Block64), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lut, h_lut.data(), h_lut.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start));
    test_lat8_decode_and_dot_kernel<<<kGrid, kBlock>>>(
        d_blks, d_blks_nan, kNumBlocks, d_lut, static_cast<uint32_t>(h_lut.size()),
        d_x, d_dec + kCanaryF32, d_nan_dec + kCanaryF32, d_dots + kCanaryF32, d_vc);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    float codec_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&codec_ms, ev_start, ev_stop));
    const double codec_bytes = static_cast<double>(
        h_blks.size() * sizeof(es_lat8::EsLat8Block64) * 2u +
        h_lut.size() * sizeof(uint32_t) +
        (kTotalWeights * 3u + static_cast<size_t>(kNumBlocks)) * sizeof(float));
    const double codec_gbps = (codec_ms > 0.0f) ? (codec_bytes / (static_cast<double>(codec_ms) * 1.0e6)) : 0.0;
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    std::vector<float> h_dec(dec_span), h_nan_dec(dec_span), h_dots(dot_span);
    int32_t h_vc = 0;
    CUDA_CHECK(cudaMemcpy(h_dec.data(), d_dec, dec_span * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nan_dec.data(), d_nan_dec, dec_span * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dots.data(), d_dots, dot_span * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_vc, d_vc, sizeof(int32_t), cudaMemcpyDeviceToHost));

    double max_dec_err = 0.0;
    double max_dot_err = 0.0;
    bool nan_clamped = true;
    bool canary_ok = true;
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        if (h_dec[c] != kCanary || h_dec[kCanaryF32 + kTotalWeights + c] != kCanary ||
            h_nan_dec[c] != kCanary || h_nan_dec[kCanaryF32 + kTotalWeights + c] != kCanary ||
            h_dots[c] != kCanary || h_dots[kCanaryF32 + kNumBlocks + c] != kCanary) {
            canary_ok = false;
        }
    }
    for (size_t i = 0; i < kTotalWeights; ++i) {
        const float got = h_dec[kCanaryF32 + i];
        if (!std::isfinite(got)) {
            max_dec_err = INFINITY;
        } else {
            const double d = std::fabs(static_cast<double>(got) - ref_dec[i]);
            if (d > max_dec_err) max_dec_err = d;
        }
        if (h_nan_dec[kCanaryF32 + i] != 0.0f) nan_clamped = false;
    }
    for (int32_t b = 0; b < kNumBlocks; ++b) {
        const float got = h_dots[kCanaryF32 + b];
        if (!std::isfinite(got)) {
            max_dot_err = INFINITY;
        } else {
            const double d = std::fabs(static_cast<double>(got) - ref_dots[b]);
            if (d > max_dot_err) max_dot_err = d;
        }
    }

    // Real GPU sabotage arm: corrupt lut32[1], re-poison outputs, re-run kernel on GPU.
    std::vector<uint32_t> h_lut_sab = h_lut;
    h_lut_sab[1] ^= 0x0000000Fu;
    CUDA_CHECK(cudaMemcpy(d_lut, h_lut_sab.data(), h_lut_sab.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec, h_dec_poison.data(), dec_span * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dots, h_dot_poison.data(), dot_span * sizeof(float), cudaMemcpyHostToDevice));
    test_lat8_decode_and_dot_kernel<<<kGrid, kBlock>>>(
        d_blks, d_blks_nan, kNumBlocks, d_lut, static_cast<uint32_t>(h_lut_sab.size()),
        d_x, d_dec + kCanaryF32, d_nan_dec + kCanaryF32, d_dots + kCanaryF32, d_vc);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_dec_sab(dec_span), h_dots_sab(dot_span);
    CUDA_CHECK(cudaMemcpy(h_dec_sab.data(), d_dec, dec_span * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dots_sab.data(), d_dots, dot_span * sizeof(float), cudaMemcpyDeviceToHost));
    double sab_dec_err = 0.0;
    double sab_dot_err = 0.0;
    for (size_t i = 0; i < kTotalWeights; ++i) {
        const double d = std::fabs(static_cast<double>(h_dec_sab[kCanaryF32 + i]) - ref_dec[i]);
        if (!std::isfinite(d)) {
            sab_dec_err = INFINITY;
            break;
        }
        if (d > sab_dec_err) sab_dec_err = d;
    }
    for (int32_t b = 0; b < kNumBlocks; ++b) {
        const double d = std::fabs(static_cast<double>(h_dots_sab[kCanaryF32 + b]) - ref_dots[b]);
        if (!std::isfinite(d)) {
            sab_dot_err = INFINITY;
            break;
        }
        if (d > sab_dot_err) sab_dot_err = d;
    }
    const bool sabotage_ok = (sab_dec_err > 1e-2) && (sab_dot_err > 1e-2);
    const bool ok = (sizeof(es_lat8::EsLat8Block64) == 18) && invalid_rejected &&
                    (h_vc == static_cast<int32_t>(h_lut.size())) &&
                    (max_dec_err < 1e-6) && (max_dot_err < 1e-6) &&
                    nan_clamped && canary_ok && sabotage_ok;
    std::printf("[%s] lat8_225bpw_lut32 blocks=%d grid=%dx%d sizeof=%zu valid=%d/%zu dec_err=%.3e dot_err=%.3e nan_zero=%d canary=%d inv_rej=%d sab_dec_err=%.3e sab_dot_err=%.3e roofline_ms=%.4f roofline_gbps=%.2f\n",
                ok ? "PASS" : "FAIL", kNumBlocks, kGrid, kBlock,
                sizeof(es_lat8::EsLat8Block64), h_vc, h_lut.size(),
                max_dec_err, max_dot_err, nan_clamped ? 1 : 0, canary_ok ? 1 : 0,
                invalid_rejected ? 1 : 0, sab_dec_err, sab_dot_err, codec_ms, codec_gbps);

    CUDA_CHECK(cudaFree(d_blks));
    CUDA_CHECK(cudaFree(d_blks_nan));
    CUDA_CHECK(cudaFree(d_lut));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_dec));
    CUDA_CHECK(cudaFree(d_nan_dec));
    CUDA_CHECK(cudaFree(d_dots));
    CUDA_CHECK(cudaFree(d_vc));
    return ok ? 0 : 1;
}
