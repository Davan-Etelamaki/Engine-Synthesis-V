// Scope: GPU proof for exported WP-10b KV/MoE C launchers:
//   es_kv_hot_cache_step_u32, es_kv_nvfp4_pack_row128 (72B & 76B),
//   es_kv_spec_splitk_attn_128 (SPEC_QT=8 + V_PAD=18 + max_w<=1e-7 V-skip),
//   and es_moe_lat8_dot_225bpw (realistic 256x2048 MoE shape).
// Targets: kernels/cuda/kv/qsa_trained_indexer.cu, kernels/cuda/moe/es_moe_bucket_lru.cu.
// Invariants: NaN poison + 256 B OOB canary intact, D2H readback parity vs FP64 oracle,
//   V-skip skips negligible rows, sabotage negative controls caught, roofline reported.
#include "es_kernels/kv_cache.h"
#include "es_kernels/moe.h"
#include "kv/index_photon/kv_cert_screen_internal.cuh"
#include "kv/index_photon/kv_hot_cache_internal.cuh"
#include "ops/core/ops_lat8_codec_internal.cuh"
#include "test_common.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    constexpr int32_t kCanaryF32 = 64;  // 64 * 4 B = 256 B head & tail canary
    constexpr float kCanaryVal = -98765.5f;

    // 1. es_kv_hot_cache_step_u32 (invalid-arg + pin/admit/promote/writeback DMA round-trip).
    bool ok_hot_inv = (es_kv_hot_cache_step_u32(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, 1, 1, 0, 0, 0, 0, 0, 0, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
                      (es_kv_hot_cache_step_u32(
        reinterpret_cast<uint32_t*>(0x10), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, reinterpret_cast<const uint32_t*>(0x10), 1, 1, -1, 0, 0, 0, 0, 0, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);
    constexpr int32_t kSets = 4;
    constexpr int32_t kPin = 2;
    constexpr int32_t kSlots = kPin + kSets * es_kv_hot::kAssocWays;
    constexpr uint32_t kVec4 = 8;
    uint32_t *d_tags = nullptr, *d_dirty = nullptr, *d_pbm = nullptr, *d_pblks = nullptr, *d_reqs = nullptr;
    int32_t *d_pcnt = nullptr, *d_pslots = nullptr, *d_oslots = nullptr, *d_oprom = nullptr;
    uint4 *d_src = nullptr, *h_mapped = nullptr, *d_mapped = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tags, kSlots * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dirty, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_pbm, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_pcnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pslots, 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pblks, 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_reqs, 2 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_oslots, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_oprom, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_src, kSlots * kVec4 * sizeof(uint4)));
    CUDA_CHECK(cudaHostAlloc(&h_mapped, kSlots * kVec4 * sizeof(uint4), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_mapped, h_mapped, 0));
    std::memset(h_mapped, 0, kSlots * kVec4 * sizeof(uint4));
    std::vector<uint4> h_src(kSlots * kVec4, make_uint4(0x11u, 0x22u, 0x33u, 0x44u));
    uint32_t h_reqs[2] = {1u, 9u};
    CUDA_CHECK(cudaMemsetAsync(d_tags, 0, kSlots * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_dirty, 0, sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_pbm, 0, sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_pcnt, 0, sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_reqs, h_reqs, sizeof(h_reqs), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * sizeof(uint4), cudaMemcpyHostToDevice, stream));
    ES_CHECK(es_kv_hot_cache_step_u32(
        d_tags, d_dirty, d_pbm, d_pcnt, d_pslots, d_pblks,
        reinterpret_cast<const uint32_t*>(d_src), reinterpret_cast<uint32_t*>(d_mapped),
        d_oslots, d_oprom, d_reqs, 2, kSets, kPin, 1, 1, 8, kVec4,
        es_kv_hot::kAdmitProtectDecode | es_kv_hot::kAdmitWritebackDmaFlag, reinterpret_cast<es_stream_t>(stream)));
    int32_t h_oslots[2] = {-1, -1}, h_oprom[2] = {-1, -1}, h_pcnt = -1;
    uint32_t h_dirty = 99u;
    CUDA_CHECK(cudaMemcpyAsync(h_oslots, d_oslots, sizeof(h_oslots), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_oprom, d_oprom, sizeof(h_oprom), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_pcnt, d_pcnt, sizeof(h_pcnt), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_dirty, d_dirty, sizeof(h_dirty), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool ok_hot = ok_hot_inv && (h_oslots[0] == 1) && (h_oslots[1] >= kPin) &&
                  (h_oprom[0] == 1) && (h_oprom[1] == 1) && (h_pcnt == 2) && (h_dirty == 0u) &&
                  (h_mapped[h_oslots[0] * kVec4].x == 0x11u);
    std::printf("[%s] wp10b_kv_hot_cache_step slots=[%d,%d] prom=[%d,%d] pcnt=%d dirty=%u\n",
                ok_hot ? "PASS" : "FAIL", h_oslots[0], h_oslots[1], h_oprom[0], h_oprom[1], h_pcnt, h_dirty);

    // 2. es_kv_nvfp4_pack_row128 (72 B key range [-2,2] and 76 B quiet-V range [-1e-3,1e-3]).
    constexpr int32_t kRows = 16;
    Xorshift32 rng(0x10B42u);
    std::vector<float> h_kv_key(kRows * 128);
    std::vector<float> h_kv_quiet(kRows * 128);
    fill_rand_f32(h_kv_key, rng, -2.0f, 2.0f);
    fill_rand_f32(h_kv_quiet, rng, -1e-3f, 1e-3f);
    float *d_kv_src = nullptr, *d_kv_dec = nullptr;
    void *d_pack72 = nullptr, *d_pack76 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kv_src, h_kv_key.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv_dec, (h_kv_key.size() + 2 * kCanaryF32) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pack72, kRows * sizeof(es_kv_cert::Nvfp4Key128)));
    CUDA_CHECK(cudaMalloc(&d_pack76, kRows * sizeof(es_kv_cert::Nvfp4ScaledRow128)));
    std::vector<float> h_dec_poison(h_kv_key.size() + 2 * kCanaryF32, NAN);
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        h_dec_poison[c] = kCanaryVal;
        h_dec_poison[kCanaryF32 + h_kv_key.size() + c] = kCanaryVal;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_kv_src, h_kv_key.data(), h_kv_key.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kv_dec, h_dec_poison.data(), h_dec_poison.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    ES_CHECK(es_kv_nvfp4_pack_row128(d_kv_src, d_pack72, d_kv_dec + kCanaryF32, kRows, 0, reinterpret_cast<es_stream_t>(stream)));
    std::vector<float> h_dec72(h_dec_poison.size());
    CUDA_CHECK(cudaMemcpyAsync(h_dec72.data(), d_kv_dec, h_dec72.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kv_src, h_kv_quiet.data(), h_kv_quiet.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kv_dec, h_dec_poison.data(), h_dec_poison.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    ES_CHECK(es_kv_nvfp4_pack_row128(d_kv_src, d_pack76, d_kv_dec + kCanaryF32, kRows, 1, reinterpret_cast<es_stream_t>(stream)));
    std::vector<float> h_dec76(h_dec_poison.size());
    CUDA_CHECK(cudaMemcpyAsync(h_dec76.data(), d_kv_dec, h_dec76.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double n72 = 0.0, d72 = 0.0, n76 = 0.0, d76 = 0.0;
    bool c_pack_ok = true;
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        if (h_dec72[c] != kCanaryVal || h_dec72[kCanaryF32 + h_kv_key.size() + c] != kCanaryVal ||
            h_dec76[c] != kCanaryVal || h_dec76[kCanaryF32 + h_kv_quiet.size() + c] != kCanaryVal) {
            c_pack_ok = false;
        }
    }
    for (size_t i = 0; i < h_kv_key.size(); ++i) {
        double a = h_dec72[kCanaryF32 + i] - h_kv_key[i];
        double b = h_dec76[kCanaryF32 + i] - h_kv_quiet[i];
        n72 += a * a;
        d72 += static_cast<double>(h_kv_key[i]) * h_kv_key[i];
        n76 += b * b;
        d76 += static_cast<double>(h_kv_quiet[i]) * h_kv_quiet[i];
    }
    double r72 = std::sqrt(n72 / (d72 + 1e-24));
    double r76 = std::sqrt(n76 / (d76 + 1e-24));
    bool ok_pack = c_pack_ok && (r72 < 0.2) && (r76 < 0.2);
    std::printf("[%s] wp10b_kv_nvfp4_pack rel72=%.4f rel76=%.4f canary=%d\n",
                ok_pack ? "PASS" : "FAIL", r72, r76, c_pack_ok ? 1 : 0);

    // 3. es_kv_spec_splitk_attn_128 (SPEC_QT=8 + V_PAD=18 + max_w<=1e-7 V-skip vs FP64 oracle).
    constexpr int32_t kBlks = 16;
    constexpr int32_t kBtok = 4;
    constexpr int32_t kToks = kBlks * kBtok;
    std::vector<float> h_q(128, 0.25f), h_k(kToks * 128, 0.0f), h_v(kToks * 128, 1.0f);
    for (int32_t d = 0; d < 128; ++d) {
        h_k[d] = 1.0f;            // token 0: score = 32.0 (dominant)
        h_v[d] = 2.0f + 0.01f * d;
        h_k[128 + d] = -1.0f;     // token 1: score = -32.0 (diff = -64 <= -16.118 -> skipped)
        h_v[128 + d] = 999.0f;
    }
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out_full = nullptr, *d_out_skip = nullptr;
    int32_t* d_vskip = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_full, (128 + 2 * kCanaryF32) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_skip, (128 + 2 * kCanaryF32) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vskip, sizeof(int32_t)));
    std::vector<float> h_out_poison(128 + 2 * kCanaryF32, NAN);
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        h_out_poison[c] = kCanaryVal;
        h_out_poison[kCanaryF32 + 128 + c] = kCanaryVal;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), 128 * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_out_full, h_out_poison.data(), h_out_poison.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_out_skip, h_out_poison.data(), h_out_poison.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    bool ok_sk_inv =
        (es_kv_spec_splitk_attn_128(d_q, d_k, d_v, d_out_full + kCanaryF32, d_vskip, kBlks, kBtok, 3, 1.0f, 1, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_kv_spec_splitk_attn_128(d_q, d_k, d_v, d_out_full + kCanaryF32, d_vskip, kBlks, kBtok, 2048, 1.0f, 1, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_kv_spec_splitk_attn_128(d_q, d_k, d_v, d_out_full + kCanaryF32, d_vskip, kBlks, 0, 4, 1.0f, 1, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_kv_spec_splitk_attn_128(d_q, d_k, d_v, d_out_full + kCanaryF32, nullptr, kBlks, kBtok, 4, 1.0f, 0, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_kv_spec_splitk_attn_128(d_q, d_k, d_v, d_out_skip + kCanaryF32, d_vskip, kBlks, kBtok, 4, 1.0f, 1, reinterpret_cast<es_stream_t>(stream)));
    std::vector<float> h_full(h_out_poison.size()), h_skip(h_out_poison.size());
    int32_t h_vskip = 0;
    CUDA_CHECK(cudaMemcpyAsync(h_full.data(), d_out_full, h_full.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_skip.data(), d_out_skip, h_skip.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_vskip, d_vskip, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Independent FP64 CPU attention reference oracle.
    std::vector<double> ref_scores(kToks, 0.0);
    double ref_m = -1e300;
    for (int32_t tok = 0; tok < kToks; ++tok) {
        double s = 0.0;
        for (int32_t d = 0; d < 128; ++d) {
            s += static_cast<double>(h_q[d]) * static_cast<double>(h_k[tok * 128 + d]);
        }
        ref_scores[tok] = s;
        if (s > ref_m) ref_m = s;
    }
    double ref_den = 0.0;
    std::vector<double> ref_o(128, 0.0);
    for (int32_t tok = 0; tok < kToks; ++tok) {
        const double w = std::exp(ref_scores[tok] - ref_m);
        ref_den += w;
        for (int32_t d = 0; d < 128; ++d) {
            ref_o[d] += w * static_cast<double>(h_v[tok * 128 + d]);
        }
    }
    for (int32_t d = 0; d < 128; ++d) ref_o[d] /= ref_den;
    bool c_sk_ok = true;
    double full_err = 0.0;
    double skip_err = 0.0;
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        if (h_skip[c] != kCanaryVal || h_skip[kCanaryF32 + 128 + c] != kCanaryVal ||
            h_full[c] != kCanaryVal || h_full[kCanaryF32 + 128 + c] != kCanaryVal) {
            c_sk_ok = false;
        }
    }
    for (int32_t d = 0; d < 128; ++d) {
        double ef = std::fabs(static_cast<double>(h_full[kCanaryF32 + d]) - ref_o[d]);
        double es = std::fabs(static_cast<double>(h_skip[kCanaryF32 + d]) - ref_o[d]);
        if (ef > full_err) full_err = ef;
        if (es > skip_err) skip_err = es;
    }
    bool ok_sk = ok_sk_inv && c_sk_ok && (h_vskip > 0) && (full_err < 1e-5) && (skip_err < 1e-5);
    std::printf("[%s] wp10b_kv_spec_splitk_attn full_err=%.3e skip_err=%.3e v_skipped=%d canary=%d inv=%d\n",
                ok_sk ? "PASS" : "FAIL", full_err, skip_err, h_vskip, c_sk_ok ? 1 : 0, ok_sk_inv ? 1 : 0);

    // 4. es_moe_lat8_dot_225bpw at realistic MoE dims (out_rows=256, n_blocks=32 -> hidden_dim=2048).
    constexpr int32_t kMoeRows = 256;
    constexpr int32_t kMoeBlks = 32;
    std::vector<uint32_t> h_lut;
    const int32_t z0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int32_t p1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const int32_t n1[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    const int32_t d2[8] = {2, 2, 0, 0, 0, 0, 0, 0};
    h_lut.push_back(es_lat8::pack_lut32_8(z0));
    h_lut.push_back(es_lat8::pack_lut32_8(p1));
    h_lut.push_back(es_lat8::pack_lut32_8(n1));
    h_lut.push_back(es_lat8::pack_lut32_8(d2));
    std::vector<es_lat8::EsLat8Block64> h_blks(kMoeRows * kMoeBlks);
    for (int32_t r = 0; r < kMoeRows; ++r) {
        for (int32_t b = 0; b < kMoeBlks; ++b) {
            for (int g = 0; g < 8; ++g) h_blks[r * kMoeBlks + b].codes[g] = static_cast<uint16_t>((r + b + g) & 3);
            h_blks[r * kMoeBlks + b].scale_f16_bits = __half_as_ushort(f32_to_f16(0.25f));
        }
    }
    std::vector<float> h_x(kMoeBlks * 64);
    fill_rand_f32(h_x, rng, -1.0f, 1.0f);
    std::vector<double> ref_y(kMoeRows, 0.0);
    for (int32_t r = 0; r < kMoeRows; ++r) {
        double acc = 0.0;
        for (int32_t b = 0; b < kMoeBlks; ++b) {
            for (int g = 0; g < 8; ++g) {
                uint32_t w = h_lut[h_blks[r * kMoeBlks + b].codes[g]];
                for (int i = 0; i < 8; ++i) {
                    acc += static_cast<double>(es_lat8::unpack_lut32_coord(w, i)) * 0.25 *
                           static_cast<double>(h_x[b * 64 + g * 8 + i]);
                }
            }
        }
        ref_y[r] = acc;
    }
    void* d_blks = nullptr;
    uint32_t* d_lut = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_blks, h_blks.size() * sizeof(es_lat8::EsLat8Block64)));
    CUDA_CHECK(cudaMalloc(&d_lut, h_lut.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, (kMoeRows + 2 * kCanaryF32) * sizeof(float)));
    std::vector<float> h_y_poison(kMoeRows + 2 * kCanaryF32, NAN);
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        h_y_poison[c] = kCanaryVal;
        h_y_poison[kCanaryF32 + kMoeRows + c] = kCanaryVal;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_blks, h_blks.data(), h_blks.size() * sizeof(es_lat8::EsLat8Block64), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_lut, h_lut.data(), h_lut.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_y, h_y_poison.data(), h_y_poison.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    ES_CHECK(es_moe_lat8_dot_225bpw(d_blks, d_lut, static_cast<uint32_t>(h_lut.size()), d_x, d_y + kCanaryF32, kMoeRows, kMoeBlks, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    std::vector<float> h_y(h_y_poison.size());
    CUDA_CHECK(cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float moe_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&moe_ms, ev0, ev1));
    double moe_bytes = static_cast<double>(h_blks.size() * sizeof(es_lat8::EsLat8Block64) + h_x.size() * sizeof(float) + kMoeRows * sizeof(float));
    double moe_gbps = (moe_ms > 0.0f) ? (moe_bytes / (static_cast<double>(moe_ms) * 1.0e6)) : 0.0;
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    bool c_moe_ok = true;
    double moe_err = 0.0;
    for (int32_t c = 0; c < kCanaryF32; ++c) {
        if (h_y[c] != kCanaryVal || h_y[kCanaryF32 + kMoeRows + c] != kCanaryVal) c_moe_ok = false;
    }
    for (int32_t r = 0; r < kMoeRows; ++r) {
        double e = std::fabs(static_cast<double>(h_y[kCanaryF32 + r]) - ref_y[r]);
        if (!std::isfinite(h_y[kCanaryF32 + r])) moe_err = INFINITY;
        else if (e > moe_err) moe_err = e;
    }
    // Real GPU sabotage: upload corrupted lut[1], run kernel on GPU, assert sab_err > 1e-2 vs ref_y.
    std::vector<uint32_t> h_lut_sab = h_lut;
    h_lut_sab[1] ^= 0x000000FFu;
    CUDA_CHECK(cudaMemcpyAsync(d_lut, h_lut_sab.data(), h_lut_sab.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    ES_CHECK(es_moe_lat8_dot_225bpw(d_blks, d_lut, static_cast<uint32_t>(h_lut_sab.size()), d_x, d_y + kCanaryF32, kMoeRows, kMoeBlks, reinterpret_cast<es_stream_t>(stream)));
    std::vector<float> h_y_sab(h_y_poison.size());
    CUDA_CHECK(cudaMemcpyAsync(h_y_sab.data(), d_y, h_y_sab.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double sab_err = 0.0;
    for (int32_t r = 0; r < kMoeRows; ++r) {
        double e = std::fabs(static_cast<double>(h_y_sab[kCanaryF32 + r]) - ref_y[r]);
        if (!std::isfinite(h_y_sab[kCanaryF32 + r])) {
            sab_err = INFINITY;
            break;
        }
        if (e > sab_err) sab_err = e;
    }
    bool sabotage_ok = (sab_err > 1e-2);
    bool ok_moe = c_moe_ok && (moe_err < 1e-4) && sabotage_ok;
    std::printf("[%s] wp10b_moe_lat8_256x2048 err=%.3e sab_err=%.3e canary=%d sabotage=%d roofline_ms=%.4f roofline_gbps=%.2f\n",
                ok_moe ? "PASS" : "FAIL", moe_err, sab_err, c_moe_ok ? 1 : 0, sabotage_ok ? 1 : 0, moe_ms, moe_gbps);

    es_internal::es_run_stream_cleanups(stream);
    CUDA_CHECK(cudaFree(d_blks));
    CUDA_CHECK(cudaFree(d_lut));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out_full));
    CUDA_CHECK(cudaFree(d_out_skip));
    CUDA_CHECK(cudaFree(d_vskip));
    CUDA_CHECK(cudaFree(d_kv_src));
    CUDA_CHECK(cudaFree(d_kv_dec));
    CUDA_CHECK(cudaFree(d_pack72));
    CUDA_CHECK(cudaFree(d_pack76));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFreeHost(h_mapped));
    CUDA_CHECK(cudaFree(d_tags));
    CUDA_CHECK(cudaFree(d_dirty));
    CUDA_CHECK(cudaFree(d_pbm));
    CUDA_CHECK(cudaFree(d_pcnt));
    CUDA_CHECK(cudaFree(d_pslots));
    CUDA_CHECK(cudaFree(d_pblks));
    CUDA_CHECK(cudaFree(d_reqs));
    CUDA_CHECK(cudaFree(d_oslots));
    CUDA_CHECK(cudaFree(d_oprom));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return (ok_hot && ok_pack && ok_sk && ok_moe) ? 0 : 1;
}
