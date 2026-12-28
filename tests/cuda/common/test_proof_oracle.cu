// Scope: Host + GPU proof for shared es_proof_oracle.cuh helpers (A2-K9).
// Targets: tests/cuda/common/es_proof_oracle.cuh (incl. l2_flush_256mb).
// Invariants: dtype-aware poison lands, 256 B canary intact, first-byte diff exact,
//   all-zero collapse rejected (sabotage), negative-inf allowed only when flagged,
//   SHA-256 matches ABC, l2_flush_256mb CUDA event timing & bandwidth reported.
#include "es_proof_oracle.cuh"
#include "test_common.cuh"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    std::vector<float> vf(16, 1.0f);
    std::vector<half> vh(16);
    std::vector<__nv_bfloat16> vb(16);
    std::vector<int32_t> vi(16, 7);
    std::vector<uint32_t> vu(16, 7u);
    std::vector<uint8_t> vo(16, 0u);
    es_proof::poison_output_f32(vf);
    es_proof::poison_output_f16(vh);
    es_proof::poison_output_bf16(vb);
    es_proof::poison_output_i32(vi);
    es_proof::poison_output_u32(vu);
    es_proof::poison_output_bool(vo);

    uint16_t hbits = 0;
    uint16_t bbits = 0;
    std::memcpy(&hbits, &vh[0], sizeof(hbits));
    std::memcpy(&bbits, &vb[0], sizeof(bbits));
    bool poison_ok = std::isnan(vf[0]) && (hbits == 0x7E00u) && (bbits == 0x7FC0u) &&
                     (vi[0] == INT32_MIN) && (vu[0] == UINT32_MAX) && (vo[0] == 0xA5u);
    assert(std::isnan(vf[0]));
    assert(hbits == 0x7E00u);
    assert(bbits == 0x7FC0u);
    assert(vi[0] == INT32_MIN);
    assert(vu[0] == UINT32_MAX);
    assert(vo[0] == 0xA5u);

    std::vector<float> ref = {1.0f, -INFINITY, 3.0f, 4.0f};
    std::vector<float> good = {1.0f, -INFINITY, 3.0f, 4.0f};
    std::vector<float> zero(4, 0.0f);
    std::vector<float> bad = {1.0f, -INFINITY, 3.5f, 4.0f};

    auto r_good = es_proof::compare_f32_chunked(good.data(), ref.data(), 4, 1e-6, true, true);
    auto r_ninf_rej = es_proof::compare_f32_chunked(good.data(), ref.data(), 4, 1e-6, false, true);
    auto r_zero_sab = es_proof::compare_f32_chunked(zero.data(), ref.data(), 4, 1e-6, true, true);
    auto r_bad_sab = es_proof::compare_f32_chunked(bad.data(), ref.data(), 4, 1e-6, true, true);
    assert(r_good.ok && r_good.max_abs == 0.0);
    assert(!r_ninf_rej.ok && !std::isfinite(r_ninf_rej.max_abs));
    assert(!r_zero_sab.ok && r_zero_sab.all_zero_collapse);
    assert(!r_bad_sab.ok && r_bad_sab.first_bad_idx == 2u);
    assert(r_bad_sab.first_bad_byte >= 2u * sizeof(float) &&
           r_bad_sab.first_bad_byte < 3u * sizeof(float) &&
           r_bad_sab.got_byte != r_bad_sab.ref_byte);

    char hex[65];
    es_proof::sha256_hex("abc", 3, hex);
    const char* expect_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    bool sha_ok = (std::strcmp(hex, expect_abc) == 0);
    assert(sha_ok);

    bool sabotage_ok = (!r_zero_sab.ok && r_zero_sab.all_zero_collapse) &&
                       (!r_bad_sab.ok && r_bad_sab.first_bad_idx == 2u);
    assert(sabotage_ok);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Verify live 256 B pre/post device canaries across GPU memset + l2_flush_256mb.
    constexpr size_t kCanBytes = 256u;
    constexpr size_t kMidBytes = 64u;
    constexpr size_t kTotBytes = kCanBytes + kMidBytes + kCanBytes;
    constexpr uint8_t kCanByte = 0xA5u;
    std::vector<uint8_t> h_can_in(kTotBytes, kCanByte);
    std::vector<uint8_t> h_can_out(kTotBytes, 0x00u);
    uint8_t* d_can = nullptr;
    CUDA_CHECK(cudaMalloc(&d_can, kTotBytes));
    CUDA_CHECK(cudaMemcpyAsync(d_can, h_can_in.data(), kTotBytes, cudaMemcpyHostToDevice, stream));
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const size_t bytes_moved = 256u * 1024u * 1024u;
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    CUDA_CHECK(cudaMemsetAsync(d_can + kCanBytes, 0, kMidBytes, stream));
    CUDA_CHECK(es_proof::l2_flush_256mb(stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_can_out.data(), d_can, kTotBytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool canary_ok = true;
    for (size_t i = 0; i < kCanBytes; ++i) {
        if (h_can_out[i] != kCanByte || h_can_out[kCanBytes + kMidBytes + i] != kCanByte) {
            canary_ok = false;
            break;
        }
    }
    for (size_t i = 0; i < kMidBytes; ++i) {
        if (h_can_out[kCanBytes + i] != 0u) {
            canary_ok = false;
            break;
        }
    }
    assert(canary_ok);
    CUDA_CHECK(cudaFree(d_can));
    float flush_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&flush_ms, ev0, ev1));
    const double gb_s = (flush_ms > 0.0f) ? (static_cast<double>(bytes_moved) / (flush_ms * 1e6)) : 0.0;
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));

    bool ok = poison_ok && canary_ok && r_good.ok && !r_ninf_rej.ok &&
              sabotage_ok &&
              (r_bad_sab.first_bad_byte >= 2u * sizeof(float)) &&
              (r_bad_sab.first_bad_byte < 3u * sizeof(float)) &&
              (r_bad_sab.got_byte != r_bad_sab.ref_byte) && sha_ok;

    std::printf("[%s] proof_oracle poison=%d canary=%d good=%d ninf_rej=%d sabotage=%d bad_idx=%zu bad_byte=%zu sha=%d bytes=%zu roofline_ms=%.3f gb/s=%.1f\n",
                ok ? "PASS" : "FAIL",
                poison_ok ? 1 : 0, canary_ok ? 1 : 0, r_good.ok ? 1 : 0, (!r_ninf_rej.ok) ? 1 : 0,
                sabotage_ok ? 1 : 0, r_bad_sab.first_bad_idx,
                r_bad_sab.first_bad_byte, sha_ok ? 1 : 0, bytes_moved, flush_ms, gb_s);
    return ok ? 0 : 1;
}
