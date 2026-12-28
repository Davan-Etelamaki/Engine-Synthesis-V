// Real-dim CUDA proof for Short-K sub-warp BF16 GEMV, SoA Q4_0/Q3 __dp4a GEMV,
// and branchless 2-bit ternary BF16-pair decode GEMV.
// Validates CPU FP64 oracle parity, Law 33 NaN poison + 256B OOB canaries,
// bsz=1 vs bsz>=2 parity, exhaustive 3-bit/ternary bit patterns, and roofline.

#include "es_kernels/es_gemv_moe_synth.h"
#include "test_common.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// Pack 32 signed 3-bit weights (in [-4..+3]) into 3 uint32_t words matching
// es_gemv_q3_soa_dp4a_f32 bit-striped layout.
void pack_q3_group(const int8_t* w32, uint32_t* out3) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    for (int i = 0; i < 16; ++i) {
        const uint32_t u = static_cast<uint32_t>(w32[i] + 4) & 7u;
        const int stripe = i >> 2;
        const int lane = i & 3;
        w0 |= ((u & 3u) << (lane * 8 + stripe * 2));
        w2 |= (((u >> 2) & 1u) << (lane * 8 + stripe));
    }
    for (int i = 0; i < 16; ++i) {
        const uint32_t u = static_cast<uint32_t>(w32[16 + i] + 4) & 7u;
        const int stripe = i >> 2;
        const int lane = i & 3;
        w1 |= ((u & 3u) << (lane * 8 + stripe * 2));
        w2 |= (((u >> 2) & 1u) << (lane * 8 + 4 + stripe));
    }
    out3[0] = w0;
    out3[1] = w1;
    out3[2] = w2;
}

void test_shortk_subwarp(const TestArgs& args, int& fails) {
    struct Case {
        const char* name;
        int32_t bsz;
        int32_t n_out;
        int32_t n_in;
    };
    const Case cases[] = {
        {"shortk_subwarp_b1_4096x128", 1, 4096, 128},
        {"shortk_subwarp_b4_4096x256", 4, 4096, 256},
        {"shortk_subwarp_b2_513x131_odd", 2, 513, 131},
    };
    Xorshift32 rng(0x51A01234u);

    for (const auto& c : cases) {
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(c.n_out) * c.n_in);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.bsz) * c.n_in);
        for (auto& v : h_w) v = f32_to_bf16(rng.next_f32(-0.75f, 0.75f));
        for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.75f, 0.75f));

        std::vector<float> h_ref(static_cast<size_t>(c.bsz) * c.n_out, 0.0f);
        parallel_for(c.n_out, [&](int32_t r) {
            for (int32_t b = 0; b < c.bsz; ++b) {
                double acc = 0.0;
                for (int32_t k = 0; k < c.n_in; ++k) {
                    acc += static_cast<double>(bf16_to_f32(h_w[static_cast<size_t>(r) * c.n_in + k])) *
                           static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>(b) * c.n_in + k]));
                }
                h_ref[static_cast<size_t>(b) * c.n_out + r] = static_cast<float>(acc);
            }
        });

        law33::GuardedBuf<__nv_bfloat16> d_w(h_w.size());
        law33::GuardedBuf<__nv_bfloat16> d_x(h_x.size());
        law33::GuardedBuf<float> d_out(h_ref.size());
        d_w.upload(h_w);
        d_x.upload(h_x);
        d_out.poison_and_verify(1);

        ES_CHECK(es_gemv_shortk_subwarp_f32(d_w.cptr(), d_x.cptr(), d_out.ptr(),
                                            c.bsz, c.n_out, c.n_in, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries(c.name) &&
                            d_w.verify_canaries("shortk_w") &&
                            d_x.verify_canaries("shortk_x");
        const auto h_got = d_out.download();
        const ErrStats err = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

        const double bytes = static_cast<double>(h_w.size() + h_x.size()) * 2.0 +
                             static_cast<double>(h_ref.size()) * 4.0;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_gemv_shortk_subwarp_f32(d_w.cptr(), d_x.cptr(), d_out.ptr(),
                                                c.bsz, c.n_out, c.n_in, nullptr));
        });
        const bool ok = can_ok && err.max_abs < 1e-4f && err.rel_l2 < 1e-5f;
        law33::report_roofline(c.name, ok, err.max_abs, err.rel_l2, rm, "subwarp_bf16", fails);
    }
}

void test_q4_soa_dp4a(const TestArgs& args, int& fails) {
    struct Case {
        const char* name;
        int32_t bsz;
        int32_t n_out;
        int32_t n_in;
    };
    const Case cases[] = {
        {"q4_soa_dp4a_b1_4096x4096", 1, 4096, 4096},
        {"q4_soa_dp4a_b4_1024x2048", 4, 1024, 2048},
    };
    Xorshift32 rng(0x940A5678u);

    for (const auto& c : cases) {
        const int32_t n_groups = c.n_in / 32;
        std::vector<uint8_t> h_qs(static_cast<size_t>(c.n_out) * (c.n_in / 2));
        std::vector<half> h_wd(static_cast<size_t>(c.n_out) * n_groups);
        std::vector<int8_t> h_xq(static_cast<size_t>(c.bsz) * c.n_in);
        std::vector<float> h_xd(static_cast<size_t>(c.bsz) * n_groups);

        for (auto& b : h_qs) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& d : h_wd) d = f32_to_f16(rng.next_f32(0.01f, 0.25f));
        for (auto& x : h_xq) {
            int32_t v = static_cast<int32_t>(rng.next_u32() % 255u) - 127;
            x = static_cast<int8_t>(v);
        }
        for (auto& d : h_xd) d = rng.next_f32(0.005f, 0.05f);

        std::vector<float> h_ref(static_cast<size_t>(c.bsz) * c.n_out, 0.0f);
        parallel_for(c.n_out, [&](int32_t r) {
            for (int32_t b = 0; b < c.bsz; ++b) {
                double acc = 0.0;
                for (int32_t g = 0; g < n_groups; ++g) {
                    const size_t qbase = (static_cast<size_t>(r) * n_groups + g) * 16u;
                    const size_t xbase = (static_cast<size_t>(b) * n_groups + g) * 32u;
                    int32_t dot = 0;
                    for (int32_t j = 0; j < 16; ++j) {
                        const uint8_t byte_v = h_qs[qbase + j];
                        const int32_t q_lo = static_cast<int32_t>(byte_v & 0x0Fu) - 8;
                        const int32_t q_hi = static_cast<int32_t>((byte_v >> 4) & 0x0Fu) - 8;
                        dot += q_lo * static_cast<int32_t>(h_xq[xbase + j]);
                        dot += q_hi * static_cast<int32_t>(h_xq[xbase + 16 + j]);
                    }
                    const double sc = static_cast<double>(f16_to_f32(h_wd[static_cast<size_t>(r) * n_groups + g])) *
                                      static_cast<double>(h_xd[static_cast<size_t>(b) * n_groups + g]);
                    acc += static_cast<double>(dot) * sc;
                }
                h_ref[static_cast<size_t>(b) * c.n_out + r] = static_cast<float>(acc);
            }
        });

        law33::GuardedBuf<uint8_t> d_qs(h_qs.size());
        law33::GuardedBuf<half> d_wd(h_wd.size());
        law33::GuardedBuf<int8_t> d_xq(h_xq.size());
        law33::GuardedBuf<float> d_xd(h_xd.size());
        law33::GuardedBuf<float> d_out(h_ref.size());
        d_qs.upload(h_qs);
        d_wd.upload(h_wd);
        d_xq.upload(h_xq);
        d_xd.upload(h_xd);
        d_out.poison_and_verify(2);

        ES_CHECK(es_gemv_q4_soa_dp4a_f32(d_qs.cptr(), d_wd.cptr(), d_xq.cptr(), d_xd.cptr(),
                                         d_out.ptr(), c.bsz, c.n_out, c.n_in, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries(c.name) && d_qs.verify_canaries("q4_qs");
        const auto h_got = d_out.download();
        const ErrStats err = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

        const double bytes = static_cast<double>(h_qs.size()) +
                             static_cast<double>(h_wd.size()) * 2.0 +
                             static_cast<double>(h_xq.size()) +
                             static_cast<double>(h_xd.size() + h_ref.size()) * 4.0;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_gemv_q4_soa_dp4a_f32(d_qs.cptr(), d_wd.cptr(), d_xq.cptr(), d_xd.cptr(),
                                             d_out.ptr(), c.bsz, c.n_out, c.n_in, nullptr));
        });
        const bool ok = can_ok && err.max_abs < 5e-4f && err.rel_l2 < 1e-5f;
        law33::report_roofline(c.name, ok, err.max_abs, err.rel_l2, rm, "soa_q4_dp4a", fails);
    }
}

void test_q3_soa_dp4a(const TestArgs& args, int& fails) {
    const int32_t bsz = 2;
    const int32_t n_out = 2048;
    const int32_t n_in = 2048;
    const int32_t n_groups = n_in / 32;
    Xorshift32 rng(0x930B9999u);

    std::vector<int8_t> h_w_raw(static_cast<size_t>(n_out) * n_in);
    std::vector<uint32_t> h_w_packed(static_cast<size_t>(n_out) * n_groups * 3u);
    std::vector<half> h_wd(static_cast<size_t>(n_out) * n_groups);
    std::vector<int8_t> h_xq(static_cast<size_t>(bsz) * n_in);
    std::vector<float> h_xd(static_cast<size_t>(bsz) * n_groups);

    // Exhaustively cover all 8 3-bit signed values [-4..+3] in row 0, randomized elsewhere.
    for (int32_t r = 0; r < n_out; ++r) {
        for (int32_t k = 0; k < n_in; ++k) {
            const int32_t v = (r == 0) ? ((k & 7) - 4) : (static_cast<int32_t>(rng.next_u32() & 7u) - 4);
            h_w_raw[static_cast<size_t>(r) * n_in + k] = static_cast<int8_t>(v);
        }
        for (int32_t g = 0; g < n_groups; ++g) {
            pack_q3_group(&h_w_raw[static_cast<size_t>(r) * n_in + g * 32],
                          &h_w_packed[(static_cast<size_t>(r) * n_groups + g) * 3u]);
            h_wd[static_cast<size_t>(r) * n_groups + g] = f32_to_f16(rng.next_f32(0.01f, 0.25f));
        }
    }
    for (auto& x : h_xq) x = static_cast<int8_t>(static_cast<int32_t>(rng.next_u32() % 255u) - 127);
    for (auto& d : h_xd) d = rng.next_f32(0.005f, 0.05f);

    std::vector<float> h_ref(static_cast<size_t>(bsz) * n_out, 0.0f);
    parallel_for(n_out, [&](int32_t r) {
        for (int32_t b = 0; b < bsz; ++b) {
            double acc = 0.0;
            for (int32_t g = 0; g < n_groups; ++g) {
                int32_t dot = 0;
                for (int32_t j = 0; j < 32; ++j) {
                    dot += static_cast<int32_t>(h_w_raw[static_cast<size_t>(r) * n_in + g * 32 + j]) *
                           static_cast<int32_t>(h_xq[static_cast<size_t>(b) * n_in + g * 32 + j]);
                }
                const double sc = static_cast<double>(f16_to_f32(h_wd[static_cast<size_t>(r) * n_groups + g])) *
                                  static_cast<double>(h_xd[static_cast<size_t>(b) * n_groups + g]);
                acc += static_cast<double>(dot) * sc;
            }
            h_ref[static_cast<size_t>(b) * n_out + r] = static_cast<float>(acc);
        }
    });

    law33::GuardedBuf<uint32_t> d_w3(h_w_packed.size());
    law33::GuardedBuf<half> d_wd(h_wd.size());
    law33::GuardedBuf<int8_t> d_xq(h_xq.size());
    law33::GuardedBuf<float> d_xd(h_xd.size());
    law33::GuardedBuf<float> d_out(h_ref.size());
    d_w3.upload(h_w_packed);
    d_wd.upload(h_wd);
    d_xq.upload(h_xq);
    d_xd.upload(h_xd);
    d_out.poison_and_verify(3);

    ES_CHECK(es_gemv_q3_soa_dp4a_f32(d_w3.cptr(), d_wd.cptr(), d_xq.cptr(), d_xd.cptr(),
                                     d_out.ptr(), bsz, n_out, n_in, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries("q3_soa_dp4a") && d_w3.verify_canaries("q3_w");
    const auto h_got = d_out.download();
    const ErrStats err = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

    const double bytes = static_cast<double>(h_w_packed.size()) * 4.0 +
                         static_cast<double>(h_wd.size()) * 2.0 +
                         static_cast<double>(h_xq.size()) +
                         static_cast<double>(h_xd.size() + h_ref.size()) * 4.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_gemv_q3_soa_dp4a_f32(d_w3.cptr(), d_wd.cptr(), d_xq.cptr(), d_xd.cptr(),
                                         d_out.ptr(), bsz, n_out, n_in, nullptr));
    });
    const bool ok = can_ok && err.max_abs < 5e-4f && err.rel_l2 < 1e-5f;
    law33::report_roofline("q3_branchless_unpack_b2_2048x2048", ok, err.max_abs, err.rel_l2, rm, "soa_q3_dp4a", fails);
}

void test_ternary_bf16(const TestArgs& args, int& fails) {
    const int32_t bsz = 2;
    const int32_t n_out = 4096;
    const int32_t n_in = 4096;
    const int32_t n_bytes = n_in / 4;
    Xorshift32 rng(0x7E4A1111u);

    std::vector<uint8_t> h_w(static_cast<size_t>(n_out) * n_bytes);
    std::vector<float> h_scales(n_out);
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(bsz) * n_in);

    // Exhaustively test all 256 byte patterns (including 10 -> 0.0 safety) in row 0.
    for (int32_t r = 0; r < n_out; ++r) {
        h_scales[r] = rng.next_f32(0.25f, 2.0f);
        for (int32_t bi = 0; bi < n_bytes; ++bi) {
            h_w[static_cast<size_t>(r) * n_bytes + bi] =
                (r == 0) ? static_cast<uint8_t>(bi & 0xFFu) : static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        }
    }
    for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));

    auto decode_2b_ref = [](uint8_t code) -> double {
        if (code == 1u) return 1.0;
        if (code == 3u) return -1.0;
        return 0.0;  // 00 and 10 both decode to 0.0
    };

    std::vector<float> h_ref(static_cast<size_t>(bsz) * n_out, 0.0f);
    parallel_for(n_out, [&](int32_t r) {
        for (int32_t b = 0; b < bsz; ++b) {
            double acc = 0.0;
            for (int32_t bi = 0; bi < n_bytes; ++bi) {
                const uint8_t bv = h_w[static_cast<size_t>(r) * n_bytes + bi];
                for (int32_t s = 0; s < 4; ++s) {
                    const double wv = decode_2b_ref((bv >> (s * 2)) & 3u);
                    const double xv = static_cast<double>(bf16_to_f32(
                        h_x[static_cast<size_t>(b) * n_in + bi * 4 + s]));
                    acc += wv * xv;
                }
            }
            h_ref[static_cast<size_t>(b) * n_out + r] = static_cast<float>(acc * h_scales[r]);
        }
    });

    law33::GuardedBuf<uint8_t> d_w(h_w.size());
    law33::GuardedBuf<float> d_sc(h_scales.size());
    law33::GuardedBuf<__nv_bfloat16> d_x(h_x.size());
    law33::GuardedBuf<float> d_out(h_ref.size());
    d_w.upload(h_w);
    d_sc.upload(h_scales);
    d_x.upload(h_x);
    d_out.poison_and_verify(4);

    ES_CHECK(es_gemv_ternary_bf16_f32(d_w.cptr(), d_sc.cptr(), d_x.cptr(), d_out.ptr(),
                                      bsz, n_out, n_in, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries("ternary_bf16") && d_w.verify_canaries("ternary_w");
    const auto h_got = d_out.download();
    const ErrStats err = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

    const double bytes = static_cast<double>(h_w.size()) +
                         static_cast<double>(h_scales.size() + h_ref.size()) * 4.0 +
                         static_cast<double>(h_x.size()) * 2.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_gemv_ternary_bf16_f32(d_w.cptr(), d_sc.cptr(), d_x.cptr(), d_out.ptr(),
                                          bsz, n_out, n_in, nullptr));
    });
    const bool ok = can_ok && err.max_abs < 2e-4f && err.rel_l2 < 1e-5f;
    law33::report_roofline("ternary_bf16_branchless_b2_4096x4096", ok, err.max_abs, err.rel_l2, rm, "ternary_bf16", fails);
}

void test_invalid_args(int& fails) {
    float dummy_f = 0.0f;
    uint8_t dummy_u8 = 0u;
    const bool ok =
        (es_gemv_shortk_subwarp_f32(nullptr, &dummy_f, &dummy_f, 1, 16, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_gemv_q4_soa_dp4a_f32(&dummy_u8, &dummy_f, reinterpret_cast<int8_t*>(&dummy_u8), &dummy_f,
                                 &dummy_f, 1, 16, 30, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_gemv_ternary_bf16_f32(&dummy_u8, nullptr, &dummy_f, &dummy_f, 1, 16, 6, nullptr) == ES_ERR_INVALID_ARG);
    report_case("gemv_fail_closed_invalid_args", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int fails = 0;
    law33::run_canary_self_test(fails);
    test_shortk_subwarp(args, fails);
    test_q4_soa_dp4a(args, fails);
    test_q3_soa_dp4a(args, fails);
    test_ternary_bf16(args, fails);
    test_invalid_args(fails);
    std::printf("\nSummary: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
