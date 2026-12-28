// Real-dim CUDA proof for NVFP4 16-instruction register decode, MXFP8->BF16
// bit-reinterpretation, bit-exact IEEE div_cap (x/25), padded-SMEM (stride=9)
// Q4_0 prefill MMQ, and 9-step branchless 16D integer lattice unranker.
// Validates CPU FP64/exact oracles, Law 33 NaN poison + 256B OOB canaries,
// bsz=1 vs bsz>=2 parity, exhaustive bit patterns, and roofline throughput.

#include "es_kernels/es_gemv_moe_gap.h"
#include "test_common.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

static uint16_t f16_bits(half h) {
    uint16_t u = 0u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

static uint16_t bf16_bits(__nv_bfloat16 b) {
    uint16_t u = 0u;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

// Independent IEEE-754 E4M3FN -> double reference decoder.
static double ref_decode_e4m3fn(uint8_t x) {
    const int sign = (x >> 7) & 1;
    const int exp = (x >> 3) & 0xF;
    const int mant = x & 0x7;
    if (exp == 15 && mant == 7) return std::numeric_limits<double>::quiet_NaN();
    double mag = 0.0;
    if (exp == 0) {
        mag = std::ldexp(static_cast<double>(mant), -9);
    } else {
        mag = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
    }
    return sign ? -mag : mag;
}

// Independent IEEE-754 double -> BF16 (RNE) reference encoder.
static uint16_t ref_f64_to_bf16_bits(double v, bool preserve_neg_zero, int sign_bit) {
    if (std::isnan(v)) return 0x0000u;
    if (v == 0.0) return (preserve_neg_zero && sign_bit) ? 0x8000u : 0x0000u;
    const float fv = static_cast<float>(v);
    const uint32_t u = f32_bits(fv);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) & 0xFF80u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = u + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

void test_nvfp4_decode16(const TestArgs& args, int& fails) {
    static constexpr float kE2m1Table[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    // 1. Exhaustive all 16 E2M1 nibble codes (including -0.0 and subnormal +-0.5).
    {
        std::vector<uint8_t> h_packed(8);
        for (int i = 0; i < 8; ++i) {
            h_packed[i] = static_cast<uint8_t>((2 * i) | ((2 * i + 1) << 4));
        }
        law33::GuardedBuf<uint8_t> d_in(h_packed.size());
        law33::GuardedBuf<half> d_out(16);
        d_in.upload(h_packed);
        d_out.poison_and_verify(1);

        ES_CHECK(es_nvfp4_decode16_f16(d_in.cptr(), nullptr, d_out.ptr(), 16, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("nvfp4_exhaustive_out") &&
                            d_in.verify_canaries("nvfp4_exhaustive_in");
        const auto h_got = d_out.download();
        int mismatches = 0;
        for (int i = 0; i < 16; ++i) {
            const uint16_t exp_bits = f16_bits(f32_to_f16(kE2m1Table[i]));
            if (f16_bits(h_got[i]) != exp_bits) ++mismatches;
        }
        const bool ok = can_ok && mismatches == 0;
        report_case("nvfp4_decode16_exhaustive_16codes", ok,
                    static_cast<float>(mismatches), 0.0f, 0.0f, 0.0, 0.0, fails);
    }

    // 2. Real-dim scaled decode (1,048,576 elements = 65,536 scale blocks).
    {
        const int32_t n = (args.iters <= 10) ? 262144 : 1048576;
        const int32_t n_blocks = n / 16;
        Xorshift32 rng(0x4E564650u);
        std::vector<uint8_t> h_packed(static_cast<size_t>(n / 2));
        std::vector<half> h_scales(static_cast<size_t>(n_blocks));
        for (auto& b : h_packed) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : h_scales) s = f32_to_f16(rng.next_f32(-2.0f, 2.0f));

        std::vector<float> h_ref(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            const uint8_t byte_v = h_packed[static_cast<size_t>(i >> 1)];
            const uint8_t nib = (i & 1) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
            const half sc = h_scales[static_cast<size_t>(i >> 4)];
            const half prod = f32_to_f16(kE2m1Table[nib] * f16_to_f32(sc));
            h_ref[static_cast<size_t>(i)] = f16_to_f32(prod);
        }

        law33::GuardedBuf<uint8_t> d_in(h_packed.size());
        law33::GuardedBuf<half> d_sc(h_scales.size());
        law33::GuardedBuf<half> d_out(static_cast<size_t>(n));
        d_in.upload(h_packed);
        d_sc.upload(h_scales);
        d_out.poison_and_verify(1);

        ES_CHECK(es_nvfp4_decode16_f16(d_in.cptr(), d_sc.cptr(), d_out.ptr(), n, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("nvfp4_realdim_out") &&
                            d_in.verify_canaries("nvfp4_realdim_in") &&
                            d_sc.verify_canaries("nvfp4_realdim_sc");
        const auto h_got_h = d_out.download();
        std::vector<float> h_got(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) h_got[static_cast<size_t>(i)] = f16_to_f32(h_got_h[static_cast<size_t>(i)]);
        const ErrStats err = compute_err_f32(h_got.data(), h_ref.data(), static_cast<size_t>(n));

        const double bytes = static_cast<double>(h_packed.size()) +
                             static_cast<double>(h_scales.size() + static_cast<size_t>(n)) * 2.0;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_nvfp4_decode16_f16(d_in.cptr(), d_sc.cptr(), d_out.ptr(), n, nullptr));
        });
        const bool ok = can_ok && err.max_abs == 0.0f;
        law33::report_roofline("nvfp4_decode16_scaled_realdim", ok, err.max_abs, err.rel_l2, rm, "nvfp4_dec16", fails);
    }
}

void test_mxfp8_decode_bf16(const TestArgs& args, int& fails) {
    // 1. Exhaustive 256 E4M3FN codes x 8 critical E8M0 scales.
    {
        const uint8_t test_scales[8] = {0x00u, 0x01u, 0x05u, 0x7Eu, 0x7Fu, 0x80u, 0xFEu, 0xFFu};
        const int32_t num_blocks = 8 * 8;  // 8 scales * 256 codes = 2048 elems = 64 blocks
        std::vector<uint8_t> h_data(static_cast<size_t>(num_blocks * 32));
        std::vector<uint8_t> h_scales(static_cast<size_t>(num_blocks));
        std::vector<uint16_t> h_ref_bits(static_cast<size_t>(num_blocks * 32));

        for (int s_idx = 0; s_idx < 8; ++s_idx) {
            const uint8_t u_s = test_scales[s_idx];
            const double scale_val = (u_s == 0xFFu) ? std::numeric_limits<double>::quiet_NaN()
                                                    : std::ldexp(1.0, static_cast<int>(u_s) - 127);
            for (int code = 0; code < 256; ++code) {
                const int elem = s_idx * 256 + code;
                h_data[static_cast<size_t>(elem)] = static_cast<uint8_t>(code);
                h_scales[static_cast<size_t>(elem >> 5)] = u_s;
                const double v = ref_decode_e4m3fn(static_cast<uint8_t>(code));
                if (u_s == 0xFFu || std::isnan(v)) {
                    h_ref_bits[static_cast<size_t>(elem)] = 0x0000u;
                } else {
                    h_ref_bits[static_cast<size_t>(elem)] =
                        ref_f64_to_bf16_bits(v * scale_val, true, (code >> 7) & 1);
                }
            }
        }

        law33::GuardedBuf<uint8_t> d_data(h_data.size());
        law33::GuardedBuf<uint8_t> d_sc(h_scales.size());
        law33::GuardedBuf<__nv_bfloat16> d_out(h_data.size());
        d_data.upload(h_data);
        d_sc.upload(h_scales);
        d_out.poison_and_verify(1);

        ES_CHECK(es_mxfp8_decode_bf16(d_data.cptr(), d_sc.cptr(), d_out.ptr(), num_blocks, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("mxfp8_exhaustive_out") &&
                            d_data.verify_canaries("mxfp8_exhaustive_in") &&
                            d_sc.verify_canaries("mxfp8_exhaustive_sc");
        const auto h_got = d_out.download();
        int mismatches = 0;
        for (size_t i = 0; i < h_got.size(); ++i) {
            if (bf16_bits(h_got[i]) != h_ref_bits[i]) ++mismatches;
        }
        const bool ok = can_ok && mismatches == 0;
        report_case("mxfp8_decode_bf16_exhaustive_256x8", ok,
                    static_cast<float>(mismatches), 0.0f, 0.0f, 0.0, 0.0, fails);
    }

    // 2. Real-dim throughput & parity.
    {
        const int32_t num_blocks = (args.iters <= 10) ? 8192 : 32768;
        const int32_t n = num_blocks * 32;
        Xorshift32 rng(0x4D584638u);
        std::vector<uint8_t> h_data(static_cast<size_t>(n));
        std::vector<uint8_t> h_scales(static_cast<size_t>(num_blocks));
        for (auto& v : h_data) v = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : h_scales) s = static_cast<uint8_t>(110u + (rng.next_u32() % 35u));

        std::vector<uint16_t> h_ref_bits(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            const uint8_t code = h_data[static_cast<size_t>(i)];
            const uint8_t u_s = h_scales[static_cast<size_t>(i >> 5)];
            const double v = ref_decode_e4m3fn(code);
            if (std::isnan(v)) {
                h_ref_bits[static_cast<size_t>(i)] = 0x0000u;
            } else {
                h_ref_bits[static_cast<size_t>(i)] =
                    ref_f64_to_bf16_bits(v * std::ldexp(1.0, static_cast<int>(u_s) - 127), true, (code >> 7) & 1);
            }
        }

        law33::GuardedBuf<uint8_t> d_data(h_data.size());
        law33::GuardedBuf<uint8_t> d_sc(h_scales.size());
        law33::GuardedBuf<__nv_bfloat16> d_out(static_cast<size_t>(n));
        d_data.upload(h_data);
        d_sc.upload(h_scales);
        d_out.poison_and_verify(1);

        ES_CHECK(es_mxfp8_decode_bf16(d_data.cptr(), d_sc.cptr(), d_out.ptr(), num_blocks, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("mxfp8_realdim_out");
        const auto h_got = d_out.download();
        int mismatches = 0;
        for (int32_t i = 0; i < n; ++i) {
            if (bf16_bits(h_got[static_cast<size_t>(i)]) != h_ref_bits[static_cast<size_t>(i)]) ++mismatches;
        }
        const double bytes = static_cast<double>(n) * 3.0 + static_cast<double>(num_blocks);
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_mxfp8_decode_bf16(d_data.cptr(), d_sc.cptr(), d_out.ptr(), num_blocks, nullptr));
        });
        const bool ok = can_ok && mismatches == 0;
        law33::report_roofline("mxfp8_decode_bf16_realdim", ok,
                               static_cast<float>(mismatches), 0.0f, rm, "mxfp8_bf16", fails);
    }
}

void test_div_cap_25(const TestArgs& args, int& fails) {
    const int32_t n = (args.iters <= 10) ? 262144 : 1048576;
    Xorshift32 rng(0xD1BCA250u);
    std::vector<float> h_in(static_cast<size_t>(n));

    // Seed edge cases at the front: signed zeros, Infs, NaNs, extremes, subnormals, exact multiples.
    const float edges[] = {
        0.0f, -0.0f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
        std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
        std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
        1.0f, -1.0f, 25.0f, -25.0f, 100.0f, -100.0f, 0.25f, -0.25f,
        12.5f, 37.5f, 1e-37f, -1e-37f, 1e37f, -1e37f,
        bits_f32(0x00800001u), bits_f32(0x7F7FFFFEu), bits_f32(0x3F7FFFFFu), bits_f32(0x3F800001u)
    };
    const int32_t n_edges = static_cast<int32_t>(sizeof(edges) / sizeof(edges[0]));
    for (int32_t i = 0; i < n_edges; ++i) h_in[static_cast<size_t>(i)] = edges[i];
    for (int32_t i = n_edges; i < n; ++i) {
        if ((i & 3) == 0) {
            // Wide exponent coverage across normal float range.
            const uint32_t s = (rng.next_u32() & 1u) << 31;
            const uint32_t e = (1u + (rng.next_u32() % 253u)) << 23;
            const uint32_t m = rng.next_u32() & 0x7FFFFFu;
            h_in[static_cast<size_t>(i)] = bits_f32(s | e | m);
        } else {
            h_in[static_cast<size_t>(i)] = rng.next_f32(-10000.0f, 10000.0f);
        }
    }

    law33::GuardedBuf<float> d_in(static_cast<size_t>(n));
    law33::GuardedBuf<float> d_out(static_cast<size_t>(n));
    d_in.upload(h_in);
    d_out.poison_and_verify(1);

    ES_CHECK(es_div_cap_25_f32(d_in.cptr(), d_out.ptr(), n, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries("div_cap_25_out") &&
                        d_in.verify_canaries("div_cap_25_in");
    const auto h_got = d_out.download();

    int bit_mismatches = 0;
    for (int32_t i = 0; i < n; ++i) {
        const float x = h_in[static_cast<size_t>(i)];
        const float ref = x / 25.0f;
        const float got = h_got[static_cast<size_t>(i)];
        if (std::isnan(ref)) {
            if (!std::isnan(got)) ++bit_mismatches;
        } else if (f32_bits(got) != f32_bits(ref)) {
            ++bit_mismatches;
        }
    }

    const double bytes = static_cast<double>(n) * 8.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_div_cap_25_f32(d_in.cptr(), d_out.ptr(), n, nullptr));
    });
    const bool ok = can_ok && bit_mismatches == 0;
    law33::report_roofline("div_cap_25_ieee_bit_exact", ok,
                           static_cast<float>(bit_mismatches), 0.0f, rm, "div_cap_25", fails);
}

void test_mmq_q4_soa_smem9(const TestArgs& args, int& fails) {
    struct Case {
        const char* name;
        int32_t bsz;
        int32_t n_out;
        int32_t n_in;
    };
    const Case cases[] = {
        {"mmq_q4_smem9_b64_1024x1024", 64, 1024, 1024},
        {"mmq_q4_smem9_b37_131x256_edge", 37, 131, 256},
        {"mmq_q4_smem9_b1_512x512", 1, 512, 512},
    };
    Xorshift32 rng(0x9940BEEFu);

    for (const auto& c : cases) {
        const int32_t n_groups = c.n_in / 32;
        std::vector<uint8_t> h_qs(static_cast<size_t>(c.n_out) * static_cast<size_t>(c.n_in / 2));
        std::vector<half> h_wd(static_cast<size_t>(c.n_out) * static_cast<size_t>(n_groups));
        std::vector<int8_t> h_xq(static_cast<size_t>(c.bsz) * static_cast<size_t>(c.n_in));
        std::vector<float> h_xd(static_cast<size_t>(c.bsz) * static_cast<size_t>(n_groups));

        for (auto& b : h_qs) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& d : h_wd) d = f32_to_f16(rng.next_f32(0.01f, 0.25f));
        for (auto& x : h_xq) x = static_cast<int8_t>(static_cast<int32_t>(rng.next_u32() % 255u) - 127);
        for (auto& d : h_xd) d = rng.next_f32(0.005f, 0.05f);

        std::vector<float> h_ref(static_cast<size_t>(c.bsz) * static_cast<size_t>(c.n_out), 0.0f);
        parallel_for(c.n_out, [&](int32_t r) {
            for (int32_t b = 0; b < c.bsz; ++b) {
                double acc = 0.0;
                for (int32_t g = 0; g < n_groups; ++g) {
                    const uint8_t* w_grp = h_qs.data() + static_cast<size_t>(r) * (c.n_in / 2) + g * 16;
                    const int8_t* x_grp = h_xq.data() + static_cast<size_t>(b) * c.n_in + g * 32;
                    int32_t idot = 0;
                    for (int i = 0; i < 16; ++i) {
                        const int32_t q_lo = static_cast<int32_t>(w_grp[i] & 0xFu) - 8;
                        const int32_t q_hi = static_cast<int32_t>((w_grp[i] >> 4) & 0xFu) - 8;
                        idot += q_lo * static_cast<int32_t>(x_grp[i]);
                        idot += q_hi * static_cast<int32_t>(x_grp[16 + i]);
                    }
                    const double wd = static_cast<double>(f16_to_f32(h_wd[static_cast<size_t>(r) * n_groups + g]));
                    const double xd = static_cast<double>(h_xd[static_cast<size_t>(b) * n_groups + g]);
                    acc += static_cast<double>(idot) * wd * xd;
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
        d_out.poison_and_verify(1);

        ES_CHECK(es_mmq_q4_soa_smem9_f32(d_qs.cptr(), d_wd.cptr(), d_xq.cptr(), d_xd.cptr(),
                                         d_out.ptr(), c.bsz, c.n_out, c.n_in, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries(c.name) &&
                            d_qs.verify_canaries("mmq_qs") &&
                            d_xq.verify_canaries("mmq_xq");
        const auto h_got = d_out.download();
        const ErrStats err = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());

        const double bytes = static_cast<double>(h_qs.size() + h_xq.size()) +
                             static_cast<double>(h_wd.size()) * 2.0 +
                             static_cast<double>(h_xd.size() + h_ref.size()) * 4.0;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_mmq_q4_soa_smem9_f32(d_qs.cptr(), d_wd.cptr(), d_xq.cptr(), d_xd.cptr(),
                                             d_out.ptr(), c.bsz, c.n_out, c.n_in, nullptr));
        });
        const bool ok = can_ok && err.max_abs < 2e-3f && err.rel_l2 < 1e-5f;
        law33::report_roofline(c.name, ok, err.max_abs, err.rel_l2, rm, "mmq_q4_smem9", fails);
    }
}

void test_lattice16_unrank(const TestArgs& args, int& fails) {
    // Independent CPU enumeration of the 512 Z^4 energy-shell lattice points (||v||^2 <= 10).
    std::vector<uint32_t> ref_pts;
    std::vector<uint32_t> ref_cdf;
    ref_pts.reserve(512);
    ref_cdf.reserve(512);
    uint32_t running_cdf = 0u;
    for (int energy = 0; energy <= 10 && ref_pts.size() < 512; ++energy) {
        const uint32_t weight = static_cast<uint32_t>(16 - energy);
        for (int v0 = -3; v0 <= 3 && ref_pts.size() < 512; ++v0) {
            for (int v1 = -3; v1 <= 3 && ref_pts.size() < 512; ++v1) {
                for (int v2 = -3; v2 <= 3 && ref_pts.size() < 512; ++v2) {
                    for (int v3 = -3; v3 <= 3 && ref_pts.size() < 512; ++v3) {
                        if (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 == energy) {
                            const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v0)));
                            const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v1)));
                            const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v2)));
                            const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v3)));
                            ref_pts.push_back(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                            ref_cdf.push_back(running_cdf);
                            running_cdf += weight;
                        }
                    }
                }
            }
        }
    }
    const uint32_t total_mass = running_cdf;

    auto cpu_bsearch = [](const std::vector<uint32_t>& cdf, uint32_t key) -> uint32_t {
        uint32_t lo = 0u;
        uint32_t hi = 511u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi + 1u) >> 1;
            if (cdf[mid] <= key) lo = mid;
            else hi = mid - 1u;
        }
        return lo;
    };

    const int32_t num_blocks = (args.iters <= 10) ? 16384 : 65536;
    Xorshift32 rng(0x1A771CE0u);

    // 1. Default Z^4 energy-shell CDF (cdf_512 == nullptr).
    {
        std::vector<uint64_t> h_ranks(static_cast<size_t>(num_blocks));
        std::vector<int8_t> h_ref(static_cast<size_t>(num_blocks) * 16u);
        for (int32_t b = 0; b < num_blocks; ++b) {
            uint64_t packed_r = 0ull;
            for (int q = 0; q < 4; ++q) {
                // First 512 quads cover exact CDF boundaries; remaining cover full [0, total_mass).
                const uint32_t k = (b < 128)
                    ? ref_cdf[static_cast<size_t>(b * 4 + q)]
                    : (rng.next_u32() % total_mass);
                packed_r |= (static_cast<uint64_t>(k) << (q * 16));
                const uint32_t pt = ref_pts[cpu_bsearch(ref_cdf, k)];
                std::memcpy(&h_ref[static_cast<size_t>(b) * 16u + q * 4], &pt, 4);
            }
            h_ranks[static_cast<size_t>(b)] = packed_r;
        }

        law33::GuardedBuf<uint64_t> d_ranks(h_ranks.size());
        law33::GuardedBuf<int8_t> d_out(h_ref.size());
        d_ranks.upload(h_ranks);
        d_out.poison_and_verify(1);

        ES_CHECK(es_lattice16_unrank_i8(d_ranks.cptr(), nullptr, d_out.ptr(), num_blocks, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("lattice16_default_out") &&
                            d_ranks.verify_canaries("lattice16_default_ranks");
        const auto h_got = d_out.download();
        int mismatches = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_got[i] != h_ref[i]) ++mismatches;
        }
        const double bytes = static_cast<double>(num_blocks) * 24.0;
        const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
            ES_CHECK(es_lattice16_unrank_i8(d_ranks.cptr(), nullptr, d_out.ptr(), num_blocks, nullptr));
        });
        const bool ok = can_ok && mismatches == 0;
        law33::report_roofline("lattice16_unrank_default_cdf", ok,
                               static_cast<float>(mismatches), 0.0f, rm, "lattice16_unrank", fails);
    }

    // 2. Custom uniform CDF (cdf[i] = i) proving bijective 512-point Z^4 unranking.
    {
        std::vector<uint32_t> h_uni_cdf(512);
        for (uint32_t i = 0; i < 512u; ++i) h_uni_cdf[i] = i;
        std::vector<uint64_t> h_ranks(128);
        std::vector<int8_t> h_ref(128 * 16);
        for (int32_t b = 0; b < 128; ++b) {
            uint64_t r = 0ull;
            for (int q = 0; q < 4; ++q) {
                const uint32_t idx = static_cast<uint32_t>(b * 4 + q);
                r |= (static_cast<uint64_t>(idx) << (q * 16));
                std::memcpy(&h_ref[static_cast<size_t>(b) * 16u + q * 4], &ref_pts[idx], 4);
            }
            h_ranks[static_cast<size_t>(b)] = r;
        }

        law33::GuardedBuf<uint64_t> d_ranks(h_ranks.size());
        law33::GuardedBuf<uint32_t> d_cdf(h_uni_cdf.size());
        law33::GuardedBuf<int8_t> d_out(h_ref.size());
        d_ranks.upload(h_ranks);
        d_cdf.upload(h_uni_cdf);
        d_out.poison_and_verify(1);

        ES_CHECK(es_lattice16_unrank_i8(d_ranks.cptr(), d_cdf.cptr(), d_out.ptr(), 128, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const bool can_ok = d_out.verify_canaries("lattice16_uni_out") &&
                            d_cdf.verify_canaries("lattice16_uni_cdf");
        const auto h_got = d_out.download();
        int mismatches = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_got[i] != h_ref[i]) ++mismatches;
        }
        const bool ok = can_ok && mismatches == 0;
        report_case("lattice16_unrank_custom_uniform_512", ok,
                    static_cast<float>(mismatches), 0.0f, 0.0f, 0.0, 0.0, fails);
    }
}

void test_invalid_args(int& fails) {
    uint8_t u8 = 0u;
    float f = 0.0f;
    uint64_t u64 = 0ull;
    int8_t i8 = 0;
    const bool ok =
        (es_nvfp4_decode16_f16(nullptr, nullptr, &f, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_nvfp4_decode16_f16(&u8, nullptr, &f, 12, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_mxfp8_decode_bf16(&u8, nullptr, &f, 1, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_mxfp8_decode_bf16(&u8, &u8, &f, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_div_cap_25_f32(nullptr, &f, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_div_cap_25_f32(&f, &f, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_mmq_q4_soa_smem9_f32(&u8, &f, &i8, &f, &f, 1, 16, 30, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_lattice16_unrank_i8(&u64, nullptr, &i8, 0, nullptr) == ES_ERR_INVALID_ARG);
    report_case("gemv_gap_fail_closed_invalid_args", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int fails = 0;
    law33::run_canary_self_test(fails);
    test_nvfp4_decode16(args, fails);
    test_mxfp8_decode_bf16(args, fails);
    test_div_cap_25(args, fails);
    test_mmq_q4_soa_smem9(args, fails);
    test_lattice16_unrank(args, fails);
    test_invalid_args(fails);
    std::printf("\nSummary: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
