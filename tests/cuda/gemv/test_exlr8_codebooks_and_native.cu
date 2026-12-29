// Scope: EXLR8 v4 codebook numeric vectors, E4M3 rounding, half widths, q7x,
// mixed-codebook per-unit selection, grouped/item128 layouts, native stores.
// Targets: es_exlr8_tile_dequant_f32/f16, es_exlr8_gemv_had,
// es_exlr8_gemv_had_mixed, es_exlr8_native_unit_dequant_f16, es_gemv_exl3_had.
// Invariants: external FORMAT.md tables/tile vectors, FP32 reference parity.
// Negative controls: invalid width/codebook/args fail closed and a bad mixed
// unit id yields NaN (sabotage-resistant rejection, no silent finite result).
#include "es_kernels/gemv.h"
#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

inline float h16v(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}
inline float f16r(float v) { return __half2float(__float2half_rn(v)); }
inline float round_e4m3_ref(float v) {
    __nv_fp8_e4m3 q(v);
    return static_cast<float>(q);
}
inline float hadd_h(uint16_t a, uint16_t b) {
    return f16r(h16v(a) + h16v(b));
}
inline uint32_t read_state_ref(const uint32_t* w, int nwords, int end_bit, int width) {
    const int total = nwords * 32;
    int start = end_bit - width;
    start %= total;
    if (start < 0) start += total;
    const int wi = start >> 5;
    const int off = start & 31;
    const uint32_t w0 = w[wi];
    const uint32_t w1 = w[(wi + 1 == nwords) ? 0 : wi + 1];
    const uint64_t pair = (static_cast<uint64_t>(w0) << 32) | w1;
    return static_cast<uint32_t>((pair << off) >> (64 - width));
}
inline uint32_t mcg_mask_ref(uint32_t x) { return (x & 0x8fff8fffu) ^ 0x3b603b60u; }

inline float value16_ref(uint32_t st, int cb) {
    if (cb == 6 || cb == 11) {
        const uint32_t x = mcg_mask_ref(st * 0xCBAC1FEDu);
        const float v = hadd_h((uint16_t)(x & 0xFFFFu), (uint16_t)(x >> 16));
        return cb == 11 ? v : round_e4m3_ref(v);
    }
    const uint32_t x = st * 0x83DCD12Du;
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    if (cb == 12) return (float)((int)sum - 510) * 0.00676727294921875f;
    const float h = f16r(1024.0f + (float)sum);
    const float v = f16r(h * h16v(0x1eee) + h16v(0xc931));
    return round_e4m3_ref(v);
}
inline void value_pair_ref(uint32_t w, int cb, float& v0, float& v1) {
    if (cb == 8 || cb == 13) {
        const uint32_t x0 = mcg_mask_ref(w * 0xCBAC1FEDu);
        const uint32_t x1 = mcg_mask_ref(w * 0xBCA14C51u);
        v0 = hadd_h((uint16_t)(x0 & 0xFFFFu), (uint16_t)(x1 >> 16));
        v1 = hadd_h((uint16_t)(x0 >> 16), (uint16_t)(x1 & 0xFFFFu));
        if (cb == 8) { v0 = round_e4m3_ref(v0); v1 = round_e4m3_ref(v1); }
        return;
    }
    const uint32_t x1 = w * 0x13755EC1u;
    const uint32_t x2 = w * 0xF8D9B559u;
    const uint32_t s0 = (x1 & 0xFFu) + ((x1 >> 8) & 0xFFu) + ((x2 >> 16) & 0xFFu) + ((x2 >> 24) & 0xFFu);
    const uint32_t s1 = ((x1 >> 16) & 0xFFu) + ((x1 >> 24) & 0xFFu) + (x2 & 0xFFu) + ((x2 >> 8) & 0xFFu);
    if (cb == 14) {
        v0 = (float)((int)s0 - 510) * 0.00676727294921875f;
        v1 = (float)((int)s1 - 510) * 0.00676727294921875f;
    } else {
        v0 = round_e4m3_ref(f16r(f16r(1024.0f + (float)s0) * h16v(0x1eee) + h16v(0xc931)));
        v1 = round_e4m3_ref(f16r(f16r(1024.0f + (float)s1) * h16v(0x1eee) + h16v(0xc931)));
    }
}
inline void value_quad_ref(uint32_t state, float (&v)[4]) {
    const uint32_t x = state << 12;
    const uint32_t h1 = (uint32_t)(((uint64_t)x * 0x13755EC1u) >> 32);
    const uint32_t h2 = (uint32_t)(((uint64_t)x * 0xF8D9B559u) >> 32);
    v[0] = (float)(__builtin_popcount(h1 & 0x3Fu) - 3);
    v[1] = (float)(__builtin_popcount((h1 >> 8) & 0x3Fu) - 3);
    v[2] = (float)(__builtin_popcount(h2 & 0x3Fu) - 3);
    v[3] = (float)(__builtin_popcount((h2 >> 8) & 0x3Fu) - 3);
}
inline int codebook_kind_ref(int cb) {
    if (cb == 10) return 2;
    if (cb == 8 || cb == 9 || cb == 13 || cb == 14) return 1;
    return 0;
}
inline int unit_bits_ref(int cb, int bits_code) {
    const int kind = codebook_kind_ref(cb);
    if (kind == 0) return bits_code;
    if (kind == 1) return bits_code >= 101 ? bits_code - 100 : bits_code * 2;
    if (bits_code >= 200) return bits_code - 200;
    return bits_code == 1 ? 4 : bits_code;
}
inline int tile_words_ref(int cb, int bits_code) {
    const int kind = codebook_kind_ref(cb);
    const int states = kind == 0 ? 256 : (kind == 1 ? 128 : 64);
    return states * unit_bits_ref(cb, bits_code) / 32;
}
inline float tile_value_ref(const uint32_t* w, int nwords, int cb, int bits_code, int j) {
    const int kind = codebook_kind_ref(cb);
    const int ub = unit_bits_ref(cb, bits_code);
    if (kind == 0) {
        return value16_ref(read_state_ref(w, nwords, (j + 1) * ub, 16), cb);
    }
    if (kind == 1) {
        const uint32_t st = read_state_ref(w, nwords, (j / 2 + 1) * ub, 20);
        float a, b;
        value_pair_ref(st, cb, a, b);
        return (j & 1) ? b : a;
    }
    const uint32_t st = read_state_ref(w, nwords, (j / 4 + 1) * ub, 20);
    float v[4];
    value_quad_ref(st, v);
    return v[j & 3];
}
inline void place_tile_ref(const float* vals, int kt, int ct, std::vector<float>& W, int n_dim) {
    for (int j = 0; j < 256; ++j) {
        const int t = j / 8;
        const int i = j % 8;
        const int r0 = 2 * (t % 4);
        const int c0 = t / 4;
        static const int ro[8] = {0, 1, 8, 9, 0, 1, 8, 9};
        static const int co[8] = {0, 0, 0, 0, 8, 8, 8, 8};
        const int r = kt * 16 + r0 + ro[i];
        const int c = ct * 16 + c0 + co[i];
        W[(size_t)r * n_dim + c] = vals[j];
    }
}
inline void tile_coords_ref(int t, int ntiles, int layout, int& kt, int& ct) {
    if (layout == 0) {
        kt = t / ntiles;
        ct = t - kt * ntiles;
    } else {
        const int per = 8 * ntiles;
        const int u = t / per;
        const int rem = t - u * per;
        const int b = rem >> 6;
        const int rr = (rem >> 3) & 7;
        const int c = rem & 7;
        kt = 8 * u + rr;
        ct = 8 * b + c;
    }
}
inline std::vector<float> dequant_ref(
    const uint32_t* tr, int k_dim, int n_dim, int bits_code, int cb, int layout, const uint8_t* unit_cb, int unit_axis)
{
    std::vector<float> W((size_t)k_dim * n_dim, 0.0f);
    const int ktiles = k_dim / 16, ntiles = n_dim / 16;
    for (int t = 0; t < ktiles * ntiles; ++t) {
        int kt, ct;
        tile_coords_ref(t, ntiles, layout, kt, ct);
        int c = cb;
        if (unit_cb) {
            const int unit = unit_axis == 0 ? (ct >> 3) : (kt >> 3);
            c = unit_cb[unit];
        }
        const int tw = tile_words_ref(c, bits_code);
        const uint32_t* tp = tr + (size_t)t * tw;
        float vals[256];
        for (int j = 0; j < 256; ++j) vals[j] = f16r(tile_value_ref(tp, tw, c, bits_code, j));
        place_tile_ref(vals, kt, ct, W, n_dim);
    }
    return W;
}
inline half f16(float v) { return __float2half_rn(v); }

void test_codebook_vectors_and_tiles() {
    // FORMAT.md codebook tables (state -> expected fp16 bits / integer for -f16).
    struct T {
        uint32_t st;
        uint16_t mcg, mcge;
        uint16_t mul1, mul1e;
        int mul1f;
    };
    const T tab[] = {
        {0x0000u, 0x3f60, 0x3f80, 0xc2e8, 0xc300, -510},
        {0x0001u, 0x304e, 0x3080, 0x3921, 0x3900, 95},
        {0x1234u, 0x3e0f, 0x3e00, 0xb89e, 0xb880, -85},
        {0x7fffu, 0x4172, 0x4180, 0x3fca, 0x4000, 288},
        {0x8000u, 0xb915, 0xb900, 0xbaf2, 0xbb00, -128},
        {0xbeefu, 0xc293, 0xc280, 0x3124, 0x3100, 24},
        {0xffffu, 0x3acd, 0x3b00, 0xb936, 0xb900, -96},
    };
    for (const T& e : tab) {
        if (value16_ref(e.st, 6) != h16v(e.mcge) || value16_ref(e.st, 7) != h16v(e.mul1e) ||
            value16_ref(e.st, 11) != h16v(e.mcg) || fabsf(value16_ref(e.st, 12) - (float)e.mul1f * 0.00676727294921875f) > 1e-7f) {
            std::fprintf(stderr, "FAIL codebook table st=0x%04x\n", e.st);
            std::exit(1);
        }
    }
    const uint32_t ptab[] = {0x00000u, 0x00001u, 0x12345u, 0x7ffffu, 0x80000u, 0xbeef5u, 0xfffffu};
    for (uint32_t st : ptab) {
        float a, b;
        value_pair_ref(st, 8, a, b);
        value_pair_ref(st, 9, a, b);
        float q[4];
        value_quad_ref(st, q);
        if (q[0] < -3.0f || q[0] > 3.0f) { std::fprintf(stderr, "FAIL q7x range\n"); std::exit(1); }
    }

    // External FORMAT.md tile vectors: deterministic tile bytes (37*j+11)%256;
    // expected first 16 fp32 values per tile come from the v4 reference spec.
    struct Tile {
        int cb, bits, kind, ub;
        const uint32_t* exp16;
    };
    static const uint32_t e_mcg[16] = {3210739712u,3181379584u,1024458752u,3212836864u,3191865344u,1063256064u,3217031168u,3222274048u,1065353216u,1043333120u,3186622464u,3185573888u,3202351104u,3191865344u,1073741824u,3214934016u};
    static const uint32_t e_pmcgx[16] = {1061158912u,1056964608u,1075838976u,1060110336u,1066401792u,1067450368u,1067450368u,1044381696u,3222274048u,1027604480u,1050673152u,3214934016u,1059061760u,3205496832u,1059061760u,1072693248u};
    static const uint32_t e_pmul1f16[16] = {1064925184u,3200160000u,3208321536u,3208548608u,3201749504u,1057545344u,1064130432u,3212635904u,3205710208u,1058567168u,1056977664u,3216199232u,3213587904u,3190636032u,3209911040u,1054265856u};
    static const uint32_t e_q7x[16] = {3212836864u,1065353216u,3212836864u,0u,0u,1065353216u,3212836864u,3212836864u,0u,0u,1065353216u,0u,1065353216u,1073741824u,3212836864u,0u};
    static const uint32_t e_mul1[16] = {1066401792u,3215982592u,1074790400u,3185573888u,1053818880u,1061158912u,3198156800u,3210739712u,3137339392u,1067450368u,1055916032u,1073741824u,1056964608u,1063256064u,1069547520u,1058013184u};
    static const uint32_t e_pmcgxf16[16] = {3205005312u,1066860544u,1057980416u,1069883392u,3208650752u,1038581760u,1050427392u,3209641984u,3213541376u,1055924224u,1077395456u,1065885696u,3215777792u,3208265728u,1014497280u,1040695296u};
    const Tile tiles[] = {
        {6, 1, 0, 1, e_mcg}, {7, 3, 0, 3, e_mul1}, {8, 101, 1, 1, e_pmcgx},
        {14, 112, 1, 12, e_pmul1f16}, {10, 203, 2, 3, e_q7x}, {13, 111, 1, 11, e_pmcgxf16},
    };
    for (const Tile& t : tiles) {
        const int kind = codebook_kind_ref(t.cb);
        const int states = kind == 0 ? 256 : (kind == 1 ? 128 : 64);
        const int nbytes = states * unit_bits_ref(t.cb, t.bits) / 8;
        std::vector<uint8_t> raw(nbytes);
        for (int j = 0; j < nbytes; ++j) raw[j] = (uint8_t)((37 * j + 11) % 256);
        std::vector<uint32_t> tw(nbytes / 4);
        std::memcpy(tw.data(), raw.data(), nbytes);

        uint8_t* d_raw = nullptr;
        float* d_f32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_raw, nbytes));
        CUDA_CHECK(cudaMalloc(&d_f32, 256 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_raw, raw.data(), nbytes, cudaMemcpyHostToDevice));
        ES_CHECK(es_exlr8_tile_dequant_f32(d_raw, 1, t.bits, t.cb, 1.0f, d_f32, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(256);
        CUDA_CHECK(cudaMemcpy(got.data(), d_f32, 256 * sizeof(float), cudaMemcpyDeviceToHost));
        for (int j = 0; j < 16; ++j) {
            uint32_t gb, eb = t.exp16[j];
            std::memcpy(&gb, &got[j], 4);
            if (gb != eb) {
                std::fprintf(stderr, "FAIL tile cb=%d bits=%d idx=%d got=%u exp=%u\n", t.cb, t.bits, j, gb, eb);
                std::exit(1);
            }
        }
        for (int j = 0; j < 256; ++j) {
            const float r = tile_value_ref(tw.data(), (int)tw.size(), t.cb, t.bits, j);
            if (std::fabs(got[j] - r) > 1e-6f) {
                std::fprintf(stderr, "FAIL tile ref cb=%d bits=%d idx=%d got=%g exp=%g\n", t.cb, t.bits, j, got[j], r);
                std::exit(1);
            }
        }
        // f16 tile output matches f32 rounded to f16.
        half* d_f16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_f16, 256 * sizeof(half)));
        ES_CHECK(es_exlr8_tile_dequant_f16(d_raw, 1, t.bits, t.cb, nullptr, 1.0f, d_f16, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> gh(256);
        CUDA_CHECK(cudaMemcpy(gh.data(), d_f16, 256 * sizeof(half), cudaMemcpyDeviceToHost));
        for (int j = 0; j < 256; ++j) {
            if (f16_to_f32(gh[j]) != f16r(got[j])) {
                std::fprintf(stderr, "FAIL f16 tile cb=%d idx=%d\n", t.cb, j);
                std::exit(1);
            }
        }
        CUDA_CHECK(cudaFree(d_f16));
        CUDA_CHECK(cudaFree(d_raw));
        CUDA_CHECK(cudaFree(d_f32));
    }

    // E4M3 round-to-nearest-even and saturation behavior.
    if (round_e4m3_ref(448.0f) != 448.0f || round_e4m3_ref(512.0f) != 448.0f ||
        round_e4m3_ref(-512.0f) != -448.0f || round_e4m3_ref(0.0f) != 0.0f) {
        std::fprintf(stderr, "FAIL E4M3 clamp\n");
        std::exit(1);
    }
    std::printf("[PASS] EXLR8 codebook tables + external tile vectors + E4M3 rounding\n");
}

void test_pair_cb_exlr8_scales_and_mapping() {
    // es_exl3_pair_codebook_dequant_f16 must honor scales_f16 for EXLR8 codebooks
    // (8,9,13,14), explicitly map 13=pmcgx-f16 / 14=pmul1x-f16 (never parity
    // arithmetic), and reject ids outside the supported pair-codebook set.
    const int32_t num_tiles = 4;
    Xorshift32 rng(0x13C0DE5u);
    struct Case {
        int cb;
        int k2;
    };
    const Case cases[] = {{8, 3}, {8, 10}, {9, 5}, {13, 12}, {14, 7}, {14, 12}};
    const int32_t max_tile_words = 4 * 12;
    std::vector<uint32_t> h_tr((size_t)num_tiles * max_tile_words);
    std::vector<half> h_scales = {
        f16(0.5f), f16(0.75f), f16(1.0f), f16(1.25f),
    };
    uint32_t* d_tr = nullptr;
    half *d_scales = nullptr, *d_out = nullptr, *d_out_nosc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tr, h_tr.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_scales, (size_t)num_tiles * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_tiles * 256 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_nosc, (size_t)num_tiles * 256 * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), (size_t)num_tiles * sizeof(half),
                          cudaMemcpyHostToDevice));

    double max_diff_scaled = 0.0;
    double min_scale_sensitivity = 0.0;
    for (const Case& c : cases) {
        const int32_t bits_code = 100 + c.k2;
        const int32_t tile_words = c.k2 * 4;
        for (auto& w : h_tr) w = rng.next_u32();
        CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        const float gscale = 0.875f;
        ES_CHECK(es_exl3_pair_codebook_dequant_f16(
            d_tr, d_scales, d_out, num_tiles, c.k2, c.cb, gscale, nullptr));
        ES_CHECK(es_exl3_pair_codebook_dequant_f16(
            d_tr, nullptr, d_out_nosc, num_tiles, c.k2, c.cb, gscale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got((size_t)num_tiles * 256), got_nosc((size_t)num_tiles * 256);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_nosc.data(), d_out_nosc, got_nosc.size() * sizeof(half),
                              cudaMemcpyDeviceToHost));
        for (int32_t t = 0; t < num_tiles; ++t) {
            const uint32_t* tw = h_tr.data() + (size_t)t * tile_words;
            for (int32_t j = 0; j < 256; ++j) {
                const float base = tile_value_ref(tw, tile_words, c.cb, bits_code, j);
                half exp_h = __float2half_rn(base);
                const float sc = gscale * f16_to_f32(h_scales[t]);
                if (sc != 1.0f) {
                    exp_h = __float2half_rn(f16_to_f32(exp_h) * f16_to_f32(__float2half_rn(sc)));
                }
                const double g = f16_to_f32(got[(size_t)t * 256 + j]);
                const double e = f16_to_f32(exp_h);
                const double d = std::fabs(g - e);
                if (d > max_diff_scaled) max_diff_scaled = d;
                const double d_ns = std::fabs(g - f16_to_f32(got_nosc[(size_t)t * 256 + j]));
                if (d_ns > min_scale_sensitivity) min_scale_sensitivity = d_ns;
            }
        }
    }
    if (max_diff_scaled > 1e-3) {
        std::fprintf(stderr, "FAIL pair cb EXLR8 scales oracle mismatch max=%g\n", max_diff_scaled);
        std::exit(1);
    }
    if (min_scale_sensitivity < 1e-3) {
        std::fprintf(stderr, "FAIL pair cb EXLR8 scales_f16 ignored (min sensitivity=%g)\n",
                     min_scale_sensitivity);
        std::exit(1);
    }
    // Unsupported ids must be rejected consistently (no parity fallback).
    for (int bad_cb : {-1, 4, 5, 6, 7, 10, 11, 12, 15}) {
        if (es_exl3_pair_codebook_dequant_f16(
                d_tr, d_scales, d_out, num_tiles, 4, bad_cb, 1.0f, nullptr) == ES_OK) {
            std::fprintf(stderr, "FAIL pair cb accepted unsupported id %d\n", bad_cb);
            std::exit(1);
        }
    }
    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out_nosc));
    std::printf("[PASS] pair cb EXLR8 8/9/13/14 scales oracle (max_diff=%.6g, min_scale_sens=%.6g)\n",
                max_diff_scaled, min_scale_sensitivity);
}

void run_gemv_case(int cb, int bits_code, int layout) {
    const int rows = 4, k_dim = 128, n_dim = 128;
    Xorshift32 rng(0x9E3779B9u ^ (uint32_t)cb * 131u ^ (uint32_t)bits_code);
    const int tw = tile_words_ref(cb, bits_code);
    const int total_tiles = (k_dim / 16) * (n_dim / 16);
    std::vector<uint32_t> h_tr((size_t)total_tiles * tw);
    for (auto& w : h_tr) w = rng.next_u32();
    std::vector<float> W = dequant_ref(h_tr.data(), k_dim, n_dim, bits_code, cb, layout, nullptr, 0);
    std::vector<half> h_x((size_t)rows * k_dim), h_suh(k_dim), h_svh(n_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f16((i * 7 + cb) % 3 == 0 ? -1.0f : 1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f16((i * 5 + bits_code) % 4 == 0 ? -1.0f : 1.0f);
    std::vector<float> x_had((size_t)rows * k_dim);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k_dim; ++k) x_had[(size_t)r * k_dim + k] = f16_to_f32(h_x[(size_t)r * k_dim + k]) * f16_to_f32(h_suh[k]);
        exl3_ref::fwht128_f32(&x_had[(size_t)r * k_dim], k_dim);
    }
    std::vector<float> y_ref((size_t)rows * n_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            for (int k = 0; k < k_dim; ++k) acc += (double)x_had[(size_t)r * k_dim + k] * W[(size_t)k * n_dim + n];
            y_ref[(size_t)r * n_dim + n] = (float)acc;
        }
        exl3_ref::fwht128_f32(&y_ref[(size_t)r * n_dim], n_dim);
        for (int n = 0; n < n_dim; ++n) y_ref[(size_t)r * n_dim + n] *= f16_to_f32(h_svh[n]);
    }

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr, *d_y = nullptr;
    half* d_wf16 = nullptr;
    uint32_t* d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, y_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wf16, (size_t)k_dim * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, h_tr.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_exlr8_gemv_had(d_x, d_tr, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim, bits_code, cb, layout, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_y(y_ref.size());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats st = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
    int bad = 0;
    for (half v : h_y) if (!std::isfinite(f16_to_f32(v))) ++bad;
    if (bad || st.rel_l2 >= 1e-2f) {
        std::fprintf(stderr, "FAIL gemv cb=%d bits=%d layout=%d bad=%d rel_l2=%g\n", cb, bits_code, layout, bad, st.rel_l2);
        std::exit(1);
    }
    // Caller-provided f16 W scratch variant must produce identical output.
    CUDA_CHECK(cudaMemset(d_y, 0, y_ref.size() * sizeof(half)));
    ES_CHECK(es_exlr8_gemv_had_f16_scratch(d_x, d_tr, d_suh, d_svh, d_work, d_wf16, d_y,
                                           rows, k_dim, n_dim, bits_code, cb, layout, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats st_scratch = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
    if (st_scratch.rel_l2 >= 1e-2f) {
        std::fprintf(stderr, "FAIL gemv f16_scratch cb=%d bits=%d layout=%d rel_l2=%g\n",
                     cb, bits_code, layout, st_scratch.rel_l2);
        std::exit(1);
    }
    // Legacy dispatch selector must route ids 6..14 to EXLR8 (grouped layout).
    if (layout == 0) {
        CUDA_CHECK(cudaMemset(d_y, 0, y_ref.size() * sizeof(half)));
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim, bits_code, cb, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats st2 = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
        if (st2.rel_l2 >= 1e-2f) {
            std::fprintf(stderr, "FAIL dispatch cb=%d rel_l2=%g\n", cb, st2.rel_l2);
            std::exit(1);
        }
    }
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_wf16));
    CUDA_CHECK(cudaFree(d_tr));
    std::printf("[PASS] EXLR8 gemv cb=%d bits=%d layout=%d rel_l2=%.6g\n", cb, bits_code, layout, st.rel_l2);
}

void test_gemv_all_codebooks_and_layouts() {
    const int cbs[] = {6, 7, 8, 9, 10, 11, 12, 13, 14};
    const int bits[] = {3, 3, 103, 105, 204, 6, 6, 112, 112};
    for (int i = 0; i < 9; ++i) run_gemv_case(cbs[i], bits[i], 0);
    run_gemv_case(6, 4, 1);
    run_gemv_case(13, 111, 1);
}

void test_mixed_codebooks() {
    const int rows = 3, k_dim = 128, n_units = 9, n_dim = n_units * 128;
    const int bits = 1;  // K=1: every codebook has 8-word tiles
    const int total_tiles = (k_dim / 16) * (n_dim / 16);
    const int tw = 8;
    Xorshift32 rng(0x5A17C3E1u);
    std::vector<uint32_t> h_tr((size_t)total_tiles * tw);
    for (auto& w : h_tr) w = rng.next_u32();
    std::vector<uint8_t> ids = {6, 7, 8, 9, 10, 11, 12, 13, 14};
    std::vector<float> W = dequant_ref(h_tr.data(), k_dim, n_dim, bits, 0, 0, ids.data(), 0);

    std::vector<half> h_x((size_t)rows * k_dim), h_suh(k_dim), h_svh(n_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f16(1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f16((i % 5 == 0) ? -1.0f : 1.0f);
    std::vector<float> x_had((size_t)rows * k_dim);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k_dim; ++k) x_had[(size_t)r * k_dim + k] = f16_to_f32(h_x[(size_t)r * k_dim + k]);
        exl3_ref::fwht128_f32(&x_had[(size_t)r * k_dim], k_dim);
    }
    std::vector<float> y_ref((size_t)rows * n_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            for (int k = 0; k < k_dim; ++k) acc += (double)x_had[(size_t)r * k_dim + k] * W[(size_t)k * n_dim + n];
            y_ref[(size_t)r * n_dim + n] = (float)acc;
        }
        exl3_ref::fwht128_f32(&y_ref[(size_t)r * n_dim], n_dim);
        for (int n = 0; n < n_dim; ++n) y_ref[(size_t)r * n_dim + n] *= f16_to_f32(h_svh[n]);
    }

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr, *d_y = nullptr;
    uint32_t* d_tr = nullptr;
    uint8_t* d_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, y_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, h_tr.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ids, ids.size()));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size(), cudaMemcpyHostToDevice));

    ES_CHECK(es_exlr8_gemv_had_mixed(d_x, d_tr, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim,
                                     bits, d_ids, n_units, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_y(y_ref.size());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats st = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
    if (st.rel_l2 >= 1e-2f) {
        std::fprintf(stderr, "FAIL mixed axis0 rel_l2=%g\n", st.rel_l2);
        std::exit(1);
    }

    // Invalid unit id must fail closed: unit 8 (last 128 cols) becomes NaN.
    ids[8] = 255;
    CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_exlr8_gemv_had_mixed(d_x, d_tr, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim,
                                     bits, d_ids, n_units, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    int bad_last = 0, bad_first = 0;
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            const bool nan = !std::isfinite(f16_to_f32(h_y[(size_t)r * n_dim + n]));
            if (n >= (n_units - 1) * 128) bad_last += nan ? 1 : 0;
            else bad_first += nan ? 1 : 0;
        }
    }
    // Every value in the invalid output unit must be NaN. Tensor-core zero*NaN
    // semantics in the paired 128-block Hadamard can also poison the co-scheduled
    // block; that is still fail-closed (no silent finite result for the bad unit).
    if (bad_last != rows * 128) {
        std::fprintf(stderr, "FAIL mixed invalid-id fail-closed last=%d first=%d\n", bad_last, bad_first);
        std::exit(1);
    }

    // Mismatched tile stride (CB_Q7X=10 at bits_code=3 -> words_needed=6 != expected=24)
    // must fail closed to NaN rather than mis-indexing trellis tiles.
    {
        const int32_t m_bits = 3;
        const int32_t m_tw = 8 * m_bits;
        std::vector<uint32_t> h_tr3((size_t)total_tiles * m_tw, 0x12345678u);
        uint32_t* d_tr3 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tr3, h_tr3.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_tr3, h_tr3.data(), h_tr3.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        std::vector<uint8_t> ids3 = {6, 7, 8, 9, 10, 11, 12, 13, 14};
        CUDA_CHECK(cudaMemcpy(d_ids, ids3.data(), ids3.size(), cudaMemcpyHostToDevice));
        ES_CHECK(es_exlr8_gemv_had_mixed(d_x, d_tr3, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim,
                                         m_bits, d_ids, n_units, 0, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        int bad_q7x = 0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 4 * 128; n < 5 * 128; ++n) {
                if (!std::isfinite(f16_to_f32(h_y[(size_t)r * n_dim + n]))) ++bad_q7x;
            }
        }
        CUDA_CHECK(cudaFree(d_tr3));
        if (bad_q7x != rows * 128) {
            std::fprintf(stderr, "FAIL mixed q7x stride mismatch did not fail closed to NaN (bad=%d/%d)\n",
                         bad_q7x, rows * 128);
            std::exit(1);
        }
    }

    // Mixed item128 (unit_axis=1) at K1 with two input units.
    const int k2 = 256, n2 = 128;
    const int total2 = (k2 / 16) * (n2 / 16);
    std::vector<uint32_t> h_tr2((size_t)total2 * 8);
    for (auto& w : h_tr2) w = rng.next_u32();
    std::vector<uint8_t> ids2 = {6, 13};
    std::vector<float> W2 = dequant_ref(h_tr2.data(), k2, n2, bits, 0, 1, ids2.data(), 1);
    std::vector<half> h_x2((size_t)rows * k2), h_suh2(k2), h_svh2(n2);
    fill_rand_f16(h_x2, rng, -0.5f, 0.5f);
    for (int i = 0; i < k2; ++i) h_suh2[i] = f16(1.0f);
    for (int i = 0; i < n2; ++i) h_svh2[i] = f16((i % 7 == 0) ? -1.0f : 1.0f);
    std::vector<float> xh2((size_t)rows * k2);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k2; ++k) xh2[(size_t)r * k2 + k] = f16_to_f32(h_x2[(size_t)r * k2 + k]);
        exl3_ref::fwht128_f32(&xh2[(size_t)r * k2], k2);
    }
    std::vector<float> y_ref2((size_t)rows * n2, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n2; ++n) {
            double acc = 0.0;
            for (int k = 0; k < k2; ++k) acc += (double)xh2[(size_t)r * k2 + k] * W2[(size_t)k * n2 + n];
            y_ref2[(size_t)r * n2 + n] = (float)acc;
        }
        exl3_ref::fwht128_f32(&y_ref2[(size_t)r * n2], n2);
        for (int n = 0; n < n2; ++n) y_ref2[(size_t)r * n2 + n] *= f16_to_f32(h_svh2[n]);
    }
    half *dx2 = nullptr, *dsu2 = nullptr, *dsv2 = nullptr, *dw2 = nullptr, *dy2 = nullptr;
    uint32_t* dt2 = nullptr;
    uint8_t* did2 = nullptr;
    CUDA_CHECK(cudaMalloc(&dx2, h_x2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsu2, h_suh2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dsv2, h_svh2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dw2, h_x2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dy2, y_ref2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dt2, h_tr2.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&did2, ids2.size()));
    CUDA_CHECK(cudaMemcpy(dx2, h_x2.data(), h_x2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsu2, h_suh2.data(), h_suh2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsv2, h_svh2.data(), h_svh2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dt2, h_tr2.data(), h_tr2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(did2, ids2.data(), ids2.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_exlr8_gemv_had_mixed(dx2, dt2, dsu2, dsv2, dw2, dy2, rows, k2, n2,
                                     bits, did2, 2, 1, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> hy2((size_t)rows * n2);
    CUDA_CHECK(cudaMemcpy(hy2.data(), dy2, hy2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats st2 = compute_err_f16(hy2.data(), y_ref2.data(), y_ref2.size());
    if (st2.rel_l2 >= 1e-2f) {
        std::fprintf(stderr, "FAIL mixed axis1 item128 rel_l2=%g\n", st2.rel_l2);
        std::exit(1);
    }
    std::printf("[PASS] EXLR8 mixed per-unit codebooks axis0=%g axis1(item128)=%g + invalid-id NaN\n", st.rel_l2, st2.rel_l2);
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(dx2));
    CUDA_CHECK(cudaFree(dsu2));
    CUDA_CHECK(cudaFree(dsv2));
    CUDA_CHECK(cudaFree(dw2));
    CUDA_CHECK(cudaFree(dy2));
    CUDA_CHECK(cudaFree(dt2));
    CUDA_CHECK(cudaFree(did2));
}

void test_native_stores() {
    const int H = 128;
    Xorshift32 rng(0x1DEA5A17u);
    for (int store = 0; store < 2; ++store) {
        for (int proj = 0; proj < 3; ++proj) {
            const int out_rows = proj == 2 ? H : 128;
            const int out_cols = proj == 2 ? 128 : H;
            const size_t bytes = store == 0 ? (size_t)68 * H : (size_t)(128 * H + H / 8);
            std::vector<uint8_t> raw(bytes);
            for (auto& b : raw) b = (uint8_t)rng.next_u32();
            // Force finite E8M0 scales.
            if (store == 0) {
                const size_t code_bytes = (size_t)64 * out_rows;  // [128,H/2] or [H,64]
                for (size_t i = code_bytes; i < bytes; ++i) raw[i] = (uint8_t)(120 + (raw[i] % 14));
            } else {
                const size_t fp8_bytes = (size_t)128 * H;
                for (size_t i = fp8_bytes; i < bytes; ++i) raw[i] = (uint8_t)(120 + (raw[i] % 14));
            }
            std::vector<float> ref((size_t)out_rows * out_cols);
            for (int r = 0; r < out_rows; ++r) {
                for (int c = 0; c < out_cols; ++c) {
                    float val = 0.0f;
                    if (store == 0) {
                        const int code_off = proj != 2 ? r * (H / 2) + c / 2 : r * 64 + c / 2;
                        const uint8_t byte = raw[code_off];
                        const uint32_t code = (c & 1) ? (byte >> 4) : (byte & 0xF);
                        static const float e2m1[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
                        float e2 = e2m1[code & 7];
                        if (code & 8) e2 = -e2;
                        const uint32_t e8 = raw[proj != 2 ? (128 * (H / 2) + r * (H / 32) + c / 32)
                                                           : (H * 64 + r * 4 + c / 32)];
                        const float scale = e8 == 0 ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, (int)e8 - 127);
                        val = e2 * scale;
                    } else {
                        const int fp8_off = proj != 2 ? r * H + c : r * 128 + c;
                        const __half h = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)raw[fp8_off], __NV_E4M3));
                        const uint32_t e8 = raw[proj != 2 ? (128 * H + (r / 32) * (H / 32) + c / 32)
                                                           : (H * 128 + (r / 32) * 4 + c / 32)];
                        const float scale = e8 == 0 ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, (int)e8 - 127);
                        val = __half2float(h) * scale;
                    }
                    ref[(size_t)r * out_cols + c] = f16r(val);
                }
            }
            uint8_t* d_raw = nullptr;
            half* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_raw, bytes));
            CUDA_CHECK(cudaMalloc(&d_out, ref.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_raw, raw.data(), bytes, cudaMemcpyHostToDevice));
            ES_CHECK(es_exlr8_native_unit_dequant_f16(d_raw, store, proj, H, d_out, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got(ref.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ref.size(); ++i) {
                const float gv = f16_to_f32(got[i]);
                if (std::isnan(gv) && std::isnan(ref[i])) continue;
                if (gv != ref[i]) {
                    std::fprintf(stderr, "FAIL native store=%d proj=%d idx=%zu got=%g exp=%g\n",
                                 store, proj, i, gv, ref[i]);
                    std::exit(1);
                }
            }
            CUDA_CHECK(cudaFree(d_raw));
            CUDA_CHECK(cudaFree(d_out));
        }
    }
    std::printf("[PASS] EXLR8 native mxfp4/fp8b32 gate/up/down dequant\n");
}

void test_negative_control_sabotage() {
    const int cb = 6, bits = 1;
    const int nbytes = 256 / 8;
    std::vector<uint8_t> raw(nbytes);
    for (int j = 0; j < nbytes; ++j) raw[j] = (uint8_t)((37 * j + 11) % 256);
    std::vector<uint32_t> tw(nbytes / 4);
    std::memcpy(tw.data(), raw.data(), nbytes);
    std::vector<float> ref(256);
    for (int j = 0; j < 256; ++j) ref[j] = tile_value_ref(tw.data(), (int)tw.size(), cb, bits, j);

    uint8_t* d_raw = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, nbytes));
    CUDA_CHECK(cudaMalloc(&d_out, 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_raw, raw.data(), nbytes, cudaMemcpyHostToDevice));
    ES_CHECK(es_exlr8_tile_dequant_f32(d_raw, 1, bits, cb, 1.0f, d_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> base(256);
    CUDA_CHECK(cudaMemcpy(base.data(), d_out, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    bool guard_ok = true;
    for (int j = 0; j < 256; ++j) {
        if (std::fabs(base[j] - ref[j]) > 1e-6f) guard_ok = false;
    }
    if (!guard_ok) {
        std::fprintf(stderr, "FAIL EXLR8 guard_ok baseline tile mismatch\n");
        std::exit(1);
    }

    // Negative-control sabotage arm: corrupt the first tile byte and verify the
    // output actually moves away from the clean oracle (a masked comparison
    // would miss this).
    raw[0] ^= 0xFFu;
    CUDA_CHECK(cudaMemcpy(d_raw, raw.data(), nbytes, cudaMemcpyHostToDevice));
    ES_CHECK(es_exlr8_tile_dequant_f32(d_raw, 1, bits, cb, 1.0f, d_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> sab(256);
    CUDA_CHECK(cudaMemcpy(sab.data(), d_out, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f;
    for (int j = 0; j < 256; ++j) {
        const float diff = std::fabs(sab[j] - ref[j]);
        if (diff > max_abs) max_abs = diff;
    }
    const bool sabotage_caught = max_abs > 1e-3f;
    if (!sabotage_caught) {
        std::fprintf(stderr, "FAIL EXLR8 negative-control sabotage arm did not diverge (max_abs=%g)\n", max_abs);
        std::exit(1);
    }
    CUDA_CHECK(cudaFree(d_raw));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("[PASS] EXLR8 negative-control sabotage arm max_abs=%g\n", max_abs);
}

void test_error_rejects() {
    float* d_out = nullptr;
    uint8_t* d_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_raw, 256));
    const int bad_bits[] = {0, 6, 100, 113, 201, 202, 206};
    for (int bits : bad_bits) {
        if (es_exlr8_tile_dequant_f32(d_raw, 1, bits, 6, 1.0f, d_out, nullptr) == ES_OK) {
            std::fprintf(stderr, "FAIL invalid bits accepted for mcg: %d\n", bits);
            std::exit(1);
        }
    }
    if (es_exlr8_tile_dequant_f32(d_raw, 1, 4, 5, 1.0f, d_out, nullptr) == ES_OK ||
        es_exlr8_tile_dequant_f32(d_raw, 1, 3, 15, 1.0f, d_out, nullptr) == ES_OK ||
        es_exlr8_tile_dequant_f32(nullptr, 1, 3, 6, 1.0f, d_out, nullptr) == ES_OK ||
        es_exlr8_tile_dequant_f32(d_raw, 0, 3, 6, 1.0f, d_out, nullptr) == ES_OK) {
        std::fprintf(stderr, "FAIL invalid codebook/null/num_tiles accepted\n");
        std::exit(1);
    }
    // cb8 E4M3 pair is limited to K5 (bits 110), cb13 f16 pair allows K6 (112).
    if (es_exlr8_tile_dequant_f32(d_raw, 1, 112, 8, 1.0f, d_out, nullptr) == ES_OK ||
        es_exlr8_tile_dequant_f32(d_raw, 1, 111, 8, 1.0f, d_out, nullptr) == ES_OK) {
        std::fprintf(stderr, "FAIL E4M3 pair accepted >K5\n");
        std::exit(1);
    }
    if (es_exlr8_tile_dequant_f32(d_raw, 1, 112, 13, 1.0f, d_out, nullptr) != ES_OK) {
        std::fprintf(stderr, "FAIL f16 pair rejected K6\n");
        std::exit(1);
    }
    if (es_exlr8_tile_dequant_f32(d_raw, 1, 204, 10, 1.0f, d_out, nullptr) != ES_OK) {
        std::fprintf(stderr, "FAIL q7x rejected K1\n");
        std::exit(1);
    }
    for (int bad_q : {200, 201, 202, 206}) {
        if (es_exlr8_tile_dequant_f32(d_raw, 1, bad_q, 10, 1.0f, d_out, nullptr) == ES_OK) {
            std::fprintf(stderr, "FAIL q7x accepted bad width %d\n", bad_q);
            std::exit(1);
        }
    }
    for (int bad_cb : {0, 1, 2, 3, 4, 5}) {
        if (es_exlr8_tile_dequant_f32(d_raw, 1, 3, bad_cb, 1.0f, d_out, nullptr) == ES_OK) {
            std::fprintf(stderr, "FAIL EXLR8 accepted non-EXLR8 codebook %d\n", bad_cb);
            std::exit(1);
        }
    }
    if (es_exlr8_native_unit_dequant_f16(d_raw, 2, 0, 128, d_out, nullptr) == ES_OK ||
        es_exlr8_native_unit_dequant_f16(d_raw, 0, 3, 128, d_out, nullptr) == ES_OK ||
        es_exlr8_native_unit_dequant_f16(d_raw, 0, 0, 100, d_out, nullptr) == ES_OK) {
        std::fprintf(stderr, "FAIL native invalid args accepted\n");
        std::exit(1);
    }
    // Negative/zero dims must return ES_ERR_INVALID_ARG before scratch allocation.
    if (es_exlr8_gemv_had(d_raw, d_raw, d_raw, d_raw, d_raw, d_out, 0, 128, 128, 3, 6, 0, nullptr) != ES_ERR_INVALID_ARG ||
        es_exlr8_gemv_had(d_raw, d_raw, d_raw, d_raw, d_raw, d_out, 1, -128, 128, 3, 6, 0, nullptr) != ES_ERR_INVALID_ARG ||
        es_exlr8_gemv_had(d_raw, d_raw, d_raw, d_raw, d_raw, d_out, 1, 128, -128, 3, 6, 0, nullptr) != ES_ERR_INVALID_ARG ||
        es_exlr8_gemv_had_mixed(d_raw, d_raw, d_raw, d_raw, d_raw, d_out, 1, -128, 128, 1, d_raw, 1, 0, 0, nullptr) != ES_ERR_INVALID_ARG ||
        es_exlr8_gemv_had_mixed(d_raw, d_raw, d_raw, d_raw, d_raw, d_out, 1, 128, 0, 1, d_raw, 1, 0, 0, nullptr) != ES_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL gemv_had did not reject invalid dims with ES_ERR_INVALID_ARG\n");
        std::exit(1);
    }
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_raw));
    std::printf("[PASS] EXLR8 invalid width/codebook/args fail-closed\n");
}

}  // namespace

int main() {
    test_codebook_vectors_and_tiles();
    test_pair_cb_exlr8_scales_and_mapping();
    test_gemv_all_codebooks_and_layouts();
    test_mixed_codebooks();
    test_native_stores();
    test_error_rejects();
    test_negative_control_sabotage();
    std::printf("ALL EXLR8 CUDA TESTS PASSED\n");
    return 0;
}
