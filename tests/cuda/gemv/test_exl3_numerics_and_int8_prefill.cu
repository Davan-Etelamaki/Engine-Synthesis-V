// Scope: EXL3 pair codebook fixes, deterministic MoE down-proj, INT8 TC prefill, and Had128 TC MMA checks.
// Targets: es_exl3_pair_codebook_dequant_f16, es_gemv_exl3_had, es_had128_tc_mma_f16, es_moe_experts_exl3_mixed.
// Invariants: max_err and rel_l2 vs FP32 reference, wide activation prescaling, and deterministic MoE accumulation.
#include "es_kernels/gemv.h"
#include "es_kernels/moe.h"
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

inline float f16_bits_to_f32_host(uint16_t b) {
    __half_raw raw;
    raw.x = b;
    return __half2float(__half(raw));
}

inline float round_f32_via_e4m3(float v) {
    __nv_fp8_e4m3 q(v);
    return static_cast<float>(q);
}

inline uint32_t extract_pair_w20_msb_host(
    const uint32_t* tile_ptr, int32_t tile_words, int32_t bits_x2, int32_t pair_idx)
{
    const int32_t total_bits = tile_words << 5;
    int32_t first = bits_x2 * (pair_idx + 1) - 20;
    first %= total_bits;
    if (first < 0) first += total_bits;
    const int32_t word_idx = first >> 5;
    const int32_t bit_off = first & 31;
    const int32_t next_word = (word_idx + 1 == tile_words) ? 0 : (word_idx + 1);
    const uint32_t hi = tile_ptr[word_idx];
    const uint32_t lo = tile_ptr[next_word];
    const uint32_t shifted = exl3_ref::fshift_l(lo, hi, bit_off);
    return shifted >> 12;
}

inline void decode_pair_ref_host(
    uint32_t w20, int32_t codebook_id, bool apply_e4m3, float& v0, float& v1)
{
    if ((codebook_id & 1) == 0) {
        uint32_t x0 = w20 * 0xCBAC1FEDu;
        uint32_t x1 = w20 * 0xBCA14C51u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        const float lo0 = f16_bits_to_f32_host(static_cast<uint16_t>(x0 & 0xFFFFu));
        const float hi0 = f16_bits_to_f32_host(static_cast<uint16_t>(x0 >> 16));
        const float lo1 = f16_bits_to_f32_host(static_cast<uint16_t>(x1 & 0xFFFFu));
        const float hi1 = f16_bits_to_f32_host(static_cast<uint16_t>(x1 >> 16));
        v0 = __half2float(__float2half_rn(lo0 + hi1));
        v1 = __half2float(__float2half_rn(hi0 + lo1));
    } else {
        const uint32_t x1 = w20 * 0x13755EC1u;
        const uint32_t x2 = w20 * 0xF8D9B559u;
        const uint32_t s0 = 0x6400u +
            ((x1 >> 0) & 0xFFu) + ((x1 >> 8) & 0xFFu) +
            ((x2 >> 16) & 0xFFu) + ((x2 >> 24) & 0xFFu);
        const uint32_t s1 = 0x6400u +
            ((x1 >> 16) & 0xFFu) + ((x1 >> 24) & 0xFFu) +
            ((x2 >> 0) & 0xFFu) + ((x2 >> 8) & 0xFFu);
        const float h0 = f16_bits_to_f32_host(static_cast<uint16_t>(s0 & 0xFFFFu));
        const float h1 = f16_bits_to_f32_host(static_cast<uint16_t>(s1 & 0xFFFFu));
        const float k_inv = f16_bits_to_f32_host(0x1eeeu);
        const float k_bias = f16_bits_to_f32_host(0xc931u);
        v0 = __half2float(__float2half_rn(std::fmaf(h0, k_inv, k_bias)));
        v1 = __half2float(__float2half_rn(std::fmaf(h1, k_inv, k_bias)));
    }
    if (apply_e4m3) {
        v0 = round_f32_via_e4m3(v0);
        v1 = round_f32_via_e4m3(v1);
    }
}

void test_deterministic_moe_down_proj() {
    const int32_t num_experts = 16;
    const int32_t top_k = 8;
    const int32_t hidden_dim = 256;
    const int32_t inter_dim = 256;
    const int32_t bpw = 4;
    const int32_t cb = 0;
    const int32_t gu_words = (hidden_dim >> 4) * (inter_dim >> 4) * 8 * bpw;
    const int32_t dn_words = (inter_dim >> 4) * (hidden_dim >> 4) * 8 * bpw;

    Xorshift32 rng(0xD00D1234u);
    std::vector<uint32_t*> d_gate(num_experts), d_up(num_experts), d_down(num_experts);
    std::vector<half*> d_suh_h(num_experts), d_svh_i(num_experts), d_suh_i(num_experts), d_svh_h(num_experts);

    std::vector<uint32_t> h_gu(gu_words), h_dn(dn_words);
    std::vector<half> h_sign_h(hidden_dim), h_sign_i(inter_dim);
    for (int e = 0; e < num_experts; ++e) {
        for (auto& w : h_gu) w = rng.next_u32();
        for (auto& w : h_dn) w = rng.next_u32();
        for (int i = 0; i < hidden_dim; ++i) h_sign_h[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (int i = 0; i < inter_dim; ++i) h_sign_i[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        CUDA_CHECK(cudaMalloc(&d_gate[e], (size_t)gu_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_up[e], (size_t)gu_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_down[e], (size_t)dn_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_suh_h[e], (size_t)hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_i[e], (size_t)inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh_i[e], (size_t)inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_h[e], (size_t)hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_gate[e], h_gu.data(), (size_t)gu_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up[e], h_gu.data(), (size_t)gu_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_down[e], h_dn.data(), (size_t)dn_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_h[e], h_sign_h.data(), (size_t)hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_i[e], h_sign_i.data(), (size_t)inter_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_i[e], h_sign_i.data(), (size_t)inter_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_h[e], h_sign_h.data(), (size_t)hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
    }

    auto make_ptr_arr = [&](const auto& vec) {
        std::vector<const void*> h_ptrs(vec.size());
        for (size_t i = 0; i < vec.size(); ++i) h_ptrs[i] = vec[i];
        const void** d_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptrs, vec.size() * sizeof(const void*)));
        CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), vec.size() * sizeof(const void*), cudaMemcpyHostToDevice));
        return d_ptrs;
    };
    const void** d_gate_arr = make_ptr_arr(d_gate);
    const void** d_up_arr = make_ptr_arr(d_up);
    const void** d_down_arr = make_ptr_arr(d_down);
    const void** d_suh_h_arr = make_ptr_arr(d_suh_h);
    const void** d_svh_i_arr = make_ptr_arr(d_svh_i);
    const void** d_suh_i_arr = make_ptr_arr(d_suh_i);
    const void** d_svh_h_arr = make_ptr_arr(d_svh_h);

    const int32_t row_cases[] = {1, 4, 32};
    for (int32_t rows : row_cases) {
        std::vector<half> h_x((size_t)rows * hidden_dim);
        fill_rand_f16(h_x, rng, -0.5f, 0.5f);
        std::vector<int32_t> h_eids((size_t)rows * top_k);
        std::vector<float> h_wts((size_t)rows * top_k);
        for (int32_t r = 0; r < rows; ++r) {
            float s = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                h_eids[(size_t)r * top_k + k] = (r * 3 + k) % num_experts;
                float w = rng.next_f32(0.05f, 0.5f);
                h_wts[(size_t)r * top_k + k] = w;
                s += w;
            }
            for (int32_t k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= s;
        }

        half *d_x = nullptr, *d_scratch = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
        int32_t* d_eids = nullptr;
        float* d_wts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out1, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out2, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        if (rows == 4) es_set_moe_ballot_verify_enabled(1);
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_wts,
            d_gate_arr, d_suh_h_arr, d_svh_i_arr,
            d_up_arr, d_suh_h_arr, d_svh_i_arr,
            d_down_arr, d_suh_i_arr, d_svh_h_arr,
            d_scratch, d_out1, rows, hidden_dim, inter_dim, top_k,
            bpw, bpw, nullptr, nullptr, nullptr, cb, nullptr));
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_wts,
            d_gate_arr, d_suh_h_arr, d_svh_i_arr,
            d_up_arr, d_suh_h_arr, d_svh_i_arr,
            d_down_arr, d_suh_i_arr, d_svh_h_arr,
            d_scratch, d_out2, rows, hidden_dim, inter_dim, top_k,
            bpw, bpw, nullptr, nullptr, nullptr, cb, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (rows == 4) es_set_moe_ballot_verify_enabled(0);

        std::vector<uint16_t> h_o1(h_x.size()), h_o2(h_x.size());
        CUDA_CHECK(cudaMemcpy(h_o1.data(), d_out1, h_x.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_o2.data(), d_out2, h_x.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (std::memcmp(h_o1.data(), h_o2.data(), h_x.size() * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "FAIL: MoE down-proj not bit-identical for rows=%d\n", rows);
            std::exit(1);
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_eids));
        CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch));
        CUDA_CHECK(cudaFree(d_out1));
        CUDA_CHECK(cudaFree(d_out2));
    }

    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(d_gate[e]));
        CUDA_CHECK(cudaFree(d_up[e]));
        CUDA_CHECK(cudaFree(d_down[e]));
        CUDA_CHECK(cudaFree(d_suh_h[e]));
        CUDA_CHECK(cudaFree(d_svh_i[e]));
        CUDA_CHECK(cudaFree(d_suh_i[e]));
        CUDA_CHECK(cudaFree(d_svh_h[e]));
    }
    CUDA_CHECK(cudaFree(d_gate_arr));
    CUDA_CHECK(cudaFree(d_up_arr));
    CUDA_CHECK(cudaFree(d_down_arr));
    CUDA_CHECK(cudaFree(d_suh_h_arr));
    CUDA_CHECK(cudaFree(d_svh_i_arr));
    CUDA_CHECK(cudaFree(d_suh_i_arr));
    CUDA_CHECK(cudaFree(d_svh_h_arr));
    std::printf("[PASS] deterministic MoE down-proj (rows=1,4,32 bit-exact)\n");
}

void test_wide_activation_prescale() {
    const int32_t rows = 32;
    const int32_t k_dim = 256;
    const int32_t n_dim = 256;
    const int32_t bpw = 4;
    const int32_t cb = 0;

    Xorshift32 rng(0x57898001u);
    std::vector<half> h_x((size_t)rows * k_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < k_dim; ++c) {
            // Construct wide activations with amax = 20000 (would overflow FP16 Had128 without prescale)
            float v = (c < 16) ? 20000.0f : rng.next_f32(-50.0f, 50.0f);
            h_x[(size_t)r * k_dim + c] = f32_to_f16(v);
        }
    }

    std::vector<half> h_suh(k_dim), h_svh(n_dim);
    for (int32_t i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int32_t i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(0.01f * ((rng.next_u32() & 1u) ? 1.0f : -1.0f));

    const size_t trellis_words = (size_t)(k_dim >> 4) * (size_t)(n_dim >> 4) * 8 * bpw;
    std::vector<uint32_t> h_trellis(trellis_words);
    for (auto& w : h_trellis) w = rng.next_u32();

    // Independent FP32 reference
    std::vector<float> w_ref;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, w_ref);
    std::vector<float> x_had((size_t)rows * k_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < k_dim; ++c) {
            x_had[(size_t)r * k_dim + c] = f16_to_f32(h_x[(size_t)r * k_dim + c]) * f16_to_f32(h_suh[c]);
        }
        exl3_ref::fwht128_f32(&x_had[(size_t)r * k_dim], k_dim);
    }
    std::vector<float> y_ref((size_t)rows * n_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < k_dim; ++k) {
                acc += (double)x_had[(size_t)r * k_dim + k] * (double)w_ref[(size_t)k * n_dim + n];
            }
            y_ref[(size_t)r * n_dim + n] = (float)acc;
        }
        exl3_ref::fwht128_f32(&y_ref[(size_t)r * n_dim], n_dim);
        for (int32_t n = 0; n < n_dim; ++n) {
            y_ref[(size_t)r * n_dim + n] *= f16_to_f32(h_svh[n]);
        }
    }

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr, *d_y = nullptr;
    uint32_t* d_trellis = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, y_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_gemv_exl3_had(
        d_x, d_trellis, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim, bpw, cb, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_y(y_ref.size());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));

    int nan_inf = 0;
    for (size_t i = 0; i < h_y.size(); ++i) {
        float g = f16_to_f32(h_y[i]);
        if (!std::isfinite(g)) ++nan_inf;
    }
    ErrStats st = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
    if (nan_inf > 0 || st.rel_l2 >= 1e-2f) {
        std::fprintf(stderr, "FAIL: wide-activation prescale nan_inf=%d rel_l2=%.6f\n", nan_inf, st.rel_l2);
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_trellis));
    std::printf("[PASS] wide-activation prescale (amax=20000, nan_inf=0, rel_l2=%.6f)\n", st.rel_l2);
}

void test_pair_codebook_fixes_and_dispatch() {
    const int32_t num_tiles = 4;
    const int32_t bits_list[] = {2, 4, 6, 8, 10, 12};
    Xorshift32 rng(0xBCA14C51u);

    uint32_t* d_trellis = nullptr;
    half *d_scales = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_trellis, (size_t)num_tiles * 48 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_scales, (size_t)num_tiles * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_tiles * 256 * sizeof(half)));

    std::vector<half> h_scales(num_tiles);
    for (int32_t i = 0; i < num_tiles; ++i) h_scales[i] = f32_to_f16(rng.next_f32(0.5f, 1.5f));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), (size_t)num_tiles * sizeof(half), cudaMemcpyHostToDevice));

    float max_err = 0.0f;
    for (int32_t cb = 0; cb <= 1; ++cb) {
        for (int32_t bits_x2 : bits_list) {
            const int32_t tile_words = bits_x2 * 4;
            std::vector<uint32_t> h_trellis((size_t)num_tiles * tile_words);
            for (auto& w : h_trellis) w = rng.next_u32();
            CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(),
                                  h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            const float gscale = 0.875f;
            ES_CHECK(es_exl3_pair_codebook_dequant_f16(
                d_trellis, d_scales, d_out, num_tiles, bits_x2, cb, gscale, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> h_out((size_t)num_tiles * 256);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

            for (int32_t t = 0; t < num_tiles; ++t) {
                const float fsc = f16_to_f32(f32_to_f16(gscale * f16_to_f32(h_scales[t])));
                for (int32_t p = 0; p < 128; ++p) {
                    const uint32_t w20 = extract_pair_w20_msb_host(
                        h_trellis.data() + (size_t)t * tile_words, tile_words, bits_x2, p);
                    float r0 = 0.0f, r1 = 0.0f;
                    decode_pair_ref_host(w20, cb, true, r0, r1);
                    r0 = f16_to_f32(f32_to_f16(r0 * fsc));
                    r1 = f16_to_f32(f32_to_f16(r1 * fsc));
                    float g0 = f16_to_f32(h_out[(size_t)t * 256 + 2 * p + 0]);
                    float g1 = f16_to_f32(h_out[(size_t)t * 256 + 2 * p + 1]);
                    max_err = std::max(max_err, std::fabs(g0 - r0));
                    max_err = std::max(max_err, std::fabs(g1 - r1));
                }
            }
        }
    }
    if (max_err > 1e-3f) {
        std::fprintf(stderr, "FAIL: pair codebook dequant max_err=%.6f\n", max_err);
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_trellis));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_out));

    // Also test es_gemv_exl3_had dispatch for cb in {3, 4} (pmcgx, pmul1x)
    const int32_t rows = 16;
    const int32_t k_dim = 128;
    const int32_t n_dim = 128;
    const int32_t bpw = 3;
    const int32_t bits_x2 = bpw * 2;
    const int32_t tile_words = bits_x2 * 4;
    const int32_t ktiles = k_dim >> 4;
    const int32_t ntiles = n_dim >> 4;

    std::vector<half> h_x((size_t)rows * k_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    std::vector<uint32_t> h_tr((size_t)ktiles * ntiles * tile_words);
    for (auto& w : h_tr) w = rng.next_u32();

    half *d_x = nullptr, *d_y = nullptr;
    uint32_t* d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, h_tr.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    for (int32_t cb = 3; cb <= 4; ++cb) {
        std::vector<float> w_ref((size_t)k_dim * n_dim, 0.0f);
        for (int32_t kt = 0; kt < ktiles; ++kt) {
            for (int32_t nt = 0; nt < ntiles; ++nt) {
                const uint32_t* tp = h_tr.data() + ((size_t)kt * ntiles + nt) * tile_words;
                for (int32_t p = 0; p < 128; ++p) {
                    const uint32_t w20 = extract_pair_w20_msb_host(tp, tile_words, bits_x2, p);
                    float v0 = 0.0f, v1 = 0.0f;
                    decode_pair_ref_host(w20, cb - 3, true, v0, v1);
                    int32_t r = (p << 1) >> 4;
                    int32_t c = (p << 1) & 15;
                    w_ref[(size_t)(kt * 16 + r) * n_dim + nt * 16 + c + 0] = v0;
                    w_ref[(size_t)(kt * 16 + r) * n_dim + nt * 16 + c + 1] = v1;
                }
            }
        }
        std::vector<float> y_ref((size_t)rows * n_dim, 0.0f);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t n = 0; n < n_dim; ++n) {
                double acc = 0.0;
                for (int32_t k = 0; k < k_dim; ++k) {
                    acc += (double)f16_to_f32(h_x[(size_t)r * k_dim + k]) * (double)w_ref[(size_t)k * n_dim + n];
                }
                y_ref[(size_t)r * n_dim + n] = (float)acc;
            }
        }

        ES_CHECK(es_gemv_exl3_had(
            d_x, d_tr, nullptr, nullptr, nullptr, d_y, rows, k_dim, n_dim, bpw, cb, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_y((size_t)rows * n_dim);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats st = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
        if (st.rel_l2 >= 1e-2f) {
            std::fprintf(stderr, "FAIL: pair codebook dispatch cb=%d rel_l2=%.6f\n", cb, st.rel_l2);
            std::exit(1);
        }
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_tr));
    std::printf("[PASS] pair-codebook dequant (4 fixes) + cb={3,4} dispatch (max_err=%.6f)\n", max_err);
}

void test_int8_tc_prefill_vs_fp32() {
    const int32_t rows = 32;
    const int32_t k_dim = 256;
    const int32_t n_dim = 256;
    const int32_t bpw = 4;
    const int32_t cb = 0;

    Xorshift32 rng(0x18891889u);
    std::vector<half> h_x((size_t)rows * k_dim);
    fill_rand_f16(h_x, rng, -1.0f, 1.0f);
    std::vector<half> h_suh(k_dim), h_svh(n_dim);
    for (int32_t i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int32_t i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);

    const size_t trellis_words = (size_t)(k_dim >> 4) * (size_t)(n_dim >> 4) * 8 * bpw;
    std::vector<uint32_t> h_trellis(trellis_words);
    for (auto& w : h_trellis) w = rng.next_u32();

    std::vector<float> w_ref;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, w_ref);
    std::vector<float> x_had((size_t)rows * k_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < k_dim; ++c) {
            x_had[(size_t)r * k_dim + c] = f16_to_f32(h_x[(size_t)r * k_dim + c]) * f16_to_f32(h_suh[c]);
        }
        exl3_ref::fwht128_f32(&x_had[(size_t)r * k_dim], k_dim);
    }
    std::vector<float> y_ref((size_t)rows * n_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < k_dim; ++k) {
                acc += (double)x_had[(size_t)r * k_dim + k] * (double)w_ref[(size_t)k * n_dim + n];
            }
            y_ref[(size_t)r * n_dim + n] = (float)acc;
        }
        exl3_ref::fwht128_f32(&y_ref[(size_t)r * n_dim], n_dim);
        for (int32_t n = 0; n < n_dim; ++n) {
            y_ref[(size_t)r * n_dim + n] *= f16_to_f32(h_svh[n]);
        }
    }

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr, *d_y = nullptr;
    uint32_t* d_trellis = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, y_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    setenv("EXL3_PREFILL_INT8", "1", 1);
    ES_CHECK(es_gemv_exl3_had(
        d_x, d_trellis, d_suh, d_svh, d_work, d_y, rows, k_dim, n_dim, bpw, cb, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    unsetenv("EXL3_PREFILL_INT8");

    std::vector<half> h_y(y_ref.size());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats st = compute_err_f16(h_y.data(), y_ref.data(), y_ref.size());
    if (st.rel_l2 >= 2e-2f) {
        std::fprintf(stderr, "FAIL: INT8 TC EXL3 prefill rel_l2=%.6f\n", st.rel_l2);
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_trellis));
    std::printf("[PASS] INT8 TC EXL3 prefill vs FP32 ref (rel_l2=%.6f)\n", st.rel_l2);
}

void test_had128_tc_mma_ilp2() {
    // Test odd total_blocks (rows=3, cols=384 -> 9 blocks) to exercise both ILP=2 lanes and tail
    const int32_t rows = 3;
    const int32_t cols = 384;
    Xorshift32 rng(0x12812801u);
    std::vector<half> h_x((size_t)rows * cols);
    fill_rand_f16(h_x, rng, -1.0f, 1.0f);
    std::vector<float> ref((size_t)rows * cols);
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = f16_to_f32(h_x[i]);
    for (int32_t r = 0; r < rows; ++r) {
        exl3_ref::fwht128_f32(&ref[(size_t)r * cols], cols);
    }

    half *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_had128_tc_mma_f16(d_x, d_y, nullptr, nullptr, rows, cols, 1.0f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_y(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats st = compute_err_f16(h_y.data(), ref.data(), ref.size());
    if (st.rel_l2 >= 5e-3f) {
        std::fprintf(stderr, "FAIL: had128 TC-MMA ILP=2 rel_l2=%.6f\n", st.rel_l2);
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    std::printf("[PASS] vectorized uint4 TC-MMA Hadamard-128 ILP=2 (rel_l2=%.6f)\n", st.rel_l2);
}

void test_had128_poison_roofline_and_sabotage() {
    int fails = 0;
    const int32_t rows = 256;
    const int32_t cols = 2560;
    const size_t n = static_cast<size_t>(rows) * cols;
    Xorshift32 rng(0x33A51280u);
    std::vector<half> h_x(n);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);

    law33::GuardedBuf<half> g_x(n);
    law33::GuardedBuf<half> g_y(n);
    g_x.upload(h_x);
    g_y.poison_and_verify(0x1);

    ES_CHECK(es_had128_tc_mma_f16(g_x.cptr(), g_y.ptr(), nullptr, nullptr, rows, cols, 1.0f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool canary_ok = g_x.verify_canaries("had128_x") && g_y.verify_canaries("had128_y");
    std::vector<half> h_y = g_y.download();
    bool finite_ok = true;
    for (size_t i = 0; i < h_y.size(); ++i) {
        if (!std::isfinite(f16_to_f32(h_y[i]))) { finite_ok = false; break; }
    }
    if (!canary_ok || !finite_ok) {
        std::fprintf(stderr, "FAIL: had128 poison/canary check (canary=%d finite=%d)\n",
                     canary_ok ? 1 : 0, finite_ok ? 1 : 0);
        std::exit(1);
    }

    // Sabotage / negative-control RED arm: corrupt one input element and confirm output changes.
    std::vector<half> h_x_sab = h_x;
    h_x_sab[0] = f32_to_f16(f16_to_f32(h_x_sab[0]) + 4.0f);
    g_x.upload(h_x_sab);
    g_y.poison_and_verify(0x2);
    ES_CHECK(es_had128_tc_mma_f16(g_x.cptr(), g_y.ptr(), nullptr, nullptr, rows, cols, 1.0f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_y_sab = g_y.download();
    const bool sabotage_caught = (std::memcmp(h_y.data(), h_y_sab.data(), h_y.size() * sizeof(half)) != 0);
    if (!sabotage_caught) {
        std::fprintf(stderr, "FAIL: had128 sabotage arm failed to diverge\n");
        std::exit(1);
    }
    if (!law33::run_canary_self_test(fails) || fails != 0) {
        std::fprintf(stderr, "FAIL: had128 law33 canary self-test\n");
        std::exit(1);
    }

    // Roofline measurement on real-dim Hadamard-128 (read x + write y).
    g_x.upload(h_x);
    const double bytes_moved = 2.0 * static_cast<double>(n) * sizeof(half);
    const law33::RooflineMetrics rm = law33::measure_roofline(3, 15, bytes_moved, [&]() {
        ES_CHECK(es_had128_tc_mma_f16(g_x.cptr(), g_y.ptr(), nullptr, nullptr, rows, cols, 1.0f, nullptr));
    });
    law33::report_roofline("had128_tc_mma_r256_c2560", rm.ms > 0.0 && rm.gbs > 0.0,
                           0.0, 0.0, rm, "mem-bound FWHT", fails);
    if (fails != 0) std::exit(1);
}

}  // namespace

int main() {
    test_deterministic_moe_down_proj();
    test_wide_activation_prescale();
    test_pair_codebook_fixes_and_dispatch();
    test_int8_tc_prefill_vs_fp32();
    test_had128_tc_mma_ilp2();
    test_had128_poison_roofline_and_sabotage();
    std::printf("ALL EXL3 NUMERICS & INT8 PREFILL TESTS PASSED\n");
    return 0;
}
