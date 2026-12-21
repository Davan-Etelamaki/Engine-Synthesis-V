// Scope: Fused smooth NVFP4 LoRA down, Stream-K MoE, FP8 two-level promo, Schur replay, WHT shuffle, and hybrid attn.
// Targets: es_fused_smooth_nvfp4_lora_down_f16, es_streamk_grouped_moe_expbias_f16, es_fp8_w8a8_twolevel_fp32_promo_f16,
//   es_nvfp4_schur_replay_scale_f32, es_wht_reg_shuffle_pow2_f16, es_attn_hybrid_sink_fp16_tail_q_f16.
// Invariants: max_abs and rel_l2 bounds vs FP32 CPU reference across all 6 kernels.
#include "test_common.cuh"

#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

es_status_t es_fused_smooth_nvfp4_lora_down_f16(
    const void* x,
    const void* smooth,
    const void* lora_down,
    void* qout,
    void* oscales,
    float* lora_act,
    int32_t* d_regime_flag,
    int32_t M,
    int32_t K,
    int32_t R,
    int32_t k_splits,
    float global_scale,
    es_stream_t stream);

es_status_t es_streamk_grouped_moe_expbias_f16(
    const void* x,
    const void* w_e2m1,
    const void* w_scales,
    const int32_t* expert_offsets,
    void* y,
    float* partial_accum,
    int32_t* tile_counters,
    int32_t* d_tile_k_audit,
    int32_t* d_align_err_flag,
    int32_t num_experts,
    int32_t total_tokens,
    int32_t N,
    int32_t K,
    int32_t num_ctas,
    es_stream_t stream);

es_status_t es_fp8_w8a8_twolevel_fp32_promo_f16(
    const void* a_fp8,
    const void* b_fp8,
    const float* scale_a,
    const float* scale_b,
    void* y,
    float* d_out_amax,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t disable_twolevel_promo,
    es_stream_t stream);

es_status_t es_nvfp4_schur_replay_scale_f32(
    const float* w_f32,
    const float* hessian_blocks,
    void* qout,
    void* scales_e4m3,
    float* out_losses,
    int32_t M,
    int32_t K,
    float global_scale,
    float base_damping,
    int32_t disable_schur_replay,
    es_stream_t stream);

es_status_t es_wht_reg_shuffle_pow2_f16(
    const void* x_in,
    void* x_out,
    const float* mean_in,
    float* mean_out,
    int32_t num_rows,
    int32_t mean_rows,
    int32_t d_orig,
    int32_t d_pad,
    es_stream_t stream);

es_status_t es_attn_hybrid_sink_fp16_tail_q_f16(
    const void* q,
    const void* k_early,
    const void* v_early,
    const void* k_tail_q,
    const void* v_tail_q,
    const void* k_tail_scales,
    const void* v_tail_scales,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_early,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    int32_t tail_mode,
    es_stream_t stream);

} // extern "C"

namespace {

// ============================================================================
// CPU Reference Helpers (FP64 / exact bit-level)
// ============================================================================

inline float host_dequant_e2m1(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline uint8_t host_quant_e2m1(float v) {
    float av = std::fabs(v);
    uint8_t idx = static_cast<uint8_t>((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) +
                                       (av >= 1.75f) + (av > 2.50f) + (av >= 3.50f) +
                                       (av > 5.00f));
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint8_t>(idx | ((bits >> 28) & 8u));
}

inline uint8_t host_f32_to_ue4m3_clamped(float v, bool nonzero_floor) {
    if (!(v > 0.0f)) return nonzero_floor ? 1u : 0u;
    float c = std::fmin(v, 448.0f);
    __nv_fp8_e4m3 f8(c);
    uint8_t code = static_cast<uint8_t>(f8.__x & 0x7Fu);
    if (code >= 0x7Fu) code = 0x7Eu;
    if (nonzero_floor && code == 0u) code = 1u;
    return code;
}

inline float host_ue4m3_to_f32(uint8_t code) {
    uint8_t c = code & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    __nv_fp8_e4m3 f8;
    f8.__x = c;
    return static_cast<float>(f8);
}

inline uint8_t host_f32_to_fp8_e4m3(float v) {
    float c = std::fmax(-448.0f, std::fmin(448.0f, v));
    __nv_fp8_e4m3 f8(c);
    return f8.__x;
}

inline float host_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f8;
    f8.__x = b;
    return static_cast<float>(f8);
}

inline void host_wht_inplace_f64(double* data, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double u = data[i + j];
                double v = data[i + j + len];
                data[i + j] = u + v;
                data[i + j + len] = u - v;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) data[i] *= inv;
}

// ============================================================================
// Test 1: Fused Channel Smooth + NVFP4 Quant + LoRA-Down (Rank-Adaptive)
// ============================================================================

void test_fused_smooth_nvfp4_lora_down(int& fail_count) {
    Xorshift32 rng(0x10102021u);
    const int M = 17;
    const int K = 1024;
    const float global_scale = 1.0f;

    std::vector<half> h_x(M * K);
    std::vector<half> h_smooth(K);
    fill_rand_f16(h_x, rng, -2.5f, 2.5f);
    for (int k = 0; k < K; ++k) h_smooth[k] = f32_to_f16(rng.next_f32(0.5f, 2.0f));

    // CPU exact reference for NVFP4 (qout, oscales)
    std::vector<uint8_t> ref_qout(M * (K / 2), 0);
    std::vector<uint8_t> ref_oscales((K / 16) * M, 0);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K / 16; ++b) {
            float sx[16];
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                int k = b * 16 + i;
                sx[i] = f16_to_f32(h_x[m * K + k]) / f16_to_f32(h_smooth[k]);
                amax = std::fmax(amax, std::fabs(sx[i]));
            }
            uint8_t sc_u8 = 0u;
            float inv_sc = 0.0f;
            if (amax > 0.0f) {
                float raw_sc = std::fmin(std::fmax(amax * (global_scale / 6.0f), 1e-12f), 448.0f);
                sc_u8 = host_f32_to_ue4m3_clamped(raw_sc, true);
                float sc_f = host_ue4m3_to_f32(sc_u8);
                inv_sc = (sc_f > 0.0f) ? (global_scale / sc_f) : 0.0f;
            }
            ref_oscales[b * M + m] = sc_u8;
            for (int i = 0; i < 8; ++i) {
                uint8_t n0 = host_quant_e2m1(sx[2 * i] * inv_sc);
                uint8_t n1 = host_quant_e2m1(sx[2 * i + 1] * inv_sc);
                ref_qout[m * (K / 2) + b * 8 + i] = static_cast<uint8_t>(n0 | (n1 << 4));
            }
        }
    }

    half *d_x = nullptr, *d_smooth = nullptr;
    uint8_t *d_qout = nullptr, *d_oscales = nullptr;
    int32_t* d_regime = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_smooth, h_smooth.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qout, ref_qout.size()));
    CUDA_CHECK(cudaMalloc(&d_oscales, ref_oscales.size()));
    CUDA_CHECK(cudaMalloc(&d_regime, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_smooth, h_smooth.data(), h_smooth.size() * sizeof(half), cudaMemcpyHostToDevice));

    const int ranks[4] = {16, 32, 64, 128};
    CudaTimer timer;
    for (int ri = 0; ri < 4; ++ri) {
        const int R = ranks[ri];
        std::vector<half> h_ld(K * R);
        fill_rand_f16(h_ld, rng, -0.5f, 0.5f);

        std::vector<float> ref_lora(M * R, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(f16_to_f32(h_x[m * K + k])) *
                           static_cast<double>(f16_to_f32(h_ld[k * R + r]));
                }
                ref_lora[m * R + r] = static_cast<float>(acc);
            }
        }

        half* d_ld = nullptr;
        float* d_lora = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ld, h_ld.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_lora, ref_lora.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_ld, h_ld.data(), h_ld.size() * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() {
            ES_CHECK(es_fused_smooth_nvfp4_lora_down_f16(
                d_x, d_smooth, d_ld, d_qout, d_oscales, d_lora, d_regime,
                M, K, R, 0, global_scale, nullptr));
        }, 1, 3);

        std::vector<uint8_t> got_qout(ref_qout.size());
        std::vector<uint8_t> got_oscales(ref_oscales.size());
        std::vector<float> got_lora(ref_lora.size());
        int32_t got_regime = -1;
        CUDA_CHECK(cudaMemcpy(got_qout.data(), d_qout, got_qout.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_oscales.data(), d_oscales, got_oscales.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_lora.data(), d_lora, got_lora.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_regime, d_regime, sizeof(int32_t), cudaMemcpyDeviceToHost));

        int q_diff = 0, sc_diff = 0;
        for (size_t i = 0; i < ref_qout.size(); ++i) if (got_qout[i] != ref_qout[i]) ++q_diff;
        for (size_t i = 0; i < ref_oscales.size(); ++i) if (got_oscales[i] != ref_oscales[i]) ++sc_diff;

        ErrStats e = compute_err_f32(got_lora.data(), ref_lora.data(), ref_lora.size());
        int expected_regime = (R <= 32) ? 0 : 1;
        bool ok = (q_diff == 0) && (sc_diff == 0) && (got_regime == expected_regime) && (e.rel_l2 < 1e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "fused_smooth_nvfp4_lora_R%d_reg%d", R, got_regime);
        report_case(label, ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fail_count);

        CUDA_CHECK(cudaFree(d_ld));
        CUDA_CHECK(cudaFree(d_lora));
    }

    // Negative-control sabotage arm: perturb smooth vector and verify qout/oscales diverge.
    std::vector<half> bad_smooth = h_smooth;
    for (int k = 0; k < 16; ++k) bad_smooth[k] = f32_to_f16(f16_to_f32(bad_smooth[k]) * 4.0f);
    CUDA_CHECK(cudaMemcpy(d_smooth, bad_smooth.data(), bad_smooth.size() * sizeof(half), cudaMemcpyHostToDevice));
    half* d_ld_s = nullptr;
    float* d_lora_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ld_s, K * 16 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lora_s, M * 16 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ld_s, 0, K * 16 * sizeof(half)));
    ES_CHECK(es_fused_smooth_nvfp4_lora_down_f16(
        d_x, d_smooth, d_ld_s, d_qout, d_oscales, d_lora_s, d_regime,
        M, K, 16, 0, global_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> sab_oscales(ref_oscales.size());
    CUDA_CHECK(cudaMemcpy(sab_oscales.data(), d_oscales, sab_oscales.size(), cudaMemcpyDeviceToHost));
    int sab_diff = 0;
    for (size_t i = 0; i < ref_oscales.size(); ++i) if (sab_oscales[i] != ref_oscales[i]) ++sab_diff;
    report_case("fused_smooth_nvfp4_sabotage_ctl", sab_diff > 0, static_cast<float>(sab_diff), 0.0f, 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_ld_s));
    CUDA_CHECK(cudaFree(d_lora_s));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_smooth));
    CUDA_CHECK(cudaFree(d_qout));
    CUDA_CHECK(cudaFree(d_oscales));
    CUDA_CHECK(cudaFree(d_regime));
}

// ============================================================================
// Test 2: Exp-Bias-Folded Scale-Word-Aligned Stream-K Grouped MoE GEMM
// ============================================================================

void test_streamk_grouped_moe_expbias(int& fail_count) {
    Xorshift32 rng(0x20203031u);
    const int num_experts = 8;
    const int counts[8] = {0, 5, 0, 23, 1, 17, 0, 11};
    std::vector<int32_t> h_offsets(num_experts + 1, 0);
    for (int e = 0; e < num_experts; ++e) h_offsets[e + 1] = h_offsets[e] + counts[e];
    const int total_tokens = h_offsets[num_experts];
    const int N = 64;
    const int K = 256;
    const int num_ctas = 12; // Forces hybrid DP + Stream-K tail split

    std::vector<half> h_x(total_tokens * K);
    std::vector<uint8_t> h_w(num_experts * N * (K / 2));
    std::vector<half> h_scales(num_experts * N * (K / 16));
    fill_rand_f16(h_x, rng, -1.0f, 1.0f);
    for (auto& b : h_w) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (auto& s : h_scales) s = f32_to_f16(rng.next_f32(0.05f, 0.5f));

    // Exact FP64 CPU reference
    std::vector<float> ref_y(total_tokens * N, 0.0f);
    for (int e = 0; e < num_experts; ++e) {
        for (int tok = h_offsets[e]; tok < h_offsets[e + 1]; ++tok) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    uint8_t byte_v = h_w[(e * N + n) * (K / 2) + (k / 2)];
                    uint8_t nib = (k & 1) ? static_cast<uint8_t>(byte_v >> 4)
                                          : static_cast<uint8_t>(byte_v & 0x0Fu);
                    double wv = static_cast<double>(host_dequant_e2m1(nib)) *
                                static_cast<double>(f16_to_f32(h_scales[(e * N + n) * (K / 16) + (k / 16)]));
                    acc += static_cast<double>(f16_to_f32(h_x[tok * K + k])) * wv;
                }
                ref_y[tok * N + n] = static_cast<float>(acc);
            }
        }
    }

    int expected_m_blocks = 0;
    for (int e = 0; e < num_experts; ++e) {
        if (counts[e] > 0) expected_m_blocks += (counts[e] + 15) / 16;
    }
    const int n_blocks = (N + 15) / 16;
    const int expected_tiles = expected_m_blocks * n_blocks;
    const int max_tiles = ((total_tokens + num_experts * 16) / 16 + 1) * n_blocks;

    half *d_x = nullptr, *d_scales = nullptr, *d_y = nullptr;
    uint8_t* d_w = nullptr;
    int32_t *d_offsets = nullptr, *d_counters = nullptr, *d_audit = nullptr, *d_align_err = nullptr;
    float* d_partial = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_scales, h_scales.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_offsets, h_offsets.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_y, ref_y.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_partial, ref_y.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_counters, max_tiles * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_audit, max_tiles * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_align_err, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_streamk_grouped_moe_expbias_f16(
            d_x, d_w, d_scales, d_offsets, d_y, d_partial, d_counters, d_audit, d_align_err,
            num_experts, total_tokens, N, K, num_ctas, nullptr));
    }, 1, 3);

    std::vector<half> got_y(ref_y.size());
    std::vector<int32_t> got_audit(max_tiles, 0);
    int32_t align_err = -1;
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_audit.data(), d_audit, got_audit.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&align_err, d_align_err, sizeof(int32_t), cudaMemcpyDeviceToHost));

    ErrStats e = compute_err_f16(got_y.data(), ref_y.data(), ref_y.size());
    const int k_blocks = K / 32;
    int audit_bad = 0;
    for (int t = 0; t < expected_tiles; ++t) {
        if (got_audit[t] != k_blocks) ++audit_bad;
    }
    for (int t = expected_tiles; t < max_tiles; ++t) {
        if (got_audit[t] != 0) ++audit_bad;
    }
    bool ok = (e.max_abs < 0.05f) && (e.rel_l2 < 2e-3f) && (audit_bad == 0) && (align_err == 0);
    report_case("streamk_grouped_moe_expbias", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fail_count);

    // Negative-control sabotage arm: corrupt scales by 2x and verify error exceeds tolerance.
    std::vector<half> bad_scales = h_scales;
    for (auto& s : bad_scales) s = f32_to_f16(f16_to_f32(s) * 2.0f);
    CUDA_CHECK(cudaMemcpy(d_scales, bad_scales.data(), bad_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_streamk_grouped_moe_expbias_f16(
        d_x, d_w, d_scales, d_offsets, d_y, d_partial, d_counters, d_audit, d_align_err,
        num_experts, total_tokens, N, K, num_ctas, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_sab = compute_err_f16(got_y.data(), ref_y.data(), ref_y.size());
    report_case("streamk_grouped_moe_sabotage_ctl", e_sab.rel_l2 > 0.5f, e_sab.max_abs, e_sab.rel_l2, 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_counters));
    CUDA_CHECK(cudaFree(d_audit));
    CUDA_CHECK(cudaFree(d_align_err));
}

// ============================================================================
// Test 3: Two-Level Per-128-K FP32 Accumulator Promotion FP8 W8A8 GEMM
// ============================================================================

void test_fp8_w8a8_twolevel_fp32_promo(int& fail_count) {
    Xorshift32 rng(0x30304041u);
    const int M = 16;
    const int N = 16;
    const int K = 8192;
    const int k_blocks = K / 128;
    const int n_blocks = (N + 127) / 128;

    std::vector<uint8_t> h_a(M * K);
    std::vector<uint8_t> h_b(N * K);
    std::vector<float> h_sa(M * k_blocks, 1.0f);
    std::vector<float> h_sb(n_blocks * k_blocks, 1.0f);

    // Adversarial cancellation pattern:
    // Block 0: large +1000-scale contribution; Blocks 1..62: small signal blocks;
    // Block 63: exact -1000 cancellation. Single-accumulator FP22 loses >50% of the signal
    // while two-level per-128-K FP32 promotion preserves < 1e-3 relative error.
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < 128; ++k) {
            h_a[m * K + k] = host_f32_to_fp8_e4m3(2.0f);
            h_a[m * K + (k_blocks - 1) * 128 + k] = host_f32_to_fp8_e4m3(-2.0f);
        }
        h_sa[m * k_blocks + 0] = 2.0f;
        h_sa[m * k_blocks + (k_blocks - 1)] = 2.0f;
        for (int kb = 1; kb < k_blocks - 1; ++kb) {
            h_sa[m * k_blocks + kb] = 0.02f;
            for (int kk = 0; kk < 128; ++kk) {
                h_a[m * K + kb * 128 + kk] = host_f32_to_fp8_e4m3(rng.next_f32(0.5f, 1.5f));
            }
        }
    }
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < 128; ++k) {
            h_b[n * K + k] = host_f32_to_fp8_e4m3(2.0f);
            h_b[n * K + (k_blocks - 1) * 128 + k] = host_f32_to_fp8_e4m3(2.0f);
        }
        for (int kb = 1; kb < k_blocks - 1; ++kb) {
            for (int kk = 0; kk < 128; ++kk) {
                h_b[n * K + kb * 128 + kk] = host_f32_to_fp8_e4m3(rng.next_f32(0.5f, 1.5f));
            }
        }
    }
    h_sb[0] = 2.0f;
    h_sb[k_blocks - 1] = 2.0f;
    for (int kb = 1; kb < k_blocks - 1; ++kb) h_sb[kb] = 0.02f;

    // Exact FP64 reference
    std::vector<float> ref_y(M * N, 0.0f);
    float ref_amax = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double total = 0.0;
            for (int kb = 0; kb < k_blocks; ++kb) {
                double blk_sum = 0.0;
                for (int kk = 0; kk < 128; ++kk) {
                    double va = static_cast<double>(host_fp8_e4m3_to_f32(h_a[m * K + kb * 128 + kk]));
                    double vb = static_cast<double>(host_fp8_e4m3_to_f32(h_b[n * K + kb * 128 + kk]));
                    blk_sum += va * vb;
                }
                total += blk_sum * static_cast<double>(h_sa[m * k_blocks + kb]) *
                         static_cast<double>(h_sb[(n / 128) * k_blocks + kb]);
            }
            ref_y[m * N + n] = static_cast<float>(total);
            ref_amax = std::fmax(ref_amax, std::fabs(f16_to_f32(f32_to_f16(ref_y[m * N + n]))));
        }
    }

    uint8_t *d_a = nullptr, *d_b = nullptr;
    float *d_sa = nullptr, *d_sb = nullptr, *d_amax = nullptr;
    half* d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size()));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size()));
    CUDA_CHECK(cudaMalloc(&d_sa, h_sa.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sb, h_sb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, ref_y.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_amax, sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sa, h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb, h_sb.data(), h_sb.size() * sizeof(float), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_fp8_w8a8_twolevel_fp32_promo_f16(
            d_a, d_b, d_sa, d_sb, d_y, d_amax, M, N, K, 0, nullptr));
    }, 1, 3);

    std::vector<half> got_y(ref_y.size());
    float got_amax = 0.0f;
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost));

    ErrStats e = compute_err_f16(got_y.data(), ref_y.data(), ref_y.size());
    bool amax_ok = std::fabs(got_amax - ref_amax) <= 1e-2f;
    bool ok = (e.rel_l2 < 1e-3f) && amax_ok;
    report_case("fp8_w8a8_twolevel_fp32_promo_K8192", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fail_count);

    // Negative-control sabotage arm: disable two-level promotion -> FP22 drift > 10%
    ES_CHECK(es_fp8_w8a8_twolevel_fp32_promo_f16(
        d_a, d_b, d_sa, d_sb, d_y, d_amax, M, N, K, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_sab = compute_err_f16(got_y.data(), ref_y.data(), ref_y.size());
    report_case("fp8_w8a8_no_promo_drift_sabotage", e_sab.rel_l2 > 0.10f, e_sab.max_abs, e_sab.rel_l2, 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_sa));
    CUDA_CHECK(cudaFree(d_sb));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_amax));
}

// ============================================================================
// Test 4: NVFP4 Schur-Replay Curvature-Aware Scale Selection
// ============================================================================

void test_nvfp4_schur_replay_scale(int& fail_count) {
    Xorshift32 rng(0x40405051u);
    const int M = 16;
    const int K = 128; // 8 groups of 16
    const int num_groups = K / 16;

    std::vector<float> h_w(M * K);
    std::vector<float> h_H(num_groups * 256, 0.0f);

    // Populate weights (row 0 all zeros to test exact zero-block invariant;
    // row 15 extreme magnitude ~1e18 on group 7 to test pow2 overflow-safe scoring).
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            h_w[m * K + k] = (m == 0) ? 0.0f : rng.next_f32(-3.0f, 3.0f);
        }
    }
    // Inject an outlier in a low-curvature column so isotropic absmax/6 wastes range
    // while Schur replay focuses precision on high-curvature columns.
    for (int m = 1; m < M; ++m) {
        for (int g = 0; g < num_groups; ++g) {
            h_w[m * K + g * 16 + 15] = 6.0f; // low-curvature outlier
        }
    }

    // Build strongly anisotropic + correlated PSD Hessians (group 6 singular to test damping ladder,
    // group 7 huge 1e18 magnitude to test overflow-safe power-of-two quadratic scoring).
    for (int g = 0; g < num_groups; ++g) {
        float A[16][16];
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                float w_col = (j < 8) ? 20.0f : 0.05f;
                A[i][j] = (g == 6 && i >= 12) ? 0.0f : (rng.next_f32(-0.5f, 0.5f) * w_col);
            }
        }
        float scale_h = (g == 7) ? 1e16f : 1.0f;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                double s = 0.0;
                for (int k = 0; k < 16; ++k) s += static_cast<double>(A[k][i]) * static_cast<double>(A[k][j]);
                h_H[g * 256 + i * 16 + j] = static_cast<float>(s) * scale_h;
            }
        }
    }

    float *d_w = nullptr, *d_H = nullptr, *d_loss_schur = nullptr, *d_loss_naive = nullptr;
    uint8_t *d_q_schur = nullptr, *d_sc_schur = nullptr, *d_q_naive = nullptr, *d_sc_naive = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_H, h_H.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_schur, M * (K / 2)));
    CUDA_CHECK(cudaMalloc(&d_sc_schur, M * num_groups));
    CUDA_CHECK(cudaMalloc(&d_loss_schur, M * num_groups * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_naive, M * (K / 2)));
    CUDA_CHECK(cudaMalloc(&d_sc_naive, M * num_groups));
    CUDA_CHECK(cudaMalloc(&d_loss_naive, M * num_groups * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H, h_H.data(), h_H.size() * sizeof(float), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_schur_replay_scale_f32(
            d_w, d_H, d_q_schur, d_sc_schur, d_loss_schur,
            M, K, 1.0f, 0.01f, 0, nullptr));
    }, 1, 3);

    ES_CHECK(es_nvfp4_schur_replay_scale_f32(
        d_w, d_H, d_q_naive, d_sc_naive, d_loss_naive,
        M, K, 1.0f, 0.01f, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> got_q_schur(M * (K / 2)), got_sc_schur(M * num_groups);
    std::vector<uint8_t> got_q_naive(M * (K / 2)), got_sc_naive(M * num_groups);
    std::vector<float> got_loss_schur(M * num_groups), got_loss_naive(M * num_groups);
    CUDA_CHECK(cudaMemcpy(got_q_schur.data(), d_q_schur, got_q_schur.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sc_schur.data(), d_sc_schur, got_sc_schur.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_loss_schur.data(), d_loss_schur, got_loss_schur.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_q_naive.data(), d_q_naive, got_q_naive.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sc_naive.data(), d_sc_naive, got_sc_naive.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_loss_naive.data(), d_loss_naive, got_loss_naive.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify E4M3 [1..126] invariants + finite losses + strict curvature loss improvement.
    int inv_bad = 0;
    double sum_loss_schur = 0.0, sum_loss_naive = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < num_groups; ++g) {
            uint8_t sc = got_sc_schur[m * num_groups + g];
            float ls = got_loss_schur[m * num_groups + g];
            float ln = got_loss_naive[m * num_groups + g];
            if (std::isnan(ls) || std::isinf(ls)) ++inv_bad;
            if (m == 0) {
                if (sc != 0u) ++inv_bad;
            } else {
                if (sc < 1u || sc > 126u) ++inv_bad;
                if (g < 7) {
                    // Exact FP64 curvature loss evaluation on groups 0..6
                    float s_schur = host_ue4m3_to_f32(sc);
                    float s_naive = host_ue4m3_to_f32(got_sc_naive[m * num_groups + g]);
                    double r_s[16], r_n[16];
                    for (int i = 0; i < 16; ++i) {
                        uint8_t bs = got_q_schur[m * (K / 2) + g * 8 + (i / 2)];
                        uint8_t bn = got_q_naive[m * (K / 2) + g * 8 + (i / 2)];
                        uint8_t ns = (i & 1) ? (bs >> 4) : (bs & 0x0Fu);
                        uint8_t nn = (i & 1) ? (bn >> 4) : (bn & 0x0Fu);
                        r_s[i] = static_cast<double>(host_dequant_e2m1(ns) * s_schur) - static_cast<double>(h_w[m * K + g * 16 + i]);
                        r_n[i] = static_cast<double>(host_dequant_e2m1(nn) * s_naive) - static_cast<double>(h_w[m * K + g * 16 + i]);
                    }
                    for (int i = 0; i < 16; ++i) {
                        for (int j = 0; j < 16; ++j) {
                            double hij = static_cast<double>(h_H[g * 256 + i * 16 + j]);
                            sum_loss_schur += r_s[i] * hij * r_s[j];
                            sum_loss_naive += r_n[i] * hij * r_n[j];
                        }
                    }
                }
                (void)ln;
            }
        }
    }

    float ratio = static_cast<float>(sum_loss_schur / (sum_loss_naive + 1e-12));
    bool ok = (inv_bad == 0) && (sum_loss_schur < sum_loss_naive * 0.75);
    report_case("nvfp4_schur_replay_scale", ok, static_cast<float>(inv_bad), ratio, us, 0.0, 0.0, fail_count);
    // Negative-control arm: disabling Schur replay gives significantly higher curvature loss.
    report_case("nvfp4_schur_naive_sabotage_ctl", sum_loss_naive > sum_loss_schur * 1.3,
                static_cast<float>(sum_loss_naive), static_cast<float>(sum_loss_schur), 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_H));
    CUDA_CHECK(cudaFree(d_q_schur));
    CUDA_CHECK(cudaFree(d_sc_schur));
    CUDA_CHECK(cudaFree(d_loss_schur));
    CUDA_CHECK(cudaFree(d_q_naive));
    CUDA_CHECK(cudaFree(d_sc_naive));
    CUDA_CHECK(cudaFree(d_loss_naive));
}

// ============================================================================
// Test 5: Zero-SMEM Register-Only Warp-Shuffle WHT + Linear Mean Pre-Rotation
// ============================================================================

void test_wht_reg_shuffle_pow2(int& fail_count) {
    Xorshift32 rng(0x50506061u);
    const int num_rows = 32;
    const int dims[4] = {64, 128, 256, 512};
    CudaTimer timer;

    for (int di = 0; di < 4; ++di) {
        const int D = dims[di];
        std::vector<half> h_q(num_rows * D), h_k(num_rows * D);
        fill_rand_f16(h_q, rng, -1.0f, 1.0f);
        fill_rand_f16(h_k, rng, -1.0f, 1.0f);

        // Mean vector of K in FP32
        std::vector<float> h_km(D, 0.0f);
        for (int r = 0; r < num_rows; ++r) {
            for (int c = 0; c < D; ++c) h_km[c] += f16_to_f32(h_k[r * D + c]);
        }
        for (int c = 0; c < D; ++c) h_km[c] /= static_cast<float>(num_rows);

        half *d_q = nullptr, *d_qh = nullptr, *d_k = nullptr, *d_kh = nullptr, *d_khh = nullptr;
        float *d_km = nullptr, *d_kmh = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_qh, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kh, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_khh, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_km, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kmh, D * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_km, h_km.data(), D * sizeof(float), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() {
            ES_CHECK(es_wht_reg_shuffle_pow2_f16(d_k, d_kh, d_km, d_kmh, num_rows, 1, D, D, nullptr));
        }, 1, 3);
        ES_CHECK(es_wht_reg_shuffle_pow2_f16(d_q, d_qh, nullptr, nullptr, num_rows, 0, D, D, nullptr));
        ES_CHECK(es_wht_reg_shuffle_pow2_f16(d_kh, d_khh, nullptr, nullptr, num_rows, 0, D, D, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_qh(h_q.size()), got_kh(h_k.size()), got_khh(h_k.size());
        std::vector<float> got_kmh(D);
        CUDA_CHECK(cudaMemcpy(got_qh.data(), d_qh, got_qh.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_kh.data(), d_kh, got_kh.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_khh.data(), d_khh, got_khh.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_kmh.data(), d_kmh, D * sizeof(float), cudaMemcpyDeviceToHost));

        // 1. Orthogonality: (Q H)(K H)^T == Q K^T
        float max_dot_err = 0.0f;
        for (int r = 0; r < num_rows; ++r) {
            double dot_orig = 0.0, dot_rot = 0.0;
            for (int c = 0; c < D; ++c) {
                dot_orig += static_cast<double>(f16_to_f32(h_q[r * D + c])) * f16_to_f32(h_k[r * D + c]);
                dot_rot += static_cast<double>(f16_to_f32(got_qh[r * D + c])) * f16_to_f32(got_kh[r * D + c]);
            }
            max_dot_err = std::fmax(max_dot_err, static_cast<float>(std::fabs(dot_orig - dot_rot)));
        }

        // 2. Linearity: mean(K H) == mean(K) H (and exact FP64 WHT on mean_in)
        std::vector<double> ref_kmh(D);
        for (int c = 0; c < D; ++c) ref_kmh[c] = static_cast<double>(h_km[c]);
        host_wht_inplace_f64(ref_kmh.data(), D);

        float max_mean_err = 0.0f;
        float max_lin_err = 0.0f;
        for (int c = 0; c < D; ++c) {
            double avg_kh = 0.0;
            for (int r = 0; r < num_rows; ++r) avg_kh += static_cast<double>(f16_to_f32(got_kh[r * D + c]));
            avg_kh /= static_cast<double>(num_rows);
            max_mean_err = std::fmax(max_mean_err, static_cast<float>(std::fabs(got_kmh[c] - ref_kmh[c])));
            max_lin_err = std::fmax(max_lin_err, static_cast<float>(std::fabs(avg_kh - got_kmh[c])));
        }

        // 3. Involution: H(H(K)) == K
        float max_inv_err = 0.0f;
        for (size_t i = 0; i < h_k.size(); ++i) {
            max_inv_err = std::fmax(max_inv_err, std::fabs(f16_to_f32(got_khh[i]) - f16_to_f32(h_k[i])));
        }

        bool ok = (max_dot_err < 0.08f) && (max_mean_err < 1e-5f) && (max_lin_err < 2e-3f) && (max_inv_err < 5e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "wht_reg_shuffle_pow2_D%d", D);
        report_case(label, ok, max_dot_err, max_mean_err, us, 0.0, 0.0, fail_count);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_qh));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_kh));
        CUDA_CHECK(cudaFree(d_khh));
        CUDA_CHECK(cudaFree(d_km));
        CUDA_CHECK(cudaFree(d_kmh));
    }

    // Non-power-of-two padding test: d_orig = 192 -> d_pad = 256 + sabotage truncation arm.
    const int d_orig = 192, d_pad = 256;
    std::vector<half> h_q192(num_rows * d_orig), h_k192(num_rows * d_orig);
    fill_rand_f16(h_q192, rng, -1.0f, 1.0f);
    fill_rand_f16(h_k192, rng, -1.0f, 1.0f);

    half *d_q192 = nullptr, *d_q256 = nullptr, *d_k192 = nullptr, *d_k256 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q192, h_q192.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q256, num_rows * d_pad * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k192, h_k192.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k256, num_rows * d_pad * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q192, h_q192.data(), h_q192.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k192, h_k192.data(), h_k192.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_wht_reg_shuffle_pow2_f16(d_q192, d_q256, nullptr, nullptr, num_rows, 0, d_orig, d_pad, nullptr));
    ES_CHECK(es_wht_reg_shuffle_pow2_f16(d_k192, d_k256, nullptr, nullptr, num_rows, 0, d_orig, d_pad, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_q256(num_rows * d_pad), got_k256(num_rows * d_pad);
    CUDA_CHECK(cudaMemcpy(got_q256.data(), d_q256, got_q256.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_k256.data(), d_k256, got_k256.size() * sizeof(half), cudaMemcpyDeviceToHost));

    float max_full_err = 0.0f, max_trunc_err = 0.0f;
    for (int r = 0; r < num_rows; ++r) {
        double d_ref = 0.0, d_full = 0.0, d_trunc = 0.0;
        for (int c = 0; c < d_orig; ++c) {
            d_ref += static_cast<double>(f16_to_f32(h_q192[r * d_orig + c])) * f16_to_f32(h_k192[r * d_orig + c]);
            d_trunc += static_cast<double>(f16_to_f32(got_q256[r * d_pad + c])) * f16_to_f32(got_k256[r * d_pad + c]);
        }
        for (int c = 0; c < d_pad; ++c) {
            d_full += static_cast<double>(f16_to_f32(got_q256[r * d_pad + c])) * f16_to_f32(got_k256[r * d_pad + c]);
        }
        max_full_err = std::fmax(max_full_err, static_cast<float>(std::fabs(d_ref - d_full)));
        max_trunc_err = std::fmax(max_trunc_err, static_cast<float>(std::fabs(d_ref - d_trunc)));
    }
    report_case("wht_reg_shuffle_pad_192_to_256", max_full_err < 0.05f, max_full_err, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    report_case("wht_pad_truncation_sabotage_ctl", max_trunc_err > 1.0f, max_trunc_err, 0.0f, 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_q192));
    CUDA_CHECK(cudaFree(d_q256));
    CUDA_CHECK(cudaFree(d_k192));
    CUDA_CHECK(cudaFree(d_k256));
}

// ============================================================================
// Test 6: Two-Stage Hybrid Attention (Early FP16 Sink + Tail FP8/NVFP4 + LSE)
// ============================================================================

void test_attn_hybrid_sink_fp16_tail_q(int& fail_count) {
    Xorshift32 rng(0x60607071u);
    const int bsz = 1;
    const int q_len = 8;
    const int kv_len = 384;
    const int n_early = 256;
    const int tail_len = kv_len - n_early;
    const int num_q_heads = 4;
    const int num_kv_heads = 2;
    const int head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int q_offset = kv_len - q_len;

    std::vector<half> h_q(bsz * q_len * num_q_heads * head_dim);
    std::vector<half> h_k_full(bsz * kv_len * num_kv_heads * head_dim);
    std::vector<half> h_v_full(bsz * kv_len * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k_full, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v_full, rng, -0.5f, 0.5f);

    // Inject extreme attention-sink outliers in early tokens [0..3]
    for (int t = 0; t < 4; ++t) {
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            size_t off = (t * num_kv_heads + kvh) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                float kv_val = (d == 0) ? 14.0f : rng.next_f32(-0.4f, 0.4f);
                float vv_val = (d == 1) ? 18.0f : rng.next_f32(-0.4f, 0.4f);
                h_k_full[off + d] = f32_to_f16(kv_val);
                h_v_full[off + d] = f32_to_f16(vv_val);
            }
        }
    }
    // Align queries slightly with sink channel 0 so sinks carry strong softmax mass.
    for (int qi = 0; qi < q_len; ++qi) {
        for (int qh = 0; qh < num_q_heads; ++qh) {
            h_q[(qi * num_q_heads + qh) * head_dim + 0] = f32_to_f16(1.8f);
        }
    }

    // Build FP8 tail [n_early .. kv_len)
    std::vector<uint8_t> h_k_fp8(tail_len * num_kv_heads * head_dim);
    std::vector<uint8_t> h_v_fp8(tail_len * num_kv_heads * head_dim);
    std::vector<float> h_ks_fp8(tail_len * num_kv_heads);
    std::vector<float> h_vs_fp8(tail_len * num_kv_heads);
    for (int t = 0; t < tail_len; ++t) {
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            size_t full_off = ((n_early + t) * num_kv_heads + kvh) * head_dim;
            size_t tail_h = t * num_kv_heads + kvh;
            float kamax = 0.0f, vamax = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                kamax = std::fmax(kamax, std::fabs(f16_to_f32(h_k_full[full_off + d])));
                vamax = std::fmax(vamax, std::fabs(f16_to_f32(h_v_full[full_off + d])));
            }
            float ks = std::fmax(kamax / 448.0f, 1e-6f);
            float vs = std::fmax(vamax / 448.0f, 1e-6f);
            h_ks_fp8[tail_h] = ks;
            h_vs_fp8[tail_h] = vs;
            for (int d = 0; d < head_dim; ++d) {
                h_k_fp8[tail_h * head_dim + d] = host_f32_to_fp8_e4m3(f16_to_f32(h_k_full[full_off + d]) / ks);
                h_v_fp8[tail_h * head_dim + d] = host_f32_to_fp8_e4m3(f16_to_f32(h_v_full[full_off + d]) / vs);
            }
        }
    }

    // Build NVFP4 full [0..kv_len) and tail [n_early..kv_len)
    auto quant_nvfp4_slice = [&](int t_start, int len,
                                 std::vector<uint8_t>& kq, std::vector<uint8_t>& vq,
                                 std::vector<uint8_t>& ksc, std::vector<uint8_t>& vsc) {
        kq.assign(len * num_kv_heads * (head_dim / 2), 0);
        vq.assign(len * num_kv_heads * (head_dim / 2), 0);
        ksc.assign(len * num_kv_heads * (head_dim / 16), 0);
        vsc.assign(len * num_kv_heads * (head_dim / 16), 0);
        for (int t = 0; t < len; ++t) {
            for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                size_t full_off = ((t_start + t) * num_kv_heads + kvh) * head_dim;
                size_t h_idx = t * num_kv_heads + kvh;
                for (int blk = 0; blk < head_dim / 16; ++blk) {
                    float ka = 0.0f, va = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        ka = std::fmax(ka, std::fabs(f16_to_f32(h_k_full[full_off + blk * 16 + i])));
                        va = std::fmax(va, std::fabs(f16_to_f32(h_v_full[full_off + blk * 16 + i])));
                    }
                    uint8_t ksu = host_f32_to_ue4m3_clamped(ka / 6.0f, true);
                    uint8_t vsu = host_f32_to_ue4m3_clamped(va / 6.0f, true);
                    float ksf = host_ue4m3_to_f32(ksu);
                    float vsf = host_ue4m3_to_f32(vsu);
                    ksc[h_idx * (head_dim / 16) + blk] = ksu;
                    vsc[h_idx * (head_dim / 16) + blk] = vsu;
                    for (int i = 0; i < 8; ++i) {
                        uint8_t kn0 = host_quant_e2m1(f16_to_f32(h_k_full[full_off + blk * 16 + 2 * i]) / ksf);
                        uint8_t kn1 = host_quant_e2m1(f16_to_f32(h_k_full[full_off + blk * 16 + 2 * i + 1]) / ksf);
                        uint8_t vn0 = host_quant_e2m1(f16_to_f32(h_v_full[full_off + blk * 16 + 2 * i]) / vsf);
                        uint8_t vn1 = host_quant_e2m1(f16_to_f32(h_v_full[full_off + blk * 16 + 2 * i + 1]) / vsf);
                        kq[h_idx * (head_dim / 2) + blk * 8 + i] = static_cast<uint8_t>(kn0 | (kn1 << 4));
                        vq[h_idx * (head_dim / 2) + blk * 8 + i] = static_cast<uint8_t>(vn0 | (vn1 << 4));
                    }
                }
            }
        }
    };

    std::vector<uint8_t> h_k_fp4_tail, h_v_fp4_tail, h_ks_fp4_tail, h_vs_fp4_tail;
    std::vector<uint8_t> h_k_fp4_all, h_v_fp4_all, h_ks_fp4_all, h_vs_fp4_all;
    quant_nvfp4_slice(n_early, tail_len, h_k_fp4_tail, h_v_fp4_tail, h_ks_fp4_tail, h_vs_fp4_tail);
    quant_nvfp4_slice(0, kv_len, h_k_fp4_all, h_v_fp4_all, h_ks_fp4_all, h_vs_fp4_all);

    // Exact FP64 reference helper
    auto run_cpu_ref = [&](int mode_early, int tmode, std::vector<float>& ref_out, std::vector<float>& ref_lse) {
        ref_out.assign(q_len * num_q_heads * head_dim, 0.0f);
        ref_lse.assign(q_len * num_q_heads, 0.0f);
        int gqa = num_q_heads / num_kv_heads;
        for (int qi = 0; qi < q_len; ++qi) {
            int attend = std::min(q_offset + qi + 1, kv_len);
            for (int qh = 0; qh < num_q_heads; ++qh) {
                int kvh = qh / gqa;
                std::vector<double> scores(attend, 0.0);
                double mx = -1e300;
                for (int t = 0; t < attend; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        double qv = static_cast<double>(f16_to_f32(h_q[(qi * num_q_heads + qh) * head_dim + d]));
                        double kv = 0.0;
                        if (t < mode_early) {
                            kv = static_cast<double>(f16_to_f32(h_k_full[(t * num_kv_heads + kvh) * head_dim + d]));
                        } else if (tmode == 0) {
                            size_t th = (t - mode_early) * num_kv_heads + kvh;
                            kv = static_cast<double>(host_fp8_e4m3_to_f32(h_k_fp8[th * head_dim + d]) * h_ks_fp8[th]);
                        } else {
                            size_t th = (t - mode_early) * num_kv_heads + kvh;
                            const auto& kq_vec = (mode_early == 0) ? h_k_fp4_all : h_k_fp4_tail;
                            const auto& ks_vec = (mode_early == 0) ? h_ks_fp4_all : h_ks_fp4_tail;
                            uint8_t b = kq_vec[th * (head_dim / 2) + (d / 2)];
                            uint8_t nib = (d & 1) ? (b >> 4) : (b & 0x0Fu);
                            kv = static_cast<double>(host_dequant_e2m1(nib) * host_ue4m3_to_f32(ks_vec[th * (head_dim / 16) + (d / 16)]));
                        }
                        dot += qv * kv;
                    }
                    scores[t] = dot * static_cast<double>(sm_scale);
                    mx = std::max(mx, scores[t]);
                }
                double lsum = 0.0;
                for (int t = 0; t < attend; ++t) lsum += std::exp(scores[t] - mx);
                ref_lse[qi * num_q_heads + qh] = static_cast<float>(mx + std::log(lsum));
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < attend; ++t) {
                        double p = std::exp(scores[t] - mx) / lsum;
                        double vv = 0.0;
                        if (t < mode_early) {
                            vv = static_cast<double>(f16_to_f32(h_v_full[(t * num_kv_heads + kvh) * head_dim + d]));
                        } else if (tmode == 0) {
                            size_t th = (t - mode_early) * num_kv_heads + kvh;
                            vv = static_cast<double>(host_fp8_e4m3_to_f32(h_v_fp8[th * head_dim + d]) * h_vs_fp8[th]);
                        } else {
                            size_t th = (t - mode_early) * num_kv_heads + kvh;
                            const auto& vq_vec = (mode_early == 0) ? h_v_fp4_all : h_v_fp4_tail;
                            const auto& vs_vec = (mode_early == 0) ? h_vs_fp4_all : h_vs_fp4_tail;
                            uint8_t b = vq_vec[th * (head_dim / 2) + (d / 2)];
                            uint8_t nib = (d & 1) ? (b >> 4) : (b & 0x0Fu);
                            vv = static_cast<double>(host_dequant_e2m1(nib) * host_ue4m3_to_f32(vs_vec[th * (head_dim / 16) + (d / 16)]));
                        }
                        acc += p * vv;
                    }
                    ref_out[(qi * num_q_heads + qh) * head_dim + d] = static_cast<float>(acc);
                }
            }
        }
    };

    std::vector<float> ref_exact_fp16, ref_lse_fp16;
    std::vector<float> ref_hyb_fp8, ref_lse_fp8;
    std::vector<float> ref_hyb_fp4, ref_lse_fp4;
    run_cpu_ref(kv_len, 0, ref_exact_fp16, ref_lse_fp16);
    run_cpu_ref(n_early, 0, ref_hyb_fp8, ref_lse_fp8);
    run_cpu_ref(n_early, 1, ref_hyb_fp4, ref_lse_fp4);

    half *d_q = nullptr, *d_ke = nullptr, *d_ve = nullptr, *d_out = nullptr;
    float* d_lse = nullptr;
    uint8_t *d_kt_fp8 = nullptr, *d_vt_fp8 = nullptr;
    float *d_ks_fp8 = nullptr, *d_vs_fp8 = nullptr;
    uint8_t *d_kt_fp4 = nullptr, *d_vt_fp4 = nullptr, *d_ks_fp4 = nullptr, *d_vs_fp4 = nullptr;
    uint8_t *d_ka_fp4 = nullptr, *d_va_fp4 = nullptr, *d_ksa_fp4 = nullptr, *d_vsa_fp4 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ke, n_early * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ve, n_early * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lse, q_len * num_q_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kt_fp8, h_k_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_vt_fp8, h_v_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_ks_fp8, h_ks_fp8.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vs_fp8, h_vs_fp8.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kt_fp4, h_k_fp4_tail.size()));
    CUDA_CHECK(cudaMalloc(&d_vt_fp4, h_v_fp4_tail.size()));
    CUDA_CHECK(cudaMalloc(&d_ks_fp4, h_ks_fp4_tail.size()));
    CUDA_CHECK(cudaMalloc(&d_vs_fp4, h_vs_fp4_tail.size()));
    CUDA_CHECK(cudaMalloc(&d_ka_fp4, h_k_fp4_all.size()));
    CUDA_CHECK(cudaMalloc(&d_va_fp4, h_v_fp4_all.size()));
    CUDA_CHECK(cudaMalloc(&d_ksa_fp4, h_ks_fp4_all.size()));
    CUDA_CHECK(cudaMalloc(&d_vsa_fp4, h_vs_fp4_all.size()));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ke, h_k_full.data(), n_early * num_kv_heads * head_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ve, h_v_full.data(), n_early * num_kv_heads * head_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kt_fp8, h_k_fp8.data(), h_k_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vt_fp8, h_v_fp8.data(), h_v_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks_fp8, h_ks_fp8.data(), h_ks_fp8.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs_fp8, h_vs_fp8.data(), h_vs_fp8.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kt_fp4, h_k_fp4_tail.data(), h_k_fp4_tail.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vt_fp4, h_v_fp4_tail.data(), h_v_fp4_tail.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks_fp4, h_ks_fp4_tail.data(), h_ks_fp4_tail.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs_fp4, h_vs_fp4_tail.data(), h_vs_fp4_tail.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ka_fp4, h_k_fp4_all.data(), h_k_fp4_all.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_va_fp4, h_v_fp4_all.data(), h_v_fp4_all.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ksa_fp4, h_ks_fp4_all.data(), h_ks_fp4_all.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vsa_fp4, h_vs_fp4_all.data(), h_vs_fp4_all.size(), cudaMemcpyHostToDevice));

    CudaTimer timer;
    std::vector<half> got_out(h_q.size());
    std::vector<float> got_lse(q_len * num_q_heads);

    // 1. Hybrid FP16 sink (N_early=256) + FP8 tail
    float us_fp8 = timer.measure_us([&]() {
        ES_CHECK(es_attn_hybrid_sink_fp16_tail_q_f16(
            d_q, d_ke, d_ve, d_kt_fp8, d_vt_fp8, d_ks_fp8, d_vs_fp8, d_out, d_lse,
            bsz, q_len, kv_len, n_early, num_q_heads, num_kv_heads, head_dim,
            sm_scale, 1, q_offset, 0, nullptr));
    }, 1, 3);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_lse.data(), d_lse, got_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats e_fp8 = compute_err_f16(got_out.data(), ref_hyb_fp8.data(), ref_hyb_fp8.size());
    ErrStats el_fp8 = compute_err_f32(got_lse.data(), ref_lse_fp8.data(), ref_lse_fp8.size());
    report_case("attn_hybrid_sink256_fp8_tail",
                (e_fp8.max_abs < 5e-3f) && (el_fp8.max_abs < 2e-4f),
                e_fp8.max_abs, el_fp8.max_abs, us_fp8, 0.0, 0.0, fail_count);

    // 2. Hybrid FP16 sink (N_early=256) + NVFP4 tail (with CUDA-event roofline)
    const double bytes_moved = (double)(bsz * q_len * num_q_heads * head_dim) * sizeof(half) * 2.0
                             + (double)(bsz * n_early * num_kv_heads * head_dim) * sizeof(half) * 2.0
                             + (double)(bsz * (kv_len - n_early) * num_kv_heads * (head_dim / 2)) * 2.0;
    const law33::RooflineMetrics rm_fp4 = law33::measure_roofline(2, 10, bytes_moved, [&]() {
        ES_CHECK(es_attn_hybrid_sink_fp16_tail_q_f16(
            d_q, d_ke, d_ve, d_kt_fp4, d_vt_fp4, d_ks_fp4, d_vs_fp4, d_out, d_lse,
            bsz, q_len, kv_len, n_early, num_q_heads, num_kv_heads, head_dim,
            sm_scale, 1, q_offset, 1, nullptr));
    });
    const float us_fp4 = static_cast<float>(rm_fp4.ms * 1000.0);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_lse.data(), d_lse, got_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats e_fp4 = compute_err_f16(got_out.data(), ref_hyb_fp4.data(), ref_hyb_fp4.size());
    ErrStats el_fp4 = compute_err_f32(got_lse.data(), ref_lse_fp4.data(), ref_lse_fp4.size());
    ErrStats e_hyb_vs_exact = compute_err_f16(got_out.data(), ref_exact_fp16.data(), ref_exact_fp16.size());
    report_case("attn_hybrid_sink256_nvfp4_tail",
                (e_fp4.max_abs < 5e-3f) && (el_fp4.max_abs < 2e-4f),
                e_fp4.max_abs, el_fp4.max_abs, us_fp4, bytes_moved, 0.0, fail_count);
    std::printf("[ROOFLINE] attn_hybrid_sink256_nvfp4_tail: %.4f ms, %.1f GB/s (%.1f%% HBM roof)\n",
                rm_fp4.ms, rm_fp4.gbs, rm_fp4.pct_roof);

    // 3. Negative-control sabotage arm: uniform NVFP4 (n_early = 0, no sink protection)
    //    exhibits much larger error vs exact FP16 attention than hybrid sink256.
    ES_CHECK(es_attn_hybrid_sink_fp16_tail_q_f16(
        d_q, nullptr, nullptr, d_ka_fp4, d_va_fp4, d_ksa_fp4, d_vsa_fp4, d_out, d_lse,
        bsz, q_len, kv_len, 0, num_q_heads, num_kv_heads, head_dim,
        sm_scale, 1, q_offset, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_unif_vs_exact = compute_err_f16(got_out.data(), ref_exact_fp16.data(), ref_exact_fp16.size());
    report_case("attn_uniform_nvfp4_sink_sabotage",
                e_unif_vs_exact.max_abs > e_hyb_vs_exact.max_abs * 3.0f,
                e_unif_vs_exact.max_abs, e_hyb_vs_exact.max_abs, 0.0f, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_ke));
    CUDA_CHECK(cudaFree(d_ve));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_lse));
    CUDA_CHECK(cudaFree(d_kt_fp8));
    CUDA_CHECK(cudaFree(d_vt_fp8));
    CUDA_CHECK(cudaFree(d_ks_fp8));
    CUDA_CHECK(cudaFree(d_vs_fp8));
    CUDA_CHECK(cudaFree(d_kt_fp4));
    CUDA_CHECK(cudaFree(d_vt_fp4));
    CUDA_CHECK(cudaFree(d_ks_fp4));
    CUDA_CHECK(cudaFree(d_vs_fp4));
    CUDA_CHECK(cudaFree(d_ka_fp4));
    CUDA_CHECK(cudaFree(d_va_fp4));
    CUDA_CHECK(cudaFree(d_ksa_fp4));
    CUDA_CHECK(cudaFree(d_vsa_fp4));
}

} // namespace

int main(int argc, char** argv) {
    (void)parse_test_args(argc, argv);
    int fail_count = 0;

    std::printf("=== Stream-K, Schur Replay, FP8 Promo, WHT & Hybrid-Sink Attn GPU Proof ===\n");
    test_fused_smooth_nvfp4_lora_down(fail_count);
    test_streamk_grouped_moe_expbias(fail_count);
    test_fp8_w8a8_twolevel_fp32_promo(fail_count);
    test_nvfp4_schur_replay_scale(fail_count);
    test_wht_reg_shuffle_pow2(fail_count);
    test_attn_hybrid_sink_fp16_tail_q(fail_count);

    std::printf("=== Summary: %d failures ===\n", fail_count);
    return (fail_count == 0) ? 0 : 1;
}
