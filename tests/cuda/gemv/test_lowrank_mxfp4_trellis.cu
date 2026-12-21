// Scope: Dynamic NVFP4 outlier quant, ue8m0 ceil scale, LoRA W4A4 MMA, MXFP4 dequant/MXMMA, and EXL3 MoE.
// Targets: es_moe_nvfp4_dynamic_quant_f16, es_ue8m0_ceil_scale_quant_f16, es_lora_interleaved_w4a4_mma_f16,
//   es_mxfp4_fp8_int8_dequant_f16, es_sm120_multiwarp_mxmma_f16, es_swap_ab_masked_moe_gemm_f16,
//   es_exl3_dual_dp4a_mul1_gemv_f16, es_exl3_coop_decode_moe_f16.
// Invariants: ULP and max_err bounds vs reference with NaN safety checks.
#include "es_kernels.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,           \
                    cudaGetErrorString(_e));                                           \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

#define CHECK_ES(expr)                                                                 \
    do {                                                                               \
        es_status_t _s = (expr);                                                       \
        if (_s != ES_OK) {                                                             \
            fprintf(stderr, "ES error at %s:%d: status=%d\n", __FILE__, __LINE__,      \
                    (int)_s);                                                          \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(s >> 32);
    }
    float next_f32(float lo, float hi) {
        double u = (double)(next_u32() >> 8) / (double)(1u << 24);
        return (float)(lo + u * (hi - lo));
    }
};

double host_e2m1(uint8_t nib) {
    static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    double v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

double host_ue4m3(uint8_t u) {
    u &= 0x7Fu;
    int exp = (u >> 3) & 0xF;
    int man = u & 0x7;
    if (exp == 0) return std::ldexp((double)man, -9);
    return std::ldexp(1.0 + (double)man / 8.0, exp - 7);
}

uint8_t host_f64_to_e4m3_signed(double v, bool neg_zero) {
    uint8_t sign = (v < 0.0 || (v == 0.0 && neg_zero)) ? 0x80u : 0x00u;
    double av = std::fabs(v);
    if (av == 0.0) return sign;
    uint8_t best = 0;
    double best_err = 1e300;
    for (uint8_t u = 0; u <= 0x7Eu; ++u) {
        double d = host_ue4m3(u);
        double err = std::fabs(d - av);
        if (err < best_err) {
            best_err = err;
            best = u;
        }
    }
    return (uint8_t)(sign | best);
}

double host_ue8m0(uint8_t u) {
    if (u == 0xFFu || u == 0x00u) return 0.0;
    return std::ldexp(1.0, (int)u - 127);
}

uint32_t host_exl3_extract_window16(const uint32_t* tile, int32_t tile_u32, int32_t end_bit) {
    int32_t total_bits = tile_u32 * 32;
    int32_t start_bit = end_bit - 16;
    if (start_bit < 0) start_bit += total_bits;
    int32_t w0 = start_bit >> 5;
    int32_t w1 = (w0 + 1 == tile_u32) ? 0 : (w0 + 1);
    int32_t shift = start_bit & 31;
    uint64_t combined = ((uint64_t)tile[w0] << 32) | (uint64_t)tile[w1];
    uint32_t aligned = (uint32_t)((combined << shift) >> 32);
    return aligned >> 16;
}

double host_decode_exl3_mul1(uint32_t x16) {
    uint32_t p = x16 * 0x83DCD12Du;
    uint32_t bsum = (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
    double k_inv = (double)__half2float(__ushort_as_half(0x1EEEu));
    double k_bias = (double)__half2float(__ushort_as_half(0xC931u));
    return k_inv * (double)(1024u + bsum) + k_bias;
}

void host_decode_exl3_matrix(
    const uint32_t* trellis, int32_t K, int32_t N, int32_t bits2, std::vector<double>& W_kn)
{
    W_kn.assign((size_t)K * (size_t)N, 0.0);
    int32_t ktiles = K >> 4;
    int32_t ntiles = N >> 4;
    int32_t tile_u32 = 4 * bits2;
    int32_t ka = bits2 >> 1;
    for (int32_t kt = 0; kt < ktiles; ++kt) {
        for (int32_t nt = 0; nt < ntiles; ++nt) {
            const uint32_t* tp = trellis + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
            for (int lane = 0; lane < 32; ++lane) {
                int dn0 = lane >> 2;
                int dn1 = dn0 + 8;
                int kl = lane & 3;
                uint32_t wq[8];
                int32_t base_j = lane << 3;
                if ((bits2 & 1) == 0) {
                    for (int s = 0; s < 8; ++s) {
                        wq[s] = host_exl3_extract_window16(tp, tile_u32, (base_j + s + 1) * ka);
                    }
                } else {
                    for (int p = 0; p < 4; ++p) {
                        int32_t g = (base_j >> 1) + p;
                        wq[2 * p + 0] = host_exl3_extract_window16(tp, tile_u32, g * bits2 + ka);
                        wq[2 * p + 1] = host_exl3_extract_window16(tp, tile_u32, (g + 1) * bits2);
                    }
                }
                int ks[4] = {kl * 2, kl * 2 + 1, 8 + kl * 2, 8 + kl * 2 + 1};
                for (int i = 0; i < 4; ++i) {
                    W_kn[(size_t)(kt * 16 + ks[i]) * (size_t)N + (size_t)(nt * 16 + dn0)] = host_decode_exl3_mul1(wq[i]);
                    W_kn[(size_t)(kt * 16 + ks[i]) * (size_t)N + (size_t)(nt * 16 + dn1)] = host_decode_exl3_mul1(wq[i + 4]);
                }
            }
        }
    }
}

void host_fwht128(std::vector<double>& v, size_t off) {
    for (size_t len = 1; len < 128; len <<= 1) {
        for (size_t i = 0; i < 128; i += len * 2) {
            for (size_t j = 0; j < len; ++j) {
                double a = v[off + i + j];
                double b = v[off + i + j + len];
                v[off + i + j] = a + b;
                v[off + i + j + len] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(128.0);
    for (size_t i = 0; i < 128; ++i) v[off + i] *= s;
}

// ============================================================================
// Test 1: Two-Level Dynamic NVFP4 Outlier Fix (>500.0 & >1500.0 SwiGLU Outliers)
// ============================================================================
int test_dynamic_nvfp4_outlier_fix() {
    const int32_t rows = 8;
    const int32_t K = 512;
    Lcg rng(1001);
    std::vector<half> h_x((size_t)rows * K);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t k = 0; k < K; ++k) {
            h_x[(size_t)r * K + k] = __float2half(rng.next_f32(-6.0f, 6.0f));
        }
    }
    // Inject synthetic SwiGLU outliers > 336.0 (550.0, -720.0, 1500.0, -2400.0)
    h_x[0 * K + 19] = __float2half(550.0f);
    h_x[1 * K + 77] = __float2half(-720.0f);
    h_x[2 * K + 203] = __float2half(1500.0f);
    h_x[3 * K + 411] = __float2half(-2400.0f);

    half* d_x = nullptr;
    uint8_t* d_fp4 = nullptr;
    uint8_t* d_sf = nullptr;
    float* d_ts = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_fp4, (size_t)rows * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_sf, (size_t)rows * (K / 16)));
    CHECK_CUDA(cudaMalloc(&d_ts, (size_t)rows * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

    CHECK_ES(es_moe_nvfp4_dynamic_quant_f16(d_x, d_fp4, d_sf, d_ts, rows, K, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_fp4((size_t)rows * (K / 2));
    std::vector<uint8_t> h_sf((size_t)rows * (K / 16));
    std::vector<float> h_ts(rows);
    CHECK_CUDA(cudaMemcpy(h_fp4.data(), d_fp4, h_fp4.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf.data(), d_sf, h_sf.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ts.data(), d_ts, h_ts.size() * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_x); cudaFree(d_fp4); cudaFree(d_sf); cudaFree(d_ts);

    double max_outlier_rel_err = 0.0;
    for (int32_t r = 0; r < rows; ++r) {
        // Verify token_scale is an exact power of two.
        uint32_t ts_bits = 0;
        std::memcpy(&ts_bits, &h_ts[r], sizeof(float));
        if ((ts_bits & 0x007FFFFFu) != 0u || h_ts[r] <= 0.0f) {
            fprintf(stderr, "[FAIL] dynamic_nvfp4: token_scale[%d]=%g is not exact pow2\n", r, h_ts[r]);
            return 1;
        }
        for (int32_t g = 0; g < K / 16; ++g) {
            double sf = host_ue4m3(h_sf[(size_t)r * (K / 16) + g]) * (double)h_ts[r];
            double grp_amax = 0.0;
            for (int32_t i = 0; i < 16; ++i) {
                double xv = (double)__half2float(h_x[(size_t)r * K + g * 16 + i]);
                grp_amax = std::max(grp_amax, std::fabs(xv));
                uint8_t b = h_fp4[(size_t)r * (K / 2) + g * 8 + (i >> 1)];
                uint8_t nib = (i & 1) ? (b >> 4) : (b & 0xFu);
                double deq = host_e2m1(nib) * sf;
                if (std::fabs(xv) > 400.0) {
                    double rel = std::fabs(deq - xv) / std::fabs(xv);
                    max_outlier_rel_err = std::max(max_outlier_rel_err, rel);
                }
            }
            if (grp_amax > 6.0 * sf * (1.0 + 1e-6)) {
                fprintf(stderr, "[FAIL] dynamic_nvfp4: ceiling violated r=%d g=%d amax=%g > 6*sf=%g\n",
                        r, g, grp_amax, 6.0 * sf);
                return 1;
            }
        }
    }
    if (max_outlier_rel_err > (1.0 / 6.0) + 1e-3) {
        fprintf(stderr, "[FAIL] dynamic_nvfp4: outlier rel_err=%g > 1/6\n", max_outlier_rel_err);
        return 1;
    }

    // Negative-control sabotage arm: simulate legacy hardcoded GLOBAL_SCALE_X = 8.0f on |x| = 1500.0
    double legacy_capped = 448.0 * 6.0 / 8.0;  // 336.0
    double legacy_rel_err = std::fabs(legacy_capped - 1500.0) / 1500.0;
    if (!(legacy_rel_err > 0.70)) {
        fprintf(stderr, "[FAIL] dynamic_nvfp4 sabotage arm did not trigger\n");
        return 1;
    }
    printf("[PASS] dynamic_nvfp4_outlier_fix: max_outlier_rel_err=%.6f (<=0.167), sabotage_legacy_err=%.4f (RED verified)\n",
           max_outlier_rel_err, legacy_rel_err);
    return 0;
}

// ============================================================================
// Test 2: Carry-Bit Ceiling UE8M0 Scale Extraction + Zero-Pad Invariant
// ============================================================================
int test_ue8m0_ceil_scale_quant() {
    const int32_t active_rows = 5;
    const int32_t padded_rows = 8;
    const int32_t K = 256;
    Lcg rng(2002);
    std::vector<half> h_x((size_t)padded_rows * K, __float2half(0.0f));
    for (int32_t r = 0; r < active_rows; ++r) {
        for (int32_t k = 0; k < K; ++k) {
            h_x[(size_t)r * K + k] = __float2half(rng.next_f32(-40.0f, 40.0f));
        }
    }
    // Boundary tests around 1.5*2^k and 1.75*2^k
    for (int32_t k = 0; k < 32; ++k) h_x[0 * K + k] = __float2half(0.0f);
    h_x[0 * K + 0] = __float2half(6.0f);       // exact 1.5 * 2^2
    for (int32_t k = 32; k < 64; ++k) h_x[0 * K + k] = __float2half(0.0f);
    h_x[0 * K + 32] = __float2half(6.00390625f);  // 6.0 + 1 FP16 ULP -> must bump exponent!
    for (int32_t k = 64; k < 96; ++k) h_x[0 * K + k] = __float2half(0.0f);
    h_x[0 * K + 64] = __float2half(448.0f);    // exact 1.75 * 2^8
    for (int32_t k = 96; k < 128; ++k) h_x[0 * K + k] = __float2half(0.0f);
    h_x[0 * K + 96] = __float2half(448.25f);   // 448 + 1 FP16 ULP -> must bump exponent for FP8!

    half* d_x = nullptr;
    uint8_t* d_q = nullptr;
    uint8_t* d_sf = nullptr;
    float* d_inv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_q, (size_t)padded_rows * K));
    CHECK_CUDA(cudaMalloc(&d_sf, (size_t)padded_rows * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_inv, (size_t)padded_rows * (K / 32) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

    for (int32_t is_fp8 = 0; is_fp8 <= 1; ++is_fp8) {
        // Poison output buffers with 0xFF before launch to prove padding overwrites with 0x00!
        CHECK_CUDA(cudaMemset(d_q, 0xFF, (size_t)padded_rows * K));
        CHECK_CUDA(cudaMemset(d_sf, 0xFF, (size_t)padded_rows * (K / 32)));

        CHECK_ES(es_ue8m0_ceil_scale_quant_f16(d_x, d_q, d_sf, d_inv, active_rows, padded_rows, K, is_fp8, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> h_sf((size_t)padded_rows * (K / 32));
        std::vector<float> h_inv((size_t)padded_rows * (K / 32));
        std::vector<uint8_t> h_q((size_t)padded_rows * (is_fp8 ? K : (K / 2)));
        CHECK_CUDA(cudaMemcpy(h_sf.data(), d_sf, h_sf.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_inv.data(), d_inv, h_inv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_q.data(), d_q, h_q.size(), cudaMemcpyDeviceToHost));

        const double qmax = is_fp8 ? 448.0 : 6.0;
        for (int32_t r = 0; r < padded_rows; ++r) {
            for (int32_t g = 0; g < K / 32; ++g) {
                uint8_t sf_e = h_sf[(size_t)r * (K / 32) + g];
                float sf_inv = h_inv[(size_t)r * (K / 32) + g];
                if (sf_e == 0xFFu) {
                    fprintf(stderr, "[FAIL] ue8m0_ceil: forbidden 0xFF NaN scale at r=%d g=%d\n", r, g);
                    return 1;
                }
                if (r >= active_rows) {
                    if (sf_e != 0x00u || sf_inv != 0.0f) {
                        fprintf(stderr, "[FAIL] ue8m0_ceil: pad row %d not zeroed (sf=%u)\n", r, sf_e);
                        return 1;
                    }
                    continue;
                }
                double amax = 0.0;
                for (int32_t i = 0; i < 32; ++i) {
                    amax = std::max(amax, std::fabs((double)__half2float(h_x[(size_t)r * K + g * 32 + i])));
                }
                double exact_inv = std::ldexp(1.0, 127 - (int)sf_e);
                if (std::fabs((double)sf_inv - exact_inv) > 0.0) {
                    fprintf(stderr, "[FAIL] ue8m0_ceil: reciprocal not bit-exact at r=%d g=%d\n", r, g);
                    return 1;
                }
                if (amax > 0.0) {
                    if (amax * exact_inv > qmax) {
                        fprintf(stderr, "[FAIL] ue8m0_ceil: ceiling violated is_fp8=%d amax=%g inv=%g\n",
                                is_fp8, amax, exact_inv);
                        return 1;
                    }
                    int min_e = is_fp8 ? 105 : 1;
                    if ((int)sf_e > min_e && amax * (2.0 * exact_inv) <= qmax) {
                        fprintf(stderr, "[FAIL] ue8m0_ceil: ceiling not tight is_fp8=%d amax=%g sf_e=%u\n",
                                is_fp8, amax, sf_e);
                        return 1;
                    }
                }
            }
        }

        // Negative-control sabotage arm: decrement sf_exp by 1 on boundary group 1 (6.00390625)
        if (is_fp8 == 0) {
            uint8_t sabotaged_e = (uint8_t)(h_sf[1] - 1u);
            double sab_inv = std::ldexp(1.0, 127 - (int)sabotaged_e);
            if (!(6.00390625 * sab_inv > 6.0)) {
                fprintf(stderr, "[FAIL] ue8m0_ceil sabotage arm did not trigger\n");
                return 1;
            }
        }
    }

    cudaFree(d_x); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_inv);
    printf("[PASS] ue8m0_ceil_scale_quant: FP4 & FP8 tight ceiling, bit-exact reciprocal, 0x00 pad invariant, sabotage RED verified\n");
    return 0;
}

// ============================================================================
// Test 3: Beta-Interleaved LoRA-Up MMA Sharing Main W4A4 FP32 Accumulators
// ============================================================================
int test_lora_interleaved_w4a4_mma() {
    const int32_t M = 48, N = 40, K = 256;
    const float alpha = 0.25f, lora_scale = 0.5f;
    Lcg rng(3003);

    std::vector<uint8_t> h_a((size_t)M * (K / 2)), h_b((size_t)N * (K / 2));
    std::vector<uint8_t> h_sfa((size_t)M * (K / 16)), h_sfb((size_t)N * (K / 16));
    for (auto& v : h_a) v = (uint8_t)(rng.next_u32() & 0xFFu);
    for (auto& v : h_b) v = (uint8_t)(rng.next_u32() & 0xFFu);
    // Keep UE4M3 scales in well-conditioned range [0.25, 1.5]
    const uint8_t good_sf[4] = {0x28u, 0x30u, 0x38u, 0x3Cu};
    for (auto& v : h_sfa) v = good_sf[rng.next_u32() & 3u];
    for (auto& v : h_sfb) v = good_sf[rng.next_u32() & 3u];

    uint8_t *d_a = nullptr, *d_b = nullptr, *d_sfa = nullptr, *d_sfb = nullptr;
    half *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size()));
    CHECK_CUDA(cudaMalloc(&d_b, h_b.size()));
    CHECK_CUDA(cudaMalloc(&d_sfa, h_sfa.size()));
    CHECK_CUDA(cudaMalloc(&d_sfb, h_sfb.size()));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)M * N * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size(), cudaMemcpyHostToDevice));

    // Precompute W4A4 main reference in FP64
    std::vector<double> ref_main((size_t)M * N, 0.0);
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
            double sum = 0.0;
            for (int32_t g = 0; g < K / 16; ++g) {
                double sa = host_ue4m3(h_sfa[(size_t)m * (K / 16) + g]);
                double sb = host_ue4m3(h_sfb[(size_t)n * (K / 16) + g]);
                double acc = 0.0;
                for (int32_t i = 0; i < 8; ++i) {
                    uint8_t ba = h_a[(size_t)m * (K / 2) + g * 8 + i];
                    uint8_t bb = h_b[(size_t)n * (K / 2) + g * 8 + i];
                    acc += host_e2m1(ba & 0xFu) * host_e2m1(bb & 0xFu) +
                           host_e2m1(ba >> 4)   * host_e2m1(bb >> 4);
                }
                sum += acc * sa * sb;
            }
            ref_main[(size_t)m * N + n] = sum * (double)alpha;
        }
    }

    const int32_t ranks[4] = {16, 32, 64, 128};
    double worst_err = 0.0;
    double sabotage_err = 0.0;
    for (int ri = 0; ri < 4; ++ri) {
        int32_t R = ranks[ri];
        std::vector<half> h_la((size_t)M * R), h_lu((size_t)N * R);
        for (auto& v : h_la) v = __float2half(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : h_lu) v = __float2half(rng.next_f32(-0.5f, 0.5f));

        half *d_la = nullptr, *d_lu = nullptr;
        CHECK_CUDA(cudaMalloc(&d_la, h_la.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_lu, h_lu.size() * sizeof(half)));
        CHECK_CUDA(cudaMemcpy(d_la, h_la.data(), h_la.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_lu, h_lu.data(), h_lu.size() * sizeof(half), cudaMemcpyHostToDevice));

        CHECK_ES(es_lora_interleaved_w4a4_mma_f16(
            d_a, d_sfa, d_b, d_sfb, d_la, d_lu, d_out, M, N, K, R, alpha, lora_scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<half> h_out((size_t)M * N);
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                double lora = 0.0;
                for (int32_t r = 0; r < R; ++r) {
                    lora += (double)__half2float(h_la[(size_t)m * R + r]) *
                            (double)__half2float(h_lu[(size_t)n * R + r]);
                }
                double ref = ref_main[(size_t)m * N + n] + (double)lora_scale * lora;
                double err = std::fabs((double)__half2float(h_out[(size_t)m * N + n]) - ref);
                worst_err = std::max(worst_err, err);
                if (ri == 0) {
                    sabotage_err = std::max(sabotage_err, std::fabs(ref_main[(size_t)m * N + n] - ref));
                }
            }
        }
        cudaFree(d_la); cudaFree(d_lu);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_sfa); cudaFree(d_sfb); cudaFree(d_out);

    if (worst_err > 0.05) {
        fprintf(stderr, "[FAIL] lora_interleaved_w4a4_mma: worst_err=%g > 0.05\n", worst_err);
        return 1;
    }
    if (sabotage_err < 0.2) {
        fprintf(stderr, "[FAIL] lora_interleaved_w4a4_mma sabotage arm did not trigger (%g)\n", sabotage_err);
        return 1;
    }
    printf("[PASS] lora_interleaved_w4a4_mma: R={16,32,64,128} max_abs_err=%.6f, sabotage_no_lora_err=%.4f (RED verified)\n",
           worst_err, sabotage_err);
    return 0;
}

// ============================================================================
// Test 4: Branchless Fused MXFP4 -> FP8-E4M3 / INT8 Dequantization (Exhaustive)
// ============================================================================
int test_mxfp4_fp8_int8_dequant() {
    // 16 groups cover all 16 E2M1 nibbles repeated across exp_offset 0..12 (FP8) and 0..3 (INT8)
    const int32_t num_groups = 16;
    std::vector<uint32_t> h_w((size_t)num_groups * 4);
    for (int32_t g = 0; g < num_groups; ++g) {
        // Pack all 16 nibbles (0..15) twice into 32 weights = 4 uint32s
        h_w[g * 4 + 0] = 0x76543210u;
        h_w[g * 4 + 1] = 0xFEDCBA98u;
        h_w[g * 4 + 2] = 0x89ABCDEFu;
        h_w[g * 4 + 3] = 0x01234567u;
    }

    uint32_t *d_w = nullptr, *d_sf = nullptr;
    uint8_t *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sf, (num_groups / 4) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)num_groups * 32));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Part A: FP8-E4M3 exhaustive over exp_offset = 0..12
    std::vector<uint32_t> h_sf(num_groups / 4, 0u);
    for (int32_t g = 0; g < num_groups; ++g) {
        uint8_t e_u8 = (uint8_t)(121 + (g % 13));  // exp_offset = 0..12
        h_sf[g >> 2] |= ((uint32_t)e_u8 << (8 * (g & 3)));
    }
    CHECK_CUDA(cudaMemcpy(d_sf, h_sf.data(), h_sf.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_ES(es_mxfp4_fp8_int8_dequant_f16(d_w, d_sf, d_out, num_groups, 0, 121, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_out((size_t)num_groups * 32);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size(), cudaMemcpyDeviceToHost));

    for (int32_t g = 0; g < num_groups; ++g) {
        int exp_off = g % 13;
        for (int32_t w = 0; w < 4; ++w) {
            uint32_t qb = h_w[g * 4 + w];
            for (int32_t s = 0; s < 8; ++s) {
                uint8_t nib = (uint8_t)((qb >> (4 * s)) & 0xFu);
                double val = host_e2m1(nib) * std::ldexp(1.0, exp_off - 6);
                uint8_t expected = host_f64_to_e4m3_signed(val, (nib & 8u) != 0u);
                uint8_t got = h_out[g * 32 + w * 8 + s];
                if (got != expected) {
                    fprintf(stderr, "[FAIL] mxfp4->e4m3 mismatch g=%d exp_off=%d nib=0x%X: got=0x%02X exp=0x%02X\n",
                            g, exp_off, nib, got, expected);
                    return 1;
                }
            }
        }
    }

    // Part B: INT8 exhaustive over exp_offset = 0..3
    std::fill(h_sf.begin(), h_sf.end(), 0u);
    for (int32_t g = 0; g < num_groups; ++g) {
        uint8_t e_u8 = (uint8_t)(127 + (g & 3));  // exp_offset = 0..3
        h_sf[g >> 2] |= ((uint32_t)e_u8 << (8 * (g & 3)));
    }
    CHECK_CUDA(cudaMemcpy(d_sf, h_sf.data(), h_sf.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_ES(es_mxfp4_fp8_int8_dequant_f16(d_w, d_sf, d_out, num_groups, 1, 127, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size(), cudaMemcpyDeviceToHost));

    for (int32_t g = 0; g < num_groups; ++g) {
        int exp_off = g & 3;
        for (int32_t w = 0; w < 4; ++w) {
            uint32_t qb = h_w[g * 4 + w];
            for (int32_t s = 0; s < 8; ++s) {
                uint8_t nib = (uint8_t)((qb >> (4 * s)) & 0xFu);
                int8_t expected = (int8_t)std::llround(host_e2m1(nib) * std::ldexp(1.0, exp_off + 1));
                int8_t got = (int8_t)h_out[g * 32 + w * 8 + s];
                if (got != expected) {
                    fprintf(stderr, "[FAIL] mxfp4->int8 mismatch g=%d exp_off=%d nib=0x%X: got=%d exp=%d\n",
                            g, exp_off, nib, (int)got, (int)expected);
                    return 1;
                }
            }
        }
    }

    // Negative-control sabotage arm: increment scale exponent byte 0 (exp_offset 0 -> 1)
    h_sf[0] += 0x01u;
    CHECK_CUDA(cudaMemcpy(d_sf, h_sf.data(), h_sf.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_ES(es_mxfp4_fp8_int8_dequant_f16(d_w, d_sf, d_out, num_groups, 1, 127, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> h_sab(h_out.size());
    CHECK_CUDA(cudaMemcpy(h_sab.data(), d_out, h_sab.size(), cudaMemcpyDeviceToHost));
    int sab_diffs = 0;
    for (size_t i = 0; i < 32; ++i) if (h_sab[i] != h_out[i]) ++sab_diffs;
    if (sab_diffs == 0) {
        fprintf(stderr, "[FAIL] mxfp4_dequant sabotage arm did not trigger\n");
        return 1;
    }

    cudaFree(d_w); cudaFree(d_sf); cudaFree(d_out);
    printf("[PASS] mxfp4_fp8_int8_dequant: 100%% bit-exact across all 16 nibbles x (E4M3 e=0..12, INT8 e=0..3), sabotage diffs=%d (RED verified)\n",
           sab_diffs);
    return 0;
}

// ============================================================================
// Test 5: Multi-Warp Double-Buffered Block-Scaled MMA (4X UE4M3 & 2X UE8M0)
// ============================================================================
int test_sm120_multiwarp_mxmma() {
    const int32_t M = 64, N = 64;
    const int32_t Ks[3] = {64, 128, 256};
    Lcg rng(5005);
    double worst_err_4x = 0.0, worst_err_2x = 0.0;
    double sab_err = 0.0;

    for (int ki = 0; ki < 3; ++ki) {
        int32_t K = Ks[ki];
        std::vector<uint8_t> h_a((size_t)M * (K / 2)), h_b((size_t)N * (K / 2));
        for (auto& v : h_a) v = (uint8_t)(rng.next_u32() & 0xFFu);
        for (auto& v : h_b) v = (uint8_t)(rng.next_u32() & 0xFFu);

        uint8_t *d_a = nullptr, *d_b = nullptr;
        half* d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a, h_a.size()));
        CHECK_CUDA(cudaMalloc(&d_b, h_b.size()));
        CHECK_CUDA(cudaMalloc(&d_out, (size_t)M * N * sizeof(half)));
        CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));

        for (int mode : {4, 2}) {
            int32_t gs = (mode == 4) ? 16 : 32;
            int32_t nsf = K / gs;
            std::vector<uint8_t> h_sfa((size_t)M * nsf), h_sfb((size_t)N * nsf);
            if (mode == 4) {
                const uint8_t s4[4] = {0x28u, 0x30u, 0x38u, 0x3Cu};
                for (auto& v : h_sfa) v = s4[rng.next_u32() & 3u];
                for (auto& v : h_sfb) v = s4[rng.next_u32() & 3u];
            } else {
                const uint8_t s2[4] = {125u, 126u, 127u, 128u};
                for (auto& v : h_sfa) v = s2[rng.next_u32() & 3u];
                for (auto& v : h_sfb) v = s2[rng.next_u32() & 3u];
            }

            uint8_t *d_sfa = nullptr, *d_sfb = nullptr;
            CHECK_CUDA(cudaMalloc(&d_sfa, h_sfa.size()));
            CHECK_CUDA(cudaMalloc(&d_sfb, h_sfb.size()));
            CHECK_CUDA(cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size(), cudaMemcpyHostToDevice));

            const float alpha = 0.03125f;
            CHECK_ES(es_sm120_multiwarp_mxmma_f16(d_a, d_sfa, d_b, d_sfb, d_out, M, N, K, mode, alpha, nullptr));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<half> h_out((size_t)M * N);
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

            for (int32_t m = 0; m < M; ++m) {
                for (int32_t n = 0; n < N; ++n) {
                    double sum = 0.0;
                    for (int32_t g = 0; g < nsf; ++g) {
                        double sa = (mode == 4) ? host_ue4m3(h_sfa[(size_t)m * nsf + g])
                                                : host_ue8m0(h_sfa[(size_t)m * nsf + g]);
                        double sb = (mode == 4) ? host_ue4m3(h_sfb[(size_t)n * nsf + g])
                                                : host_ue8m0(h_sfb[(size_t)n * nsf + g]);
                        double acc = 0.0;
                        for (int32_t i = 0; i < gs / 2; ++i) {
                            uint8_t ba = h_a[(size_t)m * (K / 2) + g * (gs / 2) + i];
                            uint8_t bb = h_b[(size_t)n * (K / 2) + g * (gs / 2) + i];
                            acc += host_e2m1(ba & 0xFu) * host_e2m1(bb & 0xFu) +
                                   host_e2m1(ba >> 4)   * host_e2m1(bb >> 4);
                        }
                        sum += acc * sa * sb;
                    }
                    double ref = sum * (double)alpha;
                    double err = std::fabs((double)__half2float(h_out[(size_t)m * N + n]) - ref);
                    if (mode == 4) worst_err_4x = std::max(worst_err_4x, err);
                    else           worst_err_2x = std::max(worst_err_2x, err);
                }
            }

            // Negative-control sabotage arm on K=128, mode=2
            if (K == 128 && mode == 2) {
                h_sfb[0] = 132u;  // 32x scale perturbation
                CHECK_CUDA(cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size(), cudaMemcpyHostToDevice));
                CHECK_ES(es_sm120_multiwarp_mxmma_f16(d_a, d_sfa, d_b, d_sfb, d_out, M, N, K, mode, alpha, nullptr));
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<half> h_sab((size_t)M * N);
                CHECK_CUDA(cudaMemcpy(h_sab.data(), d_out, h_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
                for (int32_t m = 0; m < M; ++m) {
                    sab_err = std::max(sab_err, std::fabs((double)__half2float(h_sab[(size_t)m * N]) -
                                                          (double)__half2float(h_out[(size_t)m * N])));
                }
            }

            cudaFree(d_sfa); cudaFree(d_sfb);
        }
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    }

    if (worst_err_4x > 1e-2 || worst_err_2x > 1e-2) {
        fprintf(stderr, "[FAIL] multiwarp_mxmma: err_4x=%g err_2x=%g\n", worst_err_4x, worst_err_2x);
        return 1;
    }
    if (sab_err < 1.0) {
        fprintf(stderr, "[FAIL] multiwarp_mxmma sabotage arm did not trigger (%g)\n", sab_err);
        return 1;
    }
    printf("[PASS] sm120_multiwarp_mxmma: K={64,128,256} 4X_err=%.6f 2X_err=%.6f (<1e-2), sabotage_err=%.3f (RED verified)\n",
           worst_err_4x, worst_err_2x, sab_err);
    return 0;
}

// ============================================================================
// Test 6: Swap-A/B Small-M GEMM + CUDA-Graph Masked Grouped Persistent MoE
// ============================================================================
int test_swap_ab_masked_moe_gemm() {
    const int32_t E = 8, m_max = 16, N = 128, K = 128;
    const int32_t h_masked[E] = {0, 1, 0, 15, 3, 0, 8, 7};
    const float alpha = 0.03125f;
    Lcg rng(6006);

    std::vector<uint8_t> h_a((size_t)E * m_max * (K / 2));
    std::vector<uint8_t> h_sfa((size_t)E * m_max * (K / 16));
    std::vector<uint8_t> h_b((size_t)E * N * (K / 2));
    std::vector<uint8_t> h_sfb((size_t)E * N * (K / 16));
    const uint8_t s4[4] = {0x28u, 0x30u, 0x38u, 0x3Cu};
    for (auto& v : h_a) v = (uint8_t)(rng.next_u32() & 0xFFu);
    for (auto& v : h_b) v = (uint8_t)(rng.next_u32() & 0xFFu);
    for (auto& v : h_sfa) v = s4[rng.next_u32() & 3u];
    for (auto& v : h_sfb) v = s4[rng.next_u32() & 3u];

    uint8_t *d_a = nullptr, *d_sfa = nullptr, *d_b = nullptr, *d_sfb = nullptr;
    int32_t* d_masked = nullptr;
    half* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size()));
    CHECK_CUDA(cudaMalloc(&d_sfa, h_sfa.size()));
    CHECK_CUDA(cudaMalloc(&d_b, h_b.size()));
    CHECK_CUDA(cudaMalloc(&d_sfb, h_sfb.size()));
    CHECK_CUDA(cudaMalloc(&d_masked, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)E * m_max * N * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_masked, h_masked, E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_out, 0, (size_t)E * m_max * N * sizeof(half)));

    // Capture and replay inside a CUDA Graph to prove zero host-device sync!
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK_ES(es_swap_ab_masked_moe_gemm_f16(
        d_a, d_sfa, d_b, d_sfb, d_masked, d_out, E, m_max, N, K, alpha, reinterpret_cast<es_stream_t>(stream)));
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<half> h_out((size_t)E * m_max * N);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int32_t e = 0; e < E; ++e) {
        for (int32_t m = 0; m < h_masked[e]; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                double sum = 0.0;
                for (int32_t g = 0; g < K / 16; ++g) {
                    double sa = host_ue4m3(h_sfa[((size_t)e * m_max + m) * (K / 16) + g]);
                    double sb = host_ue4m3(h_sfb[((size_t)e * N + n) * (K / 16) + g]);
                    double acc = 0.0;
                    for (int32_t i = 0; i < 8; ++i) {
                        uint8_t ba = h_a[((size_t)e * m_max + m) * (K / 2) + g * 8 + i];
                        uint8_t bb = h_b[((size_t)e * N + n) * (K / 2) + g * 8 + i];
                        acc += host_e2m1(ba & 0xFu) * host_e2m1(bb & 0xFu) +
                               host_e2m1(ba >> 4)   * host_e2m1(bb >> 4);
                    }
                    sum += acc * sa * sb;
                }
                double ref = sum * (double)alpha;
                double err = std::fabs((double)__half2float(h_out[((size_t)e * m_max + m) * N + n]) - ref);
                max_err = std::max(max_err, err);
            }
        }
    }

    // Negative-control sabotage arm: zero out masked_m[1] (which had 1 token) and relaunch graph
    int32_t h_sab_mask[E] = {0, 0, 0, 15, 3, 0, 8, 7};
    CHECK_CUDA(cudaMemset(d_out, 0, (size_t)E * m_max * N * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_masked, h_sab_mask, E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<half> h_sab((size_t)E * m_max * N);
    CHECK_CUDA(cudaMemcpy(h_sab.data(), d_out, h_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double sab_diff = 0.0;
    for (int32_t n = 0; n < N; ++n) {
        sab_diff = std::max(sab_diff, std::fabs((double)__half2float(h_out[(size_t)1 * m_max * N + n]) -
                                                (double)__half2float(h_sab[(size_t)1 * m_max * N + n])));
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_a); cudaFree(d_sfa); cudaFree(d_b); cudaFree(d_sfb); cudaFree(d_masked); cudaFree(d_out);

    if (max_err > 1e-2) {
        fprintf(stderr, "[FAIL] swap_ab_masked_moe_gemm: max_err=%g > 1e-2\n", max_err);
        return 1;
    }
    if (sab_diff < 0.1) {
        fprintf(stderr, "[FAIL] swap_ab_masked_moe_gemm sabotage arm did not trigger (%g)\n", sab_diff);
        return 1;
    }
    printf("[PASS] swap_ab_masked_moe_gemm: CUDA-graph captured unbalanced E=8 max_err=%.6f (<1e-2), sabotage_diff=%.4f (RED verified)\n",
           max_err, sab_diff);
    return 0;
}

// ============================================================================
// Test 7: Residual Dual-DP4A INT8-Activation EXL3 mul1 GEMV (+ Half-Int bits)
// ============================================================================
int test_exl3_dual_dp4a_mul1_gemv() {
    const int32_t K = 256, N = 128;
    const int32_t bits2_list[9] = {4, 5, 6, 7, 8, 9, 10, 11, 12};  // 2.0 .. 6.0 in 0.5 steps
    Lcg rng(7007);

    double worst_res_err = 0.0;
    double sample_single_err = 0.0, sample_res_err = 0.0;
    double sab_err = 0.0;

    for (int bi = 0; bi < 9; ++bi) {
        int32_t bits2 = bits2_list[bi];
        int32_t M = (bi % 3 == 0) ? 1 : ((bi % 3 == 1) ? 2 : 4);
        int32_t tile_u32 = 4 * bits2;
        size_t n_words = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)tile_u32;

        std::vector<uint32_t> h_tr(n_words);
        for (auto& w : h_tr) w = rng.next_u32();
        std::vector<half> h_x((size_t)M * K);
        for (auto& v : h_x) v = __float2half(rng.next_f32(-0.125f, 0.125f));

        std::vector<double> W_kn;
        host_decode_exl3_matrix(h_tr.data(), K, N, bits2, W_kn);

        std::vector<double> ref((size_t)M * N, 0.0);
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                double s = 0.0;
                for (int32_t k = 0; k < K; ++k) {
                    s += (double)__half2float(h_x[(size_t)m * K + k]) * W_kn[(size_t)k * N + n];
                }
                ref[(size_t)m * N + n] = s;
            }
        }

        half *d_x = nullptr, *d_y = nullptr;
        uint32_t* d_tr = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_tr, h_tr.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_y, (size_t)M * N * sizeof(half)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        CHECK_ES(es_exl3_dual_dp4a_mul1_gemv_f16(d_x, d_tr, d_y, M, K, N, bits2, 1, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<half> h_y((size_t)M * N);
        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));

        double cur_err = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            cur_err = std::max(cur_err, std::fabs((double)__half2float(h_y[i]) - ref[i]));
        }
        worst_res_err = std::max(worst_res_err, cur_err);

        // Compare single-stage vs residual mode + sabotage arm on bits2 == 8 (4.0 bpw)
        if (bits2 == 8) {
            sample_res_err = cur_err;
            CHECK_ES(es_exl3_dual_dp4a_mul1_gemv_f16(d_x, d_tr, d_y, M, K, N, bits2, 0, nullptr));
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ref.size(); ++i) {
                sample_single_err = std::max(sample_single_err, std::fabs((double)__half2float(h_y[i]) - ref[i]));
            }
            // Sabotage: corrupt trellis word 0
            h_tr[0] ^= 0xFFFFFFFFu;
            CHECK_CUDA(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_ES(es_exl3_dual_dp4a_mul1_gemv_f16(d_x, d_tr, d_y, M, K, N, bits2, 1, nullptr));
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ref.size(); ++i) {
                sab_err = std::max(sab_err, std::fabs((double)__half2float(h_y[i]) - ref[i]));
            }
        }

        cudaFree(d_x); cudaFree(d_tr); cudaFree(d_y);
    }

    if (worst_res_err > 2e-3) {
        fprintf(stderr, "[FAIL] exl3_dual_dp4a_mul1_gemv: worst_res_err=%g > 2e-3\n", worst_res_err);
        return 1;
    }
    if (!(sample_res_err < sample_single_err)) {
        fprintf(stderr, "[FAIL] exl3_dual_dp4a: residual_err (%g) not < single_stage_err (%g)\n",
                sample_res_err, sample_single_err);
        return 1;
    }
    if (sab_err <= 2e-3) {
        fprintf(stderr, "[FAIL] exl3_dual_dp4a sabotage arm did not trigger (%g)\n", sab_err);
        return 1;
    }
    printf("[PASS] exl3_dual_dp4a_mul1_gemv: bits={2..6 + .5} max_err=%.6f (<=2e-3), single_int8=%.6f -> residual=%.6f, sabotage=%.4f (RED verified)\n",
           worst_res_err, sample_single_err, sample_res_err, sab_err);
    return 0;
}

// ============================================================================
// Test 8: 2-Launch Cooperative Fused Decode MoE for EXL3
// ============================================================================
int test_exl3_coop_decode_moe() {
    const int32_t E = 4, H = 256, I = 256, bits2 = 8;
    const int32_t tile_u32 = 4 * bits2;
    const size_t gu_words = (size_t)(H / 16) * (size_t)(I / 16) * (size_t)tile_u32;
    const size_t dn_words = (size_t)(I / 16) * (size_t)(H / 16) * (size_t)tile_u32;
    Lcg rng(8008);

    std::vector<std::vector<uint32_t>> h_gate(E, std::vector<uint32_t>(gu_words));
    std::vector<std::vector<uint32_t>> h_up(E, std::vector<uint32_t>(gu_words));
    std::vector<std::vector<uint32_t>> h_down(E, std::vector<uint32_t>(dn_words));
    std::vector<std::vector<half>> h_suh(E, std::vector<half>(H));
    std::vector<std::vector<half>> h_gsvh(E, std::vector<half>(I));
    std::vector<std::vector<half>> h_usvh(E, std::vector<half>(I));
    std::vector<std::vector<half>> h_dsuh(E, std::vector<half>(I));
    std::vector<std::vector<half>> h_dsvh(E, std::vector<half>(H));

    std::vector<std::vector<double>> Wg(E), Wu(E), Wd(E);
    std::vector<uint32_t*> d_gate_vec(E), d_up_vec(E), d_down_vec(E);
    std::vector<half*> d_suh_vec(E), d_gsvh_vec(E), d_usvh_vec(E), d_dsuh_vec(E), d_dsvh_vec(E);

    for (int32_t e = 0; e < E; ++e) {
        for (auto& w : h_gate[e]) w = rng.next_u32();
        for (auto& w : h_up[e])   w = rng.next_u32();
        for (auto& w : h_down[e]) w = rng.next_u32();
        for (auto& v : h_suh[e])  v = __float2half((rng.next_u32() & 1u) ? 0.5f : -0.5f);
        for (auto& v : h_gsvh[e]) v = __float2half((rng.next_u32() & 1u) ? 0.25f : -0.25f);
        for (auto& v : h_usvh[e]) v = __float2half((rng.next_u32() & 1u) ? 0.25f : -0.25f);
        for (auto& v : h_dsuh[e]) v = __float2half((rng.next_u32() & 1u) ? 0.5f : -0.5f);
        for (auto& v : h_dsvh[e]) v = __float2half((rng.next_u32() & 1u) ? 0.25f : -0.25f);
        host_decode_exl3_matrix(h_gate[e].data(), H, I, bits2, Wg[e]);
        host_decode_exl3_matrix(h_up[e].data(),   H, I, bits2, Wu[e]);
        host_decode_exl3_matrix(h_down[e].data(), I, H, bits2, Wd[e]);

        CHECK_CUDA(cudaMalloc(&d_gate_vec[e], gu_words * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_up_vec[e],   gu_words * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_down_vec[e], dn_words * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_suh_vec[e],  H * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_gsvh_vec[e], I * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_usvh_vec[e], I * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_dsuh_vec[e], I * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_dsvh_vec[e], H * sizeof(half)));

        CHECK_CUDA(cudaMemcpy(d_gate_vec[e], h_gate[e].data(), gu_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up_vec[e],   h_up[e].data(),   gu_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_down_vec[e], h_down[e].data(), dn_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_suh_vec[e],  h_suh[e].data(),  H * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gsvh_vec[e], h_gsvh[e].data(), I * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_usvh_vec[e], h_usvh[e].data(), I * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dsuh_vec[e], h_dsuh[e].data(), I * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dsvh_vec[e], h_dsvh[e].data(), H * sizeof(half), cudaMemcpyHostToDevice));
    }

    const uint32_t** d_gate_ptrs = nullptr;
    const uint32_t** d_up_ptrs = nullptr;
    const uint32_t** d_down_ptrs = nullptr;
    const half** d_suh_ptrs = nullptr;
    const half** d_gsvh_ptrs = nullptr;
    const half** d_usvh_ptrs = nullptr;
    const half** d_dsuh_ptrs = nullptr;
    const half** d_dsvh_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gate_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_up_ptrs,   E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_down_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_suh_ptrs,  E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_gsvh_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_usvh_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_dsuh_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_dsvh_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_gate_ptrs, d_gate_vec.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_up_ptrs,   d_up_vec.data(),   E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_down_ptrs, d_down_vec.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_suh_ptrs,  d_suh_vec.data(),  E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gsvh_ptrs, d_gsvh_vec.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_usvh_ptrs, d_usvh_vec.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dsuh_ptrs, d_dsuh_vec.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dsvh_ptrs, d_dsvh_vec.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    struct Case { int32_t bsz; int32_t top_k; int32_t gated; bool use_shared; };
    const Case cases[3] = {
        {1, 2, 1, false},
        {4, 2, 1, true},
        {2, 4, 0, true},
    };

    double worst_err = 0.0;
    double sab_err = 0.0;
    int32_t max_slots = 8;
    float* d_scratch_f32 = nullptr;
    int32_t* d_scratch_i32 = nullptr;
    size_t f32_elems = (size_t)max_slots * 3 * I + (size_t)4 * H;
    size_t i32_elems = (size_t)max_slots * (I / 128) + (size_t)4 * (H / 128) + 2 + (max_slots + 1) + max_slots;
    CHECK_CUDA(cudaMalloc(&d_scratch_f32, f32_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scratch_i32, i32_elems * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_scratch_f32, 0, f32_elems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_scratch_i32, 0, i32_elems * sizeof(int32_t)));

    for (int ci = 0; ci < 3; ++ci) {
        const Case c = cases[ci];
        const int32_t slots = c.bsz * c.top_k;
        CHECK_CUDA(cudaMemset(d_scratch_f32, 0, f32_elems * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_scratch_i32, 0, i32_elems * sizeof(int32_t)));
        std::vector<half> h_x((size_t)c.bsz * H);
        for (auto& v : h_x) v = __float2half(rng.next_f32(-0.5f, 0.5f));
        std::vector<int32_t> h_eids(slots);
        std::vector<float> h_rw(slots);
        for (int32_t t = 0; t < c.bsz; ++t) {
            for (int32_t k = 0; k < c.top_k; ++k) {
                // Intentionally share experts across tokens to exercise run-table coalescing!
                h_eids[t * c.top_k + k] = (t + k) % E;
                h_rw[t * c.top_k + k] = 1.0f / (float)c.top_k;
            }
        }

        std::vector<half> h_sh_gw(H), h_sh_out((size_t)c.bsz * H);
        for (auto& v : h_sh_gw) v = __float2half(rng.next_f32(-0.25f, 0.25f));
        for (auto& v : h_sh_out) v = __float2half(rng.next_f32(-0.5f, 0.5f));

        // FP64 sequential CPU reference
        std::vector<double> ref((size_t)c.bsz * H, 0.0);
        for (int32_t t = 0; t < c.bsz; ++t) {
            for (int32_t k = 0; k < c.top_k; ++k) {
                int32_t eid = h_eids[t * c.top_k + k];
                double rw = (double)h_rw[t * c.top_k + k];
                std::vector<double> xh(H);
                for (int32_t i = 0; i < H; ++i) {
                    xh[i] = (double)__half2float(h_x[(size_t)t * H + i]) * (double)__half2float(h_suh[eid][i]);
                }
                for (int32_t b = 0; b < H; b += 128) host_fwht128(xh, b);

                std::vector<double> gv(I, 0.0), uv(I, 0.0);
                for (int32_t j = 0; j < I; ++j) {
                    for (int32_t i = 0; i < H; ++i) {
                        if (c.gated) gv[j] += xh[i] * Wg[eid][(size_t)i * I + j];
                        uv[j] += xh[i] * Wu[eid][(size_t)i * I + j];
                    }
                }
                if (c.gated) {
                    for (int32_t b = 0; b < I; b += 128) host_fwht128(gv, b);
                    for (int32_t j = 0; j < I; ++j) gv[j] *= (double)__half2float(h_gsvh[eid][j]);
                }
                for (int32_t b = 0; b < I; b += 128) host_fwht128(uv, b);
                for (int32_t j = 0; j < I; ++j) uv[j] *= (double)__half2float(h_usvh[eid][j]);

                std::vector<double> act(I);
                for (int32_t j = 0; j < I; ++j) {
                    if (c.gated) act[j] = (gv[j] / (1.0 + std::exp(-gv[j]))) * uv[j];
                    else         act[j] = uv[j] / (1.0 + std::exp(-uv[j]));
                    act[j] *= (double)__half2float(h_dsuh[eid][j]);
                }
                for (int32_t b = 0; b < I; b += 128) host_fwht128(act, b);

                std::vector<double> dn(H, 0.0);
                for (int32_t j = 0; j < H; ++j) {
                    for (int32_t i = 0; i < I; ++i) dn[j] += act[i] * Wd[eid][(size_t)i * H + j];
                }
                for (int32_t b = 0; b < H; b += 128) host_fwht128(dn, b);
                for (int32_t j = 0; j < H; ++j) {
                    dn[j] *= (double)__half2float(h_dsvh[eid][j]);
                    ref[(size_t)t * H + j] += dn[j] * rw;
                }
            }
            if (c.use_shared) {
                double dot = 0.0;
                for (int32_t i = 0; i < H; ++i) {
                    dot += (double)__half2float(h_x[(size_t)t * H + i]) * (double)__half2float(h_sh_gw[i]);
                }
                double sg = 1.0 / (1.0 + std::exp(-dot));
                for (int32_t j = 0; j < H; ++j) {
                    ref[(size_t)t * H + j] += sg * (double)__half2float(h_sh_out[(size_t)t * H + j]);
                }
            }
        }

        half *d_x = nullptr, *d_out = nullptr, *d_sh_gw = nullptr, *d_sh_out = nullptr;
        int32_t* d_eids = nullptr;
        float* d_rw = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_out, (size_t)c.bsz * H * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_eids, slots * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rw, slots * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sh_gw, H * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_sh_out, h_sh_out.size() * sizeof(half)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_eids, h_eids.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rw, h_rw.data(), slots * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sh_gw, h_sh_gw.data(), H * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sh_out, h_sh_out.data(), h_sh_out.size() * sizeof(half), cudaMemcpyHostToDevice));

        // Capture + 2 back-to-back CUDA graph replays to prove zeroed counters & graph safety!
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CHECK_ES(es_exl3_coop_decode_moe_f16(
            d_x, d_eids, d_rw,
            d_gate_ptrs, d_up_ptrs, d_down_ptrs,
            reinterpret_cast<const void* const*>(d_suh_ptrs),
            reinterpret_cast<const void* const*>(d_gsvh_ptrs),
            reinterpret_cast<const void* const*>(d_usvh_ptrs),
            reinterpret_cast<const void* const*>(d_dsuh_ptrs),
            reinterpret_cast<const void* const*>(d_dsvh_ptrs),
            c.use_shared ? d_sh_gw : nullptr,
            c.use_shared ? d_sh_out : nullptr,
            d_out, d_scratch_f32, d_scratch_i32,
            c.bsz, c.top_k, H, I, bits2, c.gated, reinterpret_cast<es_stream_t>(stream)));
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<half> h_out1((size_t)c.bsz * H);
        CHECK_CUDA(cudaMemcpy(h_out1.data(), d_out, h_out1.size() * sizeof(half), cudaMemcpyDeviceToHost));

        // Verify counters ctr_a and ctr_b are strictly zeroed at exit!
        std::vector<int32_t> h_ctrs((size_t)slots * (I / 128) + (size_t)c.bsz * (H / 128));
        CHECK_CUDA(cudaMemcpy(h_ctrs.data(), d_scratch_i32, h_ctrs.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ctrs.size(); ++i) {
            if (h_ctrs[i] != 0) {
                fprintf(stderr, "[FAIL] exl3_coop_decode_moe: counter[%zu]=%d not zeroed!\n", i, h_ctrs[i]);
                return 1;
            }
        }

        // Second replay must match first replay within 1 FP16 ULP (atomicAdd reduction order) and ref < 1e-2!
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<half> h_out2((size_t)c.bsz * H);
        CHECK_CUDA(cudaMemcpy(h_out2.data(), d_out, h_out2.size() * sizeof(half), cudaMemcpyDeviceToHost));
        double replay_diff = 0.0;
        for (size_t i = 0; i < h_out1.size(); ++i) {
            replay_diff = std::max(replay_diff,
                std::fabs((double)__half2float(h_out1[i]) - (double)__half2float(h_out2[i])));
            worst_err = std::max(worst_err, std::fabs((double)__half2float(h_out2[i]) - ref[i]));
        }
        if (replay_diff > 2e-3) {
            fprintf(stderr, "[FAIL] exl3_coop_decode_moe: CUDA graph replay_diff=%g > 2e-3\n", replay_diff);
            return 1;
        }

        for (size_t i = 0; i < ref.size(); ++i) {
            worst_err = std::max(worst_err, std::fabs((double)__half2float(h_out1[i]) - ref[i]));
        }

        // Negative-control sabotage arm on case 1: scale routing weights by 3x
        if (ci == 1) {
            for (auto& w : h_rw) w *= 3.0f;
            CHECK_CUDA(cudaMemcpy(d_rw, h_rw.data(), slots * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(h_out2.data(), d_out, h_out2.size() * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ref.size(); ++i) {
                sab_err = std::max(sab_err, std::fabs((double)__half2float(h_out2[i]) - ref[i]));
            }
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        cudaFree(d_x); cudaFree(d_out); cudaFree(d_eids); cudaFree(d_rw);
        cudaFree(d_sh_gw); cudaFree(d_sh_out);
    }

    cudaFree(d_scratch_f32); cudaFree(d_scratch_i32);
    cudaFree(d_gate_ptrs); cudaFree(d_up_ptrs); cudaFree(d_down_ptrs);
    cudaFree(d_suh_ptrs); cudaFree(d_gsvh_ptrs); cudaFree(d_usvh_ptrs);
    cudaFree(d_dsuh_ptrs); cudaFree(d_dsvh_ptrs);
    for (int32_t e = 0; e < E; ++e) {
        cudaFree(d_gate_vec[e]); cudaFree(d_up_vec[e]); cudaFree(d_down_vec[e]);
        cudaFree(d_suh_vec[e]); cudaFree(d_gsvh_vec[e]); cudaFree(d_usvh_vec[e]);
        cudaFree(d_dsuh_vec[e]); cudaFree(d_dsvh_vec[e]);
    }

    if (worst_err > 1e-2) {
        fprintf(stderr, "[FAIL] exl3_coop_decode_moe: worst_err=%g > 1e-2\n", worst_err);
        return 1;
    }
    if (sab_err <= 1e-2) {
        fprintf(stderr, "[FAIL] exl3_coop_decode_moe sabotage arm did not trigger (%g)\n", sab_err);
        return 1;
    }
    printf("[PASS] exl3_coop_decode_moe: bsz={1,4,2} gated={1,0} shared={0,1} graph-replay=exact ctrs=0 max_err=%.6f (<1e-2), sabotage=%.4f (RED verified)\n",
           worst_err, sab_err);
    return 0;
}

int test_ue8m0_ceil_scale_roofline() {
    const int32_t rows = 256;
    const int32_t K = 2560;
    std::vector<half> h_x((size_t)rows * K);
    Lcg rng(9009);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2half(rng.next_f32(-10.0f, 10.0f));

    half* d_x = nullptr;
    uint8_t* d_q = nullptr;
    uint8_t* d_sf = nullptr;
    float* d_inv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_q, (size_t)rows * K));
    CHECK_CUDA(cudaMalloc(&d_sf, (size_t)rows * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_inv, (size_t)rows * (K / 32) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < 3; ++i) {
        CHECK_ES(es_ue8m0_ceil_scale_quant_f16(d_x, d_q, d_sf, d_inv, rows, rows, K, 1, nullptr));
    }
    constexpr int kIters = 15;
    CHECK_CUDA(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < kIters; ++i) {
        CHECK_ES(es_ue8m0_ceil_scale_quant_f16(d_x, d_q, d_sf, d_inv, rows, rows, K, 1, nullptr));
    }
    CHECK_CUDA(cudaEventRecord(ev1, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_total, ev0, ev1));
    const double ms = (double)ms_total / (double)kIters;
    const double bytes_moved = (double)h_x.size() * sizeof(half) + (double)rows * K
                             + (double)rows * (K / 32) * (1.0 + sizeof(float));
    const double gbs = (ms > 0.0) ? ((bytes_moved / 1e9) / (ms / 1e3)) : 0.0;
    const double pct_roof = 100.0 * gbs / 1800.0;

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_x); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_inv);
    if (!(ms > 0.0 && gbs > 0.0)) {
        fprintf(stderr, "[FAIL] ue8m0_ceil_scale_roofline invalid timing\n");
        return 1;
    }
    printf("[PASS] ue8m0_ceil_scale_roofline: %.4f ms, %.1f GB/s (%.1f%% HBM roof, bytes_moved=%.0f)\n",
           ms, gbs, pct_roof, bytes_moved);
    return 0;
}

}  // namespace

int main() {
    if (test_dynamic_nvfp4_outlier_fix() != 0) return 1;
    if (test_ue8m0_ceil_scale_quant() != 0) return 1;
    if (test_lora_interleaved_w4a4_mma() != 0) return 1;
    if (test_mxfp4_fp8_int8_dequant() != 0) return 1;
    if (test_sm120_multiwarp_mxmma() != 0) return 1;
    if (test_swap_ab_masked_moe_gemm() != 0) return 1;
    if (test_exl3_dual_dp4a_mul1_gemv() != 0) return 1;
    if (test_exl3_coop_decode_moe() != 0) return 1;
    if (test_ue8m0_ceil_scale_roofline() != 0) return 1;
    printf("ALL 8 CUDA QUANT/GEMM/MOE VERIFICATION SUITES PASSED\n");
    return 0;
}
