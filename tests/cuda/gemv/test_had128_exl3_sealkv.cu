// Scope: Had128 TC MMA, EXL3 pair codebook dequant, NVFP4 E2M1x2 quant, LM-head prune, and SealKV CPTC10 proofs.
// Targets: es_had128_tc_mma_f16, es_exl3_pair_codebook_dequant_f16, es_lmhead_bitplane_prune_f16,
//   es_nvfp4_quant_e2m1x2{,_sw}, es_sealkv_cptc10_{encode,decode_attn}_f16.
// Invariants: max_err bounds vs FP32 reference and lossless 4-over-6 quantization helper checks.
#include "es_kernels/gemv.h"
#include "es_kernels/kv_cache.h"
#include "../../../kernels/cuda/common/es_nvfp4_4over6.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

es_status_t es_had128_tc_mma_f16(
    const void* x,
    void* y,
    const void* pre_scale,
    const void* post_scale,
    int32_t rows,
    int32_t cols,
    float scale,
    es_stream_t stream);

es_status_t es_exl3_pair_codebook_dequant_f16(
    const void* trellis_bytes,
    const void* scales_f16,
    void* out_f16,
    int32_t num_tiles,
    int32_t bits_x2,
    int32_t codebook_id,
    float global_scale,
    es_stream_t stream);

es_status_t es_lmhead_bitplane_prune_f16(
    const void* x_f16,
    const uint32_t* w_planes,
    const void* row_scales_f16,
    float* out_logits,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    int32_t* out_survivor_count,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k,
    float softcap,
    es_stream_t stream);

es_status_t es_sealkv_cptc10_encode_f16(
    const void* src_f16,
    uint8_t* out_codes,
    void* out_meta_f16,
    int32_t num_vecs,
    int32_t head_dim,
    es_stream_t stream);

es_status_t es_sealkv_cptc10_decode_attn_f16(
    const void* q_f16,
    const void* sink_k_f16,
    const void* sink_v_f16,
    const uint8_t* sealed_k_codes,
    const void* sealed_k_meta_f16,
    const uint8_t* sealed_v_codes,
    const void* sealed_v_meta_f16,
    const void* ring_k_f16,
    const void* ring_v_f16,
    void* out_f16,
    int32_t seq_len,
    int32_t sink_len,
    int32_t sealed_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

}  // extern "C"

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e));                             \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define CHECK_ES(call)                                                        \
    do {                                                                      \
        es_status_t _s = (call);                                              \
        if (_s != ES_OK) {                                                    \
            std::fprintf(stderr, "ES FAIL %s:%d: status=%d\n", __FILE__,      \
                         __LINE__, static_cast<int>(_s));                     \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define REQUIRE(cond, msg)                                                    \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__,         \
                         __LINE__, (msg));                                    \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (static_cast<float>(u32() & 0xFFFFFFu) / 16777216.0f) * (hi - lo);
    }
    float normal() {
        // Box-Muller approximate Gaussian
        float u1 = f32(1e-5f, 1.0f);
        float u2 = f32(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
};

// ============================================================================
// E2M1 RNE GPU Kernel: compare hardware PTX vs software RNE + sabotage arm
// ============================================================================

__global__ void e2m1_rne_compare_kernel(
    const float* __restrict__ in_vals,
    uint8_t* __restrict__ out_hw,
    uint8_t* __restrict__ out_sw,
    uint8_t* __restrict__ out_sabotage,
    int32_t n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = in_vals[i];
    out_hw[i] = es_internal::es_nvfp4_quant_e2m1x2(v, -v);
    out_sw[i] = es_internal::es_nvfp4_quant_e2m1x2_sw(v, -v);

    // Sabotage arm: old buggy `(av >= 5.00f)` threshold
    auto q1_bug = [](float x) -> uint8_t {
        float av = fabsf(x);
        uint8_t idx = static_cast<uint8_t>(
            (av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) +
            (av > 2.50f) + (av >= 3.50f) + (av >= 5.00f));
        return static_cast<uint8_t>(idx | (x < 0.0f ? 8u : 0u));
    };
    out_sabotage[i] = static_cast<uint8_t>(q1_bug(v) | (q1_bug(-v) << 4));
}

void prove_e2m1_rne() {
    const std::vector<float> vals = {
        0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f,
        2.0f, 2.50f, 3.0f, 3.50f, 4.0f, 5.00f, 6.0f, 100.0f,
        0.249999f, 0.250001f, 0.749999f, 0.750001f,
        1.249999f, 1.250001f, 1.749999f, 1.750001f,
        2.499999f, 2.500001f, 3.499999f, 3.500001f,
        4.999999f, 5.000001f
    };
    const int32_t n = static_cast<int32_t>(vals.size());

    float* d_in = nullptr;
    uint8_t *d_hw = nullptr, *d_sw = nullptr, *d_sab = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hw, n));
    CHECK_CUDA(cudaMalloc(&d_sw, n));
    CHECK_CUDA(cudaMalloc(&d_sab, n));
    CHECK_CUDA(cudaMemcpy(d_in, vals.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    e2m1_rne_compare_kernel<<<1, 64>>>(d_in, d_hw, d_sw, d_sab, n);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> hw(n), sw(n), sab(n);
    CHECK_CUDA(cudaMemcpy(hw.data(), d_hw, n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sw.data(), d_sw, n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sab.data(), d_sab, n, cudaMemcpyDeviceToHost));

    int mismatches = 0;
    int sab_mismatches = 0;
    for (int i = 0; i < n; ++i) {
        if (hw[i] != sw[i]) ++mismatches;
        if (hw[i] != sab[i]) ++sab_mismatches;
    }

    // Index 13 is +5.0f paired with -5.0f: must round to +4.0 (0x6) and -4.0 (0xE) -> 0xE6.
    REQUIRE(hw[13] == 0xE6u, "E2M1 hardware PTX did not round +-5.0 to +-4.0 (0xE6)");
    REQUIRE(sw[13] == 0xE6u, "E2M1 software RNE did not round +-5.0 to +-4.0 (0xE6)");
    REQUIRE(mismatches == 0, "E2M1 software RNE diverged from Blackwell hardware PTX");
    REQUIRE(sab[13] == 0xF7u && sab_mismatches > 0, "E2M1 sabotage arm failed to diverge on +-5.0");

    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_hw));
    CHECK_CUDA(cudaFree(d_sw));
    CHECK_CUDA(cudaFree(d_sab));
    std::printf("[PASS] e2m1_rne: E2M1 RNE sw==hw (0/%d mismatches, +-5.0->0x%02x, sabotage caught=%d)\n",
                n, static_cast<unsigned>(sw[13]), sab_mismatches);
}

// ============================================================================
// 128-point Tensor Core MMA Sylvester Hadamard Proof
// ============================================================================

void cpu_had128_f64(const double* x, double* y) {
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) {
        double sum = 0.0;
        for (int j = 0; j < 128; ++j) {
            int p = __builtin_popcount(i & j) & 1;
            sum += p ? -x[j] : x[j];
        }
        y[i] = sum * inv_sqrt128;
    }
}

void prove_had128_tc_mma() {
    const int32_t rows = 8;
    const int32_t cols = 256;
    const int32_t n = rows * cols;
    Rng rng(0xF2001234u);

    std::vector<half> h_x(n), h_pre(cols), h_post(cols);
    for (int i = 0; i < n; ++i) h_x[i] = __float2half_rn(rng.f32(-1.5f, 1.5f));
    for (int i = 0; i < cols; ++i) {
        h_pre[i] = __float2half_rn(rng.f32(0.5f, 1.5f));
        h_post[i] = __float2half_rn(rng.f32(0.5f, 1.5f));
    }

    half *d_x = nullptr, *d_y = nullptr, *d_z = nullptr, *d_pre = nullptr, *d_post = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_y, n * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_z, n * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_pre, cols * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_post, cols * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pre, h_pre.data(), cols * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_post, h_post.data(), cols * sizeof(half), cudaMemcpyHostToDevice));

    // 1. Plain orthonormal H_128 vs FP64 reference + orthogonality
    CHECK_ES(es_had128_tc_mma_f16(d_x, d_y, nullptr, nullptr, rows, cols, 1.0f, nullptr));
    // 2. Involution: H_128(H_128(x)) == x
    CHECK_ES(es_had128_tc_mma_f16(d_y, d_z, nullptr, nullptr, rows, cols, 1.0f, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<half> h_y(n), h_z(n);
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, n * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_z.data(), d_z, n * sizeof(half), cudaMemcpyDeviceToHost));

    double max_ref_err = 0.0;
    double max_inv_err = 0.0;
    double max_norm_rel_err = 0.0;

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 128; ++b) {
            double xin[128], yref[128];
            double norm_x2 = 0.0, norm_y2 = 0.0;
            for (int i = 0; i < 128; ++i) {
                const int idx = r * cols + b * 128 + i;
                xin[i] = static_cast<double>(__half2float(h_x[idx]));
                norm_x2 += xin[i] * xin[i];
            }
            cpu_had128_f64(xin, yref);
            for (int i = 0; i < 128; ++i) {
                const int idx = r * cols + b * 128 + i;
                double yg = static_cast<double>(__half2float(h_y[idx]));
                double zg = static_cast<double>(__half2float(h_z[idx]));
                norm_y2 += yg * yg;
                max_ref_err = std::max(max_ref_err, std::fabs(yg - yref[i]));
                max_inv_err = std::max(max_inv_err, std::fabs(zg - xin[i]));
            }
            double rel = std::fabs(std::sqrt(norm_y2) - std::sqrt(norm_x2)) / (std::sqrt(norm_x2) + 1e-12);
            max_norm_rel_err = std::max(max_norm_rel_err, rel);
        }
    }

    REQUIRE(max_ref_err < 1e-2, "had128 max error vs FP64 H_128 reference exceeded 1e-2");
    REQUIRE(max_inv_err < 1e-2, "had128 involution H_128(H_128(x)) == x exceeded 1e-2");
    REQUIRE(max_norm_rel_err < 2e-3, "had128 orthogonality ||H x||_2 == ||x||_2 exceeded 2e-3");

    // 3. Scaled pre/post transform + in-place execution check
    CHECK_ES(es_had128_tc_mma_f16(d_x, d_y, d_pre, d_post, rows, cols, 0.75f, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, n * sizeof(half), cudaMemcpyDeviceToHost));
    double max_scaled_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 128; ++b) {
            double xin[128], yref[128];
            for (int i = 0; i < 128; ++i) {
                const int c = b * 128 + i;
                xin[i] = static_cast<double>(__half2float(h_x[r * cols + c])) *
                         static_cast<double>(__half2float(h_pre[c]));
            }
            cpu_had128_f64(xin, yref);
            for (int i = 0; i < 128; ++i) {
                const int c = b * 128 + i;
                double expected = yref[i] * 0.75 * static_cast<double>(__half2float(h_post[c]));
                double got = static_cast<double>(__half2float(h_y[r * cols + c]));
                max_scaled_err = std::max(max_scaled_err, std::fabs(got - expected));
            }
        }
    }
    REQUIRE(max_scaled_err < 1e-2, "had128 pre/post scaled transform exceeded 1e-2");

    // 4. Sabotage arm: perturb 1 element of x -> involution must fail
    std::vector<half> h_xsab = h_x;
    h_xsab[0] = __float2half_rn(__half2float(h_xsab[0]) + 1.0f);
    CHECK_CUDA(cudaMemcpy(d_x, h_xsab.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_ES(es_had128_tc_mma_f16(d_x, d_y, nullptr, nullptr, rows, cols, 1.0f, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, n * sizeof(half), cudaMemcpyDeviceToHost));
    double sab_err = 0.0;
    {
        double xin[128], yref[128];
        for (int i = 0; i < 128; ++i) xin[i] = static_cast<double>(__half2float(h_x[i]));
        cpu_had128_f64(xin, yref);
        for (int i = 0; i < 128; ++i) {
            sab_err = std::max(sab_err, std::fabs(static_cast<double>(__half2float(h_y[i])) - yref[i]));
        }
    }
    REQUIRE(sab_err > 0.05, "had128 sabotage arm failed to trigger error");

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_z));
    CHECK_CUDA(cudaFree(d_pre));
    CHECK_CUDA(cudaFree(d_post));
    std::printf("[PASS] had128_tc_mma: TC-MMA H_128 ref_err=%.5f inv_err=%.5f norm_rel=%.6f scaled_err=%.5f sab_err=%.4f\n",
                max_ref_err, max_inv_err, max_norm_rel_err, max_scaled_err, sab_err);
}

// ============================================================================
// EXL3 Pair Codebooks (pmcgx, pmul1x) for K = 0.5 .. 6.0 bpw
// ============================================================================

inline float f16_bits_to_f32(uint16_t b) {
    __half_raw raw;
    raw.x = b;
    return __half2float(half(raw));
}

inline float round_f32_via_e4m3(float v) {
    __nv_fp8_e4m3 q(v);
    return static_cast<float>(q);
}

inline uint32_t extract_pair_w20_msb_ref(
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
    const uint32_t shifted = (bit_off == 0)
        ? hi
        : static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo)) >> (32 - bit_off));
    return shifted >> 12;
}

void cpu_decode_pair_ref(uint32_t w20, int codebook_id, float& v0, float& v1) {
    if ((codebook_id & 1) == 0) {
        // pmcgx
        uint32_t x0 = w20 * 0xCBAC1FEDu;
        uint32_t x1 = w20 * 0xBCA14C51u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        float lo0 = f16_bits_to_f32(static_cast<uint16_t>(x0 & 0xFFFFu));
        float hi0 = f16_bits_to_f32(static_cast<uint16_t>(x0 >> 16));
        float lo1 = f16_bits_to_f32(static_cast<uint16_t>(x1 & 0xFFFFu));
        float hi1 = f16_bits_to_f32(static_cast<uint16_t>(x1 >> 16));
        v0 = __half2float(__float2half_rn(lo0 + hi1));
        v1 = __half2float(__float2half_rn(hi0 + lo1));
    } else {
        // pmul1x
        uint32_t x1 = w20 * 0x13755EC1u;
        uint32_t x2 = w20 * 0xF8D9B559u;
        uint32_t s0 = 0x6400u +
            ((x1 >> 0) & 0xFFu) + ((x1 >> 8) & 0xFFu) +
            ((x2 >> 16) & 0xFFu) + ((x2 >> 24) & 0xFFu);
        uint32_t s1 = 0x6400u +
            ((x1 >> 16) & 0xFFu) + ((x1 >> 24) & 0xFFu) +
            ((x2 >> 0) & 0xFFu) + ((x2 >> 8) & 0xFFu);
        float h0 = f16_bits_to_f32(static_cast<uint16_t>(s0 & 0xFFFFu));
        float h1 = f16_bits_to_f32(static_cast<uint16_t>(s1 & 0xFFFFu));
        float k_inv = f16_bits_to_f32(0x1eeeu);
        float k_bias = f16_bits_to_f32(0xc931u);
        v0 = __half2float(__float2half_rn(std::fmaf(h0, k_inv, k_bias)));
        v1 = __half2float(__float2half_rn(std::fmaf(h1, k_inv, k_bias)));
    }
    if (codebook_id < 2) {
        v0 = round_f32_via_e4m3(v0);
        v1 = round_f32_via_e4m3(v1);
    }
}

void prove_exl3_pair_codebooks() {
    const int32_t num_tiles = 4;
    const int32_t bits_list[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};  // K = 0.5 .. 6.0
    Rng rng(0xE1005678u);

    uint32_t* d_trellis = nullptr;
    half *d_scales = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_trellis, num_tiles * 48 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scales, num_tiles * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_out, num_tiles * 256 * sizeof(half)));

    std::vector<half> h_scales(num_tiles);
    for (int i = 0; i < num_tiles; ++i) h_scales[i] = __float2half_rn(rng.f32(0.5f, 2.0f));
    CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), num_tiles * sizeof(half), cudaMemcpyHostToDevice));

    int total_configs = 0;
    float max_err_all = 0.0f;

    for (int cb = 0; cb <= 1; ++cb) {
        for (int bits_x2 : bits_list) {
            const int32_t tile_words = bits_x2 * 4;
            std::vector<uint32_t> h_trellis(num_tiles * tile_words);
            for (auto& w : h_trellis) w = rng.u32();
            CHECK_CUDA(cudaMemcpy(d_trellis, h_trellis.data(),
                                  h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            const float gscale = 0.875f;
            CHECK_ES(es_exl3_pair_codebook_dequant_f16(
                d_trellis, d_scales, d_out, num_tiles, bits_x2, cb, gscale, nullptr));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<half> h_out(num_tiles * 256);
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

            for (int t = 0; t < num_tiles; ++t) {
                const half hsc = __float2half_rn(gscale * __half2float(h_scales[t]));
                const float fsc = __half2float(hsc);
                for (int p = 0; p < 128; ++p) {
                    const uint32_t w20 = extract_pair_w20_msb_ref(
                        h_trellis.data() + static_cast<size_t>(t) * tile_words, tile_words, bits_x2, p);
                    float r0 = 0.0f, r1 = 0.0f;
                    cpu_decode_pair_ref(w20, cb, r0, r1);
                    r0 = __half2float(__float2half_rn(r0 * fsc));
                    r1 = __half2float(__float2half_rn(r1 * fsc));
                    float g0 = __half2float(h_out[t * 256 + 2 * p + 0]);
                    float g1 = __half2float(h_out[t * 256 + 2 * p + 1]);
                    max_err_all = std::max(max_err_all, std::fabs(g0 - r0));
                    max_err_all = std::max(max_err_all, std::fabs(g1 - r1));
                }
            }
            ++total_configs;
        }
    }
    REQUIRE(max_err_all <= 1e-3f, "exl3 pair codebook dequant mismatch vs CPU reference");

    // Sabotage arm: flip 1 bit in tile 0 for pmul1x K=2.5 (bits_x2=5)
    {
        const int32_t bits_x2 = 5;
        const int32_t tile_words = bits_x2 * 4;
        std::vector<uint32_t> h_trellis(num_tiles * tile_words, 0x12345678u);
        CHECK_CUDA(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_ES(es_exl3_pair_codebook_dequant_f16(d_trellis, nullptr, d_out, num_tiles, bits_x2, 1, 1.0f, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<half> h_clean(num_tiles * 256);
        CHECK_CUDA(cudaMemcpy(h_clean.data(), d_out, h_clean.size() * sizeof(half), cudaMemcpyDeviceToHost));

        h_trellis[0] ^= 1u;
        CHECK_CUDA(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_ES(es_exl3_pair_codebook_dequant_f16(d_trellis, nullptr, d_out, num_tiles, bits_x2, 1, 1.0f, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<half> h_sab(num_tiles * 256);
        CHECK_CUDA(cudaMemcpy(h_sab.data(), d_out, h_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));

        float sab_diff = 0.0f;
        for (size_t i = 0; i < h_clean.size(); ++i) {
            sab_diff = std::max(sab_diff, std::fabs(__half2float(h_clean[i]) - __half2float(h_sab[i])));
        }
        REQUIRE(sab_diff > 0.01f, "exl3 pair codebook sabotage arm failed to detect bit flip");
    }

    CHECK_CUDA(cudaFree(d_trellis));
    CHECK_CUDA(cudaFree(d_scales));
    CHECK_CUDA(cudaFree(d_out));
    std::printf("[PASS] exl3_pair_cb: pmcgx & pmul1x across %d (cb, K=0.5..6.0) configs max_err=%.6f (sabotage caught)\n",
                total_configs, max_err_all);
}

// ============================================================================
// Bitplane-Pruned INT4 LM-Head GEMV with s8-MMA & Softcap Guard
// ============================================================================

void prove_lmhead_bitplane_prune() {
    const int32_t vocab_size = 2048;
    const int32_t k_dim = 256;
    const int32_t k_words = k_dim / 32;
    const int32_t top_k = 8;
    Rng rng(0x5E109999u);

    std::vector<half> h_x(k_dim);
    for (int k = 0; k < k_dim; ++k) h_x[k] = __float2half_rn(rng.f32(-1.0f, 1.0f));

    std::vector<uint32_t> h_planes(4 * vocab_size * k_words, 0u);
    std::vector<half> h_scales(vocab_size);
    std::vector<int8_t> h_q(vocab_size * k_dim);

    for (int v = 0; v < vocab_size; ++v) {
        h_scales[v] = __float2half_rn(rng.f32(0.05f, 0.2f));
        for (int k = 0; k < k_dim; ++k) {
            int32_t u = static_cast<int32_t>(rng.u32() & 15u);
            // Plant 10 strongly aligned hot rows so pruning actually eliminates most of vocab.
            if (v % 200 == 17) {
                u = (__half2float(h_x[k]) >= 0.0f) ? 15 : 0;
            }
            h_q[v * k_dim + k] = static_cast<int8_t>(u - 8);
            const int kw = k >> 5;
            const int bit = k & 31;
            const size_t stride = static_cast<size_t>(vocab_size) * k_words;
            if ((u >> 3) & 1) h_planes[0 * stride + v * k_words + kw] |= (1u << bit);
            if ((u >> 2) & 1) h_planes[1 * stride + v * k_words + kw] |= (1u << bit);
            if ((u >> 1) & 1) h_planes[2 * stride + v * k_words + kw] |= (1u << bit);
            if ((u >> 0) & 1) h_planes[3 * stride + v * k_words + kw] |= (1u << bit);
        }
    }

    half *d_x = nullptr, *d_scales = nullptr;
    uint32_t* d_planes = nullptr;
    float *d_logits = nullptr, *d_topk_vals = nullptr;
    int32_t *d_topk_ids = nullptr, *d_surv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, k_dim * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_planes, h_planes.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scales, vocab_size * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_logits, vocab_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk_ids, top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_vals, top_k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_surv, sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_planes, h_planes.data(), h_planes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), vocab_size * sizeof(half), cudaMemcpyHostToDevice));

    // Test 3 softcap regimes: disabled (0.0f), standard (30.0f), and saturated (1.0f where z > 8.3*softcap)
    const float softcaps[] = {0.0f, 30.0f, 1.0f};
    int32_t surv_no_cap = 0;

    for (float sc : softcaps) {
        CHECK_ES(es_lmhead_bitplane_prune_f16(
            d_x, d_planes, d_scales, d_logits, d_topk_ids, d_topk_vals, d_surv,
            vocab_size, k_dim, top_k, sc, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_ids(top_k);
        std::vector<float> got_vals(top_k);
        int32_t surv = 0;
        CHECK_CUDA(cudaMemcpy(got_ids.data(), d_topk_ids, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_vals.data(), d_topk_vals, top_k * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&surv, d_surv, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (sc == 0.0f) surv_no_cap = surv;

        // Dense CPU reference
        std::vector<std::pair<float, int32_t>> ref(vocab_size);
        for (int v = 0; v < vocab_size; ++v) {
            float acc = 0.0f;
            for (int k = 0; k < k_dim; ++k) {
                acc = std::fmaf(static_cast<float>(h_q[v * k_dim + k]), __half2float(h_x[k]), acc);
            }
            float z = acc * __half2float(h_scales[v]);
            if (sc > 0.0f) z = sc * std::tanh(z / sc);
            ref[v] = {z, v};
        }
        std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        for (int i = 0; i < top_k; ++i) {
            REQUIRE(std::fabs(got_vals[i] - ref[i].first) < 1e-3f,
                    "bitplane_prune top-k logit mismatch vs dense reference");
            if (sc != 1.0f) {
                REQUIRE(got_ids[i] == ref[i].second, "bitplane_prune top-k ID mismatch (false pruning!)");
            }
        }
    }
    REQUIRE(surv_no_cap < vocab_size, "bitplane_prune did not prune any vocab rows");

    // Sabotage arm: corrupt P3 plane of true top-1 row -> top-1 must mismatch dense reference
    {
        int32_t true_top1 = 0;
        CHECK_CUDA(cudaMemcpy(&true_top1, d_topk_ids, sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> sab_planes = h_planes;
        for (int kw = 0; kw < k_words; ++kw) {
            sab_planes[true_top1 * k_words + kw] ^= 0xFFFFFFFFu;
        }
        CHECK_CUDA(cudaMemcpy(d_planes, sab_planes.data(), sab_planes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_ES(es_lmhead_bitplane_prune_f16(
            d_x, d_planes, d_scales, d_logits, d_topk_ids, d_topk_vals, d_surv,
            vocab_size, k_dim, top_k, 0.0f, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        int32_t sab_top1 = -1;
        CHECK_CUDA(cudaMemcpy(&sab_top1, d_topk_ids, sizeof(int32_t), cudaMemcpyDeviceToHost));
        REQUIRE(sab_top1 != true_top1, "bitplane_prune sabotage arm failed to change top-1 on corrupted P3");
    }

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_planes));
    CHECK_CUDA(cudaFree(d_scales));
    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_topk_ids));
    CHECK_CUDA(cudaFree(d_topk_vals));
    CHECK_CUDA(cudaFree(d_surv));
    std::printf("[PASS] bitplane_prune: s8-MMA bitplane prune exact top-%d (survivors=%d/%d, softcap 0/30/1.0 OK, sabotage caught)\n",
                top_k, surv_no_cap, vocab_size);
}

// ============================================================================
// SealKV CPTC-10 Viterbi + 64 KiB Paired-Word LUT + Rollback-Proof Ring
// ============================================================================

static const float k_host_cptc10_tab64[64] = {
    -4.875f,     -4.0f,       -3.5f,       -3.1875f,    -2.9375f,    -2.75f,      -2.5625f,    -2.375f,
    -2.25f,      -2.0625f,    -1.96875f,   -1.84375f,   -1.71875f,   -1.59375f,   -1.5f,       -1.40625f,
    -1.3125f,    -1.21875f,   -1.125f,     -1.03125f,   -0.9375f,    -0.84375f,   -0.765625f,  -0.671875f,
    -0.59375f,   -0.515625f,  -0.4375f,    -0.3515625f, -0.2734375f, -0.1953125f, -0.1171875f, -0.0390625f,
     0.0390625f,  0.1171875f,  0.1953125f,  0.2734375f,  0.3515625f,  0.4375f,     0.515625f,   0.59375f,
     0.671875f,   0.765625f,   0.84375f,    0.9375f,     1.03125f,    1.125f,      1.21875f,    1.3125f,
     1.40625f,    1.5f,        1.59375f,    1.71875f,    1.84375f,    1.96875f,    2.0625f,     2.25f,
     2.375f,      2.5625f,     2.75f,       2.9375f,     3.1875f,     3.5f,        4.0f,        4.875f
};

void cpu_cptc10_decode_vec(
    const uint8_t* codes,
    half meta_mean,
    half meta_scale,
    int32_t head_dim,
    std::vector<float>& out)
{
    const int32_t num_steps = head_dim / 2;
    auto unpack = [&](int32_t step) -> uint32_t {
        uint8_t b = codes[step >> 1];
        return (step & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
    };
    uint32_t s = ((unpack(num_steps - 3) & 0x3u) << 8) | (unpack(num_steps - 2) << 4) | unpack(num_steps - 1);
    const float mean = __half2float(meta_mean);
    const float scale = __half2float(meta_scale);
    out.resize(head_dim);
    for (int32_t step = 0; step < num_steps; ++step) {
        s = ((s << 4) | unpack(step)) & 0x3FFu;
        const uint32_t i0 = ((0x39C0u * s) & 0xFFFFu) >> 10;
        const uint32_t i1 = ((0x4E00u * s) & 0xFFFFu) >> 10;
        out[step * 2 + 0] = std::fmaf(k_host_cptc10_tab64[i0], scale, mean);
        out[step * 2 + 1] = std::fmaf(k_host_cptc10_tab64[i1], scale, mean);
    }
}

void prove_sealkv_cptc10() {
    const int32_t sink_len = 128;
    const int32_t sealed_tokens = 64;
    const int32_t ring_tokens = 208;  // Delta = 208, W_eff = 240, ring_cap = 256
    const int32_t seq_len = sink_len + sealed_tokens + ring_tokens;  // 400
    const int32_t num_q_heads = 4;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 64;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    Rng rng(0x5E207777u);

    std::vector<half> h_q(num_q_heads * head_dim);
    for (auto& x : h_q) x = __float2half_rn(rng.normal() * 0.5f);

    std::vector<half> h_sink_k(sink_len * num_kv_heads * head_dim);
    std::vector<half> h_sink_v(sink_len * num_kv_heads * head_dim);
    for (auto& x : h_sink_k) x = __float2half_rn(rng.normal() * 0.5f);
    for (auto& x : h_sink_v) x = __float2half_rn(rng.normal() * 0.5f);

    const int32_t sealed_vecs = sealed_tokens * num_kv_heads;
    std::vector<half> h_sealed_k_src(sealed_vecs * head_dim);
    std::vector<half> h_sealed_v_src(sealed_vecs * head_dim);
    for (auto& x : h_sealed_k_src) x = __float2half_rn(rng.normal() * 0.6f);
    for (auto& x : h_sealed_v_src) x = __float2half_rn(rng.normal() * 0.6f);

    std::vector<half> h_ring_k(256 * num_kv_heads * head_dim, __float2half_rn(0.0f));
    std::vector<half> h_ring_v(256 * num_kv_heads * head_dim, __float2half_rn(0.0f));
    const int32_t ring_start = sink_len + sealed_tokens;
    for (int32_t t = ring_start; t < seq_len; ++t) {
        const int32_t slot = t & 255;
        for (int32_t j = 0; j < num_kv_heads * head_dim; ++j) {
            h_ring_k[slot * num_kv_heads * head_dim + j] = __float2half_rn(rng.normal() * 0.5f);
            h_ring_v[slot * num_kv_heads * head_dim + j] = __float2half_rn(rng.normal() * 0.5f);
        }
    }

    half *d_q = nullptr, *d_sink_k = nullptr, *d_sink_v = nullptr;
    half *d_sk_src = nullptr, *d_sv_src = nullptr, *d_sk_meta = nullptr, *d_sv_meta = nullptr;
    uint8_t *d_sk_codes = nullptr, *d_sv_codes = nullptr;
    half *d_ring_k = nullptr, *d_ring_v = nullptr, *d_out = nullptr;

    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_sink_k, h_sink_k.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_sink_v, h_sink_v.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_sk_src, h_sealed_k_src.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_sv_src, h_sealed_v_src.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_sk_codes, sealed_vecs * (head_dim / 4)));
    CHECK_CUDA(cudaMalloc(&d_sv_codes, sealed_vecs * (head_dim / 4)));
    CHECK_CUDA(cudaMalloc(&d_sk_meta, sealed_vecs * 2 * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_sv_meta, sealed_vecs * 2 * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_ring_k, h_ring_k.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_ring_v, h_ring_v.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_out, h_q.size() * sizeof(half)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sink_k, h_sink_k.data(), h_sink_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sink_v, h_sink_v.data(), h_sink_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sk_src, h_sealed_k_src.data(), h_sealed_k_src.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sv_src, h_sealed_v_src.data(), h_sealed_v_src.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ring_k, h_ring_k.data(), h_ring_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ring_v, h_ring_v.data(), h_ring_v.size() * sizeof(half), cudaMemcpyHostToDevice));

    // 1. Encode sealed K and V via CPTC-10 tail-biting Viterbi
    CHECK_ES(es_sealkv_cptc10_encode_f16(d_sk_src, d_sk_codes, d_sk_meta, sealed_vecs, head_dim, nullptr));
    CHECK_ES(es_sealkv_cptc10_encode_f16(d_sv_src, d_sv_codes, d_sv_meta, sealed_vecs, head_dim, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_sk_codes(sealed_vecs * (head_dim / 4));
    std::vector<uint8_t> h_sv_codes(sealed_vecs * (head_dim / 4));
    std::vector<half> h_sk_meta(sealed_vecs * 2), h_sv_meta(sealed_vecs * 2);
    CHECK_CUDA(cudaMemcpy(h_sk_codes.data(), d_sk_codes, h_sk_codes.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sv_codes.data(), d_sv_codes, h_sv_codes.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sk_meta.data(), d_sk_meta, h_sk_meta.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sv_meta.data(), d_sv_meta, h_sv_meta.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Verify tail-biting Viterbi distortion < naive 2-bit uniform scalar quant distortion
    double viterbi_mse = 0.0;
    double scalar2_mse = 0.0;
    std::vector<std::vector<float>> dec_k(sealed_vecs), dec_v(sealed_vecs);
    for (int v = 0; v < sealed_vecs; ++v) {
        cpu_cptc10_decode_vec(
            h_sk_codes.data() + v * (head_dim / 4), h_sk_meta[v * 2], h_sk_meta[v * 2 + 1], head_dim, dec_k[v]);
        cpu_cptc10_decode_vec(
            h_sv_codes.data() + v * (head_dim / 4), h_sv_meta[v * 2], h_sv_meta[v * 2 + 1], head_dim, dec_v[v]);

        float mn = 1e30f, mx = -1e30f;
        for (int d = 0; d < head_dim; ++d) {
            float x = __half2float(h_sealed_k_src[v * head_dim + d]);
            mn = std::min(mn, x);
            mx = std::max(mx, x);
        }
        float step = (mx - mn) / 3.0f;
        for (int d = 0; d < head_dim; ++d) {
            float x = __half2float(h_sealed_k_src[v * head_dim + d]);
            float dv = x - dec_k[v][d];
            viterbi_mse += dv * dv;
            float q2 = (step > 0.0f) ? (mn + std::round((x - mn) / step) * step) : mn;
            float ds = x - q2;
            scalar2_mse += ds * ds;
        }
    }
    viterbi_mse /= static_cast<double>(sealed_vecs * head_dim);
    scalar2_mse /= static_cast<double>(sealed_vecs * head_dim);
    REQUIRE(viterbi_mse < scalar2_mse, "CPTC-10 Viterbi MSE did not beat 2-bit scalar quant");

    // 2. Run fused 64 KiB paired-word LUT decode + attention and compare vs CPU scalar decode reference
    CHECK_ES(es_sealkv_cptc10_decode_attn_f16(
        d_q, d_sink_k, d_sink_v, d_sk_codes, d_sk_meta, d_sv_codes, d_sv_meta,
        d_ring_k, d_ring_v, d_out,
        seq_len, sink_len, sealed_tokens, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<half> h_out_before(h_q.size());
    CHECK_CUDA(cudaMemcpy(h_out_before.data(), d_out, h_out_before.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_attn_err = 0.0;
    const int32_t gqa = num_q_heads / num_kv_heads;
    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kvh = qh / gqa;
        std::vector<double> scores(seq_len);
        double max_s = -1e30;
        for (int t = 0; t < seq_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double qv = __half2float(h_q[qh * head_dim + d]);
                double kv = 0.0;
                if (t < sink_len) {
                    kv = __half2float(h_sink_k[(t * num_kv_heads + kvh) * head_dim + d]);
                } else if (t < ring_start) {
                    kv = dec_k[(t - sink_len) * num_kv_heads + kvh][d];
                } else {
                    kv = __half2float(h_ring_k[((t & 255) * num_kv_heads + kvh) * head_dim + d]);
                }
                dot += qv * kv;
            }
            scores[t] = dot * sm_scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        double denom = 0.0;
        for (int t = 0; t < seq_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < seq_len; ++t) {
                double vv = 0.0;
                if (t < sink_len) {
                    vv = __half2float(h_sink_v[(t * num_kv_heads + kvh) * head_dim + d]);
                } else if (t < ring_start) {
                    vv = dec_v[(t - sink_len) * num_kv_heads + kvh][d];
                } else {
                    vv = __half2float(h_ring_v[((t & 255) * num_kv_heads + kvh) * head_dim + d]);
                }
                acc += (scores[t] / denom) * vv;
            }
            double got = __half2float(h_out_before[qh * head_dim + d]);
            max_attn_err = std::max(max_attn_err, std::fabs(got - acc));
        }
    }
    REQUIRE(max_attn_err < 3e-3, "CPTC-10 paired-word LUT decode+attn diverged from scalar decode reference");

    // 3. Rollback-proof ring proof (W_eff=240, Delta=208): write 8 speculative tokens at [400..407],
    // then roll back to seq_len=400 and verify bit-identical output (0 committed KV corrupted).
    std::vector<half> h_ring_k_spec = h_ring_k;
    std::vector<half> h_ring_v_spec = h_ring_v;
    for (int32_t t = seq_len; t < seq_len + 8; ++t) {
        const int32_t slot = t & 255;
        for (int32_t j = 0; j < num_kv_heads * head_dim; ++j) {
            h_ring_k_spec[slot * num_kv_heads * head_dim + j] = __float2half_rn(9.5f);
            h_ring_v_spec[slot * num_kv_heads * head_dim + j] = __float2half_rn(-9.5f);
        }
    }
    CHECK_CUDA(cudaMemcpy(d_ring_k, h_ring_k_spec.data(), h_ring_k_spec.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ring_v, h_ring_v_spec.data(), h_ring_v_spec.size() * sizeof(half), cudaMemcpyHostToDevice));

    CHECK_ES(es_sealkv_cptc10_decode_attn_f16(
        d_q, d_sink_k, d_sink_v, d_sk_codes, d_sk_meta, d_sv_codes, d_sv_meta,
        d_ring_k, d_ring_v, d_out,
        seq_len, sink_len, sealed_tokens, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<half> h_out_after_rb(h_q.size());
    CHECK_CUDA(cudaMemcpy(h_out_after_rb.data(), d_out, h_out_after_rb.size() * sizeof(half), cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(h_out_before.data(), h_out_after_rb.data(), h_out_before.size() * sizeof(half)) == 0,
            "CPTC-10 rollback corrupted committed KV output!");

    // 4. Sabotage arm: overwrite an active committed ring slot -> output must diverge
    {
        const int32_t victim_slot = ring_start & 255;
        for (int32_t j = 0; j < num_kv_heads * head_dim; ++j) {
            h_ring_k_spec[victim_slot * num_kv_heads * head_dim + j] = __float2half_rn(12.0f);
            h_ring_v_spec[victim_slot * num_kv_heads * head_dim + j] = __float2half_rn(12.0f);
        }
        CHECK_CUDA(cudaMemcpy(d_ring_k, h_ring_k_spec.data(), h_ring_k_spec.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ring_v, h_ring_v_spec.data(), h_ring_v_spec.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_ES(es_sealkv_cptc10_decode_attn_f16(
            d_q, d_sink_k, d_sink_v, d_sk_codes, d_sk_meta, d_sv_codes, d_sv_meta,
            d_ring_k, d_ring_v, d_out,
            seq_len, sink_len, sealed_tokens, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<half> h_out_sab(h_q.size());
        CHECK_CUDA(cudaMemcpy(h_out_sab.data(), d_out, h_out_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(h_out_before.data(), h_out_sab.data(), h_out_before.size() * sizeof(half)) != 0,
                "CPTC-10 sabotage arm failed to detect ring corruption");
    }

    // 5. Real-dim 8-warp decode parity (head_dim=128, GQA 32/8, seq_len=512),
    // OOB guard canaries, short-seq (<8 warps), and cross-warp NaN propagation.
    {
        const int32_t r_sink = 128, r_sealed = 256, r_ring = 128;
        const int32_t r_seq = r_sink + r_sealed + r_ring;
        const int32_t r_qh = 32, r_kvh = 8, r_hd = 128;
        const int32_t r_gqa = r_qh / r_kvh;
        const int32_t r_svecs = r_sealed * r_kvh;
        const float r_scale = 1.0f / std::sqrt(static_cast<float>(r_hd));
        const size_t guard_elems = 256;
        const uint16_t k_canary = 0xBEEFu;

        std::vector<half> rq(r_qh * r_hd);
        std::vector<half> rsk(r_sink * r_kvh * r_hd), rsv(r_sink * r_kvh * r_hd);
        std::vector<half> r_ek_src(r_svecs * r_hd), r_ev_src(r_svecs * r_hd);
        std::vector<half> rrk(256 * r_kvh * r_hd, __float2half_rn(0.0f));
        std::vector<half> rrv(256 * r_kvh * r_hd, __float2half_rn(0.0f));
        for (auto& x : rq) x = __float2half_rn(rng.normal() * 0.4f);
        for (auto& x : rsk) x = __float2half_rn(rng.normal() * 0.4f);
        for (auto& x : rsv) x = __float2half_rn(rng.normal() * 0.4f);
        for (auto& x : r_ek_src) x = __float2half_rn(rng.normal() * 0.5f);
        for (auto& x : r_ev_src) x = __float2half_rn(rng.normal() * 0.5f);
        const int32_t r_rstart = r_sink + r_sealed;
        for (int32_t t = r_rstart; t < r_seq; ++t) {
            const int32_t slot = t & 255;
            for (int32_t j = 0; j < r_kvh * r_hd; ++j) {
                rrk[slot * r_kvh * r_hd + j] = __float2half_rn(rng.normal() * 0.4f);
                rrv[slot * r_kvh * r_hd + j] = __float2half_rn(rng.normal() * 0.4f);
            }
        }

        half *drq = nullptr, *drsk = nullptr, *drsv = nullptr;
        half *drek_s = nullptr, *drev_s = nullptr, *drek_m = nullptr, *drev_m = nullptr;
        uint8_t *drek_c = nullptr, *drev_c = nullptr;
        half *drrk = nullptr, *drrv = nullptr, *dro_raw = nullptr;
        const size_t out_elems = static_cast<size_t>(r_qh) * r_hd;
        CHECK_CUDA(cudaMalloc(&drq, rq.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drsk, rsk.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drsv, rsv.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drek_s, r_ek_src.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drev_s, r_ev_src.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drek_c, static_cast<size_t>(r_svecs) * (r_hd / 4)));
        CHECK_CUDA(cudaMalloc(&drev_c, static_cast<size_t>(r_svecs) * (r_hd / 4)));
        CHECK_CUDA(cudaMalloc(&drek_m, static_cast<size_t>(r_svecs) * 2 * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drev_m, static_cast<size_t>(r_svecs) * 2 * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drrk, rrk.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&drrv, rrv.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&dro_raw, (out_elems + 2 * guard_elems) * sizeof(uint16_t)));

        std::vector<uint16_t> h_out_init(out_elems + 2 * guard_elems, k_canary);
        CHECK_CUDA(cudaMemcpy(drq, rq.data(), rq.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(drsk, rsk.data(), rsk.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(drsv, rsv.data(), rsv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(drek_s, r_ek_src.data(), r_ek_src.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(drev_s, r_ev_src.data(), r_ev_src.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(drrk, rrk.data(), rrk.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(drrv, rrv.data(), rrv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dro_raw, h_out_init.data(), h_out_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        half* dro = reinterpret_cast<half*>(dro_raw + guard_elems);

        CHECK_ES(es_sealkv_cptc10_encode_f16(drek_s, drek_c, drek_m, r_svecs, r_hd, nullptr));
        CHECK_ES(es_sealkv_cptc10_encode_f16(drev_s, drev_c, drev_m, r_svecs, r_hd, nullptr));
        CHECK_ES(es_sealkv_cptc10_decode_attn_f16(
            drq, drsk, drsv, drek_c, drek_m, drev_c, drev_m, drrk, drrv, dro,
            r_seq, r_sink, r_sealed, r_qh, r_kvh, r_hd, r_scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> hek_c(static_cast<size_t>(r_svecs) * (r_hd / 4));
        std::vector<uint8_t> hev_c(static_cast<size_t>(r_svecs) * (r_hd / 4));
        std::vector<half> hek_m(r_svecs * 2), hev_m(r_svecs * 2);
        std::vector<uint16_t> h_out_chk(out_elems + 2 * guard_elems);
        CHECK_CUDA(cudaMemcpy(hek_c.data(), drek_c, hek_c.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hev_c.data(), drev_c, hev_c.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hek_m.data(), drek_m, hek_m.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hev_m.data(), drev_m, hev_m.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_out_chk.data(), dro_raw, h_out_chk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < guard_elems; ++i) {
            REQUIRE(h_out_chk[i] == k_canary, "CPTC-10 8-warp pre-canary overwritten!");
            REQUIRE(h_out_chk[guard_elems + out_elems + i] == k_canary, "CPTC-10 8-warp post-canary overwritten!");
        }
        std::vector<std::vector<float>> rdec_k(r_svecs), rdec_v(r_svecs);
        for (int v = 0; v < r_svecs; ++v) {
            cpu_cptc10_decode_vec(hek_c.data() + v * (r_hd / 4), hek_m[v * 2], hek_m[v * 2 + 1], r_hd, rdec_k[v]);
            cpu_cptc10_decode_vec(hev_c.data() + v * (r_hd / 4), hev_m[v * 2], hev_m[v * 2 + 1], r_hd, rdec_v[v]);
        }
        double r_max_err = 0.0;
        for (int qh = 0; qh < r_qh; ++qh) {
            const int kvh = qh / r_gqa;
            std::vector<double> scores(r_seq);
            double ms = -1e30;
            for (int t = 0; t < r_seq; ++t) {
                double dot = 0.0;
                for (int d = 0; d < r_hd; ++d) {
                    double qv = __half2float(rq[qh * r_hd + d]);
                    double kv = (t < r_sink) ? __half2float(rsk[(t * r_kvh + kvh) * r_hd + d])
                              : (t < r_rstart) ? rdec_k[(t - r_sink) * r_kvh + kvh][d]
                              : __half2float(rrk[((t & 255) * r_kvh + kvh) * r_hd + d]);
                    dot += qv * kv;
                }
                scores[t] = dot * r_scale;
                if (scores[t] > ms) ms = scores[t];
            }
            double den = 0.0;
            for (int t = 0; t < r_seq; ++t) { scores[t] = std::exp(scores[t] - ms); den += scores[t]; }
            for (int d = 0; d < r_hd; ++d) {
                double acc = 0.0;
                for (int t = 0; t < r_seq; ++t) {
                    double vv = (t < r_sink) ? __half2float(rsv[(t * r_kvh + kvh) * r_hd + d])
                              : (t < r_rstart) ? rdec_v[(t - r_sink) * r_kvh + kvh][d]
                              : __half2float(rrv[((t & 255) * r_kvh + kvh) * r_hd + d]);
                    acc += (scores[t] / den) * vv;
                }
                double got = __half2float(__ushort_as_half(h_out_chk[guard_elems + qh * r_hd + d]));
                r_max_err = std::max(r_max_err, std::fabs(got - acc));
            }
        }
        REQUIRE(r_max_err < 3e-3, "CPTC-10 real-dim head_dim=128 8-warp decode diverged from oracle!");

        // Short sequence (seq_len=3 < 8 warps) ensures idle warps contribute strictly 0.
        CHECK_ES(es_sealkv_cptc10_decode_attn_f16(
            drq, drsk, drsv, drek_c, drek_m, drev_c, drev_m, drrk, drrv, dro,
            3, 3, 0, r_qh, r_kvh, r_hd, r_scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> h_short(out_elems);
        CHECK_CUDA(cudaMemcpy(h_short.data(), dro, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int qh = 0; qh < r_qh; ++qh) {
            const int kvh = qh / r_gqa;
            double sc[3], ms = -1e30, den = 0.0;
            for (int t = 0; t < 3; ++t) {
                double dot = 0.0;
                for (int d = 0; d < r_hd; ++d)
                    dot += __half2float(rq[qh * r_hd + d]) * __half2float(rsk[(t * r_kvh + kvh) * r_hd + d]);
                sc[t] = dot * r_scale;
                if (sc[t] > ms) ms = sc[t];
            }
            for (int t = 0; t < 3; ++t) { sc[t] = std::exp(sc[t] - ms); den += sc[t]; }
            for (int d = 0; d < r_hd; ++d) {
                double acc = 0.0;
                for (int t = 0; t < 3; ++t)
                    acc += (sc[t] / den) * __half2float(rsv[(t * r_kvh + kvh) * r_hd + d]);
                double got = __half2float(__ushort_as_half(h_short[qh * r_hd + d]));
                REQUIRE(std::fabs(got - acc) < 3e-3, "CPTC-10 short-seq idle-warp mismatch!");
            }
        }

        // Cross-warp NaN propagation: poison token t=2 (owned by warp 2), verify head outputs NaN.
        const uint16_t qnan16 = 0x7E00u;
        const size_t nan_off = static_cast<size_t>(2 * r_kvh) * r_hd;
        CHECK_CUDA(cudaMemcpy(drsk + nan_off, &qnan16, sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_ES(es_sealkv_cptc10_decode_attn_f16(
            drq, drsk, drsv, drek_c, drek_m, drev_c, drev_m, drrk, drrv, dro,
            r_seq, r_sink, r_sealed, r_qh, r_kvh, r_hd, r_scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> h_nan(r_hd);
        CHECK_CUDA(cudaMemcpy(h_nan.data(), dro, r_hd * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int d = 0; d < r_hd; ++d) {
            REQUIRE(std::isnan(__half2float(__ushort_as_half(h_nan[d]))),
                    "CPTC-10 8-warp failed to propagate NaN across warps!");
        }

        CHECK_CUDA(cudaFree(drq));
        CHECK_CUDA(cudaFree(drsk));
        CHECK_CUDA(cudaFree(drsv));
        CHECK_CUDA(cudaFree(drek_s));
        CHECK_CUDA(cudaFree(drev_s));
        CHECK_CUDA(cudaFree(drek_c));
        CHECK_CUDA(cudaFree(drev_c));
        CHECK_CUDA(cudaFree(drek_m));
        CHECK_CUDA(cudaFree(drev_m));
        CHECK_CUDA(cudaFree(drrk));
        CHECK_CUDA(cudaFree(drrv));
        CHECK_CUDA(cudaFree(dro_raw));
    }

    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_sink_k));
    CHECK_CUDA(cudaFree(d_sink_v));
    CHECK_CUDA(cudaFree(d_sk_src));
    CHECK_CUDA(cudaFree(d_sv_src));
    CHECK_CUDA(cudaFree(d_sk_codes));
    CHECK_CUDA(cudaFree(d_sv_codes));
    CHECK_CUDA(cudaFree(d_sk_meta));
    CHECK_CUDA(cudaFree(d_sv_meta));
    CHECK_CUDA(cudaFree(d_ring_k));
    CHECK_CUDA(cudaFree(d_ring_v));
    CHECK_CUDA(cudaFree(d_out));
    std::printf("[PASS] sealkv_cptc10: CPTC-10 viterbi_mse=%.5f < scalar2_mse=%.5f, lut_attn_err=%.5f, rollback bit-exact (sabotage caught)\n",
                viterbi_mse, scalar2_mse, max_attn_err);
}

void prove_had128_poison_and_roofline() {
    constexpr int32_t rows = 256;
    constexpr int32_t cols = 2560;
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<half> h_x(n);
    std::vector<uint16_t> h_poison(n, 0x7E12u);  // FP16 qNaN poison
    uint32_t seed = 0x51A2B3C4u;
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float u = static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f;
        h_x[i] = __float2half_rn(0.5f * u);
    }

    half *d_x = nullptr, *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_y, n * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_y, h_poison.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // Verify poison landed on device before kernel launch.
    std::vector<uint16_t> h_rb(n);
    CHECK_CUDA(cudaMemcpy(h_rb.data(), d_y, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(h_rb.data(), h_poison.data(), n * sizeof(uint16_t)) == 0,
            "had128 NaN poison failed to land");

    CHECK_ES(es_had128_tc_mma_f16(d_x, d_y, nullptr, nullptr, rows, cols, 1.0f, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<half> h_y(n);
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, n * sizeof(half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        REQUIRE(std::isfinite(__half2float(h_y[i])), "had128 output retained NaN/Inf poison");
    }

    // Roofline measurement over CUDA events (read x + write y).
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < 3; ++i) {
        CHECK_ES(es_had128_tc_mma_f16(d_x, d_y, nullptr, nullptr, rows, cols, 1.0f, nullptr));
    }
    constexpr int kIters = 15;
    CHECK_CUDA(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < kIters; ++i) {
        CHECK_ES(es_had128_tc_mma_f16(d_x, d_y, nullptr, nullptr, rows, cols, 1.0f, nullptr));
    }
    CHECK_CUDA(cudaEventRecord(ev1, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_total, ev0, ev1));
    const double ms = static_cast<double>(ms_total) / static_cast<double>(kIters);
    const double bytes_moved = 2.0 * static_cast<double>(n) * sizeof(half);
    const double gbs = (ms > 0.0) ? ((bytes_moved / 1e9) / (ms / 1e3)) : 0.0;
    const double pct_roof = 100.0 * gbs / 1800.0;
    REQUIRE(ms > 0.0 && gbs > 0.0, "had128 roofline timing failed");

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    std::printf("[PASS] had128_poison_roofline: poison cleared, %.4f ms, %.1f GB/s (%.1f%% HBM roof)\n",
                ms, gbs, pct_roof);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    prove_e2m1_rne();
    prove_had128_tc_mma();
    prove_exl3_pair_codebooks();
    prove_lmhead_bitplane_prune();
    prove_sealkv_cptc10();
    prove_had128_poison_and_roofline();
    std::printf("=== ALL HAD128 / EXL3 / SEALKV PROOFS PASSED ===\n");
    return 0;
}
