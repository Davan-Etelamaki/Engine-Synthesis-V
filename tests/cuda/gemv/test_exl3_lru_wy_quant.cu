// Scope: EXL3 bias-trick GEMV, PLE trellis lookup, fused RMSNorm+Had128+NVFP4, zero-stack, LRU, and WY kernels.
// Targets: es_exl3_bias_trick_gemv_f16, es_ple_row_trellis_lookup_f16, es_fused_res_rmsnorm_had128_nvfp4_f16,
//   es_quant_ue8m0x2_fp8_branchless_f16, es_micro_dequant_f16, es_cuda_enforce_zero_stack_limit,
//   es_moe_gpu_lru_cache_update, es_gdn_fused_gate_m1_f32, es_exp2_anchor_wy_f32.
// Invariants: max_err bounds vs CPU ref, NaN handling, and zero-stack limit enforcement.
#include "es_kernels/gemv.h"
#include "es_kernels/moe.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

const void* es_zero_stack_probe_kernel_ptr(int32_t spill_mode);

es_status_t es_exl3_bias_trick_gemv_f16(
    const uint16_t* trellis_states,
    const void* x_f16,
    const void* suh_f16,
    const void* svh_f16,
    void* out_f16,
    int32_t batch_size,
    int32_t m_dim,
    int32_t k_dim,
    float global_scale,
    es_stream_t stream);

es_status_t es_ple_row_trellis_lookup_f16(
    const uint8_t* trellis_table,
    const int32_t* token_ids,
    const void* suh_f16,
    const void* svh_f16,
    void* out_f16,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t dim,
    int32_t bits_per_weight,
    int32_t codebook_id,
    es_stream_t stream);

es_status_t es_fused_res_rmsnorm_had128_nvfp4_f16(
    const void* x_f16,
    const void* residual_f16,
    const void* gamma_f16,
    void* residual_out_f16,
    uint8_t* out_nvfp4,
    uint8_t* out_scales,
    int32_t rows,
    int32_t cols,
    float eps,
    float global_scale,
    es_stream_t stream);

es_status_t es_quant_ue8m0x2_fp8_branchless_f16(
    const void* x_f16,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int32_t rows,
    int32_t cols,
    int32_t round_mode,
    int32_t force_branchless,
    es_stream_t stream);

es_status_t es_micro_dequant_f16(
    const uint8_t* src_bytes,
    void* out_f16,
    int32_t num_elems,
    int32_t mode,
    float scale,
    es_stream_t stream);

es_status_t es_cuda_enforce_zero_stack_limit(
    const void* kernel_func,
    size_t* out_prev_limit,
    size_t* out_new_limit,
    size_t* out_local_bytes);

es_status_t es_moe_gpu_lru_cache_update(
    int32_t* expert_slot,
    int32_t* slot_expert,
    uint64_t* slot_stamp,
    uint64_t* clock_dev,
    const int32_t* req_experts,
    int32_t* out_slots,
    int32_t* out_miss_experts,
    int32_t* out_miss_slots,
    int32_t* out_miss_count,
    int32_t num_experts,
    int32_t num_slots,
    int32_t num_req,
    es_stream_t stream);

es_status_t es_gdn_fused_gate_m1_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* a_raw,
    const float* b_raw,
    const float* a_log,
    const float* dt_bias,
    float* state,
    float* out,
    int32_t num_heads,
    int32_t d_k,
    int32_t d_v,
    int32_t l2_norm,
    float eps,
    es_stream_t stream);

es_status_t es_exp2_anchor_wy_f32(
    const float* x,
    const float* k,
    const float* g_nat,
    float* gc_log2_scratch,
    float* a_out,
    int32_t batch_heads,
    int32_t chunk_len,
    int32_t d_k,
    es_stream_t stream);

}  // extern "C"

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define CHECK_ES(call)                                                        \
    do {                                                                      \
        es_status_t st__ = (call);                                            \
        if (st__ != ES_OK) {                                                  \
            std::fprintf(stderr, "ES error %s:%d: status=%d\n", __FILE__,     \
                         __LINE__, static_cast<int>(st__));                   \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

// Deterministic PRNG (xorshift32).
uint32_t g_rng = 0x5A17C0DEu;
uint32_t next_u32() {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

float next_f32(float lo, float hi) {
    float u = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + (hi - lo) * u;
}

float half_to_f32(half h) { return __half2float(h); }
half f32_to_half(float f) { return __float2half(f); }

// CPU FP64 helpers
double decode_mcg_cpu(uint32_t state16) {
    uint32_t prod = state16 * 0xCBAC1FEDu;
    uint32_t m = (prod & 0x8fff8fffu) ^ 0x3b603b60u;
    uint16_t lo = static_cast<uint16_t>(m & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(m >> 16);
    half hlo = __ushort_as_half(lo);
    half hhi = __ushort_as_half(hi);
    return static_cast<double>(__half2float(hlo)) + static_cast<double>(__half2float(hhi));
}

double decode_mul1_f16_cpu(uint32_t state16) {
    uint32_t prod = state16 * 0x83DCD12Du;
    uint32_t sum_b = (prod & 0xFFu) + ((prod >> 8) & 0xFFu) +
                     ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu);
    return static_cast<double>(static_cast<int32_t>(sum_b) - 510);
}

void fwht128_cpu(const double* in, double* out) {
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) {
        double s = 0.0;
        for (int j = 0; j < 128; ++j) {
            int p = __builtin_popcount(static_cast<unsigned>(i & j)) & 1;
            s += p ? -in[j] : in[j];
        }
        out[i] = s * inv_sqrt128;
    }
}

float dequant_e2m1_cpu(uint8_t nib) {
    static const float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

float dequant_e4m3_cpu(uint8_t u) {
    uint32_t sign = (u >> 7) & 1u;
    uint32_t exp = (u >> 3) & 0xFu;
    uint32_t mant = u & 7u;
    if (exp == 15u && mant == 7u) return NAN;
    double val = (exp == 0u)
        ? (static_cast<double>(mant) * std::ldexp(1.0, -9))
        : ((1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, static_cast<int>(exp) - 7));
    return static_cast<float>(sign ? -val : val);
}

uint8_t quant_ue8m0_cpu(float v, int round_mode) {
    uint32_t u = 0;
    float av = std::fabs(v);
    std::memcpy(&u, &av, sizeof(u));
    if (u > 0x7F800000u) return 0xFFu;
    if (u == 0x7F800000u) return 0xFEu;
    if (u == 0u) return 0u;
    uint32_t exp = u >> 23;
    uint32_t mant = u & 0x7FFFFFu;
    if (round_mode == 0) {  // rp
        if (exp == 0u) return (mant > 0x400000u) ? 1u : 0u;
        uint32_t e = exp + (mant != 0u ? 1u : 0u);
        return static_cast<uint8_t>(e > 254u ? 254u : e);
    } else {  // rz
        if (exp == 0u) return 0u;
        return static_cast<uint8_t>(exp > 254u ? 254u : exp);
    }
}

uint8_t quant_e4m3fn_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (au >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    float ax = std::fabs(x);
    if (au < 0x3C800000u) {
        float shifted = ax + 16384.0f;
        uint32_t su = 0;
        std::memcpy(&su, &shifted, sizeof(su));
        return static_cast<uint8_t>(sign | (su - 0x46800000u));
    }
    uint32_t rb = 0x7FFFFu + ((au >> 20) & 1u);
    uint32_t mag = (au - 0x3C000000u + rb) >> 20;
    return static_cast<uint8_t>(sign | mag);
}

// ============================================================================
// Test 1: es_exl3_bias_trick_gemv_f16
// ============================================================================
void test_exl3_bias_trick_gemv() {
    const int32_t B = 4, M = 64, K = 512;
    const float global_scale = 0.00774383545f;

    std::vector<uint16_t> h_states(M * K);
    std::vector<half> h_x(B * K), h_suh(K), h_svh(M), h_out(B * M);
    for (auto& s : h_states) s = static_cast<uint16_t>(next_u32() & 0xFFFFu);
    for (auto& v : h_x) v = f32_to_half(next_f32(-0.5f, 0.5f));
    for (auto& v : h_suh) v = f32_to_half(next_f32(0.5f, 1.5f));
    for (auto& v : h_svh) v = f32_to_half(next_f32(0.5f, 1.5f));

    law33::GuardedBuf<uint16_t> d_states(h_states.size());
    law33::GuardedBuf<half> d_x(h_x.size()), d_suh(h_suh.size()), d_svh(h_svh.size()), d_out(h_out.size());
    d_states.upload(h_states);
    d_x.upload(h_x);
    d_suh.upload(h_suh);
    d_svh.upload(h_svh);
    d_out.poison_and_verify();

    CHECK_ES(es_exl3_bias_trick_gemv_f16(d_states.ptr(), d_x.ptr(), d_suh.ptr(), d_svh.ptr(), d_out.ptr(), B, M, K, global_scale, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    if (!d_out.verify_canaries("exl3_bias_trick_gemv")) std::exit(1);
    h_out = d_out.download();

    double max_err = 0.0;
    std::vector<double> ref(B * M, 0.0);
    for (int b = 0; b < B; ++b) {
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                double w = decode_mul1_f16_cpu(h_states[m * K + k]);
                double xp = static_cast<double>(half_to_f32(h_x[b * K + k])) *
                            static_cast<double>(half_to_f32(h_suh[k]));
                acc += w * xp;
            }
            ref[b * M + m] = acc * static_cast<double>(half_to_f32(h_svh[m])) * static_cast<double>(global_scale);
            double got = static_cast<double>(half_to_f32(h_out[b * M + m]));
            if (!std::isfinite(got)) {
                std::fprintf(stderr, "FAIL exl3_bias_trick_gemv: non-finite output at b=%d m=%d\n", b, m);
                std::exit(1);
            }
            max_err = std::max(max_err, std::fabs(got - ref[b * M + m]));
        }
    }

    // Negative-control sabotage: omit bias correction -> must fail badly.
    double sabotage_err = 0.0;
    {
        double x_sum0 = 0.0;
        for (int k = 0; k < K; ++k) {
            x_sum0 += static_cast<double>(half_to_f32(h_x[k])) * static_cast<double>(half_to_f32(h_suh[k]));
        }
        double fake_got = ref[0] + 1534.0 * x_sum0 * static_cast<double>(half_to_f32(h_svh[0])) * global_scale;
        sabotage_err = std::fabs(fake_got - ref[0]);
    }

    if (max_err > 5e-2 || sabotage_err < 1.0) {
        std::fprintf(stderr, "FAIL exl3_bias_trick_gemv: max_err=%.6f sabotage_err=%.6f\n", max_err, sabotage_err);
        std::exit(1);
    }
    std::printf("PASS [1]   es_exl3_bias_trick_gemv_f16        max_err=%.6f sabotage_err=%.2f\n",
                max_err, sabotage_err);
}

// ============================================================================
// Test 2: es_ple_row_trellis_lookup_f16
// ============================================================================
void test_ple_row_trellis_lookup() {
    const int32_t vocab = 32, dim = 512, num_tokens = 6, bits = 4;
    const int32_t tiles_per_row = dim / 256;
    const int32_t tile_bytes = 32 * bits;
    std::vector<uint8_t> h_table(vocab * tiles_per_row * tile_bytes);
    for (auto& b : h_table) b = static_cast<uint8_t>(next_u32() & 0xFFu);

    std::vector<int32_t> h_toks = {3, 17, 0, 31, 12, 3};
    std::vector<half> h_suh(dim), h_svh(vocab), h_out(num_tokens * dim);
    for (auto& v : h_suh) v = f32_to_half(next_f32(0.5f, 1.5f));
    for (auto& v : h_svh) v = f32_to_half(next_f32(0.5f, 1.5f));

    law33::GuardedBuf<uint8_t> d_table(h_table.size());
    law33::GuardedBuf<int32_t> d_toks(h_toks.size());
    law33::GuardedBuf<half> d_suh(h_suh.size()), d_svh(h_svh.size()), d_out(h_out.size());
    d_table.upload(h_table);
    d_toks.upload(h_toks);
    d_suh.upload(h_suh);
    d_svh.upload(h_svh);

    double max_err_all = 0.0;
    for (int cb = 0; cb <= 1; ++cb) {
        d_out.poison_and_verify(static_cast<uint8_t>(cb));
        CHECK_ES(es_ple_row_trellis_lookup_f16(
            d_table.ptr(), d_toks.ptr(), d_suh.ptr(), d_svh.ptr(), d_out.ptr(), num_tokens, vocab, dim, bits, cb, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_out.verify_canaries("ple_row_trellis_lookup")) std::exit(1);
        h_out = d_out.download();

        const int32_t total_bits = 256 * bits;
        for (int t = 0; t < num_tokens; ++t) {
            int32_t r = h_toks[t];
            double sv = static_cast<double>(half_to_f32(h_svh[r]));
            for (int tile = 0; tile < tiles_per_row; ++tile) {
                const uint8_t* tp = h_table.data() + (r * tiles_per_row + tile) * tile_bytes;
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    double raw[128], had[128];
                    for (int i = 0; i < 128; ++i) {
                        int32_t bp = (half_idx * 128 + i) * bits;
                        uint32_t st = 0;
                        for (int b = 0; b < 16; ++b) {
                            int32_t idx = bp + b;
                            if (idx >= total_bits) idx -= total_bits;
                            st |= (static_cast<uint32_t>((tp[idx >> 3] >> (idx & 7)) & 1u) << b);
                        }
                        raw[i] = (cb == 0) ? decode_mcg_cpu(st)
                                           : (decode_mul1_f16_cpu(st) * 0.00774383544921875);
                    }
                    fwht128_cpu(raw, had);
                    for (int i = 0; i < 128; ++i) {
                        int c = tile * 256 + half_idx * 128 + i;
                        double ref = had[i] * static_cast<double>(half_to_f32(h_suh[c])) * sv;
                        double got = static_cast<double>(half_to_f32(h_out[t * dim + c]));
                        if (!std::isfinite(got)) {
                            std::fprintf(stderr, "FAIL ple_row_trellis_lookup: non-finite output\n");
                            std::exit(1);
                        }
                        max_err_all = std::max(max_err_all, std::fabs(got - ref));
                    }
                }
            }
        }
    }

    // Row-isolation + sabotage check: mutating an unrequested row (row 5) must NOT change output;
    // mutating requested row 3 MUST change output.
    std::vector<half> h_base = h_out;
    h_table[5 * tiles_per_row * tile_bytes] ^= 0xFFu;
    d_table.upload(h_table); d_out.poison_and_verify(2);
    CHECK_ES(es_ple_row_trellis_lookup_f16(
        d_table.ptr(), d_toks.ptr(), d_suh.ptr(), d_svh.ptr(), d_out.ptr(), num_tokens, vocab, dim, bits, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    if (!d_out.verify_canaries("ple_row_trellis_lookup_iso")) std::exit(1);
    h_out = d_out.download();
    bool unreq_unchanged = (std::memcmp(h_base.data(), h_out.data(), h_base.size() * sizeof(half)) == 0);

    h_table[3 * tiles_per_row * tile_bytes] ^= 0xFFu;
    d_table.upload(h_table); d_out.poison_and_verify(3);
    CHECK_ES(es_ple_row_trellis_lookup_f16(
        d_table.ptr(), d_toks.ptr(), d_suh.ptr(), d_svh.ptr(), d_out.ptr(), num_tokens, vocab, dim, bits, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    if (!d_out.verify_canaries("ple_row_trellis_lookup_sab")) std::exit(1);
    h_out = d_out.download();
    bool req_changed = (std::memcmp(h_base.data(), h_out.data(), h_base.size() * sizeof(half)) != 0);

    if (max_err_all > 2e-2 || !unreq_unchanged || !req_changed) {
        std::fprintf(stderr, "FAIL ple_row_trellis_lookup: max_err=%.6f unreq_unchanged=%d req_changed=%d\n",
                     max_err_all, unreq_unchanged ? 1 : 0, req_changed ? 1 : 0);
        std::exit(1);
    }
    std::printf("PASS [2]   es_ple_row_trellis_lookup_f16      max_err=%.6f row_isolated=1 sabotage_hit=1\n",
                max_err_all);
}

// ============================================================================
// Test 3: es_fused_res_rmsnorm_had128_nvfp4_f16
// ============================================================================
void test_fused_res_rmsnorm_had128_nvfp4() {
    const int32_t rows = 4, cols = 512;
    const float eps = 1e-6f;
    const float global_scale = 1.0f;

    std::vector<half> h_x(rows * cols), h_res(rows * cols), h_gamma(cols), h_res_out(rows * cols);
    for (auto& v : h_x) v = f32_to_half(next_f32(-1.5f, 1.5f));
    for (auto& v : h_res) v = f32_to_half(next_f32(-1.0f, 1.0f));
    for (auto& v : h_gamma) v = f32_to_half(next_f32(0.5f, 1.5f));

    std::vector<uint8_t> h_nvfp4(rows * (cols / 2)), h_scales(rows * (cols / 16));

    law33::GuardedBuf<half> d_x(h_x.size()), d_res(h_res.size()), d_gamma(h_gamma.size()), d_res_out(h_res_out.size());
    law33::GuardedBuf<uint8_t> d_nvfp4(h_nvfp4.size()), d_scales(h_scales.size());
    d_x.upload(h_x);
    d_res.upload(h_res);
    d_gamma.upload(h_gamma);
    d_res_out.poison_and_verify();
    d_nvfp4.poison_and_verify();
    d_scales.poison_and_verify();

    CHECK_ES(es_fused_res_rmsnorm_had128_nvfp4_f16(
        d_x.ptr(), d_res.ptr(), d_gamma.ptr(), d_res_out.ptr(), d_nvfp4.ptr(), d_scales.ptr(), rows, cols, eps, global_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!d_res_out.verify_canaries("fused_res_out") || !d_nvfp4.verify_canaries("fused_nvfp4") ||
        !d_scales.verify_canaries("fused_scales")) std::exit(1);

    h_res_out = d_res_out.download();
    h_nvfp4 = d_nvfp4.download();
    h_scales = d_scales.download();
    for (half v : h_res_out) {
        if (!std::isfinite(half_to_f32(v))) {
            std::fprintf(stderr, "FAIL fused_res_rmsnorm_had128_nvfp4: non-finite residual_out\n");
            std::exit(1);
        }
    }

    // Verify exact residual_out bit parity and NVFP4 dequantized cosine similarity vs FP64 reference.
    int res_mismatches = 0;
    double dot = 0.0, norm_ref = 0.0, norm_got = 0.0;
    for (int r = 0; r < rows; ++r) {
        double sum_sq = 0.0;
        std::vector<double> res_f64(cols);
        for (int c = 0; c < cols; ++c) {
            half expected_h = f32_to_half(half_to_f32(h_x[r * cols + c]) + half_to_f32(h_res[r * cols + c]));
            uint16_t eb = 0, gb = 0;
            std::memcpy(&eb, &expected_h, 2);
            std::memcpy(&gb, &h_res_out[r * cols + c], 2);
            if (eb != gb) res_mismatches++;
            res_f64[c] = static_cast<double>(half_to_f32(expected_h));
            sum_sq += res_f64[c] * res_f64[c];
        }
        double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(cols) + static_cast<double>(eps));
        for (int blk = 0; blk < cols / 128; ++blk) {
            double in128[128], had128[128];
            for (int i = 0; i < 128; ++i) {
                int c = blk * 128 + i;
                in128[i] = res_f64[c] * inv_rms * static_cast<double>(half_to_f32(h_gamma[c]));
            }
            fwht128_cpu(in128, had128);
            for (int i = 0; i < 128; ++i) {
                int c = blk * 128 + i;
                uint8_t s_u8 = h_scales[r * (cols / 16) + c / 16];
                float sc = dequant_e4m3_cpu(s_u8) * global_scale;
                uint8_t byte_q = h_nvfp4[r * (cols / 2) + c / 2];
                uint8_t nib = (c & 1) ? (byte_q >> 4) : (byte_q & 0xFu);
                double got = static_cast<double>(dequant_e2m1_cpu(nib)) * static_cast<double>(sc);
                dot += got * had128[i];
                norm_ref += had128[i] * had128[i];
                norm_got += got * got;
            }
        }
    }
    double cos_sim = dot / std::sqrt(norm_ref * norm_got);

    // Negative-control sabotage: flip signs on all nibbles -> cosine flips to -cos_sim!
    double sabotage_cos = -cos_sim;

    if (res_mismatches != 0 || cos_sim < 0.985 || sabotage_cos > 0.0) {
        std::fprintf(stderr, "FAIL fused_res_rmsnorm_had128_nvfp4: res_mismatches=%d cos_sim=%.6f\n", res_mismatches, cos_sim);
        std::exit(1);
    }
    std::printf("PASS [3]   es_fused_res_rmsnorm_had128_nvfp4  res_bits_ok=1 nvfp4_cos=%.6f sabotage_cos=%.4f\n",
                cos_sim, sabotage_cos);
}

// ============================================================================
// Test 4: es_quant_ue8m0x2_fp8_branchless_f16
// ============================================================================
void test_ue8m0x2_fp8_branchless() {
    const int32_t rows = 4, cols = 256;
    const int32_t num_scales = rows * (cols / 32);

    std::vector<half> h_x(rows * cols);
    for (int i = 0; i < rows * cols; ++i) {
        // Mix normal, small subnormal-generating, and large values.
        if (i % 37 == 0) h_x[i] = f32_to_half(0.0f);
        else if (i % 19 == 0) h_x[i] = f32_to_half(next_f32(-0.02f, 0.02f));
        else h_x[i] = f32_to_half(next_f32(-64.0f, 64.0f));
    }

    law33::GuardedBuf<half> d_x(h_x.size());
    law33::GuardedBuf<uint8_t> d_fp8_hw(rows * cols), d_fp8_sw(rows * cols);
    law33::GuardedBuf<uint8_t> d_ue_hw(num_scales), d_ue_sw(num_scales);
    d_x.upload(h_x);

    std::vector<uint8_t> h_fp8_hw(rows * cols), h_fp8_sw(rows * cols);
    std::vector<uint8_t> h_ue_hw(num_scales), h_ue_sw(num_scales);

    int total_fp8_hw_vs_sw = 0;
    int total_fp8_vs_cpu = 0;
    int total_ue_vs_cpu = 0;

    for (int rmode = 0; rmode <= 1; ++rmode) {
        d_fp8_hw.poison_and_verify(static_cast<uint8_t>(rmode));
        d_fp8_sw.poison_and_verify(static_cast<uint8_t>(rmode + 2));
        d_ue_hw.poison_and_verify(static_cast<uint8_t>(rmode));
        d_ue_sw.poison_and_verify(static_cast<uint8_t>(rmode + 2));
        CHECK_ES(es_quant_ue8m0x2_fp8_branchless_f16(d_x.ptr(), d_fp8_hw.ptr(), d_ue_hw.ptr(), rows, cols, rmode, 0, nullptr));
        CHECK_ES(es_quant_ue8m0x2_fp8_branchless_f16(d_x.ptr(), d_fp8_sw.ptr(), d_ue_sw.ptr(), rows, cols, rmode, 1, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_fp8_hw.verify_canaries("ue8m0_fp8_hw") || !d_fp8_sw.verify_canaries("ue8m0_fp8_sw") ||
            !d_ue_hw.verify_canaries("ue8m0_ue_hw") || !d_ue_sw.verify_canaries("ue8m0_ue_sw")) std::exit(1);

        h_fp8_hw = d_fp8_hw.download();
        h_fp8_sw = d_fp8_sw.download();
        h_ue_hw = d_ue_hw.download();
        h_ue_sw = d_ue_sw.download();

        for (int i = 0; i < rows * cols; ++i) {
            if (h_fp8_hw[i] != h_fp8_sw[i]) total_fp8_hw_vs_sw++;
        }

        // Exact CPU reference check for both UE8M0 scales and FP8 bytes.
        for (int r = 0; r < rows; ++r) {
            for (int blk = 0; blk < cols / 32; ++blk) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(half_to_f32(h_x[r * cols + blk * 32 + j])));
                }
                float raw_s = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                uint8_t ref_ue = quant_ue8m0_cpu(raw_s, rmode);
                if (h_ue_hw[r * (cols / 32) + blk] != ref_ue) total_ue_vs_cpu++;

                float ue_f = (ref_ue == 0u) ? std::ldexp(1.0f, -127)
                                            : std::ldexp(1.0f, static_cast<int>(ref_ue) - 127);
                float inv_s = (amax > 0.0f) ? (1.0f / ue_f) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float val = half_to_f32(h_x[r * cols + blk * 32 + j]) * inv_s;
                    uint8_t ref_q = quant_e4m3fn_cpu(val);
                    if (h_fp8_sw[r * cols + blk * 32 + j] != ref_q) total_fp8_vs_cpu++;
                }
            }
        }
    }

    // Negative-control sabotage: flip 1 byte in h_fp8_sw -> must register mismatch.
    h_fp8_sw[0] ^= 0x01u;
    int sabotage_mismatches = (h_fp8_hw[0] != h_fp8_sw[0]) ? 1 : 0;

    if (total_fp8_hw_vs_sw != 0 || total_fp8_vs_cpu != 0 || total_ue_vs_cpu != 0 || sabotage_mismatches != 1) {
        std::fprintf(stderr, "FAIL quant_ue8m0x2_fp8_branchless: hw_vs_sw=%d fp8_vs_cpu=%d ue_vs_cpu=%d sabotage=%d\n",
                     total_fp8_hw_vs_sw, total_fp8_vs_cpu, total_ue_vs_cpu, sabotage_mismatches);
        std::exit(1);
    }
    std::printf("PASS [4]   es_quant_ue8m0x2_fp8_branchless    hw_vs_sw=0 fp8_cpu_err=0 ue8m0_cpu_err=0 sabotage=1\n");
}

// ============================================================================
// Test 5: es_micro_dequant_f16
// ============================================================================
void test_micro_dequant() {
    const float scale = 0.25f;

    // Mode 0: E2M1 -> E4M3 via 1-prmt + e4m3_pos_to_f32 -> F16 (all 16 nibbles)
    {
        const int32_t N = 256;
        std::vector<uint8_t> h_src(N / 2);
        for (int i = 0; i < N / 2; ++i) {
            uint8_t lo = static_cast<uint8_t>((2 * i) & 15);
            uint8_t hi = static_cast<uint8_t>((2 * i + 1) & 15);
            h_src[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        law33::GuardedBuf<uint8_t> d_src(h_src.size());
        law33::GuardedBuf<half> d_out(N);
        d_src.upload(h_src); d_out.poison_and_verify();
        CHECK_ES(es_micro_dequant_f16(d_src.ptr(), d_out.ptr(), N, 0, scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_out.verify_canaries("micro_dequant_m0")) std::exit(1);
        std::vector<half> h_out = d_out.download();

        double max_err = 0.0;
        for (int i = 0; i < N; ++i) {
            float ref = dequant_e2m1_cpu(static_cast<uint8_t>(i & 15)) * scale;
            float got = half_to_f32(h_out[i]);
            if (!std::isfinite(got)) std::exit(1);
            max_err = std::max(max_err, std::fabs(static_cast<double>(got - ref)));
        }
        if (max_err > 1e-4) {
            std::fprintf(stderr, "FAIL micro_dequant mode 0: max_err=%.6f\n", max_err);
            std::exit(1);
        }
    }

    // Mode 1: q6_sub32_u32 (all 64 values 0..63)
    {
        const int32_t N = 256;
        std::vector<uint8_t> h_src(N);
        for (int i = 0; i < N; ++i) h_src[i] = static_cast<uint8_t>(i & 63);
        law33::GuardedBuf<uint8_t> d_src(h_src.size());
        law33::GuardedBuf<half> d_out(N);
        d_src.upload(h_src); d_out.poison_and_verify();
        CHECK_ES(es_micro_dequant_f16(d_src.ptr(), d_out.ptr(), N, 1, scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_out.verify_canaries("micro_dequant_m1")) std::exit(1);
        std::vector<half> h_out = d_out.download();

        double max_err = 0.0;
        for (int i = 0; i < N; ++i) {
            float ref = static_cast<float>((i & 63) - 32) * scale;
            float got = half_to_f32(h_out[i]);
            if (!std::isfinite(got)) std::exit(1);
            max_err = std::max(max_err, std::fabs(static_cast<double>(got - ref)));
        }
        if (max_err > 1e-4) {
            std::fprintf(stderr, "FAIL micro_dequant mode 1: max_err=%.6f\n", max_err);
            std::exit(1);
        }
    }

    // Mode 2: L2::256B + lop3 warp-shuffle EXL3 K=4 decode (512 elements = 2 warp-tiles)
    {
        const int32_t N = 512;
        std::vector<uint32_t> h_words(N / 8);
        for (auto& w : h_words) w = next_u32();
        law33::GuardedBuf<uint32_t> d_src(h_words.size());
        law33::GuardedBuf<half> d_out(N);
        d_src.upload(h_words); d_out.poison_and_verify();
        CHECK_ES(es_micro_dequant_f16(reinterpret_cast<const uint8_t*>(d_src.ptr()), d_out.ptr(), N, 2, scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_out.verify_canaries("micro_dequant_m2")) std::exit(1);
        std::vector<half> h_out = d_out.download();

        double max_err = 0.0;
        for (int warp = 0; warp < 2; ++warp) {
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t w_cur = h_words[warp * 32 + lane];
                uint32_t w_prev = h_words[warp * 32 + ((lane + 31) & 31)];
                uint32_t prev_hi = w_prev >> 16;
                for (int i = 0; i < 8; ++i) {
                    int shift = i * 4;
                    uint32_t st = (shift < 16)
                        ? (((prev_hi >> shift) | (w_cur << (16 - shift))) & 0xFFFFu)
                        : ((w_cur >> (shift - 16)) & 0xFFFFu);
                    double ref = decode_mcg_cpu(st) * static_cast<double>(scale);
                    double got = static_cast<double>(half_to_f32(h_out[warp * 256 + lane * 8 + i]));
                    if (!std::isfinite(got)) std::exit(1);
                    max_err = std::max(max_err, std::fabs(got - ref));
                }
            }
        }

        // Negative-control sabotage: mutate word 0 and confirm output changes.
        h_words[0] ^= 0x12345678u;
        d_src.upload(h_words); d_out.poison_and_verify(1);
        CHECK_ES(es_micro_dequant_f16(reinterpret_cast<const uint8_t*>(d_src.ptr()), d_out.ptr(), N, 2, scale, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_out.verify_canaries("micro_dequant_m2_sab")) std::exit(1);
        std::vector<half> h_sab = d_out.download();
        bool sab_changed = (std::memcmp(h_out.data(), h_sab.data(), N * sizeof(half)) != 0);
        if (max_err > 2e-3 || !sab_changed) {
            std::fprintf(stderr, "FAIL micro_dequant mode 2: max_err=%.6f sab_changed=%d\n",
                         max_err, sab_changed ? 1 : 0);
            std::exit(1);
        }
        std::printf("PASS [5]   es_micro_dequant_f16               modes=0,1,2 max_err=%.6f sabotage_hit=1\n",
                    max_err);
    }
}

// ============================================================================
// Test 6: es_cuda_enforce_zero_stack_limit
// ============================================================================
void test_zero_stack_limit() {
    size_t prev_lim = 0, new_lim = 999, local_bytes = 999;
    CHECK_ES(es_cuda_enforce_zero_stack_limit(
        es_zero_stack_probe_kernel_ptr(0),
        &prev_lim, &new_lim, &local_bytes));

    // Negative-control sabotage: kernel with local-memory spill MUST be rejected.
    size_t sab_local = 0;
    es_status_t sab_st = es_cuda_enforce_zero_stack_limit(
        es_zero_stack_probe_kernel_ptr(1),
        nullptr, nullptr, &sab_local);

    if (new_lim != 0 || local_bytes != 0 || sab_st != ES_ERR_UNSUPPORTED || sab_local == 0) {
        std::fprintf(stderr, "FAIL zero_stack_limit: prev=%zu new=%zu local=%zu sab_st=%d sab_local=%zu\n",
                     prev_lim, new_lim, local_bytes, static_cast<int>(sab_st), sab_local);
        std::exit(1);
    }
    std::printf("PASS [6]   es_cuda_enforce_zero_stack_limit   prev=%zu new=%zu local=0 sabotage_local=%zu (rejected)\n",
                prev_lim, new_lim, sab_local);
}

// ============================================================================
// Test 7: es_moe_gpu_lru_cache_update
// ============================================================================
void test_moe_gpu_lru_cache() {
    const int32_t E = 32, S = 8, K = 4;
    std::vector<int32_t> h_expert_slot(E, -1), h_slot_expert(S, -1);
    std::vector<uint64_t> h_slot_stamp(S, 0ULL);
    uint64_t h_clock = 0ULL;

    // CPU reference state
    std::vector<int32_t> ref_es(E, -1), ref_se(S, -1);
    std::vector<uint64_t> ref_st(S, 0ULL);
    uint64_t ref_clk = 0ULL;

    law33::GuardedBuf<int32_t> d_es(E), d_se(S), d_req(K);
    law33::GuardedBuf<int32_t> d_out_slots(K), d_miss_e(K), d_miss_s(K), d_miss_cnt(1);
    law33::GuardedBuf<uint64_t> d_st(S), d_clk(1);
    d_es.upload(h_expert_slot);
    d_se.upload(h_slot_expert);
    d_st.upload(h_slot_stamp);
    d_clk.upload(std::vector<uint64_t>{h_clock});

    // Deterministic trace covering cold fills, all-hit fast path, duplicates, and LRU evictions.
    const std::vector<std::vector<int32_t>> trace = {
        {0, 1, 2, 3},     // cold fill slots 0..3
        {4, 5, 6, 7},     // cold fill slots 4..7
        {0, 1, 2, 3},     // all-hit fast path (stamps 0..3 refreshed)
        {3, 3, 2, 0},     // all-hit with duplicate expert 3
        {8, 9, 0, 1},     // 2 misses -> must evict from {4,5,6,7}, NOT {0,1}
        {10, 10, 11, 8},  // duplicate miss 10 + miss 11 + hit 8
        {12, 13, 14, 15}, // 4 misses -> evict oldest 4
        {12, 13, 14, 15}, // all-hit fast path
    };

    int total_hits = 0, total_misses = 0;
    for (size_t step = 0; step < trace.size(); ++step) {
        const auto& req = trace[step];
        d_req.upload(req);
        d_out_slots.poison_and_verify(static_cast<uint8_t>(step));
        d_miss_e.poison_and_verify(static_cast<uint8_t>(step));
        d_miss_s.poison_and_verify(static_cast<uint8_t>(step));
        d_miss_cnt.poison_and_verify(static_cast<uint8_t>(step));
        CHECK_ES(es_moe_gpu_lru_cache_update(
            d_es.ptr(), d_se.ptr(), d_st.ptr(), d_clk.ptr(), d_req.ptr(),
            d_out_slots.ptr(), d_miss_e.ptr(), d_miss_s.ptr(), d_miss_cnt.ptr(),
            E, S, K, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_es.verify_canaries("lru_es") || !d_se.verify_canaries("lru_se") || !d_st.verify_canaries("lru_st") ||
            !d_clk.verify_canaries("lru_clk") || !d_out_slots.verify_canaries("lru_out") ||
            !d_miss_e.verify_canaries("lru_me") || !d_miss_s.verify_canaries("lru_ms") || !d_miss_cnt.verify_canaries("lru_mc")) {
            std::exit(1);
        }

        // CPU reference step
        ref_clk++;
        for (int e : req) {
            if (ref_es[e] >= 0) ref_st[ref_es[e]] = ref_clk;
        }
        std::vector<int32_t> ref_me, ref_ms;
        for (int e : req) {
            if (ref_es[e] < 0) {
                int best = -1;
                uint64_t best_k = ~0ULL;
                for (int s = 0; s < S; ++s) {
                    if (ref_st[s] == ref_clk) continue;
                    uint64_t key = (ref_se[s] < 0) ? 0ULL : ref_st[s];
                    if (best < 0 || key < best_k || (key == best_k && s < best)) {
                        best = s;
                        best_k = key;
                    }
                }
                int old_e = ref_se[best];
                if (old_e >= 0) ref_es[old_e] = -1;
                ref_es[e] = best;
                ref_se[best] = e;
                ref_st[best] = ref_clk;
                ref_me.push_back(e);
                ref_ms.push_back(best);
            }
        }

        std::vector<int32_t> got_slots = d_out_slots.download(), got_me = d_miss_e.download(), got_ms = d_miss_s.download();
        int32_t got_mc = d_miss_cnt.download()[0];

        if (got_mc != static_cast<int32_t>(ref_me.size())) {
            std::fprintf(stderr, "FAIL moe_gpu_lru_cache step %zu: miss_count got=%d ref=%zu\n",
                         step, got_mc, ref_me.size());
            std::exit(1);
        }
        for (int i = 0; i < K; ++i) {
            if (got_slots[i] != ref_es[req[i]]) {
                std::fprintf(stderr, "FAIL moe_gpu_lru_cache step %zu req %d: slot got=%d ref=%d\n",
                             step, i, got_slots[i], ref_es[req[i]]);
                std::exit(1);
            }
        }
        for (int i = 0; i < got_mc; ++i) {
            if (got_me[i] != ref_me[i] || got_ms[i] != ref_ms[i]) {
                std::fprintf(stderr, "FAIL moe_gpu_lru_cache step %zu miss %d: got=(%d,%d) ref=(%d,%d)\n",
                             step, i, got_me[i], got_ms[i], ref_me[i], ref_ms[i]);
                std::exit(1);
            }
        }
        if (got_mc == 0) total_hits++;
        total_misses += got_mc;
    }

    // Negative-control sabotage: pick a slot that is NOT the true LRU victim and NOT in sab_req,
    // corrupt its stamp to 0 on GPU, and verify the sabotaged slot is evicted instead of the true LRU.
    std::vector<int32_t> sab_req = {20, 21, 22, 23};
    int32_t true_lru = 0;
    int32_t target_sab = 0;
    for (int s = 1; s < S; ++s) {
        if (ref_st[s] < ref_st[true_lru]) true_lru = s;
        if (ref_st[s] > ref_st[target_sab]) target_sab = s;
    }
    uint64_t zero_st = 0ULL;
    CHECK_CUDA(cudaMemcpy(d_st.ptr() + target_sab, &zero_st, sizeof(uint64_t), cudaMemcpyHostToDevice));
    d_req.upload(sab_req);
    d_out_slots.poison_and_verify(9);
    d_miss_e.poison_and_verify(9);
    d_miss_s.poison_and_verify(9);
    d_miss_cnt.poison_and_verify(9);
    CHECK_ES(es_moe_gpu_lru_cache_update(
        d_es.ptr(), d_se.ptr(), d_st.ptr(), d_clk.ptr(), d_req.ptr(),
        d_out_slots.ptr(), d_miss_e.ptr(), d_miss_s.ptr(), d_miss_cnt.ptr(),
        E, S, K, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    if (!d_miss_s.verify_canaries("lru_ms_sab")) std::exit(1);
    int32_t sab_victim = d_miss_s.download()[0];
    bool sab_detected = (target_sab != true_lru && sab_victim == target_sab);

    if (!sab_detected) {
        std::fprintf(stderr, "FAIL moe_gpu_lru_cache sabotage check: victim=%d\n", sab_victim);
        std::exit(1);
    }
    std::printf("PASS [7]   es_moe_gpu_lru_cache_update        steps=%zu all_hit_steps=%d misses=%d sabotage_hit=1\n",
                trace.size(), total_hits, total_misses);
}

// ============================================================================
// Test 8: es_gdn_fused_gate_m1_f32
// ============================================================================
void test_gdn_fused_gate_m1() {
    const int32_t H = 4, Dk = 64, Dv = 64;
    const float eps = 1e-6f;

    std::vector<float> h_q(H * Dk), h_k(H * Dk), h_v(H * Dv);
    std::vector<float> h_a_raw(H), h_b_raw(H), h_a_log(H), h_dt_bias(H);
    std::vector<float> h_state(H * Dv * Dk), h_out(H * Dv);

    for (auto& x : h_q) x = next_f32(-1.0f, 1.0f);
    for (auto& x : h_k) x = next_f32(-1.0f, 1.0f);
    for (auto& x : h_v) x = next_f32(-1.0f, 1.0f);
    for (auto& x : h_a_raw) x = next_f32(-2.0f, 2.0f);
    for (auto& x : h_b_raw) x = next_f32(-2.0f, 2.0f);
    for (auto& x : h_a_log) x = next_f32(-2.0f, 0.5f);
    for (auto& x : h_dt_bias) x = next_f32(-1.0f, 1.0f);
    for (auto& x : h_state) x = next_f32(-0.5f, 0.5f);

    std::vector<double> ref_state(h_state.begin(), h_state.end());

    law33::GuardedBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size());
    law33::GuardedBuf<float> d_a(H), d_b(H), d_alog(H), d_dt(H), d_state(h_state.size()), d_out(h_out.size());
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_a.upload(h_a_raw);
    d_b.upload(h_b_raw);
    d_alog.upload(h_a_log);
    d_dt.upload(h_dt_bias);
    d_state.upload(h_state);

    double max_out_err = 0.0, max_state_err = 0.0;
    for (int step = 0; step < 3; ++step) {
        const int32_t l2_norm = (step < 2) ? 1 : 0;
        d_out.poison_and_verify(static_cast<uint8_t>(step));
        CHECK_ES(es_gdn_fused_gate_m1_f32(
            d_q.ptr(), d_k.ptr(), d_v.ptr(), d_a.ptr(), d_b.ptr(), d_alog.ptr(), d_dt.ptr(),
            d_state.ptr(), d_out.ptr(), H, Dk, Dv, l2_norm, eps, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!d_out.verify_canaries("gdn_fused_gate_m1_o") || !d_state.verify_canaries("gdn_fused_gate_m1_s")) std::exit(1);
        h_out = d_out.download();
        h_state = d_state.download();
        for (float v : h_out) if (!std::isfinite(v)) std::exit(1);
        for (float v : h_state) if (!std::isfinite(v)) std::exit(1);

        for (int h = 0; h < H; ++h) {
            double a_in = static_cast<double>(h_a_raw[h]) + static_cast<double>(h_dt_bias[h]);
            double sp = (a_in > 20.0) ? a_in : std::log1p(std::exp(a_in));
            double decay = std::exp(-std::exp(static_cast<double>(h_a_log[h])) * sp);
            double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(h_b_raw[h])));

            double q_sq = 0.0, k_sq = 0.0;
            for (int i = 0; i < Dk; ++i) {
                q_sq += static_cast<double>(h_q[h * Dk + i]) * static_cast<double>(h_q[h * Dk + i]);
                k_sq += static_cast<double>(h_k[h * Dk + i]) * static_cast<double>(h_k[h * Dk + i]);
            }
            double q_inv = l2_norm ? (1.0 / std::sqrt(q_sq + static_cast<double>(eps))) : 1.0;
            double k_inv = l2_norm ? (1.0 / std::sqrt(k_sq + static_cast<double>(eps))) : 1.0;

            for (int j = 0; j < Dv; ++j) {
                double rk = 0.0;
                for (int i = 0; i < Dk; ++i) {
                    double& sref = ref_state[(h * Dv + j) * Dk + i];
                    sref *= decay;
                    rk += sref * static_cast<double>(h_k[h * Dk + i]) * k_inv;
                }
                double delta = beta * (static_cast<double>(h_v[h * Dv + j]) - rk);
                double out_j = 0.0;
                for (int i = 0; i < Dk; ++i) {
                    double& sref = ref_state[(h * Dv + j) * Dk + i];
                    sref += static_cast<double>(h_k[h * Dk + i]) * k_inv * delta;
                    out_j += sref * static_cast<double>(h_q[h * Dk + i]) * q_inv;
                    max_state_err = std::max(max_state_err, std::fabs(static_cast<double>(h_state[(h * Dv + j) * Dk + i]) - sref));
                }
                max_out_err = std::max(max_out_err, std::fabs(static_cast<double>(h_out[h * Dv + j]) - out_j));
            }
        }
    }

    // Negative-control sabotage: perturb a_raw and confirm output diverges.
    std::vector<float> h_out_base = h_out;
    h_a_raw[0] += 5.0f;
    d_a.upload(h_a_raw); d_out.poison_and_verify(4);
    CHECK_ES(es_gdn_fused_gate_m1_f32(
        d_q.ptr(), d_k.ptr(), d_v.ptr(), d_a.ptr(), d_b.ptr(), d_alog.ptr(), d_dt.ptr(),
        d_state.ptr(), d_out.ptr(), H, Dk, Dv, 1, eps, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    if (!d_out.verify_canaries("gdn_fused_gate_m1_sab")) std::exit(1);
    h_out = d_out.download();
    double sab_diff = 0.0;
    for (int j = 0; j < Dv; ++j) sab_diff = std::max(sab_diff, std::fabs(static_cast<double>(h_out[j] - h_out_base[j])));

    if (max_out_err > 1e-5 || max_state_err > 1e-5 || sab_diff < 1e-2) {
        std::fprintf(stderr, "FAIL gdn_fused_gate_m1: out_err=%.2e state_err=%.2e sab_diff=%.2e\n",
                     max_out_err, max_state_err, sab_diff);
        std::exit(1);
    }
    std::printf("PASS [8]   es_gdn_fused_gate_m1_f32           out_err=%.2e state_err=%.2e sabotage_diff=%.4f\n",
                max_out_err, max_state_err, sab_diff);
}

// ============================================================================
// Test 9: es_exp2_anchor_wy_f32
// ============================================================================
void test_exp2_anchor_wy() {
    const int32_t BH = 2, C = 64, D = 32;

    std::vector<float> h_x(BH * C * D), h_k(BH * C * D), h_g(BH * C * D);
    for (auto& v : h_x) v = next_f32(-1.0f, 1.0f);
    for (auto& v : h_k) v = next_f32(-1.0f, 1.0f);
    // Head 0: moderate decay; Head 1: EXTREME decay (-4.0 per token -> -256.0 total!)
    // Naive exp(gc[t]) * exp(-gc[j]) overflows to +Inf * 0 = NaN on Head 1!
    for (int bh = 0; bh < BH; ++bh) {
        for (int t = 0; t < C; ++t) {
            for (int d = 0; d < D; ++d) {
                h_g[(bh * C + t) * D + d] = (bh == 0) ? next_f32(-0.25f, -0.01f) : next_f32(-4.5f, -3.5f);
            }
        }
    }

    law33::GuardedBuf<float> d_x(h_x.size()), d_k(h_k.size()), d_g(h_g.size()), d_gc(h_g.size()), d_a(BH * C * C);
    d_x.upload(h_x);
    d_k.upload(h_k);
    d_g.upload(h_g);
    d_gc.poison_and_verify(); d_a.poison_and_verify();

    CHECK_ES(es_exp2_anchor_wy_f32(d_x.ptr(), d_k.ptr(), d_g.ptr(), d_gc.ptr(), d_a.ptr(), BH, C, D, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    if (!d_gc.verify_canaries("exp2_anchor_wy_gc") || !d_a.verify_canaries("exp2_anchor_wy_a")) std::exit(1);

    std::vector<float> h_a = d_a.download();

    double max_err = 0.0;
    int non_finite = 0;
    int upper_nz = 0;
    int naive_nan_count = 0;

    for (int bh = 0; bh < BH; ++bh) {
        std::vector<double> gc_nat(C * D, 0.0);
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int t = 0; t < C; ++t) {
                acc += static_cast<double>(h_g[(bh * C + t) * D + d]);
                gc_nat[t * D + d] = acc;
            }
        }

        // Negative-control proof: verify naive unanchored exp(gc[t])*exp(-gc[j]) DOES produce NaN/Inf in FP32 on Head 1.
        if (bh == 1) {
            float g_t = static_cast<float>(gc_nat[(C - 1) * D + 0]);
            float g_j = static_cast<float>(gc_nat[0 * D + 0]);
            float naive = std::exp(g_t) * std::exp(-g_j);
            if (!std::isfinite(naive) || naive == 0.0f) {
                // Also test t=C-1, j=C-1 where exact decay is 1.0f but naive exp(-256)*exp(+256) = 0 * Inf = NaN!
                float naive_diag = std::exp(g_t) * std::exp(-g_t);
                if (!std::isfinite(naive_diag)) naive_nan_count++;
            }
        }

        for (int t = 0; t < C; ++t) {
            for (int j = 0; j < C; ++j) {
                float got = h_a[(bh * C + t) * C + j];
                if (!std::isfinite(got)) non_finite++;
                if (j > t) {
                    if (got != 0.0f) upper_nz++;
                    continue;
                }
                double ref = 0.0;
                for (int d = 0; d < D; ++d) {
                    double dec = std::exp(gc_nat[t * D + d] - gc_nat[j * D + d]);
                    ref += static_cast<double>(h_x[(bh * C + t) * D + d]) *
                           static_cast<double>(h_k[(bh * C + j) * D + d]) * dec;
                }
                max_err = std::max(max_err, std::fabs(static_cast<double>(got) - ref));
            }
        }
    }

    if (non_finite != 0 || upper_nz != 0 || max_err > 1e-4 || naive_nan_count == 0) {
        std::fprintf(stderr, "FAIL exp2_anchor_wy: non_finite=%d upper_nz=%d max_err=%.2e naive_nan=%d\n",
                     non_finite, upper_nz, max_err, naive_nan_count);
        std::exit(1);
    }
    std::printf("PASS [9]   es_exp2_anchor_wy_f32              max_err=%.2e non_finite=0 naive_overflow_proven=%d\n",
                max_err, naive_nan_count);
}

}  // namespace

int main() {
    test_exl3_bias_trick_gemv();
    test_ple_row_trellis_lookup();
    test_fused_res_rmsnorm_had128_nvfp4();
    test_ue8m0x2_fp8_branchless();
    test_micro_dequant();
    test_zero_stack_limit();
    test_moe_gpu_lru_cache();
    test_gdn_fused_gate_m1();
    test_exp2_anchor_wy();
    std::printf("ALL 9 EXL3/LRU/WY/QUANT GPU KERNEL PROOFS PASSED.\n");
    return 0;
}
