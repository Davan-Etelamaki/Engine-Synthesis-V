// Scope: Binary XOR4 factored GEMV, Kronecker MoE/LSTM, Householder QR Lloyd-Max, and thin-M dual attention.
// Targets: es_binary_xor4_factored_gemv_f16, es_moe_swiglu_kronecker_had_nvfp4_f16,
//   es_gdn_single_pass_kq_step_f32, es_householder_qr_beta_lloydmax_f32, es_kronecker_lstm_chunk_f32,
//   es_thin_m_apage_dual_attn_f16.
// Invariants: max_abs and rel_l2 vs FP32 reference with NaN safety checks.
#include "test_common.cuh"
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {

es_status_t es_binary_xor4_factored_gemv_f16(
    const void* x_f16,
    const void* s_g_f16,
    const uint32_t* u_bits,
    const void* s_l_f16,
    const uint32_t* v_bits,
    const void* s_h_f16,
    void* z_scratch_f16,
    void* y_f16,
    int32_t M,
    int32_t K,
    int32_t R,
    int32_t N,
    es_stream_t stream);

es_status_t es_moe_swiglu_kronecker_had_nvfp4_f16(
    const void* gate_f16,
    const void* up_f16,
    const int32_t* token_idx,
    const float* router_w,
    const int8_t* rad_signs,
    uint8_t* out_q,
    uint8_t* out_scales,
    int32_t T,
    int32_t Q,
    int32_t N,
    es_stream_t stream);

es_status_t es_gdn_single_pass_kq_step_f32(
    float* state,
    float* ring_snapshots,
    const float* k_in,
    const float* q_in,
    const float* v_in,
    const float* gamma_in,
    const float* beta_in,
    float* o_out,
    int32_t BH,
    int32_t Dk,
    int32_t Dv,
    int32_t ring_slot,
    int32_t ring_cap,
    es_stream_t stream);

es_status_t es_householder_qr_beta_lloydmax_f32(
    const float* in_a,
    float* out_q,
    float* work_r,
    int32_t qr_dim,
    float* out_centroids,
    int32_t num_levels,
    int32_t lloyd_iters,
    const float* k_in,
    const float* v_in,
    int8_t* k_q,
    uint16_t* k_scale_f16,
    uint8_t* v_q,
    uint16_t* v_scale_f16,
    int32_t* contract_err_count,
    int32_t kv_rows,
    int32_t kv_dim,
    es_stream_t stream);

es_status_t es_kronecker_lstm_chunk_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* g_in,
    const float* beta_in,
    const float* c_in,
    float* state,
    float* o_out,
    int32_t BH,
    int32_t T,
    int32_t K,
    int32_t V,
    int32_t chunk_size,
    int32_t allow_neg_eig,
    float beta_max,
    es_stream_t stream);

es_status_t es_thin_m_apage_dual_attn_f16(
    const void* thin_a_f16,
    const void* thin_b_f16,
    void* thin_c_f16,
    int32_t thin_M,
    int32_t thin_N,
    int32_t thin_K,
    const void* q_f16,
    void* k_cache_f16,
    void* v_cache_f16,
    const void* k_new_f16,
    const void* v_new_f16,
    const float* cos_pos,
    const float* sin_pos,
    float* split_partial_o,
    float* split_partial_m,
    float* split_partial_l,
    void* o_out_f16,
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t head_dim,
    int32_t sm_count,
    int32_t max_splits,
    int32_t* out_selected_mode,
    int32_t* out_selected_splits,
    void* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t watchdog_limit,
    uint32_t* watchdog_faults,
    int32_t trigger_watchdog_test,
    es_stream_t stream);

} // extern "C"

namespace {

struct TraceEventHost {
    uint32_t cta_id;
    uint32_t role_id;
    uint32_t event_tag;
    uint32_t extra;
    uint64_t timestamp_ns;
};

#define TEST_ASSERT(cond, msg)                                                \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);\
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// ============================================================================
// Test 1: 4-Way Sign-Bit XOR Binary-Factored GEMV
// ============================================================================
static float decode_interleaved_sign(const uint32_t* words, int32_t col) {
    const int32_t wi = col >> 5;
    const int32_t bit_in_word = col & 31;
    const int32_t bit_pos = ((bit_in_word & 1) == 0) ? (bit_in_word >> 1) : (16 + (bit_in_word >> 1));
    return ((words[wi] >> bit_pos) & 1u) ? -1.0f : 1.0f;
}

static void test_binary_xor4_factored_gemv() {
    Xorshift32 rng(0x1001u);
    const int32_t M = 4, K = 128, R = 64, N = 96;
    std::vector<half> h_x(static_cast<size_t>(M * K));
    std::vector<half> h_sg(static_cast<size_t>(K));
    std::vector<half> h_sl(static_cast<size_t>(R));
    std::vector<half> h_sh(static_cast<size_t>(N));
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_sg, rng, 0.2f, 0.8f);
    fill_rand_f16(h_sl, rng, 0.05f, 0.2f);
    fill_rand_f16(h_sh, rng, 0.05f, 0.2f);

    std::vector<uint32_t> h_u(static_cast<size_t>(R * (K / 32)));
    std::vector<uint32_t> h_v(static_cast<size_t>(N * (R / 32)));
    for (uint32_t& w : h_u) w = rng.next_u32();
    for (uint32_t& w : h_v) w = rng.next_u32();

    // Exact FP64 CPU reference (with FP16 intermediate z rounding matching 2-stage pipeline)
    std::vector<float> ref_y(static_cast<size_t>(M * N), 0.0f);
    for (int32_t m = 0; m < M; ++m) {
        std::vector<half> z_row(static_cast<size_t>(R));
        for (int32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; ++k) {
                const half xs = __hmul(h_x[static_cast<size_t>(m * K + k)], h_sg[static_cast<size_t>(k)]);
                const double sgn = static_cast<double>(decode_interleaved_sign(&h_u[static_cast<size_t>(r * (K / 32))], k));
                acc += static_cast<double>(f16_to_f32(xs)) * sgn;
            }
            z_row[static_cast<size_t>(r)] = f32_to_f16(static_cast<float>(acc * static_cast<double>(f16_to_f32(h_sl[static_cast<size_t>(r)]))));
        }
        for (int32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int32_t r = 0; r < R; ++r) {
                const double sgn = static_cast<double>(decode_interleaved_sign(&h_v[static_cast<size_t>(n * (R / 32))], r));
                acc += static_cast<double>(f16_to_f32(z_row[static_cast<size_t>(r)])) * sgn;
            }
            ref_y[static_cast<size_t>(m * N + n)] =
                static_cast<float>(acc * static_cast<double>(f16_to_f32(h_sh[static_cast<size_t>(n)])));
        }
    }

    half *d_x = nullptr, *d_sg = nullptr, *d_sl = nullptr, *d_sh = nullptr, *d_z = nullptr, *d_y = nullptr;
    uint32_t *d_u = nullptr, *d_v = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sg, h_sg.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sl, h_sl.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sh, h_sh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_z, static_cast<size_t>(M * R) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M * N) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl, h_sl.data(), h_sl.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_binary_xor4_factored_gemv_f16(d_x, d_sg, d_u, d_sl, d_v, d_sh, d_z, d_y, M, K, R, N, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_y(static_cast<size_t>(M * N));
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    const ErrStats err = compute_err_f16(h_y.data(), ref_y.data(), h_y.size());
    std::printf("[PASS] binary_xor4_factored_gemv_f16: max_abs=%.6f rel_l2=%.6f\n", err.max_abs, err.rel_l2);
    TEST_ASSERT(err.max_abs < 5e-3f && err.rel_l2 < 5e-3f, "binary_xor4_factored_gemv_f16 accuracy failed");

    // Negative-control sabotage: flip sign bits in u_bits
    for (int32_t i = 0; i < 4; ++i) h_u[static_cast<size_t>(i)] ^= 0xFFFFFFFFu;
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_binary_xor4_factored_gemv_f16(d_x, d_sg, d_u, d_sl, d_v, d_sh, d_z, d_y, M, K, R, N, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    const ErrStats sab = compute_err_f16(h_y.data(), ref_y.data(), h_y.size());
    std::printf("[SABOTAGE-OK] binary_xor4_factored_gemv_f16: flipped_max_abs=%.6f\n", sab.max_abs);
    TEST_ASSERT(sab.max_abs > 2e-2f, "binary_xor4_factored_gemv_f16 sabotage did not trigger");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_sg));
    CUDA_CHECK(cudaFree(d_sl));
    CUDA_CHECK(cudaFree(d_sh));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_u));
    CUDA_CHECK(cudaFree(d_v));
}

// ============================================================================
// Test 2: MoE Gather + SwiGLU + Non-Pow2 Kronecker Hadamard + NVFP4 Quant
// ============================================================================
static int32_t host_legendre(int32_t a, int32_t p) {
    a %= p;
    if (a < 0) a += p;
    if (a == 0) return 0;
    int32_t res = 1, base = a, exp = (p - 1) >> 1;
    while (exp > 0) {
        if (exp & 1) res = (res * base) % p;
        base = (base * base) % p;
        exp >>= 1;
    }
    return (res == 1) ? 1 : -1;
}

static double host_paley_entry(int32_t Q, int32_t r, int32_t c) {
    if (Q == 12 || Q == 20) {
        const int32_t p = Q - 1;
        if (r == 0 || c == 0) return 1.0;
        if (r == c) return -1.0;
        return static_cast<double>(host_legendre((r - 1) - (c - 1), p));
    }
    if (Q == 28) {
        const int32_t p = 13;
        const int32_t br = r >> 1, bc = c >> 1, lr = r & 1, lc = c & 1;
        int32_t cv = (br == bc) ? 0 : ((br == 0 || bc == 0) ? 1 : host_legendre((br - 1) - (bc - 1), p));
        if (cv == 0) return (lr == 0 && lc == 0) ? 1.0 : -1.0;
        const double b = (lr == 1 && lc == 1) ? -1.0 : 1.0;
        return (cv > 0) ? b : -b;
    }
    return (r == c) ? 1.0 : 0.0;
}

static float host_dequant_e2m1_nib(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static void test_moe_swiglu_kronecker_had_nvfp4() {
    // First prove Paley orthogonality H_Q * H_Q^T = Q * I_Q for Q in {12, 20, 28}
    const int32_t qs[3] = {12, 20, 28};
    for (int qi = 0; qi < 3; ++qi) {
        const int32_t Q = qs[qi];
        for (int32_t i = 0; i < Q; ++i) {
            for (int32_t j = 0; j < Q; ++j) {
                double dot = 0.0;
                for (int32_t k = 0; k < Q; ++k) dot += host_paley_entry(Q, i, k) * host_paley_entry(Q, j, k);
                const double expected = (i == j) ? static_cast<double>(Q) : 0.0;
                TEST_ASSERT(std::fabs(dot - expected) < 1e-12, "Paley Hadamard orthogonality failed");
            }
        }
    }

    Xorshift32 rng(0x2002u);
    const int32_t num_src = 6;
    const int32_t T = 4;
    const int32_t N = 32;

    for (int qi = 0; qi < 3; ++qi) {
        const int32_t Q = qs[qi];
        const int32_t D = Q * N;

        std::vector<half> h_gate(static_cast<size_t>(num_src * D));
        std::vector<half> h_up(static_cast<size_t>(num_src * D));
        fill_rand_f16(h_gate, rng, -1.5f, 1.5f);
        fill_rand_f16(h_up, rng, -1.5f, 1.5f);

        std::vector<int32_t> h_idx = {5, 1, 3, 0};
        std::vector<float> h_rw = {0.75f, 1.25f, 0.5f, 0.9f};
        std::vector<int8_t> h_rad(static_cast<size_t>(D));
        for (int32_t i = 0; i < D; ++i) h_rad[static_cast<size_t>(i)] = (rng.next_u32() & 1u) ? 1 : -1;

        // Exact FP64 CPU reference of pre-quant Kronecker-rotated SwiGLU
        std::vector<float> ref_rot(static_cast<size_t>(T * D), 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            const int32_t sr = h_idx[static_cast<size_t>(t)];
            std::vector<double> tmp(static_cast<size_t>(D));
            for (int32_t i = 0; i < D; ++i) {
                const double g = static_cast<double>(f16_to_f32(h_gate[static_cast<size_t>(sr * D + i)]));
                const double u = static_cast<double>(f16_to_f32(h_up[static_cast<size_t>(sr * D + i)]));
                const double silu = g / (1.0 + std::exp(-g));
                tmp[static_cast<size_t>(i)] = silu * u * static_cast<double>(h_rw[static_cast<size_t>(t)]) *
                                              static_cast<double>(h_rad[static_cast<size_t>(i)]);
            }
            // Row-wise FWHT of length N
            for (int32_t r = 0; r < Q; ++r) {
                for (int32_t s = 1; s < N; s <<= 1) {
                    for (int32_t b = 0; b < N; b += (s << 1)) {
                        for (int32_t o = 0; o < s; ++o) {
                            const double a = tmp[static_cast<size_t>(r * N + b + o)];
                            const double v = tmp[static_cast<size_t>(r * N + b + o + s)];
                            tmp[static_cast<size_t>(r * N + b + o)] = a + v;
                            tmp[static_cast<size_t>(r * N + b + o + s)] = a - v;
                        }
                    }
                }
            }
            // Column-wise Paley H_Q / sqrt(Q*N)
            const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(D));
            for (int32_t r = 0; r < Q; ++r) {
                for (int32_t c = 0; c < N; ++c) {
                    double acc = 0.0;
                    for (int32_t k = 0; k < Q; ++k) {
                        acc += host_paley_entry(Q, r, k) * tmp[static_cast<size_t>(k * N + c)];
                    }
                    ref_rot[static_cast<size_t>(t * D + r * N + c)] = static_cast<float>(acc * inv_sqrt);
                }
            }
        }

        half *d_gate = nullptr, *d_up = nullptr;
        int32_t* d_idx = nullptr;
        float* d_rw = nullptr;
        int8_t* d_rad = nullptr;
        uint8_t *d_q = nullptr, *d_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rad, h_rad.size() * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(T * (D / 2))));
        CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(T * (D / 16))));

        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rad, h_rad.data(), h_rad.size() * sizeof(int8_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_moe_swiglu_kronecker_had_nvfp4_f16(
            d_gate, d_up, d_idx, d_rw, d_rad, d_q, d_sc, T, Q, N, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_q(static_cast<size_t>(T * (D / 2)));
        std::vector<uint8_t> h_sc(static_cast<size_t>(T * (D / 16)));
        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, h_q.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sc.data(), d_sc, h_sc.size(), cudaMemcpyDeviceToHost));

        // Dequantize GPU NVFP4 and compare against exact FP64 rotated reference
        std::vector<float> deq(static_cast<size_t>(T * D), 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t b = 0; b < D / 16; ++b) {
                __nv_fp8_e4m3 f8;
                f8.__x = h_sc[static_cast<size_t>(t * (D / 16) + b)];
                const float sc = static_cast<float>(f8);
                for (int32_t j = 0; j < 8; ++j) {
                    const uint8_t byte = h_q[static_cast<size_t>(t * (D / 2) + b * 8 + j)];
                    deq[static_cast<size_t>(t * D + b * 16 + 2 * j)] = host_dequant_e2m1_nib(byte & 0x0Fu) * sc;
                    deq[static_cast<size_t>(t * D + b * 16 + 2 * j + 1)] = host_dequant_e2m1_nib((byte >> 4) & 0x0Fu) * sc;
                }
            }
        }
        const ErrStats err = compute_err_f32(deq.data(), ref_rot.data(), deq.size());
        std::printf("[PASS] moe_swiglu_kronecker_had_nvfp4_f16 (Q=%d, N=%d, D=%d): rel_l2=%.5f\n",
                    Q, N, D, err.rel_l2);
        // 4-bit E2M1 quantization expected rel_l2 ~ 0.08-0.14
        TEST_ASSERT(err.rel_l2 < 0.20f, "moe_swiglu_kronecker_had_nvfp4_f16 rel_l2 too high");

        // Negative-control sabotage on Q=28: negate all Rademacher signs -> rel_l2 ~ 2.0
        if (Q == 28) {
            for (int8_t& s : h_rad) s = static_cast<int8_t>(-s);
            CUDA_CHECK(cudaMemcpy(d_rad, h_rad.data(), h_rad.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
            ES_CHECK(es_moe_swiglu_kronecker_had_nvfp4_f16(
                d_gate, d_up, d_idx, d_rw, d_rad, d_q, d_sc, T, Q, N, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, h_q.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sc.data(), d_sc, h_sc.size(), cudaMemcpyDeviceToHost));
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t b = 0; b < D / 16; ++b) {
                    __nv_fp8_e4m3 f8;
                    f8.__x = h_sc[static_cast<size_t>(t * (D / 16) + b)];
                    const float sc = static_cast<float>(f8);
                    for (int32_t j = 0; j < 8; ++j) {
                        const uint8_t byte = h_q[static_cast<size_t>(t * (D / 2) + b * 8 + j)];
                        deq[static_cast<size_t>(t * D + b * 16 + 2 * j)] = host_dequant_e2m1_nib(byte & 0x0Fu) * sc;
                        deq[static_cast<size_t>(t * D + b * 16 + 2 * j + 1)] = host_dequant_e2m1_nib((byte >> 4) & 0x0Fu) * sc;
                    }
                }
            }
            const ErrStats sab = compute_err_f32(deq.data(), ref_rot.data(), deq.size());
            std::printf("[SABOTAGE-OK] moe_swiglu_kronecker_had_nvfp4_f16: negated_rel_l2=%.5f\n", sab.rel_l2);
            TEST_ASSERT(sab.rel_l2 > 1.5f, "moe_swiglu_kronecker_had_nvfp4_f16 sabotage did not trigger");
        }

        CUDA_CHECK(cudaFree(d_gate));
        CUDA_CHECK(cudaFree(d_up));
        CUDA_CHECK(cudaFree(d_idx));
        CUDA_CHECK(cudaFree(d_rw));
        CUDA_CHECK(cudaFree(d_rad));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_sc));
    }
}

// ============================================================================
// Test 3: Single-Pass Fused [k, q] 1-GEMV GDN Recurrent Step
// ============================================================================
static void test_gdn_single_pass_kq_step() {
    Xorshift32 rng(0x3003u);
    const int32_t dks[2] = {48, 80}; // exercises both register-cached (<=64) and general (>64)
    for (int di = 0; di < 2; ++di) {
        const int32_t BH = 4, Dk = dks[di], Dv = 64, ring_cap = 3, ring_slot = 2;
        std::vector<float> h_s0(static_cast<size_t>(BH * Dk * Dv));
        std::vector<float> h_k(static_cast<size_t>(BH * Dk));
        std::vector<float> h_q(static_cast<size_t>(BH * Dk));
        std::vector<float> h_v(static_cast<size_t>(BH * Dv));
        std::vector<float> h_gamma(static_cast<size_t>(BH));
        std::vector<float> h_beta(static_cast<size_t>(BH));
        fill_rand_f32(h_s0, rng, -0.5f, 0.5f);
        fill_rand_f32(h_k, rng, -0.3f, 0.3f);
        fill_rand_f32(h_q, rng, -0.3f, 0.3f);
        fill_rand_f32(h_v, rng, -0.5f, 0.5f);
        fill_rand_f32(h_gamma, rng, 0.7f, 0.99f);
        fill_rand_f32(h_beta, rng, 0.1f, 0.9f);

        // Exact FP64 CPU reference (standard 2-pass definition: update S first, then o = S_new^T q)
        std::vector<float> ref_s = h_s0;
        std::vector<float> ref_o(static_cast<size_t>(BH * Dv), 0.0f);
        for (int32_t bh = 0; bh < BH; ++bh) {
            const size_t ms = static_cast<size_t>(bh * Dk * Dv);
            const double gm = static_cast<double>(h_gamma[static_cast<size_t>(bh)]);
            const double bt = static_cast<double>(h_beta[static_cast<size_t>(bh)]);
            for (int32_t j = 0; j < Dv; ++j) {
                double rk = 0.0;
                for (int32_t i = 0; i < Dk; ++i) {
                    rk += static_cast<double>(ref_s[ms + static_cast<size_t>(i * Dv + j)]) *
                          static_cast<double>(h_k[static_cast<size_t>(bh * Dk + i)]);
                }
                const double delta = (static_cast<double>(h_v[static_cast<size_t>(bh * Dv + j)]) - gm * rk) * bt;
                double o_val = 0.0;
                for (int32_t i = 0; i < Dk; ++i) {
                    const double s_new = gm * static_cast<double>(ref_s[ms + static_cast<size_t>(i * Dv + j)]) +
                                         static_cast<double>(h_k[static_cast<size_t>(bh * Dk + i)]) * delta;
                    ref_s[ms + static_cast<size_t>(i * Dv + j)] = static_cast<float>(s_new);
                    o_val += s_new * static_cast<double>(h_q[static_cast<size_t>(bh * Dk + i)]);
                }
                ref_o[static_cast<size_t>(bh * Dv + j)] = static_cast<float>(o_val);
            }
        }

        float *d_s = nullptr, *d_ring = nullptr, *d_k = nullptr, *d_q = nullptr;
        float *d_v = nullptr, *d_gm = nullptr, *d_bt = nullptr, *d_o = nullptr;
        CUDA_CHECK(cudaMalloc(&d_s, h_s0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ring, static_cast<size_t>(ring_cap) * h_s0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gm, h_gamma.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bt, h_beta.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_o, ref_o.size() * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_ring, 0, static_cast<size_t>(ring_cap) * h_s0.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gm, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_gdn_single_pass_kq_step_f32(
            d_s, d_ring, d_k, d_q, d_v, d_gm, d_bt, d_o, BH, Dk, Dv, ring_slot, ring_cap, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_s(h_s0.size()), got_o(ref_o.size()), got_snap(h_s0.size());
        CUDA_CHECK(cudaMemcpy(got_s.data(), d_s, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_snap.data(), d_ring + static_cast<size_t>(ring_slot) * h_s0.size(),
                              got_snap.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const ErrStats eo = compute_err_f32(got_o.data(), ref_o.data(), got_o.size());
        const ErrStats es = compute_err_f32(got_s.data(), ref_s.data(), got_s.size());
        const ErrStats er = compute_err_f32(got_snap.data(), h_s0.data(), got_snap.size());
        std::printf("[PASS] gdn_single_pass_kq_step_f32 (Dk=%d): o_max=%.2e s_max=%.2e ring_snap_max=%.2e\n",
                    Dk, eo.max_abs, es.max_abs, er.max_abs);
        TEST_ASSERT(eo.max_abs < 1e-5f && es.max_abs < 1e-5f && er.max_abs == 0.0f,
                    "gdn_single_pass_kq_step_f32 accuracy or ring snapshot failed");

        // Negative-control sabotage on Dk=48: zero out beta
        if (Dk == 48) {
            std::vector<float> zero_bt(static_cast<size_t>(BH), 0.0f);
            CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bt, zero_bt.data(), zero_bt.size() * sizeof(float), cudaMemcpyHostToDevice));
            ES_CHECK(es_gdn_single_pass_kq_step_f32(
                d_s, nullptr, d_k, d_q, d_v, d_gm, d_bt, d_o, BH, Dk, Dv, 0, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrStats sab = compute_err_f32(got_o.data(), ref_o.data(), got_o.size());
            std::printf("[SABOTAGE-OK] gdn_single_pass_kq_step_f32: zero_beta_max=%.4f\n", sab.max_abs);
            TEST_ASSERT(sab.max_abs > 1e-2f, "gdn_single_pass_kq_step_f32 sabotage did not trigger");
        }

        CUDA_CHECK(cudaFree(d_s));
        CUDA_CHECK(cudaFree(d_ring));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_gm));
        CUDA_CHECK(cudaFree(d_bt));
        CUDA_CHECK(cudaFree(d_o));
    }
}

// ============================================================================
// Test 4: Mezzadri Householder QR + Beta Lloyd-Max + k8v4 Scale Contract
// ============================================================================
static void test_householder_qr_beta_lloydmax() {
    Xorshift32 rng(0x4004u);
    const int32_t D = 32;
    const int32_t L = 16;
    const int32_t kv_rows = 4;
    const int32_t kv_dim = 64;

    std::vector<float> h_a(static_cast<size_t>(D * D));
    fill_rand_f32(h_a, rng, -1.0f, 1.0f);

    std::vector<float> h_k(static_cast<size_t>(kv_rows * kv_dim));
    std::vector<float> h_v(static_cast<size_t>(kv_rows * kv_dim));
    fill_rand_f32(h_k, rng, -2.0f, 2.0f);
    fill_rand_f32(h_v, rng, -2.0f, 2.0f);
    // Row 1: sub-threshold underflow (< 1e-8) -> must emit canonical +0x0000 scale & 0x88 V nibbles
    for (int32_t j = 0; j < kv_dim; ++j) {
        h_k[static_cast<size_t>(1 * kv_dim + j)] = 1e-10f * static_cast<float>((j % 3) - 1);
        h_v[static_cast<size_t>(1 * kv_dim + j)] = 1e-10f * static_cast<float>((j % 3) - 1);
    }

    float *d_a = nullptr, *d_q = nullptr, *d_r = nullptr, *d_c = nullptr;
    float *d_k = nullptr, *d_v = nullptr;
    int8_t* d_kq = nullptr;
    uint8_t* d_vq = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    int32_t* d_err = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, h_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r, h_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, static_cast<size_t>(L) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kq, h_k.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_vq, static_cast<size_t>(kv_rows * (kv_dim / 2))));
    CUDA_CHECK(cudaMalloc(&d_ks, static_cast<size_t>(kv_rows) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_vs, static_cast<size_t>(kv_rows) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_err, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_err, 0, sizeof(int32_t)));

    ES_CHECK(es_householder_qr_beta_lloydmax_f32(
        d_a, d_q, d_r, D, d_c, L, 40,
        d_k, d_v, d_kq, d_ks, d_vq, d_vs, d_err, kv_rows, kv_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_q(h_a.size()), got_c(static_cast<size_t>(L));
    std::vector<int8_t> got_kq(h_k.size());
    std::vector<uint8_t> got_vq(static_cast<size_t>(kv_rows * (kv_dim / 2)));
    std::vector<uint16_t> got_ks(static_cast<size_t>(kv_rows)), got_vs(static_cast<size_t>(kv_rows));
    int32_t err_cnt = -1;
    CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, got_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_c.data(), d_c, got_c.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_kq.data(), d_kq, got_kq.size() * sizeof(int8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_vq.data(), d_vq, got_vq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ks.data(), d_ks, got_ks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_vs.data(), d_vs, got_vs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&err_cnt, d_err, sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Verify Q^T Q == I and (Q^T A) is upper triangular with non-negative diagonal (Mezzadri sign)
    double max_ortho = 0.0;
    double max_subdiag = 0.0;
    double min_diag = 1e30;
    for (int32_t i = 0; i < D; ++i) {
        for (int32_t j = 0; j < D; ++j) {
            double qtq = 0.0, qta = 0.0;
            for (int32_t k = 0; k < D; ++k) {
                qtq += static_cast<double>(got_q[static_cast<size_t>(k * D + i)]) *
                       static_cast<double>(got_q[static_cast<size_t>(k * D + j)]);
                qta += static_cast<double>(got_q[static_cast<size_t>(k * D + i)]) *
                       static_cast<double>(h_a[static_cast<size_t>(k * D + j)]);
            }
            const double id = (i == j) ? 1.0 : 0.0;
            max_ortho = std::max(max_ortho, std::fabs(qtq - id));
            if (i > j) max_subdiag = std::max(max_subdiag, std::fabs(qta));
            if (i == j) min_diag = std::min(min_diag, qta);
        }
    }
    TEST_ASSERT(max_ortho < 1e-5 && max_subdiag < 1e-4 && min_diag >= -1e-6,
                "Mezzadri Householder QR orthogonality or sign correction failed");

    // Verify Beta-PDF Lloyd-Max antisymmetry and monotonicity
    float max_asym = 0.0f;
    for (int32_t k = 0; k < L; ++k) {
        max_asym = std::max(max_asym, std::fabs(got_c[static_cast<size_t>(k)] + got_c[static_cast<size_t>(L - 1 - k)]));
        if (k + 1 < L) {
            TEST_ASSERT(got_c[static_cast<size_t>(k)] < got_c[static_cast<size_t>(k + 1)],
                        "Beta Lloyd-Max centroids not strictly increasing");
        }
    }
    TEST_ASSERT(max_asym == 0.0f, "Beta Lloyd-Max centroids not exactly antisymmetric");

    // Verify k8v4 scale contract on clean + underflow rows
    TEST_ASSERT(err_cnt == 0, "k8v4 clean input reported contract error");
    TEST_ASSERT(got_ks[1] == 0x0000u && got_vs[1] == 0x0000u, "k8v4 underflow scale not canonical +0x0000");
    for (int32_t j = 0; j < kv_dim; ++j) {
        TEST_ASSERT(got_kq[static_cast<size_t>(1 * kv_dim + j)] == 0, "k8v4 underflow K code not 0");
    }
    for (int32_t p = 0; p < kv_dim / 2; ++p) {
        TEST_ASSERT(got_vq[static_cast<size_t>(1 * (kv_dim / 2) + p)] == 0x88u,
                    "k8v4 underflow V nibble not canonical 0x88");
    }

    std::printf("[PASS] householder_qr_beta_lloydmax_f32: ortho=%.2e subdiag=%.2e min_Rdiag=%.4f asym=%.1e k8v4_err=%d\n",
                max_ortho, max_subdiag, min_diag, max_asym, err_cnt);

    // Negative-control sabotage: inject NaN into row 2 of K -> must trigger contract_err_count == 1
    h_k[static_cast<size_t>(2 * kv_dim + 5)] = std::nanf("");
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_err, 0, sizeof(int32_t)));
    ES_CHECK(es_householder_qr_beta_lloydmax_f32(
        nullptr, nullptr, nullptr, D, nullptr, 0, 0,
        d_k, d_v, d_kq, d_ks, d_vq, d_vs, d_err, kv_rows, kv_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&err_cnt, d_err, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::printf("[SABOTAGE-OK] householder_qr_beta_lloydmax_f32: nan_contract_err=%d\n", err_cnt);
    TEST_ASSERT(err_cnt == 1, "k8v4 NaN contract sabotage did not trigger");

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_r));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_kq));
    CUDA_CHECK(cudaFree(d_vq));
    CUDA_CHECK(cudaFree(d_ks));
    CUDA_CHECK(cudaFree(d_vs));
    CUDA_CHECK(cudaFree(d_err));
}

// ============================================================================
// Test 5: Kronecker-Factored Matrix-Memory LSTM (Recurrent & Chunkwise WY)
// ============================================================================
static void test_kronecker_lstm_chunk() {
    Xorshift32 rng(0x5005u);
    const int32_t BH = 4, T = 32, K = 16, V = 16;
    const float beta_max = 1.0f;

    std::vector<float> h_q(static_cast<size_t>(BH * T * K));
    std::vector<float> h_k(static_cast<size_t>(BH * T * K));
    std::vector<float> h_v(static_cast<size_t>(BH * T * V));
    std::vector<float> h_g(static_cast<size_t>(BH * T * K));
    std::vector<float> h_beta(static_cast<size_t>(BH * T));
    std::vector<float> h_c(static_cast<size_t>(BH * T));
    std::vector<float> h_s0(static_cast<size_t>(BH * K * V));
    fill_rand_f32(h_q, rng, -0.4f, 0.4f);
    fill_rand_f32(h_k, rng, -0.4f, 0.4f);
    fill_rand_f32(h_v, rng, -0.4f, 0.4f);
    fill_rand_f32(h_g, rng, -0.25f, -0.01f); // log-decay <= 0
    fill_rand_f32(h_beta, rng, 0.05f, 0.45f);
    fill_rand_f32(h_c, rng, 0.05f, 0.5f);
    fill_rand_f32(h_s0, rng, -0.2f, 0.2f);

    // Exact FP64 CPU reference (allow_neg_eig = 1 -> s = 2.0)
    std::vector<float> ref_o(static_cast<size_t>(BH * T * V), 0.0f);
    std::vector<float> ref_s = h_s0;
    for (int32_t bh = 0; bh < BH; ++bh) {
        std::vector<double> S(static_cast<size_t>(K * V));
        for (int32_t i = 0; i < K * V; ++i) S[static_cast<size_t>(i)] = h_s0[static_cast<size_t>(bh * K * V + i)];
        for (int32_t t = 0; t < T; ++t) {
            const size_t tk = static_cast<size_t>((bh * T + t) * K);
            const size_t tv = static_cast<size_t>((bh * T + t) * V);
            const size_t ts = static_cast<size_t>(bh * T + t);
            double yt = 0.0, vn2 = 0.0;
            for (int32_t r = 0; r < V; ++r) {
                const double vr = static_cast<double>(h_v[tv + static_cast<size_t>(r)]);
                vn2 += vr * vr;
            }
            for (int32_t d = 0; d < K; ++d) {
                const double dec = std::exp(static_cast<double>(h_g[tk + static_cast<size_t>(d)]));
                const double kd = static_cast<double>(h_k[tk + static_cast<size_t>(d)]);
                for (int32_t r = 0; r < V; ++r) {
                    yt += kd * dec * S[static_cast<size_t>(d * V + r)] *
                          static_cast<double>(h_v[tv + static_cast<size_t>(r)]);
                }
            }
            const double bstar = (2.0 * static_cast<double>(h_beta[ts])) / std::max(vn2, 1e-18);
            const double ut = static_cast<double>(beta_max) * static_cast<double>(h_c[ts]) * vn2 - bstar * yt;
            for (int32_t d = 0; d < K; ++d) {
                const double dec = std::exp(static_cast<double>(h_g[tk + static_cast<size_t>(d)]));
                const double kd = static_cast<double>(h_k[tk + static_cast<size_t>(d)]);
                for (int32_t r = 0; r < V; ++r) {
                    S[static_cast<size_t>(d * V + r)] =
                        dec * S[static_cast<size_t>(d * V + r)] +
                        ut * kd * static_cast<double>(h_v[tv + static_cast<size_t>(r)]);
                }
            }
            for (int32_t r = 0; r < V; ++r) {
                double acc = 0.0;
                for (int32_t d = 0; d < K; ++d) {
                    acc += S[static_cast<size_t>(d * V + r)] * static_cast<double>(h_q[tk + static_cast<size_t>(d)]);
                }
                ref_o[tv + static_cast<size_t>(r)] = static_cast<float>(acc);
            }
        }
        for (int32_t i = 0; i < K * V; ++i) {
            ref_s[static_cast<size_t>(bh * K * V + i)] = static_cast<float>(S[static_cast<size_t>(i)]);
        }
    }

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr;
    float *d_beta = nullptr, *d_c = nullptr, *d_s = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, h_c.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s, h_s0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, ref_o.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c.data(), h_c.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Mode A: Fused recurrent (chunk_size = 1)
    CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_kronecker_lstm_chunk_f32(
        d_q, d_k, d_v, d_g, d_beta, d_c, d_s, d_o, BH, T, K, V, 1, 1, beta_max, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> rec_o(ref_o.size()), rec_s(ref_s.size());
    CUDA_CHECK(cudaMemcpy(rec_o.data(), d_o, rec_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rec_s.data(), d_s, rec_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats er_o = compute_err_f32(rec_o.data(), ref_o.data(), rec_o.size());
    const ErrStats er_s = compute_err_f32(rec_s.data(), ref_s.data(), rec_s.size());
    std::printf("[PASS] kronecker_lstm_chunk_f32 (recurrent): o_max=%.2e s_max=%.2e\n", er_o.max_abs, er_s.max_abs);
    TEST_ASSERT(er_o.max_abs < 1e-4f && er_s.max_abs < 1e-4f, "kronecker_lstm recurrent mode failed");

    // Mode B: Chunkwise WY (chunk_size = 16)
    CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_kronecker_lstm_chunk_f32(
        d_q, d_k, d_v, d_g, d_beta, d_c, d_s, d_o, BH, T, K, V, 16, 1, beta_max, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> wy_o(ref_o.size()), wy_s(ref_s.size());
    CUDA_CHECK(cudaMemcpy(wy_o.data(), d_o, wy_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wy_s.data(), d_s, wy_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats ew_o = compute_err_f32(wy_o.data(), ref_o.data(), wy_o.size());
    const ErrStats ew_s = compute_err_f32(wy_s.data(), ref_s.data(), wy_s.size());
    std::printf("[PASS] kronecker_lstm_chunk_f32 (chunk_wy C=16): o_max=%.2e s_max=%.2e\n", ew_o.max_abs, ew_s.max_abs);
    TEST_ASSERT(ew_o.max_abs < 1e-4f && ew_s.max_abs < 1e-4f, "kronecker_lstm chunkwise WY mode failed");

    // Negative-control sabotage: flip allow_neg_eig from 1 to 0
    CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_kronecker_lstm_chunk_f32(
        d_q, d_k, d_v, d_g, d_beta, d_c, d_s, d_o, BH, T, K, V, 16, 0, beta_max, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(wy_o.data(), d_o, wy_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats sab = compute_err_f32(wy_o.data(), ref_o.data(), wy_o.size());
    std::printf("[SABOTAGE-OK] kronecker_lstm_chunk_f32: flipped_eig_max=%.5f\n", sab.max_abs);
    TEST_ASSERT(sab.max_abs > 1e-2f, "kronecker_lstm sabotage did not trigger");

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_o));
}

// ============================================================================
// Test 6: Thin-M Packed A-Page + 1-Wave Dual-Mode Decode Attention +
//         globaltimer Tracer & Stuck-Barrier Watchdog
// ============================================================================
static void cpu_ref_decode_attn(
    const std::vector<half>& q_in,
    const std::vector<half>& k_cache,
    const std::vector<half>& v_cache,
    const std::vector<half>& k_new,
    const std::vector<half>& v_new,
    const std::vector<float>& cos_pos,
    const std::vector<float>& sin_pos,
    std::vector<float>& out_ref,
    int32_t B, int32_t Hq, int32_t Hkv, int32_t seq_len, int32_t max_seq, int32_t D)
{
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const int32_t gqa = Hq / Hkv;
    out_ref.assign(static_cast<size_t>(B * Hq * D), 0.0f);

    for (int32_t b = 0; b < B; ++b) {
        for (int32_t hkv = 0; hkv < Hkv; ++hkv) {
            const int32_t b_hkv = b * Hkv + hkv;
            // Rotated new K
            std::vector<double> rk_new(static_cast<size_t>(D));
            std::vector<double> rv_new(static_cast<size_t>(D));
            for (int32_t i = 0; i < D / 2; ++i) {
                const double k0 = f16_to_f32(k_new[static_cast<size_t>(b_hkv * D + 2 * i)]);
                const double k1 = f16_to_f32(k_new[static_cast<size_t>(b_hkv * D + 2 * i + 1)]);
                const double c = cos_pos[static_cast<size_t>(i)];
                const double s = sin_pos[static_cast<size_t>(i)];
                rk_new[static_cast<size_t>(2 * i)] = k0 * c - k1 * s;
                rk_new[static_cast<size_t>(2 * i + 1)] = k0 * s + k1 * c;
                rv_new[static_cast<size_t>(2 * i)] = f16_to_f32(v_new[static_cast<size_t>(b_hkv * D + 2 * i)]);
                rv_new[static_cast<size_t>(2 * i + 1)] = f16_to_f32(v_new[static_cast<size_t>(b_hkv * D + 2 * i + 1)]);
            }

            for (int32_t g = 0; g < gqa; ++g) {
                const int32_t hq = hkv * gqa + g;
                std::vector<double> rq(static_cast<size_t>(D));
                for (int32_t i = 0; i < D / 2; ++i) {
                    const double q0 = f16_to_f32(q_in[static_cast<size_t>((b * Hq + hq) * D + 2 * i)]);
                    const double q1 = f16_to_f32(q_in[static_cast<size_t>((b * Hq + hq) * D + 2 * i + 1)]);
                    const double c = cos_pos[static_cast<size_t>(i)];
                    const double s = sin_pos[static_cast<size_t>(i)];
                    rq[static_cast<size_t>(2 * i)] = q0 * c - q1 * s;
                    rq[static_cast<size_t>(2 * i + 1)] = q0 * s + q1 * c;
                }

                std::vector<double> scores(static_cast<size_t>(seq_len));
                double m_max = -1e30;
                for (int32_t pos = 0; pos < seq_len; ++pos) {
                    double dot = 0.0;
                    for (int32_t d = 0; d < D; ++d) {
                        const double kv = (pos == seq_len - 1)
                                              ? rk_new[static_cast<size_t>(d)]
                                              : static_cast<double>(f16_to_f32(k_cache[static_cast<size_t>((b_hkv * max_seq + pos) * D + d)]));
                        dot += rq[static_cast<size_t>(d)] * kv;
                    }
                    scores[static_cast<size_t>(pos)] = dot * scale;
                    m_max = std::max(m_max, scores[static_cast<size_t>(pos)]);
                }
                double l_sum = 0.0;
                for (int32_t pos = 0; pos < seq_len; ++pos) {
                    scores[static_cast<size_t>(pos)] = std::exp(scores[static_cast<size_t>(pos)] - m_max);
                    l_sum += scores[static_cast<size_t>(pos)];
                }
                for (int32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int32_t pos = 0; pos < seq_len; ++pos) {
                        const double vv = (pos == seq_len - 1)
                                              ? rv_new[static_cast<size_t>(d)]
                                              : static_cast<double>(f16_to_f32(v_cache[static_cast<size_t>((b_hkv * max_seq + pos) * D + d)]));
                        acc += scores[static_cast<size_t>(pos)] * vv;
                    }
                    out_ref[static_cast<size_t>((b * Hq + hq) * D + d)] = static_cast<float>(acc / l_sum);
                }
            }
        }
    }
}

static void test_thin_m_apage_dual_attn() {
    Xorshift32 rng(0x6006u);

    // Part A: Thin-M packed A-page GEMM (M=13 <= 64, N=96, K=192)
    const int32_t tM = 13, tN = 96, tK = 192;
    std::vector<half> h_ta(static_cast<size_t>(tM * tK));
    std::vector<half> h_tb(static_cast<size_t>(tN * tK));
    fill_rand_f16(h_ta, rng, -0.4f, 0.4f);
    fill_rand_f16(h_tb, rng, -0.4f, 0.4f);

    std::vector<float> ref_tc(static_cast<size_t>(tM * tN), 0.0f);
    for (int32_t m = 0; m < tM; ++m) {
        for (int32_t n = 0; n < tN; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < tK; ++k) {
                acc += static_cast<double>(f16_to_f32(h_ta[static_cast<size_t>(m * tK + k)])) *
                       static_cast<double>(f16_to_f32(h_tb[static_cast<size_t>(n * tK + k)]));
            }
            ref_tc[static_cast<size_t>(m * tN + n)] = static_cast<float>(acc);
        }
    }

    half *d_ta = nullptr, *d_tb = nullptr, *d_tc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ta, h_ta.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tb, h_tb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tc, ref_tc.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_ta, h_ta.data(), h_ta.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tb, h_tb.data(), h_tb.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Part B & C: Dual-Mode 1-Wave Decode Attention (Split-KV & Head-Parallel)
    const int32_t D = 64;
    const int32_t max_seq = 64;
    std::vector<float> h_cos(static_cast<size_t>(D / 2)), h_sin(static_cast<size_t>(D / 2));
    for (int32_t i = 0; i < D / 2; ++i) {
        const float ang = 0.17f * static_cast<float>(i + 1);
        h_cos[static_cast<size_t>(i)] = std::cos(ang);
        h_sin[static_cast<size_t>(i)] = std::sin(ang);
    }
    float *d_cos = nullptr, *d_sin = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cos, h_cos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin, h_sin.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Trace ring buffer & watchdog counter
    const uint32_t trace_cap = 256u;
    TraceEventHost* d_trace = nullptr;
    uint32_t *d_cursor = nullptr, *d_wd_faults = nullptr;
    CUDA_CHECK(cudaMalloc(&d_trace, trace_cap * sizeof(TraceEventHost)));
    CUDA_CHECK(cudaMalloc(&d_cursor, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_wd_faults, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_trace, 0, trace_cap * sizeof(TraceEventHost)));
    CUDA_CHECK(cudaMemset(d_cursor, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_wd_faults, 0, sizeof(uint32_t)));

    // --- Mode 0: 1-Wave Strided Split-KV (B=1, Hq=8, Hkv=2, seq_len=64, sm_count=16 -> splits=8) ---
    {
        const int32_t B = 1, Hq = 8, Hkv = 2, seq_len = 64, sm_count = 16, max_splits = 16;
        std::vector<half> h_q(static_cast<size_t>(B * Hq * D));
        std::vector<half> h_kc(static_cast<size_t>(B * Hkv * max_seq * D));
        std::vector<half> h_vc(static_cast<size_t>(B * Hkv * max_seq * D));
        std::vector<half> h_kn(static_cast<size_t>(B * Hkv * D));
        std::vector<half> h_vn(static_cast<size_t>(B * Hkv * D));
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_kc, rng, -0.5f, 0.5f);
        fill_rand_f16(h_vc, rng, -0.5f, 0.5f);
        fill_rand_f16(h_kn, rng, -0.5f, 0.5f);
        fill_rand_f16(h_vn, rng, -0.5f, 0.5f);

        std::vector<float> ref_o;
        cpu_ref_decode_attn(h_q, h_kc, h_vc, h_kn, h_vn, h_cos, h_sin, ref_o, B, Hq, Hkv, seq_len, max_seq, D);

        half *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_kn = nullptr, *d_vn = nullptr, *d_o = nullptr;
        float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kn, h_kn.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vn, h_vn.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_po, static_cast<size_t>(B * Hq * max_splits * D) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pm, static_cast<size_t>(B * Hq * max_splits) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pl, static_cast<size_t>(B * Hq * max_splits) * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vn, h_vn.data(), h_vn.size() * sizeof(half), cudaMemcpyHostToDevice));

        int32_t sel_mode = -1, sel_splits = -1;
        ES_CHECK(es_thin_m_apage_dual_attn_f16(
            d_ta, d_tb, d_tc, tM, tN, tK,
            d_q, d_kc, d_vc, d_kn, d_vn, d_cos, d_sin,
            d_po, d_pm, d_pl, d_o,
            B, Hq, Hkv, seq_len, max_seq, D, sm_count, max_splits,
            &sel_mode, &sel_splits,
            d_trace, d_cursor, trace_cap, 1u << 22, d_wd_faults, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        TEST_ASSERT(sel_mode == 0 && sel_splits == 8, "1-wave Split-KV selector mismatch");

        std::vector<half> got_tc(ref_tc.size()), got_o(h_q.size());
        CUDA_CHECK(cudaMemcpy(got_tc.data(), d_tc, got_tc.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(half), cudaMemcpyDeviceToHost));

        const ErrStats e_tc = compute_err_f16(got_tc.data(), ref_tc.data(), got_tc.size());
        const ErrStats e_o = compute_err_f16(got_o.data(), ref_o.data(), got_o.size());

        uint32_t cursor = 0, wd_faults = 0;
        CUDA_CHECK(cudaMemcpy(&cursor, d_cursor, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&wd_faults, d_wd_faults, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<TraceEventHost> h_trace(trace_cap);
        CUDA_CHECK(cudaMemcpy(h_trace.data(), d_trace, trace_cap * sizeof(TraceEventHost), cudaMemcpyDeviceToHost));

        TEST_ASSERT(e_tc.max_abs < 1e-2f, "Thin-M packed A-page GEMM failed");
        TEST_ASSERT(e_o.max_abs < 5e-3f && e_o.rel_l2 < 5e-3f, "Split-KV decode attention failed");
        TEST_ASSERT(cursor >= 16u && wd_faults == 0u && h_trace[0].timestamp_ns > 0ull,
                    "globaltimer tracer or clean watchdog failed");

        std::printf("[PASS] thin_m_apage_gemm (M=%d): max_abs=%.5f\n", tM, e_tc.max_abs);
        std::printf("[PASS] dual_attn split_kv (mode=%d splits=%d): max_abs=%.5f trace_events=%u ts=%llu\n",
                    sel_mode, sel_splits, e_o.max_abs, cursor,
                    static_cast<unsigned long long>(h_trace[0].timestamp_ns));

        // Negative-control sabotage: trigger stuck-barrier watchdog with limit=64 (safe, non-hanging)
        ES_CHECK(es_thin_m_apage_dual_attn_f16(
            nullptr, nullptr, nullptr, 0, 0, 0,
            d_q, d_kc, d_vc, d_kn, d_vn, d_cos, d_sin,
            d_po, d_pm, d_pl, d_o,
            B, Hq, Hkv, seq_len, max_seq, D, sm_count, max_splits,
            &sel_mode, &sel_splits,
            d_trace, d_cursor, trace_cap, 64u, d_wd_faults, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&wd_faults, d_wd_faults, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::printf("[SABOTAGE-OK] stuck_barrier_watchdog: triggered_faults=%u\n", wd_faults);
        TEST_ASSERT(wd_faults >= 1u, "Stuck-barrier watchdog did not trigger on negative control");

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_kc));
        CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_kn));
        CUDA_CHECK(cudaFree(d_vn));
        CUDA_CHECK(cudaFree(d_o));
        CUDA_CHECK(cudaFree(d_po));
        CUDA_CHECK(cudaFree(d_pm));
        CUDA_CHECK(cudaFree(d_pl));
    }

    // --- Mode 1: Head-Parallel (B=4, Hq=16, Hkv=4, seq_len=48, sm_count=4 -> B*Hkv=16 > 2*4) ---
    {
        const int32_t B = 4, Hq = 16, Hkv = 4, seq_len = 48, sm_count = 4, max_splits = 8;
        std::vector<half> h_q(static_cast<size_t>(B * Hq * D));
        std::vector<half> h_kc(static_cast<size_t>(B * Hkv * max_seq * D));
        std::vector<half> h_vc(static_cast<size_t>(B * Hkv * max_seq * D));
        std::vector<half> h_kn(static_cast<size_t>(B * Hkv * D));
        std::vector<half> h_vn(static_cast<size_t>(B * Hkv * D));
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_kc, rng, -0.5f, 0.5f);
        fill_rand_f16(h_vc, rng, -0.5f, 0.5f);
        fill_rand_f16(h_kn, rng, -0.5f, 0.5f);
        fill_rand_f16(h_vn, rng, -0.5f, 0.5f);

        std::vector<float> ref_o;
        cpu_ref_decode_attn(h_q, h_kc, h_vc, h_kn, h_vn, h_cos, h_sin, ref_o, B, Hq, Hkv, seq_len, max_seq, D);

        half *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_kn = nullptr, *d_vn = nullptr, *d_o = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kn, h_kn.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vn, h_vn.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vn, h_vn.data(), h_vn.size() * sizeof(half), cudaMemcpyHostToDevice));

        int32_t sel_mode = -1, sel_splits = -1;
        ES_CHECK(es_thin_m_apage_dual_attn_f16(
            nullptr, nullptr, nullptr, 0, 0, 0,
            d_q, d_kc, d_vc, d_kn, d_vn, d_cos, d_sin,
            nullptr, nullptr, nullptr, d_o,
            B, Hq, Hkv, seq_len, max_seq, D, sm_count, max_splits,
            &sel_mode, &sel_splits,
            d_trace, d_cursor, trace_cap, 1u << 22, d_wd_faults, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        TEST_ASSERT(sel_mode == 1 && sel_splits == 1, "Head-Parallel selector mismatch");

        std::vector<half> got_o(h_q.size());
        CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(half), cudaMemcpyDeviceToHost));
        const ErrStats e_o = compute_err_f16(got_o.data(), ref_o.data(), got_o.size());
        std::printf("[PASS] dual_attn head_parallel (mode=%d splits=%d): max_abs=%.5f rel_l2=%.5f\n",
                    sel_mode, sel_splits, e_o.max_abs, e_o.rel_l2);
        TEST_ASSERT(e_o.max_abs < 5e-3f && e_o.rel_l2 < 5e-3f, "Head-Parallel decode attention failed");

        // Roofline measurement over real thin-M decode attention buffers.
        const double bytes_moved = (double)(h_q.size() + h_kc.size() + h_vc.size() + h_kn.size() + h_vn.size() + h_q.size()) * sizeof(half);
        const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, [&]() {
            ES_CHECK(es_thin_m_apage_dual_attn_f16(
                nullptr, nullptr, nullptr, 0, 0, 0,
                d_q, d_kc, d_vc, d_kn, d_vn, d_cos, d_sin,
                nullptr, nullptr, nullptr, d_o,
                B, Hq, Hkv, seq_len, max_seq, D, sm_count, max_splits,
                &sel_mode, &sel_splits,
                d_trace, d_cursor, trace_cap, 1u << 22, d_wd_faults, 0, nullptr));
        });
        std::printf("[ROOFLINE] dual_attn head_parallel: %.4f ms, %.1f GB/s (%.1f%% HBM roof, bytes_moved=%.0f)\n",
                    rm.ms, rm.gbs, rm.pct_roof, bytes_moved);
        TEST_ASSERT(rm.ms > 0.0 && rm.gbs > 0.0, "Head-Parallel roofline timing failed");

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_kc));
        CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_kn));
        CUDA_CHECK(cudaFree(d_vn));
        CUDA_CHECK(cudaFree(d_o));
    }

    CUDA_CHECK(cudaFree(d_ta));
    CUDA_CHECK(cudaFree(d_tb));
    CUDA_CHECK(cudaFree(d_tc));
    CUDA_CHECK(cudaFree(d_cos));
    CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFree(d_trace));
    CUDA_CHECK(cudaFree(d_cursor));
    CUDA_CHECK(cudaFree(d_wd_faults));
}

} // namespace

int main() {
    test_binary_xor4_factored_gemv();
    test_moe_swiglu_kronecker_had_nvfp4();
    test_gdn_single_pass_kq_step();
    test_householder_qr_beta_lloydmax();
    test_kronecker_lstm_chunk();
    test_thin_m_apage_dual_attn();
    std::printf("ALL GPU PROOFS PASSED\n");
    return 0;
}
