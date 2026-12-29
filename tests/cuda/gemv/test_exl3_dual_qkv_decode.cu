// Scope: EXL3 dense/dual/QKV deinterleave decode, group prerotate, MTP shortlist, and NaN poison determinism.
// Targets: es_gemv_dense, es_gemv_exl3_had_{dual,qkv_deinterleave}, es_mtp_* shortlist kernels.
// Invariants: max_abs/rel_l2 vs FP32 reference, NaN poison guards, HBM roofline, and sabotage RED arm.
#include "es_kernels/gemv.h"
#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <vector>

extern "C" void es_set_prefill_nvfp4_enabled(int32_t enabled);
extern "C" int32_t es_get_prefill_nvfp4_enabled(void);
extern "C" void es_set_nvfp4_4over6_enabled(int en);
extern "C" int es_get_nvfp4_4over6_enabled(void);

extern "C" es_status_t es_build_draft_lm_head_32k_exl3(
    const void* trellis,
    const void* suh,
    const void* svh,
    int8_t* out_w_i8,
    void* out_scales_f16,
    int32_t* out_token_ids,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    int32_t draft_vocab_n,
    es_stream_t stream);

extern "C" es_status_t es_build_lm_head_screen_4bit_exl3(
    const void* trellis,
    const void* suh,
    const void* svh,
    uint8_t* out_hi_nibbles,
    void* out_scales_f16,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    es_stream_t stream);

extern "C" es_status_t es_lm_head_screen_argmax_f16(
    const void* x_f16,
    const uint8_t* hi_nibbles,
    const void* scales_f16,
    const void* full_trellis,
    const void* full_suh,
    const void* full_svh,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    int32_t* d_out_token,
    es_stream_t stream);

extern "C" es_status_t es_lm_head_screen_argmax_f16_rows(
    const void* x_f16,
    const uint8_t* hi_nibbles,
    const void* scales_f16,
    const void* full_trellis,
    const void* full_suh,
    const void* full_svh,
    int32_t rows,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    int32_t* d_out_tokens,
    es_stream_t stream);

namespace {

__global__ void ref_gemm_f32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ W,
    float* __restrict__ C,
    int32_t rows, int32_t k_dim, int32_t n_dim)
{
    int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= rows || col >= n_dim) return;
    float acc = 0.0f;
    const float* a_row = A + (size_t)row * k_dim;
    for (int k = 0; k < k_dim; ++k) {
        acc = fmaf(a_row[k], W[(size_t)k * n_dim + col], acc);
    }
    C[(size_t)row * n_dim + col] = acc;
}

void ref_exl3_had_f32(
    const std::vector<half>& h_x,
    const std::vector<float>& h_w,
    const std::vector<half>& h_suh,
    const std::vector<half>& h_svh,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    std::vector<float>& h_ref)
{
    std::vector<float> h_wx((size_t)rows * k_dim);
    for (int r = 0; r < rows; ++r) {
        float* dst = h_wx.data() + (size_t)r * k_dim;
        for (int k = 0; k < k_dim; ++k) {
            dst[k] = f16_to_f32(h_x[(size_t)r * k_dim + k]) * f16_to_f32(h_suh[k]);
        }
        exl3_ref::fwht128_f32(dst, k_dim);
    }

    float *d_a = nullptr, *d_w = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, h_wx.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, (size_t)rows * n_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_wx.data(), h_wx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    dim3 blk(16, 16);
    dim3 grd((unsigned)((n_dim + 15) / 16), (unsigned)((rows + 15) / 16));
    ref_gemm_f32_kernel<<<grd, blk>>>(d_a, d_w, d_c, rows, k_dim, n_dim);
    CUDA_CHECK(cudaGetLastError());

    h_ref.resize((size_t)rows * n_dim);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_c, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_c));

    for (int r = 0; r < rows; ++r) {
        float* dst = h_ref.data() + (size_t)r * n_dim;
        exl3_ref::fwht128_f32(dst, n_dim);
        for (int n = 0; n < n_dim; ++n) {
            dst[n] *= f16_to_f32(h_svh[n]);
        }
    }
}

void run_gemv_dense_r1_r4(const TestArgs& args, int& fails) {
    const int32_t k_dim = 2048;
    const int32_t n_dim = 1024;
    const int32_t row_list[2] = {1, 4};

    Xorshift32 rng(0xD345u);
    std::vector<half> h_w((size_t)n_dim * k_dim);
    fill_rand_f16(h_w, rng, -0.25f, 0.25f);

    half* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_x((size_t)rows * k_dim);
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);

        std::vector<float> h_ref((size_t)rows * n_dim, 0.0f);
        for (int32_t r = 0; r < rows; ++r) {
            const half* xr = h_x.data() + (size_t)r * k_dim;
            for (int32_t n = 0; n < n_dim; ++n) {
                const half* wn = h_w.data() + (size_t)n * k_dim;
                float acc = 0.0f;
                for (int32_t k = 0; k < k_dim; ++k) {
                    acc = std::fma(f16_to_f32(xr[k]), f16_to_f32(wn[k]), acc);
                }
                h_ref[(size_t)r * n_dim + n] = acc;
            }
        }

        half *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_dense(d_x, d_w, d_y, rows, k_dim, n_dim, 0, nullptr));
        }, args.warmup, args.iters);
        if (rows == 1) us_r1 = us;

        std::vector<half> h_y((size_t)rows * n_dim);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats err = compute_err_f16(h_y.data(), h_ref.data(), h_y.size());
        worst_abs = std::max(worst_abs, err.max_abs);
        worst_rel = std::max(worst_rel, err.rel_l2);
        if (!(err.rel_l2 < 1.0e-2f && err.max_abs < 0.10f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
    }

    double bytes = (double)((size_t)n_dim * k_dim + k_dim + n_dim) * 2.0;
    report_case("gemv_dense_r1_r4", all_ok, worst_abs, worst_rel, us_r1, bytes, 0.0, fails);
    CUDA_CHECK(cudaFree(d_w));
}

void run_exl3_qkv_deinterleave_r1_r4(const TestArgs& args, int& fails) {
    const int32_t k_dim = 1024;
    const int32_t head_dim = 128;
    const int32_t num_q_heads = 2;
    const int32_t q_n = num_q_heads * 2 * head_dim;  // 512
    const int32_t k_n = 256;
    const int32_t v_n = 256;
    const int32_t bpw = 4;
    const int32_t row_list[2] = {1, 4};

    Xorshift32 rng(0x9C70u);
    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };

    const size_t q_u32 = ((size_t)(k_dim >> 4) * (size_t)(q_n >> 4)) * (size_t)(8 * bpw);
    const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_q_tr(q_u32), h_k_tr(kv_u32), h_v_tr(kv_u32);
    exl3_ref::fill_rand_trellis(h_q_tr, rng);
    exl3_ref::fill_rand_trellis(h_k_tr, rng);
    exl3_ref::fill_rand_trellis(h_v_tr, rng);

    std::vector<half> h_q_suh, h_q_svh, h_k_suh, h_k_svh, h_v_suh, h_v_svh;
    make_signs(h_q_suh, k_dim, 1.0f); make_signs(h_q_svh, q_n, 0.25f);
    make_signs(h_k_suh, k_dim, 1.0f); make_signs(h_k_svh, k_n, 0.25f);
    make_signs(h_v_suh, k_dim, 1.0f); make_signs(h_v_svh, v_n, 0.25f);

    std::vector<float> h_qw, h_kw, h_vw;
    exl3_ref::dequant_exl3_cb0(h_q_tr.data(), k_dim, q_n, bpw, h_qw);
    exl3_ref::dequant_exl3_cb0(h_k_tr.data(), k_dim, k_n, bpw, h_kw);
    exl3_ref::dequant_exl3_cb0(h_v_tr.data(), k_dim, v_n, bpw, h_vw);

    uint32_t *d_q_tr = nullptr, *d_k_tr = nullptr, *d_v_tr = nullptr;
    half *d_q_suh = nullptr, *d_q_svh = nullptr;
    half *d_k_suh = nullptr, *d_k_svh = nullptr;
    half *d_v_suh = nullptr, *d_v_svh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_tr, q_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_k_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_svh, (size_t)q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_svh, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_svh, (size_t)v_n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q_tr, h_q_tr.data(), q_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_tr, h_k_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_tr, h_v_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_suh, h_q_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_svh, h_q_svh.data(), (size_t)q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_suh, h_k_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_svh, h_k_svh.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_suh, h_v_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_svh, h_v_svh.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_x((size_t)rows * k_dim);
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);

        std::vector<float> ref_qg, ref_k, ref_v;
        ref_exl3_had_f32(h_x, h_qw, h_q_suh, h_q_svh, rows, k_dim, q_n, ref_qg);
        ref_exl3_had_f32(h_x, h_kw, h_k_suh, h_k_svh, rows, k_dim, k_n, ref_k);
        ref_exl3_had_f32(h_x, h_vw, h_v_suh, h_v_svh, rows, k_dim, v_n, ref_v);

        const int32_t q_half_n = q_n / 2;
        std::vector<float> ref_q((size_t)rows * q_half_n), ref_g((size_t)rows * q_half_n);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < num_q_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref_q[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                        ref_qg[(size_t)r * q_n + (size_t)(2 * h) * head_dim + d];
                    ref_g[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                        ref_qg[(size_t)r * q_n + (size_t)(2 * h + 1) * head_dim + d];
                }
            }
        }

        half *d_x = nullptr, *d_q_out = nullptr, *d_g_out = nullptr, *d_k_out = nullptr, *d_v_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q_out, (size_t)rows * q_half_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_g_out, (size_t)rows * q_half_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k_out, (size_t)rows * k_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v_out, (size_t)rows * v_n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
                d_x,
                d_q_tr, d_q_suh, d_q_svh, d_q_out, d_g_out, q_n, bpw, head_dim,
                d_k_tr, d_k_suh, d_k_svh, d_k_out, k_n, bpw,
                d_v_tr, d_v_suh, d_v_svh, d_v_out, v_n, bpw,
                rows, k_dim, 0, nullptr));
        }, args.warmup, args.iters);
        if (rows == 1) us_r1 = us;

        std::vector<half> got_q((size_t)rows * q_half_n), got_g((size_t)rows * q_half_n);
        std::vector<half> got_k((size_t)rows * k_n), got_v((size_t)rows * v_n);
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q_out, got_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_g.data(), d_g_out, got_g.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_k.data(), d_k_out, got_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_v.data(), d_v_out, got_v.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats eq = compute_err_f16(got_q.data(), ref_q.data(), got_q.size());
        ErrStats eg = compute_err_f16(got_g.data(), ref_g.data(), got_g.size());
        ErrStats ek = compute_err_f16(got_k.data(), ref_k.data(), got_k.size());
        ErrStats ev = compute_err_f16(got_v.data(), ref_v.data(), got_v.size());
        float ma = std::max(std::max(eq.max_abs, eg.max_abs), std::max(ek.max_abs, ev.max_abs));
        float rl = std::max(std::max(eq.rel_l2, eg.rel_l2), std::max(ek.rel_l2, ev.rel_l2));
        worst_abs = std::max(worst_abs, ma);
        worst_rel = std::max(worst_rel, rl);
        if (!(rl < 3.0e-2f && ma < 0.30f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_q_out));
        CUDA_CHECK(cudaFree(d_g_out));
        CUDA_CHECK(cudaFree(d_k_out));
        CUDA_CHECK(cudaFree(d_v_out));
    }

    double bytes = (double)(q_u32 + kv_u32 * 2) * 4.0;
    report_case("exl3_qkv_deinterleave_r1_r4", all_ok, worst_abs, worst_rel, us_r1, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q_tr));
    CUDA_CHECK(cudaFree(d_k_tr));
    CUDA_CHECK(cudaFree(d_v_tr));
    CUDA_CHECK(cudaFree(d_q_suh)); CUDA_CHECK(cudaFree(d_q_svh));
    CUDA_CHECK(cudaFree(d_k_suh)); CUDA_CHECK(cudaFree(d_k_svh));
    CUDA_CHECK(cudaFree(d_v_suh)); CUDA_CHECK(cudaFree(d_v_svh));
}

void run_exl3_dual_r1_r4(const TestArgs& args, int& fails) {
    const int32_t k_dim = 1024;
    const int32_t n_a = 512;
    const int32_t n_b = 256;
    const int32_t bpw_a = 4;
    const int32_t bpw_b = 4;
    const int32_t row_list[2] = {1, 4};

    Xorshift32 rng(0xD0A1u);
    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };

    const size_t a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw_a);
    const size_t b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw_b);
    std::vector<uint32_t> h_a_tr(a_u32), h_b_tr(b_u32);
    exl3_ref::fill_rand_trellis(h_a_tr, rng);
    exl3_ref::fill_rand_trellis(h_b_tr, rng);

    std::vector<half> h_a_suh, h_a_svh, h_b_suh, h_b_svh;
    make_signs(h_a_suh, k_dim, 1.0f); make_signs(h_a_svh, n_a, 0.25f);
    make_signs(h_b_suh, k_dim, 1.0f); make_signs(h_b_svh, n_b, 0.25f);

    std::vector<float> h_wa, h_wb;
    exl3_ref::dequant_exl3_cb0(h_a_tr.data(), k_dim, n_a, bpw_a, h_wa);
    exl3_ref::dequant_exl3_cb0(h_b_tr.data(), k_dim, n_b, bpw_b, h_wb);

    uint32_t *d_a_tr = nullptr, *d_b_tr = nullptr;
    half *d_a_suh = nullptr, *d_a_svh = nullptr, *d_b_suh = nullptr, *d_b_svh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a_tr, a_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_tr, b_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_a_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_svh, (size_t)n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_svh, (size_t)n_b * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_a_tr, h_a_tr.data(), a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_tr, h_b_tr.data(), b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_suh, h_a_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_svh, h_a_svh.data(), (size_t)n_a * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_suh, h_b_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_svh, h_b_svh.data(), (size_t)n_b * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_x((size_t)rows * k_dim);
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);

        std::vector<float> ref_a, ref_b;
        ref_exl3_had_f32(h_x, h_wa, h_a_suh, h_a_svh, rows, k_dim, n_a, ref_a);
        ref_exl3_had_f32(h_x, h_wb, h_b_suh, h_b_svh, rows, k_dim, n_b, ref_b);

        half *d_x = nullptr, *d_ya = nullptr, *d_yb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * n_b * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_exl3_had_dual(
                d_x,
                d_a_tr, d_a_suh, d_a_svh, d_ya, n_a, bpw_a,
                d_b_tr, d_b_suh, d_b_svh, d_yb, n_b, bpw_b,
                rows, k_dim, 0, nullptr));
        }, args.warmup, args.iters);
        if (rows == 1) us_r1 = us;

        std::vector<half> got_a((size_t)rows * n_a), got_b((size_t)rows * n_b);
        CUDA_CHECK(cudaMemcpy(got_a.data(), d_ya, got_a.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_b.data(), d_yb, got_b.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats ea = compute_err_f16(got_a.data(), ref_a.data(), got_a.size());
        ErrStats eb = compute_err_f16(got_b.data(), ref_b.data(), got_b.size());
        float ma = std::max(ea.max_abs, eb.max_abs);
        float rl = std::max(ea.rel_l2, eb.rel_l2);
        worst_abs = std::max(worst_abs, ma);
        worst_rel = std::max(worst_rel, rl);
        if (!(rl < 3.0e-2f && ma < 0.30f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_ya));
        CUDA_CHECK(cudaFree(d_yb));
    }

    double bytes = (double)(a_u32 + b_u32) * 4.0;
    report_case("exl3_dual_r1_r4", all_ok, worst_abs, worst_rel, us_r1, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_a_tr)); CUDA_CHECK(cudaFree(d_b_tr));
    CUDA_CHECK(cudaFree(d_a_suh)); CUDA_CHECK(cudaFree(d_a_svh));
    CUDA_CHECK(cudaFree(d_b_suh)); CUDA_CHECK(cudaFree(d_b_svh));
}

void test_w26_w27_group_prerotate_dual_qkv(const TestArgs& args, int& fails) {
    (void)args;
    const int32_t k_dim = 512;
    const int32_t bpw = 4;
    const int32_t row_list[4] = {1, 4, 8, 16};

    Xorshift32 rng(0x2627A0u);
    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[(size_t)i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    bool all_ok = true;

    // Part A: distinct-suh es_gemv_exl3_had_dual (n_a=2048, n_b=2048 -> blocks_x >= 16)
    {
        const int32_t n_a = 2048;
        const int32_t n_b = 2048;
        const size_t a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw);
        const size_t b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw);
        std::vector<uint32_t> h_a_tr(a_u32), h_b_tr(b_u32);
        exl3_ref::fill_rand_trellis(h_a_tr, rng);
        exl3_ref::fill_rand_trellis(h_b_tr, rng);

        std::vector<half> h_a_suh, h_a_svh, h_b_suh, h_b_svh;
        make_signs(h_a_suh, k_dim, 1.0f); make_signs(h_a_svh, n_a, 0.25f);
        make_signs(h_b_suh, k_dim, 1.0f); make_signs(h_b_svh, n_b, 0.25f);
        // Ensure distinct suh values
        h_b_suh[0] = f32_to_f16(-f16_to_f32(h_a_suh[0]));

        std::vector<float> h_wa, h_wb;
        exl3_ref::dequant_exl3_cb0(h_a_tr.data(), k_dim, n_a, bpw, h_wa);
        exl3_ref::dequant_exl3_cb0(h_b_tr.data(), k_dim, n_b, bpw, h_wb);

        uint32_t *d_a_tr = nullptr, *d_b_tr = nullptr;
        half *d_a_suh = nullptr, *d_a_svh = nullptr, *d_b_suh = nullptr, *d_b_svh = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a_tr, a_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_b_tr, b_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_a_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_a_svh, (size_t)n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b_svh, (size_t)n_b * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_a_tr, h_a_tr.data(), a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b_tr, h_b_tr.data(), b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_suh, h_a_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_svh, h_a_svh.data(), (size_t)n_a * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b_suh, h_b_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b_svh, h_b_svh.data(), (size_t)n_b * sizeof(half), cudaMemcpyHostToDevice));

        for (int ri = 0; ri < 4; ++ri) {
            const int32_t rows = row_list[ri];
            std::vector<half> h_x((size_t)rows * k_dim);
            fill_rand_f16(h_x, rng, -0.35f, 0.35f);

            std::vector<float> ref_a, ref_b;
            ref_exl3_had_f32(h_x, h_wa, h_a_suh, h_a_svh, rows, k_dim, n_a, ref_a);
            ref_exl3_had_f32(h_x, h_wb, h_b_suh, h_b_svh, rows, k_dim, n_b, ref_b);

            half *d_x = nullptr, *d_ya = nullptr, *d_yb = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * n_a * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * n_b * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

            // Eager run
            CUDA_CHECK(cudaMemset(d_ya, 0, (size_t)rows * n_a * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_yb, 0, (size_t)rows * n_b * sizeof(half)));
            ES_CHECK(es_gemv_exl3_had_dual(
                d_x,
                d_a_tr, d_a_suh, d_a_svh, d_ya, n_a, bpw,
                d_b_tr, d_b_suh, d_b_svh, d_yb, n_b, bpw,
                rows, k_dim, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> got_a((size_t)rows * n_a), got_b((size_t)rows * n_b);
            CUDA_CHECK(cudaMemcpy(got_a.data(), d_ya, got_a.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_b.data(), d_yb, got_b.size() * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats ea = compute_err_f16(got_a.data(), ref_a.data(), got_a.size());
            ErrStats eb = compute_err_f16(got_b.data(), ref_b.data(), got_b.size());
            worst_abs = std::max(worst_abs, std::max(ea.max_abs, eb.max_abs));
            worst_rel = std::max(worst_rel, std::max(ea.rel_l2, eb.rel_l2));
            if (!(ea.rel_l2 < 3.0e-2f && ea.max_abs < 0.30f && eb.rel_l2 < 3.0e-2f && eb.max_abs < 0.30f)) {
                all_ok = false;
            }

            // CUDA Graph capture & 5x replay
            CUDA_CHECK(cudaMemset(d_ya, 0, (size_t)rows * n_a * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_yb, 0, (size_t)rows * n_b * sizeof(half)));
            cudaStream_t gstream = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
            ES_CHECK(es_gemv_exl3_had_dual(
                d_x,
                d_a_tr, d_a_suh, d_a_svh, d_ya, n_a, bpw,
                d_b_tr, d_b_suh, d_b_svh, d_yb, n_b, bpw,
                rows, k_dim, 0, reinterpret_cast<es_stream_t>(gstream)));
            CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 5; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(exec, gstream));
            }
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(gstream));

            CUDA_CHECK(cudaMemcpy(got_a.data(), d_ya, got_a.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_b.data(), d_yb, got_b.size() * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats eag = compute_err_f16(got_a.data(), ref_a.data(), got_a.size());
            ErrStats ebg = compute_err_f16(got_b.data(), ref_b.data(), got_b.size());
            worst_abs = std::max(worst_abs, std::max(eag.max_abs, ebg.max_abs));
            worst_rel = std::max(worst_rel, std::max(eag.rel_l2, ebg.rel_l2));
            if (!(eag.rel_l2 < 3.0e-2f && eag.max_abs < 0.30f && ebg.rel_l2 < 3.0e-2f && ebg.max_abs < 0.30f)) {
                all_ok = false;
            }

            CUDA_CHECK(cudaFree(d_x));
            CUDA_CHECK(cudaFree(d_ya));
            CUDA_CHECK(cudaFree(d_yb));
        }

        CUDA_CHECK(cudaFree(d_a_tr)); CUDA_CHECK(cudaFree(d_b_tr));
        CUDA_CHECK(cudaFree(d_a_suh)); CUDA_CHECK(cudaFree(d_a_svh));
        CUDA_CHECK(cudaFree(d_b_suh)); CUDA_CHECK(cudaFree(d_b_svh));
    }

    // Part B: distinct-suh es_gemv_exl3_had_qkv_deinterleave (q_n=2048, k_n=1024, v_n=1024 -> blocks_x >= 16)
    {
        const int32_t head_dim = 128;
        const int32_t num_q_heads = 8;
        const int32_t q_n = num_q_heads * 2 * head_dim;  // 2048
        const int32_t k_n = 1024;
        const int32_t v_n = 1024;
        const size_t q_u32 = ((size_t)(k_dim >> 4) * (size_t)(q_n >> 4)) * (size_t)(8 * bpw);
        const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
        std::vector<uint32_t> h_q_tr(q_u32), h_k_tr(kv_u32), h_v_tr(kv_u32);
        exl3_ref::fill_rand_trellis(h_q_tr, rng);
        exl3_ref::fill_rand_trellis(h_k_tr, rng);
        exl3_ref::fill_rand_trellis(h_v_tr, rng);

        std::vector<half> h_q_suh, h_q_svh, h_k_suh, h_k_svh, h_v_suh, h_v_svh;
        make_signs(h_q_suh, k_dim, 1.0f); make_signs(h_q_svh, q_n, 0.25f);
        make_signs(h_k_suh, k_dim, 1.0f); make_signs(h_k_svh, k_n, 0.25f);
        make_signs(h_v_suh, k_dim, 1.0f); make_signs(h_v_svh, v_n, 0.25f);
        // Ensure distinct suh values across Q, K, V
        h_k_suh[0] = f32_to_f16(-f16_to_f32(h_q_suh[0]));
        h_v_suh[1] = f32_to_f16(-f16_to_f32(h_k_suh[1]));

        std::vector<float> h_qw, h_kw, h_vw;
        exl3_ref::dequant_exl3_cb0(h_q_tr.data(), k_dim, q_n, bpw, h_qw);
        exl3_ref::dequant_exl3_cb0(h_k_tr.data(), k_dim, k_n, bpw, h_kw);
        exl3_ref::dequant_exl3_cb0(h_v_tr.data(), k_dim, v_n, bpw, h_vw);

        uint32_t *d_q_tr = nullptr, *d_k_tr = nullptr, *d_v_tr = nullptr;
        half *d_q_suh = nullptr, *d_q_svh = nullptr;
        half *d_k_suh = nullptr, *d_k_svh = nullptr;
        half *d_v_suh = nullptr, *d_v_svh = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q_tr, q_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_k_tr, kv_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_v_tr, kv_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_q_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q_svh, (size_t)q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k_svh, (size_t)k_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v_suh, (size_t)k_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v_svh, (size_t)v_n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_q_tr, h_q_tr.data(), q_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_tr, h_k_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_tr, h_v_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_suh, h_q_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_svh, h_q_svh.data(), (size_t)q_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_suh, h_k_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_svh, h_k_svh.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_suh, h_v_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_svh, h_v_svh.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

        const int32_t q_half_n = q_n / 2;
        for (int ri = 0; ri < 4; ++ri) {
            const int32_t rows = row_list[ri];
            std::vector<half> h_x((size_t)rows * k_dim);
            fill_rand_f16(h_x, rng, -0.35f, 0.35f);

            std::vector<float> ref_qg, ref_k, ref_v;
            ref_exl3_had_f32(h_x, h_qw, h_q_suh, h_q_svh, rows, k_dim, q_n, ref_qg);
            ref_exl3_had_f32(h_x, h_kw, h_k_suh, h_k_svh, rows, k_dim, k_n, ref_k);
            ref_exl3_had_f32(h_x, h_vw, h_v_suh, h_v_svh, rows, k_dim, v_n, ref_v);

            std::vector<float> ref_q((size_t)rows * q_half_n), ref_g((size_t)rows * q_half_n);
            for (int32_t r = 0; r < rows; ++r) {
                for (int32_t h = 0; h < num_q_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        ref_q[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                            ref_qg[(size_t)r * q_n + (size_t)(2 * h) * head_dim + d];
                        ref_g[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                            ref_qg[(size_t)r * q_n + (size_t)(2 * h + 1) * head_dim + d];
                    }
                }
            }

            half *d_x = nullptr, *d_q_out = nullptr, *d_g_out = nullptr, *d_k_out = nullptr, *d_v_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_q_out, (size_t)rows * q_half_n * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_g_out, (size_t)rows * q_half_n * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_k_out, (size_t)rows * k_n * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_v_out, (size_t)rows * v_n * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

            auto check_outputs = [&]() {
                std::vector<half> got_q((size_t)rows * q_half_n), got_g((size_t)rows * q_half_n);
                std::vector<half> got_k((size_t)rows * k_n), got_v((size_t)rows * v_n);
                CUDA_CHECK(cudaMemcpy(got_q.data(), d_q_out, got_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_g.data(), d_g_out, got_g.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_k.data(), d_k_out, got_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_v.data(), d_v_out, got_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
                ErrStats eq = compute_err_f16(got_q.data(), ref_q.data(), got_q.size());
                ErrStats eg = compute_err_f16(got_g.data(), ref_g.data(), got_g.size());
                ErrStats ek = compute_err_f16(got_k.data(), ref_k.data(), got_k.size());
                ErrStats ev = compute_err_f16(got_v.data(), ref_v.data(), got_v.size());
                float ma = std::max(std::max(eq.max_abs, eg.max_abs), std::max(ek.max_abs, ev.max_abs));
                float rl = std::max(std::max(eq.rel_l2, eg.rel_l2), std::max(ek.rel_l2, ev.rel_l2));
                worst_abs = std::max(worst_abs, ma);
                worst_rel = std::max(worst_rel, rl);
                if (!(rl < 3.0e-2f && ma < 0.30f)) all_ok = false;
            };

            // Eager run
            CUDA_CHECK(cudaMemset(d_q_out, 0, (size_t)rows * q_half_n * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_g_out, 0, (size_t)rows * q_half_n * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_k_out, 0, (size_t)rows * k_n * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_v_out, 0, (size_t)rows * v_n * sizeof(half)));
            ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
                d_x,
                d_q_tr, d_q_suh, d_q_svh, d_q_out, d_g_out, q_n, bpw, head_dim,
                d_k_tr, d_k_suh, d_k_svh, d_k_out, k_n, bpw,
                d_v_tr, d_v_suh, d_v_svh, d_v_out, v_n, bpw,
                rows, k_dim, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            check_outputs();

            // CUDA Graph capture & 5x replay
            CUDA_CHECK(cudaMemset(d_q_out, 0, (size_t)rows * q_half_n * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_g_out, 0, (size_t)rows * q_half_n * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_k_out, 0, (size_t)rows * k_n * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_v_out, 0, (size_t)rows * v_n * sizeof(half)));
            cudaStream_t gstream = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
            ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
                d_x,
                d_q_tr, d_q_suh, d_q_svh, d_q_out, d_g_out, q_n, bpw, head_dim,
                d_k_tr, d_k_suh, d_k_svh, d_k_out, k_n, bpw,
                d_v_tr, d_v_suh, d_v_svh, d_v_out, v_n, bpw,
                rows, k_dim, 0, reinterpret_cast<es_stream_t>(gstream)));
            CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 5; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(exec, gstream));
            }
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(gstream));
            check_outputs();

            CUDA_CHECK(cudaFree(d_x));
            CUDA_CHECK(cudaFree(d_q_out));
            CUDA_CHECK(cudaFree(d_g_out));
            CUDA_CHECK(cudaFree(d_k_out));
            CUDA_CHECK(cudaFree(d_v_out));
        }

        CUDA_CHECK(cudaFree(d_q_tr));
        CUDA_CHECK(cudaFree(d_k_tr));
        CUDA_CHECK(cudaFree(d_v_tr));
        CUDA_CHECK(cudaFree(d_q_suh)); CUDA_CHECK(cudaFree(d_q_svh));
        CUDA_CHECK(cudaFree(d_k_suh)); CUDA_CHECK(cudaFree(d_k_svh));
        CUDA_CHECK(cudaFree(d_v_suh)); CUDA_CHECK(cudaFree(d_v_svh));
    }

    report_case("w26_w27_group_prerotate_dual_qkv", all_ok, worst_abs, worst_rel, 0.0f, 0.0, 0.0, fails);
}

void run_mtp_shortlist_r1(const TestArgs& args, int& fails) {
    const int32_t k_dim = 1024;
    const int32_t n_dim = 4096;
    const int32_t bpw = 4;
    const int32_t nb = n_dim >> 7;  // 32 blocks of 128 tokens
    const int32_t num_hot = 8;
    const int32_t target_blk = 17;

    Xorshift32 rng(0x5407u);
    std::vector<half> h_suh((size_t)k_dim), h_svh((size_t)n_dim);
    for (int32_t i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int32_t i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
    // Boost one token in target_blk so argmax is uniquely in target_blk.
    h_svh[(size_t)target_blk * 128 + 37] = f32_to_f16(8.0f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_proto = nullptr;
    uint32_t* d_tr = nullptr;
    uint16_t *d_pinned = nullptr, *d_hot = nullptr;
    int32_t *d_tok_full = nullptr, *d_tok_short = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_proto, (size_t)nb * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pinned, 2 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_hot, (size_t)num_hot * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_full, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_short, sizeof(int32_t)));

    const uint16_t h_pinned[2] = {0u, 1u};
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pinned, h_pinned, sizeof(h_pinned), cudaMemcpyHostToDevice));

    ES_CHECK(es_mtp_build_block_prototypes_exl3_f16(d_tr, d_suh, d_svh, d_proto, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Build x aligned with target_blk's prototype so target_blk is guaranteed in top-k hot blocks.
    std::vector<half> h_proto_tgt((size_t)k_dim);
    CUDA_CHECK(cudaMemcpy(h_proto_tgt.data(), d_proto + (size_t)target_blk * k_dim,
                          (size_t)k_dim * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<half> h_x((size_t)k_dim);
    for (int32_t i = 0; i < k_dim; ++i) {
        h_x[i] = f32_to_f16(f16_to_f32(h_proto_tgt[i]) + rng.next_f32(-0.02f, 0.02f));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_full, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_mtp_select_hot_blocks_f16(d_x, d_proto, d_pinned, 2, d_hot, num_hot, nb, k_dim, nullptr));
        ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_short, k_dim, n_dim, bpw, 0, d_hot, num_hot, nullptr));
    }, args.warmup, args.iters);

    std::vector<uint16_t> h_hot((size_t)num_hot);
    int32_t tok_full = -1, tok_short = -2;
    CUDA_CHECK(cudaMemcpy(h_hot.data(), d_hot, (size_t)num_hot * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tok_full, d_tok_full, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tok_short, d_tok_short, sizeof(int32_t), cudaMemcpyDeviceToHost));

    bool has_p0 = false, has_p1 = false, has_tgt = false, valid_unique = true;
    for (int32_t i = 0; i < num_hot; ++i) {
        if (h_hot[i] >= (uint16_t)nb) valid_unique = false;
        if (h_hot[i] == 0u) has_p0 = true;
        if (h_hot[i] == 1u) has_p1 = true;
        if (h_hot[i] == (uint16_t)target_blk) has_tgt = true;
        for (int32_t j = i + 1; j < num_hot; ++j) {
            if (h_hot[i] == h_hot[j]) valid_unique = false;
        }
    }
    bool pass = valid_unique && has_p0 && has_p1 && has_tgt && (tok_short == tok_full);
    double bytes = (double)nb * (double)k_dim * 2.0 + (double)num_hot * (double)(k_dim * 128 * bpw) / 8.0;
    report_case("mtp_shortlist_r1", pass, pass ? 0.0f : (float)std::abs(tok_short - tok_full), 0.0f, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_tr)); CUDA_CHECK(cudaFree(d_proto));
    CUDA_CHECK(cudaFree(d_pinned)); CUDA_CHECK(cudaFree(d_hot));
    CUDA_CHECK(cudaFree(d_tok_full)); CUDA_CHECK(cudaFree(d_tok_short));
}

void run_exl3_decode_determinism_and_nan_poison(int& fails) {
    const int32_t k_dim = 1024;
    const int32_t head_dim = 128;
    const int32_t num_q_heads = 2;
    const int32_t q_n = num_q_heads * 2 * head_dim;  // 512
    const int32_t q_half_n = q_n / 2;                // 256
    const int32_t k_n = 256;
    const int32_t v_n = 256;
    const int32_t bpw = 4;
    const int32_t rows = 1;
    constexpr int kRuns = 10;

    Xorshift32 rng(0xDE7E01u);
    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };
    auto poison_f16 = [&](half* d_ptr, size_t n, bool verify_landed) -> bool {
        std::vector<uint16_t> h_nan(n, 0x7E00u);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        half probe;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(half), cudaMemcpyDeviceToHost));
        return std::isnan(f16_to_f32(probe));
    };
    auto has_nan_or_inf = [&](const std::vector<half>& v) -> bool {
        for (half h : v) {
            float f = f16_to_f32(h);
            if (std::isnan(f) || std::isinf(f)) return true;
        }
        return false;
    };

    std::vector<half> h_x((size_t)rows * k_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);

    const size_t q_u32 = ((size_t)(k_dim >> 4) * (size_t)(q_n >> 4)) * (size_t)(8 * bpw);
    const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_q_tr(q_u32), h_k_tr(kv_u32), h_v_tr(kv_u32);
    exl3_ref::fill_rand_trellis(h_q_tr, rng);
    exl3_ref::fill_rand_trellis(h_k_tr, rng);
    exl3_ref::fill_rand_trellis(h_v_tr, rng);

    std::vector<half> h_q_suh, h_q_svh, h_k_suh, h_k_svh, h_v_suh, h_v_svh;
    make_signs(h_q_suh, k_dim, 1.0f); make_signs(h_q_svh, q_n, 0.25f);
    make_signs(h_k_suh, k_dim, 1.0f); make_signs(h_k_svh, k_n, 0.25f);
    make_signs(h_v_suh, k_dim, 1.0f); make_signs(h_v_svh, v_n, 0.25f);

    uint32_t *d_q_tr = nullptr, *d_k_tr = nullptr, *d_v_tr = nullptr;
    half *d_x = nullptr, *d_wx = nullptr;
    half *d_q_suh = nullptr, *d_q_svh = nullptr;
    half *d_k_suh = nullptr, *d_k_svh = nullptr;
    half *d_v_suh = nullptr, *d_v_svh = nullptr;
    half *d_qg_sep = nullptr, *d_k_sep = nullptr, *d_v_sep = nullptr;
    half *d_q_out = nullptr, *d_g_out = nullptr, *d_k_out = nullptr, *d_v_out = nullptr;
    half *d_ya = nullptr, *d_yb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_tr, q_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_k_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_svh, (size_t)q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_svh, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_svh, (size_t)v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qg_sep, (size_t)rows * q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_sep, (size_t)rows * k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_sep, (size_t)rows * v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_out, (size_t)rows * q_half_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g_out, (size_t)rows * q_half_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_out, (size_t)rows * k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_out, (size_t)rows * v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * k_n * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_tr, h_q_tr.data(), q_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_tr, h_k_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_tr, h_v_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_suh, h_q_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_svh, h_q_svh.data(), (size_t)q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_suh, h_k_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_svh, h_k_svh.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_suh, h_v_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_svh, h_v_svh.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

    bool ok = true;

    // 1. es_gemv_exl3_had: 10-run bit-exact determinism + NaN poison
    std::vector<half> ref_qg_sep((size_t)rows * q_n), cur_qg((size_t)rows * q_n);
    for (int run = 0; run < kRuns; ++run) {
        if (!poison_f16(d_wx, h_x.size(), run == 0)) ok = false;
        if (!poison_f16(d_qg_sep, ref_qg_sep.size(), run == 0)) ok = false;
        ES_CHECK(es_gemv_exl3_had(d_x, d_q_tr, d_q_suh, d_q_svh, d_wx, d_qg_sep, rows, k_dim, q_n, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_qg.data(), d_qg_sep, cur_qg.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (has_nan_or_inf(cur_qg)) ok = false;
        if (run == 0) {
            ref_qg_sep = cur_qg;
        } else if (std::memcmp(cur_qg.data(), ref_qg_sep.data(), cur_qg.size() * sizeof(half)) != 0) {
            ok = false;
        }
    }
    // Separate K and V calls for cross-path equivalence vs es_gemv_exl3_had_qkv_deinterleave.
    if (!poison_f16(d_wx, h_x.size(), false) || !poison_f16(d_k_sep, (size_t)rows * k_n, true)) ok = false;
    ES_CHECK(es_gemv_exl3_had(d_x, d_k_tr, d_k_suh, d_k_svh, d_wx, d_k_sep, rows, k_dim, k_n, bpw, 0, nullptr));
    if (!poison_f16(d_wx, h_x.size(), false) || !poison_f16(d_v_sep, (size_t)rows * v_n, true)) ok = false;
    ES_CHECK(es_gemv_exl3_had(d_x, d_v_tr, d_v_suh, d_v_svh, d_wx, d_v_sep, rows, k_dim, v_n, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> ref_k_sep((size_t)rows * k_n), ref_v_sep((size_t)rows * v_n);
    CUDA_CHECK(cudaMemcpy(ref_k_sep.data(), d_k_sep, ref_k_sep.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_v_sep.data(), d_v_sep, ref_v_sep.size() * sizeof(half), cudaMemcpyDeviceToHost));
    if (has_nan_or_inf(ref_k_sep) || has_nan_or_inf(ref_v_sep)) ok = false;

    // 2. es_gemv_exl3_had_qkv_deinterleave: 10-run bit-exact determinism + NaN poison
    std::vector<half> ref_q((size_t)rows * q_half_n), ref_g((size_t)rows * q_half_n);
    std::vector<half> ref_k((size_t)rows * k_n), ref_v((size_t)rows * v_n);
    std::vector<half> cur_q(ref_q.size()), cur_g(ref_g.size()), cur_k(ref_k.size()), cur_v(ref_v.size());
    for (int run = 0; run < kRuns; ++run) {
        if (!poison_f16(d_q_out, cur_q.size(), run == 0)) ok = false;
        if (!poison_f16(d_g_out, cur_g.size(), run == 0)) ok = false;
        if (!poison_f16(d_k_out, cur_k.size(), run == 0)) ok = false;
        if (!poison_f16(d_v_out, cur_v.size(), run == 0)) ok = false;
        ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
            d_x,
            d_q_tr, d_q_suh, d_q_svh, d_q_out, d_g_out, q_n, bpw, head_dim,
            d_k_tr, d_k_suh, d_k_svh, d_k_out, k_n, bpw,
            d_v_tr, d_v_suh, d_v_svh, d_v_out, v_n, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_q.data(), d_q_out, cur_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_g.data(), d_g_out, cur_g.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_k.data(), d_k_out, cur_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_v.data(), d_v_out, cur_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (has_nan_or_inf(cur_q) || has_nan_or_inf(cur_g) || has_nan_or_inf(cur_k) || has_nan_or_inf(cur_v)) {
            ok = false;
        }
        if (run == 0) {
            ref_q = cur_q;
            ref_g = cur_g;
            ref_k = cur_k;
            ref_v = cur_v;
        } else if (std::memcmp(cur_q.data(), ref_q.data(), cur_q.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_g.data(), ref_g.data(), cur_g.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_k.data(), ref_k.data(), cur_k.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_v.data(), ref_v.data(), cur_v.size() * sizeof(half)) != 0) {
            ok = false;
        }
    }

    // Cross-path equivalence: qkv_deinterleave vs 3 separate es_gemv_exl3_had calls (<= 5e-3)
    float max_xerr = 0.0f;
    for (int32_t h = 0; h < num_q_heads; ++h) {
        for (int32_t d = 0; d < head_dim; ++d) {
            float dq = std::fabs(f16_to_f32(ref_q[(size_t)h * head_dim + d]) -
                                 f16_to_f32(ref_qg_sep[(size_t)(2 * h) * head_dim + d]));
            float dg = std::fabs(f16_to_f32(ref_g[(size_t)h * head_dim + d]) -
                                 f16_to_f32(ref_qg_sep[(size_t)(2 * h + 1) * head_dim + d]));
            max_xerr = std::max(max_xerr, std::max(dq, dg));
        }
    }
    for (int32_t i = 0; i < k_n; ++i) {
        max_xerr = std::max(max_xerr, std::fabs(f16_to_f32(ref_k[i]) - f16_to_f32(ref_k_sep[i])));
    }
    for (int32_t i = 0; i < v_n; ++i) {
        max_xerr = std::max(max_xerr, std::fabs(f16_to_f32(ref_v[i]) - f16_to_f32(ref_v_sep[i])));
    }
    if (max_xerr > 5.0e-3f) ok = false;

    // 3. es_gemv_exl3_had_dual: 10-run bit-exact determinism + NaN poison
    std::vector<half> ref_ya((size_t)rows * q_n), ref_yb((size_t)rows * k_n);
    std::vector<half> cur_ya(ref_ya.size()), cur_yb(ref_yb.size());
    for (int run = 0; run < kRuns; ++run) {
        if (!poison_f16(d_ya, cur_ya.size(), run == 0)) ok = false;
        if (!poison_f16(d_yb, cur_yb.size(), run == 0)) ok = false;
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x,
            d_q_tr, d_q_suh, d_q_svh, d_ya, q_n, bpw,
            d_k_tr, d_k_suh, d_k_svh, d_yb, k_n, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_ya.data(), d_ya, cur_ya.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_yb.data(), d_yb, cur_yb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (has_nan_or_inf(cur_ya) || has_nan_or_inf(cur_yb)) ok = false;
        if (run == 0) {
            ref_ya = cur_ya; ref_yb = cur_yb;
        } else if (std::memcmp(cur_ya.data(), ref_ya.data(), cur_ya.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_yb.data(), ref_yb.data(), cur_yb.size() * sizeof(half)) != 0) {
            ok = false;
        }
    }

    report_case("exl3_decode_determinism_and_nan_poison", ok, max_xerr, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_q_tr));
    CUDA_CHECK(cudaFree(d_k_tr));
    CUDA_CHECK(cudaFree(d_v_tr));
    CUDA_CHECK(cudaFree(d_q_suh)); CUDA_CHECK(cudaFree(d_q_svh));
    CUDA_CHECK(cudaFree(d_k_suh)); CUDA_CHECK(cudaFree(d_k_svh));
    CUDA_CHECK(cudaFree(d_v_suh)); CUDA_CHECK(cudaFree(d_v_svh));
    CUDA_CHECK(cudaFree(d_qg_sep));
    CUDA_CHECK(cudaFree(d_k_sep));
    CUDA_CHECK(cudaFree(d_v_sep));
    CUDA_CHECK(cudaFree(d_q_out)); CUDA_CHECK(cudaFree(d_g_out));
    CUDA_CHECK(cudaFree(d_k_out)); CUDA_CHECK(cudaFree(d_v_out));
    CUDA_CHECK(cudaFree(d_ya)); CUDA_CHECK(cudaFree(d_yb));
}

// Regression test for single-row (rows=1) split-K (num_sk >= 4) arrival-order
// non-associativity in gemv_exl3_wide.cu, gemv_exl3_dual.cu, and gemv_exl3_qkv.cu.

void run_exl3_law33_sabotage_and_canaries(int& fails) {
    constexpr int32_t rows = 2, k_dim = 512, n_dim = 256, bpw = 4;
    const size_t t_u32 = static_cast<size_t>(k_dim >> 4) * static_cast<size_t>(n_dim >> 4) * static_cast<size_t>(8 * bpw);
    Xorshift32 rng(0x5AB01A6Eu);
    std::vector<half> h_x((size_t)rows * k_dim), h_suh(k_dim), h_svh(n_dim);
    std::vector<uint32_t> h_t(t_u32);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_suh, rng, -1.0f, 1.0f);
    fill_rand_f16(h_svh, rng, -1.0f, 1.0f);
    exl3_ref::fill_rand_trellis(h_t, rng);

    law33::GuardedBuf<half> g_x(h_x.size()), g_suh(h_suh.size()), g_svh(h_svh.size());
    law33::GuardedBuf<half> g_work(h_x.size()), g_y((size_t)rows * n_dim);
    law33::GuardedBuf<uint32_t> g_t(h_t.size());
    g_x.upload(h_x);
    g_suh.upload(h_suh);
    g_svh.upload(h_svh);
    g_t.upload(h_t);
    g_work.poison_and_verify(0x1); g_y.poison_and_verify(0x2);

    ES_CHECK(es_gemv_exl3_had(g_x.cptr(), g_t.cptr(), g_suh.cptr(), g_svh.cptr(),
                              g_work.ptr(), g_y.ptr(), rows, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool guard_ok = g_x.verify_canaries("exl3_x") && g_y.verify_canaries("exl3_y") &&
                          g_work.verify_canaries("exl3_work") && g_t.verify_canaries("exl3_t");
    std::vector<half> h_clean = g_y.download();
    std::vector<uint32_t> h_t_sab = h_t;
    h_t_sab[0] ^= 0x0F0F0F0Fu;
    g_t.upload(h_t_sab);
    g_y.poison_and_verify(0x3);
    ES_CHECK(es_gemv_exl3_had(g_x.cptr(), g_t.cptr(), g_suh.cptr(), g_svh.cptr(),
                              g_work.ptr(), g_y.ptr(), rows, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_sab = g_y.download();
    const bool sab_ok = (std::memcmp(h_clean.data(), h_sab.data(), h_clean.size() * sizeof(half)) != 0);
    report_case("exl3_law33_poison_sabotage_red", guard_ok && sab_ok,
                (guard_ok && sab_ok) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    law33::run_canary_self_test(fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_exl3_dual_qkv_decode (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_exl3_decode_determinism_and_nan_poison(fails);
    run_gemv_dense_r1_r4(args, fails);
    run_exl3_qkv_deinterleave_r1_r4(args, fails);
    run_exl3_dual_r1_r4(args, fails);
    test_w26_w27_group_prerotate_dual_qkv(args, fails);
    run_mtp_shortlist_r1(args, fails);
    run_exl3_law33_sabotage_and_canaries(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
