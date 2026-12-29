// Scope: EXL3 split-K bit-exact determinism, MoE multi-row deadzone parity, and MMA-Z r1 graph parity.
// Targets: es_gemv_exl3_had, es_moe_experts_exl3_mixed, es_gemv_exl3_had_dual graph capture.
// Invariants: bit-exact DET20 split-K, deadzone parity, NaN poison guards, HBM roofline, and sabotage RED arm.
#include "es_kernels/gemv.h"
#include "es_kernels/moe.h"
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

void run_exl3_gemv_r1_splitk_bit_exact_det20(int& fails) {
    constexpr int kRuns = 20;
    const int32_t rows = 1, k_dim = 2048;
    const int32_t n_a = 8192, n_b = 6144;
    const int32_t q_n = 8192, k_n = 1024, v_n = 1024, head_dim = 256, bpw = 4;
    Xorshift32 rng(0x5B17C4u);

    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };

    std::vector<half> h_x((size_t)k_dim);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);

    const size_t a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw);
    const size_t b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw);
    const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_a_tr(a_u32), h_b_tr(b_u32), h_k_tr(kv_u32), h_v_tr(kv_u32);
    exl3_ref::fill_rand_trellis(h_a_tr, rng);
    exl3_ref::fill_rand_trellis(h_b_tr, rng);
    exl3_ref::fill_rand_trellis(h_k_tr, rng);
    exl3_ref::fill_rand_trellis(h_v_tr, rng);

    std::vector<half> h_suh_a, h_svh_a, h_suh_b, h_svh_b, h_suh_k, h_svh_k, h_suh_v, h_svh_v;
    make_signs(h_suh_a, k_dim, 1.0f); make_signs(h_svh_a, n_a, 0.25f);
    make_signs(h_suh_b, k_dim, 1.0f); make_signs(h_svh_b, n_b, 0.25f);
    make_signs(h_suh_k, k_dim, 1.0f); make_signs(h_svh_k, k_n, 0.25f);
    make_signs(h_suh_v, k_dim, 1.0f); make_signs(h_svh_v, v_n, 0.25f);

    uint32_t *d_a_tr = nullptr, *d_b_tr = nullptr, *d_k_tr = nullptr, *d_v_tr = nullptr;
    half *d_x = nullptr, *d_wx = nullptr;
    half *d_suh_a = nullptr, *d_svh_a = nullptr, *d_suh_b = nullptr, *d_svh_b = nullptr;
    half *d_suh_k = nullptr, *d_svh_k = nullptr, *d_suh_v = nullptr, *d_svh_v = nullptr;
    half *d_ya = nullptr, *d_yb = nullptr, *d_q = nullptr, *d_g = nullptr, *d_k = nullptr, *d_v = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_tr, a_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_tr, b_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_k_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_suh_a, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_a, (size_t)n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh_b, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_b, (size_t)n_b * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh_k, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_k, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh_v, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_v, (size_t)v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ya, (size_t)n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_yb, (size_t)n_b * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)(q_n / 2) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g, (size_t)(q_n / 2) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, (size_t)v_n * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_tr, h_a_tr.data(), a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_tr, h_b_tr.data(), b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_tr, h_k_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_tr, h_v_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_a, h_suh_a.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_a, h_svh_a.data(), (size_t)n_a * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_b, h_suh_b.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_b, h_svh_b.data(), (size_t)n_b * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_k, h_suh_k.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_k, h_svh_k.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_v, h_suh_v.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_v, h_svh_v.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<half> ref_w((size_t)n_a), cur_w((size_t)n_a);
    std::vector<half> ref_da((size_t)n_a), cur_da((size_t)n_a), ref_db((size_t)n_b), cur_db((size_t)n_b);
    std::vector<half> ref_q((size_t)(q_n / 2)), cur_q((size_t)(q_n / 2));
    std::vector<half> ref_g((size_t)(q_n / 2)), cur_g((size_t)(q_n / 2));
    std::vector<half> ref_k((size_t)k_n), cur_k((size_t)k_n), ref_v((size_t)v_n), cur_v((size_t)v_n);

    for (int run = 0; run < kRuns; ++run) {
        CUDA_CHECK(cudaMemset(d_ya, 0x7E, (size_t)n_a * sizeof(half)));
        ES_CHECK(es_gemv_exl3_had(d_x, d_a_tr, d_suh_a, d_svh_a, d_wx, d_ya, rows, k_dim, n_a, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_w.data(), d_ya, (size_t)n_a * sizeof(half), cudaMemcpyDeviceToHost));
        if (run == 0) ref_w = cur_w;
        else if (std::memcmp(ref_w.data(), cur_w.data(), (size_t)n_a * sizeof(half)) != 0) ok = false;

        CUDA_CHECK(cudaMemset(d_ya, 0x7E, (size_t)n_a * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_yb, 0x7E, (size_t)n_b * sizeof(half)));
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x, d_a_tr, d_suh_a, d_svh_a, d_ya, n_a, bpw,
            d_b_tr, d_suh_b, d_svh_b, d_yb, n_b, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_da.data(), d_ya, (size_t)n_a * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_db.data(), d_yb, (size_t)n_b * sizeof(half), cudaMemcpyDeviceToHost));
        if (run == 0) { ref_da = cur_da; ref_db = cur_db; }
        else if (std::memcmp(ref_da.data(), cur_da.data(), (size_t)n_a * sizeof(half)) != 0 ||
                 std::memcmp(ref_db.data(), cur_db.data(), (size_t)n_b * sizeof(half)) != 0) ok = false;

        CUDA_CHECK(cudaMemset(d_q, 0x7E, (size_t)(q_n / 2) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_g, 0x7E, (size_t)(q_n / 2) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_k, 0x7E, (size_t)k_n * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_v, 0x7E, (size_t)v_n * sizeof(half)));
        ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
            d_x,
            d_a_tr, d_suh_a, d_svh_a, d_q, d_g, q_n, bpw, head_dim,
            d_k_tr, d_suh_k, d_svh_k, d_k, k_n, bpw,
            d_v_tr, d_suh_v, d_svh_v, d_v, v_n, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_q.data(), d_q, (size_t)(q_n / 2) * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_g.data(), d_g, (size_t)(q_n / 2) * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_k.data(), d_k, (size_t)k_n * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_v.data(), d_v, (size_t)v_n * sizeof(half), cudaMemcpyDeviceToHost));
        if (run == 0) {
            ref_q = cur_q;
            ref_g = cur_g;
            ref_k = cur_k;
            ref_v = cur_v;
        }
        else if (std::memcmp(ref_q.data(), cur_q.data(), (size_t)(q_n / 2) * sizeof(half)) != 0 ||
                 std::memcmp(ref_g.data(), cur_g.data(), (size_t)(q_n / 2) * sizeof(half)) != 0 ||
                 std::memcmp(ref_k.data(), cur_k.data(), (size_t)k_n * sizeof(half)) != 0 ||
                 std::memcmp(ref_v.data(), cur_v.data(), (size_t)v_n * sizeof(half)) != 0) ok = false;
    }

    report_case("exl3_gemv_r1_splitk_bit_exact_det20", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_a_tr)); CUDA_CHECK(cudaFree(d_b_tr));
    CUDA_CHECK(cudaFree(d_k_tr)); CUDA_CHECK(cudaFree(d_v_tr));
    CUDA_CHECK(cudaFree(d_suh_a)); CUDA_CHECK(cudaFree(d_svh_a));
    CUDA_CHECK(cudaFree(d_suh_b)); CUDA_CHECK(cudaFree(d_svh_b));
    CUDA_CHECK(cudaFree(d_suh_k)); CUDA_CHECK(cudaFree(d_svh_k));
    CUDA_CHECK(cudaFree(d_suh_v)); CUDA_CHECK(cudaFree(d_svh_v));
    CUDA_CHECK(cudaFree(d_ya)); CUDA_CHECK(cudaFree(d_yb));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v));
}

void run_moe_multirow_deadzone_parity_case(
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t num_experts,
    int32_t top_k, int32_t bpw, const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x4B00u ^ ((uint32_t)rows << 8) ^ (uint32_t)top_k);
    std::vector<half> h_x((size_t)rows * hidden_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);

    std::vector<int32_t> h_eids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        int32_t base_e = (int32_t)(rng.next_u32() % (uint32_t)num_experts);
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t ek = (base_e + k) % num_experts;
            float wk = rng.next_f32(0.2f, 1.0f);
            h_eids[(size_t)r * top_k + k] = ek;
            h_wts[(size_t)r * top_k + k] = wk;
            wsum += wk;
        }
        for (int32_t k = 0; k < top_k; ++k) {
            h_wts[(size_t)r * top_k + k] /= wsum;
        }
    }

    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

    std::vector<std::vector<float>> h_wg(num_experts), h_wu(num_experts), h_wd(num_experts);
    std::vector<std::vector<half>> h_gsuh(num_experts), h_gsvh(num_experts);
    std::vector<std::vector<half>> h_usuh(num_experts), h_usvh(num_experts);
    std::vector<std::vector<half>> h_dsuh(num_experts), h_dsvh(num_experts);

    std::vector<uint32_t*> d_gtr(num_experts), d_utr(num_experts), d_dtr(num_experts);
    std::vector<half*> d_gsuh(num_experts), d_gsvh(num_experts);
    std::vector<half*> d_usuh(num_experts), d_usvh(num_experts);
    std::vector<half*> d_dsuh(num_experts), d_dsvh(num_experts);

    for (int32_t e = 0; e < num_experts; ++e) {
        std::vector<uint32_t> tr_g(gu_u32), tr_u(gu_u32), tr_d(dn_u32);
        exl3_ref::fill_rand_trellis(tr_g, rng);
        exl3_ref::fill_rand_trellis(tr_u, rng);
        exl3_ref::fill_rand_trellis(tr_d, rng);
        exl3_ref::dequant_exl3_cb0(tr_g.data(), hidden_dim, inter_dim, bpw, h_wg[e]);
        exl3_ref::dequant_exl3_cb0(tr_u.data(), hidden_dim, inter_dim, bpw, h_wu[e]);
        exl3_ref::dequant_exl3_cb0(tr_d.data(), inter_dim, hidden_dim, bpw, h_wd[e]);

        h_gsuh[e].resize(hidden_dim);
        h_usuh[e].resize(hidden_dim);
        h_dsvh[e].resize(hidden_dim);
        h_gsvh[e].resize(inter_dim);
        h_usvh[e].resize(inter_dim);
        h_dsuh[e].resize(inter_dim);
        for (int i = 0; i < hidden_dim; ++i) {
            h_gsuh[e][i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            h_usuh[e][i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            h_dsvh[e][i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        }
        for (int i = 0; i < inter_dim; ++i) {
            h_gsvh[e][i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
            h_usvh[e][i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
            h_dsuh[e][i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        }

        auto alloc_tr = [&](uint32_t*& p, const std::vector<uint32_t>& v) {
            CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        };
        auto alloc_h = [&](half*& p, const std::vector<half>& v) {
            CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(half), cudaMemcpyHostToDevice));
        };
        alloc_tr(d_gtr[e], tr_g);
        alloc_tr(d_utr[e], tr_u);
        alloc_tr(d_dtr[e], tr_d);
        alloc_h(d_gsuh[e], h_gsuh[e]); alloc_h(d_gsvh[e], h_gsvh[e]);
        alloc_h(d_usuh[e], h_usuh[e]); alloc_h(d_usvh[e], h_usvh[e]);
        alloc_h(d_dsuh[e], h_dsuh[e]); alloc_h(d_dsvh[e], h_dsvh[e]);
    }

    // CPU FP32 reference
    std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
    std::vector<float> xg(hidden_dim), xu(hidden_dim), g_out(inter_dim), u_out(inter_dim);
    std::vector<float> act(inter_dim), down_out(hidden_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t eid = h_eids[(size_t)r * top_k + k];
            const float rw = h_wts[(size_t)r * top_k + k];
            for (int i = 0; i < hidden_dim; ++i) {
                float xv = f16_to_f32(h_x[(size_t)r * hidden_dim + i]);
                xg[i] = xv * f16_to_f32(h_gsuh[eid][i]);
                xu[i] = xv * f16_to_f32(h_usuh[eid][i]);
            }
            exl3_ref::fwht128_f32(xg.data(), hidden_dim);
            exl3_ref::fwht128_f32(xu.data(), hidden_dim);
            for (int j = 0; j < inter_dim; ++j) {
                float sg = 0.0f, su = 0.0f;
                for (int i = 0; i < hidden_dim; ++i) {
                    sg += xg[i] * h_wg[eid][(size_t)i * inter_dim + j];
                    su += xu[i] * h_wu[eid][(size_t)i * inter_dim + j];
                }
                g_out[j] = sg;
                u_out[j] = su;
            }
            exl3_ref::fwht128_f32(g_out.data(), inter_dim);
            exl3_ref::fwht128_f32(u_out.data(), inter_dim);
            for (int j = 0; j < inter_dim; ++j) {
                float gv = g_out[j] * f16_to_f32(h_gsvh[eid][j]);
                float uv = u_out[j] * f16_to_f32(h_usvh[eid][j]);
                float a = f16_to_f32(f32_to_f16((gv / (1.0f + std::exp(-gv))) * uv));
                act[j] = a * f16_to_f32(h_dsuh[eid][j]);
            }
            exl3_ref::fwht128_f32(act.data(), inter_dim);
            for (int c = 0; c < hidden_dim; ++c) {
                float sd = 0.0f;
                for (int j = 0; j < inter_dim; ++j) {
                    sd += act[j] * h_wd[eid][(size_t)j * hidden_dim + c];
                }
                down_out[c] = sd;
            }
            exl3_ref::fwht128_f32(down_out.data(), hidden_dim);
            for (int c = 0; c < hidden_dim; ++c) {
                h_ref[(size_t)r * hidden_dim + c] += rw * down_out[c] * f16_to_f32(h_dsvh[eid][c]);
            }
        }
    }

    auto upload_ptrs = [&](const auto& v) -> void** {
        void** dp = nullptr;
        CUDA_CHECK(cudaMalloc(&dp, v.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dp, v.data(), v.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return dp;
    };
    void** dp_gtr = upload_ptrs(d_gtr);
    void** dp_utr = upload_ptrs(d_utr);
    void** dp_dtr = upload_ptrs(d_dtr);
    void** dp_gsuh = upload_ptrs(d_gsuh); void** dp_gsvh = upload_ptrs(d_gsvh);
    void** dp_usuh = upload_ptrs(d_usuh); void** dp_usvh = upload_ptrs(d_usvh);
    void** dp_dsuh = upload_ptrs(d_dsuh); void** dp_dsvh = upload_ptrs(d_dsvh);

    half *d_x = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t* d_eids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0x7E, (size_t)rows * hidden_dim * sizeof(half)));

    const int32_t prev_ballot = es_get_moe_ballot_verify_enabled();
    es_set_moe_ballot_verify_enabled(1);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_wts, dp_gtr, dp_gsuh, dp_gsvh, dp_utr, dp_usuh, dp_usvh,
            dp_dtr, dp_dsuh, dp_dsvh, d_scratch, d_out,
            rows, hidden_dim, inter_dim, top_k, bpw, bpw, nullptr, nullptr, nullptr, 0, nullptr));
    }, args.warmup, args.iters);
    es_set_moe_ballot_verify_enabled(prev_ballot);

    std::vector<half> h_got((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_got.data(), h_ref.data(), h_got.size());

    char label[96];
    std::snprintf(label, sizeof(label), "moe_multirow_parity_r%d_k%d_bpw%d", rows, top_k, bpw);
    bool pass = (!std::isnan(err.max_abs) && !std::isnan(err.rel_l2) &&
                 err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f);
    double flops = 6.0 * (double)rows * (double)top_k * (double)hidden_dim * (double)inter_dim;
    report_case(label, pass, err.max_abs, err.rel_l2, us, 0.0, flops, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_eids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(dp_gtr));
    CUDA_CHECK(cudaFree(dp_utr));
    CUDA_CHECK(cudaFree(dp_dtr));
    CUDA_CHECK(cudaFree(dp_gsuh)); CUDA_CHECK(cudaFree(dp_gsvh));
    CUDA_CHECK(cudaFree(dp_usuh)); CUDA_CHECK(cudaFree(dp_usvh));
    CUDA_CHECK(cudaFree(dp_dsuh)); CUDA_CHECK(cudaFree(dp_dsvh));
    for (int32_t e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(d_gtr[e]));
        CUDA_CHECK(cudaFree(d_utr[e]));
        CUDA_CHECK(cudaFree(d_dtr[e]));
        CUDA_CHECK(cudaFree(d_gsuh[e])); CUDA_CHECK(cudaFree(d_gsvh[e]));
        CUDA_CHECK(cudaFree(d_usuh[e])); CUDA_CHECK(cudaFree(d_usvh[e]));
        CUDA_CHECK(cudaFree(d_dsuh[e])); CUDA_CHECK(cudaFree(d_dsvh[e]));
    }
}

void test_w28_mma_z_r1_parity_and_graph(int& fails) {
    constexpr int32_t rows = 1;
    constexpr int32_t k_dim = 1024;
    constexpr int32_t n_a = 512;
    constexpr int32_t n_b = 512;
    constexpr int32_t q_n = 512;
    constexpr int32_t k_n = 256;
    constexpr int32_t v_n = 256;
    constexpr int32_t head_dim = 64;
    constexpr int32_t half_qn = q_n / 2;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    for (int32_t bpw : {3, 4, 5}) {
        Xorshift32 rng(0x28B0u + (uint32_t)bpw * 17u);
        std::vector<half> h_x((size_t)rows * k_dim);
        std::vector<half> h_suh_a(k_dim), h_suh_b(k_dim), h_suh_c(k_dim);
        std::vector<half> h_svh_a(n_a), h_svh_b(n_b), h_svh_k(k_n), h_svh_v(v_n);
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);
        for (int i = 0; i < k_dim; ++i) {
            h_suh_a[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            h_suh_b[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            h_suh_c[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        }
        for (int i = 0; i < n_a; ++i) h_svh_a[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        for (int i = 0; i < n_b; ++i) h_svh_b[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        for (int i = 0; i < k_n; ++i) h_svh_k[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        for (int i = 0; i < v_n; ++i) h_svh_v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);

        const size_t tr_a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw);
        const size_t tr_b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw);
        const size_t tr_k_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
        const size_t tr_v_u32 = ((size_t)(k_dim >> 4) * (size_t)(v_n >> 4)) * (size_t)(8 * bpw);
        std::vector<uint32_t> h_tr_a(tr_a_u32), h_tr_b(tr_b_u32), h_tr_k(tr_k_u32), h_tr_v(tr_v_u32);
        exl3_ref::fill_rand_trellis(h_tr_a, rng);
        exl3_ref::fill_rand_trellis(h_tr_b, rng);
        exl3_ref::fill_rand_trellis(h_tr_k, rng);
        exl3_ref::fill_rand_trellis(h_tr_v, rng);

        std::vector<float> w_a, w_b, w_k, w_v;
        exl3_ref::dequant_exl3_cb0(h_tr_a.data(), k_dim, n_a, bpw, w_a);
        exl3_ref::dequant_exl3_cb0(h_tr_b.data(), k_dim, n_b, bpw, w_b);
        exl3_ref::dequant_exl3_cb0(h_tr_k.data(), k_dim, k_n, bpw, w_k);
        exl3_ref::dequant_exl3_cb0(h_tr_v.data(), k_dim, v_n, bpw, w_v);

        std::vector<float> ref_a, ref_b, ref_k, ref_v;
        ref_exl3_had_f32(h_x, w_a, h_suh_a, h_svh_a, rows, k_dim, n_a, ref_a);
        ref_exl3_had_f32(h_x, w_b, h_suh_b, h_svh_b, rows, k_dim, n_b, ref_b);
        ref_exl3_had_f32(h_x, w_k, h_suh_b, h_svh_k, rows, k_dim, k_n, ref_k);
        ref_exl3_had_f32(h_x, w_v, h_suh_c, h_svh_v, rows, k_dim, v_n, ref_v);

        std::vector<float> ref_q(half_qn), ref_gate(half_qn);
        const int32_t num_heads = q_n / (2 * head_dim);
        for (int32_t h = 0; h < num_heads; ++h) {
            for (int32_t d = 0; d < head_dim; ++d) {
                ref_q[(size_t)h * head_dim + d] = ref_a[(size_t)(2 * h) * head_dim + d];
                ref_gate[(size_t)h * head_dim + d] = ref_a[(size_t)(2 * h + 1) * head_dim + d];
            }
        }

        half *d_x = nullptr, *d_wx = nullptr;
        half *d_suh_a = nullptr, *d_suh_b = nullptr, *d_suh_c = nullptr;
        half *d_svh_a = nullptr, *d_svh_b = nullptr, *d_svh_k = nullptr, *d_svh_v = nullptr;
        half *d_y_had = nullptr, *d_ya = nullptr, *d_yb = nullptr;
        half *d_q = nullptr, *d_gate = nullptr, *d_k = nullptr, *d_v = nullptr;
        uint32_t *d_tr_a = nullptr, *d_tr_b = nullptr, *d_tr_k = nullptr, *d_tr_v = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_wx, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh_a, h_suh_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh_b, h_suh_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh_c, h_suh_c.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_a, h_svh_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_b, h_svh_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_k, h_svh_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh_v, h_svh_v.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_tr_a, tr_a_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_tr_b, tr_b_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_tr_k, tr_k_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_tr_v, tr_v_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_y_had, n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, n_b * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q, half_qn * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_gate, half_qn * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, k_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, v_n * sizeof(half)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_a, h_suh_a.data(), h_suh_a.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_b, h_suh_b.data(), h_suh_b.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh_c, h_suh_c.data(), h_suh_c.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_a, h_svh_a.data(), h_svh_a.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_b, h_svh_b.data(), h_svh_b.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_k, h_svh_k.data(), h_svh_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh_v, h_svh_v.data(), h_svh_v.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tr_a, h_tr_a.data(), tr_a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tr_b, h_tr_b.data(), tr_b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tr_k, h_tr_k.data(), tr_k_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tr_v, h_tr_v.data(), tr_v_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        auto run_ops = [&](cudaStream_t s) {
            ES_CHECK(es_gemv_exl3_had(
                d_x, d_tr_a, d_suh_a, d_svh_a, d_wx, d_y_had, rows, k_dim, n_a, bpw, 0, reinterpret_cast<es_stream_t>(s)));
            ES_CHECK(es_gemv_exl3_had_dual(
                d_x, d_tr_a, d_suh_a, d_svh_a, d_ya, n_a, bpw,
                d_tr_b, d_suh_b, d_svh_b, d_yb, n_b, bpw,
                rows, k_dim, 0, reinterpret_cast<es_stream_t>(s)));
            ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
                d_x, d_tr_a, d_suh_a, d_svh_a, d_q, d_gate, q_n, bpw, head_dim,
                d_tr_k, d_suh_b, d_svh_k, d_k, k_n, bpw,
                d_tr_v, d_suh_c, d_svh_v, d_v, v_n, bpw,
                rows, k_dim, 0, reinterpret_cast<es_stream_t>(s)));
        };

        auto check_all = [&](const char* phase) {
            std::vector<half> h_y_had(n_a), h_ya(n_a), h_yb(n_b);
            std::vector<half> h_q(half_qn), h_gate(half_qn), h_k(k_n), h_v(v_n);
            CUDA_CHECK(cudaMemcpy(h_y_had.data(), d_y_had, n_a * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ya.data(), d_ya, n_a * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_yb.data(), d_yb, n_b * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, half_qn * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_gate.data(), d_gate, half_qn * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_k.data(), d_k, k_n * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_v.data(), d_v, v_n * sizeof(half), cudaMemcpyDeviceToHost));

            ErrStats e_had = compute_err_f16(h_y_had.data(), ref_a.data(), n_a);
            ErrStats e_da = compute_err_f16(h_ya.data(), ref_a.data(), n_a);
            ErrStats e_db = compute_err_f16(h_yb.data(), ref_b.data(), n_b);
            ErrStats e_q = compute_err_f16(h_q.data(), ref_q.data(), half_qn);
            ErrStats e_g = compute_err_f16(h_gate.data(), ref_gate.data(), half_qn);
            ErrStats e_k = compute_err_f16(h_k.data(), ref_k.data(), k_n);
            ErrStats e_v = compute_err_f16(h_v.data(), ref_v.data(), v_n);
            float max_rel = std::max({e_had.rel_l2, e_da.rel_l2, e_db.rel_l2, e_q.rel_l2, e_g.rel_l2, e_k.rel_l2, e_v.rel_l2});
            float max_abs = std::max({e_had.max_abs, e_da.max_abs, e_db.max_abs, e_q.max_abs, e_g.max_abs, e_k.max_abs, e_v.max_abs});
            bool pass = (!std::isnan(max_rel) && !std::isnan(max_abs) && max_rel < 2.0e-2f && max_abs < 0.15f);
            std::printf("  [%s] w28_mma_z_r1_%s_bpw%d: max_abs=%.6f max_rel_l2=%.6f\n",
                        pass ? "PASS" : "FAIL", phase, bpw, max_abs, max_rel);
            if (!pass) ++fails;
        };

        // Eager check
        run_ops(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_all("eager");

        // CUDA Graph capture + 5x replay check
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        run_ops(stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 5; ++rep) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_all("graph5x");

        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wx));
        CUDA_CHECK(cudaFree(d_suh_a));
        CUDA_CHECK(cudaFree(d_suh_b));
        CUDA_CHECK(cudaFree(d_suh_c));
        CUDA_CHECK(cudaFree(d_svh_a));
        CUDA_CHECK(cudaFree(d_svh_b));
        CUDA_CHECK(cudaFree(d_svh_k));
        CUDA_CHECK(cudaFree(d_svh_v));
        CUDA_CHECK(cudaFree(d_tr_a));
        CUDA_CHECK(cudaFree(d_tr_b));
        CUDA_CHECK(cudaFree(d_tr_k));
        CUDA_CHECK(cudaFree(d_tr_v));
        CUDA_CHECK(cudaFree(d_y_had));
        CUDA_CHECK(cudaFree(d_ya));
        CUDA_CHECK(cudaFree(d_yb));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_gate));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}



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


void run_exl3_law33_roofline(int& fails) {
    constexpr int32_t rows = 1, k_dim = 2048, n_dim = 2048, bpw = 4;
    const size_t t_u32 = static_cast<size_t>(k_dim >> 4) * static_cast<size_t>(n_dim >> 4) * static_cast<size_t>(8 * bpw);
    Xorshift32 rng(0x200F11E0u);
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
    g_y.poison_and_verify(0x4);
    const double bytes_moved = static_cast<double>(t_u32) * sizeof(uint32_t)
                             + static_cast<double>((rows + 1) * k_dim + (rows + 1) * n_dim) * sizeof(half);
    const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, [&]() {
        ES_CHECK(es_gemv_exl3_had(g_x.cptr(), g_t.cptr(), g_suh.cptr(), g_svh.cptr(),
                                  g_work.ptr(), g_y.ptr(), rows, k_dim, n_dim, bpw, 0, nullptr));
    });
    law33::report_roofline("exl3_had_r1_k2048_n2048_roofline", rm.ms > 0.0 && rm.gbs > 0.0,
                           0.0, 0.0, rm, "mem-bound EXL3 decode", fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_exl3_splitk_moe_mma (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_exl3_gemv_r1_splitk_bit_exact_det20(fails);
    test_w28_mma_z_r1_parity_and_graph(fails);
    run_moe_multirow_deadzone_parity_case(9, 256, 256, 16, 8, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(10, 256, 256, 16, 8, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(11, 256, 256, 16, 8, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(8, 256, 256, 16, 10, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(8, 256, 256, 16, 16, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(10, 256, 256, 16, 10, 4, args, fails);
    run_exl3_law33_sabotage_and_canaries(fails);
    run_exl3_law33_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
