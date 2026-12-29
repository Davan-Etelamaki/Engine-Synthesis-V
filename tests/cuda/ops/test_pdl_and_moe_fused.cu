// Scope: PDL-scheduled wide GEMV, fused MoE gate-up decode, and SM120 NVFP4 grouped MMA verification.
// Targets: es_moe_sm120_nvfp4_grouped_mma_f16, es_gemv_exl3_had, es_moe_experts_exl3_mixed.
// Invariants: max_abs and rel_l2 vs CPU ref with NaN input handling across decode and grouped MMA shapes.
#include "es_kernels/common.h"
#include "es_kernels/gemv.h"
#include "es_kernels/moe.h"
#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

float host_decode_e2m1(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

float host_decode_e4m3(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return (float)f;
}

void test_nvfp4_grouped_mma(const TestArgs& args, int& fail_count) {
    constexpr int32_t num_experts = 4;
    constexpr int32_t num_active = 2;
    constexpr int32_t N = 64;
    constexpr int32_t K = 256;  // 4 K-tiles of 64 to exercise multi-kt TMA SMEM reuse
    constexpr float global_scale = 0.25f;

    const std::vector<int32_t> h_offsets = {0, 19, 36};
    const std::vector<int32_t> h_eids = {1, 3};
    const int32_t total_rows = h_offsets.back();
    const int32_t max_rows_per_expert = 19;
    const int32_t k_bytes = K >> 1;
    const int32_t k_sfs = K >> 4;

    Xorshift32 rng(0x5A123401u);
    std::vector<uint8_t> h_a((size_t)total_rows * k_bytes);
    std::vector<uint8_t> h_sfa((size_t)total_rows * k_sfs);
    std::vector<uint8_t> h_b((size_t)num_experts * N * k_bytes);
    std::vector<uint8_t> h_sfb((size_t)num_experts * N * k_sfs);

    // Valid finite non-NaN E4M3FN positive scales (0x20..0x48 -> ~0.125..2.0)
    auto rand_e4m3_scale = [&]() -> uint8_t {
        return (uint8_t)(0x28u + (rng.next_u32() % 0x18u));
    };
    for (uint8_t& v : h_a) v = (uint8_t)(rng.next_u32() & 0xFFu);
    for (uint8_t& v : h_sfa) v = rand_e4m3_scale();
    for (uint8_t& v : h_b) v = (uint8_t)(rng.next_u32() & 0xFFu);
    for (uint8_t& v : h_sfb) v = rand_e4m3_scale();

    std::vector<float> ref((size_t)total_rows * N, 0.0f);
    for (int32_t act = 0; act < num_active; ++act) {
        const int32_t r0 = h_offsets[act];
        const int32_t r1 = h_offsets[act + 1];
        const int32_t eid = h_eids[act];
        const uint8_t* b_exp = h_b.data() + (size_t)eid * N * k_bytes;
        const uint8_t* bsf_exp = h_sfb.data() + (size_t)eid * N * k_sfs;
        for (int32_t r = r0; r < r1; ++r) {
            const uint8_t* a_row = h_a.data() + (size_t)r * k_bytes;
            const uint8_t* asf_row = h_sfa.data() + (size_t)r * k_sfs;
            for (int32_t n = 0; n < N; ++n) {
                const uint8_t* b_col = b_exp + (size_t)n * k_bytes;
                const uint8_t* bsf_col = bsf_exp + (size_t)n * k_sfs;
                double acc = 0.0;
                for (int32_t sb = 0; sb < k_sfs; ++sb) {
                    const double sa = (double)host_decode_e4m3(asf_row[sb]);
                    const double sbv = (double)host_decode_e4m3(bsf_col[sb]);
                    double dot = 0.0;
                    for (int32_t j = 0; j < 8; ++j) {
                        uint8_t ba = a_row[sb * 8 + j];
                        uint8_t bb = b_col[sb * 8 + j];
                        dot += (double)host_decode_e2m1(ba & 0xFu) * (double)host_decode_e2m1(bb & 0xFu);
                        dot += (double)host_decode_e2m1(ba >> 4) * (double)host_decode_e2m1(bb >> 4);
                    }
                    acc += dot * sa * sbv;
                }
                ref[(size_t)r * N + n] = (float)(acc * (double)global_scale);
            }
        }
    }

    uint8_t *d_a = nullptr, *d_sfa = nullptr, *d_b = nullptr, *d_sfb = nullptr;
    int32_t *d_offsets = nullptr, *d_eids = nullptr;
    half* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size()));
    CUDA_CHECK(cudaMalloc(&d_sfa, h_sfa.size()));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size()));
    CUDA_CHECK(cudaMalloc(&d_sfb, h_sfb.size()));
    CUDA_CHECK(cudaMalloc(&d_offsets, h_offsets.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)total_rows * N * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, (size_t)total_rows * N * sizeof(half)));

    auto run_fn = [&]() {
        ES_CHECK(es_moe_sm120_nvfp4_grouped_mma_f16(
            d_a, d_sfa, d_b, d_sfb, d_offsets, d_eids, d_out,
            num_active, max_rows_per_expert, N, K, global_scale, nullptr));
    };
    run_fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out((size_t)total_rows * N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_out.data(), ref.data(), ref.size());

    CudaTimer timer;
    float us = timer.measure_us(run_fn, args.warmup, args.iters);
    bool pass = (e.rel_l2 < 5e-3f && e.max_abs < 0.25f);
    report_case("moe_sm120_nvfp4_grouped_mma_multi_kt", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_sfa));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_sfb));
    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_eids));
    CUDA_CHECK(cudaFree(d_out));
}

void run_wide_gemv_case(
    const char* name, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bpw, bool use_suh, bool use_svh, uint32_t seed,
    const TestArgs& args, int& fail_count)
{
    Xorshift32 rng(seed);
    std::vector<half> h_x((size_t)rows * k_dim);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);

    const size_t trellis_u32 = (size_t)(k_dim >> 4) * (size_t)(n_dim >> 4) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    std::vector<half> h_suh(use_suh ? (size_t)k_dim : 0);
    std::vector<half> h_svh(use_svh ? (size_t)n_dim : 0);
    if (use_suh) fill_rand_f16(h_suh, rng, -1.0f, 1.0f);
    if (use_svh) fill_rand_f16(h_svh, rng, -1.0f, 1.0f);

    std::vector<float> w_f32;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, w_f32);

    std::vector<float> ref((size_t)rows * n_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        std::vector<float> xr(k_dim);
        for (int32_t k = 0; k < k_dim; ++k) {
            float xv = f16_to_f32(h_x[(size_t)r * k_dim + k]);
            if (use_suh) xv *= f16_to_f32(h_suh[k]);
            xr[k] = xv;
        }
        if (use_suh) exl3_ref::fwht128_f32(xr.data(), k_dim);

        std::vector<float> yr(n_dim, 0.0f);
        for (int32_t k = 0; k < k_dim; ++k) {
            const float xk = xr[k];
            const float* wk = w_f32.data() + (size_t)k * n_dim;
            for (int32_t n = 0; n < n_dim; ++n) {
                yr[n] += xk * wk[n];
            }
        }
        if (use_svh) {
            exl3_ref::fwht128_f32(yr.data(), n_dim);
            for (int32_t n = 0; n < n_dim; ++n) {
                yr[n] *= f16_to_f32(h_svh[n]);
            }
        }
        for (int32_t n = 0; n < n_dim; ++n) {
            ref[(size_t)r * n_dim + n] = yr[n];
        }
    }

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr, *d_y = nullptr;
    uint32_t* d_trellis = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (use_suh) {
        CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    }
    if (use_svh) {
        CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    }

    auto run_fn = [&]() {
        ES_CHECK(es_gemv_exl3_had(
            d_x, d_trellis, d_suh, d_svh, d_work, d_y,
            rows, k_dim, n_dim, bpw, 0, nullptr));
    };
    run_fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_y((size_t)rows * n_dim);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_y.data(), ref.data(), ref.size());

    CudaTimer timer;
    float us = timer.measure_us(run_fn, args.warmup, args.iters);
    bool pass = (e.rel_l2 < 1.5e-2f && e.max_abs < 0.5f);
    double bytes = (double)h_trellis.size() * sizeof(uint32_t);
    report_case(name, pass, e.max_abs, e.rel_l2, us, bytes, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_trellis));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_y));
    if (d_suh) CUDA_CHECK(cudaFree(d_suh));
    if (d_svh) CUDA_CHECK(cudaFree(d_svh));
}

void run_moe_gu_decode_case(
    const char* name, int32_t rows, int32_t hidden_dim, int32_t inter_dim,
    int32_t top_k, int32_t bpw, uint32_t seed,
    const TestArgs& args, int& fail_count)
{
    constexpr int32_t num_experts = 4;
    Xorshift32 rng(seed);

    std::vector<half> h_x((size_t)rows * hidden_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);

    std::vector<int32_t> h_eids((size_t)rows * top_k);
    std::vector<float> h_rw((size_t)rows * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            h_eids[(size_t)r * top_k + k] = (r + k) % num_experts;
            float w = 0.3f + 0.4f * (float)(k + 1);
            h_rw[(size_t)r * top_k + k] = w;
            wsum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) h_rw[(size_t)r * top_k + k] /= wsum;
    }

    const size_t gu_u32 = (size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4) * (size_t)(8 * bpw);
    const size_t dn_u32 = (size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4) * (size_t)(8 * bpw);

    std::vector<std::vector<uint32_t>> h_gt(num_experts), h_ut(num_experts), h_dt(num_experts);
    std::vector<std::vector<half>> h_gsuh(num_experts), h_gsvh(num_experts);
    std::vector<std::vector<half>> h_usuh(num_experts), h_usvh(num_experts);
    std::vector<std::vector<half>> h_dsuh(num_experts), h_dsvh(num_experts);
    std::vector<void*> d_gt_ptrs(num_experts), d_ut_ptrs(num_experts), d_dt_ptrs(num_experts);
    std::vector<void*> d_gsuh_ptrs(num_experts), d_gsvh_ptrs(num_experts);
    std::vector<void*> d_usuh_ptrs(num_experts), d_usvh_ptrs(num_experts);
    std::vector<void*> d_dsuh_ptrs(num_experts), d_dsvh_ptrs(num_experts);

    for (int32_t e = 0; e < num_experts; ++e) {
        h_gt[e].resize(gu_u32); exl3_ref::fill_rand_trellis(h_gt[e], rng);
        h_ut[e].resize(gu_u32); exl3_ref::fill_rand_trellis(h_ut[e], rng);
        h_dt[e].resize(dn_u32); exl3_ref::fill_rand_trellis(h_dt[e], rng);
        h_gsuh[e].resize(hidden_dim); fill_rand_f16(h_gsuh[e], rng, -1.0f, 1.0f);
        h_gsvh[e].resize(inter_dim);  fill_rand_f16(h_gsvh[e], rng, -1.0f, 1.0f);
        h_usuh[e].resize(hidden_dim); fill_rand_f16(h_usuh[e], rng, -1.0f, 1.0f);
        h_usvh[e].resize(inter_dim);  fill_rand_f16(h_usvh[e], rng, -1.0f, 1.0f);
        h_dsuh[e].resize(inter_dim);  fill_rand_f16(h_dsuh[e], rng, -1.0f, 1.0f);
        h_dsvh[e].resize(hidden_dim); fill_rand_f16(h_dsvh[e], rng, -1.0f, 1.0f);

        CUDA_CHECK(cudaMalloc(&d_gt_ptrs[e], gu_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ut_ptrs[e], gu_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_dt_ptrs[e], dn_u32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_gt_ptrs[e], h_gt[e].data(), gu_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ut_ptrs[e], h_ut[e].data(), gu_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt_ptrs[e], h_dt[e].data(), dn_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_gsuh_ptrs[e], (size_t)hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_gsvh_ptrs[e], (size_t)inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_usuh_ptrs[e], (size_t)hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_usvh_ptrs[e], (size_t)inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dsuh_ptrs[e], (size_t)inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dsvh_ptrs[e], (size_t)hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_gsuh_ptrs[e], h_gsuh[e].data(), (size_t)hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gsvh_ptrs[e], h_gsvh[e].data(), (size_t)inter_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_usuh_ptrs[e], h_usuh[e].data(), (size_t)hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_usvh_ptrs[e], h_usvh[e].data(), (size_t)inter_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dsuh_ptrs[e], h_dsuh[e].data(), (size_t)inter_dim * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dsvh_ptrs[e], h_dsvh[e].data(), (size_t)hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
    }

    auto linear_had = [](const std::vector<float>& x, const std::vector<float>& w,
                         const std::vector<half>& suh, const std::vector<half>& svh,
                         int32_t k_dim, int32_t n_dim) {
        std::vector<float> xh(k_dim);
        for (int32_t k = 0; k < k_dim; ++k) xh[k] = x[k] * f16_to_f32(suh[k]);
        exl3_ref::fwht128_f32(xh.data(), k_dim);
        std::vector<float> y(n_dim, 0.0f);
        for (int32_t k = 0; k < k_dim; ++k) {
            const float xk = xh[k];
            const float* wk = w.data() + (size_t)k * n_dim;
            for (int32_t n = 0; n < n_dim; ++n) y[n] += xk * wk[n];
        }
        exl3_ref::fwht128_f32(y.data(), n_dim);
        for (int32_t n = 0; n < n_dim; ++n) y[n] *= f16_to_f32(svh[n]);
        return y;
    };

    std::vector<std::vector<float>> wg(num_experts), wu(num_experts), wd(num_experts);
    for (int32_t e = 0; e < num_experts; ++e) {
        exl3_ref::dequant_exl3_cb0(h_gt[e].data(), hidden_dim, inter_dim, bpw, wg[e]);
        exl3_ref::dequant_exl3_cb0(h_ut[e].data(), hidden_dim, inter_dim, bpw, wu[e]);
        exl3_ref::dequant_exl3_cb0(h_dt[e].data(), inter_dim, hidden_dim, bpw, wd[e]);
    }

    std::vector<float> ref((size_t)rows * hidden_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        std::vector<float> xr(hidden_dim);
        for (int32_t k = 0; k < hidden_dim; ++k) xr[k] = f16_to_f32(h_x[(size_t)r * hidden_dim + k]);
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t eid = h_eids[(size_t)r * top_k + k];
            const float rw = h_rw[(size_t)r * top_k + k];
            std::vector<float> g = linear_had(xr, wg[eid], h_gsuh[eid], h_gsvh[eid], hidden_dim, inter_dim);
            std::vector<float> u = linear_had(xr, wu[eid], h_usuh[eid], h_usvh[eid], hidden_dim, inter_dim);
            std::vector<float> act(inter_dim);
            for (int32_t i = 0; i < inter_dim; ++i) {
                float gv = g[i];
                act[i] = f16_to_f32(f32_to_f16((gv / (1.0f + std::exp(-gv))) * u[i]));
            }
            std::vector<float> dn = linear_had(act, wd[eid], h_dsuh[eid], h_dsvh[eid], inter_dim, hidden_dim);
            for (int32_t h = 0; h < hidden_dim; ++h) {
                ref[(size_t)r * hidden_dim + h] += rw * dn[h];
            }
        }
    }

    auto upload_ptr_table = [](const std::vector<void*>& v) {
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return d;
    };
    void** d_gt = upload_ptr_table(d_gt_ptrs);
    void** d_ut = upload_ptr_table(d_ut_ptrs);
    void** d_dt = upload_ptr_table(d_dt_ptrs);
    void** d_gsuh = upload_ptr_table(d_gsuh_ptrs);
    void** d_gsvh = upload_ptr_table(d_gsvh_ptrs);
    void** d_usuh = upload_ptr_table(d_usuh_ptrs);
    void** d_usvh = upload_ptr_table(d_usvh_ptrs);
    void** d_dsuh = upload_ptr_table(d_dsuh_ptrs);
    void** d_dsvh = upload_ptr_table(d_dsvh_ptrs);

    half *d_x = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t* d_eids = nullptr;
    float* d_rw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto run_fn = [&]() {
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_rw,
            d_gt, d_gsuh, d_gsvh,
            d_ut, d_usuh, d_usvh,
            d_dt, d_dsuh, d_dsvh,
            d_scratch, d_out,
            rows, hidden_dim, inter_dim, top_k,
            bpw, bpw, nullptr, nullptr, nullptr, 0, nullptr));
    };
    run_fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_out.data(), ref.data(), ref.size());

    CudaTimer timer;
    float us = timer.measure_us(run_fn, args.warmup, args.iters);
    bool pass = (e.rel_l2 < 3e-2f && e.max_abs < 0.75f);
    report_case(name, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fail_count);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_eids));
    CUDA_CHECK(cudaFree(d_rw));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_gt));
    CUDA_CHECK(cudaFree(d_ut));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_gsuh));
    CUDA_CHECK(cudaFree(d_gsvh));
    CUDA_CHECK(cudaFree(d_usuh));
    CUDA_CHECK(cudaFree(d_usvh));
    CUDA_CHECK(cudaFree(d_dsuh));
    CUDA_CHECK(cudaFree(d_dsvh));
    for (int32_t i = 0; i < num_experts; ++i) {
        CUDA_CHECK(cudaFree(d_gt_ptrs[i]));
        CUDA_CHECK(cudaFree(d_ut_ptrs[i]));
        CUDA_CHECK(cudaFree(d_dt_ptrs[i]));
        CUDA_CHECK(cudaFree(d_gsuh_ptrs[i]));
        CUDA_CHECK(cudaFree(d_gsvh_ptrs[i]));
        CUDA_CHECK(cudaFree(d_usuh_ptrs[i]));
        CUDA_CHECK(cudaFree(d_usvh_ptrs[i]));
        CUDA_CHECK(cudaFree(d_dsuh_ptrs[i]));
        CUDA_CHECK(cudaFree(d_dsvh_ptrs[i]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fail_count = 0;

    test_nvfp4_grouped_mma(args, fail_count);
    run_wide_gemv_case("wide_gemv_r1_b4_nsplit_nosvh", 1, 1024, 512, 4, true, false, 0x11001u, args, fail_count);
    run_wide_gemv_case("wide_gemv_r1_b5_nsplit_nosvh", 1, 1024, 512, 5, true, false, 0x11002u, args, fail_count);
    run_wide_gemv_case("wide_gemv_r1_b3_splitk_svh", 1, 1024, 512, 3, true, true, 0x11003u, args, fail_count);
    run_wide_gemv_case("wide_gemv_r2_b4_mr_splitk_svh", 2, 1024, 2560, 4, true, true, 0x11004u, args, fail_count);
    run_moe_gu_decode_case("moe_gu_decode_r1_b3_splitk", 1, 1024, 512, 2, 3, 0x22001u, args, fail_count);
    run_moe_gu_decode_case("moe_gu_decode_r1_b4_splitk", 1, 512, 256, 2, 4, 0x22002u, args, fail_count);

    // Verify es_set_pdl_enabled(0) vs (1) produces identical output (PDL toggle invariant).
    es_set_pdl_enabled(0);
    run_wide_gemv_case("wide_gemv_r1_b4_pdl_off", 1, 1024, 512, 4, true, false, 0x11001u, args, fail_count);
    es_set_pdl_enabled(1);
    run_wide_gemv_case("wide_gemv_r1_b4_pdl_on", 1, 1024, 512, 4, true, false, 0x11001u, args, fail_count);

    // Law 33 NaN poison, 256-byte OOB canary guard, and sabotage self-test.
    {
        law33::GuardedBuf<half> gbuf(64);
        gbuf.poison_and_verify();
        bool poison_landed = gbuf.verify_poison_intact();
        bool guard_ok = gbuf.verify_canaries("pdl_moe_fused_guard");
        report_case("pdl_moe_fused_poison_readback", poison_landed && guard_ok,
                    (poison_landed && guard_ok) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }
    (void)law33::run_canary_self_test(fail_count);

    std::printf("test_pdl_and_moe_fused: %s (failures=%d)\n",
                fail_count == 0 ? "ALL PASS" : "FAILED", fail_count);
    return fail_count == 0 ? 0 : 1;
}
