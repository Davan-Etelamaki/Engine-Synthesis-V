#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

constexpr uint16_t kNanF16Bits = 0x7E00u;
constexpr uint32_t kNanF32Bits = 0x7FC00000u;

void poison_f16(half* d_ptr, size_t n) {
    std::vector<uint16_t> h(n, kNanF16Bits);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

void poison_f32(float* d_ptr, size_t n) {
    std::vector<uint32_t> h(n, kNanF32Bits);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

void poison_i32(int32_t* d_ptr, size_t n) {
    std::vector<int32_t> h(n, -999999);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
}

void poison_i8(int8_t* d_ptr, size_t n) {
    CUDA_CHECK(cudaMemset(d_ptr, 0x5A, n));
}

bool has_nan_or_inf_f16(const std::vector<half>& v) {
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

bool has_nan_or_inf_f32(const std::vector<float>& v) {
    for (float f : v) {
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// ============================================================================
// 1. MoE (3): es_moe_experts_exl3_mixed, es_moe_route_and_gemv,
//             es_moe_topk_with_shared_f32
// ============================================================================

void exl3_had_matvec_ref(
    const float* x, int32_t k_dim, int32_t n_dim,
    const std::vector<float>& w_deq,
    const std::vector<half>& suh,
    const std::vector<half>& svh,
    std::vector<float>& out)
{
    std::vector<float> xw((size_t)k_dim);
    for (int32_t k = 0; k < k_dim; ++k) {
        xw[(size_t)k] = x[k] * f16_to_f32(suh[(size_t)k]);
    }
    exl3_ref::fwht128_f32(xw.data(), k_dim);
    out.assign((size_t)n_dim, 0.0f);
    for (int32_t n = 0; n < n_dim; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < k_dim; ++k) {
            acc += (double)xw[(size_t)k] * (double)w_deq[(size_t)k * n_dim + n];
        }
        out[(size_t)n] = (float)acc;
    }
    exl3_ref::fwht128_f32(out.data(), n_dim);
    for (int32_t n = 0; n < n_dim; ++n) {
        out[(size_t)n] *= f16_to_f32(svh[(size_t)n]);
    }
}

void test_moe_experts_exl3_mixed(const TestArgs& args, int& fails) {
    // Test both uniform-mixed (gate_up=4, down=3) and per-expert-mixed (0, 0 with d_*_bpw)
    for (int mode = 0; mode < 2; ++mode) {
        const int32_t rows = 2;
        const int32_t hidden_dim = 128;
        const int32_t inter_dim = 128;
        const int32_t num_experts = 4;
        const int32_t top_k = 2;
        const int32_t cb = 0;

        const uint8_t h_gate_bpw[4] = {3, 4, 5, 4};
        const uint8_t h_up_bpw[4]   = {4, 3, 4, 5};
        const uint8_t h_down_bpw[4] = {5, 4, 3, 3};

        const int32_t gate_up_bpw = (mode == 0) ? 4 : 0;
        const int32_t down_bpw    = (mode == 0) ? 3 : 0;

        Xorshift32 rng(0xE13001u + (uint32_t)mode * 97u);

        std::vector<half> h_hidden((size_t)rows * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.5f, 0.5f);

        std::vector<int32_t> h_eids = {0, 2, 1, 3};
        std::vector<float> h_wts = {0.65f, 0.35f, 0.40f, 0.60f};

        std::vector<std::vector<uint32_t>> h_g_tr(num_experts), h_u_tr(num_experts), h_d_tr(num_experts);
        std::vector<std::vector<half>> h_g_suh(num_experts), h_g_svh(num_experts);
        std::vector<std::vector<half>> h_u_suh(num_experts), h_u_svh(num_experts);
        std::vector<std::vector<half>> h_d_suh(num_experts), h_d_svh(num_experts);

        std::vector<const void*> g_tr_ptrs(num_experts), g_suh_ptrs(num_experts), g_svh_ptrs(num_experts);
        std::vector<const void*> u_tr_ptrs(num_experts), u_suh_ptrs(num_experts), u_svh_ptrs(num_experts);
        std::vector<const void*> d_tr_ptrs(num_experts), d_suh_ptrs(num_experts), d_svh_ptrs(num_experts);

        std::vector<void*> allocs;
        auto alloc_copy = [&](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, bytes));
            CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            allocs.push_back(p);
            return p;
        };

        for (int e = 0; e < num_experts; ++e) {
            int32_t g_bpw = (mode == 0) ? gate_up_bpw : (int32_t)h_gate_bpw[e];
            int32_t u_bpw = (mode == 0) ? gate_up_bpw : (int32_t)h_up_bpw[e];
            int32_t d_bpw = (mode == 0) ? down_bpw    : (int32_t)h_down_bpw[e];

            size_t g_words = (size_t)(hidden_dim >> 4) * (inter_dim >> 4) * 8u * (size_t)g_bpw;
            size_t u_words = (size_t)(hidden_dim >> 4) * (inter_dim >> 4) * 8u * (size_t)u_bpw;
            size_t d_words = (size_t)(inter_dim >> 4) * (hidden_dim >> 4) * 8u * (size_t)d_bpw;

            h_g_tr[e].resize(g_words); exl3_ref::fill_rand_trellis(h_g_tr[e], rng);
            h_u_tr[e].resize(u_words); exl3_ref::fill_rand_trellis(h_u_tr[e], rng);
            h_d_tr[e].resize(d_words); exl3_ref::fill_rand_trellis(h_d_tr[e], rng);

            auto fill_sign = [&](std::vector<half>& s, int32_t n) {
                s.resize((size_t)n);
                for (int32_t i = 0; i < n; ++i) {
                    s[(size_t)i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
                }
            };
            fill_sign(h_g_suh[e], hidden_dim);
            fill_sign(h_u_suh[e], hidden_dim);
            fill_sign(h_d_suh[e], inter_dim);

            h_g_svh[e].resize((size_t)inter_dim);  fill_rand_f16(h_g_svh[e], rng, -0.2f, 0.2f);
            h_u_svh[e].resize((size_t)inter_dim);  fill_rand_f16(h_u_svh[e], rng, -0.2f, 0.2f);
            h_d_svh[e].resize((size_t)hidden_dim); fill_rand_f16(h_d_svh[e], rng, -0.2f, 0.2f);

            g_tr_ptrs[e]  = alloc_copy(h_g_tr[e].data(), g_words * sizeof(uint32_t));
            u_tr_ptrs[e]  = alloc_copy(h_u_tr[e].data(), u_words * sizeof(uint32_t));
            d_tr_ptrs[e]  = alloc_copy(h_d_tr[e].data(), d_words * sizeof(uint32_t));
            g_suh_ptrs[e] = alloc_copy(h_g_suh[e].data(), (size_t)hidden_dim * sizeof(half));
            u_suh_ptrs[e] = alloc_copy(h_u_suh[e].data(), (size_t)hidden_dim * sizeof(half));
            d_suh_ptrs[e] = alloc_copy(h_d_suh[e].data(), (size_t)inter_dim * sizeof(half));
            g_svh_ptrs[e] = alloc_copy(h_g_svh[e].data(), (size_t)inter_dim * sizeof(half));
            u_svh_ptrs[e] = alloc_copy(h_u_svh[e].data(), (size_t)inter_dim * sizeof(half));
            d_svh_ptrs[e] = alloc_copy(h_d_svh[e].data(), (size_t)hidden_dim * sizeof(half));
        }

        // CPU reference
        std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
        for (int e = 0; e < num_experts; ++e) {
            int32_t g_bpw = (mode == 0) ? gate_up_bpw : (int32_t)h_gate_bpw[e];
            int32_t u_bpw = (mode == 0) ? gate_up_bpw : (int32_t)h_up_bpw[e];
            int32_t d_bpw = (mode == 0) ? down_bpw    : (int32_t)h_down_bpw[e];

            std::vector<float> wg, wu, wd;
            exl3_ref::dequant_exl3_cb0(h_g_tr[e].data(), hidden_dim, inter_dim, g_bpw, wg);
            exl3_ref::dequant_exl3_cb0(h_u_tr[e].data(), hidden_dim, inter_dim, u_bpw, wu);
            exl3_ref::dequant_exl3_cb0(h_d_tr[e].data(), inter_dim, hidden_dim, d_bpw, wd);

            for (int32_t r = 0; r < rows; ++r) {
                for (int32_t k = 0; k < top_k; ++k) {
                    if (h_eids[(size_t)r * top_k + k] != e) continue;
                    float rw = h_wts[(size_t)r * top_k + k];
                    std::vector<float> xr((size_t)hidden_dim);
                    for (int32_t d = 0; d < hidden_dim; ++d) {
                        xr[(size_t)d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
                    }
                    std::vector<float> g_out, u_out, act((size_t)inter_dim), d_out;
                    exl3_had_matvec_ref(xr.data(), hidden_dim, inter_dim, wg, h_g_suh[e], h_g_svh[e], g_out);
                    exl3_had_matvec_ref(xr.data(), hidden_dim, inter_dim, wu, h_u_suh[e], h_u_svh[e], u_out);
                    for (int32_t i = 0; i < inter_dim; ++i) {
                        act[(size_t)i] = f16_to_f32(f32_to_f16(silu_f32(g_out[(size_t)i]) * u_out[(size_t)i]));
                    }
                    exl3_had_matvec_ref(act.data(), inter_dim, hidden_dim, wd, h_d_suh[e], h_d_svh[e], d_out);
                    for (int32_t d = 0; d < hidden_dim; ++d) {
                        h_ref[(size_t)r * hidden_dim + d] += rw * d_out[(size_t)d];
                    }
                }
            }
        }

        half* d_hidden = (half*)alloc_copy(h_hidden.data(), h_hidden.size() * sizeof(half));
        int32_t* d_eids = (int32_t*)alloc_copy(h_eids.data(), h_eids.size() * sizeof(int32_t));
        float* d_wts = (float*)alloc_copy(h_wts.data(), h_wts.size() * sizeof(float));

        const void* const* d_g_tr  = (const void* const*)alloc_copy(g_tr_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_g_suh = (const void* const*)alloc_copy(g_suh_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_g_svh = (const void* const*)alloc_copy(g_svh_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_u_tr  = (const void* const*)alloc_copy(u_tr_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_u_suh = (const void* const*)alloc_copy(u_suh_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_u_svh = (const void* const*)alloc_copy(u_svh_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_d_tr  = (const void* const*)alloc_copy(d_tr_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_d_suh = (const void* const*)alloc_copy(d_suh_ptrs.data(), num_experts * sizeof(void*));
        const void* const* d_d_svh = (const void* const*)alloc_copy(d_svh_ptrs.data(), num_experts * sizeof(void*));

        uint8_t* d_gbpw = (mode == 1) ? (uint8_t*)alloc_copy(h_gate_bpw, sizeof(h_gate_bpw)) : nullptr;
        uint8_t* d_ubpw = (mode == 1) ? (uint8_t*)alloc_copy(h_up_bpw, sizeof(h_up_bpw)) : nullptr;
        uint8_t* d_dbpw = (mode == 1) ? (uint8_t*)alloc_copy(h_down_bpw, sizeof(h_down_bpw)) : nullptr;

        half* d_scratch = nullptr;
        half* d_out = nullptr;
        const size_t scratch_elems = (size_t)rows * top_k * inter_dim * 2u;
        const size_t out_elems = (size_t)rows * hidden_dim;
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(half)));
        allocs.push_back(d_scratch);
        allocs.push_back(d_out);

        poison_f16(d_scratch, scratch_elems);
        poison_f16(d_out, out_elems);

        ES_CHECK(es_moe_experts_exl3_mixed(
            d_hidden, d_eids, d_wts,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out,
            rows, hidden_dim, inter_dim, top_k,
            gate_up_bpw, down_bpw, d_gbpw, d_ubpw, d_dbpw,
            cb, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(out_elems);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), out_elems);
        bool clean = !has_nan_or_inf_f16(h_got);
        bool pass = clean && (e.max_abs < 3e-2f) && (e.rel_l2 < 2e-2f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_moe_experts_exl3_mixed(
                d_hidden, d_eids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out,
                rows, hidden_dim, inter_dim, top_k,
                gate_up_bpw, down_bpw, d_gbpw, d_ubpw, d_dbpw,
                cb, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "moe_experts_exl3_mixed_%s",
                      mode == 0 ? "uniform4_3" : "per_expert");
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        for (void* p : allocs) CUDA_CHECK(cudaFree(p));
    }
}

void test_moe_route_and_gemv(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t hidden_dim = 64;
    const int32_t num_experts = 16;
    const int32_t top_k = 4;

    Xorshift32 rng(0x110E02u);
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<float> h_logits((size_t)rows * num_experts);
    std::vector<half> h_weights((size_t)num_experts * hidden_dim * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.5f, 0.5f);
    fill_rand_f32(h_logits, rng, -2.0f, 2.0f);
    fill_rand_f16(h_weights, rng, -0.3f, 0.3f);

    // CPU reference
    std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        const float* lg = h_logits.data() + (size_t)r * num_experts;
        double mx = -1e30;
        for (int32_t e = 0; e < num_experts; ++e) mx = std::max(mx, (double)lg[e]);
        std::vector<double> probs((size_t)num_experts);
        double sum = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) {
            probs[(size_t)e] = std::exp((double)lg[e] - mx);
            sum += probs[(size_t)e];
        }
        for (int32_t e = 0; e < num_experts; ++e) probs[(size_t)e] /= sum;

        std::vector<int32_t> order((size_t)num_experts);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (lg[a] != lg[b]) return lg[a] > lg[b];
            return a < b;
        });

        for (int32_t col = 0; col < hidden_dim; ++col) {
            double col_acc = 0.0;
            for (int32_t k = 0; k < top_k; ++k) {
                int32_t eid = order[(size_t)k];
                double rw = probs[(size_t)eid];
                double dot = 0.0;
                const half* w_row = h_weights.data() + ((size_t)eid * hidden_dim + col) * hidden_dim;
                for (int32_t i = 0; i < hidden_dim; ++i) {
                    dot += (double)f16_to_f32(h_hidden[(size_t)r * hidden_dim + i]) *
                           (double)f16_to_f32(w_row[i]);
                }
                col_acc += dot * rw;
            }
            h_ref[(size_t)r * hidden_dim + col] = (float)col_acc;
        }
    }

    half *d_hidden = nullptr, *d_weights = nullptr, *d_out = nullptr;
    float* d_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights, h_weights.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(half), cudaMemcpyHostToDevice));
    poison_f16(d_out, h_ref.size());

    ES_CHECK(es_moe_route_and_gemv(
        d_hidden, d_logits, d_weights, d_out,
        rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_got(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), h_ref.size());
    bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 5e-3f) && (e.rel_l2 < 5e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_route_and_gemv(
            d_hidden, d_logits, d_weights, d_out,
            rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
    }, args.warmup, args.iters);

    report_case("moe_route_and_gemv", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_out));
}

void test_moe_topk_with_shared_f32(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t hidden_dim = 128;
    const int32_t num_experts = 16;
    const int32_t top_k = 4;
    const int32_t norm_topk_prob = 1;
    const int32_t stride = top_k + 1;

    Xorshift32 rng(0x110E03u);
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<half> h_router_w((size_t)num_experts * hidden_dim);
    std::vector<half> h_shared_w((size_t)hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.5f, 0.5f);
    fill_rand_f16(h_router_w, rng, -0.4f, 0.4f);
    fill_rand_f16(h_shared_w, rng, -0.4f, 0.4f);

    std::vector<int32_t> ref_ids((size_t)rows * stride);
    std::vector<float> ref_wts((size_t)rows * stride);
    std::vector<float> ref_sg((size_t)rows);

    for (int32_t r = 0; r < rows; ++r) {
        std::vector<double> logits((size_t)num_experts, 0.0);
        for (int32_t e = 0; e < num_experts; ++e) {
            double dot = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                dot += (double)f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]) *
                       (double)f16_to_f32(h_router_w[(size_t)e * hidden_dim + d]);
            }
            logits[(size_t)e] = dot;
        }
        double sg_dot = 0.0;
        for (int32_t d = 0; d < hidden_dim; ++d) {
            sg_dot += (double)f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]) *
                      (double)f16_to_f32(h_shared_w[(size_t)d]);
        }
        double sg = 1.0 / (1.0 + std::exp(-sg_dot));
        ref_sg[(size_t)r] = (float)sg;

        double mx = *std::max_element(logits.begin(), logits.end());
        std::vector<double> probs((size_t)num_experts);
        double sum = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) {
            probs[(size_t)e] = std::exp(logits[(size_t)e] - mx);
            sum += probs[(size_t)e];
        }
        for (int32_t e = 0; e < num_experts; ++e) probs[(size_t)e] /= sum;

        std::vector<int32_t> order((size_t)num_experts);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (logits[(size_t)a] != logits[(size_t)b]) return logits[(size_t)a] > logits[(size_t)b];
            return a < b;
        });

        double top_sum = 0.0;
        for (int32_t k = 0; k < top_k; ++k) top_sum += probs[(size_t)order[(size_t)k]];
        for (int32_t k = 0; k < top_k; ++k) {
            ref_ids[(size_t)r * stride + k] = order[(size_t)k];
            ref_wts[(size_t)r * stride + k] = (float)(probs[(size_t)order[(size_t)k]] / top_sum);
        }
        ref_ids[(size_t)r * stride + top_k] = num_experts;
        ref_wts[(size_t)r * stride + top_k] = (float)sg;
    }

    half *d_hidden = nullptr, *d_router_w = nullptr, *d_shared_w = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_sg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_router_w, h_router_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_shared_w, h_shared_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, ref_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, ref_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg, ref_sg.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_router_w, h_router_w.data(), h_router_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shared_w, h_shared_w.data(), h_shared_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    poison_i32(d_ids, ref_ids.size());
    poison_f32(d_wts, ref_wts.size());
    poison_f32(d_sg, ref_sg.size());

    ES_CHECK(es_moe_topk_with_shared_f32(
        d_hidden, d_router_w, d_shared_w, d_ids, d_wts, d_sg,
        rows, hidden_dim, num_experts, top_k, norm_topk_prob, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_ids(ref_ids.size());
    std::vector<float> got_wts(ref_wts.size());
    std::vector<float> got_sg(ref_sg.size());
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts, got_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sg.data(), d_sg, got_sg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    ErrStats ew = compute_err_f32(got_wts.data(), ref_wts.data(), ref_wts.size());
    ErrStats es = compute_err_f32(got_sg.data(), ref_sg.data(), ref_sg.size());
    float max_err = std::max(ew.max_abs, es.max_abs);
    float rel_l2 = std::max(ew.rel_l2, es.rel_l2);
    bool ids_ok = (got_ids == ref_ids);
    bool pass = ids_ok && !has_nan_or_inf_f32(got_wts) && !has_nan_or_inf_f32(got_sg) &&
                (max_err < 1e-3f) && (rel_l2 < 1e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_topk_with_shared_f32(
            d_hidden, d_router_w, d_shared_w, d_ids, d_wts, d_sg,
            rows, hidden_dim, num_experts, top_k, norm_topk_prob, nullptr));
    }, args.warmup, args.iters);

    report_case("moe_topk_with_shared_f32", pass, max_err, rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_router_w));
    CUDA_CHECK(cudaFree(d_shared_w));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_sg));
}

// ============================================================================
// 2. GEMV (3): es_gemv_dense_dual, es_gemv_exl3, es_gemv_nvfp4
// ============================================================================

void test_gemv_dense_dual(const TestArgs& args, int& fails) {
    const int32_t row_cases[2] = {4, 16};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = row_cases[ci];
        const int32_t k = 256;
        const int32_t n_a = 64;
        const int32_t n_b = 48;

        Xorshift32 rng(0x6E3701u + (uint32_t)ci);
        std::vector<half> h_x((size_t)rows * k);
        std::vector<half> h_wa((size_t)n_a * k);
        std::vector<half> h_wb((size_t)n_b * k);
        fill_rand_f16(h_x, rng, -0.5f, 0.5f);
        fill_rand_f16(h_wa, rng, -0.4f, 0.4f);
        fill_rand_f16(h_wb, rng, -0.4f, 0.4f);

        std::vector<float> ref_a((size_t)rows * n_a);
        std::vector<float> ref_b((size_t)rows * n_b);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t n = 0; n < n_a; ++n) {
                double acc = 0.0;
                for (int32_t j = 0; j < k; ++j) {
                    acc += (double)f16_to_f32(h_x[(size_t)r * k + j]) *
                           (double)f16_to_f32(h_wa[(size_t)n * k + j]);
                }
                ref_a[(size_t)r * n_a + n] = (float)acc;
            }
            for (int32_t n = 0; n < n_b; ++n) {
                double acc = 0.0;
                for (int32_t j = 0; j < k; ++j) {
                    acc += (double)f16_to_f32(h_x[(size_t)r * k + j]) *
                           (double)f16_to_f32(h_wb[(size_t)n * k + j]);
                }
                ref_b[(size_t)r * n_b + n] = (float)acc;
            }
        }

        half *d_x = nullptr, *d_wa = nullptr, *d_wb = nullptr, *d_ya = nullptr, *d_yb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_wa, h_wa.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_wb, h_wb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, ref_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, ref_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_ya, ref_a.size());
        poison_f16(d_yb, ref_b.size());

        ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_a(ref_a.size()), got_b(ref_b.size());
        CUDA_CHECK(cudaMemcpy(got_a.data(), d_ya, got_a.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_b.data(), d_yb, got_b.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats ea = compute_err_f16(got_a.data(), ref_a.data(), ref_a.size());
        ErrStats eb = compute_err_f16(got_b.data(), ref_b.data(), ref_b.size());
        float max_err = std::max(ea.max_abs, eb.max_abs);
        float rel_l2 = std::max(ea.rel_l2, eb.rel_l2);
        bool pass = !has_nan_or_inf_f16(got_a) && !has_nan_or_inf_f16(got_b) &&
                    (max_err < 5e-3f) && (rel_l2 < 2e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_dense_dual(d_x, d_wa, d_ya, n_a, d_wb, d_yb, n_b, rows, k, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "gemv_dense_dual_r%d", rows);
        report_case(label, pass, max_err, rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_wa));
        CUDA_CHECK(cudaFree(d_wb));
        CUDA_CHECK(cudaFree(d_ya));
        CUDA_CHECK(cudaFree(d_yb));
    }
}

inline float decode_exl3_legacy_state_cpu(uint16_t state, int32_t cb) {
    uint32_t s = (uint32_t)state;
    if (cb == 1) {
        uint32_t p = (s * 0xCBAC1FEDu) & 0xFFFFFFFFu;
        int32_t q = (int32_t)(p >> 16) - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    } else if (cb == 2) {
        uint32_t p = (s * 0x83DCD12Du) & 0xFFFFFFFFu;
        int32_t q = (int32_t)(p >> 16) - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    } else {
        uint32_t x = s ^ (s >> 5);
        x = (x * 0x9E37u) & 0xFFFFu;
        int32_t q = (int32_t)x - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    }
}


inline float decode_e2m1_nib_cpu(uint8_t nib) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

void test_gemv_nvfp4(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t k_dim = 256;
    const int32_t n_dim = 64;
    const float global_scale = 0.75f;
    const int32_t half_k = (k_dim + 1) / 2;
    const int32_t sc_k = (k_dim + 15) / 16;

    Xorshift32 rng(0x6E3703u);
    std::vector<half> h_x((size_t)rows * k_dim);
    std::vector<uint8_t> h_w((size_t)n_dim * half_k);
    std::vector<__nv_fp8_e4m3> h_sc((size_t)n_dim * sc_k);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    for (uint8_t& b : h_w) b = (uint8_t)(rng.next_u32() & 0xFFu);
    for (__nv_fp8_e4m3& s : h_sc) s = __nv_fp8_e4m3(rng.next_f32(0.05f, 0.5f));

    std::vector<float> h_ref((size_t)rows * n_dim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t col = 0; col < n_dim; ++col) {
            double acc = 0.0;
            for (int32_t blk = 0; blk < sc_k; ++blk) {
                __nv_fp8_e4m3 sf = h_sc[(size_t)col * sc_k + blk];
                sf.__x &= 0x7Fu;
                double sc = (double)(float)sf;
                double blk_sum = 0.0;
                for (int32_t p = 0; p < 8; ++p) {
                    int32_t k0 = blk * 16 + p * 2;
                    uint8_t bv = h_w[(size_t)col * half_k + blk * 8 + p];
                    double w0 = (double)decode_e2m1_nib_cpu(bv & 0x0Fu);
                    double w1 = (double)decode_e2m1_nib_cpu((bv >> 4) & 0x0Fu);
                    blk_sum += (double)f16_to_f32(h_x[(size_t)r * k_dim + k0]) * w0 +
                               (double)f16_to_f32(h_x[(size_t)r * k_dim + k0 + 1]) * w1;
                }
                acc += blk_sum * sc;
            }
            h_ref[(size_t)r * n_dim + col] = (float)(acc * (double)global_scale);
        }
    }

    half *d_x = nullptr, *d_y = nullptr;
    uint8_t* d_w = nullptr;
    __nv_fp8_e4m3* d_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMalloc(&d_y, h_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));
    poison_f16(d_y, h_ref.size());

    ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_y, rows, k_dim, n_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_got(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), h_ref.size());
    bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 2e-2f) && (e.rel_l2 < 2e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gemv_nvfp4(d_x, d_w, d_sc, global_scale, d_y, rows, k_dim, n_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("gemv_nvfp4", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_y));
}

// ============================================================================
// 3. GR-Mix / HC / PLE (6): es_hc_expand_f32, es_gr_apply_f32, es_gr_mix,
//    es_quant_hc_int8_row, es_ple_inject_slot_f32, es_ple_inject_verify_slot_f32
// ============================================================================

void test_hc_expand_f32(const TestArgs& args, int& fails) {
    const int32_t rows = 16;
    const int32_t hidden_dim = 256;
    const int32_t hc_mult = 4;

    Xorshift32 rng(0x4C0001u);
    std::vector<half> h_x((size_t)rows * hidden_dim);
    fill_rand_f16(h_x, rng, -2.0f, 2.0f);

    std::vector<float> h_ref((size_t)rows * hc_mult * hidden_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < hc_mult; ++h) {
            for (int32_t d = 0; d < hidden_dim; ++d) {
                h_ref[((size_t)r * hc_mult + h) * hidden_dim + d] =
                    f16_to_f32(h_x[(size_t)r * hidden_dim + d]);
            }
        }
    }

    half* d_x = nullptr;
    float* d_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_s, h_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    poison_f32(d_s, h_ref.size());

    ES_CHECK(es_hc_expand_f32(d_x, d_s, rows, hidden_dim, hc_mult, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_got(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_s, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());
    bool pass = !has_nan_or_inf_f32(h_got) && (e.max_abs == 0.0f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_hc_expand_f32(d_x, d_s, rows, hidden_dim, hc_mult, nullptr));
    }, args.warmup, args.iters);

    report_case("hc_expand_f32", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_s));
}

void test_gr_apply_f32(const TestArgs& args, int& fails) {
    const int32_t rows = 16;
    const int32_t hidden_dim = 256;
    const int32_t hc_mult = 4;

    Xorshift32 rng(0x4C0002u);
    std::vector<float> h_s0((size_t)rows * hc_mult * hidden_dim);
    std::vector<half> h_sub((size_t)rows * hidden_dim);
    std::vector<float> h_pw((size_t)rows * hc_mult);
    fill_rand_f32(h_s0, rng, -1.0f, 1.0f);
    fill_rand_f16(h_sub, rng, -1.0f, 1.0f);
    fill_rand_f32(h_pw, rng, -0.5f, 1.5f);

    std::vector<float> h_ref = h_s0;
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < hc_mult; ++h) {
            float pw = h_pw[(size_t)r * hc_mult + h];
            for (int32_t d = 0; d < hidden_dim; ++d) {
                h_ref[((size_t)r * hc_mult + h) * hidden_dim + d] +=
                    pw * f16_to_f32(h_sub[(size_t)r * hidden_dim + d]);
            }
        }
    }

    float *d_s = nullptr, *d_pw = nullptr;
    half* d_sub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, h_s0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pw, h_pw.size() * sizeof(float)));
    poison_f32(d_s, h_s0.size());
    CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_gr_apply_f32(d_s, d_sub, d_pw, rows, hidden_dim, hc_mult, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_got(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_s, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f32(h_got.data(), h_ref.data(), h_ref.size());
    bool pass = !has_nan_or_inf_f32(h_got) && (e.max_abs < 1e-6f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_f32(d_s, d_sub, d_pw, rows, hidden_dim, hc_mult, nullptr));
    }, args.warmup, args.iters);

    report_case("gr_apply_f32", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_sub));
    CUDA_CHECK(cudaFree(d_pw));
}



void ple_inject_slot_cpu_ref(
    std::vector<float>& streams,
    const std::vector<half>& key_f16,
    const std::vector<half>& val_f16,
    const std::vector<half>& norm_key_w,
    const std::vector<half>& norm_query_w,
    const std::vector<half>& norm_conv_w,
    const std::vector<half>& conv1d_w,
    std::vector<float>& conv_state,
    int32_t slot, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, float eps)
{
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t win = (conv_k - 1) * dilation;
    const double gate_scale = 1.0 / std::sqrt((double)hidden_dim);

    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < hc_mult; ++h) {
            const int32_t base = h * hidden_dim;
            const size_t s_base = (size_t)r * hc_hidden + base;
            const size_t v_base = (size_t)r * hidden_dim;

            double sq_k = 0.0, sq_q = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                double kv = (double)f16_to_f32(key_f16[s_base + d]);
                double qv = (double)streams[s_base + d];
                sq_k += kv * kv;
                sq_q += qv * qv;
            }
            double inv_k = 1.0 / std::sqrt(sq_k / (double)hidden_dim + (double)eps);
            double inv_q = 1.0 / std::sqrt(sq_q / (double)hidden_dim + (double)eps);

            double dot = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                double nkw = 1.0 + (double)f16_to_f32(norm_key_w[(size_t)base + d]);
                double nqw = 1.0 + (double)f16_to_f32(norm_query_w[(size_t)base + d]);
                double kn = (double)f16_to_f32(key_f16[s_base + d]) * inv_k * nkw;
                double qn = (double)streams[s_base + d] * inv_q * nqw;
                dot += qn * kn;
            }
            double g = dot * gate_scale;
            double ag = std::max(std::fabs(g), 1e-6);
            double ss = (g > 0.0) ? std::sqrt(ag) : ((g < 0.0) ? -std::sqrt(ag) : 0.0);
            double sig = 1.0 / (1.0 + std::exp(-ss));

            std::vector<double> gv((size_t)hidden_dim);
            double sq_c = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                gv[(size_t)d] = sig * (double)f16_to_f32(val_f16[v_base + d]);
                streams[s_base + d] = (float)((double)streams[s_base + d] + gv[(size_t)d]);
                sq_c += gv[(size_t)d] * gv[(size_t)d];
            }
            double inv_c = 1.0 / std::sqrt(sq_c / (double)hidden_dim + (double)eps);

            const size_t slot_st_base = (size_t)slot * win * hc_hidden + base;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                double ncw = 1.0 + (double)f16_to_f32(norm_conv_w[(size_t)base + d]);
                double gn = gv[(size_t)d] * inv_c * ncw;
                int32_t c = base + d;
                double conv_sum = gn * (double)f16_to_f32(conv1d_w[(size_t)c * conv_k + (conv_k - 1)]);
                for (int32_t tap = 0; tap < conv_k - 1; ++tap) {
                    int32_t hist_t = win - (conv_k - 1 - tap) * dilation;
                    if (hist_t >= 0 && hist_t < win) {
                        double hv = (double)conv_state[slot_st_base + (size_t)hist_t * hc_hidden + d];
                        conv_sum += hv * (double)f16_to_f32(conv1d_w[(size_t)c * conv_k + tap]);
                    }
                }
                for (int32_t t = 0; t < win - 1; ++t) {
                    conv_state[slot_st_base + (size_t)t * hc_hidden + d] =
                        conv_state[slot_st_base + (size_t)(t + 1) * hc_hidden + d];
                }
                conv_state[slot_st_base + (size_t)(win - 1) * hc_hidden + d] = (float)gn;
                streams[s_base + d] = (float)((double)streams[s_base + d] + conv_sum / (1.0 + std::exp(-conv_sum)));
            }
        }
    }
}

void run_ple_slot_test_impl(bool verify_variant, int32_t rows, int32_t slot,
                            const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 128;
    const int32_t hc_mult = 4;
    const int32_t conv_k = 4;
    const int32_t dilation = 2;
    const int32_t max_slots = 4;
    const float eps = 1e-6f;
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t win = (conv_k - 1) * dilation;

    Xorshift32 rng(0x51E001u + (verify_variant ? 100u : 0u) + (uint32_t)rows);
    std::vector<float> h_s0((size_t)rows * hc_hidden);
    std::vector<half> h_key((size_t)rows * hc_hidden);
    std::vector<half> h_val((size_t)rows * hidden_dim);
    std::vector<half> h_nkw((size_t)hc_hidden);
    std::vector<half> h_nqw((size_t)hc_hidden);
    std::vector<half> h_ncw((size_t)hc_hidden);
    std::vector<half> h_cw((size_t)hc_hidden * conv_k);
    std::vector<float> h_cstate0((size_t)max_slots * win * hc_hidden);

    fill_rand_f32(h_s0, rng, -0.5f, 0.5f);
    fill_rand_f16(h_key, rng, -0.5f, 0.5f);
    fill_rand_f16(h_val, rng, -0.5f, 0.5f);
    fill_rand_f16(h_nkw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nqw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_ncw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f32(h_cstate0, rng, -0.5f, 0.5f);

    std::vector<float> ref_s = h_s0;
    std::vector<float> ref_cs = h_cstate0;
    ple_inject_slot_cpu_ref(
        ref_s, h_key, h_val, h_nkw, h_nqw, h_ncw, h_cw, ref_cs,
        slot, rows, hidden_dim, hc_mult, conv_k, dilation, eps);

    float *d_s = nullptr, *d_cs = nullptr;
    half *d_key = nullptr, *d_val = nullptr, *d_nkw = nullptr;
    half *d_nqw = nullptr, *d_ncw = nullptr, *d_cw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, h_s0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cs, h_cstate0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nkw, h_nkw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nqw, h_nqw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ncw, h_ncw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));

    poison_f32(d_s, h_s0.size());
    poison_f32(d_cs, h_cstate0.size());
    CUDA_CHECK(cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cs, h_cstate0.data(), h_cstate0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nkw, h_nkw.data(), h_nkw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nqw, h_nqw.data(), h_nqw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ncw, h_ncw.data(), h_ncw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));

    if (verify_variant) {
        ES_CHECK(es_ple_inject_verify_slot_f32(
            d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
            slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
    } else {
        ES_CHECK(es_ple_inject_slot_f32(
            d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
            slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_s(ref_s.size()), got_cs(ref_cs.size());
    CUDA_CHECK(cudaMemcpy(got_s.data(), d_s, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_cs.data(), d_cs, got_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));

    ErrStats es_err = compute_err_f32(got_s.data(), ref_s.data(), ref_s.size());
    ErrStats ec_err = compute_err_f32(got_cs.data(), ref_cs.data(), ref_cs.size());
    float max_err = std::max(es_err.max_abs, ec_err.max_abs);
    float rel_l2 = std::max(es_err.rel_l2, ec_err.rel_l2);
    bool pass = !has_nan_or_inf_f32(got_s) && !has_nan_or_inf_f32(got_cs) &&
                (max_err < 1e-4f) && (rel_l2 < 1e-4f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        if (verify_variant) {
            ES_CHECK(es_ple_inject_verify_slot_f32(
                d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
                slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
        } else {
            ES_CHECK(es_ple_inject_slot_f32(
                d_s, d_key, d_val, d_nkw, d_nqw, d_ncw, d_cw, d_cs,
                slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr));
        }
    }, args.warmup, args.iters);

    char label[64];
    std::snprintf(label, sizeof(label), "%s_r%d_s%d",
                  verify_variant ? "ple_inject_verify_slot_f32" : "ple_inject_slot_f32",
                  rows, slot);
    report_case(label, pass, max_err, rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_cs));
    CUDA_CHECK(cudaFree(d_key));
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_nkw));
    CUDA_CHECK(cudaFree(d_nqw));
    CUDA_CHECK(cudaFree(d_ncw));
    CUDA_CHECK(cudaFree(d_cw));
}

// ============================================================================
// 4. Ops / Gates / Embed (7):
//    es_attn_sigmoid_gate_f16, es_attn_sigmoid_gate_suh_had_f16,
//    es_deinterleave_q_gate_f16, es_embed_lookup_f16,
//    es_gate_scaled_residual_add_f16, es_rmsnorm_grouped_f32_f16,
//    es_retro_attn_revise_f16
// ============================================================================

void test_attn_sigmoid_gate_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {128, 66};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 4;
        const int32_t num_q_heads = 8;
        const int32_t head_dim = hd_cases[ci];
        const size_t total = (size_t)rows * num_q_heads * head_dim;

        Xorshift32 rng(0x0A1001u + (uint32_t)ci);
        std::vector<half> h_qint(total * 2u);
        std::vector<half> h_in(total);
        fill_rand_f16(h_qint, rng, -3.0f, 3.0f);
        fill_rand_f16(h_in, rng, -2.0f, 2.0f);

        std::vector<float> h_ref(total);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < num_q_heads; ++h) {
                size_t hi = (size_t)r * num_q_heads + h;
                for (int32_t d = 0; d < head_dim; ++d) {
                    float g = f16_to_f32(h_qint[(hi * 2u + 1u) * head_dim + d]);
                    float v = f16_to_f32(h_in[hi * head_dim + d]);
                    h_ref[hi * head_dim + d] = v * sigmoid_f32(g);
                }
            }
        }

        half *d_qint = nullptr, *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qint, h_qint.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_in, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_qint, h_qint.data(), h_qint.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, total);

        ES_CHECK(es_attn_sigmoid_gate_f16(d_qint, d_in, d_out, rows, num_q_heads, head_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(total);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 2e-3f) && (e.rel_l2 < 1e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_attn_sigmoid_gate_f16(d_qint, d_in, d_out, rows, num_q_heads, head_dim, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "attn_sigmoid_gate_f16_hd%d", head_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_qint));
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
    }
}

void test_attn_sigmoid_gate_suh_had_f16(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t hidden_dim = 512;
    const size_t total = (size_t)rows * hidden_dim;

    Xorshift32 rng(0x0A1002u);
    std::vector<half> h_attn(total), h_gate(total), h_suh((size_t)hidden_dim);
    fill_rand_f16(h_attn, rng, -1.0f, 1.0f);
    fill_rand_f16(h_gate, rng, -2.0f, 2.0f);
    for (int32_t d = 0; d < hidden_dim; ++d) {
        h_suh[(size_t)d] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    }

    std::vector<float> h_ref(total);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t d = 0; d < hidden_dim; ++d) {
            float a = f16_to_f32(h_attn[(size_t)r * hidden_dim + d]);
            float g = f16_to_f32(h_gate[(size_t)r * hidden_dim + d]);
            float s = f16_to_f32(h_suh[(size_t)d]);
            h_ref[(size_t)r * hidden_dim + d] = (a * sigmoid_f32(g)) * s;
        }
        exl3_ref::fwht128_f32(h_ref.data() + (size_t)r * hidden_dim, hidden_dim);
    }

    half *d_attn = nullptr, *d_gate = nullptr, *d_suh = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_attn, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_attn, h_attn.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
    poison_f16(d_out, total);

    ES_CHECK(es_attn_sigmoid_gate_suh_had_f16(d_attn, d_gate, d_suh, d_out, rows, hidden_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_got(total);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
    bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 3e-3f) && (e.rel_l2 < 2e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_attn_sigmoid_gate_suh_had_f16(d_attn, d_gate, d_suh, d_out, rows, hidden_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("attn_sigmoid_gate_suh_had_f16", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_attn));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_out));
}

void test_deinterleave_q_gate_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {128, 70};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 4;
        const int32_t num_q_heads = 8;
        const int32_t head_dim = hd_cases[ci];
        const size_t total = (size_t)rows * num_q_heads * head_dim;

        Xorshift32 rng(0x0A1003u + (uint32_t)ci);
        std::vector<half> h_src(total * 2u);
        fill_rand_f16(h_src, rng, -5.0f, 5.0f);

        std::vector<float> ref_q(total), ref_g(total);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < num_q_heads; ++h) {
                size_t hi = (size_t)r * num_q_heads + h;
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref_q[hi * head_dim + d] = f16_to_f32(h_src[(hi * 2u + 0u) * head_dim + d]);
                    ref_g[hi * head_dim + d] = f16_to_f32(h_src[(hi * 2u + 1u) * head_dim + d]);
                }
            }
        }

        half *d_src = nullptr, *d_q = nullptr, *d_g = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, h_src.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_g, total * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_q, total);
        poison_f16(d_g, total);

        ES_CHECK(es_deinterleave_q_gate_f16(d_src, d_q, d_g, rows, num_q_heads, head_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_q(total), got_g(total);
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, total * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_g.data(), d_g, total * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats eq = compute_err_f16(got_q.data(), ref_q.data(), total);
        ErrStats eg = compute_err_f16(got_g.data(), ref_g.data(), total);
        float max_err = std::max(eq.max_abs, eg.max_abs);
        float rel_l2 = std::max(eq.rel_l2, eg.rel_l2);
        bool pass = !has_nan_or_inf_f16(got_q) && !has_nan_or_inf_f16(got_g) && (max_err == 0.0f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_deinterleave_q_gate_f16(d_src, d_q, d_g, rows, num_q_heads, head_dim, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "deinterleave_q_gate_f16_hd%d", head_dim);
        report_case(label, pass, max_err, rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_g));
    }
}

void test_embed_lookup_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {256, 130};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 8;
        const int32_t hidden_dim = hd_cases[ci];
        const int32_t vocab_size = 64;

        Xorshift32 rng(0x0A1004u + (uint32_t)ci);
        std::vector<half> h_emb((size_t)vocab_size * hidden_dim);
        fill_rand_f16(h_emb, rng, -2.0f, 2.0f);

        // Include valid IDs + out-of-range IDs (-1 and vocab_size) to verify zero-fill
        std::vector<int32_t> h_toks = {0, 5, 63, -1, 17, vocab_size, 42, 11};
        std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
        for (int32_t r = 0; r < rows; ++r) {
            int32_t tok = h_toks[(size_t)r];
            if (tok >= 0 && tok < vocab_size) {
                for (int32_t d = 0; d < hidden_dim; ++d) {
                    h_ref[(size_t)r * hidden_dim + d] = f16_to_f32(h_emb[(size_t)tok * hidden_dim + d]);
                }
            }
        }

        int32_t* d_toks = nullptr;
        half *d_emb = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_ref.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, h_ref.size());

        ES_CHECK(es_embed_lookup_f16(d_toks, d_emb, d_out, rows, hidden_dim, vocab_size, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(h_ref.size());
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), h_ref.size());
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs == 0.0f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_embed_lookup_f16(d_toks, d_emb, d_out, rows, hidden_dim, vocab_size, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "embed_lookup_f16_hd%d", hidden_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_toks));
        CUDA_CHECK(cudaFree(d_emb));
        CUDA_CHECK(cudaFree(d_out));
    }
}

void test_gate_scaled_residual_add_f16(const TestArgs& args, int& fails) {
    const int32_t hd_cases[2] = {256, 130};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows = 8;
        const int32_t hidden_dim = hd_cases[ci];
        const size_t total = (size_t)rows * hidden_dim;

        Xorshift32 rng(0x0A1005u + (uint32_t)ci);
        std::vector<half> h_dst0(total), h_add(total);
        std::vector<float> h_gate((size_t)rows);
        fill_rand_f16(h_dst0, rng, -2.0f, 2.0f);
        fill_rand_f16(h_add, rng, -2.0f, 2.0f);
        fill_rand_f32(h_gate, rng, 0.0f, 1.0f);

        std::vector<float> h_ref(total);
        for (int32_t r = 0; r < rows; ++r) {
            float g = h_gate[(size_t)r];
            for (int32_t d = 0; d < hidden_dim; ++d) {
                size_t idx = (size_t)r * hidden_dim + d;
                h_ref[idx] = f16_to_f32(h_dst0[idx]) + g * f16_to_f32(h_add[idx]);
            }
        }

        half *d_dst = nullptr, *d_add = nullptr;
        float* d_gate = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dst, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_add, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
        poison_f16(d_dst, total);
        CUDA_CHECK(cudaMemcpy(d_dst, h_dst0.data(), total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_add, h_add.data(), total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_gate_scaled_residual_add_f16(d_dst, d_add, d_gate, rows, hidden_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(total);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 3e-3f) && (e.rel_l2 < 1e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gate_scaled_residual_add_f16(d_dst, d_add, d_gate, rows, hidden_dim, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "gate_scaled_residual_add_f16_hd%d", hidden_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_dst));
        CUDA_CHECK(cudaFree(d_add));
        CUDA_CHECK(cudaFree(d_gate));
    }
}

void test_rmsnorm_grouped_f32_f16(const TestArgs& args, int& fails) {
    const int32_t gd_cases[2] = {256, 130};
    for (int ci = 0; ci < 2; ++ci) {
        const int32_t rows_total = 16;
        const int32_t num_groups = 4;
        const int32_t group_dim = gd_cases[ci];
        const float eps = 1e-6f;
        const int32_t unit_offset = (ci == 0) ? 1 : 0;
        const size_t total = (size_t)rows_total * group_dim;

        Xorshift32 rng(0x0A1006u + (uint32_t)ci);
        std::vector<float> h_x(total);
        std::vector<half> h_w((size_t)num_groups * group_dim);
        fill_rand_f32(h_x, rng, -2.0f, 2.0f);
        fill_rand_f16(h_w, rng, -0.5f, 1.5f);

        std::vector<float> h_ref(total);
        const double bias = unit_offset ? 1.0 : 0.0;
        for (int32_t s = 0; s < rows_total; ++s) {
            double sq = 0.0;
            for (int32_t d = 0; d < group_dim; ++d) {
                double v = (double)h_x[(size_t)s * group_dim + d];
                sq += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(sq / (double)group_dim + (double)eps);
            int32_t g = s % num_groups;
            for (int32_t d = 0; d < group_dim; ++d) {
                double w = (double)f16_to_f32(h_w[(size_t)g * group_dim + d]) + bias;
                h_ref[(size_t)s * group_dim + d] = (float)((double)h_x[(size_t)s * group_dim + d] * inv_rms * w);
            }
        }

        float* d_x = nullptr;
        half *d_w = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16(d_out, total);

        ES_CHECK(es_rmsnorm_grouped_f32_f16(
            d_x, d_w, d_out, rows_total, num_groups, group_dim, eps, unit_offset, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_got(total);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 5e-3f) && (e.rel_l2 < 1e-3f);

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_rmsnorm_grouped_f32_f16(
                d_x, d_w, d_out, rows_total, num_groups, group_dim, eps, unit_offset, nullptr));
        }, args.warmup, args.iters);

        char label[64];
        std::snprintf(label, sizeof(label), "rmsnorm_grouped_f32_f16_gd%d", group_dim);
        report_case(label, pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
    }
}

void test_retro_attn_revise_f16(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t num_heads = 8;
    const int32_t head_dim = 128;
    const size_t total = (size_t)rows * num_heads * head_dim;

    Xorshift32 rng(0x0A1007u);
    std::vector<half> h_out0(total), h_delta(total);
    std::vector<float> h_alpha((size_t)rows * num_heads);
    fill_rand_f16(h_out0, rng, -2.0f, 2.0f);
    fill_rand_f16(h_delta, rng, -2.0f, 2.0f);
    fill_rand_f32(h_alpha, rng, 0.0f, 1.0f);

    std::vector<float> h_ref(total);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t h = 0; h < num_heads; ++h) {
            size_t hi = (size_t)r * num_heads + h;
            float a = h_alpha[hi];
            for (int32_t d = 0; d < head_dim; ++d) {
                size_t idx = hi * head_dim + d;
                h_ref[idx] = (1.0f - a) * f16_to_f32(h_out0[idx]) + a * f16_to_f32(h_delta[idx]);
            }
        }
    }

    half *d_out = nullptr, *d_delta = nullptr;
    float* d_alpha = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_delta, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_alpha, h_alpha.size() * sizeof(float)));
    poison_f16(d_out, total);
    CUDA_CHECK(cudaMemcpy(d_out, h_out0.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta, h_delta.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_retro_attn_revise_f16(d_out, d_delta, d_alpha, rows, num_heads, head_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_got(total);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), total);
    bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 2e-3f) && (e.rel_l2 < 1e-3f);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_retro_attn_revise_f16(d_out, d_delta, d_alpha, rows, num_heads, head_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("retro_attn_revise_f16", pass, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_delta));
    CUDA_CHECK(cudaFree(d_alpha));
}

void test_moe_gemv_ops_decode_graph_cross_phase(const TestArgs& /*args*/, int& fails) {
    Xorshift32 rng(0x6BA945u);
    const int32_t dec_rows = 1, pre_rows = 64;
    const int32_t k_dim = 512, n_dim = 512, num_experts = 32, top_k = 4, bpw = 4;
    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);

    std::vector<half> h_x((size_t)pre_rows * k_dim);
    std::vector<half> h_rw((size_t)num_experts * k_dim), h_sgw((size_t)k_dim);
    std::vector<half> h_norm_w((size_t)k_dim);
    std::vector<uint32_t> h_tr(trellis_u32);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_rw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_sgw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_norm_w, rng, 0.5f, 1.5f);
    exl3_ref::fill_rand_trellis(h_tr, rng);

    half *d_x = nullptr, *d_rw = nullptr, *d_sgw = nullptr, *d_nw = nullptr;
    half *d_y_dec = nullptr, *d_y_pre = nullptr, *d_norm_dec = nullptr, *d_norm_pre = nullptr;
    uint32_t* d_tr = nullptr;
    int32_t *d_ids_dec = nullptr, *d_ids_pre = nullptr;
    float *d_wts_dec = nullptr, *d_wts_pre = nullptr, *d_sg_dec = nullptr, *d_sg_pre = nullptr;

    const size_t dec_y_bytes = (size_t)dec_rows * n_dim * sizeof(half);
    const size_t out_stride = (size_t)(top_k + 1);
    const size_t dec_ids_bytes = (size_t)dec_rows * out_stride * sizeof(int32_t);
    const size_t dec_wts_bytes = (size_t)dec_rows * out_stride * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_norm_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_y_dec, dec_y_bytes));
    CUDA_CHECK(cudaMalloc(&d_y_pre, (size_t)pre_rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_dec, (size_t)dec_rows * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_pre, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids_dec, dec_ids_bytes));
    CUDA_CHECK(cudaMalloc(&d_ids_pre, (size_t)pre_rows * out_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts_dec, dec_wts_bytes));
    CUDA_CHECK(cudaMalloc(&d_wts_pre, (size_t)pre_rows * out_stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg_dec, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg_pre, (size_t)pre_rows * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_norm_w.data(), h_norm_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = true;

    auto run_dec = [&](cudaStream_t s) -> bool {
        if (es_gemv_exl3_had(d_x, d_tr, nullptr, nullptr, nullptr, d_y_dec, dec_rows, k_dim, n_dim, bpw, 0, (es_stream_t)s) != ES_OK) return false;
        if (es_moe_topk_with_shared_f32(d_x, d_rw, d_sgw, d_ids_dec, d_wts_dec, d_sg_dec,
                                        dec_rows, k_dim, num_experts, top_k, 1, (es_stream_t)s) != ES_OK) return false;
        if (es_rmsnorm_grouped_f32_f16(d_x, d_nw, d_norm_dec, dec_rows, 4, k_dim / 4, 1e-6f, 0, (es_stream_t)s) != ES_OK) return false;
        return true;
    };

    if (!run_dec(stream) || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    std::vector<half> ref_y((size_t)n_dim), got_y((size_t)n_dim);
    std::vector<int32_t> ref_ids(out_stride), got_ids(out_stride);
    std::vector<float> ref_wts(out_stride), got_wts(out_stride);
    CUDA_CHECK(cudaMemcpy(ref_y.data(), d_y_dec, dec_y_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_ids.data(), d_ids_dec, dec_ids_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_wts.data(), d_wts_dec, dec_wts_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok && !run_dec(stream)) ok = false;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) ok = false;
    if (ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;

    // Run prefill ops between capture and replay
    if (ok) {
        if (es_gemv_exl3_had(d_x, d_tr, nullptr, nullptr, nullptr, d_y_pre, pre_rows, k_dim, n_dim, bpw, 0, (es_stream_t)stream) != ES_OK) ok = false;
        if (es_moe_topk_with_shared_f32(d_x, d_rw, d_sgw, d_ids_pre, d_wts_pre, d_sg_pre,
                                        pre_rows, k_dim, num_experts, top_k, 1, (es_stream_t)stream) != ES_OK) ok = false;
        if (es_rmsnorm_grouped_f32_f16(d_x, d_nw, d_norm_pre, pre_rows, 4, k_dim / 4, 1e-6f, 0, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    }

    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_y_dec, 0x7E, dec_y_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ids_dec, 0xFF, dec_ids_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_wts_dec, 0x7F, dec_wts_bytes, stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(got_y.data(), d_y_dec, dec_y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids_dec, dec_ids_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts_dec, dec_wts_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(got_y.data(), ref_y.data(), dec_y_bytes) != 0) ok = false;
        if (std::memcmp(got_ids.data(), ref_ids.data(), dec_ids_bytes) != 0) ok = false;
        if (std::memcmp(got_wts.data(), ref_wts.data(), dec_wts_bytes) != 0) ok = false;
    }

    report_case("moe_gemv_ops_decode_graph_cross_phase", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_sgw)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_tr)); CUDA_CHECK(cudaFree(d_y_dec)); CUDA_CHECK(cudaFree(d_y_pre));
    CUDA_CHECK(cudaFree(d_norm_dec)); CUDA_CHECK(cudaFree(d_norm_pre));
    CUDA_CHECK(cudaFree(d_ids_dec)); CUDA_CHECK(cudaFree(d_ids_pre));
    CUDA_CHECK(cudaFree(d_wts_dec)); CUDA_CHECK(cudaFree(d_wts_pre));
    CUDA_CHECK(cudaFree(d_sg_dec)); CUDA_CHECK(cudaFree(d_sg_pre));
}

void test_hotpath_moe_gemv_ops_det10(const TestArgs& /*args*/, int& fails) {
    constexpr int kRuns = 10;
    Xorshift32 rng(0xDE70E5u);
    const int32_t rows = 64, k_dim = 512, n_dim = 512, num_experts = 64, top_k = 8, bpw = 4;
    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);

    std::vector<half> h_x((size_t)rows * k_dim), h_rw((size_t)num_experts * k_dim), h_sgw((size_t)k_dim);
    std::vector<uint32_t> h_tr(trellis_u32);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_rw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_sgw, rng, -0.3f, 0.3f);
    exl3_ref::fill_rand_trellis(h_tr, rng);

    half *d_x = nullptr, *d_rw = nullptr, *d_sgw = nullptr, *d_y = nullptr;
    uint32_t* d_tr = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_sg = nullptr;
    const size_t y_bytes = (size_t)rows * n_dim * sizeof(half);
    const size_t out_stride = (size_t)(top_k + 1);
    const size_t ids_bytes = (size_t)rows * out_stride * sizeof(int32_t);
    const size_t wts_bytes = (size_t)rows * out_stride * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_y, y_bytes));
    CUDA_CHECK(cudaMalloc(&d_ids, ids_bytes));
    CUDA_CHECK(cudaMalloc(&d_wts, wts_bytes));
    CUDA_CHECK(cudaMalloc(&d_sg, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<half> ref_y((size_t)rows * n_dim), cur_y((size_t)rows * n_dim);
    std::vector<int32_t> ref_ids((size_t)rows * out_stride), cur_ids((size_t)rows * out_stride);
    std::vector<float> ref_wts((size_t)rows * out_stride), cur_wts((size_t)rows * out_stride);
    for (int run = 0; run < kRuns; ++run) {
        CUDA_CHECK(cudaMemset(d_y, 0x7E, y_bytes));
        CUDA_CHECK(cudaMemset(d_ids, 0xFF, ids_bytes));
        CUDA_CHECK(cudaMemset(d_wts, 0x7F, wts_bytes));
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, nullptr, nullptr, nullptr, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
        ES_CHECK(es_moe_topk_with_shared_f32(d_x, d_rw, d_sgw, d_ids, d_wts, d_sg, rows, k_dim, num_experts, top_k, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_y.data(), d_y, y_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_ids.data(), d_ids, ids_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_wts.data(), d_wts, wts_bytes, cudaMemcpyDeviceToHost));
        if (run == 0) {
            ref_y = cur_y; ref_ids = cur_ids; ref_wts = cur_wts;
        } else if (std::memcmp(ref_y.data(), cur_y.data(), y_bytes) != 0 ||
                   std::memcmp(ref_ids.data(), cur_ids.data(), ids_bytes) != 0 ||
                   std::memcmp(ref_wts.data(), cur_wts.data(), wts_bytes) != 0) {
            ok = false;
        }
    }
    report_case("hotpath_moe_gemv_ops_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_sgw));
    CUDA_CHECK(cudaFree(d_tr)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts)); CUDA_CHECK(cudaFree(d_sg));
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_hotpath_moe_gemv_ops_coverage (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    // MoE (3)
    test_moe_experts_exl3_mixed(args, fails);
    test_moe_route_and_gemv(args, fails);
    test_moe_topk_with_shared_f32(args, fails);

    // GEMV
    test_gemv_dense_dual(args, fails);
    test_gemv_nvfp4(args, fails);

    // GR-Mix / HC / PLE
    test_hc_expand_f32(args, fails);
    test_gr_apply_f32(args, fails);
    run_ple_slot_test_impl(false, 4, 2, args, fails);
    run_ple_slot_test_impl(false, 8, 2, args, fails);
    run_ple_slot_test_impl(true,  4, 1, args, fails);

    // Ops / Gates / Embed (7)
    test_attn_sigmoid_gate_f16(args, fails);
    test_attn_sigmoid_gate_suh_had_f16(args, fails);
    test_deinterleave_q_gate_f16(args, fails);
    test_embed_lookup_f16(args, fails);
    test_gate_scaled_residual_add_f16(args, fails);
    test_rmsnorm_grouped_f32_f16(args, fails);
    test_retro_attn_revise_f16(args, fails);
    test_moe_gemv_ops_decode_graph_cross_phase(args, fails);
    test_hotpath_moe_gemv_ops_det10(args, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
