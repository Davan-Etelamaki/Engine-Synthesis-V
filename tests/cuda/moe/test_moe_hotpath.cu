// Mixture-of-Experts (MoE) EXL3 routing and execution hot-path suite.
//
// Proven invariants:
// 1. es_moe_experts_exl3_mixed (uniform 4/3 bpw and per-expert mixed bpw):
//    matches FP32 CPU EXL3 Hadamard matvec + SwiGLU reference (max_abs < 3e-2,
//    rel_l2 < 2e-2) from NaN-poisoned scratch and output buffers.
// 2. Grouped mixed-BPW MoE with fused d_down_suh FWHT-128 (3 bpw routed +
//    4 bpw shared expert across rows in {1, 2, 4, 8, 9, 16} and inter_dim in
//    {512, 640}): matches FP32 reference (max_abs < 5e-2, rel_l2 < 2e-2) with
//    preallocated workspace via es_moe_prealloc_workspace.
// 3. K-split grouped MoE CUDA Graph capture and 5x replay (uniform 3 bpw and
//    mixed 3/4 bpw across rows in {2, 4, 8, 9, 16}): both eager and 5x replayed
//    outputs match FP32 reference (rel_l2 <= 4e-2, max_abs <= 0.35).
// 4. es_moe_route_and_gemv: fused softmax top-k routing + dense expert GEMV
//    matches FP32 reference (max_abs < 5e-3, rel_l2 < 5e-3).
// 5. es_moe_topk_with_shared_f32: exact top-k expert IDs, normalized softmax
//    weights, and sigmoid shared-expert gate match FP32 reference
//    (max_abs < 1e-3, rel_l2 < 1e-3).
#include "es_kernels/moe.h"
#include "common/es_stream_scratch.cuh"
#include "exl3_ref.cuh"
#include "test_common.cuh"

namespace es_internal_moe_rt {
bool moe_ws_has_stream(cudaStream_t stream);
}
namespace es_internal {
bool moe_det_scratch_has_stream(cudaStream_t stream);
float* get_moe_det_scratch(size_t need_floats, cudaStream_t stream);
}
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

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
    // Test both uniform-mixed (gate_up=4, down=3) and per-expert-mixed (0, 0 with d_*_bpw).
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

void test_moe_experts_exl3_mixed_grouped(const TestArgs& args, int& fails) {
    // Mixed-BPW (bits == 0) grouped MoE with fused d_down_suh FWHT-128:
    // 3 bpw routed experts + 4 bpw shared expert (slot top_k - 1).
    // Covers rows in {1, 2, 4, 8, 9, 16} (TM=8 multi-tile split at 9 and 16)
    // and inter_dim in {512, 640} against CPU FP32 reference.
    const int32_t inter_cases[2] = {512, 640};
    const int32_t row_cases[6] = {1, 2, 4, 8, 9, 16};
    const int32_t hidden_dim = 256;
    const int32_t num_routed = 8;
    const int32_t shared_eid = num_routed;
    const int32_t num_experts = num_routed + 1;
    const int32_t top_k = 3;  // 2 routed + 1 shared expert
    const int32_t cb = 0;

    ES_CHECK(es_moe_prealloc_workspace(16, hidden_dim, top_k, nullptr));

    for (int ic = 0; ic < 2; ++ic) {
        const int32_t inter_dim = inter_cases[ic];
        Xorshift32 rng(0x25A001u + (uint32_t)ic * 131u);

        std::vector<uint8_t> h_gate_bpw((size_t)num_experts, 3);
        std::vector<uint8_t> h_up_bpw((size_t)num_experts, 3);
        std::vector<uint8_t> h_down_bpw((size_t)num_experts, 3);
        h_gate_bpw[(size_t)shared_eid] = 4;
        h_up_bpw[(size_t)shared_eid] = 4;
        h_down_bpw[(size_t)shared_eid] = 4;

        std::vector<std::vector<uint32_t>> h_g_tr(num_experts), h_u_tr(num_experts), h_d_tr(num_experts);
        std::vector<std::vector<half>> h_g_suh(num_experts), h_g_svh(num_experts);
        std::vector<std::vector<half>> h_u_suh(num_experts), h_u_svh(num_experts);
        std::vector<std::vector<half>> h_d_suh(num_experts), h_d_svh(num_experts);
        std::vector<std::vector<float>> wg_deq(num_experts), wu_deq(num_experts), wd_deq(num_experts);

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

        auto fill_sign = [&](std::vector<half>& s, int32_t n) {
            s.resize((size_t)n);
            for (int32_t i = 0; i < n; ++i) {
                s[(size_t)i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            }
        };

        for (int32_t e = 0; e < num_experts; ++e) {
            int32_t g_bpw = (int32_t)h_gate_bpw[(size_t)e];
            int32_t u_bpw = (int32_t)h_up_bpw[(size_t)e];
            int32_t d_bpw = (int32_t)h_down_bpw[(size_t)e];

            size_t g_words = (size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4) * 8u * (size_t)g_bpw;
            size_t u_words = (size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4) * 8u * (size_t)u_bpw;
            size_t d_words = (size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4) * 8u * (size_t)d_bpw;

            h_g_tr[e].resize(g_words); exl3_ref::fill_rand_trellis(h_g_tr[e], rng);
            h_u_tr[e].resize(u_words); exl3_ref::fill_rand_trellis(h_u_tr[e], rng);
            h_d_tr[e].resize(d_words); exl3_ref::fill_rand_trellis(h_d_tr[e], rng);

            fill_sign(h_g_suh[e], hidden_dim);
            fill_sign(h_u_suh[e], hidden_dim);
            fill_sign(h_d_suh[e], inter_dim);

            h_g_svh[e].resize((size_t)inter_dim);  fill_rand_f16(h_g_svh[e], rng, -0.15f, 0.15f);
            h_u_svh[e].resize((size_t)inter_dim);  fill_rand_f16(h_u_svh[e], rng, -0.15f, 0.15f);
            h_d_svh[e].resize((size_t)hidden_dim); fill_rand_f16(h_d_svh[e], rng, -0.15f, 0.15f);

            exl3_ref::dequant_exl3_cb0(h_g_tr[e].data(), hidden_dim, inter_dim, g_bpw, wg_deq[e]);
            exl3_ref::dequant_exl3_cb0(h_u_tr[e].data(), hidden_dim, inter_dim, u_bpw, wu_deq[e]);
            exl3_ref::dequant_exl3_cb0(h_d_tr[e].data(), inter_dim, hidden_dim, d_bpw, wd_deq[e]);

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

        const void* const* d_g_tr  = (const void* const*)alloc_copy(g_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_g_suh = (const void* const*)alloc_copy(g_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_g_svh = (const void* const*)alloc_copy(g_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_tr  = (const void* const*)alloc_copy(u_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_suh = (const void* const*)alloc_copy(u_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_svh = (const void* const*)alloc_copy(u_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_tr  = (const void* const*)alloc_copy(d_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_suh = (const void* const*)alloc_copy(d_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_svh = (const void* const*)alloc_copy(d_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));

        uint8_t* d_gbpw = (uint8_t*)alloc_copy(h_gate_bpw.data(), h_gate_bpw.size() * sizeof(uint8_t));
        uint8_t* d_ubpw = (uint8_t*)alloc_copy(h_up_bpw.data(), h_up_bpw.size() * sizeof(uint8_t));
        uint8_t* d_dbpw = (uint8_t*)alloc_copy(h_down_bpw.data(), h_down_bpw.size() * sizeof(uint8_t));

        float worst_abs = 0.0f;
        float worst_rel = 0.0f;
        float us_last = 0.0f;
        bool all_pass = true;

        for (int rc = 0; rc < 6; ++rc) {
            const int32_t rows = row_cases[rc];
            std::vector<half> h_hidden((size_t)rows * hidden_dim);
            fill_rand_f16(h_hidden, rng, -0.4f, 0.4f);

            std::vector<int32_t> h_eids((size_t)rows * top_k);
            std::vector<float> h_wts((size_t)rows * top_k);
            for (int32_t r = 0; r < rows; ++r) {
                int32_t e0 = (r * 3) % num_routed;
                int32_t e1 = (e0 + 1 + (r % (num_routed - 1))) % num_routed;
                h_eids[(size_t)r * top_k + 0] = e0;
                h_eids[(size_t)r * top_k + 1] = e1;
                h_eids[(size_t)r * top_k + 2] = shared_eid;  // shared expert present on every row
                h_wts[(size_t)r * top_k + 0] = 0.45f;
                h_wts[(size_t)r * top_k + 1] = 0.30f;
                h_wts[(size_t)r * top_k + 2] = 0.25f;
            }

            std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
            for (int32_t r = 0; r < rows; ++r) {
                std::vector<float> xr((size_t)hidden_dim);
                for (int32_t d = 0; d < hidden_dim; ++d) {
                    xr[(size_t)d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
                }
                for (int32_t k = 0; k < top_k; ++k) {
                    int32_t e = h_eids[(size_t)r * top_k + k];
                    float rw = h_wts[(size_t)r * top_k + k];
                    std::vector<float> g_out, u_out, act((size_t)inter_dim), d_out;
                    exl3_had_matvec_ref(xr.data(), hidden_dim, inter_dim, wg_deq[e], h_g_suh[e], h_g_svh[e], g_out);
                    exl3_had_matvec_ref(xr.data(), hidden_dim, inter_dim, wu_deq[e], h_u_suh[e], h_u_svh[e], u_out);
                    for (int32_t i = 0; i < inter_dim; ++i) {
                        act[(size_t)i] = f16_to_f32(f32_to_f16(silu_f32(g_out[(size_t)i]) * u_out[(size_t)i]));
                    }
                    exl3_had_matvec_ref(act.data(), inter_dim, hidden_dim, wd_deq[e], h_d_suh[e], h_d_svh[e], d_out);
                    for (int32_t d = 0; d < hidden_dim; ++d) {
                        h_ref[(size_t)r * hidden_dim + d] += rw * d_out[(size_t)d];
                    }
                }
            }

            half* d_hidden = nullptr;
            int32_t* d_eids = nullptr;
            float* d_wts = nullptr;
            half* d_scratch = nullptr;
            half* d_out = nullptr;
            const size_t scratch_elems = (size_t)rows * top_k * inter_dim * 2u;
            const size_t out_elems = (size_t)rows * hidden_dim;
            CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_scratch, scratch_elems * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
            poison_f16(d_scratch, scratch_elems);
            poison_f16(d_out, out_elems);

            ES_CHECK(es_moe_experts_exl3_mixed(
                d_hidden, d_eids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out,
                rows, hidden_dim, inter_dim, top_k,
                0, 0, d_gbpw, d_ubpw, d_dbpw,
                cb, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> h_got(out_elems);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), out_elems);
            bool ok = !has_nan_or_inf_f16(h_got) && (e.max_abs < 5e-2f) && (e.rel_l2 < 2e-2f);
            if (!ok) {
                std::printf("  [FAIL-DETAIL] moe_exl3_mixed_grouped inter=%d rows=%d max=%.4e rel=%.4e\n",
                            inter_dim, rows, e.max_abs, e.rel_l2);
                all_pass = false;
            }
            worst_abs = std::max(worst_abs, e.max_abs);
            worst_rel = std::max(worst_rel, e.rel_l2);

            if (rows == 16) {
                CudaTimer timer;
                us_last = timer.measure_us([&]() {
                    ES_CHECK(es_moe_experts_exl3_mixed(
                        d_hidden, d_eids, d_wts,
                        d_g_tr, d_g_suh, d_g_svh,
                        d_u_tr, d_u_suh, d_u_svh,
                        d_d_tr, d_d_suh, d_d_svh,
                        d_scratch, d_out,
                        rows, hidden_dim, inter_dim, top_k,
                        0, 0, d_gbpw, d_ubpw, d_dbpw,
                        cb, nullptr));
                }, args.warmup, args.iters);
            }

            CUDA_CHECK(cudaFree(d_hidden));
            CUDA_CHECK(cudaFree(d_eids));
            CUDA_CHECK(cudaFree(d_wts));
            CUDA_CHECK(cudaFree(d_scratch));
            CUDA_CHECK(cudaFree(d_out));
        }

        char label[64];
        std::snprintf(label, sizeof(label), "moe_exl3_mixed_grouped_i%d", inter_dim);
        report_case(label, all_pass, worst_abs, worst_rel, us_last, 0.0, 0.0, fails);

        for (void* p : allocs) CUDA_CHECK(cudaFree(p));
    }
}

void test_ksplit_grouped_moe_graph5x(const TestArgs& /*args*/, int& fails) {
    const int32_t row_cases[5] = {2, 4, 8, 9, 16};
    const int32_t hidden_dim = 256;
    const int32_t inter_dim = 512;
    const int32_t num_routed = 8;
    const int32_t shared_eid = num_routed;
    const int32_t num_experts = num_routed + 1;
    const int32_t top_k = 3;
    const int32_t cb = 0;

    // Negative controls: invalid dims and active stream capture must fail closed.
    const bool neg_inv_ok =
        (es_moe_prealloc_workspace(0, hidden_dim, top_k, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_moe_prealloc_workspace(16, -1, top_k, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_moe_prealloc_workspace(16, hidden_dim, 0, nullptr) == ES_ERR_INVALID_ARG);
    cudaStream_t cap_neg_s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_neg_s, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(cap_neg_s, cudaStreamCaptureModeGlobal));
    const bool neg_cap_ok = (es_moe_prealloc_workspace(16, hidden_dim, top_k, reinterpret_cast<es_stream_t>(cap_neg_s)) != ES_OK);
    cudaGraph_t neg_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cap_neg_s, &neg_graph));
    if (neg_graph) CUDA_CHECK(cudaGraphDestroy(neg_graph));
    CUDA_CHECK(cudaStreamDestroy(cap_neg_s));

    ES_CHECK(es_moe_prealloc_workspace(16, hidden_dim, top_k, nullptr));
    cudaStream_t gstream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
    ES_CHECK(es_moe_prealloc_workspace(16, hidden_dim, top_k, reinterpret_cast<es_stream_t>(gstream)));
    const bool det_warm_ok = (es_internal::get_moe_det_scratch(1024u, gstream) != nullptr);
    const bool ws_present_before = es_internal_moe_rt::moe_ws_has_stream(gstream);
    const bool det_present_before = es_internal::moe_det_scratch_has_stream(gstream);

    for (int mode = 0; mode < 2; ++mode) {
        // mode == 0: uniform 3 bpw; mode == 1: mixed-bpw (bits==0) with non-trivial d_down_suh.
        Xorshift32 rng(0x27B001u + (uint32_t)mode * 193u);

        std::vector<uint8_t> h_gate_bpw((size_t)num_experts, 3);
        std::vector<uint8_t> h_up_bpw((size_t)num_experts, 3);
        std::vector<uint8_t> h_down_bpw((size_t)num_experts, 3);
        if (mode == 1) {
            h_gate_bpw[(size_t)shared_eid] = 4;
            h_up_bpw[(size_t)shared_eid] = 4;
            h_down_bpw[(size_t)shared_eid] = 4;
        }

        std::vector<std::vector<uint32_t>> h_g_tr(num_experts), h_u_tr(num_experts), h_d_tr(num_experts);
        std::vector<std::vector<half>> h_g_suh(num_experts), h_g_svh(num_experts);
        std::vector<std::vector<half>> h_u_suh(num_experts), h_u_svh(num_experts);
        std::vector<std::vector<half>> h_d_suh(num_experts), h_d_svh(num_experts);
        std::vector<std::vector<float>> wg_deq(num_experts), wu_deq(num_experts), wd_deq(num_experts);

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

        auto fill_sign = [&](std::vector<half>& s, int32_t n) {
            s.resize((size_t)n);
            for (int32_t i = 0; i < n; ++i) {
                s[(size_t)i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            }
        };

        for (int32_t e = 0; e < num_experts; ++e) {
            int32_t g_bpw = (int32_t)h_gate_bpw[(size_t)e];
            int32_t u_bpw = (int32_t)h_up_bpw[(size_t)e];
            int32_t d_bpw = (int32_t)h_down_bpw[(size_t)e];

            size_t g_words = (size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4) * 8u * (size_t)g_bpw;
            size_t u_words = (size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4) * 8u * (size_t)u_bpw;
            size_t d_words = (size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4) * 8u * (size_t)d_bpw;

            h_g_tr[e].resize(g_words); exl3_ref::fill_rand_trellis(h_g_tr[e], rng);
            h_u_tr[e].resize(u_words); exl3_ref::fill_rand_trellis(h_u_tr[e], rng);
            h_d_tr[e].resize(d_words); exl3_ref::fill_rand_trellis(h_d_tr[e], rng);

            fill_sign(h_g_suh[e], hidden_dim);
            fill_sign(h_u_suh[e], hidden_dim);
            fill_sign(h_d_suh[e], inter_dim);

            h_g_svh[e].resize((size_t)inter_dim);  fill_rand_f16(h_g_svh[e], rng, -0.15f, 0.15f);
            h_u_svh[e].resize((size_t)inter_dim);  fill_rand_f16(h_u_svh[e], rng, -0.15f, 0.15f);
            h_d_svh[e].resize((size_t)hidden_dim); fill_rand_f16(h_d_svh[e], rng, -0.15f, 0.15f);

            exl3_ref::dequant_exl3_cb0(h_g_tr[e].data(), hidden_dim, inter_dim, g_bpw, wg_deq[e]);
            exl3_ref::dequant_exl3_cb0(h_u_tr[e].data(), hidden_dim, inter_dim, u_bpw, wu_deq[e]);
            exl3_ref::dequant_exl3_cb0(h_d_tr[e].data(), inter_dim, hidden_dim, d_bpw, wd_deq[e]);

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

        const void* const* d_g_tr  = (const void* const*)alloc_copy(g_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_g_suh = (const void* const*)alloc_copy(g_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_g_svh = (const void* const*)alloc_copy(g_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_tr  = (const void* const*)alloc_copy(u_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_suh = (const void* const*)alloc_copy(u_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_svh = (const void* const*)alloc_copy(u_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_tr  = (const void* const*)alloc_copy(d_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_suh = (const void* const*)alloc_copy(d_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_svh = (const void* const*)alloc_copy(d_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));

        uint8_t* d_gbpw = (mode == 1) ? (uint8_t*)alloc_copy(h_gate_bpw.data(), h_gate_bpw.size() * sizeof(uint8_t)) : nullptr;
        uint8_t* d_ubpw = (mode == 1) ? (uint8_t*)alloc_copy(h_up_bpw.data(), h_up_bpw.size() * sizeof(uint8_t)) : nullptr;
        uint8_t* d_dbpw = (mode == 1) ? (uint8_t*)alloc_copy(h_down_bpw.data(), h_down_bpw.size() * sizeof(uint8_t)) : nullptr;
        const int32_t gate_up_bpw = (mode == 0) ? 3 : 0;
        const int32_t down_bpw    = (mode == 0) ? 3 : 0;

        float worst_abs = 0.0f;
        float worst_rel = 0.0f;
        bool all_pass = true;

        for (int rc = 0; rc < 5; ++rc) {
            const int32_t rows = row_cases[rc];
            std::vector<half> h_hidden((size_t)rows * hidden_dim);
            fill_rand_f16(h_hidden, rng, -0.4f, 0.4f);

            std::vector<int32_t> h_eids((size_t)rows * top_k);
            std::vector<float> h_wts((size_t)rows * top_k);
            for (int32_t r = 0; r < rows; ++r) {
                int32_t e0 = (r * 3) % num_routed;
                int32_t e1 = (e0 + 1 + (r % (num_routed - 1))) % num_routed;
                h_eids[(size_t)r * top_k + 0] = e0;
                h_eids[(size_t)r * top_k + 1] = e1;
                h_eids[(size_t)r * top_k + 2] = shared_eid;
                h_wts[(size_t)r * top_k + 0] = 0.45f;
                h_wts[(size_t)r * top_k + 1] = 0.30f;
                h_wts[(size_t)r * top_k + 2] = 0.25f;
            }

            std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
            for (int32_t r = 0; r < rows; ++r) {
                std::vector<float> xr((size_t)hidden_dim);
                for (int32_t d = 0; d < hidden_dim; ++d) {
                    xr[(size_t)d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
                }
                for (int32_t k = 0; k < top_k; ++k) {
                    int32_t e = h_eids[(size_t)r * top_k + k];
                    float rw = h_wts[(size_t)r * top_k + k];
                    std::vector<float> g_out, u_out, act((size_t)inter_dim), d_out;
                    exl3_had_matvec_ref(xr.data(), hidden_dim, inter_dim, wg_deq[e], h_g_suh[e], h_g_svh[e], g_out);
                    exl3_had_matvec_ref(xr.data(), hidden_dim, inter_dim, wu_deq[e], h_u_suh[e], h_u_svh[e], u_out);
                    for (int32_t i = 0; i < inter_dim; ++i) {
                        act[(size_t)i] = f16_to_f32(f32_to_f16(silu_f32(g_out[(size_t)i]) * u_out[(size_t)i]));
                    }
                    exl3_had_matvec_ref(act.data(), inter_dim, hidden_dim, wd_deq[e], h_d_suh[e], h_d_svh[e], d_out);
                    for (int32_t d = 0; d < hidden_dim; ++d) {
                        h_ref[(size_t)r * hidden_dim + d] += rw * d_out[(size_t)d];
                    }
                }
            }

            half* d_hidden = nullptr;
            int32_t* d_eids = nullptr;
            float* d_wts = nullptr;
            half* d_scratch = nullptr;
            half* d_out = nullptr;
            const size_t scratch_elems = (size_t)rows * top_k * inter_dim * 2u;
            const size_t out_elems = (size_t)rows * hidden_dim;
            CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_scratch, scratch_elems * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Eager run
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

            std::vector<half> h_out(out_elems);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats err = compute_err_f16(h_out.data(), h_ref.data(), out_elems);
            worst_abs = std::max(worst_abs, err.max_abs);
            worst_rel = std::max(worst_rel, err.rel_l2);
            if (has_nan_or_inf_f16(h_out) || err.rel_l2 > 4.0e-2f || err.max_abs > 0.35f) {
                all_pass = false;
            }

            // CUDA Graph capture & 5x replay (reuses prewarmed gstream so zero capture-time allocs occur)
            poison_f16(d_scratch, scratch_elems);
            poison_f16(d_out, out_elems);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
            ES_CHECK(es_moe_experts_exl3_mixed(
                d_hidden, d_eids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out,
                rows, hidden_dim, inter_dim, top_k,
                gate_up_bpw, down_bpw, d_gbpw, d_ubpw, d_dbpw,
                cb, reinterpret_cast<es_stream_t>(gstream)));
            CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 5; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(exec, gstream));
            }
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));

            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats err_g = compute_err_f16(h_out.data(), h_ref.data(), out_elems);
            worst_abs = std::max(worst_abs, err_g.max_abs);
            worst_rel = std::max(worst_rel, err_g.rel_l2);
            if (has_nan_or_inf_f16(h_out) || err_g.rel_l2 > 4.0e-2f || err_g.max_abs > 0.35f) {
                all_pass = false;
            }

            CUDA_CHECK(cudaFree(d_hidden));
            CUDA_CHECK(cudaFree(d_eids));
            CUDA_CHECK(cudaFree(d_wts));
            CUDA_CHECK(cudaFree(d_scratch));
            CUDA_CHECK(cudaFree(d_out));
        }

        report_case(mode == 0 ? "ksplit_grouped_moe_uniform3_graph5x"
                              : "ksplit_grouped_moe_mixed_graph5x",
                    all_pass, worst_abs, worst_rel, 0.0f, 0.0, 0.0, fails);

        for (void* p : allocs) {
            CUDA_CHECK(cudaFree(p));
        }
    }
    es_internal::es_run_stream_cleanups(gstream);
    const bool ws_freed_after = !es_internal_moe_rt::moe_ws_has_stream(gstream);
    const bool det_freed_after = !es_internal::moe_det_scratch_has_stream(gstream);
    const bool lifecycle_ok = neg_inv_ok && neg_cap_ok && det_warm_ok &&
                              ws_present_before && det_present_before &&
                              ws_freed_after && det_freed_after;
    report_case("moe_prealloc_neg_and_stream_cleanup", lifecycle_ok,
                lifecycle_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    CUDA_CHECK(cudaStreamDestroy(gstream));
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

    const double bytes_moved = (double)rows * (double)hidden_dim * sizeof(float) +
                               (double)num_experts * (double)hidden_dim * sizeof(float) +
                               (double)rows * (double)top_k * (sizeof(int32_t) + sizeof(float)) +
                               (double)rows * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes_moved, [&]() {
        ES_CHECK(es_moe_topk_with_shared_f32(
            d_hidden, d_router_w, d_shared_w, d_ids, d_wts, d_sg,
            rows, hidden_dim, num_experts, top_k, norm_topk_prob, nullptr));
    });

    law33::report_roofline("moe_topk_with_shared_f32", pass, max_err, rel_l2, rm, "moe_topk_router", fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_router_w));
    CUDA_CHECK(cudaFree(d_shared_w));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_sg));
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_moe_hotpath (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    test_moe_experts_exl3_mixed(args, fails);
    test_moe_experts_exl3_mixed_grouped(args, fails);
    test_ksplit_grouped_moe_graph5x(args, fails);
    test_moe_route_and_gemv(args, fails);
    test_moe_topk_with_shared_f32(args, fails);
    (void)law33::run_canary_self_test(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
