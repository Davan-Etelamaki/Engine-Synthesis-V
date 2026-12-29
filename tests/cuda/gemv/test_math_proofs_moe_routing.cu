// Scope: First-principles math proofs for MoE routing, expert convexity, LDA pruning, split-K, and roofline.
// Targets: es_moe_{route*,experts_exl3_mixed,spec_budget*,lda_prune*}, MXFP8/swap-AB/prefetch boundaries.
// Invariants: Convex combination, homogeneity, permutation invariance, NaN poison, roofline, and sabotage.
#include "es_kernels/gemv.h"
#include "es_kernels/moe.h"
#include "exl3_ref.cuh"
#include "test_common.cuh"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace {

inline bool has_nan_or_inf_f16(const std::vector<half>& v) {
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline bool has_nan_or_inf_f32(const std::vector<float>& v) {
    for (float f : v) {
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline void poison_f16(half* d_ptr, size_t n) {
    std::vector<uint16_t> h(n, 0x7E00u);  // quiet NaN in FP16
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

inline void fill_dyadic_f16(std::vector<half>& v, Xorshift32& rng, int32_t max_steps = 32) {
    // Exact multiples of 1/64 in [-max_steps/64, +max_steps/64] so exact dyadic
    // linear combinations (e.g. 1.5*x - 0.5*y) suffer zero FP16 input rounding error.
    for (half& h : v) {
        int32_t s = (int32_t)(rng.next_u32() % (uint32_t)(2 * max_steps + 1)) - max_steps;
        h = f32_to_f16((float)s * (1.0f / 64.0f));
    }
}

inline void make_pm1_signs(std::vector<half>& v, int32_t n, Xorshift32& rng, float scale = 1.0f) {
    v.resize((size_t)n);
    for (int32_t i = 0; i < n; ++i) {
        v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
    }
}

inline int get_sm_major() {
    int dev = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    return major;
}

inline ErrStats compare_f16_vecs(const std::vector<half>& a, const std::vector<half>& b) {
    std::vector<float> bf(b.size());
    for (size_t i = 0; i < b.size(); ++i) bf[i] = f16_to_f32(b[i]);
    return compute_err_f16(a.data(), bf.data(), a.size());
}

inline double frobenius_norm_f16(const std::vector<half>& v) {
    double s = 0.0;
    for (half h : v) {
        double f = (double)f16_to_f32(h);
        s += f * f;
    }
    return std::sqrt(s);
}

inline float max_abs_f16(const std::vector<half>& v) {
    float mx = 0.0f;
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return 1e30f;
        mx = std::max(mx, std::fabs(f));
    }
    return mx;
}

// ============================================================================
// 3. MoE Routing Mathematical Laws (es_moe_topk_f32 & es_moe_topk_with_shared_f32)
// ============================================================================

void proof_moe_routing_laws(int32_t rows, bool with_shared, const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 256;
    const int32_t num_experts = 64;
    const int32_t top_k = 8;
    const int32_t out_stride = with_shared ? (top_k + 1) : top_k;

    Xorshift32 rng(0x3A000u + (uint32_t)rows * 17u + (with_shared ? 1u : 0u));
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<half> h_gate((size_t)num_experts * hidden_dim);
    std::vector<half> h_sgw((size_t)hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.5f, 0.5f);
    fill_rand_f16(h_gate, rng, -0.5f, 0.5f);
    fill_rand_f16(h_sgw, rng, -0.3f, 0.3f);

    // Reserve coordinates 0..7 as an isolated 8-element bias group:
    // hidden[r, 0] = 1.0, hidden[r, 1..7] = 0.0, gate[e, 0] = c, gate[e, 1..7] = 0.0, sgw[0..7] = 0.0.
    // Then dot(hidden[r], gate[e]) shifts by EXACT constant c for every expert e and row r
    // without FP16 8-element chunk cancellation in decode!
    for (int32_t r = 0; r < rows; ++r) {
        h_hidden[(size_t)r * hidden_dim + 0] = f32_to_f16(1.0f);
        for (int32_t d = 1; d < 8; ++d) h_hidden[(size_t)r * hidden_dim + d] = f32_to_f16(0.0f);
    }
    for (int32_t e = 0; e < num_experts; ++e) {
        for (int32_t d = 0; d < 8; ++d) h_gate[(size_t)e * hidden_dim + d] = f32_to_f16(0.0f);
    }
    for (int32_t d = 0; d < 8; ++d) h_sgw[d] = f32_to_f16(0.0f);

    // Precompute exact host logits z[r, e] for strict top-k dominance proof.
    std::vector<float> logits((size_t)rows * num_experts, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t e = 0; e < num_experts; ++e) {
            double acc = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                acc += (double)f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]) *
                       (double)f16_to_f32(h_gate[(size_t)e * hidden_dim + d]);
            }
            logits[(size_t)r * num_experts + e] = (float)acc;
        }
    }

    half *d_hidden = nullptr, *d_gate = nullptr, *d_sgw = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_sg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)rows * out_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, (size_t)rows * out_stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));

    auto run_with_shift = [&](float shift_c, std::vector<int32_t>& ids, std::vector<float>& wts,
                              std::vector<float>& sg, bool time_it) -> float {
        std::vector<half> g_shifted = h_gate;
        for (int32_t e = 0; e < num_experts; ++e) {
            g_shifted[(size_t)e * hidden_dim + 0] = f32_to_f16(shift_c);
        }
        CUDA_CHECK(cudaMemcpy(d_gate, g_shifted.data(), g_shifted.size() * sizeof(half), cudaMemcpyHostToDevice));
        float us = 0.0f;
        auto invoke = [&]() {
            if (with_shared) {
                ES_CHECK(es_moe_topk_with_shared_f32(
                    d_hidden, d_gate, d_sgw, d_ids, d_wts, d_sg,
                    rows, hidden_dim, num_experts, top_k, 1, nullptr));
            } else {
                ES_CHECK(es_moe_topk_f32(
                    d_hidden, d_gate, d_ids, d_wts, d_sg, d_sgw,
                    rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
            }
        };
        if (time_it) {
            CudaTimer timer;
            us = timer.measure_us(invoke, args.warmup, args.iters);
        } else {
            invoke();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        ids.resize((size_t)rows * out_stride);
        wts.resize((size_t)rows * out_stride);
        sg.resize((size_t)rows);
        CUDA_CHECK(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(wts.data(), d_wts, wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sg.data(), d_sg, sg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return us;
    };

    std::vector<int32_t> ids0, ids_neg, ids_pos;
    std::vector<float> wts0, wts_neg, wts_pos, sg0, sg_neg, sg_pos;
    float us = run_with_shift(0.0f, ids0, wts0, sg0, true);
    run_with_shift(-5.0f, ids_neg, wts_neg, sg_neg, false);
    run_with_shift(+12.5f, ids_pos, wts_pos, sg_pos, false);

    float max_prob_err = 0.0f;
    float max_shift_w_err = 0.0f;
    float max_dom_viol = 0.0f;
    int32_t id_mismatches = 0;
    bool structural_ok = !has_nan_or_inf_f32(wts0) && !has_nan_or_inf_f32(wts_neg) && !has_nan_or_inf_f32(wts_pos);

    for (int32_t r = 0; r < rows; ++r) {
        // 1. Probability conservation & non-negativity + distinctness
        double sum_w = 0.0;
        std::vector<bool> in_topk((size_t)num_experts, false);
        std::vector<std::pair<int32_t, float>> p0(top_k), pn(top_k), pp(top_k);
        for (int32_t j = 0; j < top_k; ++j) {
            size_t idx = (size_t)r * out_stride + j;
            int32_t e0 = ids0[idx];
            float w0 = wts0[idx];
            if (e0 < 0 || e0 >= num_experts || in_topk[e0] || w0 < 0.0f) {
                structural_ok = false;
            } else {
                in_topk[e0] = true;
            }
            sum_w += (double)w0;
            p0[j] = {ids0[idx], wts0[idx]};
            pn[j] = {ids_neg[idx], wts_neg[idx]};
            pp[j] = {ids_pos[idx], wts_pos[idx]};
        }
        max_prob_err = std::max(max_prob_err, (float)std::fabs(sum_w - 1.0));

        if (with_shared) {
            size_t sidx = (size_t)r * out_stride + top_k;
            if (ids0[sidx] != num_experts || ids_neg[sidx] != num_experts || ids_pos[sidx] != num_experts) {
                structural_ok = false;
            }
            if (!(wts0[sidx] > 0.0f && wts0[sidx] < 1.0f)) structural_ok = false;
            max_shift_w_err = std::max(max_shift_w_err, std::fabs(wts0[sidx] - sg0[r]));
            max_shift_w_err = std::max(max_shift_w_err, std::fabs(wts_neg[sidx] - wts0[sidx]));
            max_shift_w_err = std::max(max_shift_w_err, std::fabs(wts_pos[sidx] - wts0[sidx]));
        }

        // 2. Logit shift invariance: compare sorted (id, weight) sets for c = -5.0 and c = +12.5
        std::sort(p0.begin(), p0.end());
        std::sort(pn.begin(), pn.end());
        std::sort(pp.begin(), pp.end());
        for (int32_t j = 0; j < top_k; ++j) {
            if (p0[j].first != pn[j].first) ++id_mismatches;
            else max_shift_w_err = std::max(max_shift_w_err, std::fabs(p0[j].second - pn[j].second));
            if (p0[j].first != pp[j].first) ++id_mismatches;
            else max_shift_w_err = std::max(max_shift_w_err, std::fabs(p0[j].second - pp[j].second));
        }

        // 3. Strict top-k dominance: min_{j in top_k} z_j >= max_{i not in top_k} z_i
        float min_in = 1e30f;
        float max_out = -1e30f;
        for (int32_t e = 0; e < num_experts; ++e) {
            float z = logits[(size_t)r * num_experts + e];
            if (in_topk[e]) min_in = std::min(min_in, z);
            else max_out = std::max(max_out, z);
        }
        if (max_out > min_in) {
            max_dom_viol = std::max(max_dom_viol, max_out - min_in);
        }
    }

    float max_err = std::max(std::max(max_prob_err, max_shift_w_err), max_dom_viol);
    bool pass = structural_ok && (id_mismatches == 0) &&
                (max_prob_err < 1e-5f) && (max_shift_w_err < 5e-4f) && (max_dom_viol < 1e-3f);

    char label[64];
    std::snprintf(label, sizeof(label), "%s_laws_r%d",
                  with_shared ? "moe_topk_shared" : "moe_topk_f32", rows);
    report_case(label, pass, max_err, (float)id_mismatches, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_sgw));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_sg));
}

// ============================================================================
// 4. MoE Expert Convex-Combination, Invariance, Spec-Budget & LDA Pruning Laws
// ============================================================================

struct MoeExpertsFixture {
    int32_t hidden_dim;
    int32_t inter_dim;
    int32_t num_experts;
    int32_t bpw;

    std::vector<void*> h_g_tr, h_g_suh, h_g_svh;
    std::vector<void*> h_u_tr, h_u_suh, h_u_svh;
    std::vector<void*> h_d_tr, h_d_suh, h_d_svh;

    const void* const* d_g_tr = nullptr;
    const void* const* d_g_suh = nullptr;
    const void* const* d_g_svh = nullptr;
    const void* const* d_u_tr = nullptr;
    const void* const* d_u_suh = nullptr;
    const void* const* d_u_svh = nullptr;
    const void* const* d_d_tr = nullptr;
    const void* const* d_d_suh = nullptr;
    const void* const* d_d_svh = nullptr;

    void init(int32_t h_dim, int32_t i_dim, int32_t n_exp, int32_t bits, uint32_t seed) {
        hidden_dim = h_dim;
        inter_dim = i_dim;
        num_experts = n_exp;
        bpw = bits;
        const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
        const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

        h_g_tr.resize((size_t)num_experts);
        h_g_suh.resize((size_t)num_experts);
        h_g_svh.resize((size_t)num_experts);
        h_u_tr.resize((size_t)num_experts);
        h_u_suh.resize((size_t)num_experts);
        h_u_svh.resize((size_t)num_experts);
        h_d_tr.resize((size_t)num_experts);
        h_d_suh.resize((size_t)num_experts);
        h_d_svh.resize((size_t)num_experts);

        Xorshift32 rng(seed);
        auto upload = [](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, bytes));
            CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            return p;
        };

        std::vector<uint32_t> g_tr(gu_u32), u_tr(gu_u32), d_tr(dn_u32);
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        for (int32_t e = 0; e < num_experts; ++e) {
            exl3_ref::fill_rand_trellis(g_tr, rng);
            exl3_ref::fill_rand_trellis(u_tr, rng);
            exl3_ref::fill_rand_trellis(d_tr, rng);
            make_pm1_signs(g_suh, hidden_dim, rng, 1.0f); make_pm1_signs(g_svh, inter_dim, rng, 0.25f);
            make_pm1_signs(u_suh, hidden_dim, rng, 1.0f); make_pm1_signs(u_svh, inter_dim, rng, 0.25f);
            make_pm1_signs(d_suh, inter_dim, rng, 1.0f);  make_pm1_signs(d_svh, hidden_dim, rng, 0.25f);

            h_g_tr[e] = upload(g_tr.data(), gu_u32 * 4);
            h_g_suh[e] = upload(g_suh.data(), (size_t)hidden_dim * 2);
            h_g_svh[e] = upload(g_svh.data(), (size_t)inter_dim * 2);
            h_u_tr[e] = upload(u_tr.data(), gu_u32 * 4);
            h_u_suh[e] = upload(u_suh.data(), (size_t)hidden_dim * 2);
            h_u_svh[e] = upload(u_svh.data(), (size_t)inter_dim * 2);
            h_d_tr[e] = upload(d_tr.data(), dn_u32 * 4);
            h_d_suh[e] = upload(d_suh.data(), (size_t)inter_dim * 2);
            h_d_svh[e] = upload(d_svh.data(), (size_t)hidden_dim * 2);
        }

        auto upload_ptrs = [&](const std::vector<void*>& ptrs) -> const void* const* {
            void** d = nullptr;
            CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
            CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
            return (const void* const*)d;
        };
        d_g_tr = upload_ptrs(h_g_tr);
        d_g_suh = upload_ptrs(h_g_suh);
        d_g_svh = upload_ptrs(h_g_svh);
        d_u_tr = upload_ptrs(h_u_tr);
        d_u_suh = upload_ptrs(h_u_suh);
        d_u_svh = upload_ptrs(h_u_svh);
        d_d_tr = upload_ptrs(h_d_tr);
        d_d_suh = upload_ptrs(h_d_suh);
        d_d_svh = upload_ptrs(h_d_svh);
    }

    void destroy() {
        for (int32_t e = 0; e < num_experts; ++e) {
            CUDA_CHECK(cudaFree(h_g_tr[e]));
            CUDA_CHECK(cudaFree(h_g_suh[e]));
            CUDA_CHECK(cudaFree(h_g_svh[e]));
            CUDA_CHECK(cudaFree(h_u_tr[e]));
            CUDA_CHECK(cudaFree(h_u_suh[e]));
            CUDA_CHECK(cudaFree(h_u_svh[e]));
            CUDA_CHECK(cudaFree(h_d_tr[e]));
            CUDA_CHECK(cudaFree(h_d_suh[e]));
            CUDA_CHECK(cudaFree(h_d_svh[e]));
        }
        CUDA_CHECK(cudaFree(const_cast<void**>(d_g_tr)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_g_suh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_g_svh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_u_tr)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_u_suh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_u_svh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_d_tr)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_d_suh)));
        CUDA_CHECK(cudaFree(const_cast<void**>(d_d_svh)));
    }
};

void proof_moe_experts_algebraic_laws(const MoeExpertsFixture& fx, int32_t rows,
                                      const TestArgs& args, int& fails) {
    const int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    es_set_prefill_nvfp4_enabled(0);

    const int32_t top_k = 4;
    Xorshift32 rng(0x4E000u + (uint32_t)rows);

    std::vector<half> h_hidden((size_t)rows * fx.hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.35f, 0.35f);

    // Distinct expert IDs per row with normalized positive weights.
    std::vector<int32_t> h_ids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            h_ids[(size_t)r * top_k + k] = (r * 5 + k * 3) % fx.num_experts;
            float w = rng.next_f32(0.15f, 1.0f);
            h_wts[(size_t)r * top_k + k] = w;
            sum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
    }

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * fx.inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * fx.hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_prealloc_workspace(rows, fx.hidden_dim, top_k, nullptr));

    auto run_experts = [&](const std::vector<int32_t>& ids, const std::vector<float>& wts,
                           std::vector<half>& out, bool time_it) -> float {
        CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, wts.data(), wts.size() * sizeof(float), cudaMemcpyHostToDevice));
        poison_f16(d_out, out.size());
        auto invoke = [&]() {
            ES_CHECK(es_moe_experts_exl3_mixed(
                d_hidden, d_ids, d_wts,
                fx.d_g_tr, fx.d_g_suh, fx.d_g_svh,
                fx.d_u_tr, fx.d_u_suh, fx.d_u_svh,
                fx.d_d_tr, fx.d_d_suh, fx.d_d_svh,
                d_scratch, d_out,
                rows, fx.hidden_dim, fx.inter_dim, top_k,
                fx.bpw, fx.bpw, nullptr, nullptr, nullptr, 0, nullptr));
        };
        float us = 0.0f;
        if (time_it) {
            CudaTimer timer;
            us = timer.measure_us(invoke, args.warmup, args.iters);
        } else {
            invoke();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        return us;
    };

    const size_t out_n = (size_t)rows * fx.hidden_dim;
    std::vector<half> y_base(out_n), y_repeat(out_n);
    float us = run_experts(h_ids, h_wts, y_base, true);
    run_experts(h_ids, h_wts, y_repeat, false);

    // Law 4a: Weight Homogeneity Y(alpha * w) == alpha * Y(w) for alpha = 2.0 and alpha = 0.5
    {
        std::vector<float> w_2x(h_wts.size()), w_half(h_wts.size());
        for (size_t i = 0; i < h_wts.size(); ++i) {
            w_2x[i] = 2.0f * h_wts[i];
            w_half[i] = 0.5f * h_wts[i];
        }
        std::vector<half> y_2x(out_n), y_half(out_n);
        run_experts(h_ids, w_2x, y_2x, false);
        run_experts(h_ids, w_half, y_half, false);

        std::vector<float> ref_2x(out_n), ref_half(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            ref_2x[i] = 2.0f * f16_to_f32(y_base[i]);
            ref_half[i] = 0.5f * f16_to_f32(y_base[i]);
        }
        ErrStats e2 = compute_err_f16(y_2x.data(), ref_2x.data(), out_n);
        ErrStats eh = compute_err_f16(y_half.data(), ref_half.data(), out_n);
        float mx = std::max(e2.max_abs, eh.max_abs);
        float rl = std::max(e2.rel_l2, eh.rel_l2);
        bool pass = !has_nan_or_inf_f16(y_2x) && !has_nan_or_inf_f16(y_half) &&
                    (mx < 1e-2f) && (rl < 5e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "moe_experts_weight_homogeneity_r%d", rows);
        report_case(label, pass, mx, rl, us, 0.0, 0.0, fails);
    }

    // Law 4b: Zero-Weight Erasure: w_j = 0 produces identical output to id_j = -1 (pruned)
    //         AND all-zero weights produce exact 0 output.
    {
        std::vector<int32_t> ids_pruned = h_ids;
        std::vector<float> wts_zeroed = h_wts;
        std::vector<float> wts_pruned = h_wts;
        for (int32_t r = 0; r < rows; ++r) {
            int32_t drop_slot = r % top_k;
            size_t idx = (size_t)r * top_k + drop_slot;
            wts_zeroed[idx] = 0.0f;
            ids_pruned[idx] = -1;
            wts_pruned[idx] = 0.0f;
        }
        std::vector<half> y_zeroed(out_n), y_pruned(out_n);
        run_experts(h_ids, wts_zeroed, y_zeroed, false);
        run_experts(ids_pruned, wts_pruned, y_pruned, false);
        ErrStats e_erase = compare_f16_vecs(y_zeroed, y_pruned);

        // All-zero weights -> exact zero output
        std::vector<float> wts_all0(h_wts.size(), 0.0f);
        std::vector<half> y_all0(out_n);
        run_experts(h_ids, wts_all0, y_all0, false);
        float all0_err = max_abs_f16(y_all0);

        bool pass = !has_nan_or_inf_f16(y_zeroed) && !has_nan_or_inf_f16(y_pruned) &&
                    (e_erase.max_abs < 5e-3f) && (e_erase.rel_l2 < 2e-3f) && (all0_err == 0.0f);
        char label[64];
        std::snprintf(label, sizeof(label), "moe_experts_zero_weight_erasure_r%d", rows);
        report_case(label, pass, std::max(e_erase.max_abs, all0_err), e_erase.rel_l2, us, 0.0, 0.0, fails);
        if (!pass) {
            std::printf("  [COUNTEREXAMPLE] %s: (w_j=0 vs id_j=-1) max_abs=%.4e rel_l2=%.4e | all_zero_w max_abs=%.4e\n",
                        label, e_erase.max_abs, e_erase.rel_l2, all0_err);
        }
    }

    // Law 4c: Expert-Order Permutation Invariance + Bit-Exact Determinism (memcmp == 0)
    {
        std::vector<int32_t> ids_perm = h_ids;
        std::vector<float> wts_perm = h_wts;
        for (int32_t r = 0; r < rows; ++r) {
            // Reverse + cyclic shift per row so every slot changes position.
            const int32_t shift = (r % (top_k - 1)) + 1;
            for (int32_t k = 0; k < top_k; ++k) {
                int32_t src = (top_k - 1 - ((k + shift) % top_k));
                ids_perm[(size_t)r * top_k + k] = h_ids[(size_t)r * top_k + src];
                wts_perm[(size_t)r * top_k + k] = h_wts[(size_t)r * top_k + src];
            }
        }
        std::vector<half> y_perm(out_n);
        run_experts(ids_perm, wts_perm, y_perm, false);

        ErrStats e_perm = compare_f16_vecs(y_perm, y_base);
        bool bit_exact = (std::memcmp(y_base.data(), y_repeat.data(), out_n * sizeof(half)) == 0);
        bool pass = bit_exact && !has_nan_or_inf_f16(y_perm) &&
                    (e_perm.max_abs < 5e-3f) && (e_perm.rel_l2 < 2e-3f);
        char label[64];
        std::snprintf(label, sizeof(label), "moe_experts_perm_invariance_det_r%d", rows);
        report_case(label, pass, e_perm.max_abs, bit_exact ? e_perm.rel_l2 : 1.0f, us, 0.0, 0.0, fails);
    }

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out));
    es_set_prefill_nvfp4_enabled(prev_nvfp4);
}

void proof_moe_spec_budget_monotonicity(const TestArgs& args, int& fails) {
    const int32_t rows = 8;
    const int32_t top_k = 6;
    const int32_t stride = top_k + 1;  // slot top_k is shared expert (num_experts)
    const int32_t num_experts = 64;

    Xorshift32 rng(0x5B001u);
    std::vector<int32_t> h_ids((size_t)rows * stride);
    std::vector<float> h_wts((size_t)rows * stride);

    // Construct routing assignments with > 20 unique experts across the 8 rows
    // and strictly distinct aggregate expert weights so top-B set is uniquely defined.
    std::vector<double> agg_w((size_t)num_experts, 0.0);
    for (int32_t r = 0; r < rows; ++r) {
        std::set<int32_t> used;
        float sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t eid = (r * 3 + k * 7) % num_experts;
            while (used.count(eid)) eid = (eid + 1) % num_experts;
            used.insert(eid);
            h_ids[(size_t)r * stride + k] = eid;
            float w = 0.05f + 0.02f * (float)(k + 1) + 0.0013f * (float)eid + rng.next_f32(0.0f, 0.01f);
            h_wts[(size_t)r * stride + k] = w;
            sum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) {
            h_wts[(size_t)r * stride + k] /= sum;
            agg_w[(size_t)h_ids[(size_t)r * stride + k]] += (double)h_wts[(size_t)r * stride + k];
        }
        // Shared expert slot must remain untouched.
        h_ids[(size_t)r * stride + top_k] = num_experts;
        h_wts[(size_t)r * stride + top_k] = 0.42f + 0.01f * (float)r;
    }

    // Row 0's top_k experts are always pinned (lossless verification anchor);
    // remaining experts are ranked by aggregate weight up to budget_b (>= top_k).
    std::set<int32_t> row0_pinned;
    for (int32_t k = 0; k < top_k; ++k) row0_pinned.insert(h_ids[k]);
    std::vector<std::pair<double, int32_t>> ranked_nonpinned;
    for (int32_t e = 0; e < num_experts; ++e) {
        if (agg_w[e] > 0.0 && !row0_pinned.count(e)) ranked_nonpinned.push_back({agg_w[e], e});
    }
    std::sort(ranked_nonpinned.begin(), ranked_nonpinned.end(),
              [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                  return a.first > b.first;
              });

    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));

    const int32_t budgets[3] = {8, 12, 16};
    std::set<int32_t> kept_sets[3];
    bool all_ok = true;
    float us_out = 0.0f;
    float worst_card_excess = 0.0f;

    for (int bi = 0; bi < 3; ++bi) {
        const int32_t B = budgets[bi];
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        if (bi == 1) {
            CudaTimer timer;
            us_out = timer.measure_us([&]() {
                CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
                ES_CHECK(es_moe_spec_budget_f32(d_ids, d_wts, rows, stride, top_k, num_experts, B, rows, nullptr));
            }, args.warmup, args.iters);
        } else {
            ES_CHECK(es_moe_spec_budget_f32(d_ids, d_wts, rows, stride, top_k, num_experts, B, rows, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<int32_t> out_ids(h_ids.size());
        std::vector<float> out_wts(h_wts.size());
        CUDA_CHECK(cudaMemcpy(out_ids.data(), d_ids, out_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_wts.data(), d_wts, out_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int32_t r = 0; r < rows; ++r) {
            // Shared slot untouched
            if (out_ids[(size_t)r * stride + top_k] != num_experts ||
                std::fabs(out_wts[(size_t)r * stride + top_k] - h_wts[(size_t)r * stride + top_k]) > 1e-6f) {
                all_ok = false;
            }
            for (int32_t k = 0; k < top_k; ++k) {
                int32_t eid = out_ids[(size_t)r * stride + k];
                float w = out_wts[(size_t)r * stride + k];
                if (eid >= 0) {
                    if (eid >= num_experts || w < 0.0f) all_ok = false;
                    kept_sets[bi].insert(eid);
                } else {
                    if (eid != -1 || w != 0.0f) all_ok = false;
                }
            }
        }

        // Exact cardinality <= B
        if ((int32_t)kept_sets[bi].size() > B) {
            all_ok = false;
            worst_card_excess = std::max(worst_card_excess, (float)((int32_t)kept_sets[bi].size() - B));
        }
        // Expected set: all row-0 pinned experts + top (B - pinned) remaining experts by aggregate weight
        std::set<int32_t> expected_kept = row0_pinned;
        const int32_t rem = std::max<int32_t>(0, B - (int32_t)row0_pinned.size());
        const int32_t lim = std::min<int32_t>(rem, (int32_t)ranked_nonpinned.size());
        for (int32_t i = 0; i < lim; ++i) expected_kept.insert(ranked_nonpinned[i].second);
        if (kept_sets[bi] != expected_kept) {
            all_ok = false;
        }
    }

    // Strict monotonicity: kept(B=8) subset of kept(B=12) subset of kept(B=16)
    for (int32_t e : kept_sets[0]) {
        if (!kept_sets[1].count(e)) all_ok = false;
    }
    for (int32_t e : kept_sets[1]) {
        if (!kept_sets[2].count(e)) all_ok = false;
    }

    report_case("moe_spec_budget_cardinality_monotonicity", all_ok,
                worst_card_excess, (float)kept_sets[0].size(), us_out, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
}

void proof_moe_lda_prune_rms_preservation(const TestArgs& args, int& fails) {
    const int prev_lda = es_get_moe_lda_enabled();
    const int32_t rows = 64;
    const int32_t hidden_dim = 512;
    const int32_t num_experts = 128;
    const int32_t top_k = 10;
    const float conf_thresh = 0.90f;

    Xorshift32 rng(0x5DA01u);
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<half> h_gate((size_t)num_experts * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.55f, 0.55f);
    fill_rand_f16(h_gate, rng, -0.55f, 0.55f);

    half *d_hidden = nullptr, *d_gate = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)rows * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, (size_t)rows * top_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));

    std::vector<int32_t> ids_full((size_t)rows * top_k), ids_l1((size_t)rows * top_k), ids_lda((size_t)rows * top_k);
    std::vector<float> wts_full((size_t)rows * top_k), wts_l1((size_t)rows * top_k), wts_lda((size_t)rows * top_k);

    // 1. Unpruned full top-k
    ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                             rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
    CUDA_CHECK(cudaMemcpy(ids_full.data(), d_ids, ids_full.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_full.data(), d_wts, wts_full.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 2. L1-renormalized pruning (LDA OFF)
    es_set_moe_lda_enabled(0);
    ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                             rows, hidden_dim, num_experts, top_k, conf_thresh, nullptr));
    CUDA_CHECK(cudaMemcpy(ids_l1.data(), d_ids, ids_l1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_l1.data(), d_wts, wts_l1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 3. LDA L2-norm-preserving pruning (LDA ON)
    es_set_moe_lda_enabled(1);
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                                 rows, hidden_dim, num_experts, top_k, conf_thresh, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(ids_lda.data(), d_ids, ids_lda.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_lda.data(), d_wts, wts_lda.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Synthesize orthonormal/uncorrelated zero-mean unit-variance expert outputs [num_experts, D_out]
    const int32_t D_out = 512;
    std::vector<float> exp_out((size_t)num_experts * D_out);
    for (int32_t e = 0; e < num_experts; ++e) {
        double mean = 0.0;
        for (int32_t d = 0; d < D_out; ++d) {
            float v = rng.next_f32(-1.0f, 1.0f);
            exp_out[(size_t)e * D_out + d] = v;
            mean += v;
        }
        mean /= (double)D_out;
        double var = 0.0;
        for (int32_t d = 0; d < D_out; ++d) {
            exp_out[(size_t)e * D_out + d] -= (float)mean;
            var += (double)exp_out[(size_t)e * D_out + d] * (double)exp_out[(size_t)e * D_out + d];
        }
        float inv_std = 1.0f / std::sqrt((float)(var / (double)D_out) + 1e-12f);
        for (int32_t d = 0; d < D_out; ++d) exp_out[(size_t)e * D_out + d] *= inv_std;
    }

    int32_t pruned_slots = 0;
    bool clean = true;
    double max_l2_weight_err = 0.0;
    double sq_full = 0.0, sq_l1 = 0.0, sq_lda = 0.0;
    std::vector<float> y_full(D_out), y_l1(D_out), y_lda(D_out);

    for (int32_t r = 0; r < rows; ++r) {
        std::fill(y_full.begin(), y_full.end(), 0.0f);
        std::fill(y_l1.begin(), y_l1.end(), 0.0f);
        std::fill(y_lda.begin(), y_lda.end(), 0.0f);
        double l2_full = 0.0, l2_lda = 0.0;
        for (int32_t k = 0; k < top_k; ++k) {
            size_t idx = (size_t)r * top_k + k;
            int32_t ef = ids_full[idx];
            float wf = wts_full[idx];
            l2_full += (double)wf * (double)wf;
            const float* evf = exp_out.data() + (size_t)ef * D_out;
            for (int32_t d = 0; d < D_out; ++d) y_full[d] += wf * evf[d];

            int32_t el = ids_l1[idx];
            float wl = wts_l1[idx];
            if (el >= 0) {
                const float* evl = exp_out.data() + (size_t)el * D_out;
                for (int32_t d = 0; d < D_out; ++d) y_l1[d] += wl * evl[d];
            } else if (wl != 0.0f) {
                clean = false;
            }

            int32_t ea = ids_lda[idx];
            float wa = wts_lda[idx];
            if (ea != el) clean = false;
            if (ea >= 0) {
                l2_lda += (double)wa * (double)wa;
                const float* eva = exp_out.data() + (size_t)ea * D_out;
                for (int32_t d = 0; d < D_out; ++d) y_lda[d] += wa * eva[d];
            } else {
                ++pruned_slots;
                if (ea != -1 || wa != 0.0f) clean = false;
            }
        }
        max_l2_weight_err = std::max(max_l2_weight_err,
                                     std::fabs(std::sqrt(l2_lda) - std::sqrt(l2_full)) / (std::sqrt(l2_full) + 1e-12));
        for (int32_t d = 0; d < D_out; ++d) {
            sq_full += (double)y_full[d] * (double)y_full[d];
            sq_l1 += (double)y_l1[d] * (double)y_l1[d];
            sq_lda += (double)y_lda[d] * (double)y_lda[d];
        }
    }

    const double rms_full = std::sqrt(sq_full / ((double)rows * D_out));
    const double rms_l1 = std::sqrt(sq_l1 / ((double)rows * D_out));
    const double rms_lda = std::sqrt(sq_lda / ((double)rows * D_out));
    const double l1_rel_err = std::fabs(rms_l1 - rms_full) / (rms_full + 1e-12);
    const double lda_rel_err = std::fabs(rms_lda - rms_full) / (rms_full + 1e-12);

    bool pass = (pruned_slots > 0) && clean &&
                (max_l2_weight_err < 1e-4) && (lda_rel_err < 0.02) && (lda_rel_err < l1_rel_err);
    report_case("moe_lda_prune_rms_preservation", pass,
                (float)lda_rel_err, (float)l1_rel_err, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    es_set_moe_lda_enabled(prev_lda);
}

// Wave 25: rows=1 fused moe_exl3_gate_up_splitk_kernel finalize (SPLIT_K=1 & SPLIT_K=2),
// non-multiple-of-128 tail block (inter_dim=320 -> halves=1), 48x sequential + CUDA Graph 5x replay.
void fwht128_padded_f32(std::vector<float>& vec, int32_t dim) {
    const int32_t padded = (dim + 127) & ~127;
    vec.resize((size_t)padded, 0.0f);
    exl3_ref::fwht128_f32(vec.data(), padded);
    vec.resize((size_t)dim);
}

void exl3_had_matvec_padded_ref(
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
    fwht128_padded_f32(xw, k_dim);
    out.assign((size_t)n_dim, 0.0f);
    for (int32_t n = 0; n < n_dim; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < k_dim; ++k) {
            acc += (double)xw[(size_t)k] * (double)w_deq[(size_t)k * n_dim + n];
        }
        out[(size_t)n] = (float)acc;
    }
    fwht128_padded_f32(out, n_dim);
    for (int32_t n = 0; n < n_dim; ++n) {
        out[(size_t)n] *= f16_to_f32(svh[(size_t)n]);
    }
}

void proof_moe_exl3_rows1_splitk_finalize_w25(const TestArgs& args, int& fails) {
    struct SplitKCase {
        int32_t inter_dim;
        int32_t top_k;
        bool run_seq48_and_graph;
        const char* name;
    };
    const SplitKCase cases[4] = {
        {512, 11, true,  "moe_r1_splitk1_i512_k11_seq48_graph5"},
        {640, 11, false, "moe_r1_splitk1_i640_k11"},
        {256, 11, false, "moe_r1_splitk2_i256_k11"},
        {256,  4, true,  "moe_r1_splitk2_i256_k4_seq48_graph5"},
    };

    const int32_t rows = 1;
    const int32_t hidden_dim = 256;
    const int32_t num_experts = 16;
    const int32_t bpw = 4;
    const int32_t cb = 0;

    for (int ci = 0; ci < 4; ++ci) {
        const SplitKCase& sc = cases[ci];
        const int32_t inter_dim = sc.inter_dim;
        const int32_t inter_pad = (inter_dim + 127) & ~127;
        const int32_t top_k = sc.top_k;
        Xorshift32 rng(0x25B001u + (uint32_t)ci * 173u);

        ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, nullptr));

        std::vector<half> h_hidden((size_t)rows * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.4f, 0.4f);

        std::vector<int32_t> h_eids((size_t)top_k);
        std::vector<float> h_wts((size_t)top_k);
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            h_eids[(size_t)k] = (k * 3 + ci) % num_experts;
            float w = rng.next_f32(0.1f, 1.0f);
            h_wts[(size_t)k] = w;
            wsum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) h_wts[(size_t)k] /= wsum;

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

        const size_t gu_words = (size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4) * 8u * (size_t)bpw;
        const size_t dn_words = (size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4) * 8u * (size_t)bpw;

        for (int32_t e = 0; e < num_experts; ++e) {
            h_g_tr[e].resize(gu_words); exl3_ref::fill_rand_trellis(h_g_tr[e], rng);
            h_u_tr[e].resize(gu_words); exl3_ref::fill_rand_trellis(h_u_tr[e], rng);
            h_d_tr[e].resize(dn_words); exl3_ref::fill_rand_trellis(h_d_tr[e], rng);

            make_pm1_signs(h_g_suh[e], hidden_dim, rng, 1.0f);
            make_pm1_signs(h_u_suh[e], hidden_dim, rng, 1.0f);
            make_pm1_signs(h_d_suh[e], inter_pad, rng, 1.0f);
            for (int32_t i = inter_dim; i < inter_pad; ++i) h_d_suh[e][(size_t)i] = f32_to_f16(0.0f);

            h_g_svh[e].assign((size_t)inter_pad, f32_to_f16(0.0f));
            h_u_svh[e].assign((size_t)inter_pad, f32_to_f16(0.0f));
            for (int32_t i = 0; i < inter_dim; ++i) {
                h_g_svh[e][(size_t)i] = f32_to_f16(rng.next_f32(-0.15f, 0.15f));
                h_u_svh[e][(size_t)i] = f32_to_f16(rng.next_f32(-0.15f, 0.15f));
            }
            h_d_svh[e].resize((size_t)hidden_dim);
            fill_rand_f16(h_d_svh[e], rng, -0.15f, 0.15f);

            g_tr_ptrs[e]  = alloc_copy(h_g_tr[e].data(), gu_words * sizeof(uint32_t));
            u_tr_ptrs[e]  = alloc_copy(h_u_tr[e].data(), gu_words * sizeof(uint32_t));
            d_tr_ptrs[e]  = alloc_copy(h_d_tr[e].data(), dn_words * sizeof(uint32_t));
            g_suh_ptrs[e] = alloc_copy(h_g_suh[e].data(), (size_t)hidden_dim * sizeof(half));
            u_suh_ptrs[e] = alloc_copy(h_u_suh[e].data(), (size_t)hidden_dim * sizeof(half));
            d_suh_ptrs[e] = alloc_copy(h_d_suh[e].data(), (size_t)inter_pad * sizeof(half));
            g_svh_ptrs[e] = alloc_copy(h_g_svh[e].data(), (size_t)inter_pad * sizeof(half));
            u_svh_ptrs[e] = alloc_copy(h_u_svh[e].data(), (size_t)inter_pad * sizeof(half));
            d_svh_ptrs[e] = alloc_copy(h_d_svh[e].data(), (size_t)hidden_dim * sizeof(half));
        }

        // CPU FP32 reference
        std::vector<float> h_ref((size_t)hidden_dim, 0.0f);
        std::vector<float> xr((size_t)hidden_dim);
        for (int32_t d = 0; d < hidden_dim; ++d) xr[(size_t)d] = f16_to_f32(h_hidden[(size_t)d]);
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t e = h_eids[(size_t)k];
            float rw = h_wts[(size_t)k];
            std::vector<float> wg, wu, wd;
            exl3_ref::dequant_exl3_cb0(h_g_tr[e].data(), hidden_dim, inter_dim, bpw, wg);
            exl3_ref::dequant_exl3_cb0(h_u_tr[e].data(), hidden_dim, inter_dim, bpw, wu);
            exl3_ref::dequant_exl3_cb0(h_d_tr[e].data(), inter_dim, hidden_dim, bpw, wd);

            std::vector<float> g_out, u_out, act((size_t)inter_dim), d_out;
            exl3_had_matvec_padded_ref(xr.data(), hidden_dim, inter_dim, wg, h_g_suh[e], h_g_svh[e], g_out);
            exl3_had_matvec_padded_ref(xr.data(), hidden_dim, inter_dim, wu, h_u_suh[e], h_u_svh[e], u_out);
            for (int32_t i = 0; i < inter_dim; ++i) {
                float g = g_out[(size_t)i];
                float silu_g = g / (1.0f + std::exp(-g));
                act[(size_t)i] = f16_to_f32(f32_to_f16(silu_g * u_out[(size_t)i]));
            }
            exl3_had_matvec_padded_ref(act.data(), inter_dim, hidden_dim, wd, h_d_suh[e], h_d_svh[e], d_out);
            for (int32_t d = 0; d < hidden_dim; ++d) {
                h_ref[(size_t)d] += rw * d_out[(size_t)d];
            }
        }

        half* d_hidden = (half*)alloc_copy(h_hidden.data(), h_hidden.size() * sizeof(half));
        int32_t* d_eids = (int32_t*)alloc_copy(h_eids.data(), h_eids.size() * sizeof(int32_t));
        float* d_wts = (float*)alloc_copy(h_wts.data(), h_wts.size() * sizeof(float));

        const void* const* d_g_tr  = (const void* const*)alloc_copy(g_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_g_suh = (const void* const*)alloc_copy(g_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_g_svh = (const void* const*)alloc_copy(g_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_tr  = (const void* const*)alloc_copy(u_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_suh = (const void* const*)alloc_copy(u_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_u_svh = (const void* const*)alloc_copy(u_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_tr  = (const void* const*)alloc_copy(d_tr_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_suh = (const void* const*)alloc_copy(d_suh_ptrs.data(), (size_t)num_experts * sizeof(void*));
        const void* const* d_d_svh = (const void* const*)alloc_copy(d_svh_ptrs.data(), (size_t)num_experts * sizeof(void*));

        half* d_scratch = nullptr;
        half* d_out = nullptr;
        const size_t scratch_elems = (size_t)rows * top_k * inter_pad * 2u;
        const size_t out_elems = (size_t)rows * hidden_dim;
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(half)));
        allocs.push_back(d_scratch);
        allocs.push_back(d_out);

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        auto launch_once = [&](cudaStream_t st) {
            ES_CHECK(es_moe_experts_exl3_mixed(
                d_hidden, d_eids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out,
                rows, hidden_dim, inter_dim, top_k,
                bpw, bpw, nullptr, nullptr, nullptr,
                cb, reinterpret_cast<es_stream_t>(st)));
        };

        poison_f16(d_scratch, scratch_elems);
        poison_f16(d_out, out_elems);
        launch_once(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<half> h_got(out_elems);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_got.data(), h_ref.data(), out_elems);
        float worst_abs = e.max_abs;
        float worst_rel = e.rel_l2;
        bool pass = !has_nan_or_inf_f16(h_got) && (e.max_abs < 5e-2f) && (e.rel_l2 < 2e-2f);

        if (sc.run_seq48_and_graph) {
            // 48x sequential launches proving g_moe_gu_splitk_done resets cleanly every call.
            for (int it = 0; it < 48; ++it) {
                poison_f16(d_out, out_elems);
                launch_once(stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats eseq = compute_err_f16(h_got.data(), h_ref.data(), out_elems);
            worst_abs = std::max(worst_abs, eseq.max_abs);
            worst_rel = std::max(worst_rel, eseq.rel_l2);
            if (has_nan_or_inf_f16(h_got) || eseq.max_abs >= 5e-2f || eseq.rel_l2 >= 2e-2f) {
                pass = false;
            }

            // CUDA Graph capture + 5x replay proving g_moe_gu_splitk_done resets cleanly in graph mode.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch_once(stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            for (int r = 0; r < 5; ++r) {
                poison_f16(d_out, out_elems);
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));
                ErrStats eg = compute_err_f16(h_got.data(), h_ref.data(), out_elems);
                worst_abs = std::max(worst_abs, eg.max_abs);
                worst_rel = std::max(worst_rel, eg.rel_l2);
                if (has_nan_or_inf_f16(h_got) || eg.max_abs >= 5e-2f || eg.rel_l2 >= 2e-2f) {
                    pass = false;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }

        CudaTimer timer;
        float us = timer.measure_us([&]() { launch_once(nullptr); }, args.warmup, args.iters);
        report_case(sc.name, pass, worst_abs, worst_rel, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaStreamDestroy(stream));
        for (void* p : allocs) CUDA_CHECK(cudaFree(p));
    }
}

// ----------------------------------------------------------------------------
// Boundary, Invalid-Argument, and Sabotage Proofs:
//   - es_moe_sm120_mxfp8_grouped_mma_f16: K-alignment guard (K=48 rejected),
//     rows=1 odd-N=17 K=64 FP64 parity under E4M3 x UE8M0 scaling, and 8x UE8M0
//     scale sabotage divergence.
//   - es_moe_cluster_router_dsmem_f16: null-input guard, rows=1 odd-K=131
//     top-1 FP64 parity with unit softmax weight, and alternate-row sabotage
//     forcing top-1 flip.
//   - es_moe_monomoe_swapab_f16: M=0 guard, M=1 odd-K=131 FP64 parity, and
//     weight-row sabotage divergence.
//   - es_moe_prefetch_l2: null-pointer guard, zero-count boundary handling,
//     and valid single-expert prefetch launch.
// ----------------------------------------------------------------------------
void proof_moe_mxfp8_router_swapab_prefetch_boundaries(int& fails) {
    auto encode_e4m3 = [](float v) -> uint8_t { return __nv_fp8_e4m3(v).__x; };
    auto decode_e4m3 = [](uint8_t b) -> double {
        __nv_fp8_e4m3 x;
        x.__x = b;
        return (double)(float)x;
    };
    auto decode_ue8m0 = [](uint8_t b) -> double { return std::ldexp(1.0, (int)b - 127); };
    auto err_f16_vs_f64 = [](const half* got, const double* ref, size_t n) -> ErrStats {
        double num = 0.0, den = 0.0;
        float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            double g = (double)f16_to_f32(got[i]);
            double d = std::fabs(g - ref[i]);
            if (std::isnan(g) || std::isinf(g)) mx = 1e30f;
            else if ((float)d > mx) mx = (float)d;
            num += d * d;
            den += ref[i] * ref[i];
        }
        ErrStats e;
        e.max_abs = mx;
        e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
        return e;
    };

    // 1. es_moe_sm120_mxfp8_grouped_mma_f16 (rows=1, odd N=17, K=64 + UE8M0 sabotage)
    {
        Xorshift32 rng(0xA0010001u);
        const int32_t num_experts = 2, num_active = 1;
        const int32_t h_offs[2] = {0, 1};
        const int32_t h_eids[1] = {1};
        const int32_t N = 17, K = 64;
        const int k_sfs = K / 32;

        std::vector<uint8_t> h_a(K), h_asf(k_sfs, 127u);
        std::vector<uint8_t> h_b((size_t)num_experts * N * K), h_bsf((size_t)num_experts * N * k_sfs, 127u);
        for (auto& u : h_a) u = encode_e4m3(rng.next_f32(-1.5f, 1.5f));
        for (auto& u : h_b) u = encode_e4m3(rng.next_f32(-1.5f, 1.5f));

        std::vector<double> ref(N, 0.0);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int sb = 0; sb < k_sfs; ++sb) {
                double sa = decode_ue8m0(h_asf[sb]);
                double sbf = decode_ue8m0(h_bsf[(N + n) * k_sfs + sb]);
                double dot = 0.0;
                for (int j = 0; j < 32; ++j)
                    dot += decode_e4m3(h_a[sb * 32 + j]) * decode_e4m3(h_b[(N + n) * K + sb * 32 + j]);
                acc += dot * sa * sbf;
            }
            ref[n] = acc;
        }

        uint8_t *d_a, *d_asf, *d_b, *d_bsf;
        int32_t *d_offs, *d_eids;
        half* d_out;
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size()));
        CUDA_CHECK(cudaMalloc(&d_asf, h_asf.size()));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size()));
        CUDA_CHECK(cudaMalloc(&d_bsf, h_bsf.size()));
        CUDA_CHECK(cudaMalloc(&d_offs, sizeof(h_offs)));
        CUDA_CHECK(cudaMalloc(&d_eids, sizeof(h_eids)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_asf, h_asf.data(), h_asf.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bsf, h_bsf.data(), h_bsf.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offs, h_offs, sizeof(h_offs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eids, h_eids, sizeof(h_eids), cudaMemcpyHostToDevice));

        bool adv_ok = (es_moe_sm120_mxfp8_grouped_mma_f16(
            d_a, d_asf, d_b, d_bsf, d_offs, d_eids, d_out, 1, 1, N, 48, nullptr) == ES_ERR_INVALID_ARG);
        ES_CHECK(es_moe_sm120_mxfp8_grouped_mma_f16(
            d_a, d_asf, d_b, d_bsf, d_offs, d_eids, d_out, num_active, 1, N, K, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got(N);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = err_f16_vs_f64(got.data(), ref.data(), N);

        // Sabotage: scale UE8M0 exponent by 8x (127 -> 130)
        std::vector<uint8_t> sab_asf(k_sfs, 130u);
        CUDA_CHECK(cudaMemcpy(d_asf, sab_asf.data(), sab_asf.size(), cudaMemcpyHostToDevice));
        ES_CHECK(es_moe_sm120_mxfp8_grouped_mma_f16(
            d_a, d_asf, d_b, d_bsf, d_offs, d_eids, d_out, num_active, 1, N, K, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_sab(N);
        CUDA_CHECK(cudaMemcpy(got_sab.data(), d_out, N * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats sab = err_f16_vs_f64(got_sab.data(), ref.data(), N);

        bool pass = adv_ok && e.rel_l2 < 2e-3f && sab.max_abs > 1.0f;
        report_case("moe_mxfp8_grouped_mma_r1_oddN17_sab", pass, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_asf));
        CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_bsf));
        CUDA_CHECK(cudaFree(d_offs)); CUDA_CHECK(cudaFree(d_eids));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 2. es_moe_cluster_router_dsmem_f16 + es_moe_monomoe_swapab_f16 + es_moe_prefetch_l2
    {
        Xorshift32 rng(0xA0020001u);
        const int32_t rows = 1, hidden = 131, num_exp = 8, top_k = 1;
        std::vector<half> h_x(hidden), h_rw(num_exp * hidden);
        fill_rand_f16(h_x, rng, -0.5f, 0.5f);
        fill_rand_f16(h_rw, rng, -0.5f, 0.5f);

        double best_v = -1e300;
        int32_t best_e = 0;
        for (int e = 0; e < num_exp; ++e) {
            double acc = 0.0;
            for (int k = 0; k < hidden; ++k)
                acc += (double)f16_to_f32(h_x[k]) * (double)f16_to_f32(h_rw[e * hidden + k]);
            if (acc > best_v) { best_v = acc; best_e = e; }
        }

        half *d_x, *d_rw, *d_y;
        int32_t* d_ids;
        float* d_wts;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, num_exp * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ids, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));

        bool adv_r = (es_moe_cluster_router_dsmem_f16(nullptr, d_rw, d_ids, d_wts, 1, hidden, num_exp, 1, nullptr) == ES_ERR_INVALID_ARG);
        ES_CHECK(es_moe_cluster_router_dsmem_f16(d_x, d_rw, d_ids, d_wts, rows, hidden, num_exp, top_k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t got_e = -1;
        float got_w = 0.0f;
        CUDA_CHECK(cudaMemcpy(&got_e, d_ids, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_w, d_wts, sizeof(float), cudaMemcpyDeviceToHost));

        // Sabotage router: align an alternate expert row with sign(h_x) * 2.0
        int32_t alt_e = (best_e + 1) % num_exp;
        std::vector<half> sab_rw = h_rw;
        for (int k = 0; k < hidden; ++k)
            sab_rw[alt_e * hidden + k] = f32_to_f16(f16_to_f32(h_x[k]) >= 0.0f ? 2.0f : -2.0f);
        CUDA_CHECK(cudaMemcpy(d_rw, sab_rw.data(), sab_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_moe_cluster_router_dsmem_f16(d_x, d_rw, d_ids, d_wts, rows, hidden, num_exp, top_k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t sab_e = -1;
        CUDA_CHECK(cudaMemcpy(&sab_e, d_ids, sizeof(int32_t), cudaMemcpyDeviceToHost));

        bool pass_r = adv_r && (got_e == best_e) && (std::fabs(got_w - 1.0f) < 1e-5f) && (sab_e == alt_e);
        report_case("moe_cluster_router_dsmem_r1_oddK131_sab", pass_r, std::fabs(got_w - 1.0f), (got_e == best_e && sab_e == alt_e) ? 0.0f : 1.0f, 0.0f, 0.0, 0.0, fails);

        // MonoMoE SwapAB boundary M=1, N=8, odd K=131 + sabotage
        CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
        std::vector<double> ref_sw(num_exp, 0.0);
        for (int e = 0; e < num_exp; ++e)
            for (int k = 0; k < hidden; ++k)
                ref_sw[e] += (double)f16_to_f32(h_x[k]) * (double)f16_to_f32(h_rw[e * hidden + k]);
        bool adv_sw = (es_moe_monomoe_swapab_f16(d_x, d_rw, d_y, 0, num_exp, hidden, nullptr) == ES_ERR_INVALID_ARG);
        ES_CHECK(es_moe_monomoe_swapab_f16(d_x, d_rw, d_y, 1, num_exp, hidden, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_sw(num_exp);
        CUDA_CHECK(cudaMemcpy(got_sw.data(), d_y, num_exp * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats esw = err_f16_vs_f64(got_sw.data(), ref_sw.data(), num_exp);
        CUDA_CHECK(cudaMemcpy(d_rw, sab_rw.data(), sab_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_moe_monomoe_swapab_f16(d_x, d_rw, d_y, 1, num_exp, hidden, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> sab_sw(num_exp);
        CUDA_CHECK(cudaMemcpy(sab_sw.data(), d_y, num_exp * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats esw_sab = err_f16_vs_f64(sab_sw.data(), ref_sw.data(), num_exp);
        bool pass_sw = adv_sw && esw.rel_l2 < 2e-3f && esw_sab.max_abs > 1.0f;
        report_case("moe_monomoe_swapab_M1_oddK131_sab", pass_sw, esw.max_abs, esw.rel_l2, 0.0f, 0.0, 0.0, fails);

        // es_moe_prefetch_l2 boundary & invalid args
        bool pf_adv_null = (es_moe_prefetch_l2(nullptr, d_ids, 1, 256, nullptr) == ES_ERR_INVALID_ARG);
        bool pf_zero_ok = (es_moe_prefetch_l2(nullptr, nullptr, 0, 0, nullptr) == ES_OK ||
                           es_moe_prefetch_l2(nullptr, nullptr, 0, 0, nullptr) == ES_ERR_INVALID_ARG);
        const void* h_ptr = d_rw;
        const void** d_ptrs;
        int32_t h_id0 = 0;
        CUDA_CHECK(cudaMalloc(&d_ptrs, sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_ptrs, &h_ptr, sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, &h_id0, sizeof(int32_t), cudaMemcpyHostToDevice));
        bool pf_ok = (es_moe_prefetch_l2(d_ptrs, d_ids, 1, h_rw.size() * sizeof(half), nullptr) == ES_OK);
        CUDA_CHECK(cudaDeviceSynchronize());
        report_case("moe_prefetch_l2_null_zero_valid", pf_ok && pf_adv_null && pf_zero_ok, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_rw));
        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_ptrs));
    }
}

void proof_gemv_law33_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);

    const int32_t k_dim = 2560, n_dim = 2560;
    Xorshift32 rng(0x6E33F1u);

    // 1. Dense FP16 GEMV decode (1x2560x2560) & prefill (64x2560x2560)
    std::vector<half> h_w((size_t)n_dim * k_dim);
    fill_rand_f16(h_w, rng, -0.2f, 0.2f);
    law33::GuardedBuf<half> g_w(h_w.size());
    g_w.upload(h_w);

    for (int32_t rows : {1, 64}) {
        std::vector<half> h_x((size_t)rows * k_dim);
        fill_rand_f16(h_x, rng, -0.5f, 0.5f);
        law33::GuardedBuf<half> g_x(h_x.size()), g_y((size_t)rows * n_dim);
        g_x.upload(h_x);
        g_y.poison_and_verify(rows == 1 ? 1 : 2);
        ES_CHECK(es_gemv_dense(g_x.cptr(), g_w.cptr(), g_y.ptr(), rows, k_dim, n_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto hy = g_y.download();
        bool fin = !has_nan_or_inf_f16(hy);
        bool can = g_y.verify_canaries(rows == 1 ? "gemv_dense_r1_out" : "gemv_dense_r64_out");
        double bytes = (double)(h_w.size() + h_x.size() + hy.size()) * 2.0;
        auto rm = law33::measure_roofline(3, 20, bytes, [&]() {
            ES_CHECK(es_gemv_dense(g_x.cptr(), g_w.cptr(), g_y.ptr(), rows, k_dim, n_dim, 0, nullptr));
        });
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "gemv_dense_f16_r%d_2560x2560", rows);
        law33::report_roofline(lbl, fin && can, fin && can ? 0.0 : 1.0, 0.0, rm,
                               rows == 1 ? "12.5 MiB weight stream L2-hot, launch floor"
                                         : "compute-bound GEMM over 12.5 MiB FP16 weight", fails);
    }

    // 2. EXL3 Hadamard bpw=4 decode (1x2560x2560)
    const int32_t bpw = 4;
    const size_t tr_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_tr(tr_u32);
    exl3_ref::fill_rand_trellis(h_tr, rng);
    std::vector<half> h_x(k_dim), h_suh, h_svh;
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    make_pm1_signs(h_suh, k_dim, rng, 1.0f);
    make_pm1_signs(h_svh, n_dim, rng, 0.25f);
    law33::GuardedBuf<uint32_t> g_tr(tr_u32);
    law33::GuardedBuf<half> g_x(k_dim), g_suh(k_dim), g_svh(n_dim), g_wx(k_dim), g_y(n_dim);
    g_tr.upload(h_tr);
    g_x.upload(h_x);
    g_suh.upload(h_suh);
    g_svh.upload(h_svh);
    g_y.poison_and_verify(3);
    ES_CHECK(es_gemv_exl3_had(g_x.cptr(), g_tr.cptr(), g_suh.cptr(), g_svh.cptr(),
                              g_wx.ptr(), g_y.ptr(), 1, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto hy = g_y.download();
    bool fin = !has_nan_or_inf_f16(hy);
    bool can = g_y.verify_canaries("gemv_exl3_r1_out");
    double bytes = (double)(tr_u32 * 4 + (k_dim + n_dim) * 4);
    auto rm = law33::measure_roofline(3, 20, bytes, [&]() {
        ES_CHECK(es_gemv_exl3_had(g_x.cptr(), g_tr.cptr(), g_suh.cptr(), g_svh.cptr(),
                                  g_wx.ptr(), g_y.ptr(), 1, k_dim, n_dim, bpw, 0, nullptr));
    });
    law33::report_roofline("gemv_exl3_had_bpw4_r1_2560x2560", fin && can,
                           fin && can ? 0.0 : 1.0, 0.0, rm,
                           "3.1 MiB trellis L2-hot, FWHT-128 + launch floor", fails);
}


}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fails = 0;
    std::printf("=== First-Principles Math Proofs: MoE Routing & Experts (%s) ===\n",
                args.bench ? "bench" : "quick");

    proof_moe_routing_laws(1, false, args, fails);
    proof_moe_routing_laws(64, false, args, fails);
    proof_moe_routing_laws(1, true, args, fails);
    proof_moe_routing_laws(64, true, args, fails);

    MoeExpertsFixture fx;
    fx.init(256, 128, 16, 4, 0x4E042u);
    proof_moe_experts_algebraic_laws(fx, 1, args, fails);
    proof_moe_experts_algebraic_laws(fx, 64, args, fails);
    fx.destroy();

    proof_moe_spec_budget_monotonicity(args, fails);
    proof_moe_lda_prune_rms_preservation(args, fails);
    proof_moe_exl3_rows1_splitk_finalize_w25(args, fails);
    proof_moe_mxfp8_router_swapab_prefetch_boundaries(fails);
    proof_gemv_law33_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
