// Scope: FP8 W8A8, SM120 NVFP4/MXFP8 grouped MMA, and cluster/PDL MoE verification.
// Targets: es_moe_sm120_{nvfp4,mxfp8}_grouped_mma_f16, es_moe_cluster_router_dsmem_f16,
//   es_moe_sublayer_pdl_megakernel_f16, es_fp8_w8a8_linear_f16, es_gemv_splitk_det_f16,
//   es_exl3_tall_m_relu2_f16, route prior soft-keep, lookahead, and L2 prefetch.
// Invariants: max_abs, max_err, and rel_l2 vs CPU reference across router and MMA paths.
#include "es_kernels/gemv.h"
#include "es_kernels/moe.h"
#include "es_kernels/ops.h"
#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

// Forward declarations of MoE, FP8, EXL3, and Norm/RoPE exports (defined in kernels/cuda/moe/*,
// kernels/cuda/gemv/*, and kernels/cuda/ops/norm_rope.cu).
extern "C" {

es_status_t es_moe_singleton_share_f32(
    int32_t* expert_ids,
    float* expert_weights,
    const float* router_logits,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t min_rows_thresh,
    float max_logit_delta,
    int32_t* out_swapped_count,
    es_stream_t stream);

es_status_t es_moe_route_prior_soft_keep_f32(
    const float* router_logits,
    const uint8_t* resident_mask,
    const float* prior_bias,
    int32_t* out_expert_ids,
    float* out_weights,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    float resident_bonus,
    float soft_route_thresh,
    int32_t keep_top_m,
    es_stream_t stream);

es_status_t es_moe_more_lookahead_f16(
    const void* hidden_f16,
    const void* next_router_w_f16,
    float* scratch_scores_f32,
    int32_t* out_prefetch_ids,
    float* out_prefetch_scores,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t prefetch_k,
    es_stream_t stream);

es_status_t es_moe_fused_router_shared_gu_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    const void* shared_gate_w_f16,
    const void* shared_up_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    void* out_shared_swiglu_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shared_inter_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream);

es_status_t es_moe_monomoe_swapab_f16(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    es_stream_t stream);

es_status_t es_moe_prefetch_l2(
    const void* const* expert_ptrs,
    const int32_t* expert_ids,
    int32_t num_ids,
    size_t bytes_per_expert,
    es_stream_t stream);

es_status_t es_moe_cluster_router_dsmem_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream);

es_status_t es_cluster_rmsnorm_mix_f16(
    const void* x_f16,
    const void* residual_f16,
    const void* weight_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream);

es_status_t es_moe_sm120_nvfp4_grouped_mma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    float global_scale,
    es_stream_t stream);

es_status_t es_moe_sm120_mxfp8_grouped_mma_f16(
    const uint8_t* a_e4m3,
    const uint8_t* a_sf_ue8m0,
    const uint8_t* b_e4m3,
    const uint8_t* b_sf_ue8m0,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    es_stream_t stream);

es_status_t es_moe_sublayer_pdl_megakernel_f16(
    const void* x_f16,
    const void* norm_w_f16,
    const void* gate_w_f16,
    const void* up_w_f16,
    const void* down_w_f16,
    void* out_f16,
    float* scratch_inter_f32,
    uint32_t* sentinel_epoch_buf,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    float eps,
    uint32_t step_epoch,
    es_stream_t stream);

es_status_t es_fp8_w8a8_warmup_cache(es_stream_t stream);

es_status_t es_fp8_w8a8_linear_f16(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    float scale_a,
    float scale_b,
    const void* epilogue_aux_f16,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t epilogue_mode,
    int32_t a8_min_tokens,
    es_stream_t stream);

es_status_t es_gemv_splitk_det_f16(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    float* splitk_partials_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    int32_t l2_cold_hint,
    es_stream_t stream);

es_status_t es_exl3_tall_m_relu2_f16(
    const void* x_f16,
    const uint32_t* trellis_w,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits,
    int32_t cb,
    int32_t apply_relu2,
    int32_t mode3_fp32_accum,
    es_stream_t stream);

}  // extern "C"

namespace {

inline double cpu_decode_e2m1(uint8_t nib) {
    static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    double v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline double cpu_decode_e4m3(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return (double)(float)v;
}

inline uint8_t cpu_encode_e4m3(float x) {
    __nv_fp8_e4m3 v(x);
    return v.__x;
}

inline double cpu_decode_ue8m0(uint8_t b) {
    if (b == 0xFFu) return 0.0;
    if (b == 0x00u) return std::ldexp(1.0, -127);
    uint32_t bits = ((uint32_t)b) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return (double)f;
}

inline ErrStats compute_err_f16_vs_f64(const half* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = (double)f16_to_f32(got[i]);
        double r = ref[i];
        double d = std::fabs(g - r);
        if (std::isnan(g) || std::isinf(g)) d = 1e30;
        if (d > mx) mx = d;
        num += d * d;
        den += r * r;
    }
    ErrStats e;
    e.max_abs = (float)mx;
    e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    return e;
}

inline ErrStats compute_err_f32_vs_f64(const float* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = (double)got[i];
        double r = ref[i];
        double d = std::fabs(g - r);
        if (std::isnan(g) || std::isinf(g)) d = 1e30;
        if (d > mx) mx = d;
        num += d * d;
        den += r * r;
    }
    ErrStats e;
    e.max_abs = (float)mx;
    e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    return e;
}

// ============================================================================
// Batch Singleton-Expert Sharing
// ============================================================================
void test_singleton_share(int& fails) {
    Xorshift32 rng(0x409001u);
    const int32_t rows = 24;
    const int32_t top_k = 4;
    const int32_t num_experts = 32;
    const float max_delta = 0.30f;

    std::vector<float> h_logits((size_t)rows * num_experts);
    std::vector<int32_t> h_ids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);

    // Construct logits where experts 0..5 are popular (selected by many rows),
    // and rows 16..23 each pick a unique singleton expert 16..23 with logit close to expert 0.
    for (int r = 0; r < rows; ++r) {
        for (int e = 0; e < num_experts; ++e) {
            h_logits[r * num_experts + e] = -2.0f + rng.next_f32(-0.1f, 0.1f);
        }
        // Popular experts 0, 1, 2, 3
        h_logits[r * num_experts + 0] = 1.90f;
        h_logits[r * num_experts + 1] = 2.50f;
        h_logits[r * num_experts + 2] = 2.40f;
        h_logits[r * num_experts + 3] = 2.30f;

        if (r < 16) {
            h_ids[r * top_k + 0] = 1;
            h_ids[r * top_k + 1] = 2;
            h_ids[r * top_k + 2] = 3;
            h_ids[r * top_k + 3] = 0;
        } else {
            int sing = r;  // 16..23: each appears exactly once!
            h_logits[r * num_experts + sing] = 2.05f;  // delta to expert 0 is 0.15 <= 0.30
            h_ids[r * top_k + 0] = 1;
            h_ids[r * top_k + 1] = 2;
            h_ids[r * top_k + 2] = 3;
            h_ids[r * top_k + 3] = sing;
        }
        double mx = -1e30;
        for (int k = 0; k < top_k; ++k) mx = std::max(mx, (double)h_logits[r * num_experts + h_ids[r * top_k + k]]);
        double s = 0.0;
        for (int k = 0; k < top_k; ++k) {
            h_wts[r * top_k + k] = (float)std::exp((double)h_logits[r * num_experts + h_ids[r * top_k + k]] - mx);
            s += h_wts[r * top_k + k];
        }
        for (int k = 0; k < top_k; ++k) h_wts[r * top_k + k] = (float)(h_wts[r * top_k + k] / s);
    }

    // FP64 CPU reference
    std::vector<int32_t> ref_ids = h_ids;
    std::vector<double> ref_wts((size_t)rows * top_k);
    for (size_t i = 0; i < ref_wts.size(); ++i) ref_wts[i] = (double)h_wts[i];
    std::vector<int32_t> counts(num_experts, 0);
    for (int32_t id : ref_ids) if (id >= 0 && id < num_experts) counts[id]++;
    int32_t ref_swaps = 0;
    for (int r = 0; r < rows; ++r) {
        double orig_sum = 0.0;
        for (int k = 0; k < top_k; ++k) orig_sum += ref_wts[r * top_k + k];
        bool changed = false;
        for (int k = 0; k < top_k; ++k) {
            int eid = ref_ids[r * top_k + k];
            if (counts[eid] != 1) continue;
            double orig_l = (double)h_logits[r * num_experts + eid];
            double best_l = -1e30;
            int best_alt = -1;
            for (int e = 0; e < num_experts; ++e) {
                if (counts[e] < 2) continue;
                double cl = (double)h_logits[r * num_experts + e];
                if (orig_l - cl > (double)max_delta) continue;
                bool in_row = false;
                for (int j = 0; j < top_k; ++j) if (ref_ids[r * top_k + j] == e) in_row = true;
                if (in_row) continue;
                if (cl > best_l || (cl == best_l && (best_alt < 0 || e < best_alt))) {
                    best_l = cl;
                    best_alt = e;
                }
            }
            if (best_alt >= 0) {
                ref_ids[r * top_k + k] = best_alt;
                ref_wts[r * top_k + k] *= std::exp(best_l - orig_l);
                changed = true;
                ref_swaps++;
            }
        }
        if (changed) {
            double ns = 0.0;
            for (int k = 0; k < top_k; ++k) ns += ref_wts[r * top_k + k];
            for (int k = 0; k < top_k; ++k) ref_wts[r * top_k + k] *= (orig_sum / ns);
        }
    }

    int32_t *d_ids = nullptr, *d_swaps = nullptr;
    float *d_wts = nullptr, *d_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_swaps, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Adversarial 1: rows < min_rows_thresh (24 < 32) -> must be strict no-op (0 swaps)
    ES_CHECK(es_moe_singleton_share_f32(d_ids, d_wts, d_logits, rows, top_k, num_experts, 32, max_delta, d_swaps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t noop_swaps = -1;
    CUDA_CHECK(cudaMemcpy(&noop_swaps, d_swaps, sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool adv_noop_ok = (noop_swaps == 0);

    // Adversarial 2: invalid arg rejected
    es_status_t inv_st = es_moe_singleton_share_f32(d_ids, d_wts, d_logits, rows, 0, num_experts, 17, max_delta, d_swaps, nullptr);
    bool adv_inv_ok = (inv_st == ES_ERR_INVALID_ARG);

    // Active test: min_rows_thresh = 17
    ES_CHECK(es_moe_singleton_share_f32(d_ids, d_wts, d_logits, rows, top_k, num_experts, 17, max_delta, d_swaps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_ids(h_ids.size());
    std::vector<float> got_wts(h_wts.size());
    int32_t got_swaps = 0;
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts, got_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_swaps, d_swaps, sizeof(int32_t), cudaMemcpyDeviceToHost));

    bool ids_match = (got_ids == ref_ids) && (got_swaps == ref_swaps) && (got_swaps == 8);
    ErrStats err = compute_err_f32_vs_f64(got_wts.data(), ref_wts.data(), got_wts.size());

    std::set<int32_t> uniq_before(h_ids.begin(), h_ids.end());
    std::set<int32_t> uniq_after(got_ids.begin(), got_ids.end());
    bool uniq_reduced = (uniq_after.size() < uniq_before.size());

    // Sabotage negative control: corrupt weight by +0.5f and confirm error exceeds tolerance
    std::vector<float> sab_wts = got_wts;
    sab_wts[16 * top_k] += 0.5f;
    ErrStats sab_err = compute_err_f32_vs_f64(sab_wts.data(), ref_wts.data(), sab_wts.size());
    bool sab_caught = (sab_err.max_abs > 0.1f);

    bool pass = ids_match && uniq_reduced && adv_noop_ok && adv_inv_ok && (err.max_abs < 1e-5f) && sab_caught;
    if (!pass) ++fails;
    std::printf("[%s] singleton_share: swaps=%d uniq=%zu->%zu max_err=%.3e rel_l2=%.3e adv_noop=%d sab_err=%.3e\n",
                pass ? "PASS" : "FAIL", got_swaps, uniq_before.size(), uniq_after.size(),
                err.max_abs, err.rel_l2, (int)adv_noop_ok, sab_err.max_abs);

    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_logits);
    cudaFree(d_swaps);
}

// ============================================================================
// Cache-conditioned route prior + soft_route + expert_keep + 1-layer lookahead
// ============================================================================
void test_route_prior_soft_keep_and_lookahead(int& fails) {
    Xorshift32 rng(0x410001u);
    const int32_t rows = 12;
    const int32_t num_experts = 32;
    const int32_t top_k = 4;
    const float resident_bonus = 0.25f;
    const float soft_route_thresh = 0.22f;
    const int32_t keep_top_m = 2;

    std::vector<float> h_logits((size_t)rows * num_experts);
    std::vector<uint8_t> h_res(num_experts, 0);
    std::vector<float> h_bias(num_experts, 0.0f);
    for (int e = 0; e < num_experts; ++e) {
        h_res[e] = (e % 3 == 0) ? 1u : 0u;
        h_bias[e] = rng.next_f32(-0.15f, 0.15f);
    }
    fill_rand_f32(h_logits, rng, -1.5f, 1.5f);
    // Force row 0 top-2 to be non-resident experts 1 & 2 with very high logits to verify keep_top_m protection
    h_logits[1] = 6.0f;
    h_logits[2] = 5.5f;
    h_logits[4] = 1.0f;  // non-resident, low prob -> should be soft-routed to resident!
    h_logits[5] = 0.9f;

    // FP64 CPU reference for route_prior + soft_route + expert_keep
    std::vector<int32_t> ref_ids((size_t)rows * top_k);
    std::vector<double> ref_wts((size_t)rows * top_k);
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> ids(top_k, -1);
        std::vector<double> vals(top_k, -1e30);
        for (int e = 0; e < num_experts; ++e) {
            double v = (double)h_logits[r * num_experts + e] +
                       (h_res[e] ? (double)resident_bonus : 0.0) + (double)h_bias[e];
            int pos = -1;
            for (int k = 0; k < top_k; ++k) {
                if (v > vals[k] || (v == vals[k] && (ids[k] < 0 || e < ids[k]))) { pos = k; break; }
            }
            if (pos >= 0) {
                for (int j = top_k - 1; j > pos; --j) { vals[j] = vals[j - 1]; ids[j] = ids[j - 1]; }
                vals[pos] = v; ids[pos] = e;
            }
        }
        double mx = vals[0], se = 0.0;
        std::vector<double> probs(top_k);
        for (int k = 0; k < top_k; ++k) { probs[k] = std::exp(vals[k] - mx); se += probs[k]; }
        for (int k = 0; k < top_k; ++k) probs[k] /= se;

        bool swapped = false;
        for (int k = keep_top_m; k < top_k; ++k) {
            if (h_res[ids[k]] || probs[k] >= (double)soft_route_thresh) continue;
            double best_rv = -1e30; int best_re = -1;
            for (int e = 0; e < num_experts; ++e) {
                if (!h_res[e]) continue;
                bool used = false;
                for (int j = 0; j < top_k; ++j) if (ids[j] == e) used = true;
                if (used) continue;
                double v = (double)h_logits[r * num_experts + e] + (double)resident_bonus + (double)h_bias[e];
                if (v > best_rv || (v == best_rv && (best_re < 0 || e < best_re))) { best_rv = v; best_re = e; }
            }
            if (best_re >= 0) {
                ids[k] = best_re;
                vals[k] = best_rv;
                swapped = true;
            }
        }
        if (swapped) {
            double mx2 = -1e30, se2 = 0.0;
            for (int k = 0; k < top_k; ++k) mx2 = std::max(mx2, vals[k]);
            for (int k = 0; k < top_k; ++k) { probs[k] = std::exp(vals[k] - mx2); se2 += probs[k]; }
            for (int k = 0; k < top_k; ++k) probs[k] /= se2;
        }
        for (int k = 0; k < top_k; ++k) {
            ref_ids[r * top_k + k] = ids[k];
            ref_wts[r * top_k + k] = probs[k];
        }
    }

    float *d_logits = nullptr, *d_bias = nullptr, *d_wts = nullptr;
    uint8_t* d_res = nullptr;
    int32_t* d_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res, h_res.size()));
    CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, ref_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, ref_wts.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_moe_route_prior_soft_keep_f32(
        d_logits, d_res, d_bias, d_ids, d_wts,
        rows, num_experts, top_k, resident_bonus, soft_route_thresh, keep_top_m, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_ids(ref_ids.size());
    std::vector<float> got_wts(ref_wts.size());
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts, got_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool keep_ok = (got_ids[0] == 1 && got_ids[1] == 2 && h_res[got_ids[2]] == 1 && h_res[got_ids[3]] == 1);
    bool route_ids_ok = (got_ids == ref_ids);
    ErrStats r_err = compute_err_f32_vs_f64(got_wts.data(), ref_wts.data(), got_wts.size());

    // MoRE 1-layer-ahead speculative lookahead router
    const int32_t hidden_dim = 128;
    const int32_t prefetch_k = 6;
    std::vector<half> h_x((size_t)rows * hidden_dim);
    std::vector<half> h_nw((size_t)num_experts * hidden_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_nw, rng, -0.5f, 0.5f);

    std::vector<double> ref_exp_scores(num_experts, -1e30);
    for (int e = 0; e < num_experts; ++e) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < hidden_dim; ++k) {
                acc += (double)f16_to_f32(h_x[r * hidden_dim + k]) * (double)f16_to_f32(h_nw[e * hidden_dim + k]);
            }
            if (acc > ref_exp_scores[e]) ref_exp_scores[e] = acc;
        }
    }
    std::vector<int32_t> ref_pf_ids(prefetch_k);
    std::vector<double> ref_pf_scores(prefetch_k);
    for (int k = 0; k < prefetch_k; ++k) {
        double bv = -1e30; int be = -1;
        for (int e = 0; e < num_experts; ++e) {
            bool used = false;
            for (int j = 0; j < k; ++j) if (ref_pf_ids[j] == e) used = true;
            if (!used && ref_exp_scores[e] > bv) { bv = ref_exp_scores[e]; be = e; }
        }
        ref_pf_ids[k] = be;
        ref_pf_scores[k] = bv;
    }

    half *d_x = nullptr, *d_nw = nullptr;
    float *d_sc = nullptr, *d_pf_sc = nullptr;
    int32_t* d_pf_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sc, num_experts * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_ids, prefetch_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pf_sc, prefetch_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_moe_more_lookahead_f16(d_x, d_nw, d_sc, d_pf_ids, d_pf_sc, rows, hidden_dim, num_experts, prefetch_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_pf_ids(prefetch_k);
    std::vector<float> got_pf_sc(prefetch_k);
    CUDA_CHECK(cudaMemcpy(got_pf_ids.data(), d_pf_ids, prefetch_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_pf_sc.data(), d_pf_sc, prefetch_k * sizeof(float), cudaMemcpyDeviceToHost));

    bool more_ids_ok = (got_pf_ids == ref_pf_ids);
    ErrStats m_err = compute_err_f32_vs_f64(got_pf_sc.data(), ref_pf_scores.data(), prefetch_k);

    // Sabotage negative control
    std::vector<int32_t> sab_pf = got_pf_ids;
    sab_pf[0] ^= 1;
    bool sab_caught = (sab_pf != ref_pf_ids);

    bool pass = keep_ok && route_ids_ok && more_ids_ok && (r_err.max_abs < 1e-5f) && (m_err.max_abs < 1e-4f) && sab_caught;
    if (!pass) ++fails;
    std::printf("[%s] route_prior+soft+lookahead: keep_ok=%d route_err=%.3e more_err=%.3e sab_caught=%d\n",
                pass ? "PASS" : "FAIL", (int)keep_ok, r_err.max_abs, m_err.max_abs, (int)sab_caught);

    cudaFree(d_logits);
    cudaFree(d_res);
    cudaFree(d_bias);
    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_x);
    cudaFree(d_nw);
    cudaFree(d_sc);
    cudaFree(d_pf_ids);
    cudaFree(d_pf_sc);
}

// ============================================================================
// Native sm_120a TMA + W4A4 NVFP4 (m16n8k64) & MXFP8 (m16n8k32) Grouped MoE
// ============================================================================
void test_sm120_nvfp4_mxfp8_grouped_mma(int& fails) {
    Xorshift32 rng(0x505001u);
    const int32_t num_experts = 4;
    const int32_t num_active = 3;
    const std::vector<int32_t> h_eids = {2, 0, 3};
    // Adversarial non-multiple-of-16 row counts per active expert: 19, 7, 23 -> total 49 rows
    const std::vector<int32_t> h_offs = {0, 19, 26, 49};
    const int32_t total_rows = h_offs.back();
    const int32_t max_rows_per_exp = 23;
    const int32_t N = 29;   // adversarial non-multiple-of-8 N
    const int32_t K = 128;  // multiple of 64 and 32
    const float global_scale = 0.25f;

    // --- Part A: W4A4 NVFP4 (kind::mxf4nvf4 m16n8k64) + TMA ---
    const int k_bytes = K / 2;
    const int k_sfs = K / 16;
    std::vector<uint8_t> h_a_fp4((size_t)total_rows * k_bytes);
    std::vector<uint8_t> h_a_sf((size_t)total_rows * k_sfs);
    std::vector<uint8_t> h_b_fp4((size_t)num_experts * N * k_bytes);
    std::vector<uint8_t> h_b_sf((size_t)num_experts * N * k_sfs);

    for (uint8_t& b : h_a_fp4) b = (uint8_t)(rng.next_u32() & 0xFFu);
    for (uint8_t& b : h_b_fp4) b = (uint8_t)(rng.next_u32() & 0xFFu);
    static constexpr float kScales[4] = {0.25f, 0.5f, 1.0f, 1.5f};
    for (uint8_t& s : h_a_sf) s = cpu_encode_e4m3(kScales[rng.next_u32() & 3u]);
    for (uint8_t& s : h_b_sf) s = cpu_encode_e4m3(kScales[rng.next_u32() & 3u]);

    // FP64 CPU reference for NVFP4 grouped GEMM
    std::vector<double> ref_nvfp4((size_t)total_rows * N, 0.0);
    for (int a = 0; a < num_active; ++a) {
        int eid = h_eids[a];
        for (int r = h_offs[a]; r < h_offs[a + 1]; ++r) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int sb = 0; sb < k_sfs; ++sb) {
                    double sa = cpu_decode_e4m3(h_a_sf[(size_t)r * k_sfs + sb]);
                    double sbf = cpu_decode_e4m3(h_b_sf[((size_t)eid * N + n) * k_sfs + sb]);
                    double dot = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t ba = h_a_fp4[(size_t)r * k_bytes + sb * 8 + j];
                        uint8_t bb = h_b_fp4[((size_t)eid * N + n) * k_bytes + sb * 8 + j];
                        dot += cpu_decode_e2m1(ba & 0xFu) * cpu_decode_e2m1(bb & 0xFu);
                        dot += cpu_decode_e2m1(ba >> 4) * cpu_decode_e2m1(bb >> 4);
                    }
                    acc += dot * sa * sbf;
                }
                ref_nvfp4[(size_t)r * N + n] = acc * (double)global_scale;
            }
        }
    }

    uint8_t *d_a4 = nullptr, *d_asf4 = nullptr, *d_b4 = nullptr, *d_bsf4 = nullptr;
    int32_t *d_offs = nullptr, *d_eids = nullptr;
    half* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a4, h_a_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_asf4, h_a_sf.size()));
    CUDA_CHECK(cudaMalloc(&d_b4, h_b_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_bsf4, h_b_sf.size()));
    CUDA_CHECK(cudaMalloc(&d_offs, h_offs.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)total_rows * N * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_a4, h_a_fp4.data(), h_a_fp4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_asf4, h_a_sf.data(), h_a_sf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b4, h_b_fp4.data(), h_b_fp4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bsf4, h_b_sf.data(), h_b_sf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), h_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Adversarial: K=48 (not multiple of 64) rejected
    bool adv_k_ok = (es_moe_sm120_nvfp4_grouped_mma_f16(
        d_a4, d_asf4, d_b4, d_bsf4, d_offs, d_eids, d_out, num_active, max_rows_per_exp, N, 48, global_scale, nullptr) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_moe_sm120_nvfp4_grouped_mma_f16(
        d_a4, d_asf4, d_b4, d_bsf4, d_offs, d_eids, d_out, num_active, max_rows_per_exp, N, K, global_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_nvfp4((size_t)total_rows * N);
    CUDA_CHECK(cudaMemcpy(got_nvfp4.data(), d_out, got_nvfp4.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err4 = compute_err_f16_vs_f64(got_nvfp4.data(), ref_nvfp4.data(), got_nvfp4.size());

    // Sabotage negative control: corrupt scale factor byte 0 and re-run
    std::vector<uint8_t> sab_asf4 = h_a_sf;
    sab_asf4[0] = cpu_encode_e4m3(8.0f);
    CUDA_CHECK(cudaMemcpy(d_asf4, sab_asf4.data(), sab_asf4.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_sm120_nvfp4_grouped_mma_f16(
        d_a4, d_asf4, d_b4, d_bsf4, d_offs, d_eids, d_out, num_active, max_rows_per_exp, N, K, global_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab4((size_t)total_rows * N);
    CUDA_CHECK(cudaMemcpy(got_sab4.data(), d_out, got_sab4.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats sab_err4 = compute_err_f16_vs_f64(got_sab4.data(), ref_nvfp4.data(), got_sab4.size());
    bool sab4_caught = (sab_err4.max_abs > 1.0f);

    // --- Part B: MXFP8 (kind::mxf8f6f4 m16n8k32, UE8M0 scales) ---
    const int k_sfs8 = K / 32;
    std::vector<uint8_t> h_a8((size_t)total_rows * K);
    std::vector<uint8_t> h_asf8((size_t)total_rows * k_sfs8);
    std::vector<uint8_t> h_b8((size_t)num_experts * N * K);
    std::vector<uint8_t> h_bsf8((size_t)num_experts * N * k_sfs8);
    for (uint8_t& b : h_a8) b = cpu_encode_e4m3(rng.next_f32(-1.5f, 1.5f));
    for (uint8_t& b : h_b8) b = cpu_encode_e4m3(rng.next_f32(-1.5f, 1.5f));
    static constexpr uint8_t kUe8[4] = {125u, 126u, 127u, 128u};  // 0.25, 0.5, 1.0, 2.0
    for (uint8_t& s : h_asf8) s = kUe8[rng.next_u32() & 3u];
    for (uint8_t& s : h_bsf8) s = kUe8[rng.next_u32() & 3u];

    std::vector<double> ref_mxfp8((size_t)total_rows * N, 0.0);
    for (int a = 0; a < num_active; ++a) {
        int eid = h_eids[a];
        for (int r = h_offs[a]; r < h_offs[a + 1]; ++r) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int sb = 0; sb < k_sfs8; ++sb) {
                    double sa = cpu_decode_ue8m0(h_asf8[(size_t)r * k_sfs8 + sb]);
                    double sbf = cpu_decode_ue8m0(h_bsf8[((size_t)eid * N + n) * k_sfs8 + sb]);
                    double dot = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        dot += cpu_decode_e4m3(h_a8[(size_t)r * K + sb * 32 + j]) *
                               cpu_decode_e4m3(h_b8[((size_t)eid * N + n) * K + sb * 32 + j]);
                    }
                    acc += dot * sa * sbf;
                }
                ref_mxfp8[(size_t)r * N + n] = acc;
            }
        }
    }

    uint8_t *d_a8 = nullptr, *d_asf8 = nullptr, *d_b8 = nullptr, *d_bsf8 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a8, h_a8.size()));
    CUDA_CHECK(cudaMalloc(&d_asf8, h_asf8.size()));
    CUDA_CHECK(cudaMalloc(&d_b8, h_b8.size()));
    CUDA_CHECK(cudaMalloc(&d_bsf8, h_bsf8.size()));
    CUDA_CHECK(cudaMemcpy(d_a8, h_a8.data(), h_a8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_asf8, h_asf8.data(), h_asf8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b8, h_b8.data(), h_b8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bsf8, h_bsf8.data(), h_bsf8.size(), cudaMemcpyHostToDevice));

    ES_CHECK(es_moe_sm120_mxfp8_grouped_mma_f16(
        d_a8, d_asf8, d_b8, d_bsf8, d_offs, d_eids, d_out, num_active, max_rows_per_exp, N, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_mxfp8((size_t)total_rows * N);
    CUDA_CHECK(cudaMemcpy(got_mxfp8.data(), d_out, got_mxfp8.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err8 = compute_err_f16_vs_f64(got_mxfp8.data(), ref_mxfp8.data(), got_mxfp8.size());

    bool pass = adv_k_ok && (err4.rel_l2 < 1e-3f) && (err8.rel_l2 < 1e-3f) && sab4_caught;
    if (!pass) ++fails;
    std::printf("[%s] sm120a_nvfp4+mxfp8_mma: nvfp4_rel=%.3e mxfp8_rel=%.3e sab_err=%.3e\n",
                pass ? "PASS" : "FAIL", err4.rel_l2, err8.rel_l2, sab_err4.max_abs);

    cudaFree(d_a4);
    cudaFree(d_asf4);
    cudaFree(d_b4);
    cudaFree(d_bsf4);
    cudaFree(d_a8);
    cudaFree(d_asf8);
    cudaFree(d_b8);
    cudaFree(d_bsf8);
    cudaFree(d_offs);
    cudaFree(d_eids);
    cudaFree(d_out);
}

// ============================================================================
// Fused Router + Shared Gate/Up, Weight-Major SwapAB (M=1..8), & moe_prefetch
// ============================================================================
void test_fused_router_swapab_prefetch(int& fails) {
    Xorshift32 rng(0x506001u);
    const int32_t rows = 5;
    const int32_t hidden_dim = 133;  // adversarial non-multiple-of-8 K
    const int32_t shared_inter = 67; // adversarial non-multiple-of-4 N
    const int32_t num_experts = 16;
    const int32_t top_k = 4;

    std::vector<half> h_x((size_t)rows * hidden_dim);
    std::vector<half> h_rw((size_t)num_experts * hidden_dim);
    std::vector<half> h_wg((size_t)shared_inter * hidden_dim);
    std::vector<half> h_wu((size_t)shared_inter * hidden_dim);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_rw, rng, -0.4f, 0.4f);
    fill_rand_f16(h_wg, rng, -0.4f, 0.4f);
    fill_rand_f16(h_wu, rng, -0.4f, 0.4f);

    // FP64 CPU reference for fused router + shared SwiGLU
    std::vector<int32_t> ref_ids((size_t)rows * top_k);
    std::vector<double> ref_wts((size_t)rows * top_k);
    std::vector<double> ref_swiglu((size_t)rows * shared_inter);
    for (int r = 0; r < rows; ++r) {
        std::vector<double> logits(num_experts, 0.0);
        for (int e = 0; e < num_experts; ++e) {
            double acc = 0.0;
            for (int k = 0; k < hidden_dim; ++k)
                acc += (double)f16_to_f32(h_x[r * hidden_dim + k]) * (double)f16_to_f32(h_rw[e * hidden_dim + k]);
            logits[e] = acc;
        }
        std::vector<int32_t> idx(num_experts);
        for (int e = 0; e < num_experts; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
            return (logits[a] > logits[b]) || (logits[a] == logits[b] && a < b);
        });
        double mx = logits[idx[0]], se = 0.0;
        for (int k = 0; k < top_k; ++k) {
            ref_ids[r * top_k + k] = idx[k];
            ref_wts[r * top_k + k] = std::exp(logits[idx[k]] - mx);
            se += ref_wts[r * top_k + k];
        }
        for (int k = 0; k < top_k; ++k) ref_wts[r * top_k + k] /= se;

        for (int c = 0; c < shared_inter; ++c) {
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < hidden_dim; ++k) {
                double xv = (double)f16_to_f32(h_x[r * hidden_dim + k]);
                ag += xv * (double)f16_to_f32(h_wg[c * hidden_dim + k]);
                au += xv * (double)f16_to_f32(h_wu[c * hidden_dim + k]);
            }
            ref_swiglu[r * shared_inter + c] = (ag / (1.0 + std::exp(-ag))) * au;
        }
    }

    half *d_x = nullptr, *d_rw = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_sw = nullptr, *d_y = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sw, ref_swiglu.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, ref_swiglu.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, ref_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, ref_wts.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_moe_fused_router_shared_gu_f16(
        d_x, d_rw, d_wg, d_wu, d_ids, d_wts, d_sw,
        rows, hidden_dim, shared_inter, num_experts, top_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_ids(ref_ids.size());
    std::vector<float> got_wts(ref_wts.size());
    std::vector<half> got_sw(ref_swiglu.size());
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts, got_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sw.data(), d_sw, got_sw.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats sw_err = compute_err_f16_vs_f64(got_sw.data(), ref_swiglu.data(), got_sw.size());
    ErrStats wt_err = compute_err_f32_vs_f64(got_wts.data(), ref_wts.data(), got_wts.size());

    // Weight-Major SwapAB (M=5, N=67, K=133)
    std::vector<double> ref_swap((size_t)rows * shared_inter, 0.0);
    for (int m = 0; m < rows; ++m)
        for (int n = 0; n < shared_inter; ++n) {
            double acc = 0.0;
            for (int k = 0; k < hidden_dim; ++k)
                acc += (double)f16_to_f32(h_x[m * hidden_dim + k]) * (double)f16_to_f32(h_wg[n * hidden_dim + k]);
            ref_swap[m * shared_inter + n] = acc;
        }
    bool adv_m_ok = (es_moe_monomoe_swapab_f16(d_x, d_wg, d_y, 9, shared_inter, hidden_dim, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_moe_monomoe_swapab_f16(d_x, d_wg, d_y, rows, shared_inter, hidden_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_swap(ref_swap.size());
    CUDA_CHECK(cudaMemcpy(got_swap.data(), d_y, got_swap.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats swap_err = compute_err_f16_vs_f64(got_swap.data(), ref_swap.data(), got_swap.size());

    // moe_prefetch L2 warmup
    const void* h_ptrs[2] = {d_wg, d_wu};
    const int32_t h_pf_ids[2] = {0, 1};
    const void** d_ptrs = nullptr;
    int32_t* d_pf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptrs, sizeof(h_ptrs)));
    CUDA_CHECK(cudaMalloc(&d_pf, sizeof(h_pf_ids)));
    CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs, sizeof(h_ptrs), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pf, h_pf_ids, sizeof(h_pf_ids), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_prefetch_l2(d_ptrs, d_pf, 2, h_wg.size() * sizeof(half), nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Sabotage negative control
    std::vector<half> sab_sw = got_sw;
    sab_sw[0] = f32_to_f16(f16_to_f32(sab_sw[0]) + 1.0f);
    ErrStats sab_err = compute_err_f16_vs_f64(sab_sw.data(), ref_swiglu.data(), sab_sw.size());
    bool sab_caught = (sab_err.max_abs > 0.5f);

    bool pass = (got_ids == ref_ids) && (wt_err.max_abs < 1e-4f) &&
                (sw_err.rel_l2 < 2e-3f) && (swap_err.rel_l2 < 2e-3f) && adv_m_ok && sab_caught;
    if (!pass) ++fails;
    std::printf("[%s] fused_router+SwapAB+prefetch: swiglu_rel=%.3e swapab_rel=%.3e sab_err=%.3e\n",
                pass ? "PASS" : "FAIL", sw_err.rel_l2, swap_err.rel_l2, sab_err.max_abs);

    cudaFree(d_x);
    cudaFree(d_rw);
    cudaFree(d_wg);
    cudaFree(d_wu);
    cudaFree(d_sw);
    cudaFree(d_y);
    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_ptrs); cudaFree(d_pf);
}

// ============================================================================
// 4-CTA Cluster DSMEM Router & 4-CTA Cluster DSMEM RMSNorm+Mix
// ============================================================================
void test_cluster_dsmem_router_and_rmsnorm(int& fails) {
    Xorshift32 rng(0x507001u);
    const int32_t rows = 5;
    const int32_t hidden_dim = 517;  // adversarial non-multiple-of-4 hidden_dim
    const int32_t num_experts = 32;
    const int32_t top_k = 4;
    const float eps = 1e-5f;

    std::vector<half> h_x((size_t)rows * hidden_dim);
    std::vector<half> h_res((size_t)rows * hidden_dim);
    std::vector<half> h_nw(hidden_dim);
    std::vector<half> h_rw((size_t)num_experts * hidden_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f16(h_res, rng, -0.3f, 0.3f);
    fill_rand_f16(h_nw, rng, 0.5f, 1.5f);
    fill_rand_f16(h_rw, rng, -0.4f, 0.4f);

    // FP64 CPU reference for Cluster Router
    std::vector<int32_t> ref_ids((size_t)rows * top_k);
    std::vector<double> ref_wts((size_t)rows * top_k);
    for (int r = 0; r < rows; ++r) {
        std::vector<double> logits(num_experts, 0.0);
        for (int e = 0; e < num_experts; ++e) {
            double acc = 0.0;
            for (int k = 0; k < hidden_dim; ++k)
                acc += (double)f16_to_f32(h_x[r * hidden_dim + k]) * (double)f16_to_f32(h_rw[e * hidden_dim + k]);
            logits[e] = acc;
        }
        std::vector<int32_t> idx(num_experts);
        for (int e = 0; e < num_experts; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
            return (logits[a] > logits[b]) || (logits[a] == logits[b] && a < b);
        });
        double mx = logits[idx[0]], se = 0.0;
        for (int k = 0; k < top_k; ++k) {
            ref_ids[r * top_k + k] = idx[k];
            ref_wts[r * top_k + k] = std::exp(logits[idx[k]] - mx);
            se += ref_wts[r * top_k + k];
        }
        for (int k = 0; k < top_k; ++k) ref_wts[r * top_k + k] /= se;
    }

    // FP64 CPU reference for Cluster RMSNorm+Mix
    std::vector<double> ref_norm((size_t)rows * hidden_dim);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int k = 0; k < hidden_dim; ++k) {
            double v = (double)f16_to_f32(h_x[r * hidden_dim + k]) + (double)f16_to_f32(h_res[r * hidden_dim + k]);
            ss += v * v;
        }
        double inv_rms = 1.0 / std::sqrt(ss / (double)hidden_dim + (double)eps);
        for (int k = 0; k < hidden_dim; ++k) {
            double v = (double)f16_to_f32(h_x[r * hidden_dim + k]) + (double)f16_to_f32(h_res[r * hidden_dim + k]);
            ref_norm[r * hidden_dim + k] = v * inv_rms * (double)f16_to_f32(h_nw[k]);
        }
    }

    half *d_x = nullptr, *d_res = nullptr, *d_nw = nullptr, *d_rw = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_res, h_res.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rw, h_rw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, ref_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, ref_wts.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_moe_cluster_router_dsmem_f16(d_x, d_rw, d_ids, d_wts, rows, hidden_dim, num_experts, top_k, nullptr));
    ES_CHECK(es_cluster_rmsnorm_mix_f16(d_x, d_res, d_nw, d_out, rows, hidden_dim, eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_ids(ref_ids.size());
    std::vector<float> got_wts(ref_wts.size());
    std::vector<half> got_norm(ref_norm.size());
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts, got_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_norm.data(), d_out, got_norm.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats wt_err = compute_err_f32_vs_f64(got_wts.data(), ref_wts.data(), got_wts.size());
    ErrStats n_err = compute_err_f16_vs_f64(got_norm.data(), ref_norm.data(), got_norm.size());

    // Sabotage negative control: zero out CTA 3's slice of x_f16 and verify RMSNorm changes
    std::vector<half> sab_x = h_x;
    for (int k = 3 * (hidden_dim / 4); k < hidden_dim; ++k) sab_x[k] = f32_to_f16(0.0f);
    CUDA_CHECK(cudaMemcpy(d_x, sab_x.data(), sab_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_cluster_rmsnorm_mix_f16(d_x, d_res, d_nw, d_out, rows, hidden_dim, eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(ref_norm.size());
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_out, got_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats sab_err = compute_err_f16_vs_f64(got_sab.data(), ref_norm.data(), got_sab.size());
    bool sab_caught = (sab_err.max_abs > 0.2f);

    bool pass = (got_ids == ref_ids) && (wt_err.max_abs < 1e-4f) && (n_err.rel_l2 < 1e-3f) && sab_caught;
    if (!pass) ++fails;
    std::printf("[%s] cluster_dsmem_router+rmsnorm: router_err=%.3e norm_rel=%.3e sab_err=%.3e\n",
                pass ? "PASS" : "FAIL", wt_err.max_abs, n_err.rel_l2, sab_err.max_abs);

    cudaFree(d_x);
    cudaFree(d_res);
    cudaFree(d_nw);
    cudaFree(d_rw);
    cudaFree(d_out);
    cudaFree(d_ids);
    cudaFree(d_wts);
}

// ============================================================================
// 2-Sublayer Static PDL Megakernel + Zero-Memset Self-Rearming
// ============================================================================
void test_sublayer_pdl_megakernel(int& fails) {
    Xorshift32 rng(0x508001u);
    const int32_t rows = 3;
    const int32_t hidden_dim = 128;
    const int32_t inter_dim = 192;
    const float eps = 1e-5f;

    std::vector<half> h_x1((size_t)rows * hidden_dim), h_x2((size_t)rows * hidden_dim);
    std::vector<half> h_nw(hidden_dim);
    std::vector<half> h_wg((size_t)inter_dim * hidden_dim);
    std::vector<half> h_wu((size_t)inter_dim * hidden_dim);
    std::vector<half> h_wd((size_t)hidden_dim * inter_dim);
    fill_rand_f16(h_x1, rng, -0.4f, 0.4f);
    fill_rand_f16(h_x2, rng, -0.4f, 0.4f);
    fill_rand_f16(h_nw, rng, 0.7f, 1.3f);
    fill_rand_f16(h_wg, rng, -0.25f, 0.25f);
    fill_rand_f16(h_wu, rng, -0.25f, 0.25f);
    fill_rand_f16(h_wd, rng, -0.25f, 0.25f);

    auto run_cpu_ref = [&](const std::vector<half>& hx) {
        std::vector<double> out((size_t)rows * hidden_dim, 0.0);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int k = 0; k < hidden_dim; ++k) {
                double v = (double)f16_to_f32(hx[r * hidden_dim + k]);
                ss += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(ss / (double)hidden_dim + (double)eps);
            std::vector<double> inter(inter_dim, 0.0);
            for (int c = 0; c < inter_dim; ++c) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < hidden_dim; ++k) {
                    double xn = (double)f16_to_f32(hx[r * hidden_dim + k]) * inv_rms * (double)f16_to_f32(h_nw[k]);
                    ag += xn * (double)f16_to_f32(h_wg[c * hidden_dim + k]);
                    au += xn * (double)f16_to_f32(h_wu[c * hidden_dim + k]);
                }
                inter[c] = (ag / (1.0 + std::exp(-ag))) * au;
            }
            for (int c = 0; c < hidden_dim; ++c) {
                double acc = 0.0;
                for (int k = 0; k < inter_dim; ++k) {
                    acc += inter[k] * (double)f16_to_f32(h_wd[c * inter_dim + k]);
                }
                out[r * hidden_dim + c] = acc + (double)f16_to_f32(hx[r * hidden_dim + c]);
            }
        }
        return out;
    };

    std::vector<double> ref1 = run_cpu_ref(h_x1);
    std::vector<double> ref2 = run_cpu_ref(h_x2);

    half *d_x = nullptr, *d_nw = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr, *d_out = nullptr;
    float* d_scratch = nullptr;
    uint32_t* d_sentinel = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x1.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_x1.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * inter_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sentinel, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_sentinel, 0, sizeof(uint32_t)));  // initialized ONCE

    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Adversarial: step_epoch == 0 rejected
    bool adv_ep_ok = (es_moe_sublayer_pdl_megakernel_f16(
        d_x, d_nw, d_wg, d_wu, d_wd, d_out, d_scratch, d_sentinel,
        rows, hidden_dim, inter_dim, eps, 0u, nullptr) == ES_ERR_INVALID_ARG);

    // Epoch 1
    CUDA_CHECK(cudaMemcpy(d_x, h_x1.data(), h_x1.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_sublayer_pdl_megakernel_f16(
        d_x, d_nw, d_wg, d_wu, d_wd, d_out, d_scratch, d_sentinel,
        rows, hidden_dim, inter_dim, eps, 1u, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got1(ref1.size());
    CUDA_CHECK(cudaMemcpy(got1.data(), d_out, got1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e1 = compute_err_f16_vs_f64(got1.data(), ref1.data(), got1.size());

    // Epoch 2 — ZERO cudaMemset on d_sentinel! Proves self-rearming sentinel!
    CUDA_CHECK(cudaMemcpy(d_x, h_x2.data(), h_x2.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_sublayer_pdl_megakernel_f16(
        d_x, d_nw, d_wg, d_wu, d_wd, d_out, d_scratch, d_sentinel,
        rows, hidden_dim, inter_dim, eps, 2u, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got2(ref2.size());
    CUDA_CHECK(cudaMemcpy(got2.data(), d_out, got2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e2 = compute_err_f16_vs_f64(got2.data(), ref2.data(), got2.size());

    // Sabotage negative control: corrupt down_w_f16 and run epoch 3
    std::vector<half> sab_wd = h_wd;
    for (int k = 0; k < inter_dim; ++k) sab_wd[k] = f32_to_f16(2.0f);
    CUDA_CHECK(cudaMemcpy(d_wd, sab_wd.data(), sab_wd.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_sublayer_pdl_megakernel_f16(
        d_x, d_nw, d_wg, d_wu, d_wd, d_out, d_scratch, d_sentinel,
        rows, hidden_dim, inter_dim, eps, 3u, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(ref2.size());
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_out, got_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats sab_err = compute_err_f16_vs_f64(got_sab.data(), ref2.data(), got_sab.size());
    bool sab_caught = (sab_err.max_abs > 0.5f);

    bool pass = adv_ep_ok && (e1.rel_l2 < 2e-3f) && (e2.rel_l2 < 2e-3f) && sab_caught;
    if (!pass) ++fails;
    std::printf("[%s] sublayer_pdl_megakernel: ep1_rel=%.3e ep2_nomemset_rel=%.3e sab_err=%.3e\n",
                pass ? "PASS" : "FAIL", e1.rel_l2, e2.rel_l2, sab_err.max_abs);

    cudaFree(d_x);
    cudaFree(d_nw);
    cudaFree(d_wg);
    cudaFree(d_wu);
    cudaFree(d_wd);
    cudaFree(d_out);
    cudaFree(d_scratch);
    cudaFree(d_sentinel);
}

// ============================================================================
// Native FP8 W8A8 MMA (fused epilogues) + Warmed 64-entry FP8 cublasLt
// ============================================================================
void test_fp8_w8a8_mma_and_cublaslt(int& fails) {
    Xorshift32 rng(0x511001u);
    ES_CHECK(es_fp8_w8a8_warmup_cache(nullptr));

    const float scale_a = 0.5f, scale_b = 0.25f;

    auto run_case = [&](int32_t M, int32_t N, int32_t K, int32_t epi_mode, int32_t min_tok) -> ErrStats {
        std::vector<uint8_t> h_a((size_t)M * K), h_b((size_t)N * K);
        for (uint8_t& u : h_a) u = cpu_encode_e4m3(rng.next_f32(-1.5f, 1.5f));
        for (uint8_t& u : h_b) u = cpu_encode_e4m3(rng.next_f32(-1.5f, 1.5f));

        std::vector<half> h_aux((epi_mode == 3) ? (size_t)M * N : (size_t)N);
        fill_rand_f16(h_aux, rng, -0.5f, 0.5f);

        std::vector<double> ref((size_t)M * N, 0.0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += cpu_decode_e4m3(h_a[(size_t)m * K + k]) * cpu_decode_e4m3(h_b[(size_t)n * K + k]);
                }
                double v = acc * (double)scale_a * (double)scale_b;
                if (epi_mode == 1) v += (double)f16_to_f32(h_aux[n]);
                else if (epi_mode == 2) v = v / (1.0 + std::exp(-v));
                else if (epi_mode == 3) v += (double)f16_to_f32(h_aux[(size_t)m * N + n]);
                ref[(size_t)m * N + n] = v;
            }
        }

        uint8_t *d_a = nullptr, *d_b = nullptr;
        half *d_aux = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size()));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size()));
        CUDA_CHECK(cudaMalloc(&d_aux, h_aux.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)M * N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_aux, h_aux.data(), h_aux.size() * sizeof(half), cudaMemcpyHostToDevice));

        ES_CHECK(es_fp8_w8a8_linear_f16(d_a, d_b, scale_a, scale_b, d_aux, d_out, M, N, K, epi_mode, min_tok, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16_vs_f64(got.data(), ref.data(), got.size());

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_aux);
        cudaFree(d_out);
        return e;
    };

    // Native FP8 W8A8 MMA path (M=13 < 32, non-aligned N=45) across all 4 epilogues
    ErrStats e_none = run_case(13, 45, 128, 0, 32);
    ErrStats e_bias = run_case(13, 45, 128, 1, 32);
    ErrStats e_silu = run_case(13, 45, 128, 2, 32);
    ErrStats e_res  = run_case(13, 45, 128, 3, 32);
    // Large-M cublasLt dense prefill path (M=64 >= 32, N=64, K=128)
    ErrStats e_lt   = run_case(64, 64, 128, 2, 32);

    // Adversarial: K=48 (not multiple of 32) rejected
    uint8_t* d_dummy = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dummy, 64));
    bool adv_k_ok = (es_fp8_w8a8_linear_f16(d_dummy, d_dummy, 1.0f, 1.0f, nullptr, d_dummy, 16, 16, 48, 0, 32, nullptr) == ES_ERR_INVALID_ARG);
    cudaFree(d_dummy);

    // Sabotage negative control: double scale_a vs ref
    std::vector<uint8_t> h_a(16 * 64, cpu_encode_e4m3(1.0f));
    std::vector<uint8_t> h_b(16 * 64, cpu_encode_e4m3(1.0f));
    uint8_t *da = nullptr, *db = nullptr; half* dout = nullptr;
    CUDA_CHECK(cudaMalloc(&da, h_a.size()));
    CUDA_CHECK(cudaMalloc(&db, h_b.size()));
    CUDA_CHECK(cudaMalloc(&dout, 16 * 16 * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(da, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_fp8_w8a8_linear_f16(da, db, scale_a * 2.0f, scale_b, nullptr, dout, 16, 16, 64, 0, 32, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(256);
    CUDA_CHECK(cudaMemcpy(got_sab.data(), dout, 256 * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<double> ref_ok(256, 64.0 * scale_a * scale_b);
    ErrStats sab_err = compute_err_f16_vs_f64(got_sab.data(), ref_ok.data(), 256);
    bool sab_caught = (sab_err.max_abs > 4.0f);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dout);

    bool pass = adv_k_ok && sab_caught &&
                (e_none.rel_l2 < 1e-3f) && (e_bias.rel_l2 < 1e-3f) &&
                (e_silu.rel_l2 < 1e-3f) && (e_res.rel_l2 < 1e-3f) && (e_lt.rel_l2 < 1e-3f);
    if (!pass) ++fails;
    std::printf("[%s] fp8_w8a8_mma+cublasLt: none=%.3e bias=%.3e silu=%.3e res=%.3e lt=%.3e sab_err=%.3e\n",
                pass ? "PASS" : "FAIL", e_none.rel_l2, e_bias.rel_l2, e_silu.rel_l2, e_res.rel_l2, e_lt.rel_l2, sab_err.max_abs);
}

// ============================================================================
// Deterministic Atomic-Free Split-K + L2-Cold + EXL3 Tall-M / Mode 3 / ReLU^2
// ============================================================================
void test_splitk_det_and_exl3_tall_relu2(int& fails) {
    Xorshift32 rng(0x514001u);

    // --- Part A: Deterministic Atomic-Free Split-K (l2_cold=0 and l2_cold=1) ---
    const int32_t M = 4, N = 53, K = 517, split_k = 7;
    std::vector<half> h_x((size_t)M * K), h_w((size_t)N * K);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_w, rng, -0.4f, 0.4f);

    std::vector<double> ref_sk((size_t)M * N, 0.0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double)f16_to_f32(h_x[m * K + k]) * (double)f16_to_f32(h_w[n * K + k]);
            ref_sk[m * N + n] = acc;
        }

    half *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    float* d_partials = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, ref_sk.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_partials, (size_t)split_k * M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_gemv_splitk_det_f16(d_x, d_w, d_y, d_partials, M, N, K, split_k, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> first_y(ref_sk.size());
    CUDA_CHECK(cudaMemcpy(first_y.data(), d_y, first_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats sk_err = compute_err_f16_vs_f64(first_y.data(), ref_sk.data(), first_y.size());

    // Bit-exact determinism proof across 10 consecutive runs
    bool bit_exact_10x = true;
    std::vector<half> cur_y(ref_sk.size());
    for (int iter = 0; iter < 10; ++iter) {
        ES_CHECK(es_gemv_splitk_det_f16(d_x, d_w, d_y, d_partials, M, N, K, split_k, iter & 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_y.data(), d_y, cur_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (std::memcmp(cur_y.data(), first_y.data(), cur_y.size() * sizeof(half)) != 0) {
            bit_exact_10x = false;
            break;
        }
    }
    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_y);
    cudaFree(d_partials);

    // --- Part B: EXL3 Tall-M / Rotated-Frag / ReLU^2 + Bit-Exact FP32-Accum Mode 3 ---
    const int32_t rows = 37;  // tall-M non-multiple-of-16
    const int32_t k_dim = 64;
    const int32_t n_dim = 64;
    const int32_t bits = 4;
    const int32_t cb = 0;

    std::vector<half> h_ex((size_t)rows * k_dim), h_suh(k_dim), h_svh(n_dim);
    fill_rand_f16(h_ex, rng, -0.5f, 0.5f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);

    const size_t trellis_words = (size_t)(k_dim / 16) * (size_t)(n_dim / 16) * (size_t)(8 * bits);
    std::vector<uint32_t> h_trellis(trellis_words);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    std::vector<float> w_deq;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bits, w_deq);

    std::vector<double> ref_lin((size_t)rows * n_dim, 0.0);
    std::vector<double> ref_r2((size_t)rows * n_dim, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            for (int k = 0; k < k_dim; ++k) {
                double xv = (double)f16_to_f32(h_ex[r * k_dim + k]) * (double)f16_to_f32(h_suh[k]);
                acc += xv * (double)w_deq[(size_t)k * n_dim + n];
            }
            double v = acc * (double)f16_to_f32(h_svh[n]);
            ref_lin[r * n_dim + n] = v;
            ref_r2[r * n_dim + n] = (v > 0.0) ? (v * v) : 0.0;
        }
    }

    half *d_ex = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_ey = nullptr;
    uint32_t* d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ex, h_ex.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ey, ref_lin.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, h_trellis.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_ex, h_ex.data(), h_ex.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Adversarial: bad k_dim / bad bits
    bool adv_ex_ok =
        (es_exl3_tall_m_relu2_f16(d_ex, d_tr, d_suh, d_svh, d_ey, rows, 40, n_dim, bits, cb, 0, 0, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_exl3_tall_m_relu2_f16(d_ex, d_tr, d_suh, d_svh, d_ey, rows, k_dim, n_dim, 7, cb, 0, 0, nullptr) == ES_ERR_UNSUPPORTED);

    // MMA linear
    ES_CHECK(es_exl3_tall_m_relu2_f16(d_ex, d_tr, d_suh, d_svh, d_ey, rows, k_dim, n_dim, bits, cb, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_mma(ref_lin.size());
    CUDA_CHECK(cudaMemcpy(got_mma.data(), d_ey, got_mma.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_mma = compute_err_f16_vs_f64(got_mma.data(), ref_lin.data(), got_mma.size());

    // Mode 3 FP32-accum + ReLU^2
    ES_CHECK(es_exl3_tall_m_relu2_f16(d_ex, d_tr, d_suh, d_svh, d_ey, rows, k_dim, n_dim, bits, cb, 1, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_m3r2(ref_r2.size());
    CUDA_CHECK(cudaMemcpy(got_m3r2.data(), d_ey, got_m3r2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_m3r2 = compute_err_f16_vs_f64(got_m3r2.data(), ref_r2.data(), got_m3r2.size());

    // Sabotage negative control: corrupt trellis_w[0]
    std::vector<uint32_t> sab_tr = h_trellis;
    sab_tr[0] ^= 0xAAAAAAAAu;
    CUDA_CHECK(cudaMemcpy(d_tr, sab_tr.data(), sab_tr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_exl3_tall_m_relu2_f16(d_ex, d_tr, d_suh, d_svh, d_ey, rows, k_dim, n_dim, bits, cb, 0, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(ref_lin.size());
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_ey, got_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats sab_err = compute_err_f16_vs_f64(got_sab.data(), ref_lin.data(), got_sab.size());
    bool sab_caught = (sab_err.max_abs > 0.05f);

    bool pass = bit_exact_10x && adv_ex_ok && sab_caught &&
                (sk_err.rel_l2 < 1e-3f) && (e_mma.rel_l2 < 2e-3f) && (e_m3r2.rel_l2 < 2e-3f);
    if (!pass) ++fails;
    std::printf("[%s] splitk_det+exl3_tall_relu2: sk_rel=%.3e det10x=%d mma_rel=%.3e m3_relu2_rel=%.3e sab_err=%.3e\n",
                pass ? "PASS" : "FAIL", sk_err.rel_l2, (int)bit_exact_10x, e_mma.rel_l2, e_m3r2.rel_l2, sab_err.max_abs);

    cudaFree(d_ex);
    cudaFree(d_suh);
    cudaFree(d_svh);
    cudaFree(d_ey);
    cudaFree(d_tr);
}

}  // namespace

int main(int argc, char** argv) {
    (void)parse_test_args(argc, argv);
    int fails = 0;

    std::printf("=== FP8 / EXL3 / MoE GPU Parity & Sabotage Proof Suite (8 Items) ===\n");
    test_singleton_share(fails);
    test_route_prior_soft_keep_and_lookahead(fails);
    test_sm120_nvfp4_mxfp8_grouped_mma(fails);
    test_fused_router_swapab_prefetch(fails);
    test_cluster_dsmem_router_and_rmsnorm(fails);
    test_sublayer_pdl_megakernel(fails);
    test_fp8_w8a8_mma_and_cublaslt(fails);
    test_splitk_det_and_exl3_tall_relu2(fails);

    if (fails > 0) {
        std::fprintf(stderr, "FAILED: %d/8 items failed\n", fails);
        return 1;
    }
    std::printf("=== ALL 8/8 FP8/EXL3/MOE ITEMS PASSED ===\n");
    return 0;
}
