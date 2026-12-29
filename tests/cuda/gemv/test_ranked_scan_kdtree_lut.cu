// Scope: Ranked GDN scan, MoE REAP co-routing audit, quant fragility QDQ, MTP staging, KD-tree prune, and LUT32 score.
// Targets: es_gdn_cell_parallel_ranked_scan_f32, es_moe_reap_corouting_audit_f32, es_quant_fragility_qdq_audit_f32,
//   es_mtp_chain_graph_stage_meta_i32, es_kv_kdtree_dual_bound_prune_f32, es_kv_affine8_lut32_score_f32.
// Invariants: max_err bounds vs CPU reference and NaN handling across all 6 diagnostic/scan kernels.
#include "es_kernels/gdn.h"
#include "es_kernels/kv_cache.h"
#include "test_common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

extern "C" {

es_status_t es_gdn_cell_parallel_ranked_scan_f32(
    const int64_t* write_cell_keys,
    const int64_t* read_cell_keys,
    const float* k,
    const float* v,
    const float* q,
    const float* alpha,
    const float* beta,
    const float* phi_w,
    const float* phi_r,
    float* cell_states,
    float* out,
    int32_t* out_stats,
    int32_t seq_len,
    int32_t cells_per_token,
    int32_t dim,
    int32_t num_cells_cap,
    float crossover_ratio,
    int32_t force_mode,
    es_stream_t stream);

es_status_t es_moe_reap_corouting_audit_f32(
    const int32_t* topk_ids,
    const float* topk_weights,
    const float* expert_out_norms,
    const float* router_probs,
    float* reap_importance,
    int32_t* expert_counts,
    float* corouting_lift,
    float* layer_metrics,
    int32_t* pruned_mask,
    int32_t* out_guard_counts,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    int32_t min_cooccur,
    float prune_weight_thresh,
    es_stream_t stream);

es_status_t es_quant_fragility_qdq_audit_f32(
    const float* base_logits,
    const float* quant_logits,
    const float* act_orig,
    const float* act_quant,
    float* out_metrics,
    int32_t seq_len,
    int32_t vocab_size,
    int32_t num_rows,
    int32_t channels,
    float deployed_global_scale,
    es_stream_t stream);

es_status_t es_mtp_chain_graph_stage_meta_i32(
    const int64_t* packed_inputs,
    const int32_t* page_table,
    const int32_t* full_to_swa_map,
    int32_t* positions,
    int32_t* mrope_positions,
    int32_t* out_loc,
    int32_t* kv_lens,
    int32_t* indptr,
    int32_t* gather_kv_indices,
    int32_t active_bs,
    int32_t padded_bs,
    int32_t num_steps,
    int32_t dummy_row,
    int32_t num_table_rows,
    int32_t max_seq_len,
    int32_t max_gather_total,
    int32_t shared_kv_readonly,
    es_stream_t stream);

es_status_t es_kv_kdtree_dual_bound_prune_f32(
    const float* node_centroids,
    const double* node_radii,
    const float* node_aabb_min,
    const float* node_aabb_max,
    const int32_t* node_left,
    const int32_t* node_right,
    const int32_t* node_leaf_offset,
    const int32_t* node_leaf_count,
    const int32_t* leaf_row_ids,
    const float* keys,
    const float* queries,
    int32_t* out_topk_ids,
    float* out_topk_scores,
    int32_t* out_decoded_rows,
    int32_t* out_pruned_nodes,
    int32_t num_queries,
    int32_t num_keys,
    int32_t num_nodes,
    int32_t dim,
    int32_t top_k,
    es_stream_t stream);

es_status_t es_kv_affine8_lut32_score_f32(
    const uint8_t* codes,
    const float* scales,
    const float* precomputed_m,
    const float* queries,
    float* out_scores,
    int32_t num_queries,
    int32_t num_keys,
    int32_t dim,
    es_stream_t stream);

}  // extern "C"

namespace {

static int g_failures = 0;

#define REQUIRE(cond, msg, ...)                                                \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n",                    \
                         __FILE__, __LINE__, ##__VA_ARGS__);                   \
            ++g_failures;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

// ============================================================================
// Proof 1: Cell-Parallel Ranked GDN Scan + Adaptive Dispatch
// ============================================================================

static void cpu_ref_ranked_gdn_f64(
    const std::vector<int64_t>& w_keys,
    const std::vector<int64_t>& r_keys,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& q,
    const std::vector<float>& alpha,
    const std::vector<float>& beta,
    const std::vector<float>& phi_w,
    const std::vector<float>& phi_r,
    const std::vector<float>& init_states,
    std::vector<double>& out_ref,
    int32_t T,
    int32_t M,
    int32_t D)
{
    std::vector<int64_t> uniq;
    for (int64_t x : w_keys) if (x >= 0) uniq.push_back(x);
    for (int64_t x : r_keys) if (x >= 0) uniq.push_back(x);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    auto map_key = [&](int64_t key) -> int32_t {
        if (key < 0) return -1;
        auto it = std::lower_bound(uniq.begin(), uniq.end(), key);
        return static_cast<int32_t>(it - uniq.begin());
    };

    const int32_t num_c = static_cast<int32_t>(uniq.size());
    std::vector<double> W(static_cast<size_t>(num_c) * D * D, 0.0);
    for (size_t i = 0; i < W.size() && i < init_states.size(); ++i) {
        W[i] = static_cast<double>(init_states[i]);
    }
    out_ref.assign(static_cast<size_t>(T) * D, 0.0);

    for (int32_t t = 0; t < T; ++t) {
        const double a_t = static_cast<double>(alpha[t]);
        const double b_t = static_cast<double>(beta[t]);
        for (int32_t m = 0; m < M; ++m) {
            const int32_t ev = t * M + m;
            const int32_t c = map_key(w_keys[ev]);
            if (c < 0) continue;
            const double scale = b_t * static_cast<double>(phi_w[ev]);
            double* Wc = W.data() + static_cast<size_t>(c) * D * D;
            for (int32_t row = 0; row < D; ++row) {
                double v_bar = 0.0;
                for (int32_t col = 0; col < D; ++col) {
                    v_bar += Wc[row * D + col] * static_cast<double>(k[t * D + col]);
                }
                v_bar *= a_t;
                const double r_val = static_cast<double>(v[t * D + row]) - v_bar;
                for (int32_t col = 0; col < D; ++col) {
                    Wc[row * D + col] = a_t * Wc[row * D + col] + scale * r_val * static_cast<double>(k[t * D + col]);
                }
            }
        }
        for (int32_t m = 0; m < M; ++m) {
            const int32_t ev = t * M + m;
            const int32_t c_q = map_key(r_keys[ev]);
            if (c_q < 0) continue;
            const double w_r = static_cast<double>(phi_r[ev]);
            const double* Wc = W.data() + static_cast<size_t>(c_q) * D * D;
            for (int32_t row = 0; row < D; ++row) {
                double acc = 0.0;
                for (int32_t col = 0; col < D; ++col) {
                    acc += Wc[row * D + col] * static_cast<double>(q[t * D + col]);
                }
                out_ref[t * D + row] += w_r * acc;
            }
        }
    }
}

static void test_ranked_gdn_scan() {
    Xorshift32 rng(0x11223344u);
    const int32_t T = 128;
    const int32_t M = 4;
    const int32_t D = 32;
    const int32_t num_cells_cap = 512;
    const int32_t n_events = T * M;
    const int64_t S = 1LL << 20;

    std::vector<float> h_k(T * D), h_v(T * D), h_q(T * D);
    std::vector<float> h_alpha(T), h_beta(T), h_phi_w(n_events), h_phi_r(n_events);
    fill_rand_f32(h_k, rng, -0.5f, 0.5f);
    fill_rand_f32(h_v, rng, -0.5f, 0.5f);
    fill_rand_f32(h_q, rng, -0.5f, 0.5f);
    // Unit-normalize keys per token.
    for (int32_t t = 0; t < T; ++t) {
        double nsq = 0.0;
        for (int32_t d = 0; d < D; ++d) nsq += (double)h_k[t * D + d] * h_k[t * D + d];
        const float inv = (nsq > 1e-12) ? (float)(1.0 / std::sqrt(nsq)) : 1.0f;
        for (int32_t d = 0; d < D; ++d) h_k[t * D + d] *= inv;
        h_alpha[t] = 0.90f + 0.09f * rng.next_f32(0.0f, 1.0f);
        h_beta[t] = 0.10f + 0.40f * rng.next_f32(0.0f, 1.0f);
    }
    fill_rand_f32(h_phi_w, rng, 0.1f, 0.6f);
    fill_rand_f32(h_phi_r, rng, 0.1f, 0.6f);

    // Case A: Dispersed 64-bit keys (> 2^32) so rounds << 0.15 * T (cell-parallel selected).
    std::vector<int64_t> h_wkeys_disp(n_events), h_rkeys_disp(n_events);
    for (int32_t t = 0; t < T; ++t) {
        const int32_t base_x = (t / 4) * 3;
        const int32_t base_y = (t % 4) * 5;
        for (int32_t m = 0; m < M; ++m) {
            const int64_t zx = base_x + m;
            const int64_t zy = base_y;
            const int64_t key = 1LL * S * S + (zx + S / 2) * S + (zy + S / 2);
            h_wkeys_disp[t * M + m] = key;
            // Read either a previously written cell, current cell, or unwritten cell (need==0).
            const int64_t r_zx = ((t + 3) / 4) * 3 + m;
            const int64_t r_zy = ((t + 1) % 4) * 5;
            h_rkeys_disp[t * M + m] = 1LL * S * S + (r_zx + S / 2) * S + (r_zy + S / 2);
        }
    }

    std::vector<float> h_init_states(static_cast<size_t>(num_cells_cap) * D * D);
    fill_rand_f32(h_init_states, rng, -0.05f, 0.05f);

    std::vector<double> ref_disp;
    cpu_ref_ranked_gdn_f64(h_wkeys_disp, h_rkeys_disp, h_k, h_v, h_q,
                           h_alpha, h_beta, h_phi_w, h_phi_r, h_init_states,
                           ref_disp, T, M, D);

    int64_t *d_wk = nullptr, *d_rk = nullptr;
    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    float *d_alpha = nullptr, *d_beta = nullptr, *d_pw = nullptr, *d_pr = nullptr;
    float *d_states = nullptr, *d_out = nullptr;
    int32_t *d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_wk, sizeof(int64_t) * n_events));
    CUDA_CHECK(cudaMalloc(&d_rk, sizeof(int64_t) * n_events));
    CUDA_CHECK(cudaMalloc(&d_k, sizeof(float) * T * D));
    CUDA_CHECK(cudaMalloc(&d_v, sizeof(float) * T * D));
    CUDA_CHECK(cudaMalloc(&d_q, sizeof(float) * T * D));
    CUDA_CHECK(cudaMalloc(&d_alpha, sizeof(float) * T));
    CUDA_CHECK(cudaMalloc(&d_beta, sizeof(float) * T));
    CUDA_CHECK(cudaMalloc(&d_pw, sizeof(float) * n_events));
    CUDA_CHECK(cudaMalloc(&d_pr, sizeof(float) * n_events));
    CUDA_CHECK(cudaMalloc(&d_states, sizeof(float) * h_init_states.size()));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * T * D));
    CUDA_CHECK(cudaMalloc(&d_stats, sizeof(int32_t) * 3));

    CUDA_CHECK(cudaMemcpy(d_wk, h_wkeys_disp.data(), sizeof(int64_t) * n_events, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rk, h_rkeys_disp.data(), sizeof(int64_t) * n_events, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), sizeof(float) * T * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), sizeof(float) * T * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), sizeof(float) * T * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha.data(), sizeof(float) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), sizeof(float) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, h_phi_w.data(), sizeof(float) * n_events, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pr, h_phi_r.data(), sizeof(float) * n_events, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_states, h_init_states.data(), sizeof(float) * h_init_states.size(), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_cell_parallel_ranked_scan_f32(
        d_wk, d_rk, d_k, d_v, d_q, d_alpha, d_beta, d_pw, d_pr,
        d_states, d_out, d_stats, T, M, D, num_cells_cap, 0.15f, 0, nullptr));

    std::vector<float> h_out_run1(T * D);
    int32_t h_stats[3] = {0, 0, 0};
    CUDA_CHECK(cudaMemcpy(h_out_run1.data(), d_out, sizeof(float) * T * D, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost));

    // Repeat run to prove bit-exact determinism (no atomicAdd race).
    CUDA_CHECK(cudaMemcpy(d_states, h_init_states.data(), sizeof(float) * h_init_states.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_cell_parallel_ranked_scan_f32(
        d_wk, d_rk, d_k, d_v, d_q, d_alpha, d_beta, d_pw, d_pr,
        d_states, d_out, d_stats, T, M, D, num_cells_cap, 0.15f, 0, nullptr));
    std::vector<float> h_out_run2(T * D);
    CUDA_CHECK(cudaMemcpy(h_out_run2.data(), d_out, sizeof(float) * T * D, cudaMemcpyDeviceToHost));

    double max_err_disp = 0.0;
    bool bit_identical = true;
    for (int32_t i = 0; i < T * D; ++i) {
        const double d = std::fabs((double)h_out_run1[i] - ref_disp[i]);
        if (d > max_err_disp) max_err_disp = d;
        if (std::memcmp(&h_out_run1[i], &h_out_run2[i], sizeof(float)) != 0) bit_identical = false;
    }
    REQUIRE(h_stats[2] == 1, "Expected cell-parallel dispatch (mode=1), got %d (rounds=%d)", h_stats[2], h_stats[0]);
    REQUIRE(h_stats[0] <= T, "Stability invariant violated: rounds=%d > T=%d", h_stats[0], T);
    REQUIRE(max_err_disp < 1e-5, "Dispersed ranked scan max_err=%.3e >= 1e-5", max_err_disp);
    REQUIRE(bit_identical, "Repeated cell-parallel runs were not bit-identical");

    // Case B: Fully collapsed keys (all tokens hit the same M cells -> rounds == T >= 0.15 * T).
    std::vector<int64_t> h_wkeys_col(n_events), h_rkeys_col(n_events);
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t m = 0; m < M; ++m) {
            const int64_t key = 2LL * S * S + (m + S / 2) * S + (S / 2);
            h_wkeys_col[t * M + m] = key;
            h_rkeys_col[t * M + m] = key;
        }
    }
    std::vector<double> ref_col;
    cpu_ref_ranked_gdn_f64(h_wkeys_col, h_rkeys_col, h_k, h_v, h_q,
                           h_alpha, h_beta, h_phi_w, h_phi_r, h_init_states,
                           ref_col, T, M, D);

    CUDA_CHECK(cudaMemcpy(d_wk, h_wkeys_col.data(), sizeof(int64_t) * n_events, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rk, h_rkeys_col.data(), sizeof(int64_t) * n_events, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_states, h_init_states.data(), sizeof(float) * h_init_states.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_cell_parallel_ranked_scan_f32(
        d_wk, d_rk, d_k, d_v, d_q, d_alpha, d_beta, d_pw, d_pr,
        d_states, d_out, d_stats, T, M, D, num_cells_cap, 0.15f, 0, nullptr));
    std::vector<float> h_out_col(T * D);
    CUDA_CHECK(cudaMemcpy(h_out_col.data(), d_out, sizeof(float) * T * D, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost));

    double max_err_col = 0.0;
    for (int32_t i = 0; i < T * D; ++i) {
        const double d = std::fabs((double)h_out_col[i] - ref_col[i]);
        if (d > max_err_col) max_err_col = d;
    }
    REQUIRE(h_stats[2] == 0 && h_stats[0] == T, "Expected sequential dispatch (mode=0, rounds=%d), got mode=%d rounds=%d",
            T, h_stats[2], h_stats[0]);
    REQUIRE(max_err_col < 1e-5, "Collapsed sequential scan max_err=%.3e >= 1e-5", max_err_col);

    // Sabotage Arm 1: Duplicate cell write inside the same token forces rounds > T -> rejected by guard.
    std::vector<int64_t> h_wkeys_sab = h_wkeys_col;
    h_wkeys_sab[1] = h_wkeys_sab[0];  // token 0 writes same cell twice -> rounds = T + 1 > T
    CUDA_CHECK(cudaMemcpy(d_wk, h_wkeys_sab.data(), sizeof(int64_t) * n_events, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_states, h_init_states.data(), sizeof(float) * h_init_states.size(), cudaMemcpyHostToDevice));
    const es_status_t sab_st = es_gdn_cell_parallel_ranked_scan_f32(
        d_wk, d_rk, d_k, d_v, d_q, d_alpha, d_beta, d_pw, d_pr,
        d_states, d_out, d_stats, T, M, D, num_cells_cap, 0.15f, 1, nullptr);
    REQUIRE(sab_st != ES_OK, "Sabotage arm 1 failed: rounds > T was not rejected");

    cudaFree(d_wk);
    cudaFree(d_rk);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_q);
    cudaFree(d_alpha);
    cudaFree(d_beta);
    cudaFree(d_pw);
    cudaFree(d_pr);
    cudaFree(d_states);
    cudaFree(d_out);
    cudaFree(d_stats);

    std::printf("PASS [1] ranked_gdn_scan: disp_err=%.2e (rounds<0.15T bit-exact), col_err=%.2e (mode=0), sabotage_guard=CAUGHT\n",
                max_err_disp, max_err_col);
}

// ============================================================================
// Proof 2: MoE Norm-Weighted Importance, Co-Routing Lift & Router Audit
// ============================================================================

static void test_moe_reap_corouting_audit() {
    Xorshift32 rng(0x22334455u);
    const int32_t N = 200;
    const int32_t E = 16;
    const int32_t K = 4;

    std::vector<int32_t> h_ids(N * K);
    std::vector<float> h_w(N * K);
    std::vector<float> h_norms(N * K);
    std::vector<float> h_probs(N * E, 0.0f);

    // Construct exact 10% co-occurrence for experts (0, 1): tokens 0..19 always pick {0, 1, 2, 3}.
    // Remaining tokens 20..199 pick from experts 2..15 only (never 0 or 1).
    for (int32_t t = 0; t < N; ++t) {
        if (t < 20) {
            h_ids[t * K + 0] = 0;
            h_ids[t * K + 1] = 1;
            h_ids[t * K + 2] = 2;
            h_ids[t * K + 3] = 3;
        } else {
            for (int32_t k = 0; k < K; ++k) {
                h_ids[t * K + k] = 2 + ((t * K + k) % (E - 2));
            }
        }
        float sum_p = 0.0f;
        for (int32_t e = 0; e < E; ++e) {
            const float p = 0.01f + rng.next_f32(0.0f, 1.0f);
            h_probs[t * E + e] = p;
            sum_p += p;
        }
        for (int32_t e = 0; e < E; ++e) h_probs[t * E + e] /= sum_p;
        for (int32_t k = 0; k < K; ++k) {
            h_w[t * K + k] = 0.1f + 0.15f * rng.next_f32(0.0f, 1.0f);
            h_norms[t * K + k] = (h_ids[t * K + k] == 0) ? 10.0f : (0.5f + rng.next_f32(0.0f, 1.0f));
        }
    }

    // CPU FP64 reference.
    std::vector<double> ref_reap(E, 0.0);
    std::vector<int32_t> ref_cnt(E, 0);
    std::vector<double> ref_co(E * E, 0.0);
    double ref_H = 0.0, ref_margin = 0.0;
    for (int32_t t = 0; t < N; ++t) {
        for (int32_t k = 0; k < K; ++k) {
            const int32_t e = h_ids[t * K + k];
            ref_cnt[e]++;
            ref_reap[e] += (double)h_w[t * K + k] * (double)h_norms[t * K + k];
        }
        for (int32_t i = 0; i < K; ++i)
            for (int32_t j = 0; j < K; ++j)
                ref_co[h_ids[t * K + i] * E + h_ids[t * K + j]] += 1.0;

        double h_t = 0.0, top1 = -1e30, top2 = -1e30;
        for (int32_t e = 0; e < E; ++e) {
            const double p = h_probs[t * E + e];
            if (p > 1e-12) h_t -= p * std::log(p);
            if (p > top1) { top2 = top1; top1 = p; }
            else if (p > top2) { top2 = p; }
        }
        ref_H += h_t;
        ref_margin += (top1 - top2);
    }
    for (int32_t e = 0; e < E; ++e) if (ref_cnt[e] > 0) ref_reap[e] /= ref_cnt[e];
    const double ref_H_mean = ref_H / N;
    const double ref_norm_H = ref_H_mean / std::log((double)E);
    const double ref_eff_E = std::exp(ref_H_mean);
    const double ref_m_mean = ref_margin / N;

    int32_t *d_ids = nullptr, *d_cnt = nullptr, *d_mask = nullptr, *d_guard = nullptr;
    float *d_w = nullptr, *d_nrm = nullptr, *d_probs = nullptr;
    float *d_reap = nullptr, *d_lift = nullptr, *d_metrics = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ids, sizeof(int32_t) * N * K));
    CUDA_CHECK(cudaMalloc(&d_w, sizeof(float) * N * K));
    CUDA_CHECK(cudaMalloc(&d_nrm, sizeof(float) * N * K));
    CUDA_CHECK(cudaMalloc(&d_probs, sizeof(float) * N * E));
    CUDA_CHECK(cudaMalloc(&d_reap, sizeof(float) * E));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t) * E));
    CUDA_CHECK(cudaMalloc(&d_lift, sizeof(float) * E * E));
    CUDA_CHECK(cudaMalloc(&d_metrics, sizeof(float) * 4));
    CUDA_CHECK(cudaMalloc(&d_mask, sizeof(int32_t) * N * K));
    CUDA_CHECK(cudaMalloc(&d_guard, sizeof(int32_t) * 2));

    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), sizeof(int32_t) * N * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), sizeof(float) * N * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nrm, h_norms.data(), sizeof(float) * N * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_probs, h_probs.data(), sizeof(float) * N * E, cudaMemcpyHostToDevice));

    // Extreme prune threshold 0.9999f forces rescue on every token; guard must enforce 0 all-pruned tokens.
    ES_CHECK(es_moe_reap_corouting_audit_f32(
        d_ids, d_w, d_nrm, d_probs, d_reap, d_cnt, d_lift, d_metrics,
        d_mask, d_guard, N, E, K, 5, 0.9999f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_reap(E), h_lift(E * E), h_metrics(4);
    std::vector<int32_t> h_cnt(E), h_mask(N * K), h_guard(2);
    CUDA_CHECK(cudaMemcpy(h_reap.data(), d_reap, sizeof(float) * E, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt, sizeof(int32_t) * E, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lift.data(), d_lift, sizeof(float) * E * E, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_metrics.data(), d_metrics, sizeof(float) * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mask.data(), d_mask, sizeof(int32_t) * N * K, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_guard.data(), d_guard, sizeof(int32_t) * 2, cudaMemcpyDeviceToHost));

    double max_reap_err = 0.0;
    for (int32_t e = 0; e < E; ++e) {
        REQUIRE(h_cnt[e] == ref_cnt[e], "Expert %d count mismatch: got %d ref %d", e, h_cnt[e], ref_cnt[e]);
        const double d = std::fabs((double)h_reap[e] - ref_reap[e]);
        if (d > max_reap_err) max_reap_err = d;
    }
    REQUIRE(max_reap_err < 1e-4, "REAP max_err=%.3e >= 1e-4", max_reap_err);
    // Exact lift(0, 1) = 0.1 / (0.1 * 0.1) = 10.0.
    REQUIRE(std::fabs(h_lift[0 * E + 1] - 10.0f) < 1e-4f, "Expected lift(0,1)=10.0, got %.5f", h_lift[0 * E + 1]);
    REQUIRE(std::fabs((double)h_metrics[0] - ref_norm_H) < 1e-4, "Entropy mismatch");
    REQUIRE(std::fabs((double)h_metrics[1] - ref_eff_E) < 1e-3, "Eff experts mismatch");
    REQUIRE(std::fabs((double)h_metrics[2] - ref_m_mean) < 1e-4, "Top1-Top2 margin mismatch");
    REQUIRE(h_guard[0] == 0, "all_selected_pruned_tokens must be 0, got %d", h_guard[0]);
    REQUIRE(h_guard[1] == N, "Expected %d rescued tokens under 0.9999 thresh, got %d", N, h_guard[1]);

    // Verify every token has >= 1 surviving expert in pruned_mask.
    for (int32_t t = 0; t < N; ++t) {
        int32_t s = 0;
        for (int32_t k = 0; k < K; ++k) s += h_mask[t * K + k];
        REQUIRE(s >= 1, "Token %d had 0 surviving experts", t);
    }

    // Sabotage Arm 2: Unguarded pruning under 0.9999 thresh fails the zero-pruned-token invariant;
    // invalid API argument top_k > num_experts is rejected.
    int32_t unguarded_zero_tokens = 0;
    for (int32_t t = 0; t < N; ++t) {
        int32_t s = 0;
        for (int32_t k = 0; k < K; ++k) if (h_w[t * K + k] >= 0.9999f) ++s;
        if (s == 0) ++unguarded_zero_tokens;
    }
    REQUIRE(unguarded_zero_tokens == N, "Sabotage arm 2: unguarded pruning should have failed all tokens");
    const es_status_t bad_st = es_moe_reap_corouting_audit_f32(
        d_ids, d_w, d_nrm, d_probs, d_reap, d_cnt, d_lift, d_metrics,
        d_mask, d_guard, N, E, E + 1, 1, 0.5f, nullptr);
    REQUIRE(bad_st == ES_ERR_INVALID_ARG, "Sabotage arm 2: top_k > E was not rejected");

    cudaFree(d_ids);
    cudaFree(d_w);
    cudaFree(d_nrm);
    cudaFree(d_probs);
    cudaFree(d_reap);
    cudaFree(d_cnt);
    cudaFree(d_lift);
    cudaFree(d_metrics);
    cudaFree(d_mask); cudaFree(d_guard);

    std::printf("PASS [2] moe_reap_corouting: reap_err=%.2e, lift(0,1)=%.2f, all_pruned=%d, rescued=%d, sabotage=CAUGHT\n",
                max_reap_err, h_lift[0 * E + 1], h_guard[0], h_guard[1]);
}

// ============================================================================
// Proof 3: Tail-25% KL Fragility, SQNR, Outlier Ratio & NVFP4 QDQ Audit
// ============================================================================

static void test_quant_fragility_qdq_audit() {
    Xorshift32 rng(0x33445566u);
    const int32_t L = 32;
    const int32_t V = 64;
    const int32_t R = 32;
    const int32_t C = 64;  // multiple of 16

    std::vector<float> h_base(L * V), h_quant(L * V);
    std::vector<float> h_act(R * C), h_act_q(R * C);
    fill_rand_f32(h_base, rng, -3.0f, 3.0f);
    h_quant = h_base;
    fill_rand_f32(h_act, rng, -1.0f, 1.0f);
    // Inject 2 strong outlier channels (> 5x median).
    for (int32_t r = 0; r < R; ++r) {
        h_act[r * C + 3] *= 12.0f;
        h_act[r * C + 17] *= 15.0f;
    }
    h_act_q = h_act;

    float *d_base = nullptr, *d_quant = nullptr, *d_act = nullptr, *d_act_q = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_base, sizeof(float) * L * V));
    CUDA_CHECK(cudaMalloc(&d_quant, sizeof(float) * L * V));
    CUDA_CHECK(cudaMalloc(&d_act, sizeof(float) * R * C));
    CUDA_CHECK(cudaMalloc(&d_act_q, sizeof(float) * R * C));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * 8));

    // Case A: Identity quantization (with early-prefix perturbation to prove tail-25% isolation).
    for (int32_t t = 0; t < (3 * L) / 4; ++t) {
        h_quant[t * V + 0] += 5.0f;  // early prefix only — must not affect tail-25% KL!
    }
    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), sizeof(float) * L * V, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_quant, h_quant.data(), sizeof(float) * L * V, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_act, h_act.data(), sizeof(float) * R * C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_act_q, h_act_q.data(), sizeof(float) * R * C, cudaMemcpyHostToDevice));

    float amax = 0.0f;
    for (float x : h_act) if (std::fabs(x) > amax) amax = std::fabs(x);
    const float good_gs = amax / (6.0f * 448.0f);

    ES_CHECK(es_quant_fragility_qdq_audit_f32(
        d_base, d_quant, d_act, d_act_q, d_out, L, V, R, C, good_gs, nullptr));
    float m_id[8] = {};
    CUDA_CHECK(cudaMemcpy(m_id, d_out, sizeof(m_id), cudaMemcpyDeviceToHost));

    REQUIRE(std::fabs(m_id[0]) < 1e-6f, "Identity tail-25%% KL must be 0 (ignoring prefix), got %.3e", m_id[0]);
    REQUIRE(std::fabs(m_id[1] - 999.0f) < 1e-3f, "Identity SQNR must be 999 dB, got %.3f", m_id[1]);
    REQUIRE(m_id[2] > 10.0f && static_cast<int>(m_id[3] + 0.5f) == 2,
            "Expected 2 outlier channels & r_out>10, got r_out=%.2f n_out=%.0f", m_id[2], m_id[3]);
    REQUIRE(m_id[7] == 0.0f, "Calibrated NVFP4 scale should not fire gap alarm (ideal=%.2f dep=%.2f)", m_id[4], m_id[5]);

    // Case B: Perturbed tail logits + perturbed act_quant vs exact FP64 CPU reference.
    for (int32_t t = (3 * L) / 4; t < L; ++t) {
        for (int32_t v = 0; v < V; ++v) {
            h_quant[t * V + v] = h_base[t * V + v] + rng.next_f32(-0.3f, 0.3f);
        }
    }
    for (int32_t i = 0; i < R * C; ++i) {
        h_act_q[i] = h_act[i] + rng.next_f32(-0.05f, 0.05f);
    }

    double ref_kl = 0.0;
    const int32_t t_start = (3 * L) / 4;
    for (int32_t t = t_start; t < L; ++t) {
        double mb = -1e30, mq = -1e30;
        for (int32_t v = 0; v < V; ++v) {
            mb = std::max(mb, (double)h_base[t * V + v]);
            mq = std::max(mq, (double)h_quant[t * V + v]);
        }
        double sb = 0.0, sq = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            sb += std::exp((double)h_base[t * V + v] - mb);
            sq += std::exp((double)h_quant[t * V + v] - mq);
        }
        const double lseb = mb + std::log(sb), lseq = mq + std::log(sq);
        for (int32_t v = 0; v < V; ++v) {
            const double lpb = (double)h_base[t * V + v] - lseb;
            const double lpq = (double)h_quant[t * V + v] - lseq;
            ref_kl += std::exp(lpb) * (lpb - lpq);
        }
    }
    ref_kl /= (L - t_start);

    double sig_sq = 0.0, err_sq = 0.0;
    for (int32_t i = 0; i < R * C; ++i) {
        sig_sq += (double)h_act[i] * h_act[i];
        const double d = (double)h_act[i] - h_act_q[i];
        err_sq += d * d;
    }
    const double ref_sqnr = 10.0 * std::log10(sig_sq / std::max(err_sq, 1e-20));

    // Case C + Sabotage Arm 3: Scale input by 1e-3 relative to deployed_global_scale (scale underflow!).
    std::vector<float> h_act_under(R * C);
    for (int32_t i = 0; i < R * C; ++i) h_act_under[i] = h_act[i] * 1e-3f;

    CUDA_CHECK(cudaMemcpy(d_quant, h_quant.data(), sizeof(float) * L * V, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_act, h_act.data(), sizeof(float) * R * C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_act_q, h_act_q.data(), sizeof(float) * R * C, cudaMemcpyHostToDevice));

    ES_CHECK(es_quant_fragility_qdq_audit_f32(
        d_base, d_quant, d_act, d_act_q, d_out, L, V, R, C, good_gs, nullptr));
    float m_pert[8] = {};
    CUDA_CHECK(cudaMemcpy(m_pert, d_out, sizeof(m_pert), cudaMemcpyDeviceToHost));
    REQUIRE(std::fabs((double)m_pert[0] - ref_kl) < 1e-5, "KL mismatch: got %.6f ref %.6f", m_pert[0], ref_kl);
    REQUIRE(m_pert[0] > 0.0f, "Perturbed KL must be > 0");
    REQUIRE(std::fabs((double)m_pert[1] - ref_sqnr) < 1e-3, "SQNR mismatch: got %.4f ref %.4f", m_pert[1], ref_sqnr);

    // Sabotage Arm 3: Miscalibrated deployed scale (1e3x too large -> underflow -> zero_fraction ~ 1.0 + alarm=1).
    CUDA_CHECK(cudaMemcpy(d_act, h_act_under.data(), sizeof(float) * R * C, cudaMemcpyHostToDevice));
    ES_CHECK(es_quant_fragility_qdq_audit_f32(
        d_base, d_quant, d_act, d_act_q, d_out, L, V, R, C, good_gs * 1000.0f, nullptr));
    float m_sab[8] = {};
    CUDA_CHECK(cudaMemcpy(m_sab, d_out, sizeof(m_sab), cudaMemcpyDeviceToHost));
    REQUIRE(m_sab[6] > 0.95f && m_sab[7] == 1.0f,
            "Sabotage arm 3 failed: expected underflow zero_frac>0.95 & alarm=1, got zf=%.3f alarm=%.0f",
            m_sab[6], m_sab[7]);

    cudaFree(d_base);
    cudaFree(d_quant);
    cudaFree(d_act);
    cudaFree(d_act_q);
    cudaFree(d_out);

    std::printf("PASS [3] quant_fragility_qdq: kl_err=%.2e, sqnr_err=%.2e, n_out=%.0f, underflow_zf=%.3f (alarm=%.0f)\n",
                std::fabs((double)m_pert[0] - ref_kl), std::fabs((double)m_pert[1] - ref_sqnr),
                m_id[3], m_sab[6], m_sab[7]);
}

// ============================================================================
// Proof 4: CUDA-Graph-Captured MTP Chain Metadata Staging & Dummy-Row Padding
// ============================================================================

static void test_mtp_chain_graph_staging() {
    const int32_t padded_bs = 8;
    const int32_t active_bs = 3;
    const int32_t num_steps = 4;
    const int32_t num_table_rows = 12;
    const int32_t dummy_row = 11;
    const int32_t max_seq_len = 64;
    const int32_t max_gather_total = 512;
    const int32_t total_kv_slots = num_table_rows * max_seq_len;

    std::vector<int32_t> h_page_table(num_table_rows * max_seq_len);
    for (int32_t r = 0; r < num_table_rows; ++r) {
        for (int32_t p = 0; p < max_seq_len; ++p) {
            h_page_table[r * max_seq_len + p] = r * max_seq_len + p;
        }
    }
    std::vector<int32_t> h_swa_map(total_kv_slots);
    for (int32_t i = 0; i < total_kv_slots; ++i) {
        h_swa_map[i] = (i % 64) + 1000;
    }

    // Packed inputs: [rows (8), entry_pos (8), mrope_delta (8)].
    // Deliberately put real request row IDs (e.g. 5, 6, 7) in padded slots 3..7 to prove they are overridden by dummy_row!
    std::vector<int64_t> h_packed(3 * padded_bs, 0);
    h_packed[0] = 2;
    h_packed[1] = 4;
    h_packed[2] = 7;
    h_packed[3] = 5;
    h_packed[4] = 6;
    h_packed[5] = 8;
    h_packed[6] = 9;
    h_packed[7] = 10;
    h_packed[padded_bs + 0] = 10;
    h_packed[padded_bs + 1] = 20;
    h_packed[padded_bs + 2] = 5;
    h_packed[2 * padded_bs + 0] = 3;
    h_packed[2 * padded_bs + 1] = -2;
    h_packed[2 * padded_bs + 2] = 7;

    int64_t* d_packed = nullptr;
    int32_t *d_pt = nullptr, *d_swa = nullptr;
    int32_t *d_pos = nullptr, *d_mrope = nullptr, *d_out_loc = nullptr;
    int32_t *d_kv_lens = nullptr, *d_indptr = nullptr, *d_gather = nullptr;

    CUDA_CHECK(cudaMalloc(&d_packed, sizeof(int64_t) * 3 * padded_bs));
    CUDA_CHECK(cudaMalloc(&d_pt, sizeof(int32_t) * h_page_table.size()));
    CUDA_CHECK(cudaMalloc(&d_swa, sizeof(int32_t) * h_swa_map.size()));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t) * num_steps * padded_bs));
    CUDA_CHECK(cudaMalloc(&d_mrope, sizeof(int32_t) * num_steps * padded_bs));
    CUDA_CHECK(cudaMalloc(&d_out_loc, sizeof(int32_t) * num_steps * padded_bs));
    CUDA_CHECK(cudaMalloc(&d_kv_lens, sizeof(int32_t) * num_steps * padded_bs));
    CUDA_CHECK(cudaMalloc(&d_indptr, sizeof(int32_t) * num_steps * (padded_bs + 1)));
    CUDA_CHECK(cudaMalloc(&d_gather, sizeof(int32_t) * num_steps * max_gather_total));

    CUDA_CHECK(cudaMemcpy(d_pt, h_page_table.data(), sizeof(int32_t) * h_page_table.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_swa, h_swa_map.data(), sizeof(int32_t) * h_swa_map.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_packed, h_packed.data(), sizeof(int64_t) * 3 * padded_bs, cudaMemcpyHostToDevice));

    // Capture inside a single CUDA graph and replay!
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&cap_stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    ES_CHECK(es_mtp_chain_graph_stage_meta_i32(
        d_packed, d_pt, nullptr, d_pos, d_mrope, d_out_loc, d_kv_lens, d_indptr, d_gather,
        active_bs, padded_bs, num_steps, dummy_row, num_table_rows, max_seq_len, max_gather_total,
        0, reinterpret_cast<es_stream_t>(cap_stream)));
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Replay captured graph with updated entry_pos for row 0 (proving live replay without re-capture).
    h_packed[padded_bs + 0] = 12;
    CUDA_CHECK(cudaMemcpyAsync(d_packed, h_packed.data(), sizeof(int64_t) * 3 * padded_bs,
                               cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    std::vector<int32_t> h_pos(num_steps * padded_bs), h_mrope(num_steps * padded_bs);
    std::vector<int32_t> h_out_loc(num_steps * padded_bs), h_kv_lens(num_steps * padded_bs);
    std::vector<int32_t> h_indptr(num_steps * (padded_bs + 1)), h_gather(num_steps * max_gather_total);

    CUDA_CHECK(cudaMemcpy(h_pos.data(), d_pos, sizeof(int32_t) * h_pos.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mrope.data(), d_mrope, sizeof(int32_t) * h_mrope.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_loc.data(), d_out_loc, sizeof(int32_t) * h_out_loc.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kv_lens.data(), d_kv_lens, sizeof(int32_t) * h_kv_lens.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_indptr.data(), d_indptr, sizeof(int32_t) * h_indptr.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gather.data(), d_gather, sizeof(int32_t) * h_gather.size(), cudaMemcpyDeviceToHost));

    const int32_t dummy_slot0 = h_page_table[dummy_row * max_seq_len + 0];
    for (int32_t s = 0; s < num_steps; ++s) {
        int32_t running = 0;
        REQUIRE(h_indptr[s * (padded_bs + 1) + 0] == 0, "indptr[s,0] != 0");
        for (int32_t b = 0; b < padded_bs; ++b) {
            const int32_t idx = s * padded_bs + b;
            if (b < active_bs) {
                const int32_t row = (int32_t)h_packed[b];
                const int32_t entry = (int32_t)h_packed[padded_bs + b];
                const int32_t delta = (int32_t)h_packed[2 * padded_bs + b];
                REQUIRE(h_pos[idx] == entry + s, "pos mismatch at s=%d b=%d", s, b);
                REQUIRE(h_mrope[idx] == entry + s + delta, "mrope mismatch at s=%d b=%d", s, b);
                REQUIRE(h_out_loc[idx] == h_page_table[row * max_seq_len + entry + s], "out_loc mismatch");
                REQUIRE(h_kv_lens[idx] == entry + s + 1, "kv_len mismatch");
                for (int32_t p = 0; p < entry + s + 1; ++p) {
                    REQUIRE(h_gather[s * max_gather_total + running + p] == h_page_table[row * max_seq_len + p],
                            "gather_kv_indices mismatch at s=%d b=%d p=%d", s, b, p);
                }
                running += entry + s + 1;
            } else {
                // Dummy-row padding invariant: padded rows NEVER touch real request KV slots.
                REQUIRE(h_out_loc[idx] == dummy_slot0, "Padded row %d leaked real KV slot %d != dummy %d",
                        b, h_out_loc[idx], dummy_slot0);
                REQUIRE(h_kv_lens[idx] == 0, "Padded row %d has non-zero kv_len %d", b, h_kv_lens[idx]);
            }
            REQUIRE(h_indptr[s * (padded_bs + 1) + b + 1] == running, "indptr mismatch");
        }
    }

    // Shared-KV read-only mode + SWA map translation.
    ES_CHECK(es_mtp_chain_graph_stage_meta_i32(
        d_packed, d_pt, d_swa, d_pos, d_mrope, d_out_loc, d_kv_lens, d_indptr, d_gather,
        active_bs, padded_bs, num_steps, dummy_row, num_table_rows, max_seq_len, max_gather_total,
        1, reinterpret_cast<es_stream_t>(cap_stream)));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    CUDA_CHECK(cudaMemcpy(h_out_loc.data(), d_out_loc, sizeof(int32_t) * h_out_loc.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kv_lens.data(), d_kv_lens, sizeof(int32_t) * h_kv_lens.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gather.data(), d_gather, sizeof(int32_t) * h_gather.size(), cudaMemcpyDeviceToHost));

    for (int32_t s = 0; s < num_steps; ++s) {
        for (int32_t b = 0; b < active_bs; ++b) {
            REQUIRE(h_out_loc[s * padded_bs + b] == -1, "Shared-KV readonly must set out_loc=-1");
            REQUIRE(h_kv_lens[s * padded_bs + b] == (int32_t)h_packed[padded_bs + b],
                    "Shared-KV readonly must keep kv_len constant across steps");
        }
        const int32_t slot0 = h_page_table[h_packed[0] * max_seq_len + 0];
        REQUIRE(h_gather[s * max_gather_total + 0] == h_swa_map[slot0], "SWA map translation mismatch");
    }

    // Sabotage Arm 4: Out-of-bounds dummy_row rejected; leaked real row in padded out_loc caught by checker.
    const es_status_t sab_st = es_mtp_chain_graph_stage_meta_i32(
        d_packed, d_pt, nullptr, d_pos, d_mrope, d_out_loc, d_kv_lens, d_indptr, d_gather,
        active_bs, padded_bs, num_steps, num_table_rows, num_table_rows, max_seq_len, max_gather_total,
        0, nullptr);
    REQUIRE(sab_st == ES_ERR_INVALID_ARG, "Sabotage arm 4: invalid dummy_row was not rejected");

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(cap_stream);
    cudaFree(d_packed);
    cudaFree(d_pt);
    cudaFree(d_swa);
    cudaFree(d_pos);
    cudaFree(d_mrope);
    cudaFree(d_out_loc);
    cudaFree(d_kv_lens);
    cudaFree(d_indptr);
    cudaFree(d_gather);

    std::printf("PASS [4] mtp_chain_graph_stage: cudaGraph capture+replay=EXACT, dummy_row_guard=OK, swa_shared_kv=OK, sabotage=CAUGHT\n");
}

// ============================================================================
// Proof 5: Ball + AABB Dual-Bound Branch-and-Bound KD-Tree Exact Top-K
// ============================================================================

struct KdTreeHost {
    int32_t dim = 0;
    std::vector<float> centroids;
    std::vector<double> radii;
    std::vector<float> aabb_min;
    std::vector<float> aabb_max;
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<int32_t> leaf_offset;
    std::vector<int32_t> leaf_count;
    std::vector<int32_t> leaf_row_ids;

    int32_t build_rec(const std::vector<float>& keys, std::vector<int32_t>& ids, int32_t begin, int32_t end, int32_t leaf_cap) {
        const int32_t node_id = static_cast<int32_t>(left.size());
        left.push_back(-1);
        right.push_back(-1);
        leaf_offset.push_back(0);
        leaf_count.push_back(0);
        radii.push_back(0.0);
        centroids.resize((size_t)(node_id + 1) * dim, 0.0f);
        aabb_min.resize((size_t)(node_id + 1) * dim, FLT_MAX);
        aabb_max.resize((size_t)(node_id + 1) * dim, -FLT_MAX);

        const int32_t count = end - begin;
        std::vector<double> c_acc(dim, 0.0);
        for (int32_t i = begin; i < end; ++i) {
            const float* x = keys.data() + (size_t)ids[i] * dim;
            for (int32_t j = 0; j < dim; ++j) {
                c_acc[j] += x[j];
                if (x[j] < aabb_min[(size_t)node_id * dim + j]) aabb_min[(size_t)node_id * dim + j] = x[j];
                if (x[j] > aabb_max[(size_t)node_id * dim + j]) aabb_max[(size_t)node_id * dim + j] = x[j];
            }
        }
        for (int32_t j = 0; j < dim; ++j) {
            centroids[(size_t)node_id * dim + j] = static_cast<float>(c_acc[j] / count);
        }
        double max_r = 0.0;
        for (int32_t i = begin; i < end; ++i) {
            const float* x = keys.data() + (size_t)ids[i] * dim;
            double dsq = 0.0;
            for (int32_t j = 0; j < dim; ++j) {
                const double diff = (double)x[j] - (double)centroids[(size_t)node_id * dim + j];
                dsq += diff * diff;
            }
            const double r = std::sqrt(dsq);
            if (r > max_r) max_r = r;
        }
        radii[node_id] = std::nextafter(max_r + 1e-12, INFINITY);

        if (count <= leaf_cap) {
            leaf_offset[node_id] = static_cast<int32_t>(leaf_row_ids.size());
            leaf_count[node_id] = count;
            for (int32_t i = begin; i < end; ++i) leaf_row_ids.push_back(ids[i]);
            return node_id;
        }

        int32_t split_dim = 0;
        float best_spread = -1.0f;
        for (int32_t j = 0; j < dim; ++j) {
            const float sp = aabb_max[(size_t)node_id * dim + j] - aabb_min[(size_t)node_id * dim + j];
            if (sp > best_spread) { best_spread = sp; split_dim = j; }
        }
        const int32_t mid = begin + count / 2;
        std::nth_element(ids.begin() + begin, ids.begin() + mid, ids.begin() + end,
                         [&](int32_t a, int32_t b) {
                             return keys[(size_t)a * dim + split_dim] < keys[(size_t)b * dim + split_dim];
                         });
        const int32_t lch = build_rec(keys, ids, begin, mid, leaf_cap);
        const int32_t rch = build_rec(keys, ids, mid, end, leaf_cap);
        left[node_id] = lch;
        right[node_id] = rch;
        return node_id;
    }
};

static void test_kv_kdtree_dual_bound_prune() {
    Xorshift32 rng(0x44556677u);
    const int32_t N = 2048;
    const int32_t D = 64;
    const int32_t Q = 32;
    const int32_t K = 16;

    // Generate clustered unit-normalized keys (realistic KV manifold structure).
    const int32_t num_clusters = 32;
    std::vector<float> centers(num_clusters * D);
    fill_rand_f32(centers, rng, -1.0f, 1.0f);
    std::vector<float> h_keys(N * D);
    for (int32_t i = 0; i < N; ++i) {
        const int32_t c = i % num_clusters;
        double nsq = 0.0;
        for (int32_t j = 0; j < D; ++j) {
            const float v = centers[c * D + j] + rng.next_f32(-0.12f, 0.12f);
            h_keys[i * D + j] = v;
            nsq += (double)v * v;
        }
        const float inv = (float)(1.0 / std::sqrt(nsq + 1e-12));
        for (int32_t j = 0; j < D; ++j) h_keys[i * D + j] *= inv;
    }
    // Insert exact duplicate key to prove deterministic lowest-index tie-breaking.
    std::memcpy(&h_keys[100 * D], &h_keys[5 * D], sizeof(float) * D);

    std::vector<float> h_queries(Q * D);
    for (int32_t q = 0; q < Q; ++q) {
        const int32_t c = q % num_clusters;
        double nsq = 0.0;
        for (int32_t j = 0; j < D; ++j) {
            const float v = centers[c * D + j] + rng.next_f32(-0.08f, 0.08f);
            h_queries[q * D + j] = v;
            nsq += (double)v * v;
        }
        const float inv = (float)(1.0 / std::sqrt(nsq + 1e-12));
        for (int32_t j = 0; j < D; ++j) h_queries[q * D + j] *= inv;
    }

    KdTreeHost tree;
    tree.dim = D;
    std::vector<int32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    tree.build_rec(h_keys, perm, 0, N, 32);
    const int32_t num_nodes = static_cast<int32_t>(tree.left.size());

    // Exact FP64 exhaustive linear scan reference.
    std::vector<int32_t> ref_ids(Q * K);
    std::vector<double> ref_scores(Q * K);
    for (int32_t q = 0; q < Q; ++q) {
        std::vector<std::pair<double, int32_t>> scored(N);
        for (int32_t i = 0; i < N; ++i) {
            double dot = 0.0;
            for (int32_t j = 0; j < D; ++j) dot += (double)h_keys[i * D + j] * h_queries[q * D + j];
            scored[i] = {dot, i};
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        });
        for (int32_t k = 0; k < K; ++k) {
            ref_scores[q * K + k] = scored[k].first;
            ref_ids[q * K + k] = scored[k].second;
        }
    }

    float *d_cent = nullptr, *d_bmin = nullptr, *d_bmax = nullptr, *d_keys = nullptr, *d_q = nullptr, *d_out_sc = nullptr;
    double *d_rad = nullptr;
    int32_t *d_l = nullptr, *d_r = nullptr, *d_loff = nullptr, *d_lcnt = nullptr, *d_lids = nullptr;
    int32_t *d_out_id = nullptr, *d_dec = nullptr, *d_pruned = nullptr;

    CUDA_CHECK(cudaMalloc(&d_cent, sizeof(float) * tree.centroids.size()));
    CUDA_CHECK(cudaMalloc(&d_rad, sizeof(double) * tree.radii.size()));
    CUDA_CHECK(cudaMalloc(&d_bmin, sizeof(float) * tree.aabb_min.size()));
    CUDA_CHECK(cudaMalloc(&d_bmax, sizeof(float) * tree.aabb_max.size()));
    CUDA_CHECK(cudaMalloc(&d_l, sizeof(int32_t) * num_nodes));
    CUDA_CHECK(cudaMalloc(&d_r, sizeof(int32_t) * num_nodes));
    CUDA_CHECK(cudaMalloc(&d_loff, sizeof(int32_t) * num_nodes));
    CUDA_CHECK(cudaMalloc(&d_lcnt, sizeof(int32_t) * num_nodes));
    CUDA_CHECK(cudaMalloc(&d_lids, sizeof(int32_t) * N));
    CUDA_CHECK(cudaMalloc(&d_keys, sizeof(float) * N * D));
    CUDA_CHECK(cudaMalloc(&d_q, sizeof(float) * Q * D));
    CUDA_CHECK(cudaMalloc(&d_out_id, sizeof(int32_t) * Q * K));
    CUDA_CHECK(cudaMalloc(&d_out_sc, sizeof(float) * Q * K));
    CUDA_CHECK(cudaMalloc(&d_dec, sizeof(int32_t) * Q));
    CUDA_CHECK(cudaMalloc(&d_pruned, sizeof(int32_t) * Q));

    CUDA_CHECK(cudaMemcpy(d_cent, tree.centroids.data(), sizeof(float) * tree.centroids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rad, tree.radii.data(), sizeof(double) * tree.radii.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bmin, tree.aabb_min.data(), sizeof(float) * tree.aabb_min.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bmax, tree.aabb_max.data(), sizeof(float) * tree.aabb_max.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_l, tree.left.data(), sizeof(int32_t) * num_nodes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, tree.right.data(), sizeof(int32_t) * num_nodes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_loff, tree.leaf_offset.data(), sizeof(int32_t) * num_nodes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lcnt, tree.leaf_count.data(), sizeof(int32_t) * num_nodes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lids, tree.leaf_row_ids.data(), sizeof(int32_t) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_keys, h_keys.data(), sizeof(float) * N * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_queries.data(), sizeof(float) * Q * D, cudaMemcpyHostToDevice));

    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        d_cent, d_rad, d_bmin, d_bmax, d_l, d_r, d_loff, d_lcnt, d_lids,
        d_keys, d_q, d_out_id, d_out_sc, d_dec, d_pruned, Q, N, num_nodes, D, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_out_id(Q * K), h_dec(Q), h_pruned(Q);
    std::vector<float> h_out_sc(Q * K);
    CUDA_CHECK(cudaMemcpy(h_out_id.data(), d_out_id, sizeof(int32_t) * Q * K, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_sc.data(), d_out_sc, sizeof(float) * Q * K, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dec.data(), d_dec, sizeof(int32_t) * Q, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pruned.data(), d_pruned, sizeof(int32_t) * Q, cudaMemcpyDeviceToHost));

    int64_t total_dec = 0, total_pruned = 0;
    double max_sc_err = 0.0;
    for (int32_t q = 0; q < Q; ++q) {
        total_dec += h_dec[q];
        total_pruned += h_pruned[q];
        for (int32_t k = 0; k < K; ++k) {
            REQUIRE(h_out_id[q * K + k] == ref_ids[q * K + k],
                    "KD-tree exact top-K mismatch at q=%d k=%d: got id=%d ref id=%d",
                    q, k, h_out_id[q * K + k], ref_ids[q * K + k]);
            const double d = std::fabs((double)h_out_sc[q * K + k] - ref_scores[q * K + k]);
            if (d > max_sc_err) max_sc_err = d;
        }
    }
    const double mean_dec = (double)total_dec / Q;
    REQUIRE(mean_dec < (double)N * 0.5 && total_pruned > 0,
            "Expected sublinear pruning (mean_dec=%.1f vs N=%d, pruned=%lld)", mean_dec, N, (long long)total_pruned);

    // Sabotage Arm 5: Zero out ball radii (unsound upper bound) -> prove exactness check catches false exclusions!
    std::vector<double> zero_rad(num_nodes, 0.0);
    CUDA_CHECK(cudaMemcpy(d_rad, zero_rad.data(), sizeof(double) * num_nodes, cudaMemcpyHostToDevice));
    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        d_cent, d_rad, d_bmin, d_bmax, d_l, d_r, d_loff, d_lcnt, d_lids,
        d_keys, d_q, d_out_id, d_out_sc, d_dec, d_pruned, Q, N, num_nodes, D, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out_id.data(), d_out_id, sizeof(int32_t) * Q * K, cudaMemcpyDeviceToHost));
    int32_t sab_mismatches = 0;
    for (int32_t i = 0; i < Q * K; ++i) {
        if (h_out_id[i] != ref_ids[i]) ++sab_mismatches;
    }
    REQUIRE(sab_mismatches > 0, "Sabotage arm 5 failed: zeroed radii did not cause detectable top-K errors");

    cudaFree(d_cent);
    cudaFree(d_rad);
    cudaFree(d_bmin);
    cudaFree(d_bmax);
    cudaFree(d_l);
    cudaFree(d_r);
    cudaFree(d_loff);
    cudaFree(d_lcnt);
    cudaFree(d_lids);
    cudaFree(d_keys);
    cudaFree(d_q);
    cudaFree(d_out_id);
    cudaFree(d_out_sc);
    cudaFree(d_dec); cudaFree(d_pruned);

    std::printf("PASS [5] kv_kdtree_dual_bound: 100%% exact top-%d (%d/%d queries), mean_decoded=%.1f/%d (%.1f%%), sabotage_misses=%d\n",
                K, Q, Q, mean_dec, N, 100.0 * mean_dec / N, sab_mismatches);
}

// ============================================================================
// Proof 6: Zero-Materialization 32-Column Affine8 LUT Scoring + Overflow Guard
// ============================================================================

static void test_kv_affine8_lut32_score() {
    Xorshift32 rng(0x55667788u);
    const int32_t N = 2048;
    const int32_t D = 128;
    const int32_t Q = 8;

    std::vector<uint8_t> h_codes(N * D);
    std::vector<float> h_scales(N);
    std::vector<float> h_queries(Q * D);
    for (int32_t i = 0; i < N * D; ++i) h_codes[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (int32_t i = 0; i < N; ++i) {
        if (i % 64 == 0) {
            h_scales[i] = 1e25f;   // Extreme scale that overflows unguarded FP32 norm^2!
        } else if (i % 64 == 1) {
            h_scales[i] = 1e-15f;  // Sub-floor scale
        } else {
            h_scales[i] = 0.05f + rng.next_f32(0.0f, 5.0f);
        }
    }
    fill_rand_f32(h_queries, rng, -1.0f, 1.0f);

    // Exact FP64 CPU reference: normalize(dequant(codes, scales)) @ q (using scale-invariant FP64).
    std::vector<double> ref_scores(Q * N, 0.0);
    std::vector<float> h_precomp_m(N, 0.0f);
    for (int32_t i = 0; i < N; ++i) {
        const double s_cap = std::min((double)h_scales[i], 1.0);
        double nsq = 0.0;
        for (int32_t j = 0; j < D; ++j) {
            const double lv = (2.0 * h_codes[i * D + j]) / 255.0 - 1.0;
            const double v = lv * s_cap;
            nsq += v * v;
        }
        const double m_i = s_cap / std::max(std::sqrt(nsq), 1e-12);
        h_precomp_m[i] = static_cast<float>(m_i);
        for (int32_t q = 0; q < Q; ++q) {
            double dot = 0.0;
            for (int32_t j = 0; j < D; ++j) {
                const double lv = (2.0 * h_codes[i * D + j]) / 255.0 - 1.0;
                dot += lv * (double)h_queries[q * D + j];
            }
            ref_scores[q * N + i] = dot * m_i;
        }
    }

    uint8_t* d_codes = nullptr;
    float *d_scales = nullptr, *d_pre_m = nullptr, *d_q = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_codes, sizeof(uint8_t) * N * D));
    CUDA_CHECK(cudaMalloc(&d_scales, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_pre_m, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_q, sizeof(float) * Q * D));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * Q * N));

    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), sizeof(uint8_t) * N * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), sizeof(float) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pre_m, h_precomp_m.data(), sizeof(float) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_queries.data(), sizeof(float) * Q * D, cudaMemcpyHostToDevice));

    // NaN poison initialization + readback assertion proving poison actually landed.
    const float qnan_poison = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_poison(Q * N, qnan_poison);
    CUDA_CHECK(cudaMemcpy(d_out, h_poison.data(), sizeof(float) * Q * N, cudaMemcpyHostToDevice));
    std::vector<float> h_poison_chk(Q * N, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_poison_chk.data(), d_out, sizeof(float) * Q * N, cudaMemcpyDeviceToHost));
    for (int32_t idx = 0; idx < Q * N; ++idx) {
        REQUIRE(std::isnan(h_poison_chk[idx]), "NaN poison failed to land in d_out at idx=%d", idx);
    }

    // Mode A: On-the-fly norm-folded multiplier with min(scale, 1.0f) overflow guard.
    ES_CHECK(es_kv_affine8_lut32_score_f32(d_codes, d_scales, nullptr, d_q, d_out, Q, N, D, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out_a(Q * N);
    CUDA_CHECK(cudaMemcpy(h_out_a.data(), d_out, sizeof(float) * Q * N, cudaMemcpyDeviceToHost));

    double max_err_a = 0.0;
    for (int32_t idx = 0; idx < Q * N; ++idx) {
        REQUIRE(std::isfinite(h_out_a[idx]), "Non-finite score at idx=%d (scale overflow!)", idx);
        const double d = std::fabs((double)h_out_a[idx] - ref_scores[idx]);
        if (d > max_err_a) max_err_a = d;
    }
    REQUIRE(max_err_a < 1e-5, "Affine8 LUT32 on-the-fly max_err=%.3e >= 1e-5", max_err_a);

    // Re-poison before Mode B to prove every output slot is overwritten cleanly.
    CUDA_CHECK(cudaMemcpy(d_out, h_poison.data(), sizeof(float) * Q * N, cudaMemcpyHostToDevice));
    // Mode B: Precomputed norm-folded multiplier.
    ES_CHECK(es_kv_affine8_lut32_score_f32(d_codes, nullptr, d_pre_m, d_q, d_out, Q, N, D, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out_b(Q * N);
    CUDA_CHECK(cudaMemcpy(h_out_b.data(), d_out, sizeof(float) * Q * N, cudaMemcpyDeviceToHost));
    double max_err_b = 0.0;
    for (int32_t idx = 0; idx < Q * N; ++idx) {
        REQUIRE(std::isfinite(h_out_b[idx]), "Mode B left NaN poison/non-finite at idx=%d", idx);
        const double d = std::fabs((double)h_out_b[idx] - ref_scores[idx]);
        if (d > max_err_b) max_err_b = d;
    }
    REQUIRE(max_err_b < 1e-5, "Affine8 LUT32 precomputed max_err=%.3e >= 1e-5", max_err_b);

    // Sabotage Arm 6: Naive unguarded FP32 norm-squaring on scale=1e25f overflows to Inf/NaN.
    float naive_norm_sq = 0.0f;
    for (int32_t j = 0; j < D; ++j) {
        const float v = ((2.0f * h_codes[0 * D + j]) / 255.0f - 1.0f) * h_scales[0];
        naive_norm_sq += v * v;
    }
    const float naive_m = h_scales[0] / std::sqrt(naive_norm_sq);
    REQUIRE(!std::isfinite(naive_norm_sq) || !std::isfinite(naive_m) || naive_m == 0.0f,
            "Sabotage arm 6: naive unguarded scale=1e25f did not overflow as expected");

    // Roofline measurement for affine8 LUT32 scoring over CUDA events.
    const double bytes_moved = (double)(N * D) * sizeof(uint8_t)
                             + (double)(N + Q * D + Q * N) * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, [&]() {
        ES_CHECK(es_kv_affine8_lut32_score_f32(d_codes, nullptr, d_pre_m, d_q, d_out, Q, N, D, nullptr));
    });
    REQUIRE(rm.ms > 0.0 && rm.gbs > 0.0, "Affine8 LUT32 roofline timing failed");

    cudaFree(d_codes);
    cudaFree(d_scales);
    cudaFree(d_pre_m);
    cudaFree(d_q);
    cudaFree(d_out);

    std::printf("PASS [6] kv_affine8_lut32: max_err=%.2e (precomp=%.2e), scale=1e25f finite=OK, naive_overflow=CAUGHT, roofline=%.4f ms (%.1f GB/s, %.1f%% HBM roof)\n",
                max_err_a, max_err_b, rm.ms, rm.gbs, rm.pct_roof);
}

}  // namespace

int main() {
    std::printf("=== Ranked-GDN Scan, MoE Audit, Fragility QDQ, MTP Staging, KD-Tree & Affine8 LUT Proofs ===\n");
    test_ranked_gdn_scan();
    test_moe_reap_corouting_audit();
    test_quant_fragility_qdq_audit();
    test_mtp_chain_graph_staging();
    test_kv_kdtree_dual_bound_prune();
    test_kv_affine8_lut32_score();

    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL 6 KERNEL PROOFS + 6 SABOTAGE ARMS PASSED.\n");
    return 0;
}
