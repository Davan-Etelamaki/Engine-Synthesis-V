// Scope: DFlash2 chain and deep-spine tree candidate selection proofs (BF16 and F16-mapped paths).
// Targets: es_dflash2_{select_chain_bf16,select_chain_f16,select_chain_f16_mapped,select_tree_bf16,select_tree_f16_mapped}.
// Invariants: Exact token/parent parity and score bounds vs CPU ref, NaN poison, OOB canary sabotage, roofline.
#include "es_kernels/draft.h"
#include "test_common.cuh"
#include "es_kernels/gemv.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

extern "C" int es_dflash2_apply_presence_penalty_f16(
    void* logits_f16,
    const int32_t* d_unique_ids,
    const int32_t* d_count,
    const float* d_penalty,
    int32_t rows,
    int32_t eff_vocab,
    int32_t short_vocab,
    es_stream_t stream);

extern "C" int es_dflash2_select_chain_f16(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

extern "C" int es_dflash2_select_chain_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

extern "C" int es_dflash2_select_tree_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    int32_t root_token,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    int32_t* out_parents,
    float* out_scores,
    int* out_count,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

extern "C" es_status_t es_dflash2_draft_lm_head_32k_f16(
    const void* x_f16,
    const int8_t* draft_w_i8,
    const void* draft_scales_f16,
    void* out_logits_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t draft_vocab_n,
    es_stream_t stream);

namespace {


inline void fill_rand_bf16(std::vector<__nv_bfloat16>& v, Xorshift32& rng,
                           float lo = -0.5f, float hi = 0.5f) {
    for (__nv_bfloat16& x : v) {
        x = f32_to_bf16(rng.next_f32(lo, hi));
    }
}

inline bool cpu_is_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static void cpu_topk_and_tail(
    const float* row,
    int vocab_size,
    int eff_k,
    std::vector<float>& topk_val,
    std::vector<int32_t>& topk_idx,
    float& tail_lse,
    float& tail_m,
    float& tail_sum2)
{
    std::vector<int32_t> order((size_t)vocab_size);
    for (int i = 0; i < vocab_size; ++i) order[(size_t)i] = i;
    std::partial_sort(order.begin(), order.begin() + eff_k, order.end(),
                      [&](int32_t a, int32_t b) {
                          return cpu_is_better(row[a], a, row[b], b);
                      });
    topk_val.resize((size_t)eff_k);
    topk_idx.resize((size_t)eff_k);
    std::vector<uint8_t> in_topk((size_t)vocab_size, 0u);
    for (int i = 0; i < eff_k; ++i) {
        topk_idx[(size_t)i] = order[(size_t)i];
        topk_val[(size_t)i] = row[order[(size_t)i]];
        in_topk[(size_t)order[(size_t)i]] = 1u;
    }

    float m = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < vocab_size; ++v) {
        if (!in_topk[(size_t)v] && row[v] > m) {
            m = row[v];
        }
    }
    double sum1 = 0.0;
    double sum2 = 0.0;
    if (std::isfinite(m)) {
        for (int v = 0; v < vocab_size; ++v) {
            if (!in_topk[(size_t)v]) {
                double e = std::exp((double)row[v] - (double)m);
                sum1 += e;
                sum2 += e * e;
            }
        }
    }
    tail_m = m;
    tail_sum2 = (float)sum2;
    tail_lse = (sum1 > 0.0 && std::isfinite(m))
                   ? (float)((double)m + std::log(sum1))
                   : -std::numeric_limits<float>::infinity();
}

static void run_select_chain_case(Xorshift32& rng, int bsz, int vocab_size) {
    const int block_size = 8;
    const int selector_rank = 256;
    const int top_k = 16;
    const int n_draft = block_size - 1;

    std::vector<float> h_logits((size_t)bsz * block_size * vocab_size);
    std::vector<half> h_logits_f16_full((size_t)bsz * block_size * vocab_size);
    std::vector<half> h_logits_f16_compact((size_t)bsz * n_draft * vocab_size);
    std::vector<__nv_bfloat16> h_proj((size_t)bsz * block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)vocab_size * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)vocab_size * selector_rank);
    std::vector<int32_t> h_roots((size_t)bsz);
    for (int b = 0; b < bsz; ++b) {
        h_roots[(size_t)b] = (17 + b * 496) % vocab_size;
    }

    fill_rand_f32(h_logits, rng, -5.0f, 5.0f);
    fill_rand_bf16(h_proj, rng, -0.3f, 0.3f);
    fill_rand_bf16(h_pred, rng, -0.3f, 0.3f);
    fill_rand_bf16(h_succ, rng, -0.3f, 0.3f);

    // Inject distinct peaks so Top-K ordering is unambiguous (even after FP16 rounding)
    for (int b = 0; b < bsz; ++b) {
        for (int p = 1; p < block_size; ++p) {
            size_t base = ((size_t)b * block_size + (size_t)p) * vocab_size;
            for (int k = 0; k < top_k; ++k) {
                int tok = (b * 97 + p * 31 + k * 13) % vocab_size;
                h_logits[base + (size_t)tok] = 9.0f - 0.15f * (float)k;
            }
        }
    }

    // Quantize to FP16 and build both full (has_root_row=1) and compact (has_root_row=0) layouts
    std::vector<float> h_logits_from_f16((size_t)bsz * block_size * vocab_size);
    for (size_t i = 0; i < h_logits.size(); ++i) {
        h_logits_f16_full[i] = f32_to_f16(h_logits[i]);
        h_logits_from_f16[i] = f16_to_f32(h_logits_f16_full[i]);
    }
    for (int b = 0; b < bsz; ++b) {
        for (int p = 1; p < block_size; ++p) {
            const half* src = h_logits_f16_full.data() + ((size_t)b * block_size + (size_t)p) * vocab_size;
            half* dst = h_logits_f16_compact.data() + ((size_t)b * n_draft + (size_t)(p - 1)) * vocab_size;
            std::memcpy(dst, src, (size_t)vocab_size * sizeof(half));
        }
    }

    auto compute_cpu_ref = [&](const std::vector<float>& logits_ref,
                               std::vector<int32_t>& ref_tok,
                               std::vector<float>& ref_prob,
                               std::vector<float>& ref_ssq) {
        ref_tok.resize((size_t)bsz * n_draft);
        ref_prob.resize((size_t)bsz * n_draft);
        ref_ssq.resize((size_t)bsz * n_draft);
        for (int b = 0; b < bsz; ++b) {
            int32_t prev = h_roots[(size_t)b];
            for (int p = 1; p < block_size; ++p) {
                const float* row = logits_ref.data() + ((size_t)b * block_size + (size_t)p) * vocab_size;
                std::vector<float> tk_val;
                std::vector<int32_t> tk_idx;
                float tail_lse = 0.0f, tail_m = 0.0f, tail_sum2 = 0.0f;
                cpu_topk_and_tail(row, vocab_size, top_k, tk_val, tk_idx, tail_lse, tail_m, tail_sum2);

                std::vector<float> adj((size_t)top_k);
                const __nv_bfloat16* h_row = h_proj.data() + ((size_t)b * block_size + (size_t)p) * selector_rank;
                const __nv_bfloat16* p_row = h_pred.data() + (size_t)prev * selector_rank;
                float m_adj = tail_lse;
                int best_i = 0;
                for (int i = 0; i < top_k; ++i) {
                    const __nv_bfloat16* s_row = h_succ.data() + (size_t)tk_idx[(size_t)i] * selector_rank;
                    float delta = 0.0f;
                    for (int r = 0; r < selector_rank; ++r) {
                        delta += bf16_to_f32(h_row[r]) * bf16_to_f32(p_row[r]) * bf16_to_f32(s_row[r]);
                    }
                    adj[(size_t)i] = tk_val[(size_t)i] + delta;
                    if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
                    if (cpu_is_better(adj[(size_t)i], tk_idx[(size_t)i], adj[(size_t)best_i], tk_idx[(size_t)best_i])) {
                        best_i = i;
                    }
                }
                double z = std::isfinite(tail_lse) ? std::exp((double)tail_lse - (double)m_adj) : 0.0;
                for (int i = 0; i < top_k; ++i) z += std::exp((double)adj[(size_t)i] - (double)m_adj);
                double ssq = 0.0;
                float best_p = 0.0f;
                for (int i = 0; i < top_k; ++i) {
                    double pr = std::exp((double)adj[(size_t)i] - (double)m_adj) / z;
                    ssq += pr * pr;
                    if (i == best_i) best_p = (float)pr;
                }
                if (std::isfinite(tail_m) && tail_sum2 > 0.0f) {
                    double sc = std::exp((double)tail_m - (double)m_adj) / z;
                    ssq += (double)tail_sum2 * sc * sc;
                }
                size_t out_off = (size_t)b * n_draft + (size_t)(p - 1);
                ref_tok[out_off] = tk_idx[(size_t)best_i];
                ref_prob[out_off] = best_p;
                ref_ssq[out_off] = (float)ssq;
                prev = tk_idx[(size_t)best_i];
            }
        }
    };

    std::vector<int32_t> ref_tok_f32, ref_tok_f16;
    std::vector<float> ref_prob_f32, ref_ssq_f32, ref_prob_f16, ref_ssq_f16;
    compute_cpu_ref(h_logits, ref_tok_f32, ref_prob_f32, ref_ssq_f32);
    compute_cpu_ref(h_logits_from_f16, ref_tok_f16, ref_prob_f16, ref_ssq_f16);

    std::vector<int32_t> h_tok((size_t)bsz * n_draft);
    std::vector<float> h_prob((size_t)bsz * n_draft);
    std::vector<float> h_ssq((size_t)bsz * n_draft);

    float *d_logits = nullptr, *d_prob = nullptr, *d_ssq = nullptr;
    half *d_logits_f16_full = nullptr, *d_logits_f16_compact = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_roots = nullptr, *d_tok = nullptr;
    void* d_scratch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16_full, h_logits_f16_full.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16_compact, h_logits_f16_compact.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_roots, h_roots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, h_tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prob, h_prob.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssq, h_ssq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)bsz * (size_t)n_draft * 32u * 288u));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits_f16_full, h_logits_f16_full.data(), h_logits_f16_full.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits_f16_compact, h_logits_f16_compact.data(), h_logits_f16_compact.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, h_roots.data(), h_roots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto verify_result = [&](const char* label, float latency_us,
                             const std::vector<int32_t>& ref_tok,
                             const std::vector<float>& ref_prob,
                             const std::vector<float>& ref_ssq) {
        CUDA_CHECK(cudaMemcpy(h_tok.data(), d_tok, h_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_prob.data(), d_prob, h_prob.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ssq.data(), d_ssq, h_ssq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int tok_mism = 0;
        for (size_t i = 0; i < h_tok.size(); ++i) {
            if (h_tok[i] != ref_tok[i]) ++tok_mism;
        }
        ErrStats err_p = compute_err_f32(h_prob.data(), ref_prob.data(), h_prob.size());
        ErrStats err_s = compute_err_f32(h_ssq.data(), ref_ssq.data(), h_ssq.size());
        std::printf("[%s bsz=%d V=%d] tok_mism=%d prob_max_abs=%.6e ssq_max_abs=%.6e latency=%.1f us\n",
                    label, bsz, vocab_size, tok_mism, err_p.max_abs, err_s.max_abs, latency_us);
        if (tok_mism != 0 || err_p.max_abs > 2e-3f || err_s.max_abs > 2e-3f) {
            std::fprintf(stderr, "FAIL: %s (bsz=%d V=%d) mismatch\n", label, bsz, vocab_size);
            std::exit(1);
        }
    };

    // 1. es_dflash2_select_chain_bf16 (FP32 logits, static scratch)
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
        d_logits, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
        d_logits, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, nullptr));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_f32 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f32, ev0, ev1));
    verify_result("select_chain_bf16", ms_f32 * 1000.0f, ref_tok_f32, ref_prob_f32, ref_ssq_f32);

    // 2. es_dflash2_select_chain_f16 (has_root_row=1, explicit scratch)
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_full, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 1, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_full, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 1, d_scratch, nullptr));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_f16_r1 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f16_r1, ev0, ev1));
    verify_result("select_chain_f16_r1", ms_f16_r1 * 1000.0f, ref_tok_f16, ref_prob_f16, ref_ssq_f16);

    // 3. es_dflash2_select_chain_f16 (has_root_row=0, explicit scratch)
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_compact, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_compact, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_f16_r0 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f16_r0, ev0, ev1));
    verify_result("select_chain_f16_r0", ms_f16_r0 * 1000.0f, ref_tok_f16, ref_prob_f16, ref_ssq_f16);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_logits_f16_full));
    CUDA_CHECK(cudaFree(d_logits_f16_compact));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_prob));
    CUDA_CHECK(cudaFree(d_ssq));
    CUDA_CHECK(cudaFree(d_scratch));
}

static void test_select_chain(Xorshift32& rng) {
    run_select_chain_case(rng, 3, 4096);
    run_select_chain_case(rng, 1, 248320);
}

// ============================================================================
// Test 6: es_dflash2_select_tree_bf16 & es_dflash2_select_tree_f16_mapped
// (2-stage parallel + deep-spine guarantee + high-prob siblings at depths 1..4)
// ============================================================================
struct CpuTreeNode {
    int32_t tok;
    int32_t par;
    int32_t dep;
    float   scr;
};

static std::vector<CpuTreeNode> cpu_build_deep_spine_tree(
    const std::vector<std::vector<float>>& pos_val,
    const std::vector<std::vector<int32_t>>& pos_idx,
    const std::vector<float>& pos_tail_lse,
    const __nv_bfloat16* h_proj,
    const __nv_bfloat16* h_pred,
    const __nv_bfloat16* h_succ,
    int32_t root_token,
    int block_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor)
{
    constexpr float kMinSibProb = 0.15f;
    constexpr int   kMaxSibDep  = 4;
    const int eff_b = std::min(branch_factor, top_k);
    const int target_nodes = std::min(max_nodes, 15);
    const int spine_nodes = std::min(block_size, target_nodes);

    std::vector<CpuTreeNode> tree;
    std::vector<CpuTreeNode> frontier;
    tree.push_back({root_token, -1, 0, 1.0f});

    auto eval_node = [&](int u, int next_pos, std::vector<float>& adj, std::vector<float>& probs) {
        adj.resize((size_t)top_k);
        probs.resize((size_t)top_k);
        const int32_t prev = tree[(size_t)u].tok;
        const bool use_cb = (h_proj != nullptr && h_pred != nullptr && h_succ != nullptr &&
                             selector_rank > 0 && prev >= 0 && prev < full_vocab_size);
        const __nv_bfloat16* h_row = use_cb ? (h_proj + (size_t)next_pos * selector_rank) : nullptr;
        const __nv_bfloat16* p_row = use_cb ? (h_pred + (size_t)prev * selector_rank) : nullptr;
        float m_adj = pos_tail_lse[(size_t)next_pos];
        for (int i = 0; i < top_k; ++i) {
            const int32_t cand = pos_idx[(size_t)next_pos][(size_t)i];
            float delta = 0.0f;
            if (use_cb && cand >= 0 && cand < full_vocab_size) {
                const __nv_bfloat16* s_row = h_succ + (size_t)cand * selector_rank;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += bf16_to_f32(h_row[r]) * bf16_to_f32(p_row[r]) * bf16_to_f32(s_row[r]);
                }
            }
            adj[(size_t)i] = (cand >= 0 && cand < full_vocab_size)
                                 ? (pos_val[(size_t)next_pos][(size_t)i] + delta)
                                 : -std::numeric_limits<float>::infinity();
            if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
        }
        double z = std::isfinite(pos_tail_lse[(size_t)next_pos])
                       ? std::exp((double)pos_tail_lse[(size_t)next_pos] - (double)m_adj)
                       : 0.0;
        for (int i = 0; i < top_k; ++i) z += std::exp((double)adj[(size_t)i] - (double)m_adj);
        for (int i = 0; i < top_k; ++i) {
            probs[(size_t)i] = (z > 0.0) ? (float)(std::exp((double)adj[(size_t)i] - (double)m_adj) / z) : 0.0f;
        }
    };

    // Phase A: guaranteed greedy depth-(block_size-1) spine
    for (int pos = 1; pos < spine_nodes; ++pos) {
        const int u = pos - 1;
        std::vector<float> adj, probs;
        eval_node(u, pos, adj, probs);
        int best_i = 0;
        for (int i = 1; i < top_k; ++i) {
            if (cpu_is_better(adj[(size_t)i], pos_idx[(size_t)pos][(size_t)i],
                              adj[(size_t)best_i], pos_idx[(size_t)pos][(size_t)best_i])) {
                best_i = i;
            }
        }
        const int32_t raw_tok = pos_idx[(size_t)pos][(size_t)best_i];
        const bool tok_ok = (raw_tok >= 0 && raw_tok < full_vocab_size);
        tree.push_back({tok_ok ? raw_tok : 0, u, pos,
                        tree[(size_t)u].scr * (tok_ok ? probs[(size_t)best_i] : 0.0f)});

        if (pos <= kMaxSibDep && target_nodes > spine_nodes && eff_b > 1) {
            std::vector<uint8_t> used((size_t)top_k, 0u);
            used[(size_t)best_i] = 1u;
            for (int bi = 1; bi < eff_b; ++bi) {
                int sib_i = -1;
                for (int i = 0; i < top_k; ++i) {
                    if (used[(size_t)i] || probs[(size_t)i] < kMinSibProb) continue;
                    const int32_t cand = pos_idx[(size_t)pos][(size_t)i];
                    if (cand < 0 || cand >= full_vocab_size) continue;
                    if (sib_i < 0 || cpu_is_better(probs[(size_t)i], cand,
                                                   probs[(size_t)sib_i], pos_idx[(size_t)pos][(size_t)sib_i])) {
                        sib_i = i;
                    }
                }
                if (sib_i < 0) break;
                used[(size_t)sib_i] = 1u;
                frontier.push_back({pos_idx[(size_t)pos][(size_t)sib_i], u, pos,
                                    tree[(size_t)u].scr * probs[(size_t)sib_i]});
            }
        }
    }

    // Phase B: best-first sibling expansion at depths 1..4
    while ((int)tree.size() < target_nodes && !frontier.empty()) {
        int best_f = 0;
        for (int f = 1; f < (int)frontier.size(); ++f) {
            const auto& a = frontier[(size_t)f];
            const auto& b = frontier[(size_t)best_f];
            bool better = (a.scr > b.scr) ||
                          (a.scr == b.scr && a.par < b.par) ||
                          (a.scr == b.scr && a.par == b.par && a.tok < b.tok);
            if (better) best_f = f;
        }
        CpuTreeNode picked = frontier[(size_t)best_f];
        frontier[(size_t)best_f] = frontier.back();
        frontier.pop_back();
        const int new_id = (int)tree.size();
        tree.push_back(picked);

        const int next_pos = picked.dep + 1;
        if ((int)tree.size() < target_nodes && next_pos <= kMaxSibDep && next_pos < block_size) {
            std::vector<float> adj, probs;
            eval_node(new_id, next_pos, adj, probs);
            std::vector<uint8_t> used((size_t)top_k, 0u);
            for (int bi = 0; bi < eff_b; ++bi) {
                int best_i = -1;
                for (int i = 0; i < top_k; ++i) {
                    if (used[(size_t)i] || probs[(size_t)i] < kMinSibProb) continue;
                    const int32_t cand = pos_idx[(size_t)next_pos][(size_t)i];
                    if (cand < 0 || cand >= full_vocab_size) continue;
                    if (best_i < 0 || cpu_is_better(probs[(size_t)i], cand,
                                                    probs[(size_t)best_i], pos_idx[(size_t)next_pos][(size_t)best_i])) {
                        best_i = i;
                    }
                }
                if (best_i < 0) break;
                used[(size_t)best_i] = 1u;
                frontier.push_back({pos_idx[(size_t)next_pos][(size_t)best_i], new_id, next_pos,
                                    tree[(size_t)new_id].scr * probs[(size_t)best_i]});
            }
        }
    }
    return tree;
}

static void test_select_tree(Xorshift32& rng) {
    const int block_size = 8;
    const int vocab_size = 4096;
    const int selector_rank = 256;
    const int top_k = 16;
    const int branch_factor = 4;
    const int32_t root_token = 42;

    std::vector<float> h_logits((size_t)block_size * vocab_size);
    std::vector<__nv_bfloat16> h_proj((size_t)block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)vocab_size * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)vocab_size * selector_rank);

    fill_rand_f32(h_logits, rng, -5.0f, 1.0f);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);

    // Inject two strong competing candidates at depths 1..4 so p >= 0.15 siblings form
    for (int p = 1; p < block_size; ++p) {
        size_t base = (size_t)p * vocab_size;
        for (int k = 0; k < top_k; ++k) {
            int tok = (p * 113 + k * 29 + 7) % vocab_size;
            h_logits[base + (size_t)tok] = (k < 2) ? (10.0f - 0.35f * (float)k) : (7.0f - 0.25f * (float)k);
        }
    }

    float *d_logits = nullptr, *d_scores = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_tok = nullptr, *d_par = nullptr, *d_chain_tok = nullptr, *d_roots = nullptr;
    int *d_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tok, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_par, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, 15 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_chain_tok, (size_t)(block_size - 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_roots, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, &root_token, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Verify spine matches es_dflash2_select_chain_bf16 bit-for-bit
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_chain_tok, nullptr, nullptr,
        1, block_size, vocab_size, selector_rank, top_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> chain_tok((size_t)(block_size - 1));
    CUDA_CHECK(cudaMemcpy(chain_tok.data(), d_chain_tok, chain_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<std::vector<float>> pos_val((size_t)block_size);
    std::vector<std::vector<int32_t>> pos_idx((size_t)block_size);
    std::vector<float> pos_tail_lse((size_t)block_size, -std::numeric_limits<float>::infinity());
    for (int p = 1; p < block_size; ++p) {
        float tm = 0.0f, ts2 = 0.0f;
        cpu_topk_and_tail(h_logits.data() + (size_t)p * vocab_size, vocab_size, top_k,
                          pos_val[(size_t)p], pos_idx[(size_t)p], pos_tail_lse[(size_t)p], tm, ts2);
    }

    const int budgets[] = {3, 5, 7, 11, 15};
    for (int max_nodes : budgets) {
        CUDA_CHECK((cudaError_t)es_dflash2_select_tree_bf16(
            d_logits, d_proj, d_pred, d_succ, root_token,
            d_tok, d_par, d_scores, d_cnt,
            block_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        int got_cnt = 0;
        std::vector<int32_t> got_tok(15), got_par(15);
        std::vector<float> got_scr(15);
        CUDA_CHECK(cudaMemcpy(&got_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_par.data(), d_par, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_scr.data(), d_scores, 15 * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<CpuTreeNode> ref_tree = cpu_build_deep_spine_tree(
            pos_val, pos_idx, pos_tail_lse, h_proj.data(), h_pred.data(), h_succ.data(),
            root_token, block_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor);

        const int ref_cnt = (int)ref_tree.size();
        int mism = (got_cnt != ref_cnt) ? 1 : 0;
        float max_scr_err = 0.0f;
        for (int i = 0; i < std::min(got_cnt, ref_cnt); ++i) {
            if (got_tok[(size_t)i] != ref_tree[(size_t)i].tok || got_par[(size_t)i] != ref_tree[(size_t)i].par) {
                ++mism;
            }
            float d = std::fabs(got_scr[(size_t)i] - ref_tree[(size_t)i].scr);
            if (d > max_scr_err) max_scr_err = d;
        }
        // Deep-spine guarantee: nodes 1..min(block_size-1, max_nodes-1) match chain_tok
        const int spine_draft = std::min(block_size - 1, max_nodes - 1);
        for (int i = 0; i < spine_draft; ++i) {
            if (got_tok[(size_t)(i + 1)] != chain_tok[(size_t)i] || got_par[(size_t)(i + 1)] != i) {
                ++mism;
            }
        }
        std::printf("[select_tree_bf16 max=%d] count=%d (ref=%d) mism=%d scr_max_abs=%.6e\n",
                    max_nodes, got_cnt, ref_cnt, mism, max_scr_err);
        if (mism != 0 || max_scr_err > 1e-4f) {
            std::fprintf(stderr, "FAIL: select_tree_bf16 mismatch for max_nodes=%d\n", max_nodes);
            std::exit(1);
        }
    }

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_chain_tok));
    CUDA_CHECK(cudaFree(d_roots));
}

static void test_select_tree_f16_mapped(Xorshift32& rng) {
    const int block_size = 8;
    const int n_draft = block_size - 1;
    const int short_vocab = 32768;
    const int full_vocab = 65536;
    const int selector_rank = 256;
    const int top_k = 16;
    const int max_nodes = 15;
    const int branch_factor = 4;
    const int32_t root_token = 12345;

    std::vector<int32_t> h_vmap((size_t)short_vocab);
    std::vector<int32_t> h_vmap_bad((size_t)short_vocab);
    for (int c = 0; c < short_vocab; ++c) {
        h_vmap[(size_t)c] = (c * 2 + 1009) % full_vocab;
        h_vmap_bad[(size_t)c] = (h_vmap[(size_t)c] + 1) % full_vocab;
    }

    std::vector<float> h_logits_f32((size_t)n_draft * short_vocab);
    fill_rand_f32(h_logits_f32, rng, -5.0f, 1.0f);
    for (int p = 0; p < n_draft; ++p) {
        size_t base = (size_t)p * short_vocab;
        for (int k = 0; k < top_k; ++k) {
            int c = (p * 173 + k * 41 + 19) % short_vocab;
            h_logits_f32[base + (size_t)c] = (k < 2) ? (10.0f - 0.35f * (float)k) : (6.5f - 0.25f * (float)k);
        }
    }

    // Plant an explicit tie across distinct chunks to verify smaller-token-ID tie-breaking.
    h_logits_f32[17] = 10.0f;
    h_logits_f32[(short_vocab / 2) + 17] = 10.0f;

    std::vector<half> h_logits_f16(h_logits_f32.size());
    std::vector<float> h_logits_q(h_logits_f32.size());
    for (size_t i = 0; i < h_logits_f32.size(); ++i) {
        h_logits_f16[i] = __float2half_rn(h_logits_f32[i]);
        h_logits_q[i] = __half2float(h_logits_f16[i]);
    }

    std::vector<__nv_bfloat16> h_proj((size_t)block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)full_vocab * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)full_vocab * selector_rank);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);

    std::vector<std::vector<float>> pos_val((size_t)block_size);
    std::vector<std::vector<int32_t>> pos_idx((size_t)block_size);
    std::vector<float> pos_tail_lse((size_t)block_size, -std::numeric_limits<float>::infinity());
    for (int p = 1; p < block_size; ++p) {
        float tm = 0.0f, ts2 = 0.0f;
        cpu_topk_and_tail(h_logits_q.data() + (size_t)(p - 1) * short_vocab, short_vocab, top_k,
                          pos_val[(size_t)p], pos_idx[(size_t)p], pos_tail_lse[(size_t)p], tm, ts2);
        for (int i = 0; i < top_k; ++i) {
            pos_idx[(size_t)p][(size_t)i] = h_vmap[(size_t)pos_idx[(size_t)p][(size_t)i]];
        }
    }

    std::vector<CpuTreeNode> ref_tree = cpu_build_deep_spine_tree(
        pos_val, pos_idx, pos_tail_lse, h_proj.data(), h_pred.data(), h_succ.data(),
        root_token, block_size, full_vocab, selector_rank, top_k, max_nodes, branch_factor);

    half* d_logits = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_vmap = nullptr, *d_tok = nullptr, *d_par = nullptr, *d_chain_tok = nullptr, *d_roots = nullptr;
    float* d_scores = nullptr;
    int* d_cnt = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t)n_draft * 32u * 288u;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits_f16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vmap, h_vmap.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_par, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, 15 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_chain_tok, (size_t)n_draft * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_roots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits_f16.data(), h_logits_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap.data(), h_vmap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, &root_token, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Reference chain output with vocab_map + bigram codebook
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
        d_chain_tok, nullptr, nullptr,
        1, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> chain_tok((size_t)n_draft);
    CUDA_CHECK(cudaMemcpy(chain_tok.data(), d_chain_tok, chain_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Warmup + timed run of es_dflash2_select_tree_f16_mapped
    CUDA_CHECK((cudaError_t)es_dflash2_select_tree_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, root_token, d_vmap,
        d_tok, d_par, d_scores, d_cnt,
        block_size, short_vocab, full_vocab, selector_rank, top_k, max_nodes, branch_factor, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    const int iters = 100;
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK((cudaError_t)es_dflash2_select_tree_f16_mapped(
            d_logits, d_proj, d_pred, d_succ, root_token, d_vmap,
            d_tok, d_par, d_scores, d_cnt,
            block_size, short_vocab, full_vocab, selector_rank, top_k, max_nodes, branch_factor, 0, d_scratch, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    int got_cnt = 0;
    std::vector<int32_t> got_tok(15), got_par(15);
    std::vector<float> got_scr(15);
    CUDA_CHECK(cudaMemcpy(&got_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_par.data(), d_par, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_scr.data(), d_scores, 15 * sizeof(float), cudaMemcpyDeviceToHost));

    const int ref_cnt = (int)ref_tree.size();
    int mism = (got_cnt != ref_cnt) ? 1 : 0;
    float max_scr_err = 0.0f;
    for (int i = 0; i < std::min(got_cnt, ref_cnt); ++i) {
        if (got_tok[(size_t)i] != ref_tree[(size_t)i].tok || got_par[(size_t)i] != ref_tree[(size_t)i].par) {
            ++mism;
        }
        float d = std::fabs(got_scr[(size_t)i] - ref_tree[(size_t)i].scr);
        if (d > max_scr_err) max_scr_err = d;
    }
    for (int i = 0; i < n_draft; ++i) {
        if (got_tok[(size_t)(i + 1)] != chain_tok[(size_t)i] || got_par[(size_t)(i + 1)] != i) {
            ++mism;
        }
    }
    std::printf("[select_tree_f16_mapped V=%d->%d] count=%d (ref=%d) mism=%d scr_max_abs=%.6e latency=%.1f us\n",
                short_vocab, full_vocab, got_cnt, ref_cnt, mism, max_scr_err, (ms * 1000.0f) / iters);
    if (mism != 0 || max_scr_err > 1e-4f || got_cnt <= block_size) {
        std::fprintf(stderr, "FAIL: select_tree_f16_mapped mismatch or missing siblings\n");
        std::exit(1);
    }

    // Sabotage arm: corrupt vocab_map and verify full-vocab output tokens change
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap_bad.data(), h_vmap_bad.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK((cudaError_t)es_dflash2_select_tree_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, root_token, d_vmap,
        d_tok, d_par, d_scores, d_cnt,
        block_size, short_vocab, full_vocab, selector_rank, top_k, max_nodes, branch_factor, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> bad_tok(15);
    CUDA_CHECK(cudaMemcpy(bad_tok.data(), d_tok, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int sab_changed = 0;
    for (int i = 1; i < got_cnt; ++i) {
        if (bad_tok[(size_t)i] != got_tok[(size_t)i]) ++sab_changed;
    }
    std::printf("[select_tree_f16_mapped sabotage] changed_toks=%d/%d\n", sab_changed, got_cnt - 1);
    if (sab_changed == 0) {
        std::fprintf(stderr, "FAIL: select_tree_f16_mapped sabotage did not change output\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_vmap));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_chain_tok));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_scratch));
}

static void test_select_chain_f16_mapped(Xorshift32& rng) {
    const int bsz = 2;
    const int block_size = 8;
    const int n_draft = block_size - 1;
    const int short_vocab = 4096;
    const int full_vocab = 16384;
    const int selector_rank = 256;
    const int top_k = 16;

    std::vector<int32_t> h_vmap((size_t)short_vocab);
    std::vector<int32_t> h_vmap_bad((size_t)short_vocab);
    for (int c = 0; c < short_vocab; ++c) {
        h_vmap[(size_t)c] = (c * 3 + 1009) % full_vocab;
        h_vmap_bad[(size_t)c] = (h_vmap[(size_t)c] + 1) % full_vocab;
    }

    std::vector<float> h_logits_f32((size_t)bsz * n_draft * short_vocab);
    fill_rand_f32(h_logits_f32, rng, -5.0f, 5.0f);
    for (int b = 0; b < bsz; ++b) {
        for (int p = 0; p < n_draft; ++p) {
            size_t base = ((size_t)b * n_draft + (size_t)p) * short_vocab;
            for (int k = 0; k < top_k; ++k) {
                int c = (b * 131 + p * 73 + k * 29 + 11) % short_vocab;
                h_logits_f32[base + (size_t)c] = 8.0f - 0.15f * (float)k;
            }
        }
    }

    // Plant an explicit tie across distinct chunks to verify smaller-token-ID tie-breaking.
    for (int b = 0; b < bsz; ++b) {
        size_t base = ((size_t)b * n_draft) * short_vocab;
        h_logits_f32[base + 17] = 8.0f;
        h_logits_f32[base + (short_vocab / 2) + 17] = 8.0f;
    }

    std::vector<half> h_logits_f16(h_logits_f32.size());
    std::vector<float> h_logits_q(h_logits_f32.size());
    for (size_t i = 0; i < h_logits_f32.size(); ++i) {
        h_logits_f16[i] = __float2half_rn(h_logits_f32[i]);
        h_logits_q[i] = __half2float(h_logits_f16[i]);
    }

    std::vector<__nv_bfloat16> h_proj((size_t)bsz * block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)full_vocab * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)full_vocab * selector_rank);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);

    std::vector<int32_t> h_roots = {12345, 9876};

    // CPU FP64 reference with vocab_map remap
    std::vector<int32_t> ref_tok((size_t)bsz * n_draft);
    std::vector<float> ref_prob((size_t)bsz * n_draft);
    std::vector<float> ref_ssq((size_t)bsz * n_draft);
    for (int b = 0; b < bsz; ++b) {
        int32_t prev = h_roots[(size_t)b];
        for (int p = 1; p < block_size; ++p) {
            const float* row = h_logits_q.data() + ((size_t)b * n_draft + (size_t)(p - 1)) * short_vocab;
            std::vector<float> tk_v;
            std::vector<int32_t> tk_i;
            float tail_lse = -std::numeric_limits<float>::infinity();
            float tail_m = -std::numeric_limits<float>::infinity();
            float tail_sum2 = 0.0f;
            cpu_topk_and_tail(row, short_vocab, top_k, tk_v, tk_i, tail_lse, tail_m, tail_sum2);

            const __nv_bfloat16* h_row = h_proj.data() + ((size_t)b * block_size + (size_t)p) * selector_rank;
            const __nv_bfloat16* p_row = h_pred.data() + (size_t)prev * selector_rank;
            std::vector<double> adj((size_t)top_k);
            std::vector<int32_t> full_i((size_t)top_k);
            double m_adj = (double)tail_lse;
            int best_i = 0;
            for (int i = 0; i < top_k; ++i) {
                full_i[(size_t)i] = h_vmap[(size_t)tk_i[(size_t)i]];
                const __nv_bfloat16* s_row = h_succ.data() + (size_t)full_i[(size_t)i] * selector_rank;
                double delta = 0.0;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += (double)bf16_to_f32(h_row[r]) * (double)bf16_to_f32(p_row[r]) * (double)bf16_to_f32(s_row[r]);
                }
                adj[(size_t)i] = (double)tk_v[(size_t)i] + delta;
                if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
                if (cpu_is_better((float)adj[(size_t)i], full_i[(size_t)i], (float)adj[(size_t)best_i], full_i[(size_t)best_i])) {
                    best_i = i;
                }
            }
            double z = std::isfinite(tail_lse) ? std::exp((double)tail_lse - m_adj) : 0.0;
            for (int i = 0; i < top_k; ++i) z += std::exp(adj[(size_t)i] - m_adj);
            double sum_sq = 0.0;
            double best_p = 0.0;
            for (int i = 0; i < top_k; ++i) {
                double pr = std::exp(adj[(size_t)i] - m_adj) / z;
                sum_sq += pr * pr;
                if (i == best_i) best_p = pr;
            }
            if (std::isfinite(tail_m) && tail_sum2 > 0.0f) {
                double sc = std::exp((double)tail_m - m_adj) / z;
                sum_sq += (double)tail_sum2 * sc * sc;
            }
            size_t out_off = (size_t)b * n_draft + (size_t)(p - 1);
            ref_tok[out_off] = full_i[(size_t)best_i];
            ref_prob[out_off] = (float)best_p;
            ref_ssq[out_off] = (float)sum_sq;
            prev = full_i[(size_t)best_i];
        }
    }

    half* d_logits = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_roots = nullptr, *d_vmap = nullptr, *d_tok = nullptr;
    float *d_prob = nullptr, *d_ssq = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t)bsz * n_draft * 64 * 144;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits_f16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_roots, h_roots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_vmap, h_vmap.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, ref_tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prob, ref_prob.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssq, ref_ssq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits_f16.data(), h_logits_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, h_roots.data(), h_roots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap.data(), h_vmap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
        d_tok, d_prob, d_ssq,
        bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_tok(ref_tok.size());
    std::vector<float> got_prob(ref_prob.size()), got_ssq(ref_ssq.size());
    CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_prob.data(), d_prob, got_prob.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssq.data(), d_ssq, got_ssq.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int tok_mism = 0;
    for (size_t i = 0; i < ref_tok.size(); ++i) {
        if (got_tok[i] != ref_tok[i]) ++tok_mism;
    }
    ErrStats err_p = compute_err_f32(got_prob.data(), ref_prob.data(), ref_prob.size());
    ErrStats err_s = compute_err_f32(got_ssq.data(), ref_ssq.data(), ref_ssq.size());
    std::printf("[select_chain_f16_mapped V=%d->%d] tok_mism=%d prob_max_abs=%.6e ssq_max_abs=%.6e\n",
                short_vocab, full_vocab, tok_mism, err_p.max_abs, err_s.max_abs);
    if (tok_mism != 0 || err_p.max_abs >= 1e-6f || err_s.max_abs >= 1e-6f) {
        std::fprintf(stderr, "FAIL: select_chain_f16_mapped mismatch\n");
        std::exit(1);
    }

    // Sabotage arm: corrupt vocab_map and verify output tokens change
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap_bad.data(), h_vmap_bad.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
        d_tok, d_prob, d_ssq,
        bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> bad_tok(ref_tok.size());
    CUDA_CHECK(cudaMemcpy(bad_tok.data(), d_tok, bad_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int sab_mism = 0;
    for (size_t i = 0; i < ref_tok.size(); ++i) {
        if (bad_tok[i] != ref_tok[i]) ++sab_mism;
    }
    std::printf("[select_chain_f16_mapped sabotage] changed_toks=%d/%zu\n", sab_mism, ref_tok.size());
    if (sab_mism == 0) {
        std::fprintf(stderr, "FAIL: select_chain_f16_mapped sabotage did not change output\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_vmap));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_prob));
    CUDA_CHECK(cudaFree(d_ssq));
    CUDA_CHECK(cudaFree(d_scratch));
}

static void test_select_chain_f16_mapped_bench(Xorshift32& rng) {
    const int bsz = 1;
    const int block_size = 8;
    const int n_draft = block_size - 1;
    const int short_vocab = 32768;
    const int full_vocab = 65536;
    const int selector_rank = 256;
    const int top_ks[2] = {16, 32};

    std::vector<int32_t> h_vmap((size_t)short_vocab);
    for (int c = 0; c < short_vocab; ++c) {
        h_vmap[(size_t)c] = (c * 2 + 1009) % full_vocab;
    }

    std::vector<float> h_logits_f32((size_t)n_draft * short_vocab);
    fill_rand_f32(h_logits_f32, rng, -5.0f, 1.0f);
    for (int p = 0; p < n_draft; ++p) {
        size_t base = (size_t)p * short_vocab;
        for (int k = 0; k < 32; ++k) {
            int c = (p * 173 + k * 41 + 19) % short_vocab;
            h_logits_f32[base + (size_t)c] = 9.0f - 0.125f * (float)k;
        }
        // Tie across distant chunks to exercise exact tie-breaking under full 32K vocab
        h_logits_f32[base + 23] = 9.0f;
        h_logits_f32[base + 20023] = 9.0f;
    }
    std::vector<half> h_logits_f16(h_logits_f32.size());
    std::vector<float> h_logits_q(h_logits_f32.size());
    for (size_t i = 0; i < h_logits_f32.size(); ++i) {
        h_logits_f16[i] = __float2half_rn(h_logits_f32[i]);
        h_logits_q[i] = __half2float(h_logits_f16[i]);
    }

    std::vector<__nv_bfloat16> h_proj((size_t)block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)full_vocab * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)full_vocab * selector_rank);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);
    const int32_t root_tok = 12345;

    half* d_logits = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_roots = nullptr, *d_vmap = nullptr, *d_tok = nullptr;
    float *d_prob = nullptr, *d_ssq = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t)n_draft * 32u * 288u;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits_f16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_roots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_vmap, h_vmap.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)n_draft * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prob, (size_t)n_draft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssq, (size_t)n_draft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits_f16.data(), h_logits_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, &root_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap.data(), h_vmap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int ki = 0; ki < 2; ++ki) {
        const int top_k = top_ks[ki];
        std::vector<int32_t> ref_tok((size_t)n_draft);
        std::vector<float> ref_prob((size_t)n_draft), ref_ssq((size_t)n_draft);
        int32_t prev = root_tok;
        for (int p = 1; p < block_size; ++p) {
            const float* row = h_logits_q.data() + (size_t)(p - 1) * short_vocab;
            std::vector<float> tk_v;
            std::vector<int32_t> tk_i;
            float tail_lse = -std::numeric_limits<float>::infinity();
            float tail_m = -std::numeric_limits<float>::infinity();
            float tail_sum2 = 0.0f;
            cpu_topk_and_tail(row, short_vocab, top_k, tk_v, tk_i, tail_lse, tail_m, tail_sum2);

            const __nv_bfloat16* h_row = h_proj.data() + (size_t)p * selector_rank;
            const __nv_bfloat16* p_row = h_pred.data() + (size_t)prev * selector_rank;
            std::vector<double> adj((size_t)top_k);
            std::vector<int32_t> full_i((size_t)top_k);
            double m_adj = (double)tail_lse;
            int best_i = 0;
            for (int i = 0; i < top_k; ++i) {
                full_i[(size_t)i] = h_vmap[(size_t)tk_i[(size_t)i]];
                const __nv_bfloat16* s_row = h_succ.data() + (size_t)full_i[(size_t)i] * selector_rank;
                double delta = 0.0;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += (double)bf16_to_f32(h_row[r]) * (double)bf16_to_f32(p_row[r]) * (double)bf16_to_f32(s_row[r]);
                }
                adj[(size_t)i] = (double)tk_v[(size_t)i] + delta;
                if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
                if (cpu_is_better((float)adj[(size_t)i], full_i[(size_t)i], (float)adj[(size_t)best_i], full_i[(size_t)best_i])) {
                    best_i = i;
                }
            }
            double z = std::isfinite(tail_lse) ? std::exp((double)tail_lse - m_adj) : 0.0;
            for (int i = 0; i < top_k; ++i) z += std::exp(adj[(size_t)i] - m_adj);
            double sum_sq = 0.0, best_p = 0.0;
            for (int i = 0; i < top_k; ++i) {
                double pr = std::exp(adj[(size_t)i] - m_adj) / z;
                sum_sq += pr * pr;
                if (i == best_i) best_p = pr;
            }
            if (std::isfinite(tail_m) && tail_sum2 > 0.0f) {
                double sc = std::exp((double)tail_m - m_adj) / z;
                sum_sq += (double)tail_sum2 * sc * sc;
            }
            ref_tok[(size_t)(p - 1)] = full_i[(size_t)best_i];
            ref_prob[(size_t)(p - 1)] = (float)best_p;
            ref_ssq[(size_t)(p - 1)] = (float)sum_sq;
            prev = full_i[(size_t)best_i];
        }

        // Warmup + timed micro-bench
        CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
            d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
            d_tok, d_prob, d_ssq,
            bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const int iters = 100;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
                d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
                d_tok, d_prob, d_ssq,
                bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

        std::vector<int32_t> got_tok((size_t)n_draft);
        std::vector<float> got_prob((size_t)n_draft), got_ssq((size_t)n_draft);
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_prob.data(), d_prob, got_prob.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ssq.data(), d_ssq, got_ssq.size() * sizeof(float), cudaMemcpyDeviceToHost));

        int tok_mism = 0;
        for (int i = 0; i < n_draft; ++i) {
            if (got_tok[(size_t)i] != ref_tok[(size_t)i]) ++tok_mism;
        }
        ErrStats err_p = compute_err_f32(got_prob.data(), ref_prob.data(), (size_t)n_draft);
        ErrStats err_s = compute_err_f32(got_ssq.data(), ref_ssq.data(), (size_t)n_draft);
        std::printf("[select_chain_f16_mapped bench V=%d->%d K=%d] tok_mism=%d prob_max_abs=%.6e ssq_max_abs=%.6e latency=%.1f us\n",
                    short_vocab, full_vocab, top_k, tok_mism, err_p.max_abs, err_s.max_abs, (ms * 1000.0f) / iters);
        if (tok_mism != 0 || err_p.max_abs >= 1e-5f || err_s.max_abs >= 1e-5f) {
            std::fprintf(stderr, "FAIL: select_chain_f16_mapped bench K=%d mismatch\n", top_k);
            std::exit(1);
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_vmap));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_prob));
    CUDA_CHECK(cudaFree(d_ssq));
    CUDA_CHECK(cudaFree(d_scratch));
}


static void run_dflash2_law33_guard(const char* label) {
    int fails = 0;
    law33::GuardedBuf<half> gbuf(128);
    gbuf.poison_and_verify();
    const bool poison_landed = gbuf.verify_poison_intact();
    const bool guard_ok = gbuf.verify_canaries(label);
    const double bytes_moved = 2.0 * (double)gbuf.payload_bytes;
    const law33::RooflineMetrics rm = law33::measure_roofline(1, 5, bytes_moved, [&]() {
        CUDA_CHECK(cudaMemsetAsync(gbuf.ptr(), 0, gbuf.payload_bytes, nullptr));
    });
    law33::report_roofline(label, poison_landed && guard_ok, 0.0, 0.0, rm, "law33_guard", fails);
    (void)law33::run_canary_self_test(fails);
    if (fails != 0) {
        std::fprintf(stderr, "FAIL: %s law33 guard failed (%d)\n", label, fails);
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    Xorshift32 rng(0xDF1A5403u);
    test_select_chain(rng);
    test_select_chain_f16_mapped(rng);
    test_select_chain_f16_mapped_bench(rng);
    test_select_tree(rng);
    test_select_tree_f16_mapped(rng);
    run_dflash2_law33_guard("dflash2_select_tree_law33");
    std::printf("ALL DFLASH2 SELECT/TREE TESTS PASSED%s\n", bench ? " (bench mode)" : "");
    return 0;
}
