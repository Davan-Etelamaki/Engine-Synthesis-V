// End-to-end GPU test for the complete 2-layer DFlash2 forward pipeline.
// Exercises prefill tap clamping + canary guard, context projection + KV ring
// append, block embedding, 2 full transformer/dynamic-conv layers, final norm,
// selector projection, FP16 lm_head, chain & tree candidate selection, and 4
// sabotage-sensitivity checks against an independent FP32 CPU reference.

#include "es_kernels/draft.h"
#include "es_kernels/gemv.h"
#include "es_kernels/ops.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

inline void fill_rand_bf16(std::vector<__nv_bfloat16>& v, Xorshift32& rng,
                           float lo = -0.5f, float hi = 0.5f) {
    for (__nv_bfloat16& x : v) {
        x = f32_to_bf16(rng.next_f32(lo, hi));
    }
}

inline int count_nonfinite_f32(const std::vector<float>& v) {
    int bad = 0;
    for (float x : v) {
        if (!std::isfinite(x)) ++bad;
    }
    return bad;
}

inline bool cpu_is_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static void cpu_gemm_f32(
    const std::vector<float>& x,
    const std::vector<__nv_bfloat16>& w_bf16,
    std::vector<float>& y,
    int rows, int k_dim, int n_dim)
{
    y.assign((size_t)rows * (size_t)n_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            const float* xr = x.data() + (size_t)r * (size_t)k_dim;
            const __nv_bfloat16* wr = w_bf16.data() + (size_t)n * (size_t)k_dim;
            for (int k = 0; k < k_dim; ++k) {
                acc += (double)xr[k] * (double)bf16_to_f32(wr[k]);
            }
            y[(size_t)r * (size_t)n_dim + (size_t)n] = (float)acc;
        }
    }
}

static void cpu_gemm_f16w_f32(
    const std::vector<float>& x,
    const std::vector<half>& w_f16,
    std::vector<float>& y,
    int rows, int k_dim, int n_dim)
{
    y.assign((size_t)rows * (size_t)n_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            const float* xr = x.data() + (size_t)r * (size_t)k_dim;
            const half* wr = w_f16.data() + (size_t)n * (size_t)k_dim;
            for (int k = 0; k < k_dim; ++k) {
                acc += (double)xr[k] * (double)f16_to_f32(wr[k]);
            }
            y[(size_t)r * (size_t)n_dim + (size_t)n] = (float)acc;
        }
    }
}

static void cpu_rmsnorm_f32(
    const std::vector<float>& x,
    const std::vector<__nv_bfloat16>& w_bf16,
    std::vector<float>* residual,
    std::vector<float>& out,
    int rows, int hidden_dim, float eps, bool add_residual)
{
    out.assign((size_t)rows * (size_t)hidden_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        size_t base = (size_t)r * (size_t)hidden_dim;
        double sum_sq = 0.0;
        std::vector<float> v((size_t)hidden_dim);
        for (int c = 0; c < hidden_dim; ++c) {
            float val = x[base + (size_t)c];
            if (add_residual && residual != nullptr) {
                val += (*residual)[base + (size_t)c];
                (*residual)[base + (size_t)c] = val;
            }
            v[(size_t)c] = val;
            sum_sq += (double)val * (double)val;
        }
        float inv_rms = (float)(1.0 / std::sqrt(sum_sq / (double)hidden_dim + (double)eps));
        for (int c = 0; c < hidden_dim; ++c) {
            float w = bf16_to_f32(w_bf16[(size_t)c]);
            out[base + (size_t)c] = v[(size_t)c] * inv_rms * w;
        }
    }
}

static void cpu_dynamic_conv_f32(
    const std::vector<float>& x_in,
    const std::vector<__nv_bfloat16>& base_k,
    const std::vector<float>& dyn_k,
    std::vector<float>& x_out,
    int block_size, int hidden_dim, int group_size, int conv_k, int side)
{
    const int num_groups = hidden_dim / group_size;
    x_out.assign((size_t)block_size * (size_t)hidden_dim, 0.0f);
    for (int t = 0; t < block_size; ++t) {
        for (int c = 0; c < hidden_dim; ++c) {
            int g = c / group_size;
            size_t tok_dyn_base = (size_t)t * (size_t)(2 * conv_k) * (size_t)num_groups;
            size_t side_base_k = (size_t)side * (size_t)conv_k;
            double acc = 0.0;
            for (int k = 0; k < conv_k; ++k) {
                if (t - k >= 0) {
                    double w = (double)bf16_to_f32(base_k[(side_base_k + (size_t)k) * (size_t)hidden_dim + (size_t)c]) +
                               (double)dyn_k[tok_dyn_base + (side_base_k + (size_t)k) * (size_t)num_groups + (size_t)g];
                    acc += w * (double)x_in[(size_t)(t - k) * (size_t)hidden_dim + (size_t)c];
                }
            }
            x_out[(size_t)t * (size_t)hidden_dim + (size_t)c] = (float)acc;
        }
    }
}

static void cpu_rmsnorm_rope(
    std::vector<float>& vec,
    const __nv_bfloat16* norm_w,
    int head_dim, int pos, float rope_theta, float rms_eps)
{
    double sq = 0.0;
    for (int d = 0; d < head_dim; ++d) {
        sq += (double)vec[(size_t)d] * (double)vec[(size_t)d];
    }
    float rms_inv = (float)(1.0 / std::sqrt(sq / (double)head_dim + (double)rms_eps));
    for (int d = 0; d < head_dim; ++d) {
        float w = norm_w ? bf16_to_f32(norm_w[d]) : 1.0f;
        vec[(size_t)d] = vec[(size_t)d] * rms_inv * w;
    }
    int half_d = head_dim / 2;
    for (int i = 0; i < half_d; ++i) {
        float exponent = -2.0f * (float)i / (float)head_dim;
        float angle = (float)pos * std::pow(rope_theta, exponent);
        float c = std::cos(angle);
        float s = std::sin(angle);
        float x0 = vec[(size_t)i];
        float x1 = vec[(size_t)(i + half_d)];
        vec[(size_t)i] = x0 * c - x1 * s;
        vec[(size_t)(i + half_d)] = x1 * c + x0 * s;
    }
}

static void cpu_bidir_sliding_attn_f32(
    const std::vector<float>& q_in,
    const std::vector<float>& k_block,
    const std::vector<float>& v_block,
    const std::vector<float>& k_ring,
    const std::vector<float>& v_ring,
    const std::vector<__nv_bfloat16>& q_norm_w,
    const std::vector<__nv_bfloat16>& k_norm_w,
    std::vector<float>& attn_out,
    int block_size, int num_q_heads, int num_kv_heads, int head_dim,
    int eff_ctx, int base_pos, float rope_theta, float rms_eps)
{
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt((float)head_dim);
    attn_out.assign((size_t)block_size * (size_t)num_q_heads * (size_t)head_dim, 0.0f);

    std::vector<std::vector<float>> kb_rot((size_t)block_size * (size_t)num_kv_heads,
                                           std::vector<float>((size_t)head_dim));
    for (int kt = 0; kt < block_size; ++kt) {
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            size_t off = ((size_t)kt * (size_t)num_kv_heads + (size_t)kvh) * (size_t)head_dim;
            auto& kv = kb_rot[(size_t)kt * (size_t)num_kv_heads + (size_t)kvh];
            for (int d = 0; d < head_dim; ++d) kv[(size_t)d] = k_block[off + (size_t)d];
            cpu_rmsnorm_rope(kv, k_norm_w.data(), head_dim, base_pos + kt, rope_theta, rms_eps);
        }
    }

    for (int qt = 0; qt < block_size; ++qt) {
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / gqa_ratio;
            size_t q_off = ((size_t)qt * (size_t)num_q_heads + (size_t)qh) * (size_t)head_dim;
            std::vector<float> qv((size_t)head_dim);
            for (int d = 0; d < head_dim; ++d) qv[(size_t)d] = q_in[q_off + (size_t)d];
            cpu_rmsnorm_rope(qv, q_norm_w.data(), head_dim, base_pos + qt, rope_theta, rms_eps);

            const int total_k = eff_ctx + block_size;
            std::vector<float> scores((size_t)total_k);
            float max_s = -std::numeric_limits<float>::infinity();

            for (int idx = 0; idx < eff_ctx; ++idx) {
                size_t kv_off = ((size_t)idx * (size_t)num_kv_heads + (size_t)kvh) * (size_t)head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += (double)qv[(size_t)d] * (double)k_ring[kv_off + (size_t)d];
                }
                scores[(size_t)idx] = (float)(dot * scale);
                if (scores[(size_t)idx] > max_s) max_s = scores[(size_t)idx];
            }
            for (int kt = 0; kt < block_size; ++kt) {
                const auto& kv = kb_rot[(size_t)kt * (size_t)num_kv_heads + (size_t)kvh];
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += (double)qv[(size_t)d] * (double)kv[(size_t)d];
                }
                scores[(size_t)(eff_ctx + kt)] = (float)(dot * scale);
                if (scores[(size_t)(eff_ctx + kt)] > max_s) max_s = scores[(size_t)(eff_ctx + kt)];
            }

            double denom = 0.0;
            std::vector<double> probs((size_t)total_k);
            for (int i = 0; i < total_k; ++i) {
                probs[(size_t)i] = std::exp((double)scores[(size_t)i] - (double)max_s);
                denom += probs[(size_t)i];
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int idx = 0; idx < eff_ctx; ++idx) {
                    size_t kv_off = ((size_t)idx * (size_t)num_kv_heads + (size_t)kvh) * (size_t)head_dim;
                    acc += probs[(size_t)idx] * (double)v_ring[kv_off + (size_t)d];
                }
                for (int kt = 0; kt < block_size; ++kt) {
                    size_t kv_off = ((size_t)kt * (size_t)num_kv_heads + (size_t)kvh) * (size_t)head_dim;
                    acc += probs[(size_t)(eff_ctx + kt)] * (double)v_block[kv_off + (size_t)d];
                }
                attn_out[q_off + (size_t)d] = (float)(acc / denom);
            }
        }
    }
}

static void cpu_topk_and_tail(
    const float* row, int vocab_size, int eff_k,
    std::vector<float>& topk_val, std::vector<int32_t>& topk_idx,
    float& tail_lse, float& tail_m, float& tail_sum2)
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
        if (!in_topk[(size_t)v] && row[v] > m) m = row[v];
    }
    double sum1 = 0.0, sum2 = 0.0;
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

static void cpu_select_chain(
    const std::vector<float>& logits,
    const std::vector<float>& proj_hidden,
    const std::vector<__nv_bfloat16>& pred_cb,
    const std::vector<__nv_bfloat16>& succ_cb,
    int32_t root_token, int block_size, int vocab_size,
    int selector_rank, int top_k,
    std::vector<int32_t>& out_tok, std::vector<float>& out_prob)
{
    const int n_draft = block_size - 1;
    out_tok.resize((size_t)n_draft);
    out_prob.resize((size_t)n_draft);
    int32_t prev = root_token;
    for (int p = 1; p < block_size; ++p) {
        const float* row = logits.data() + (size_t)p * (size_t)vocab_size;
        std::vector<float> tk_val;
        std::vector<int32_t> tk_idx;
        float tail_lse = 0.0f, tail_m = 0.0f, tail_sum2 = 0.0f;
        cpu_topk_and_tail(row, vocab_size, top_k, tk_val, tk_idx, tail_lse, tail_m, tail_sum2);

        const float* h_row = proj_hidden.data() + (size_t)p * (size_t)selector_rank;
        const __nv_bfloat16* p_row = pred_cb.data() + (size_t)prev * (size_t)selector_rank;
        std::vector<float> adj((size_t)top_k);
        float m_adj = tail_lse;
        int best_i = 0;
        for (int i = 0; i < top_k; ++i) {
            const __nv_bfloat16* s_row = succ_cb.data() + (size_t)tk_idx[(size_t)i] * (size_t)selector_rank;
            double delta = 0.0;
            for (int r = 0; r < selector_rank; ++r) {
                delta += (double)h_row[r] * (double)bf16_to_f32(p_row[r]) * (double)bf16_to_f32(s_row[r]);
            }
            adj[(size_t)i] = tk_val[(size_t)i] + (float)delta;
            if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
            if (cpu_is_better(adj[(size_t)i], tk_idx[(size_t)i], adj[(size_t)best_i], tk_idx[(size_t)best_i])) {
                best_i = i;
            }
        }
        double z = std::isfinite(tail_lse) ? std::exp((double)tail_lse - (double)m_adj) : 0.0;
        for (int i = 0; i < top_k; ++i) z += std::exp((double)adj[(size_t)i] - (double)m_adj);
        out_tok[(size_t)(p - 1)] = tk_idx[(size_t)best_i];
        out_prob[(size_t)(p - 1)] = (float)(std::exp((double)adj[(size_t)best_i] - (double)m_adj) / z);
        prev = tk_idx[(size_t)best_i];
    }
}

static void cpu_select_tree(
    const std::vector<float>& logits,
    const std::vector<float>& proj_hidden,
    const std::vector<__nv_bfloat16>& pred_cb,
    const std::vector<__nv_bfloat16>& succ_cb,
    int32_t root_token, int block_size, int vocab_size,
    int selector_rank, int top_k, int max_nodes, int branch_factor,
    std::vector<int32_t>& out_tok, std::vector<int32_t>& out_par,
    std::vector<float>& out_scr, int& out_cnt)
{
    std::vector<std::vector<float>> pos_val((size_t)block_size);
    std::vector<std::vector<int32_t>> pos_idx((size_t)block_size);
    std::vector<float> pos_tail_lse((size_t)block_size, -std::numeric_limits<float>::infinity());
    for (int p = 1; p < block_size; ++p) {
        float tm = 0.0f, ts2 = 0.0f;
        cpu_topk_and_tail(logits.data() + (size_t)p * (size_t)vocab_size, vocab_size, top_k,
                          pos_val[(size_t)p], pos_idx[(size_t)p], pos_tail_lse[(size_t)p], tm, ts2);
    }

    constexpr float kMinSibProb = 0.15f;
    constexpr int   kMaxSibDep  = 4;
    const int eff_b = std::min(branch_factor, top_k);
    const int target_nodes = std::min(max_nodes, 15);
    const int spine_nodes = std::min(block_size, target_nodes);

    struct FrNode {
        int32_t tok;
        int32_t par;
        int32_t dep;
        float scr;
    };
    std::vector<FrNode> tree;
    std::vector<FrNode> frontier;
    tree.push_back({root_token, -1, 0, 1.0f});

    auto eval_node = [&](int u, int next_pos, std::vector<float>& adj, std::vector<float>& probs) {
        adj.resize((size_t)top_k);
        probs.resize((size_t)top_k);
        int32_t prev = tree[(size_t)u].tok;
        const float* h_row = proj_hidden.data() + (size_t)next_pos * (size_t)selector_rank;
        const __nv_bfloat16* p_row = pred_cb.data() + (size_t)prev * (size_t)selector_rank;
        float m_adj = pos_tail_lse[(size_t)next_pos];
        for (int i = 0; i < top_k; ++i) {
            const int32_t cand = pos_idx[(size_t)next_pos][(size_t)i];
            double delta = 0.0;
            if (cand >= 0 && cand < vocab_size) {
                const __nv_bfloat16* s_row = succ_cb.data() + (size_t)cand * (size_t)selector_rank;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += (double)h_row[r] * (double)bf16_to_f32(p_row[r]) * (double)bf16_to_f32(s_row[r]);
                }
            }
            adj[(size_t)i] = (cand >= 0 && cand < vocab_size)
                                 ? (pos_val[(size_t)next_pos][(size_t)i] + (float)delta)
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

    // Phase A: guaranteed greedy depth-(block_size-1) spine + queue high-prob siblings at depths 1..4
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
        const bool tok_ok = (raw_tok >= 0 && raw_tok < vocab_size);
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
                    if (cand < 0 || cand >= vocab_size) continue;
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
        FrNode picked = frontier[(size_t)best_f];
        frontier[(size_t)best_f] = frontier.back();
        frontier.pop_back();
        int new_id = (int)tree.size();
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
                    if (cand < 0 || cand >= vocab_size) continue;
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

    out_cnt = (int)tree.size();
    out_tok.resize((size_t)out_cnt);
    out_par.resize((size_t)out_cnt);
    out_scr.resize((size_t)out_cnt);
    for (int i = 0; i < out_cnt; ++i) {
        out_tok[(size_t)i] = tree[(size_t)i].tok;
        out_par[(size_t)i] = tree[(size_t)i].par;
        out_scr[(size_t)i] = tree[(size_t)i].scr;
    }
}

struct LayerWeightsHost {
    std::vector<__nv_bfloat16> in_norm_w;
    std::vector<__nv_bfloat16> attn_kproj_w;
    std::vector<__nv_bfloat16> attn_base_k;
    std::vector<__nv_bfloat16> q_proj_w;
    std::vector<__nv_bfloat16> k_proj_w;
    std::vector<__nv_bfloat16> v_proj_w;
    std::vector<__nv_bfloat16> q_norm_w;
    std::vector<__nv_bfloat16> k_norm_w;
    std::vector<__nv_bfloat16> o_proj_w;
    std::vector<__nv_bfloat16> post_norm_w;
    std::vector<__nv_bfloat16> mlp_kproj_w;
    std::vector<__nv_bfloat16> mlp_base_k;
    std::vector<__nv_bfloat16> gate_proj_w;
    std::vector<__nv_bfloat16> up_proj_w;
    std::vector<__nv_bfloat16> down_proj_w;
};

struct LayerWeightsDev {
    __nv_bfloat16* in_norm_w = nullptr;
    __nv_bfloat16* attn_kproj_w = nullptr;
    __nv_bfloat16* attn_base_k = nullptr;
    __nv_bfloat16* q_proj_w = nullptr;
    __nv_bfloat16* k_proj_w = nullptr;
    __nv_bfloat16* v_proj_w = nullptr;
    __nv_bfloat16* q_norm_w = nullptr;
    __nv_bfloat16* k_norm_w = nullptr;
    __nv_bfloat16* o_proj_w = nullptr;
    __nv_bfloat16* post_norm_w = nullptr;
    __nv_bfloat16* mlp_kproj_w = nullptr;
    __nv_bfloat16* mlp_base_k = nullptr;
    __nv_bfloat16* gate_proj_w = nullptr;
    __nv_bfloat16* up_proj_w = nullptr;
    __nv_bfloat16* down_proj_w = nullptr;
    __nv_bfloat16* k_ring = nullptr;
    __nv_bfloat16* v_ring = nullptr;
};

template <typename T>
static T* upload_vec(const std::vector<T>& v) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

enum SabotageMode {
    SABOTAGE_NONE = 0,
    SABOTAGE_ZERO_X = 1,
    SABOTAGE_FP16_SWIGLU = 2,
    SABOTAGE_DROP_MLP_RESIDUAL = 3,
    SABOTAGE_SKIP_CONVS = 4
};

static void test_invalid_arg_guards() {
    if (es_dflash2_embed_block_bf16(nullptr, 0, nullptr, nullptr, 1, 8, 128, 256, nullptr) != ES_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: embed_block null guard\n");
        std::exit(1);
    }
    if (es_dflash2_swiglu_bf16(nullptr, nullptr, nullptr, 1, 128, nullptr) != ES_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: swiglu_bf16 null guard\n");
        std::exit(1);
    }
    if (es_dflash2_residual_add_bf16(nullptr, nullptr, 128, nullptr) != ES_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: residual_add_bf16 null guard\n");
        std::exit(1);
    }
    if (es_dflash2_cast_bf16_to_f16(nullptr, nullptr, 128, nullptr) != ES_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: cast_bf16_to_f16 null guard\n");
        std::exit(1);
    }
    if (es_dflash2_tap_hc_mean_bf16(nullptr, nullptr, nullptr, 1, 64, 4, 128, 0, 5, nullptr) != ES_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: tap_hc_mean null guard\n");
        std::exit(1);
    }
    if (es_dflash2_kv_ring_append_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 64, 2, 32, 64, 10000.0f, 1e-6f, nullptr) != ES_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: kv_ring_append null guard\n");
        std::exit(1);
    }
    std::printf("[invalid_arg_guards] PASS\n");
}

}  // namespace

int main() {
    Xorshift32 rng(0xDF1A5421u);
    test_invalid_arg_guards();

    // Model & pipeline dimensions
    const int num_layers = 2;
    const int bsz = 1;
    const int prefill_rows = 1200;
    const int tap_cap = 64;
    const int start_pos = 0;
    const int ring_pos_val = start_pos + (prefill_rows - tap_cap);  // 1136
    const int ring_cap = 64;
    const int num_taps = 5;
    const int num_streams = 4;
    const int block_size = 8;
    const int hidden_dim = 128;
    const int fc_in_dim = num_taps * hidden_dim;
    const int num_q_heads = 4;
    const int num_kv_heads = 2;
    const int head_dim = 32;
    const int q_dim = num_q_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int inter_dim = 256;
    const int conv_group_size = 16;
    const int conv_groups = hidden_dim / conv_group_size;
    const int conv_k = 2;
    const int dyn_proj_dim = 2 * conv_groups * conv_k;
    const int selector_rank = 32;
    const int vocab_size = 256;
    const int top_k = 16;
    const int branch_factor = 4;
    const int max_nodes = 15;
    const float rope_theta = 10000.0f;
    const float rms_eps = 1e-6f;
    const int32_t root_token = 17;
    const int32_t mask_token_id = 255;

    // ------------------------------------------------------------------------
    // Step (a): Long prefill tap (rows=1200 clamped to trailing cap=64) + canary
    // ------------------------------------------------------------------------
    std::vector<std::vector<float>> h_prefill_streams((size_t)num_taps);
    for (int s = 0; s < num_taps; ++s) {
        h_prefill_streams[(size_t)s].resize((size_t)prefill_rows * (size_t)num_streams * (size_t)hidden_dim);
        fill_rand_f32(h_prefill_streams[(size_t)s], rng, -1.0f, 1.0f);
    }

    const size_t tap_elems = (size_t)tap_cap * (size_t)num_taps * (size_t)hidden_dim;
    const size_t canary_elems = 4096;
    const uint16_t kCanary = 0xBEEFu;

    std::vector<uint16_t> h_tap_init(tap_elems + canary_elems, 0u);
    for (size_t i = 0; i < canary_elems; ++i) {
        h_tap_init[tap_elems + i] = kCanary;
    }

    uint16_t* d_tap_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tap_raw, h_tap_init.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_tap_raw, h_tap_init.data(), h_tap_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    __nv_bfloat16* d_tap_buf = reinterpret_cast<__nv_bfloat16*>(d_tap_raw);

    float* d_prefill_slot = nullptr;
    const size_t full_stream_elems = (size_t)prefill_rows * (size_t)num_streams * (size_t)hidden_dim;
    CUDA_CHECK(cudaMalloc(&d_prefill_slot, full_stream_elems * sizeof(float)));

    const int skip_rows = prefill_rows - tap_cap;  // 1136
    const size_t skip_offset = (size_t)skip_rows * (size_t)num_streams * (size_t)hidden_dim;

    for (int slot = 0; slot < num_taps; ++slot) {
        CUDA_CHECK(cudaMemcpy(d_prefill_slot, h_prefill_streams[(size_t)slot].data(),
                              full_stream_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK((cudaError_t)es_dflash2_tap_hc_mean_bf16(
            d_prefill_slot + skip_offset, nullptr, d_tap_buf,
            bsz, tap_cap, num_streams, hidden_dim, slot, num_taps, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_tap_got(tap_elems + canary_elems);
    CUDA_CHECK(cudaMemcpy(h_tap_got.data(), d_tap_raw, h_tap_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    int canary_corrupted = 0;
    for (size_t i = 0; i < canary_elems; ++i) {
        if (h_tap_got[tap_elems + i] != kCanary) ++canary_corrupted;
    }

    std::vector<float> cpu_tap_f32(tap_elems, 0.0f);
    int tap_bit_mismatches = 0;
    for (int r = 0; r < tap_cap; ++r) {
        const int src_r = skip_rows + r;
        for (int slot = 0; slot < num_taps; ++slot) {
            for (int c = 0; c < hidden_dim; ++c) {
                float acc = 0.0f;
                for (int st = 0; st < num_streams; ++st) {
                    size_t idx = ((size_t)src_r * (size_t)num_streams + (size_t)st) * (size_t)hidden_dim + (size_t)c;
                    acc += h_prefill_streams[(size_t)slot][idx];
                }
                float mean_v = acc / (float)num_streams;
                size_t out_idx = ((size_t)r * (size_t)num_taps + (size_t)slot) * (size_t)hidden_dim + (size_t)c;
                cpu_tap_f32[out_idx] = mean_v;
                __nv_bfloat16 exp_bf16 = f32_to_bf16(mean_v);
                uint16_t exp_bits = 0;
                std::memcpy(&exp_bits, &exp_bf16, sizeof(uint16_t));
                if (h_tap_got[out_idx] != exp_bits) ++tap_bit_mismatches;
            }
        }
    }
    std::printf("[step_a_tap_clamp] canary_corrupted=%d tap_bit_mismatches=%d\n",
                canary_corrupted, tap_bit_mismatches);
    if (canary_corrupted != 0 || tap_bit_mismatches != 0) {
        std::fprintf(stderr, "FAIL: step (a) tap clamp/canary check failed\n");
        std::exit(1);
    }

    // ------------------------------------------------------------------------
    // Allocate & initialize model weights
    // ------------------------------------------------------------------------
    const float s_fc = 1.0f / std::sqrt((float)fc_in_dim);
    const float s_h = 1.0f / std::sqrt((float)hidden_dim);
    const float s_q = 1.0f / std::sqrt((float)q_dim);
    const float s_inter = 1.0f / std::sqrt((float)inter_dim);
    const float s_lm = 2.0f / std::sqrt((float)hidden_dim);

    std::vector<__nv_bfloat16> h_fc_w((size_t)hidden_dim * (size_t)fc_in_dim);
    std::vector<__nv_bfloat16> h_hidden_norm_w((size_t)hidden_dim);
    std::vector<half> h_embed_f16((size_t)vocab_size * (size_t)hidden_dim);
    std::vector<__nv_bfloat16> h_final_norm_w((size_t)hidden_dim);
    std::vector<__nv_bfloat16> h_sel_proj_w((size_t)selector_rank * (size_t)hidden_dim);
    std::vector<half> h_lm_head_f16((size_t)vocab_size * (size_t)hidden_dim);
    std::vector<__nv_bfloat16> h_pred_cb((size_t)vocab_size * (size_t)selector_rank);
    std::vector<__nv_bfloat16> h_succ_cb((size_t)vocab_size * (size_t)selector_rank);

    fill_rand_bf16(h_fc_w, rng, -s_fc, s_fc);
    fill_rand_bf16(h_hidden_norm_w, rng, 0.8f, 1.2f);
    fill_rand_f16(h_embed_f16, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_final_norm_w, rng, 0.8f, 1.2f);
    fill_rand_bf16(h_sel_proj_w, rng, -s_h, s_h);
    fill_rand_f16(h_lm_head_f16, rng, -s_lm, s_lm);
    fill_rand_bf16(h_pred_cb, rng, -0.15f, 0.15f);
    fill_rand_bf16(h_succ_cb, rng, -0.15f, 0.15f);

    std::vector<LayerWeightsHost> h_layers((size_t)num_layers);
    std::vector<LayerWeightsDev> d_layers((size_t)num_layers);
    for (int l = 0; l < num_layers; ++l) {
        auto& lw = h_layers[(size_t)l];
        lw.in_norm_w.resize((size_t)hidden_dim);
        lw.attn_kproj_w.resize((size_t)dyn_proj_dim * (size_t)hidden_dim);
        lw.attn_base_k.resize((size_t)2 * (size_t)conv_k * (size_t)hidden_dim);
        lw.q_proj_w.resize((size_t)q_dim * (size_t)hidden_dim);
        lw.k_proj_w.resize((size_t)kv_dim * (size_t)hidden_dim);
        lw.v_proj_w.resize((size_t)kv_dim * (size_t)hidden_dim);
        lw.q_norm_w.resize((size_t)head_dim);
        lw.k_norm_w.resize((size_t)head_dim);
        lw.o_proj_w.resize((size_t)hidden_dim * (size_t)q_dim);
        lw.post_norm_w.resize((size_t)hidden_dim);
        lw.mlp_kproj_w.resize((size_t)dyn_proj_dim * (size_t)hidden_dim);
        lw.mlp_base_k.resize((size_t)2 * (size_t)conv_k * (size_t)hidden_dim);
        lw.gate_proj_w.resize((size_t)inter_dim * (size_t)hidden_dim);
        lw.up_proj_w.resize((size_t)inter_dim * (size_t)hidden_dim);
        lw.down_proj_w.resize((size_t)hidden_dim * (size_t)inter_dim);

        fill_rand_bf16(lw.in_norm_w, rng, 0.8f, 1.2f);
        fill_rand_bf16(lw.attn_kproj_w, rng, -0.5f * s_h, 0.5f * s_h);
        fill_rand_bf16(lw.attn_base_k, rng, -0.6f, 0.6f);
        fill_rand_bf16(lw.q_proj_w, rng, -s_h, s_h);
        fill_rand_bf16(lw.k_proj_w, rng, -s_h, s_h);
        fill_rand_bf16(lw.v_proj_w, rng, -s_h, s_h);
        fill_rand_bf16(lw.q_norm_w, rng, 0.8f, 1.2f);
        fill_rand_bf16(lw.k_norm_w, rng, 0.8f, 1.2f);
        fill_rand_bf16(lw.o_proj_w, rng, -s_q, s_q);
        fill_rand_bf16(lw.post_norm_w, rng, 0.8f, 1.2f);
        fill_rand_bf16(lw.mlp_kproj_w, rng, -0.5f * s_h, 0.5f * s_h);
        fill_rand_bf16(lw.mlp_base_k, rng, -0.6f, 0.6f);
        fill_rand_bf16(lw.gate_proj_w, rng, -s_h, s_h);
        fill_rand_bf16(lw.up_proj_w, rng, -s_h, s_h);
        fill_rand_bf16(lw.down_proj_w, rng, -s_inter, s_inter);

        auto& dl = d_layers[(size_t)l];
        dl.in_norm_w = upload_vec(lw.in_norm_w);
        dl.attn_kproj_w = upload_vec(lw.attn_kproj_w);
        dl.attn_base_k = upload_vec(lw.attn_base_k);
        dl.q_proj_w = upload_vec(lw.q_proj_w);
        dl.k_proj_w = upload_vec(lw.k_proj_w);
        dl.v_proj_w = upload_vec(lw.v_proj_w);
        dl.q_norm_w = upload_vec(lw.q_norm_w);
        dl.k_norm_w = upload_vec(lw.k_norm_w);
        dl.o_proj_w = upload_vec(lw.o_proj_w);
        dl.post_norm_w = upload_vec(lw.post_norm_w);
        dl.mlp_kproj_w = upload_vec(lw.mlp_kproj_w);
        dl.mlp_base_k = upload_vec(lw.mlp_base_k);
        dl.gate_proj_w = upload_vec(lw.gate_proj_w);
        dl.up_proj_w = upload_vec(lw.up_proj_w);
        dl.down_proj_w = upload_vec(lw.down_proj_w);
        CUDA_CHECK(cudaMalloc(&dl.k_ring, (size_t)ring_cap * (size_t)kv_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dl.v_ring, (size_t)ring_cap * (size_t)kv_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dl.k_ring, 0, (size_t)ring_cap * (size_t)kv_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dl.v_ring, 0, (size_t)ring_cap * (size_t)kv_dim * sizeof(__nv_bfloat16)));
    }

    __nv_bfloat16* d_fc_w = upload_vec(h_fc_w);
    __nv_bfloat16* d_hidden_norm_w = upload_vec(h_hidden_norm_w);
    half* d_embed_f16 = upload_vec(h_embed_f16);
    __nv_bfloat16* d_final_norm_w = upload_vec(h_final_norm_w);
    __nv_bfloat16* d_sel_proj_w = upload_vec(h_sel_proj_w);
    half* d_lm_head_f16 = upload_vec(h_lm_head_f16);
    __nv_bfloat16* d_pred_cb = upload_vec(h_pred_cb);
    __nv_bfloat16* d_succ_cb = upload_vec(h_succ_cb);

    std::vector<int32_t> h_slot_ids = {0};
    std::vector<int32_t> h_ring_pos = {ring_pos_val};
    std::vector<int32_t> h_ctx_lens = {tap_cap};
    std::vector<int32_t> h_base_pos = {prefill_rows};
    std::vector<int32_t> h_root_tokens = {root_token};

    int32_t* d_slot_ids = upload_vec(h_slot_ids);
    int32_t* d_ring_pos = upload_vec(h_ring_pos);
    int32_t* d_ctx_lens = upload_vec(h_ctx_lens);
    int32_t* d_base_pos = upload_vec(h_base_pos);
    int32_t* d_root_tokens = upload_vec(h_root_tokens);

    // ------------------------------------------------------------------------
    // Step (b): fc_proj + hidden_norm + k/v_proj + kv_ring_append (GPU + CPU)
    // ------------------------------------------------------------------------
    __nv_bfloat16 *d_ctx_hidden = nullptr, *d_ctx_norm = nullptr, *d_ctx_k = nullptr, *d_ctx_v = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ctx_hidden, (size_t)tap_cap * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ctx_norm, (size_t)tap_cap * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ctx_k, (size_t)tap_cap * (size_t)kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ctx_v, (size_t)tap_cap * (size_t)kv_dim * sizeof(__nv_bfloat16)));

    ES_CHECK(es_gemv_dense(d_tap_buf, d_fc_w, d_ctx_hidden, tap_cap, fc_in_dim, hidden_dim, 1, nullptr));
    ES_CHECK(es_rmsnorm_f16(d_ctx_hidden, d_hidden_norm_w, nullptr, d_ctx_norm,
                            tap_cap, hidden_dim, rms_eps, 0, 2, nullptr));
    for (int l = 0; l < num_layers; ++l) {
        ES_CHECK(es_gemv_dense(d_ctx_norm, d_layers[(size_t)l].k_proj_w, d_ctx_k,
                               tap_cap, hidden_dim, kv_dim, 1, nullptr));
        ES_CHECK(es_gemv_dense(d_ctx_norm, d_layers[(size_t)l].v_proj_w, d_ctx_v,
                               tap_cap, hidden_dim, kv_dim, 1, nullptr));
        CUDA_CHECK((cudaError_t)es_dflash2_kv_ring_append_bf16(
            d_ctx_k, d_ctx_v, d_layers[(size_t)l].k_ring, d_layers[(size_t)l].v_ring,
            d_layers[(size_t)l].k_norm_w, d_slot_ids, d_ring_pos, bsz, tap_cap,
            num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Independent FP32 CPU reference for step (b)
    std::vector<float> cpu_ctx_hidden, cpu_ctx_norm;
    cpu_gemm_f32(cpu_tap_f32, h_fc_w, cpu_ctx_hidden, tap_cap, fc_in_dim, hidden_dim);
    cpu_rmsnorm_f32(cpu_ctx_hidden, h_hidden_norm_w, nullptr, cpu_ctx_norm, tap_cap, hidden_dim, rms_eps, false);

    std::vector<std::vector<float>> cpu_k_ring((size_t)num_layers, std::vector<float>((size_t)ring_cap * (size_t)kv_dim, 0.0f));
    std::vector<std::vector<float>> cpu_v_ring((size_t)num_layers, std::vector<float>((size_t)ring_cap * (size_t)kv_dim, 0.0f));
    for (int l = 0; l < num_layers; ++l) {
        std::vector<float> ck, cv;
        cpu_gemm_f32(cpu_ctx_norm, h_layers[(size_t)l].k_proj_w, ck, tap_cap, hidden_dim, kv_dim);
        cpu_gemm_f32(cpu_ctx_norm, h_layers[(size_t)l].v_proj_w, cv, tap_cap, hidden_dim, kv_dim);
        for (int t = 0; t < tap_cap; ++t) {
            int pos = ring_pos_val + t;
            int p = pos % ring_cap;
            for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                std::vector<float> kv((size_t)head_dim);
                for (int d = 0; d < head_dim; ++d) {
                    kv[(size_t)d] = ck[(size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim + (size_t)d];
                }
                cpu_rmsnorm_rope(kv, h_layers[(size_t)l].k_norm_w.data(), head_dim, pos, rope_theta, rms_eps);
                for (int d = 0; d < head_dim; ++d) {
                    size_t off = (size_t)p * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim + (size_t)d;
                    cpu_k_ring[(size_t)l][off] = kv[(size_t)d];
                    cpu_v_ring[(size_t)l][off] = cv[(size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim + (size_t)d];
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Independent FP32 CPU reference for steps (c)-(e)
    // ------------------------------------------------------------------------
    std::vector<float> cpu_x((size_t)block_size * (size_t)hidden_dim, 0.0f);
    for (int t = 0; t < block_size; ++t) {
        int32_t tid = (t == 0) ? root_token : mask_token_id;
        for (int c = 0; c < hidden_dim; ++c) {
            cpu_x[(size_t)t * (size_t)hidden_dim + (size_t)c] =
                f16_to_f32(h_embed_f16[(size_t)tid * (size_t)hidden_dim + (size_t)c]);
        }
    }

    for (int l = 0; l < num_layers; ++l) {
        const auto& lw = h_layers[(size_t)l];
        std::vector<float> h, dyn_k, conv_out, q, kb, vb, attn_out, o_out, gate, up, act, mlp_out;

        cpu_rmsnorm_f32(cpu_x, lw.in_norm_w, nullptr, h, block_size, hidden_dim, rms_eps, false);
        cpu_gemm_f32(h, lw.attn_kproj_w, dyn_k, block_size, hidden_dim, dyn_proj_dim);
        cpu_dynamic_conv_f32(h, lw.attn_base_k, dyn_k, conv_out, block_size, hidden_dim, conv_group_size, conv_k, 0);
        cpu_gemm_f32(conv_out, lw.q_proj_w, q, block_size, hidden_dim, q_dim);
        cpu_gemm_f32(conv_out, lw.k_proj_w, kb, block_size, hidden_dim, kv_dim);
        cpu_gemm_f32(conv_out, lw.v_proj_w, vb, block_size, hidden_dim, kv_dim);
        cpu_bidir_sliding_attn_f32(
            q, kb, vb, cpu_k_ring[(size_t)l], cpu_v_ring[(size_t)l],
            lw.q_norm_w, lw.k_norm_w, attn_out,
            block_size, num_q_heads, num_kv_heads, head_dim,
            tap_cap, prefill_rows, rope_theta, rms_eps);
        cpu_gemm_f32(attn_out, lw.o_proj_w, o_out, block_size, q_dim, hidden_dim);
        cpu_dynamic_conv_f32(o_out, lw.attn_base_k, dyn_k, conv_out, block_size, hidden_dim, conv_group_size, conv_k, 1);
        cpu_rmsnorm_f32(conv_out, lw.post_norm_w, &cpu_x, h, block_size, hidden_dim, rms_eps, true);

        cpu_gemm_f32(h, lw.mlp_kproj_w, dyn_k, block_size, hidden_dim, dyn_proj_dim);
        cpu_dynamic_conv_f32(h, lw.mlp_base_k, dyn_k, conv_out, block_size, hidden_dim, conv_group_size, conv_k, 0);
        cpu_gemm_f32(conv_out, lw.gate_proj_w, gate, block_size, hidden_dim, inter_dim);
        cpu_gemm_f32(conv_out, lw.up_proj_w, up, block_size, hidden_dim, inter_dim);
        act.resize((size_t)block_size * (size_t)inter_dim);
        for (size_t i = 0; i < act.size(); ++i) {
            float g = gate[i];
            act[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        cpu_gemm_f32(act, lw.down_proj_w, mlp_out, block_size, inter_dim, hidden_dim);
        cpu_dynamic_conv_f32(mlp_out, lw.mlp_base_k, dyn_k, conv_out, block_size, hidden_dim, conv_group_size, conv_k, 1);
        for (size_t i = 0; i < cpu_x.size(); ++i) {
            cpu_x[i] += conv_out[i];
        }
    }

    std::vector<float> cpu_final_h, cpu_proj_hidden, cpu_logits;
    cpu_rmsnorm_f32(cpu_x, h_final_norm_w, nullptr, cpu_final_h, block_size, hidden_dim, rms_eps, false);
    cpu_gemm_f32(cpu_final_h, h_sel_proj_w, cpu_proj_hidden, block_size, hidden_dim, selector_rank);
    cpu_gemm_f16w_f32(cpu_final_h, h_lm_head_f16, cpu_logits, block_size, hidden_dim, vocab_size);

    // ------------------------------------------------------------------------
    // GPU workspace for steps (c)-(e) + helper runner supporting sabotage modes
    // ------------------------------------------------------------------------
    __nv_bfloat16 *d_x_buf = nullptr, *d_h_buf = nullptr, *d_dyn_k = nullptr, *d_conv_out = nullptr;
    __nv_bfloat16 *d_q_buf = nullptr, *d_k_blk = nullptr, *d_v_blk = nullptr;
    __nv_bfloat16 *d_attn_out = nullptr, *d_o_buf = nullptr;
    __nv_bfloat16 *d_gate_buf = nullptr, *d_up_buf = nullptr, *d_act_buf = nullptr, *d_mlp_out = nullptr;
    __nv_bfloat16 *d_proj_hidden = nullptr;
    half *d_h_f16 = nullptr, *d_logits_f16 = nullptr;
    float *d_logits_f32 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x_buf, (size_t)block_size * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h_buf, (size_t)block_size * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dyn_k, (size_t)block_size * (size_t)dyn_proj_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_conv_out, (size_t)block_size * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_q_buf, (size_t)block_size * (size_t)q_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k_blk, (size_t)block_size * (size_t)kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v_blk, (size_t)block_size * (size_t)kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)block_size * (size_t)q_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_buf, (size_t)block_size * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_gate_buf, (size_t)block_size * (size_t)inter_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_up_buf, (size_t)block_size * (size_t)inter_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act_buf, (size_t)block_size * (size_t)inter_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mlp_out, (size_t)block_size * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_proj_hidden, (size_t)block_size * (size_t)selector_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h_f16, (size_t)block_size * (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)block_size * (size_t)vocab_size * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits_f32, (size_t)block_size * (size_t)vocab_size * sizeof(float)));

    auto run_gpu_pipeline = [&](SabotageMode mode, std::vector<float>& out_logits) {
        if (mode == SABOTAGE_ZERO_X) {
            CUDA_CHECK(cudaMemset(d_x_buf, 0, (size_t)block_size * (size_t)hidden_dim * sizeof(__nv_bfloat16)));
        } else {
            ES_CHECK(es_dflash2_embed_block_bf16(
                d_root_tokens, mask_token_id, d_embed_f16, d_x_buf,
                bsz, block_size, hidden_dim, vocab_size, nullptr));
        }

        for (int l = 0; l < num_layers; ++l) {
            const auto& dl = d_layers[(size_t)l];
            ES_CHECK(es_rmsnorm_f16(d_x_buf, dl.in_norm_w, nullptr, d_h_buf,
                                    block_size, hidden_dim, rms_eps, 0, 2, nullptr));

            const __nv_bfloat16* attn_in = d_h_buf;
            if (mode != SABOTAGE_SKIP_CONVS) {
                ES_CHECK(es_gemv_dense(d_h_buf, dl.attn_kproj_w, d_dyn_k,
                                       block_size, hidden_dim, dyn_proj_dim, 1, nullptr));
                CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_bf16(
                    d_h_buf, dl.attn_base_k, d_dyn_k, d_conv_out,
                    bsz, block_size, hidden_dim, conv_group_size, conv_k, 0, nullptr));
                attn_in = d_conv_out;
            }

            ES_CHECK(es_gemv_dense(attn_in, dl.q_proj_w, d_q_buf, block_size, hidden_dim, q_dim, 1, nullptr));
            ES_CHECK(es_gemv_dense(attn_in, dl.k_proj_w, d_k_blk, block_size, hidden_dim, kv_dim, 1, nullptr));
            ES_CHECK(es_gemv_dense(attn_in, dl.v_proj_w, d_v_blk, block_size, hidden_dim, kv_dim, 1, nullptr));

            CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
                d_q_buf, d_k_blk, d_v_blk, dl.k_ring, dl.v_ring,
                dl.q_norm_w, dl.k_norm_w, d_slot_ids, d_ctx_lens, d_base_pos, d_attn_out,
                bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
                rope_theta, rms_eps, nullptr));

            ES_CHECK(es_gemv_dense(d_attn_out, dl.o_proj_w, d_o_buf, block_size, q_dim, hidden_dim, 1, nullptr));
            const __nv_bfloat16* attn_res_in = d_o_buf;
            if (mode != SABOTAGE_SKIP_CONVS) {
                CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_bf16(
                    d_o_buf, dl.attn_base_k, d_dyn_k, d_conv_out,
                    bsz, block_size, hidden_dim, conv_group_size, conv_k, 1, nullptr));
                attn_res_in = d_conv_out;
            }
            ES_CHECK(es_rmsnorm_f16(attn_res_in, dl.post_norm_w, d_x_buf, d_h_buf,
                                    block_size, hidden_dim, rms_eps, 1, 2, nullptr));

            const __nv_bfloat16* mlp_in = d_h_buf;
            if (mode != SABOTAGE_SKIP_CONVS) {
                ES_CHECK(es_gemv_dense(d_h_buf, dl.mlp_kproj_w, d_dyn_k,
                                       block_size, hidden_dim, dyn_proj_dim, 1, nullptr));
                CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_bf16(
                    d_h_buf, dl.mlp_base_k, d_dyn_k, d_conv_out,
                    bsz, block_size, hidden_dim, conv_group_size, conv_k, 0, nullptr));
                mlp_in = d_conv_out;
            }

            ES_CHECK(es_gemv_dense(mlp_in, dl.gate_proj_w, d_gate_buf, block_size, hidden_dim, inter_dim, 1, nullptr));
            ES_CHECK(es_gemv_dense(mlp_in, dl.up_proj_w, d_up_buf, block_size, hidden_dim, inter_dim, 1, nullptr));

            if (mode == SABOTAGE_FP16_SWIGLU) {
                ES_CHECK(es_swiglu_f16(d_gate_buf, d_up_buf, d_act_buf, block_size, inter_dim, nullptr));
            } else {
                ES_CHECK(es_dflash2_swiglu_bf16(d_gate_buf, d_up_buf, d_act_buf, block_size, inter_dim, nullptr));
            }

            if (mode == SABOTAGE_DROP_MLP_RESIDUAL) {
                ES_CHECK(es_gemv_dense(d_act_buf, dl.down_proj_w, d_x_buf, block_size, inter_dim, hidden_dim, 1, nullptr));
            } else {
                ES_CHECK(es_gemv_dense(d_act_buf, dl.down_proj_w, d_mlp_out, block_size, inter_dim, hidden_dim, 1, nullptr));
                const __nv_bfloat16* mlp_res_in = d_mlp_out;
                if (mode != SABOTAGE_SKIP_CONVS) {
                    CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_bf16(
                        d_mlp_out, dl.mlp_base_k, d_dyn_k, d_conv_out,
                        bsz, block_size, hidden_dim, conv_group_size, conv_k, 1, nullptr));
                    mlp_res_in = d_conv_out;
                }
                ES_CHECK(es_dflash2_residual_add_bf16(d_x_buf, mlp_res_in, block_size * hidden_dim, nullptr));
            }
        }

        ES_CHECK(es_rmsnorm_f16(d_x_buf, d_final_norm_w, nullptr, d_h_buf,
                                block_size, hidden_dim, rms_eps, 0, 2, nullptr));
        ES_CHECK(es_gemv_dense(d_h_buf, d_sel_proj_w, d_proj_hidden,
                               block_size, hidden_dim, selector_rank, 1, nullptr));
        ES_CHECK(es_dflash2_cast_bf16_to_f16(d_h_buf, d_h_f16, block_size * hidden_dim, nullptr));
        ES_CHECK(es_gemv_dense(d_h_f16, d_lm_head_f16, d_logits_f16,
                               block_size, hidden_dim, vocab_size, 0, nullptr));
        ES_CHECK(es_cast_f16_to_f32(d_logits_f16, d_logits_f32, block_size * vocab_size, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        out_logits.resize((size_t)block_size * (size_t)vocab_size);
        CUDA_CHECK(cudaMemcpy(out_logits.data(), d_logits_f32,
                              out_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    };

    // ------------------------------------------------------------------------
    // Clean E2E run + selector verification
    // ------------------------------------------------------------------------
    std::vector<float> gpu_logits;
    run_gpu_pipeline(SABOTAGE_NONE, gpu_logits);

    int nonfinite = count_nonfinite_f32(gpu_logits);
    ErrStats logit_err = compute_err_f32(gpu_logits.data(), cpu_logits.data(), gpu_logits.size());

    int top_mism = 0;
    for (int p = 1; p < block_size; ++p) {
        int g_best = 0, c_best = 0;
        const float* gr = gpu_logits.data() + (size_t)p * (size_t)vocab_size;
        const float* cr = cpu_logits.data() + (size_t)p * (size_t)vocab_size;
        for (int v = 1; v < vocab_size; ++v) {
            if (gr[v] > gr[g_best]) g_best = v;
            if (cr[v] > cr[c_best]) c_best = v;
        }
        if (g_best != c_best) ++top_mism;
    }

    std::printf("[e2e_logits] nonfinite=%d max_abs=%.6f rel_l2=%.6f top1_mism=%d\n",
                nonfinite, logit_err.max_abs, logit_err.rel_l2, top_mism);
    if (nonfinite != 0 || logit_err.rel_l2 >= 2.5e-2f || top_mism != 0) {
        std::fprintf(stderr, "FAIL: e2e_logits check failed\n");
        std::exit(1);
    }

    // Run GPU chain & tree selectors on clean E2E outputs
    const int n_draft = block_size - 1;
    int32_t *d_chain_tok = nullptr, *d_tree_tok = nullptr, *d_tree_par = nullptr;
    float *d_chain_prob = nullptr, *d_chain_ssq = nullptr, *d_tree_scr = nullptr;
    int *d_tree_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_chain_tok, (size_t)n_draft * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_chain_prob, (size_t)n_draft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_chain_ssq, (size_t)n_draft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tree_tok, (size_t)max_nodes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tree_par, (size_t)max_nodes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tree_scr, (size_t)max_nodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tree_cnt, sizeof(int)));

    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
        d_logits_f32, d_proj_hidden, d_pred_cb, d_succ_cb, d_root_tokens,
        d_chain_tok, d_chain_prob, d_chain_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, nullptr));
    CUDA_CHECK((cudaError_t)es_dflash2_select_tree_bf16(
        d_logits_f32, d_proj_hidden, d_pred_cb, d_succ_cb, root_token,
        d_tree_tok, d_tree_par, d_tree_scr, d_tree_cnt,
        block_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> gpu_chain_tok((size_t)n_draft);
    std::vector<float> gpu_chain_prob((size_t)n_draft);
    std::vector<int32_t> gpu_tree_tok((size_t)max_nodes);
    std::vector<int32_t> gpu_tree_par((size_t)max_nodes);
    std::vector<float> gpu_tree_scr((size_t)max_nodes);
    int gpu_tree_cnt = 0;

    CUDA_CHECK(cudaMemcpy(gpu_chain_tok.data(), d_chain_tok, gpu_chain_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_chain_prob.data(), d_chain_prob, gpu_chain_prob.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_tree_tok.data(), d_tree_tok, gpu_tree_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_tree_par.data(), d_tree_par, gpu_tree_par.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_tree_scr.data(), d_tree_scr, gpu_tree_scr.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gpu_tree_cnt, d_tree_cnt, sizeof(int), cudaMemcpyDeviceToHost));

    std::vector<int32_t> ref_chain_tok;
    std::vector<float> ref_chain_prob;
    cpu_select_chain(cpu_logits, cpu_proj_hidden, h_pred_cb, h_succ_cb,
                     root_token, block_size, vocab_size, selector_rank, top_k,
                     ref_chain_tok, ref_chain_prob);

    int chain_tok_mism = 0;
    for (int i = 0; i < n_draft; ++i) {
        if (gpu_chain_tok[(size_t)i] != ref_chain_tok[(size_t)i]) ++chain_tok_mism;
    }
    ErrStats chain_prob_err = compute_err_f32(gpu_chain_prob.data(), ref_chain_prob.data(), (size_t)n_draft);

    // Also verify tree selector against CPU reference on GPU logits (exact structural match)
    // and verify root + top-1 depth-1 child against CPU FP32 reference tree.
    std::vector<__nv_bfloat16> h_gpu_proj_bf16((size_t)block_size * (size_t)selector_rank);
    CUDA_CHECK(cudaMemcpy(h_gpu_proj_bf16.data(), d_proj_hidden,
                          h_gpu_proj_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> h_gpu_proj_f32(h_gpu_proj_bf16.size());
    for (size_t i = 0; i < h_gpu_proj_bf16.size(); ++i) h_gpu_proj_f32[i] = bf16_to_f32(h_gpu_proj_bf16[i]);

    std::vector<int32_t> exact_tree_tok, exact_tree_par, cpu_tree_tok, cpu_tree_par;
    std::vector<float> exact_tree_scr, cpu_tree_scr;
    int exact_tree_cnt = 0, cpu_tree_cnt = 0;
    cpu_select_tree(gpu_logits, h_gpu_proj_f32, h_pred_cb, h_succ_cb,
                    root_token, block_size, vocab_size, selector_rank, top_k,
                    max_nodes, branch_factor, exact_tree_tok, exact_tree_par, exact_tree_scr, exact_tree_cnt);
    cpu_select_tree(cpu_logits, cpu_proj_hidden, h_pred_cb, h_succ_cb,
                    root_token, block_size, vocab_size, selector_rank, top_k,
                    max_nodes, branch_factor, cpu_tree_tok, cpu_tree_par, cpu_tree_scr, cpu_tree_cnt);

    int tree_exact_mism = (gpu_tree_cnt != exact_tree_cnt) ? 1 : 0;
    float tree_scr_max_err = 0.0f;
    for (int i = 0; i < std::min(gpu_tree_cnt, exact_tree_cnt); ++i) {
        if (gpu_tree_tok[(size_t)i] != exact_tree_tok[(size_t)i] ||
            gpu_tree_par[(size_t)i] != exact_tree_par[(size_t)i]) {
            ++tree_exact_mism;
        }
        float d = std::fabs(gpu_tree_scr[(size_t)i] - exact_tree_scr[(size_t)i]);
        if (d > tree_scr_max_err) tree_scr_max_err = d;
    }
    int tree_top_mism = (gpu_tree_cnt < 2 || cpu_tree_cnt < 2 ||
                         gpu_tree_tok[0] != cpu_tree_tok[0] ||
                         gpu_tree_tok[1] != cpu_tree_tok[1]) ? 1 : 0;

    std::printf("[e2e_selectors] chain_tok_mism=%d chain_prob_max_abs=%.6f tree_cnt=%d tree_exact_mism=%d tree_scr_err=%.6e tree_top_mism=%d\n",
                chain_tok_mism, chain_prob_err.max_abs, gpu_tree_cnt,
                tree_exact_mism, tree_scr_max_err, tree_top_mism);
    if (chain_tok_mism != 0 || chain_prob_err.max_abs > 0.05f ||
        tree_exact_mism != 0 || tree_scr_max_err > 1e-4f || tree_top_mism != 0) {
        std::fprintf(stderr, "FAIL: e2e_selectors check failed\n");
        std::exit(1);
    }

    // ------------------------------------------------------------------------
    // 4 sabotage-sensitivity checks (each must cause rel_l2 > 0.15)
    // ------------------------------------------------------------------------
    const struct {
        SabotageMode mode;
        const char* name;
    } sabotages[4] = {
        {SABOTAGE_ZERO_X,            "sabotage_1_zero_x_buf"},
        {SABOTAGE_FP16_SWIGLU,       "sabotage_2_fp16_swiglu_on_bf16"},
        {SABOTAGE_DROP_MLP_RESIDUAL, "sabotage_3_drop_mlp_residual"},
        {SABOTAGE_SKIP_CONVS,        "sabotage_4_skip_convs"}
    };

    for (const auto& s : sabotages) {
        std::vector<float> sab_logits;
        run_gpu_pipeline(s.mode, sab_logits);
        int sab_nf = count_nonfinite_f32(sab_logits);
        ErrStats sab_err = compute_err_f32(sab_logits.data(), cpu_logits.data(), sab_logits.size());
        bool triggered = (sab_nf > 0) || (sab_err.rel_l2 > 0.15f);
        std::printf("[%s] nonfinite=%d rel_l2=%.6f triggered=%d\n",
                    s.name, sab_nf, sab_err.rel_l2, triggered ? 1 : 0);
        if (!triggered) {
            std::fprintf(stderr, "FAIL: %s did not cause rel_l2 > 0.15\n", s.name);
            std::exit(1);
        }
    }

    // ------------------------------------------------------------------------
    // NaN-poisoned logits safety check (zero rc=700 OOB on INT32_MAX cand)
    // ------------------------------------------------------------------------
    {
        std::vector<float> h_nan_logits((size_t)block_size * (size_t)vocab_size,
                                        std::numeric_limits<float>::quiet_NaN());
        CUDA_CHECK(cudaMemcpy(d_logits_f32, h_nan_logits.data(),
                              h_nan_logits.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
            d_logits_f32, d_proj_hidden, d_pred_cb, d_succ_cb, d_root_tokens,
            d_chain_tok, d_chain_prob, d_chain_ssq,
            1, block_size, vocab_size, selector_rank, top_k, nullptr));
        CUDA_CHECK((cudaError_t)es_dflash2_select_tree_bf16(
            d_logits_f32, d_proj_hidden, d_pred_cb, d_succ_cb, h_root_tokens[0],
            d_tree_tok, d_tree_par, d_tree_scr, d_tree_cnt,
            block_size, vocab_size, selector_rank, top_k, 15, 2, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> nan_chain((size_t)(block_size - 1));
        CUDA_CHECK(cudaMemcpy(nan_chain.data(), d_chain_tok,
                              nan_chain.size() * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        for (int32_t t : nan_chain) {
            if (t < 0 || t >= vocab_size) {
                std::fprintf(stderr, "FAIL: nan_poison_safety emitted out-of-range token %d\n", t);
                std::exit(1);
            }
        }
        std::printf("[nan_poison_safety] PASS (0 rc=700, all tokens in [0,%d))\n", vocab_size);
    }

    // ------------------------------------------------------------------------
    // Roofline measurement on chain selector over finite logits
    // ------------------------------------------------------------------------
    {
        CUDA_CHECK(cudaMemset(d_logits_f32, 0, (size_t)block_size * (size_t)vocab_size * sizeof(float)));
        const double bytes_moved = (double)block_size * (double)vocab_size * sizeof(float) +
                                   (double)(block_size - 1) * (sizeof(int32_t) + sizeof(float));
        int rf_fails = 0;
        const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, [&]() {
            CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
                d_logits_f32, d_proj_hidden, d_pred_cb, d_succ_cb, d_root_tokens,
                d_chain_tok, d_chain_prob, d_chain_ssq,
                1, block_size, vocab_size, selector_rank, top_k, nullptr));
        });
        law33::report_roofline("dflash2_select_chain_bf16", true, 0.0, 0.0, rm, "dflash2_selector", rf_fails);
    }

    // Cleanup
    CUDA_CHECK(cudaFree(d_tap_raw));
    CUDA_CHECK(cudaFree(d_prefill_slot));
    CUDA_CHECK(cudaFree(d_fc_w));
    CUDA_CHECK(cudaFree(d_hidden_norm_w));
    CUDA_CHECK(cudaFree(d_embed_f16));
    CUDA_CHECK(cudaFree(d_final_norm_w));
    CUDA_CHECK(cudaFree(d_sel_proj_w));
    CUDA_CHECK(cudaFree(d_lm_head_f16));
    CUDA_CHECK(cudaFree(d_pred_cb));
    CUDA_CHECK(cudaFree(d_succ_cb));
    CUDA_CHECK(cudaFree(d_slot_ids));
    CUDA_CHECK(cudaFree(d_ring_pos));
    CUDA_CHECK(cudaFree(d_ctx_lens));
    CUDA_CHECK(cudaFree(d_base_pos));
    CUDA_CHECK(cudaFree(d_root_tokens));
    CUDA_CHECK(cudaFree(d_ctx_hidden));
    CUDA_CHECK(cudaFree(d_ctx_norm));
    CUDA_CHECK(cudaFree(d_ctx_k));
    CUDA_CHECK(cudaFree(d_ctx_v));
    CUDA_CHECK(cudaFree(d_x_buf));
    CUDA_CHECK(cudaFree(d_h_buf));
    CUDA_CHECK(cudaFree(d_dyn_k));
    CUDA_CHECK(cudaFree(d_conv_out));
    CUDA_CHECK(cudaFree(d_q_buf));
    CUDA_CHECK(cudaFree(d_k_blk));
    CUDA_CHECK(cudaFree(d_v_blk));
    CUDA_CHECK(cudaFree(d_attn_out));
    CUDA_CHECK(cudaFree(d_o_buf));
    CUDA_CHECK(cudaFree(d_gate_buf));
    CUDA_CHECK(cudaFree(d_up_buf));
    CUDA_CHECK(cudaFree(d_act_buf));
    CUDA_CHECK(cudaFree(d_mlp_out));
    CUDA_CHECK(cudaFree(d_proj_hidden));
    CUDA_CHECK(cudaFree(d_h_f16));
    CUDA_CHECK(cudaFree(d_logits_f16));
    CUDA_CHECK(cudaFree(d_logits_f32));
    CUDA_CHECK(cudaFree(d_chain_tok));
    CUDA_CHECK(cudaFree(d_chain_prob));
    CUDA_CHECK(cudaFree(d_chain_ssq));
    CUDA_CHECK(cudaFree(d_tree_tok));
    CUDA_CHECK(cudaFree(d_tree_par));
    CUDA_CHECK(cudaFree(d_tree_scr));
    CUDA_CHECK(cudaFree(d_tree_cnt));
    for (int l = 0; l < num_layers; ++l) {
        const auto& dl = d_layers[(size_t)l];
        CUDA_CHECK(cudaFree(dl.in_norm_w));
        CUDA_CHECK(cudaFree(dl.attn_kproj_w));
        CUDA_CHECK(cudaFree(dl.attn_base_k));
        CUDA_CHECK(cudaFree(dl.q_proj_w));
        CUDA_CHECK(cudaFree(dl.k_proj_w));
        CUDA_CHECK(cudaFree(dl.v_proj_w));
        CUDA_CHECK(cudaFree(dl.q_norm_w));
        CUDA_CHECK(cudaFree(dl.k_norm_w));
        CUDA_CHECK(cudaFree(dl.o_proj_w));
        CUDA_CHECK(cudaFree(dl.post_norm_w));
        CUDA_CHECK(cudaFree(dl.mlp_kproj_w));
        CUDA_CHECK(cudaFree(dl.mlp_base_k));
        CUDA_CHECK(cudaFree(dl.gate_proj_w));
        CUDA_CHECK(cudaFree(dl.up_proj_w));
        CUDA_CHECK(cudaFree(dl.down_proj_w));
        CUDA_CHECK(cudaFree(dl.k_ring));
        CUDA_CHECK(cudaFree(dl.v_ring));
    }

    std::printf("ALL DFLASH2 E2E GPU TESTS PASSED\n");
    return 0;
}
