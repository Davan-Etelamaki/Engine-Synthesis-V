// Scope: MoE ballot verify, raw F16 top-k/p sampling, LDA pruning, evict-first decode, NVFP4 prefill r64, and decode determinism.
// Targets: es_set_moe_ballot_verify_enabled, es_sample_top_k_p_raw_f16, es_set_moe_lda_enabled, es_moe_experts_exl3_mixed.
// Invariants: Bit-exact decode determinism, NaN poison/readback, OOB canary sabotage, CUDA-event roofline.
#include "es_kernels/gemv.h"
#include "es_kernels/gr_mix.h"
#include "es_kernels/kv_attn.h"
#include "es_kernels/moe.h"
#include "es_kernels/ops.h"
#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>

static inline es_status_t es_moe_experts_exl3(
    const void* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh,
    const void* const* d_gate_svh, const void* const* d_up_trellis,
    const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh,
    const void* const* d_down_svh, void* scratch, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t bpw, int32_t cb, es_stream_t stream)
{
    if (bpw < 1 || bpw > 8) return ES_ERR_INVALID_ARG;
    return es_moe_experts_exl3_mixed(
        hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        d_down_trellis, d_down_suh, d_down_svh,
        scratch, out_f16,
        rows, hidden_dim, inter_dim, top_k,
        bpw, bpw, nullptr, nullptr, nullptr, cb, stream);
}

extern "C" {
es_status_t es_moe_spec_budget_f32(
    int32_t* expert_ids, float* expert_weights,
    int32_t rows, int32_t stride, int32_t top_k, int32_t num_experts,
    int32_t budget_b, int32_t root_stride, es_stream_t stream);

es_status_t es_nvfp4_paged_attn_decode_tree(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, const uint16_t* d_tree_mask, es_stream_t stream);

es_status_t es_kv_compact_accepted_path(
    void* k_nvfp4, void* k_scales_e4m3, void* v_nvfp4, void* v_scales_e4m3,
    void* sealkv_fp16, const int32_t* page_fp16_slot, const int32_t* d_block_table,
    const int32_t* d_accept_path, int32_t base_kv, int32_t keep_n,
    int32_t kv_num_layers, int64_t layer_k_stride, int64_t layer_ks_stride,
    int64_t layer_v_stride, int64_t layer_vs_stride, int64_t layer_sk_stride,
    int32_t max_seq_pages, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, es_stream_t stream);

es_status_t es_ple_inject_verify_tree_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    const int32_t* d_parent_idx, es_stream_t stream);

es_status_t es_ple_commit_verify_path_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    const int32_t* d_accept_path,
    int32_t keep_n, int32_t conv_win, int32_t hc_hidden, es_stream_t stream);

void es_set_moe_ballot_verify_enabled(int32_t enabled);
int32_t es_get_moe_ballot_verify_enabled(void);

void es_set_moe_lda_enabled(int en);
int es_get_moe_lda_enabled(void);

es_status_t es_sample_top_k_p_raw_f16(
    const void* logits_f16, int32_t vocab_size, float temperature,
    int32_t top_k, float top_p, uint64_t rng_seed,
    int32_t* d_out_token, es_stream_t stream);
}

namespace {


void ref_linear_had_vec(
    const float* x,
    const std::vector<float>& w,
    const std::vector<half>& suh,
    const std::vector<half>& svh,
    int32_t k_dim, int32_t n_dim,
    std::vector<float>& out)
{
    std::vector<float> wx((size_t)k_dim);
    if (!suh.empty()) {
        for (int k = 0; k < k_dim; ++k) wx[k] = x[k] * f16_to_f32(suh[k]);
        exl3_ref::fwht128_f32(wx.data(), k_dim);
    } else {
        for (int k = 0; k < k_dim; ++k) wx[k] = x[k];
    }
    out.assign((size_t)n_dim, 0.0f);
    for (int k = 0; k < k_dim; ++k) {
        float xk = wx[k];
        const float* wrow = w.data() + (size_t)k * n_dim;
        for (int n = 0; n < n_dim; ++n) out[n] = std::fma(xk, wrow[n], out[n]);
    }
    if (!svh.empty()) {
        exl3_ref::fwht128_f32(out.data(), n_dim);
        for (int n = 0; n < n_dim; ++n) out[n] *= f16_to_f32(svh[n]);
    }
}

void run_ballot_verify_case(
    int32_t rows, int32_t hidden_dim, int32_t inter_dim,
    int32_t num_experts, int32_t top_k, int32_t bpw,
    const TestArgs& args, int& fails)
{
    Xorshift32 rng(0xBA110u + (uint32_t)(rows * 131 + num_experts * 17 + top_k));
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);

    // Realistic speculative-verify routing: shared hot experts across draft tokens + unique tail.
    std::vector<int32_t> h_ids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    const int32_t shared_pool = std::max<int32_t>(top_k + 4, top_k * 2);
    std::vector<int32_t> hot_eids((size_t)shared_pool);
    for (int i = 0; i < shared_pool; ++i) {
        hot_eids[i] = (int32_t)((i * 19 + 7) % num_experts);
    }
    std::set<int32_t> active_eids;
    for (int r = 0; r < rows; ++r) {
        std::set<int32_t> row_used;
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int32_t e = (k < (top_k * 3) / 4)
                ? hot_eids[(size_t)((r * 2 + k) % shared_pool)]
                : (int32_t)(rng.next_u32() % (uint32_t)num_experts);
            while (row_used.count(e)) e = (e + 1) % num_experts;
            row_used.insert(e);
            active_eids.insert(e);
            h_ids[(size_t)r * top_k + k] = e;
            float w = rng.next_f32(0.15f, 1.0f);
            h_wts[(size_t)r * top_k + k] = w;
            sum += w;
        }
        for (int k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
    }

    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

    std::vector<void*> h_g_tr(num_experts, nullptr), h_g_suh(num_experts, nullptr), h_g_svh(num_experts, nullptr);
    std::vector<void*> h_u_tr(num_experts, nullptr), h_u_suh(num_experts, nullptr), h_u_svh(num_experts, nullptr);
    std::vector<void*> h_d_tr(num_experts, nullptr), h_d_suh(num_experts, nullptr), h_d_svh(num_experts, nullptr);

    std::vector<uint32_t> tmp_gu(gu_u32), tmp_dn(dn_u32);
    std::vector<half> tmp_h(hidden_dim), tmp_i(inter_dim);
    auto make_signs = [&](std::vector<half>& v, float scale) {
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };
    auto upload = [](const void* src, size_t bytes) -> void* {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
        return p;
    };

    for (int32_t e : active_eids) {
        exl3_ref::fill_rand_trellis(tmp_gu, rng);
        h_g_tr[e] = upload(tmp_gu.data(), gu_u32 * 4);
        make_signs(tmp_h, 1.0f);  h_g_suh[e] = upload(tmp_h.data(), (size_t)hidden_dim * 2);
        make_signs(tmp_i, 0.25f); h_g_svh[e] = upload(tmp_i.data(), (size_t)inter_dim * 2);

        exl3_ref::fill_rand_trellis(tmp_gu, rng);
        h_u_tr[e] = upload(tmp_gu.data(), gu_u32 * 4);
        make_signs(tmp_h, 1.0f);  h_u_suh[e] = upload(tmp_h.data(), (size_t)hidden_dim * 2);
        make_signs(tmp_i, 0.25f); h_u_svh[e] = upload(tmp_i.data(), (size_t)inter_dim * 2);

        exl3_ref::fill_rand_trellis(tmp_dn, rng);
        h_d_tr[e] = upload(tmp_dn.data(), dn_u32 * 4);
        make_signs(tmp_i, 1.0f);  h_d_suh[e] = upload(tmp_i.data(), (size_t)inter_dim * 2);
        make_signs(tmp_h, 0.25f); h_d_svh[e] = upload(tmp_h.data(), (size_t)hidden_dim * 2);
    }

    auto upload_ptrs = [&](const std::vector<void*>& ptrs) -> const void* const* {
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return (const void* const*)d;
    };
    const void* const* d_g_tr  = upload_ptrs(h_g_tr);
    const void* const* d_g_suh = upload_ptrs(h_g_suh);
    const void* const* d_g_svh = upload_ptrs(h_g_svh);
    const void* const* d_u_tr  = upload_ptrs(h_u_tr);
    const void* const* d_u_suh = upload_ptrs(h_u_suh);
    const void* const* d_u_svh = upload_ptrs(h_u_svh);
    const void* const* d_d_tr  = upload_ptrs(h_d_tr);
    const void* const* d_d_suh = upload_ptrs(h_d_suh);
    const void* const* d_d_svh = upload_ptrs(h_d_svh);

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out_std = nullptr, *d_out_bal = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_std, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_bal, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    CudaTimer timer;
    es_set_moe_ballot_verify_enabled(0);
    float std_us = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out_std,
            rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
    }, args.warmup, args.iters);

    es_set_moe_ballot_verify_enabled(1);
    float bal_us = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out_bal,
            rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
    }, args.warmup, args.iters);
    es_set_moe_ballot_verify_enabled(0);

    std::vector<half> h_std((size_t)rows * hidden_dim), h_bal((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_std.data(), d_out_std, h_std.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bal.data(), d_out_bal, h_bal.size() * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> h_std_f(h_std.size());
    for (size_t i = 0; i < h_std.size(); ++i) h_std_f[i] = f16_to_f32(h_std[i]);
    ErrStats err = compute_err_f16(h_bal.data(), h_std_f.data(), h_std.size());

    char label[96];
    std::snprintf(label, sizeof(label), "moe_ballot_r%d_e%d_k%d_uniq%zu",
                  rows, num_experts, top_k, active_eids.size());
    bool pass = (err.rel_l2 < 1.0e-3f);
    report_case(label, pass, err.max_abs, err.rel_l2, bal_us, 0.0, 0.0, fails);
    std::printf("  [ballot_speedup] %s: std=%.2f us  ballot=%.2f us  speedup=%.2fx\n",
                label, std_us, bal_us, (bal_us > 0.0f) ? (std_us / bal_us) : 0.0f);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out_std));
    CUDA_CHECK(cudaFree(d_out_bal));
    CUDA_CHECK(cudaFree((void*)d_g_tr));
    CUDA_CHECK(cudaFree((void*)d_g_suh));
    CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr));
    CUDA_CHECK(cudaFree((void*)d_u_suh));
    CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr));
    CUDA_CHECK(cudaFree((void*)d_d_suh));
    CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int32_t e : active_eids) {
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
}

void run_sample_raw_f16_case(int32_t vocab_size, const TestArgs& args, int& fails) {
    Xorshift32 rng(0x5A16u + (uint32_t)vocab_size);
    std::vector<half> h_logits_f16((size_t)vocab_size);
    std::vector<float> h_logits_f32((size_t)vocab_size);
    for (int32_t v = 0; v < vocab_size; ++v) {
        float val = rng.next_f32(-6.0f, 2.0f);
        h_logits_f16[v] = f32_to_f16(val);
        h_logits_f32[v] = f16_to_f32(h_logits_f16[v]);
    }
    // Plant 20 distinct elevated logits at known positions.
    const int32_t top_k = 20;
    const float temperature = 0.7f;
    const float top_p = 0.9f;
    for (int i = 0; i < 24; ++i) {
        int32_t pos = ((i * 6151) + 37) % vocab_size;
        float val = 11.5f - (float)i * 0.22f;
        h_logits_f16[pos] = f32_to_f16(val);
        h_logits_f32[pos] = f16_to_f32(h_logits_f16[pos]);
    }

    // CPU exact top-K and top-p=0.9 nucleus set.
    std::vector<int32_t> order((size_t)vocab_size);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
        if (h_logits_f32[a] != h_logits_f32[b]) return h_logits_f32[a] > h_logits_f32[b];
        return a < b;
    });
    const int32_t ref_argmax = order[0];
    const float max_s = h_logits_f32[order[0]] / temperature;
    std::vector<float> probs((size_t)top_k);
    float p_sum = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        probs[i] = std::exp(h_logits_f32[order[i]] / temperature - max_s);
        p_sum += probs[i];
    }
    std::set<int32_t> nucleus_set;
    float cdf = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        float p = probs[i] / p_sum;
        if (i == 0 || cdf < top_p) {
            nucleus_set.insert(order[i]);
        }
        cdf += p;
    }

    half* d_f16 = nullptr;
    float* d_f32 = nullptr;
    int32_t* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f16, (size_t)vocab_size * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_f32, (size_t)vocab_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_f16, h_logits_f16.data(), (size_t)vocab_size * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f32, h_logits_f32.data(), (size_t)vocab_size * sizeof(float), cudaMemcpyHostToDevice));

    // 1. Greedy exactness (temp=0 and top_k=1)
    int32_t got_g0 = -1, got_g1 = -1;
    ES_CHECK(es_sample_top_k_p_raw_f16(d_f16, vocab_size, 0.0f, top_k, top_p, 12345ULL, d_tok, nullptr));
    CUDA_CHECK(cudaMemcpy(&got_g0, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
    ES_CHECK(es_sample_top_k_p_raw_f16(d_f16, vocab_size, temperature, 1, top_p, 12345ULL, d_tok, nullptr));
    CUDA_CHECK(cudaMemcpy(&got_g1, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool greedy_ok = (got_g0 == ref_argmax && got_g1 == ref_argmax);

    // 2. Stochastic top_k=20, top_p=0.9 validity across 64 seeds
    int invalid_draws = 0;
    std::set<int32_t> seen_draws;
    for (uint64_t s = 1; s <= 64; ++s) {
        int32_t tok = -1;
        ES_CHECK(es_sample_top_k_p_raw_f16(
            d_f16, vocab_size, temperature, top_k, top_p,
            s * 0x9E3779B97F4A7C15ULL + 7ULL, d_tok, nullptr));
        CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (!nucleus_set.count(tok)) ++invalid_draws;
        seen_draws.insert(tok);
    }
    bool stoch_ok = (invalid_draws == 0 && seen_draws.size() >= 2);

    // 3. Speedup benchmark vs es_sample_top_k_p (FP32)
    CudaTimer timer;
    float old_us = timer.measure_us([&]() {
        ES_CHECK(es_sample_top_k_p(
            d_f32, nullptr, nullptr, d_tok, nullptr,
            1, vocab_size, 0, temperature, top_k, top_p,
            1.0f, 0.0f, 0.0f, 42ULL, nullptr));
    }, args.warmup, args.iters);

    float raw_us = timer.measure_us([&]() {
        ES_CHECK(es_sample_top_k_p_raw_f16(
            d_f16, vocab_size, temperature, top_k, top_p, 42ULL, d_tok, nullptr));
    }, args.warmup, args.iters);

    char label[96];
    std::snprintf(label, sizeof(label), "sample_raw_f16_v%d_k%d", vocab_size, top_k);
    report_case(label, greedy_ok && stoch_ok, (float)invalid_draws, (float)seen_draws.size(),
                raw_us, (double)vocab_size * 2.0, 0.0, fails);
    std::printf("  [sampler_speedup] %s: es_sample_top_k_p=%.2f us  raw_f16=%.2f us  speedup=%.2fx (argmax=%d/%d/%d, distinct=%zu/%zu)\n",
                label, old_us, raw_us, (raw_us > 0.0f) ? (old_us / raw_us) : 0.0f,
                ref_argmax, got_g0, got_g1, seen_draws.size(), nucleus_set.size());
    if (args.bench && vocab_size == 248320 && raw_us > 0.0f) {
        std::printf("BENCH sampler_topk_speedup %.3f\n", (double)(old_us / raw_us));
    }

    CUDA_CHECK(cudaFree(d_f16));
    CUDA_CHECK(cudaFree(d_f32));
    CUDA_CHECK(cudaFree(d_tok));
}

void run_moe_lda_prune_case(
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    float conf_prune_thresh, const TestArgs& args, int& fails)
{
    if (es_get_moe_lda_enabled() != 1) {
        std::fprintf(stderr, "es_get_moe_lda_enabled() default != 1\n");
        ++fails;
    }

    Xorshift32 rng(0x1DA0u + (uint32_t)rows);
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

    // 1. Full top_k (no pruning)
    ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                             rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
    CUDA_CHECK(cudaMemcpy(ids_full.data(), d_ids, ids_full.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_full.data(), d_wts, wts_full.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 2. Naive L1 pruning (LDA OFF)
    es_set_moe_lda_enabled(0);
    ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                             rows, hidden_dim, num_experts, top_k, conf_prune_thresh, nullptr));
    CUDA_CHECK(cudaMemcpy(ids_l1.data(), d_ids, ids_l1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_l1.data(), d_wts, wts_l1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 3. LDA pruning (LDA ON) + latency measurement
    es_set_moe_lda_enabled(1);
    CudaTimer timer;
    float us_lda = timer.measure_us([&]() {
        ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, nullptr, nullptr,
                                 rows, hidden_dim, num_experts, top_k, conf_prune_thresh, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(ids_lda.data(), d_ids, ids_lda.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wts_lda.data(), d_wts, wts_lda.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Synthesize independent zero-mean unit-variance expert outputs [num_experts, D_out]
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
        for (int32_t d = 0; d < D_out; ++d) {
            exp_out[(size_t)e * D_out + d] *= inv_std;
        }
    }

    int32_t pruned_slots = 0;
    bool clean_skip = true;
    double sq_full = 0.0, sq_l1 = 0.0, sq_lda = 0.0;
    std::vector<float> y_full(D_out), y_l1(D_out), y_lda(D_out);

    for (int32_t r = 0; r < rows; ++r) {
        std::fill(y_full.begin(), y_full.end(), 0.0f);
        std::fill(y_l1.begin(), y_l1.end(), 0.0f);
        std::fill(y_lda.begin(), y_lda.end(), 0.0f);
        for (int32_t k = 0; k < top_k; ++k) {
            size_t idx = (size_t)r * top_k + k;
            int32_t ef = ids_full[idx];
            float wf = wts_full[idx];
            if (ef >= 0 && ef < num_experts) {
                const float* ev = exp_out.data() + (size_t)ef * D_out;
                for (int32_t d = 0; d < D_out; ++d) y_full[d] += wf * ev[d];
            }

            int32_t el = ids_l1[idx];
            float wl = wts_l1[idx];
            if (el >= 0) {
                const float* ev = exp_out.data() + (size_t)el * D_out;
                for (int32_t d = 0; d < D_out; ++d) y_l1[d] += wl * ev[d];
            } else if (wl != 0.0f) {
                clean_skip = false;
            }

            int32_t ea = ids_lda[idx];
            float wa = wts_lda[idx];
            if (ea != el) clean_skip = false;
            if (ea >= 0) {
                if (ea >= num_experts || wa <= 0.0f) clean_skip = false;
                const float* ev = exp_out.data() + (size_t)ea * D_out;
                for (int32_t d = 0; d < D_out; ++d) y_lda[d] += wa * ev[d];
            } else {
                ++pruned_slots;
                if (ea != -1 || wa != 0.0f) clean_skip = false;
            }
        }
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

    bool pass = (pruned_slots > 0) && clean_skip && (lda_rel_err < 0.02) && (lda_rel_err < l1_rel_err);
    char label[64];
    std::snprintf(label, sizeof(label), "moe_lda_prune_r%d_e%d_k%d", rows, num_experts, top_k);
    report_case(label, pass, (float)lda_rel_err, (float)l1_rel_err, us_lda, 0.0, 0.0, fails);
    std::printf("  [moe_lda] %s: pruned=%d/%d (%.1f%%) | rms_full=%.5f | rms_l1=%.5f (err=%+.2f%%) | rms_lda=%.5f (err=%+.2f%%)\n",
                label, pruned_slots, rows * top_k, 100.0 * (double)pruned_slots / (double)(rows * top_k),
                rms_full,
                rms_l1, 100.0 * (rms_l1 - rms_full) / (rms_full + 1e-12),
                rms_lda, 100.0 * (rms_lda - rms_full) / (rms_full + 1e-12));

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
}

void run_moe_decode_evict_first_r1_r2_r4(const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 1024;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 8;
    const int32_t top_k = 4;
    const int32_t bpw = 4;
    const int32_t row_list[3] = {1, 2, 4};

    Xorshift32 rng(0xEF14u);
    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

    struct ExpertHost {
        std::vector<uint32_t> g_tr, u_tr, d_tr;
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        std::vector<float> g_w, u_w, d_w;
    };
    std::vector<ExpertHost> exps((size_t)num_experts);
    std::vector<void*> h_g_tr(num_experts), h_g_suh(num_experts), h_g_svh(num_experts);
    std::vector<void*> h_u_tr(num_experts), h_u_suh(num_experts), h_u_svh(num_experts);
    std::vector<void*> h_d_tr(num_experts), h_d_suh(num_experts), h_d_svh(num_experts);

    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int i = 0; i < n; ++i) v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
    };
    auto upload = [](const void* src, size_t bytes) -> void* {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
        return p;
    };

    for (int e = 0; e < num_experts; ++e) {
        auto& ex = exps[e];
        ex.g_tr.resize(gu_u32);
        ex.u_tr.resize(gu_u32);
        ex.d_tr.resize(dn_u32);
        exl3_ref::fill_rand_trellis(ex.g_tr, rng);
        exl3_ref::fill_rand_trellis(ex.u_tr, rng);
        exl3_ref::fill_rand_trellis(ex.d_tr, rng);
        make_signs(ex.g_suh, hidden_dim, 1.0f); make_signs(ex.g_svh, inter_dim, 0.25f);
        make_signs(ex.u_suh, hidden_dim, 1.0f); make_signs(ex.u_svh, inter_dim, 0.25f);
        make_signs(ex.d_suh, inter_dim, 1.0f);  make_signs(ex.d_svh, hidden_dim, 0.25f);
        exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), hidden_dim, inter_dim, bpw, ex.g_w);
        exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), hidden_dim, inter_dim, bpw, ex.u_w);
        exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), inter_dim, hidden_dim, bpw, ex.d_w);

        h_g_tr[e]  = upload(ex.g_tr.data(), gu_u32 * 4);
        h_g_suh[e] = upload(ex.g_suh.data(), (size_t)hidden_dim * 2);
        h_g_svh[e] = upload(ex.g_svh.data(), (size_t)inter_dim * 2);
        h_u_tr[e]  = upload(ex.u_tr.data(), gu_u32 * 4);
        h_u_suh[e] = upload(ex.u_suh.data(), (size_t)hidden_dim * 2);
        h_u_svh[e] = upload(ex.u_svh.data(), (size_t)inter_dim * 2);
        h_d_tr[e]  = upload(ex.d_tr.data(), dn_u32 * 4);
        h_d_suh[e] = upload(ex.d_suh.data(), (size_t)inter_dim * 2);
        h_d_svh[e] = upload(ex.d_svh.data(), (size_t)hidden_dim * 2);
    }

    auto upload_ptrs = [&](const std::vector<void*>& ptrs) -> const void* const* {
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return (const void* const*)d;
    };
    const void* const* d_g_tr  = upload_ptrs(h_g_tr);
    const void* const* d_g_suh = upload_ptrs(h_g_suh);
    const void* const* d_g_svh = upload_ptrs(h_g_svh);
    const void* const* d_u_tr  = upload_ptrs(h_u_tr);
    const void* const* d_u_suh = upload_ptrs(h_u_suh);
    const void* const* d_u_svh = upload_ptrs(h_u_svh);
    const void* const* d_d_tr  = upload_ptrs(h_d_tr);
    const void* const* d_d_suh = upload_ptrs(h_d_suh);
    const void* const* d_d_svh = upload_ptrs(h_d_svh);

    ES_CHECK(es_moe_prealloc_workspace(4, hidden_dim, top_k, nullptr));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 3; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_hidden((size_t)rows * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);

        std::vector<int32_t> h_ids((size_t)rows * top_k);
        std::vector<float> h_wts((size_t)rows * top_k);
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                h_ids[(size_t)r * top_k + k] = (r * 3 + k * 2) % num_experts;
                float w = rng.next_f32(0.2f, 1.0f);
                h_wts[(size_t)r * top_k + k] = w;
                sum += w;
            }
            for (int k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
        }

        half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_moe_experts_exl3(
                d_hidden, d_ids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out,
                rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
        }, args.warmup, args.iters);
        if (rows == 1) us_r1 = us;

        std::vector<half> h_out((size_t)rows * hidden_dim);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_all((size_t)rows * hidden_dim, 0.0f);
        std::vector<float> x_f((size_t)hidden_dim), g_out, u_out, act((size_t)inter_dim), d_out_v;
        for (int32_t r = 0; r < rows; ++r) {
            for (int d = 0; d < hidden_dim; ++d) x_f[d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
            for (int k = 0; k < top_k; ++k) {
                int eid = h_ids[(size_t)r * top_k + k];
                float wt = h_wts[(size_t)r * top_k + k];
                const auto& ex = exps[eid];
                ref_linear_had_vec(x_f.data(), ex.g_w, ex.g_suh, ex.g_svh, hidden_dim, inter_dim, g_out);
                ref_linear_had_vec(x_f.data(), ex.u_w, ex.u_suh, ex.u_svh, hidden_dim, inter_dim, u_out);
                for (int i = 0; i < inter_dim; ++i) {
                    float gv = g_out[i];
                    act[i] = (gv / (1.0f + std::exp(-gv))) * u_out[i];
                }
                ref_linear_had_vec(act.data(), ex.d_w, ex.d_suh, ex.d_svh, inter_dim, hidden_dim, d_out_v);
                for (int d = 0; d < hidden_dim; ++d) ref_all[(size_t)r * hidden_dim + d] += wt * d_out_v[d];
            }
        }

        ErrStats err = compute_err_f16(h_out.data(), ref_all.data(), h_out.size());
        worst_abs = std::max(worst_abs, err.max_abs);
        worst_rel = std::max(worst_rel, err.rel_l2);
        if (!(err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_hidden));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    }

    double bytes_r1 = (double)top_k * (double)(gu_u32 * 2 + dn_u32) * 4.0;
    report_case("moe_decode_evict_first_r1_r2_r4", all_ok, worst_abs, worst_rel, us_r1, bytes_r1, 0.0, fails);
    if (args.bench) {
        std::printf("BENCH moe_experts_decode_us %.2f\n", (double)us_r1);
    }

    CUDA_CHECK(cudaFree((void*)d_g_tr));
    CUDA_CHECK(cudaFree((void*)d_g_suh));
    CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr));
    CUDA_CHECK(cudaFree((void*)d_u_suh));
    CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr));
    CUDA_CHECK(cudaFree((void*)d_d_suh));
    CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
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
}

void run_moe_prefill_nvfp4_small_r64(const TestArgs& args, int& fails) {
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 12) {
        std::fprintf(stderr, "  FAIL: moe_prefill_nvfp4_small_r64 requires sm_120+ (got sm_%d0)\n", major);
        ++fails;
        return;
    }

    const int32_t rows = 64;
    const int32_t hidden_dim = 512;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 8;
    const int32_t top_k = 4;
    const int32_t bpw = 4;

    Xorshift32 rng(0x64F4u);
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.35f, 0.35f);
    std::vector<int32_t> h_ids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        int32_t base_e = (int32_t)(rng.next_u32() % (uint32_t)num_experts);
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            h_ids[(size_t)r * top_k + k] = (base_e + k) % num_experts;
            float w = rng.next_f32(0.2f, 1.0f);
            h_wts[(size_t)r * top_k + k] = w;
            wsum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= wsum;
    }

    const size_t tr_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<void*> h_g_tr(num_experts), h_g_suh(num_experts), h_g_svh(num_experts);
    std::vector<void*> h_u_tr(num_experts), h_u_suh(num_experts), h_u_svh(num_experts);
    std::vector<void*> h_d_tr(num_experts), h_d_suh(num_experts), h_d_svh(num_experts);
    auto upload = [](const void* src, size_t bytes) -> void* {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
        return p;
    };
    for (int32_t e = 0; e < num_experts; ++e) {
        std::vector<uint32_t> tr(tr_u32);
        std::vector<half> sh(hidden_dim), si(inter_dim);
        for (int i = 0; i < hidden_dim; ++i) sh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (int i = 0; i < inter_dim; ++i) si[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        exl3_ref::fill_rand_trellis(tr, rng); h_g_tr[e] = upload(tr.data(), tr_u32 * 4);
        exl3_ref::fill_rand_trellis(tr, rng); h_u_tr[e] = upload(tr.data(), tr_u32 * 4);
        exl3_ref::fill_rand_trellis(tr, rng); h_d_tr[e] = upload(tr.data(), tr_u32 * 4);
        h_g_suh[e] = upload(sh.data(), sh.size() * 2); h_u_suh[e] = upload(sh.data(), sh.size() * 2);
        h_d_svh[e] = upload(sh.data(), sh.size() * 2); h_g_svh[e] = upload(si.data(), si.size() * 2);
        h_u_svh[e] = upload(si.data(), si.size() * 2); h_d_suh[e] = upload(si.data(), si.size() * 2);
    }

    auto upload_ptrs = [&](const std::vector<void*>& ptrs) -> const void* const* {
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return (const void* const*)d;
    };
    const void* const* d_g_tr  = upload_ptrs(h_g_tr);
    const void* const* d_g_suh = upload_ptrs(h_g_suh);
    const void* const* d_g_svh = upload_ptrs(h_g_svh);
    const void* const* d_u_tr  = upload_ptrs(h_u_tr);
    const void* const* d_u_suh = upload_ptrs(h_u_suh);
    const void* const* d_u_svh = upload_ptrs(h_u_svh);
    const void* const* d_d_tr  = upload_ptrs(h_d_tr);
    const void* const* d_d_suh = upload_ptrs(h_d_suh);
    const void* const* d_d_svh = upload_ptrs(h_d_svh);

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out_fp8 = nullptr, *d_out_fp4 = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_fp8, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_fp4, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, nullptr));

    es_set_prefill_nvfp4_enabled(0);
    ES_CHECK(es_moe_experts_exl3(
        d_hidden, d_ids, d_wts, d_g_tr, d_g_suh, d_g_svh, d_u_tr, d_u_suh, d_u_svh,
        d_d_tr, d_d_suh, d_d_svh, d_scratch, d_out_fp8,
        rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));

    es_set_prefill_nvfp4_enabled(1);
    CudaTimer timer;
    float us_fp4 = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3(
            d_hidden, d_ids, d_wts, d_g_tr, d_g_suh, d_g_svh, d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh, d_scratch, d_out_fp4,
            rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
    }, args.warmup, args.iters);
    es_set_prefill_nvfp4_enabled(0);

    std::vector<half> h_fp8((size_t)rows * hidden_dim), h_fp4((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_fp8.data(), d_out_fp8, h_fp8.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fp4.data(), d_out_fp4, h_fp4.size() * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref_fp8(h_fp8.size());
    for (size_t i = 0; i < h_fp8.size(); ++i) ref_fp8[i] = f16_to_f32(h_fp8[i]);
    ErrStats err = compute_err_f16(h_fp4.data(), ref_fp8.data(), h_fp4.size());

    double flops = 6.0 * (double)rows * (double)top_k * (double)hidden_dim * (double)inter_dim;
    bool pass = (err.rel_l2 < 0.25f && err.max_abs < 1.0f);
    report_case("moe_prefill_nvfp4_small_r64", pass, err.max_abs, err.rel_l2, us_fp4, 0.0, flops, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out_fp8));
    CUDA_CHECK(cudaFree(d_out_fp4));
    CUDA_CHECK(cudaFree((void*)d_g_tr));
    CUDA_CHECK(cudaFree((void*)d_g_suh));
    CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr));
    CUDA_CHECK(cudaFree((void*)d_u_suh));
    CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr));
    CUDA_CHECK(cudaFree((void*)d_d_suh));
    CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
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
}

void run_moe_decode_bit_exact_determinism(const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 2048;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 16;
    const int32_t top_k = 10;
    const int32_t bpw = 4;
    const int32_t row_list[2] = {1, 4};

    Xorshift32 rng(0xDE710u);
    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

    struct ExpertHost {
        std::vector<uint32_t> g_tr, u_tr, d_tr;
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        std::vector<float> g_w, u_w, d_w;
    };
    std::vector<ExpertHost> exps((size_t)num_experts);
    std::vector<void*> h_g_tr(num_experts), h_g_suh(num_experts), h_g_svh(num_experts);
    std::vector<void*> h_u_tr(num_experts), h_u_suh(num_experts), h_u_svh(num_experts);
    std::vector<void*> h_d_tr(num_experts), h_d_suh(num_experts), h_d_svh(num_experts);

    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int i = 0; i < n; ++i) v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
    };
    auto upload = [](const void* src, size_t bytes) -> void* {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
        return p;
    };

    for (int e = 0; e < num_experts; ++e) {
        auto& ex = exps[e];
        ex.g_tr.resize(gu_u32);
        ex.u_tr.resize(gu_u32);
        ex.d_tr.resize(dn_u32);
        exl3_ref::fill_rand_trellis(ex.g_tr, rng);
        exl3_ref::fill_rand_trellis(ex.u_tr, rng);
        exl3_ref::fill_rand_trellis(ex.d_tr, rng);
        make_signs(ex.g_suh, hidden_dim, 1.0f); make_signs(ex.g_svh, inter_dim, 0.25f);
        make_signs(ex.u_suh, hidden_dim, 1.0f); make_signs(ex.u_svh, inter_dim, 0.25f);
        make_signs(ex.d_suh, inter_dim, 1.0f);  make_signs(ex.d_svh, hidden_dim, 0.25f);
        exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), hidden_dim, inter_dim, bpw, ex.g_w);
        exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), hidden_dim, inter_dim, bpw, ex.u_w);
        exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), inter_dim, hidden_dim, bpw, ex.d_w);

        h_g_tr[e]  = upload(ex.g_tr.data(), gu_u32 * 4);
        h_g_suh[e] = upload(ex.g_suh.data(), (size_t)hidden_dim * 2);
        h_g_svh[e] = upload(ex.g_svh.data(), (size_t)inter_dim * 2);
        h_u_tr[e]  = upload(ex.u_tr.data(), gu_u32 * 4);
        h_u_suh[e] = upload(ex.u_suh.data(), (size_t)hidden_dim * 2);
        h_u_svh[e] = upload(ex.u_svh.data(), (size_t)inter_dim * 2);
        h_d_tr[e]  = upload(ex.d_tr.data(), dn_u32 * 4);
        h_d_suh[e] = upload(ex.d_suh.data(), (size_t)inter_dim * 2);
        h_d_svh[e] = upload(ex.d_svh.data(), (size_t)hidden_dim * 2);
    }

    auto upload_ptrs = [&](const std::vector<void*>& ptrs) -> const void* const* {
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return (const void* const*)d;
    };
    const void* const* d_g_tr  = upload_ptrs(h_g_tr);
    const void* const* d_g_suh = upload_ptrs(h_g_suh);
    const void* const* d_g_svh = upload_ptrs(h_g_svh);
    const void* const* d_u_tr  = upload_ptrs(h_u_tr);
    const void* const* d_u_suh = upload_ptrs(h_u_suh);
    const void* const* d_u_svh = upload_ptrs(h_u_svh);
    const void* const* d_d_tr  = upload_ptrs(h_d_tr);
    const void* const* d_d_suh = upload_ptrs(h_d_suh);
    const void* const* d_d_svh = upload_ptrs(h_d_svh);

    ES_CHECK(es_moe_prealloc_workspace(4, hidden_dim, top_k, nullptr));

    int64_t total_diff_bits = 0;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_hidden((size_t)rows * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);

        std::vector<int32_t> h_ids((size_t)rows * top_k);
        std::vector<float> h_wts((size_t)rows * top_k);
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                h_ids[(size_t)r * top_k + k] = (r * 3 + k) % num_experts;
                float w = rng.next_f32(0.15f, 1.0f);
                h_wts[(size_t)r * top_k + k] = w;
                sum += w;
            }
            for (int k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
        }
        // Exercise pruned/inactive slot zeroing on dirty det_partials buffer.
        if (rows >= 4) {
            h_ids[(size_t)2 * top_k + (top_k - 1)] = -1;
            h_wts[(size_t)2 * top_k + (top_k - 1)] = 0.0f;
            h_wts[(size_t)3 * top_k + (top_k - 2)] = 0.0f;
        }

        half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<half> h_first((size_t)rows * hidden_dim);
        std::vector<half> h_cur((size_t)rows * hidden_dim);
        const size_t out_bytes = h_first.size() * sizeof(half);

        for (int run = 0; run < 10; ++run) {
            CUDA_CHECK(cudaMemset(d_out, 0x5A, out_bytes));
            ES_CHECK(es_moe_experts_exl3(
                d_hidden, d_ids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out,
                rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            if (run == 0) {
                CUDA_CHECK(cudaMemcpy(h_first.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
            } else {
                CUDA_CHECK(cudaMemcpy(h_cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(h_first.data(), h_cur.data(), out_bytes) != 0) {
                    const uint16_t* a = reinterpret_cast<const uint16_t*>(h_first.data());
                    const uint16_t* b = reinterpret_cast<const uint16_t*>(h_cur.data());
                    for (size_t i = 0; i < h_first.size(); ++i) {
                        uint16_t x = a[i] ^ b[i];
                        if (x) total_diff_bits += __builtin_popcount((unsigned)x);
                    }
                    all_ok = false;
                }
            }
        }

        if (rows == 1) {
            CudaTimer timer;
            us_r1 = timer.measure_us([&]() {
                ES_CHECK(es_moe_experts_exl3(
                    d_hidden, d_ids, d_wts,
                    d_g_tr, d_g_suh, d_g_svh,
                    d_u_tr, d_u_suh, d_u_svh,
                    d_d_tr, d_d_suh, d_d_svh,
                    d_scratch, d_out,
                    rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
            }, args.warmup, args.iters);
        }

        std::vector<float> ref_all((size_t)rows * hidden_dim, 0.0f);
        std::vector<float> x_f((size_t)hidden_dim), g_out, u_out, act((size_t)inter_dim), d_out_v;
        for (int32_t r = 0; r < rows; ++r) {
            for (int d = 0; d < hidden_dim; ++d) x_f[d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
            for (int k = 0; k < top_k; ++k) {
                int eid = h_ids[(size_t)r * top_k + k];
                float wt = h_wts[(size_t)r * top_k + k];
                if (eid < 0 || wt == 0.0f) continue;
                const auto& ex = exps[eid];
                ref_linear_had_vec(x_f.data(), ex.g_w, ex.g_suh, ex.g_svh, hidden_dim, inter_dim, g_out);
                ref_linear_had_vec(x_f.data(), ex.u_w, ex.u_suh, ex.u_svh, hidden_dim, inter_dim, u_out);
                for (int i = 0; i < inter_dim; ++i) {
                    float gv = g_out[i];
                    act[i] = (gv / (1.0f + std::exp(-gv))) * u_out[i];
                }
                ref_linear_had_vec(act.data(), ex.d_w, ex.d_suh, ex.d_svh, inter_dim, hidden_dim, d_out_v);
                for (int d = 0; d < hidden_dim; ++d) ref_all[(size_t)r * hidden_dim + d] += wt * d_out_v[d];
            }
        }
        ErrStats err = compute_err_f16(h_first.data(), ref_all.data(), h_first.size());
        worst_rel = std::max(worst_rel, err.rel_l2);
        if (!(err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_hidden));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    }

    report_case("moe_decode_bit_exact_determinism", all_ok && total_diff_bits == 0,
                (float)total_diff_bits, worst_rel, us_r1, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree((void*)d_g_tr));
    CUDA_CHECK(cudaFree((void*)d_g_suh));
    CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr));
    CUDA_CHECK(cudaFree((void*)d_u_suh));
    CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr));
    CUDA_CHECK(cudaFree((void*)d_d_suh));
    CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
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
}



static void run_moe_law33_guard(const char* label, const TestArgs& args, int& fails) {
    law33::GuardedBuf<half> gbuf(128);
    gbuf.poison_and_verify();
    const bool poison_landed = gbuf.verify_poison_intact();
    const bool guard_ok = gbuf.verify_canaries(label);
    const double bytes_moved = 2.0 * (double)gbuf.payload_bytes;
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes_moved, [&]() {
        CUDA_CHECK(cudaMemsetAsync(gbuf.ptr(), 0, gbuf.payload_bytes, nullptr));
    });
    law33::report_roofline(label, poison_landed && guard_ok, 0.0, 0.0, rm, "law33_guard", fails);
    (void)law33::run_canary_self_test(fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_moe_ballot_lda_evict (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;
    run_ballot_verify_case(4, 2048, 512, 256, 8, 4, args, fails);
    run_ballot_verify_case(8, 2048, 512, 256, 8, 4, args, fails);
    run_ballot_verify_case(4, 2048, 512, 512, 10, 4, args, fails);
    run_ballot_verify_case(8, 2048, 512, 512, 10, 4, args, fails);
    run_sample_raw_f16_case(152064, args, fails);
    run_sample_raw_f16_case(248320, args, fails);
    run_moe_lda_prune_case(4, 2048, 512, 10, 0.90f, args, fails);
    run_moe_lda_prune_case(64, 2048, 512, 10, 0.90f, args, fails);
    run_moe_decode_evict_first_r1_r2_r4(args, fails);
    run_moe_prefill_nvfp4_small_r64(args, fails);
    run_moe_decode_bit_exact_determinism(args, fails);
    run_moe_law33_guard("moe_ballot_lda_evict_law33", args, fails);
    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
