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
    int32_t budget_b, es_stream_t stream);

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

void ref_router_row_f32(
    const half* hidden_row,
    const half* gate_w,
    const half* shared_w,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    std::vector<int32_t>& ref_ids,
    std::vector<float>& ref_wts,
    float& ref_sg)
{
    std::vector<float> logits((size_t)num_experts, 0.0f);
    for (int e = 0; e < num_experts; ++e) {
        const half* w = gate_w + (size_t)e * hidden_dim;
        float acc = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) {
            acc = std::fma(f16_to_f32(hidden_row[d]), f16_to_f32(w[d]), acc);
        }
        logits[e] = acc;
    }

    std::vector<int32_t> order((size_t)num_experts);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });

    float max_l = logits[order[0]];
    ref_ids.resize((size_t)top_k);
    ref_wts.resize((size_t)top_k);
    float sum_e = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        ref_ids[k] = order[k];
        float ev = std::exp(logits[order[k]] - max_l);
        ref_wts[k] = ev;
        sum_e += ev;
    }
    float inv_sum = 1.0f / (sum_e + 1e-20f);
    for (int k = 0; k < top_k; ++k) ref_wts[k] *= inv_sum;

    if (shared_w) {
        float acc = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) {
            acc = std::fma(f16_to_f32(hidden_row[d]), f16_to_f32(shared_w[d]), acc);
        }
        ref_sg = 1.0f / (1.0f + std::exp(-acc));
    } else {
        ref_sg = 0.0f;
    }
}

void run_router_case(int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
                     const TestArgs& args, int& fails) {
    Xorshift32 rng(0xB0E0u + (uint32_t)rows);
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<half> h_gate((size_t)num_experts * hidden_dim);
    std::vector<half> h_sgw((size_t)hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.35f, 0.35f);
    fill_rand_f16(h_gate, rng, -0.35f, 0.35f);
    fill_rand_f16(h_sgw, rng, -0.35f, 0.35f);

    half *d_hidden = nullptr, *d_gate = nullptr, *d_sgw = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_sg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)rows * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, (size_t)rows * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_topk_f32(d_hidden, d_gate, d_ids, d_wts, d_sg, d_sgw,
                                 rows, hidden_dim, num_experts, top_k, 0.0f, nullptr));
    }, args.warmup, args.iters);

    std::vector<int32_t> h_ids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    std::vector<float> h_sg((size_t)rows);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sg.data(), d_sg, h_sg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify all rows for decode, or 16 evenly spaced rows for large prefill to stay <1s.
    const int32_t check_rows = std::min<int32_t>(rows, 16);
    const int32_t step = std::max<int32_t>(1, rows / check_rows);
    float max_w_err = 0.0f;
    int id_mismatches = 0;
    for (int32_t r = 0; r < rows; r += step) {
        std::vector<int32_t> r_ids;
        std::vector<float> r_wts;
        float r_sg = 0.0f;
        ref_router_row_f32(h_hidden.data() + (size_t)r * hidden_dim,
                           h_gate.data(), h_sgw.data(),
                           hidden_dim, num_experts, top_k, r_ids, r_wts, r_sg);
        max_w_err = std::max(max_w_err, std::fabs(h_sg[r] - r_sg));
        // Compare as sorted-by-id sets in case of near-tie reorderings on FP16/TensorCore GEMM.
        std::vector<std::pair<int32_t, float>> got_p((size_t)top_k), ref_p((size_t)top_k);
        for (int k = 0; k < top_k; ++k) {
            got_p[k] = {h_ids[(size_t)r * top_k + k], h_wts[(size_t)r * top_k + k]};
            ref_p[k] = {r_ids[k], r_wts[k]};
        }
        std::sort(got_p.begin(), got_p.end());
        std::sort(ref_p.begin(), ref_p.end());
        for (int k = 0; k < top_k; ++k) {
            if (got_p[k].first != ref_p[k].first) {
                ++id_mismatches;
            } else {
                max_w_err = std::max(max_w_err, std::fabs(got_p[k].second - ref_p[k].second));
            }
        }
    }

    double bytes = (rows == 1) ? (double)((size_t)num_experts * hidden_dim + hidden_dim * 2) * 2.0 : 0.0;
    double flops = (rows > 1) ? 2.0 * (double)rows * (double)hidden_dim * (double)num_experts : 0.0;
    char label[64];
    std::snprintf(label, sizeof(label), "moe_router_r%d_e%d_k%d", rows, num_experts, top_k);
    bool pass = (id_mismatches == 0 && max_w_err < 2.0e-2f);
    report_case(label, pass, max_w_err, (float)id_mismatches, us, bytes, flops, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_sgw));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_sg));
}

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

void run_experts_case(int32_t rows, int32_t hidden_dim, int32_t inter_dim,
                      int32_t num_experts, int32_t top_k, int32_t bpw,
                      const TestArgs& args, int& fails) {
    Xorshift32 rng(0xE100u + (uint32_t)rows);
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

    for (int e = 0; e < num_experts; ++e) {
        auto& ex = exps[e];
        ex.g_tr.resize(gu_u32); ex.u_tr.resize(gu_u32); ex.d_tr.resize(dn_u32);
        exl3_ref::fill_rand_trellis(ex.g_tr, rng);
        exl3_ref::fill_rand_trellis(ex.u_tr, rng);
        exl3_ref::fill_rand_trellis(ex.d_tr, rng);
        make_signs(ex.g_suh, hidden_dim, 1.0f); make_signs(ex.g_svh, inter_dim, 0.25f);
        make_signs(ex.u_suh, hidden_dim, 1.0f); make_signs(ex.u_svh, inter_dim, 0.25f);
        make_signs(ex.d_suh, inter_dim, 1.0f);  make_signs(ex.d_svh, hidden_dim, 0.25f);

        exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), hidden_dim, inter_dim, bpw, ex.g_w);
        exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), hidden_dim, inter_dim, bpw, ex.u_w);
        exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), inter_dim, hidden_dim, bpw, ex.d_w);

        auto upload = [](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, bytes));
            CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            return p;
        };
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

    ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, nullptr));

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

    std::vector<half> h_out((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Reference check on up to 16 rows for fast runtime (full coverage for rows <= 16).
    const int32_t check_rows = std::min<int32_t>(rows, 16);
    const int32_t step = std::max<int32_t>(1, rows / check_rows);
    std::vector<float> ref_sub, got_sub_f;
    std::vector<half> got_sub;
    std::vector<float> x_f((size_t)hidden_dim), g_out, u_out, act((size_t)inter_dim), d_out_v;
    for (int32_t r = 0; r < rows; r += step) {
        for (int d = 0; d < hidden_dim; ++d) x_f[d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
        std::vector<float> acc((size_t)hidden_dim, 0.0f);
        for (int k = 0; k < top_k; ++k) {
            int eid = h_ids[(size_t)r * top_k + k];
            float wt = h_wts[(size_t)r * top_k + k];
            const auto& ex = exps[eid];
            ref_linear_had_vec(x_f.data(), ex.g_w, ex.g_suh, ex.g_svh, hidden_dim, inter_dim, g_out);
            ref_linear_had_vec(x_f.data(), ex.u_w, ex.u_suh, ex.u_svh, hidden_dim, inter_dim, u_out);
            for (int i = 0; i < inter_dim; ++i) {
                float gv = g_out[i];
                float silu = gv / (1.0f + std::exp(-gv));
                act[i] = silu * u_out[i];
            }
            ref_linear_had_vec(act.data(), ex.d_w, ex.d_suh, ex.d_svh, inter_dim, hidden_dim, d_out_v);
            for (int d = 0; d < hidden_dim; ++d) acc[d] += wt * d_out_v[d];
        }
        ref_sub.insert(ref_sub.end(), acc.begin(), acc.end());
        got_sub.insert(got_sub.end(),
                       h_out.begin() + (size_t)r * hidden_dim,
                       h_out.begin() + (size_t)(r + 1) * hidden_dim);
    }

    ErrStats err = compute_err_f16(got_sub.data(), ref_sub.data(), ref_sub.size());
    double bytes = (rows == 1) ? (double)top_k * (double)(gu_u32 * 2 + dn_u32) * 4.0 : 0.0;
    double flops = (rows > 1) ? 6.0 * (double)rows * (double)top_k * (double)hidden_dim * (double)inter_dim : 0.0;
    char label[64];
    std::snprintf(label, sizeof(label), "moe_experts_r%d_h%d_i%d_k%d_bpw%d",
                  rows, hidden_dim, inter_dim, top_k, bpw);
    bool pass = (err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f);
    report_case(label, pass, err.max_abs, err.rel_l2, us, bytes, flops, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree((void*)d_g_tr));  CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr));  CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr));  CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_spec_budget_case(
    int32_t rows, int32_t top_k, int32_t num_experts, int32_t budget_b,
    bool with_shared, const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x5EC0u + (uint32_t)(rows * 31 + budget_b));
    const int32_t stride = with_shared ? (top_k + 1) : top_k;
    std::vector<int32_t> h_ids_init((size_t)rows * stride, -1);
    std::vector<float> h_wts_init((size_t)rows * stride, 0.0f);

    for (int r = 0; r < rows; ++r) {
        std::set<int32_t> used;
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int32_t e = (int32_t)(rng.next_u32() % (uint32_t)num_experts);
            while (used.count(e)) e = (e + 1) % num_experts;
            used.insert(e);
            float w = rng.next_f32(0.05f, 1.0f);
            h_ids_init[(size_t)r * stride + k] = e;
            h_wts_init[(size_t)r * stride + k] = w;
            sum += w;
        }
        for (int k = 0; k < top_k; ++k) h_wts_init[(size_t)r * stride + k] /= sum;
        if (with_shared) {
            h_ids_init[(size_t)r * stride + top_k] = num_experts;
            h_wts_init[(size_t)r * stride + top_k] = rng.next_f32(0.2f, 0.9f);
        }
    }

    // CPU reference
    std::vector<int32_t> ref_ids = h_ids_init;
    std::vector<float> ref_wts = h_wts_init;
    if (rows > 1 && budget_b > 0 && budget_b < num_experts) {
        std::vector<uint8_t> keep((size_t)num_experts, 0u);
        std::vector<float> score((size_t)num_experts, 0.0f);
        int32_t pinned = 0;
        for (int k = 0; k < top_k; ++k) {
            int32_t e = ref_ids[k];
            if (e >= 0 && e < num_experts && !keep[e]) {
                keep[e] = 2u;
                ++pinned;
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < top_k; ++k) {
                int32_t e = ref_ids[(size_t)r * stride + k];
                float w = ref_wts[(size_t)r * stride + k];
                if (e >= 0 && e < num_experts && w > 0.0f) score[e] += w;
            }
        }
        int32_t rem = std::max<int32_t>(0, budget_b - pinned);
        for (int it = 0; it < rem; ++it) {
            float bv = 0.0f;
            int32_t bi = -1;
            for (int e = 0; e < num_experts; ++e) {
                if (!keep[e] && score[e] > 0.0f &&
                    (score[e] > bv || (score[e] == bv && (bi < 0 || e < bi)))) {
                    bv = score[e];
                    bi = e;
                }
            }
            if (bi < 0) break;
            keep[bi] = 1u;
        }
        for (int r = 1; r < rows; ++r) {
            float orig_s = 0.0f, kept_s = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int32_t e = ref_ids[(size_t)r * stride + k];
                float w = ref_wts[(size_t)r * stride + k];
                if (e >= 0 && e < num_experts) {
                    orig_s += w;
                    if (keep[e]) {
                        kept_s += w;
                    } else {
                        ref_ids[(size_t)r * stride + k] = -1;
                        ref_wts[(size_t)r * stride + k] = 0.0f;
                    }
                }
            }
            if (kept_s > 0.0f && orig_s > 0.0f && kept_s != orig_s) {
                float sc = orig_s / kept_s;
                for (int k = 0; k < top_k; ++k) {
                    int32_t e = ref_ids[(size_t)r * stride + k];
                    if (e >= 0 && e < num_experts) ref_wts[(size_t)r * stride + k] *= sc;
                }
            }
        }
    }

    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids_init.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids_init.data(), h_ids_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts_init.data(), h_wts_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids_init.data(), h_ids_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts_init.data(), h_wts_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_moe_spec_budget_f32(d_ids, d_wts, rows, stride, top_k, num_experts, budget_b, nullptr));
    }, args.warmup, args.iters);

    std::vector<int32_t> h_ids(h_ids_init.size());
    std::vector<float> h_wts(h_wts_init.size());
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int mismatches = 0;
    float max_w_err = 0.0f;
    std::set<int32_t> unique_routed;
    for (int r = 0; r < rows; ++r) {
        float row_sum = 0.0f;
        bool has_kept = false;
        for (int k = 0; k < top_k; ++k) {
            size_t idx = (size_t)r * stride + k;
            if (h_ids[idx] != ref_ids[idx]) ++mismatches;
            max_w_err = std::max(max_w_err, std::fabs(h_wts[idx] - ref_wts[idx]));
            if (h_ids[idx] >= 0) {
                unique_routed.insert(h_ids[idx]);
                row_sum += h_wts[idx];
                has_kept = true;
            } else if (h_wts[idx] != 0.0f) {
                ++mismatches;
            }
        }
        // Row 0 must be 100% pinned and untouched.
        if (r == 0) {
            for (int k = 0; k < top_k; ++k) {
                if (h_ids[k] != h_ids_init[k] || std::fabs(h_wts[k] - h_wts_init[k]) > 1e-6f) ++mismatches;
            }
        }
        // Folded shared expert slot must be 100% untouched.
        if (with_shared) {
            size_t sidx = (size_t)r * stride + top_k;
            if (h_ids[sidx] != num_experts || h_wts[sidx] != h_wts_init[sidx]) ++mismatches;
        }
        if (has_kept && std::fabs(row_sum - 1.0f) > 1e-4f) ++mismatches;
    }
    int32_t max_allowed = (rows > 1 && budget_b > 0 && budget_b < num_experts)
        ? std::max(budget_b, top_k) : num_experts;
    if ((int32_t)unique_routed.size() > max_allowed) ++mismatches;

    char label[64];
    std::snprintf(label, sizeof(label), "moe_spec_budget_r%d_b%d_sh%d", rows, budget_b, with_shared ? 1 : 0);
    bool pass = (mismatches == 0 && max_w_err < 1e-4f);
    report_case(label, pass, max_w_err, (float)mismatches, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
}

void run_treewy_kv_attn_and_compact_case(const TestArgs& args, int& fails) {
    // 6-node TreeWY tree: 0 -> {1, 3}, 1 -> {2, 5}, 3 -> 4
    // base_kv = 20, page_size = 16 => page 0 (sealed NVFP4: 0..15), page 1 (FP16 open-tail: 16..25)
    const int32_t kv_layers = 2;
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t num_pages = 2;
    const int32_t base_kv = 20;
    const int32_t tree_rows = 6;
    const int32_t total_kv = base_kv + tree_rows;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    const std::vector<uint16_t> h_tree_mask = {
        0x0001u,  // node 0: {0}
        0x0003u,  // node 1: {0, 1}
        0x0007u,  // node 2: {0, 1, 2}
        0x0009u,  // node 3: {0, 3}
        0x0019u,  // node 4: {0, 3, 4}
        0x0023u,  // node 5: {0, 1, 5}
    };
    const std::vector<int32_t> h_accept_path = {0, 3, 4};
    const int32_t keep_n = (int32_t)h_accept_path.size();

    Xorshift32 rng(0x73EEu);
    const size_t pk_per_layer = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_per_layer = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_per_layer = (size_t)num_pages * num_kv_heads * head_dim;
    const size_t fp16_slots = 1;
    const size_t sk_per_layer_elems = fp16_slots * 2 * (size_t)page_size * num_kv_heads * head_dim;

    std::vector<uint8_t> h_k_pk((size_t)kv_layers * pk_per_layer);
    std::vector<uint8_t> h_v_pk((size_t)kv_layers * pk_per_layer);
    std::vector<uint8_t> h_k_sc((size_t)kv_layers * sc_per_layer);
    std::vector<uint8_t> h_v_sc((size_t)kv_layers * sc_per_layer);
    std::vector<half> h_k_mean((size_t)kv_layers * km_per_layer);
    std::vector<half> h_sealkv((size_t)kv_layers * sk_per_layer_elems);
    std::vector<half> h_q((size_t)tree_rows * num_q_heads * head_dim);

    for (size_t i = 0; i < h_k_pk.size(); ++i) {
        h_k_pk[i] = (uint8_t)(rng.next_u32() & 0xFFu);
        h_v_pk[i] = (uint8_t)(rng.next_u32() & 0xFFu);
    }
    // Use clean positive FP8 E4M3 scale bytes (0x38 = 1.0f, 0x34 = 0.75f, 0x30 = 0.5f)
    const uint8_t sc_choices[4] = {0x28u, 0x30u, 0x34u, 0x38u};
    for (size_t i = 0; i < h_k_sc.size(); ++i) {
        h_k_sc[i] = sc_choices[rng.next_u32() & 3u];
        h_v_sc[i] = sc_choices[rng.next_u32() & 3u];
    }
    fill_rand_f16(h_k_mean, rng, -0.2f, 0.2f);
    fill_rand_f16(h_sealkv, rng, -0.5f, 0.5f);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);

    // Physical page 0 -> sealed (-1), physical page 1 -> FP16 slot 0
    const std::vector<int32_t> h_page_fp16_slot = {-1, 0};
    const std::vector<int32_t> h_block_table = {0, 1};
    const std::vector<int32_t> h_seqlens = {base_kv};

    auto decode_e2m1 = [](uint8_t nib) -> float {
        static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        float v = lut[nib & 7u];
        return (nib & 8u) ? -v : v;
    };
    auto decode_e4m3 = [](uint8_t b) -> float {
        int exp = (b >> 3) & 0xF;
        int man = b & 0x7;
        float val = (exp == 0) ? ((float)man / 8.0f * std::ldexp(1.0f, -6))
                               : ((1.0f + (float)man / 8.0f) * std::ldexp(1.0f, exp - 7));
        return (b & 0x80u) ? -val : val;
    };

    // CPU exact reference for layer 0 TreeWY attention
    std::vector<float> ref_out((size_t)tree_rows * num_q_heads * head_dim, 0.0f);
    const int g_ratio = num_q_heads / num_kv_heads;
    const size_t slot_plane = (size_t)page_size * num_kv_heads * head_dim;
    for (int qr = 0; qr < tree_rows; ++qr) {
        uint16_t mask = h_tree_mask[qr];
        for (int qh = 0; qh < num_q_heads; ++qh) {
            int kvh = qh / g_ratio;
            std::vector<float> scores((size_t)total_kv, -1e30f);
            float max_s = -1e30f;
            for (int pos = 0; pos < total_kv; ++pos) {
                if (pos >= base_kv && (((mask >> (pos - base_kv)) & 1u) == 0u)) continue;
                int p = pos / page_size;
                int t = pos % page_size;
                int phys = h_block_table[p];
                int fslot = h_page_fp16_slot[phys];
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float qv = f16_to_f32(h_q[((size_t)qr * num_q_heads + qh) * head_dim + d]);
                    float kv = 0.0f;
                    if (fslot >= 0) {
                        size_t off = ((size_t)fslot * 2 + 0) * slot_plane + ((size_t)t * num_kv_heads + kvh) * head_dim + d;
                        kv = f16_to_f32(h_sealkv[off]);
                    } else {
                        size_t pk_off = ((size_t)phys * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2) + (d / 2);
                        size_t sc_off = ((size_t)phys * page_size + t) * (num_kv_heads * (head_dim / 16)) + kvh * (head_dim / 16) + (d / 16);
                        uint8_t byte = h_k_pk[pk_off];
                        float ke = decode_e2m1((d & 1) ? (byte >> 4) : (byte & 0xFu));
                        float km = f16_to_f32(h_k_mean[((size_t)phys * num_kv_heads + kvh) * head_dim + d]);
                        kv = ke * decode_e4m3(h_k_sc[sc_off]) + km;
                    }
                    dot += qv * kv;
                }
                scores[pos] = dot * sm_scale;
                max_s = std::max(max_s, scores[pos]);
            }
            float l_sum = 0.0f;
            std::vector<float> acc((size_t)head_dim, 0.0f);
            for (int pos = 0; pos < total_kv; ++pos) {
                if (scores[pos] <= -1e29f) continue;
                float w = std::exp(scores[pos] - max_s);
                l_sum += w;
                int p = pos / page_size;
                int t = pos % page_size;
                int phys = h_block_table[p];
                int fslot = h_page_fp16_slot[phys];
                for (int d = 0; d < head_dim; ++d) {
                    float vv = 0.0f;
                    if (fslot >= 0) {
                        size_t off = ((size_t)fslot * 2 + 1) * slot_plane + ((size_t)t * num_kv_heads + kvh) * head_dim + d;
                        vv = f16_to_f32(h_sealkv[off]);
                    } else {
                        size_t pk_off = ((size_t)phys * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2) + (d / 2);
                        size_t sc_off = ((size_t)phys * page_size + t) * (num_kv_heads * (head_dim / 16)) + kvh * (head_dim / 16) + (d / 16);
                        uint8_t byte = h_v_pk[pk_off];
                        float ve = decode_e2m1((d & 1) ? (byte >> 4) : (byte & 0xFu));
                        vv = ve * decode_e4m3(h_v_sc[sc_off]);
                    }
                    acc[d] += w * vv;
                }
            }
            for (int d = 0; d < head_dim; ++d) {
                ref_out[((size_t)qr * num_q_heads + qh) * head_dim + d] = acc[d] / l_sum;
            }
        }
    }

    uint8_t *d_k_pk = nullptr, *d_v_pk = nullptr, *d_k_sc = nullptr, *d_v_sc = nullptr;
    half *d_k_mean = nullptr, *d_sealkv = nullptr, *d_q = nullptr, *d_out = nullptr;
    int32_t *d_page_fp16_slot = nullptr, *d_block_table = nullptr, *d_seqlens = nullptr, *d_accept_path = nullptr;
    uint16_t* d_tree_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k_pk, h_k_pk.size()));
    CUDA_CHECK(cudaMalloc(&d_v_pk, h_v_pk.size()));
    CUDA_CHECK(cudaMalloc(&d_k_sc, h_k_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_v_sc, h_v_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_k_mean, h_k_mean.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sealkv, h_sealkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_page_fp16_slot, h_page_fp16_slot.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_block_table, h_block_table.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seqlens, h_seqlens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tree_mask, h_tree_mask.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_accept_path, h_accept_path.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_k_pk, h_k_pk.data(), h_k_pk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_pk, h_v_pk.data(), h_v_pk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_sc, h_k_sc.data(), h_k_sc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_sc, h_v_sc.data(), h_v_sc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_mean, h_k_mean.data(), h_k_mean.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sealkv, h_sealkv.data(), h_sealkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_page_fp16_slot, h_page_fp16_slot.data(), h_page_fp16_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_block_table, h_block_table.data(), h_block_table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seqlens, h_seqlens.data(), h_seqlens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tree_mask, h_tree_mask.data(), h_tree_mask.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_accept_path, h_accept_path.data(), h_accept_path.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    EsGraphDesc desc{};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = tree_rows;
    desc.d_cache_seqlens = d_seqlens;
    desc.d_block_table = d_block_table;
    desc.d_row_ids = nullptr;

    CudaTimer timer;
    float attn_us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_decode_tree(
            d_q, d_k_pk, d_k_sc, d_k_mean, d_v_pk, d_v_sc, d_sealkv,
            d_page_fp16_slot, &desc, d_out, num_q_heads, num_kv_heads, head_dim,
            page_size, sm_scale, nullptr, 0, tree_rows, d_tree_mask, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_out(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_out.data(), ref_out.data(), ref_out.size());
    bool attn_pass = (err.max_abs < 1.5e-2f && err.rel_l2 < 1.5e-2f);
    report_case("treewy_paged_attn_n6", attn_pass, err.max_abs, err.rel_l2, attn_us, 0.0, 0.0, fails);

    // Compact accepted path [0, 3, 4] into contiguous [base_kv .. base_kv + 2] across both layers
    const int64_t l_k_st = (int64_t)pk_per_layer;
    const int64_t l_ks_st = (int64_t)sc_per_layer;
    const int64_t l_sk_st = (int64_t)(sk_per_layer_elems * sizeof(half));
    float comp_us = timer.measure_us([&]() {
        CUDA_CHECK(cudaMemcpy(d_k_pk, h_k_pk.data(), h_k_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_pk, h_v_pk.data(), h_v_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_sc, h_k_sc.data(), h_k_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_sc, h_v_sc.data(), h_v_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sealkv, h_sealkv.data(), h_sealkv.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_kv_compact_accepted_path(
            d_k_pk, d_k_sc, d_v_pk, d_v_sc, d_sealkv, d_page_fp16_slot,
            d_block_table, d_accept_path, base_kv, keep_n, kv_layers,
            l_k_st, l_ks_st, l_k_st, l_ks_st, l_sk_st,
            num_pages, num_kv_heads, head_dim, page_size, nullptr));
    }, 1, 1);

    std::vector<uint8_t> got_k_pk(h_k_pk.size()), got_v_pk(h_v_pk.size());
    std::vector<uint8_t> got_k_sc(h_k_sc.size()), got_v_sc(h_v_sc.size());
    std::vector<half> got_sealkv(h_sealkv.size());
    CUDA_CHECK(cudaMemcpy(got_k_pk.data(), d_k_pk, got_k_pk.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_v_pk.data(), d_v_pk, got_v_pk.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_k_sc.data(), d_k_sc, got_k_sc.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_v_sc.data(), d_v_sc, got_v_sc.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sealkv.data(), d_sealkv, got_sealkv.size() * sizeof(half), cudaMemcpyDeviceToHost));

    int comp_mismatches = 0;
    for (int l = 0; l < kv_layers; ++l) {
        for (int i = 0; i < keep_n; ++i) {
            int src_pos = base_kv + h_accept_path[i];
            int dst_pos = base_kv + i;
            int src_phys = h_block_table[src_pos / page_size];
            int dst_phys = h_block_table[dst_pos / page_size];
            int src_t = src_pos % page_size;
            int dst_t = dst_pos % page_size;
            size_t pk_tok = (size_t)num_kv_heads * (head_dim / 2);
            size_t sc_tok = (size_t)num_kv_heads * (head_dim / 16);
            size_t src_pk = (size_t)l * pk_per_layer + ((size_t)src_phys * page_size + src_t) * pk_tok;
            size_t dst_pk = (size_t)l * pk_per_layer + ((size_t)dst_phys * page_size + dst_t) * pk_tok;
            if (std::memcmp(&got_k_pk[dst_pk], &h_k_pk[src_pk], pk_tok) != 0) ++comp_mismatches;
            if (std::memcmp(&got_v_pk[dst_pk], &h_v_pk[src_pk], pk_tok) != 0) ++comp_mismatches;
            size_t src_sc = (size_t)l * sc_per_layer + ((size_t)src_phys * page_size + src_t) * sc_tok;
            size_t dst_sc = (size_t)l * sc_per_layer + ((size_t)dst_phys * page_size + dst_t) * sc_tok;
            if (std::memcmp(&got_k_sc[dst_sc], &h_k_sc[src_sc], sc_tok) != 0) ++comp_mismatches;
            if (std::memcmp(&got_v_sc[dst_sc], &h_v_sc[src_sc], sc_tok) != 0) ++comp_mismatches;
            int src_slot = h_page_fp16_slot[src_phys];
            int dst_slot = h_page_fp16_slot[dst_phys];
            size_t tok_elems = (size_t)num_kv_heads * head_dim;
            for (int plane = 0; plane < 2; ++plane) {
                size_t s_off = (size_t)l * sk_per_layer_elems + ((size_t)src_slot * 2 + plane) * slot_plane + (size_t)src_t * tok_elems;
                size_t d_off = (size_t)l * sk_per_layer_elems + ((size_t)dst_slot * 2 + plane) * slot_plane + (size_t)dst_t * tok_elems;
                if (std::memcmp(&got_sealkv[d_off], &h_sealkv[s_off], tok_elems * sizeof(half)) != 0) ++comp_mismatches;
            }
        }
    }
    report_case("treewy_kv_compact_l2_k3", comp_mismatches == 0, (float)comp_mismatches, 0.0f, comp_us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_k_pk)); CUDA_CHECK(cudaFree(d_v_pk));
    CUDA_CHECK(cudaFree(d_k_sc)); CUDA_CHECK(cudaFree(d_v_sc));
    CUDA_CHECK(cudaFree(d_k_mean)); CUDA_CHECK(cudaFree(d_sealkv));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_page_fp16_slot)); CUDA_CHECK(cudaFree(d_block_table));
    CUDA_CHECK(cudaFree(d_seqlens)); CUDA_CHECK(cudaFree(d_tree_mask));
    CUDA_CHECK(cudaFree(d_accept_path));
}

void run_treewy_ple_case(const TestArgs& args, int& fails) {
    // 6-node tree with depth 4 so dilation=3 tap hits tree ancestor 0 at node 5
    // parent: 0<-1<-2<-5, 0<-3<-4
    const int32_t rows = 6;
    const int32_t hidden_dim = 128;
    const int32_t hc_mult = 2;
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t conv_k = 4;
    const int32_t dilation = 3;
    const int32_t win = (conv_k - 1) * dilation;  // 9
    const float eps = 1e-6f;
    const std::vector<int32_t> h_parent = {-1, 0, 1, 0, 3, 2};
    const std::vector<int32_t> h_path = {0, 1, 2, 5};
    const int32_t keep_n = (int32_t)h_path.size();

    Xorshift32 rng(0x91E0u);
    std::vector<float> h_streams_init((size_t)rows * hc_hidden);
    std::vector<half> h_key((size_t)rows * hc_hidden);
    std::vector<half> h_val((size_t)rows * hidden_dim);
    std::vector<half> h_nk((size_t)hc_hidden), h_nq((size_t)hc_hidden), h_nc((size_t)hc_hidden);
    std::vector<half> h_cw((size_t)hc_hidden * conv_k);
    std::vector<float> h_conv_init((size_t)win * hc_hidden);
    fill_rand_f32(h_streams_init, rng, -0.5f, 0.5f);
    fill_rand_f16(h_key, rng, -0.4f, 0.4f);
    fill_rand_f16(h_val, rng, -0.4f, 0.4f);
    fill_rand_f16(h_nk, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nq, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nc, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f32(h_conv_init, rng, -0.5f, 0.5f);

    // CPU exact reference
    std::vector<float> ref_streams = h_streams_init;
    std::vector<float> ref_gn((size_t)rows * hc_hidden, 0.0f);
    const float gate_scale = 1.0f / std::sqrt((float)hidden_dim);
    for (int h = 0; h < hc_mult; ++h) {
        int base = h * hidden_dim;
        for (int r = 0; r < rows; ++r) {
            size_t s_base = (size_t)r * hc_hidden + base;
            size_t v_base = (size_t)r * hidden_dim;
            float sq_k = 0.0f, sq_q = 0.0f;
            for (int d = 0; d < hidden_dim; ++d) {
                float kv = f16_to_f32(h_key[s_base + d]);
                float qv = ref_streams[s_base + d];
                sq_k += kv * kv;
                sq_q += qv * qv;
            }
            float inv_k = 1.0f / std::sqrt(sq_k / (float)hidden_dim + eps);
            float inv_q = 1.0f / std::sqrt(sq_q / (float)hidden_dim + eps);
            float dot = 0.0f;
            for (int d = 0; d < hidden_dim; ++d) {
                float kn = f16_to_f32(h_key[s_base + d]) * inv_k * (1.0f + f16_to_f32(h_nk[base + d]));
                float qn = ref_streams[s_base + d] * inv_q * (1.0f + f16_to_f32(h_nq[base + d]));
                dot += qn * kn;
            }
            float g = dot * gate_scale;
            float ag = std::max(std::fabs(g), 1e-6f);
            float ss = (g > 0.0f) ? std::sqrt(ag) : ((g < 0.0f) ? -std::sqrt(ag) : 0.0f);
            float sig = 1.0f / (1.0f + std::exp(-ss));
            float sq_c = 0.0f;
            for (int d = 0; d < hidden_dim; ++d) {
                float gv = sig * f16_to_f32(h_val[v_base + d]);
                ref_streams[s_base + d] += gv;
                sq_c += gv * gv;
            }
            float inv_c = 1.0f / std::sqrt(sq_c / (float)hidden_dim + eps);
            for (int d = 0; d < hidden_dim; ++d) {
                float gv = sig * f16_to_f32(h_val[v_base + d]);
                float gn = gv * inv_c * (1.0f + f16_to_f32(h_nc[base + d]));
                ref_gn[s_base + d] = gn;
                int c = base + d;
                float csum = gn * f16_to_f32(h_cw[(size_t)c * conv_k + (conv_k - 1)]);
                for (int tap = 0; tap < conv_k - 1; ++tap) {
                    int cur = r;
                    int rem = (conv_k - 1 - tap) * dilation;
                    while (rem > 0 && cur >= 0) {
                        cur = h_parent[cur];
                        --rem;
                    }
                    float hv = 0.0f;
                    if (cur >= 0) {
                        hv = ref_gn[(size_t)cur * hc_hidden + base + d];
                    } else {
                        int ht = win - 1 - rem;
                        if (ht >= 0 && ht < win) hv = h_conv_init[(size_t)ht * hc_hidden + base + d];
                    }
                    csum += hv * f16_to_f32(h_cw[(size_t)c * conv_k + tap]);
                }
                ref_streams[s_base + d] += csum / (1.0f + std::exp(-csum));
            }
        }
    }
    std::vector<float> ref_conv_commit((size_t)win * hc_hidden, 0.0f);
    for (int t = 0; t < win; ++t) {
        int src = keep_n + t;
        for (int c = 0; c < hc_hidden; ++c) {
            ref_conv_commit[(size_t)t * hc_hidden + c] = (src < win)
                ? h_conv_init[(size_t)src * hc_hidden + c]
                : ref_gn[(size_t)h_path[src - win] * hc_hidden + c];
        }
    }

    float *d_streams = nullptr, *d_conv = nullptr, *d_stage = nullptr;
    half *d_key = nullptr, *d_val = nullptr, *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr, *d_cw = nullptr;
    int32_t *d_slots = nullptr, *d_parent = nullptr, *d_path = nullptr;
    int32_t zero_slot = 0;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv, h_conv_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage, h_conv_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nk, h_nk.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nq, h_nq.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nc, h_nc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_parent, h_parent.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_path, h_path.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &zero_slot, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_parent, h_parent.data(), h_parent.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_path, h_path.data(), h_path.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_stage, h_conv_init.data(), h_conv_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float ple_us = timer.measure_us([&]() {
        CUDA_CHECK(cudaMemcpy(d_streams, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_conv, h_conv_init.data(), h_conv_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_ple_inject_verify_tree_f32(
            d_streams, d_key, d_val, d_nk, d_nq, d_nc, d_cw, d_conv, d_slots,
            rows, hidden_dim, hc_mult, conv_k, dilation, 1, eps, d_parent, nullptr));
    }, args.warmup, args.iters);

    std::vector<float> got_streams(h_streams_init.size());
    std::vector<float> got_conv_after_verify(h_conv_init.size());
    CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_conv_after_verify.data(), d_conv, got_conv_after_verify.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_s_err = 0.0f;
    for (size_t i = 0; i < got_streams.size(); ++i) {
        max_s_err = std::max(max_s_err, std::fabs(got_streams[i] - ref_streams[i]));
    }
    float max_ro_err = 0.0f;
    for (size_t i = 0; i < got_conv_after_verify.size(); ++i) {
        max_ro_err = std::max(max_ro_err, std::fabs(got_conv_after_verify[i] - h_conv_init[i]));
    }
    report_case("treewy_ple_inject_n6_d3", max_s_err < 1e-4f && max_ro_err == 0.0f, max_s_err, max_ro_err, ple_us, 0.0, 0.0, fails);

    float commit_us = timer.measure_us([&]() {
        ES_CHECK(es_ple_commit_verify_path_f32(d_conv, d_stage, d_path, keep_n, win, hc_hidden, nullptr));
    }, 1, 1);

    std::vector<float> got_commit(h_conv_init.size());
    CUDA_CHECK(cudaMemcpy(got_commit.data(), d_conv, got_commit.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_c_err = 0.0f;
    for (size_t i = 0; i < got_commit.size(); ++i) {
        max_c_err = std::max(max_c_err, std::fabs(got_commit[i] - ref_conv_commit[i]));
    }
    report_case("treewy_ple_commit_path_k4", max_c_err < 1e-5f, max_c_err, 0.0f, commit_us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_conv)); CUDA_CHECK(cudaFree(d_stage));
    CUDA_CHECK(cudaFree(d_key)); CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_nk)); CUDA_CHECK(cudaFree(d_nq)); CUDA_CHECK(cudaFree(d_nc)); CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_slots)); CUDA_CHECK(cudaFree(d_parent)); CUDA_CHECK(cudaFree(d_path));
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

    CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out_std)); CUDA_CHECK(cudaFree(d_out_bal));
    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int32_t e : active_eids) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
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
        ex.g_tr.resize(gu_u32); ex.u_tr.resize(gu_u32); ex.d_tr.resize(dn_u32);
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

        CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    }

    double bytes_r1 = (double)top_k * (double)(gu_u32 * 2 + dn_u32) * 4.0;
    report_case("moe_decode_evict_first_r1_r2_r4", all_ok, worst_abs, worst_rel, us_r1, bytes_r1, 0.0, fails);
    if (args.bench) {
        std::printf("BENCH moe_experts_decode_us %.2f\n", (double)us_r1);
    }

    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_prefill_nvfp4_small_r64(const TestArgs& args, int& fails) {
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 12) {
        std::printf("  [SKIP] moe_prefill_nvfp4_small_r64 (sm_%d0 < sm_120)\n", major);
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

    CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out_fp8)); CUDA_CHECK(cudaFree(d_out_fp4));
    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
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
        ex.g_tr.resize(gu_u32); ex.u_tr.resize(gu_u32); ex.d_tr.resize(dn_u32);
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

        CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    }

    report_case("moe_decode_bit_exact_determinism", all_ok && total_diff_bits == 0,
                (float)total_diff_bits, worst_rel, us_r1, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_prefill_bit_exact_determinism(const TestArgs& args, int& fails) {
    const int32_t rows = 64;
    const int32_t hidden_dim = 2048;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 16;
    const int32_t top_k = 10;
    const int32_t bpw = 4;

    Xorshift32 rng(0xDE764u);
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
        ex.g_tr.resize(gu_u32); ex.u_tr.resize(gu_u32); ex.d_tr.resize(dn_u32);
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
    // Exercise pruned/inactive slots on det_partials zeroing.
    h_ids[(size_t)8 * top_k + (top_k - 1)] = -1;
    h_wts[(size_t)8 * top_k + (top_k - 1)] = 0.0f;
    h_wts[(size_t)16 * top_k + (top_k - 2)] = 0.0f;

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

    ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, nullptr));

    std::vector<half> h_first((size_t)rows * hidden_dim);
    std::vector<half> h_cur((size_t)rows * hidden_dim);
    const size_t out_bytes = h_first.size() * sizeof(half);

    int64_t total_diff_bits = 0;
    int64_t non_finite = 0;
    bool all_ok = true;

    for (int run = 0; run < 10; ++run) {
        // Poison out_f16 with FP16 quiet NaN (0x7E7E) before each run.
        CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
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
            for (size_t i = 0; i < h_first.size(); ++i) {
                if (!std::isfinite(f16_to_f32(h_first[i]))) {
                    ++non_finite;
                    all_ok = false;
                }
            }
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

    // CPU reference accuracy check on 8 evenly-spaced rows (including pruned rows 8 and 16).
    const int32_t step = rows / 8;
    std::vector<float> ref_sub;
    std::vector<half> got_sub;
    std::vector<float> x_f((size_t)hidden_dim), g_out, u_out, act((size_t)inter_dim), d_out_v;
    for (int32_t r = 0; r < rows; r += step) {
        for (int d = 0; d < hidden_dim; ++d) x_f[d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
        std::vector<float> acc((size_t)hidden_dim, 0.0f);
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
            for (int d = 0; d < hidden_dim; ++d) acc[d] += wt * d_out_v[d];
        }
        for (int d = 0; d < hidden_dim; ++d) {
            ref_sub.push_back(acc[d]);
            got_sub.push_back(h_first[(size_t)r * hidden_dim + d]);
        }
    }
    ErrStats err = compute_err_f16(got_sub.data(), ref_sub.data(), got_sub.size());
    if (!(err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f)) all_ok = false;

    report_case("moe_prefill_bit_exact_determinism",
                all_ok && non_finite == 0 && total_diff_bits == 0,
                (float)total_diff_bits, err.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_prefill_nvfp4_bit_exact_determinism_case(
    int32_t rows, const char* name, bool require_nvfp4_vs_fp8_diff, const TestArgs& args, int& fails)
{
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 12) {
        std::printf("  [SKIP] %s (sm_%d0 < sm_120)\n", name, major);
        return;
    }

    const int32_t hidden_dim = 2048;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 16;
    const int32_t top_k = 10;
    const int32_t bpw = 4;

    Xorshift32 rng(0xDE74F4u ^ (uint32_t)rows);
    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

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
        std::vector<uint32_t> g_tr(gu_u32), u_tr(gu_u32), d_tr(dn_u32);
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        exl3_ref::fill_rand_trellis(g_tr, rng);
        exl3_ref::fill_rand_trellis(u_tr, rng);
        exl3_ref::fill_rand_trellis(d_tr, rng);
        make_signs(g_suh, hidden_dim, 1.0f); make_signs(g_svh, inter_dim, 0.25f);
        make_signs(u_suh, hidden_dim, 1.0f); make_signs(u_svh, inter_dim, 0.25f);
        make_signs(d_suh, inter_dim, 1.0f);  make_signs(d_svh, hidden_dim, 0.25f);

        h_g_tr[e]  = upload(g_tr.data(), gu_u32 * 4);
        h_g_suh[e] = upload(g_suh.data(), (size_t)hidden_dim * 2);
        h_g_svh[e] = upload(g_svh.data(), (size_t)inter_dim * 2);
        h_u_tr[e]  = upload(u_tr.data(), gu_u32 * 4);
        h_u_suh[e] = upload(u_suh.data(), (size_t)hidden_dim * 2);
        h_u_svh[e] = upload(u_svh.data(), (size_t)inter_dim * 2);
        h_d_tr[e]  = upload(d_tr.data(), dn_u32 * 4);
        h_d_suh[e] = upload(d_suh.data(), (size_t)inter_dim * 2);
        h_d_svh[e] = upload(d_svh.data(), (size_t)hidden_dim * 2);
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
    // Exercise pruned/inactive slots on det_partials zeroing.
    h_ids[(size_t)8 * top_k + (top_k - 1)] = -1;
    h_wts[(size_t)8 * top_k + (top_k - 1)] = 0.0f;
    h_wts[(size_t)16 * top_k + (top_k - 2)] = 0.0f;

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr, *d_out_fp8 = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_fp8, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_moe_prealloc_workspace(rows, hidden_dim, top_k, nullptr));

    // FP8 path: run 10x with NaN-poisoned output on r>=256 (hits try_moe_exl3_fp8_strided_cublas)
    // and capture reference output for sanity accuracy check.
    std::vector<half> h_first((size_t)rows * hidden_dim);
    std::vector<half> h_cur((size_t)rows * hidden_dim);
    std::vector<half> h_fp8((size_t)rows * hidden_dim);
    const size_t out_bytes = h_first.size() * sizeof(half);

    int64_t total_diff_bits = 0;
    int64_t non_finite = 0;
    bool all_ok = true;

    es_set_prefill_nvfp4_enabled(0);
    const int fp8_runs = require_nvfp4_vs_fp8_diff ? 10 : 1;
    for (int run = 0; run < fp8_runs; ++run) {
        CUDA_CHECK(cudaMemset(d_out_fp8, 0x7E, out_bytes));
        ES_CHECK(es_moe_experts_exl3(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out_fp8,
            rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (run == 0) {
            CUDA_CHECK(cudaMemcpy(h_fp8.data(), d_out_fp8, out_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_fp8.size(); ++i) {
                if (!std::isfinite(f16_to_f32(h_fp8[i]))) {
                    ++non_finite;
                    all_ok = false;
                }
            }
        } else {
            CUDA_CHECK(cudaMemcpy(h_cur.data(), d_out_fp8, out_bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(h_fp8.data(), h_cur.data(), out_bytes) != 0) {
                const uint16_t* a = reinterpret_cast<const uint16_t*>(h_fp8.data());
                const uint16_t* b = reinterpret_cast<const uint16_t*>(h_cur.data());
                for (size_t i = 0; i < h_fp8.size(); ++i) {
                    uint16_t x = a[i] ^ b[i];
                    if (x) total_diff_bits += __builtin_popcount((unsigned)x);
                }
                all_ok = false;
            }
        }
    }

    es_set_prefill_nvfp4_enabled(1);

    for (int run = 0; run < 10; ++run) {
        // Poison out_f16 with FP16 quiet NaN (0x7E7E) before each run.
        CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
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
            for (size_t i = 0; i < h_first.size(); ++i) {
                if (!std::isfinite(f16_to_f32(h_first[i]))) {
                    ++non_finite;
                    all_ok = false;
                }
            }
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
    es_set_prefill_nvfp4_enabled(0);

    std::vector<float> ref_fp8(h_fp8.size());
    for (size_t i = 0; i < h_fp8.size(); ++i) ref_fp8[i] = f16_to_f32(h_fp8[i]);
    ErrStats err = compute_err_f16(h_first.data(), ref_fp8.data(), h_first.size());
    if (!(err.rel_l2 < 0.30f)) all_ok = false;
    if (require_nvfp4_vs_fp8_diff && !(err.rel_l2 > 0.0f)) all_ok = false;

    report_case(name,
                all_ok && non_finite == 0 && total_diff_bits == 0,
                (float)total_diff_bits, err.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_out_fp8));
    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_decode_graph_survives_prefill_growth(const TestArgs& /*args*/, int& fails) {
    const int32_t hidden_dim = 1024;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 8;
    const int32_t top_k = 4;
    const int32_t bpw = 4;
    const int32_t pre_rows_1 = 128;  // 128 * 4 * 1024 = 524288 floats
    const int32_t pre_rows_2 = 512;  // 512 * 4 * 1024 = 2097152 floats (forces realloc + cudaFree)

    Xorshift32 rng(0x6BA941u);
    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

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
        std::vector<uint32_t> g_tr(gu_u32), u_tr(gu_u32), d_tr(dn_u32);
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        exl3_ref::fill_rand_trellis(g_tr, rng);
        exl3_ref::fill_rand_trellis(u_tr, rng);
        exl3_ref::fill_rand_trellis(d_tr, rng);
        make_signs(g_suh, hidden_dim, 1.0f); make_signs(g_svh, inter_dim, 0.25f);
        make_signs(u_suh, hidden_dim, 1.0f); make_signs(u_svh, inter_dim, 0.25f);
        make_signs(d_suh, inter_dim, 1.0f);  make_signs(d_svh, hidden_dim, 0.25f);
        h_g_tr[e]  = upload(g_tr.data(), gu_u32 * 4);
        h_g_suh[e] = upload(g_suh.data(), (size_t)hidden_dim * 2);
        h_g_svh[e] = upload(g_svh.data(), (size_t)inter_dim * 2);
        h_u_tr[e]  = upload(u_tr.data(), gu_u32 * 4);
        h_u_suh[e] = upload(u_suh.data(), (size_t)hidden_dim * 2);
        h_u_svh[e] = upload(u_svh.data(), (size_t)inter_dim * 2);
        h_d_tr[e]  = upload(d_tr.data(), dn_u32 * 4);
        h_d_suh[e] = upload(d_suh.data(), (size_t)inter_dim * 2);
        h_d_svh[e] = upload(d_svh.data(), (size_t)hidden_dim * 2);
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

    std::vector<half> h_hidden((size_t)pre_rows_2 * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);
    std::vector<int32_t> h_ids((size_t)pre_rows_2 * top_k);
    std::vector<float> h_wts((size_t)pre_rows_2 * top_k);
    for (int r = 0; r < pre_rows_2; ++r) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            h_ids[(size_t)r * top_k + k] = (r * 3 + k) % num_experts;
            float w = rng.next_f32(0.2f, 1.0f);
            h_wts[(size_t)r * top_k + k] = w;
            sum += w;
        }
        for (int k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
    }

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out_dec = nullptr, *d_out_pre = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)pre_rows_2 * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_dec, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_pre, (size_t)pre_rows_2 * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = true;

    // 1. Prealloc small (rows=4), run eager rows=1 to establish reference.
    if (es_moe_prealloc_workspace(4, hidden_dim, top_k, (es_stream_t)stream) != ES_OK) ok = false;
    if (es_moe_experts_exl3(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out_dec,
            1, hidden_dim, inter_dim, top_k, bpw, 0, (es_stream_t)stream) != ES_OK) {
        ok = false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;

    const size_t dec_bytes = (size_t)hidden_dim * sizeof(half);
    std::vector<half> h_ref((size_t)hidden_dim), h_got((size_t)hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_dec, dec_bytes, cudaMemcpyDeviceToHost));

    // 2. Capture rows=1 decode graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok && es_moe_experts_exl3(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out_dec,
            1, hidden_dim, inter_dim, top_k, bpw, 0, (es_stream_t)stream) != ES_OK) {
        ok = false;
    }
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) ok = false;
    if (ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;

    // 3. Replay & verify bit-exact before prefill growth.
    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_out_dec, 0x7E, dec_bytes, stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_dec, dec_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_got.data(), h_ref.data(), dec_bytes) != 0) ok = false;
    }

    // 4. Run growing prefills (rows=128 then rows=512) to force prefill_det_partials alloc + realloc/cudaFree.
    if (ok) {
        if (es_moe_experts_exl3(
                d_hidden, d_ids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out_pre,
                pre_rows_1, hidden_dim, inter_dim, top_k, bpw, 0, (es_stream_t)stream) != ES_OK) {
            ok = false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        if (es_moe_experts_exl3(
                d_hidden, d_ids, d_wts,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out_pre,
                pre_rows_2, hidden_dim, inter_dim, top_k, bpw, 0, (es_stream_t)stream) != ES_OK) {
            ok = false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    }

    // 5. Replay captured rows=1 graph & assert cudaSuccess + memcmp == 0.
    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_out_dec, 0x7E, dec_bytes, stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_dec, dec_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_got.data(), h_ref.data(), dec_bytes) != 0) ok = false;
    }

    report_case("moe_decode_graph_survives_prefill_growth", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out_dec)); CUDA_CHECK(cudaFree(d_out_pre));
    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_ballot_verify_det10(const TestArgs& /*args*/, int& fails) {
    const int32_t row_list[2] = {4, 8};
    const int32_t hidden_dim = 2048;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 16;
    const int32_t top_k = 8;
    const int32_t bpw = 4;

    Xorshift32 rng(0xBA1107u);
    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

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
        std::vector<uint32_t> g_tr(gu_u32), u_tr(gu_u32), d_tr(dn_u32);
        std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
        exl3_ref::fill_rand_trellis(g_tr, rng);
        exl3_ref::fill_rand_trellis(u_tr, rng);
        exl3_ref::fill_rand_trellis(d_tr, rng);
        make_signs(g_suh, hidden_dim, 1.0f); make_signs(g_svh, inter_dim, 0.25f);
        make_signs(u_suh, hidden_dim, 1.0f); make_signs(u_svh, inter_dim, 0.25f);
        make_signs(d_suh, inter_dim, 1.0f);  make_signs(d_svh, hidden_dim, 0.25f);
        h_g_tr[e]  = upload(g_tr.data(), gu_u32 * 4);
        h_g_suh[e] = upload(g_suh.data(), (size_t)hidden_dim * 2);
        h_g_svh[e] = upload(g_svh.data(), (size_t)inter_dim * 2);
        h_u_tr[e]  = upload(u_tr.data(), gu_u32 * 4);
        h_u_suh[e] = upload(u_suh.data(), (size_t)hidden_dim * 2);
        h_u_svh[e] = upload(u_svh.data(), (size_t)inter_dim * 2);
        h_d_tr[e]  = upload(d_tr.data(), dn_u32 * 4);
        h_d_suh[e] = upload(d_suh.data(), (size_t)inter_dim * 2);
        h_d_svh[e] = upload(d_svh.data(), (size_t)hidden_dim * 2);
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

    int32_t prev_en = es_get_moe_ballot_verify_enabled();
    es_set_moe_ballot_verify_enabled(1);
    bool all_ok = true;
    int total_diff_bits = 0;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_hidden((size_t)rows * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);
        std::vector<int32_t> h_ids((size_t)rows * top_k);
        std::vector<float> h_wts((size_t)rows * top_k);
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                h_ids[(size_t)r * top_k + k] = (r * 2 + k) % num_experts;
                float w = rng.next_f32(0.15f, 1.0f);
                h_wts[(size_t)r * top_k + k] = w;
                sum += w;
            }
            for (int k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
        }

        half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        const size_t out_bytes = (size_t)rows * hidden_dim * sizeof(half);
        CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
        CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<half> h_first((size_t)rows * hidden_dim), h_cur((size_t)rows * hidden_dim);
        for (int run = 0; run < 10; ++run) {
            CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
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
        CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    }
    es_set_moe_ballot_verify_enabled(prev_en);

    report_case("moe_ballot_verify_det10_r4_r8", all_ok && total_diff_bits == 0,
                (float)total_diff_bits, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_prefill_zero_memset_pruned_dirty_guard(const TestArgs& /*args*/, int& fails) {
    const int32_t max_rows = 512;
    const int32_t hidden_dim = 512;
    const int32_t inter_dim = 512;
    const int32_t num_experts = 16;
    const int32_t top_k = 8;
    const int32_t bpw = 4;

    Xorshift32 rng(0xD127100u);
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
        ex.g_tr.resize(gu_u32); ex.u_tr.resize(gu_u32); ex.d_tr.resize(dn_u32);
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

    std::vector<half> h_hidden((size_t)max_rows * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.35f, 0.35f);

    // Dirty pass: all pairs active with large weights (20.0f) so prefill_det_partials holds
    // high-magnitude stale values across every (row, k) slot.
    std::vector<int32_t> h_ids_dirty((size_t)max_rows * top_k);
    std::vector<float> h_wts_dirty((size_t)max_rows * top_k);
    // Pruned pass: ~30% of (row, k) pairs have eid = -1 (pruned/invalid).
    std::vector<int32_t> h_ids_pruned((size_t)max_rows * top_k);
    std::vector<float> h_wts_pruned((size_t)max_rows * top_k);
    for (int r = 0; r < max_rows; ++r) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t idx = (size_t)r * top_k + k;
            const int32_t eid = (r * 3 + k) % num_experts;
            h_ids_dirty[idx] = eid;
            h_wts_dirty[idx] = 20.0f;
            if (((r * 7 + k * 3) % 10) < 3) {
                h_ids_pruned[idx] = -1;
                h_wts_pruned[idx] = 0.0f;
            } else {
                h_ids_pruned[idx] = eid;
                float w = rng.next_f32(0.15f, 1.0f);
                h_wts_pruned[idx] = w;
                sum += w;
            }
        }
        if (sum > 0.0f) {
            for (int k = 0; k < top_k; ++k) {
                const size_t idx = (size_t)r * top_k + k;
                if (h_ids_pruned[idx] >= 0) h_wts_pruned[idx] /= sum;
            }
        }
    }

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t *d_ids_dirty = nullptr, *d_ids_pruned = nullptr;
    float *d_wts_dirty = nullptr, *d_wts_pruned = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids_dirty, h_ids_dirty.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts_dirty, h_wts_dirty.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids_pruned, h_ids_pruned.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts_pruned, h_wts_pruned.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)max_rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)max_rows * hidden_dim * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids_dirty, h_ids_dirty.data(), h_ids_dirty.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts_dirty, h_wts_dirty.data(), h_wts_dirty.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids_pruned, h_ids_pruned.data(), h_ids_pruned.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts_pruned, h_wts_pruned.data(), h_wts_pruned.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Precompute CPU FP32 reference for 8 evenly spaced rows of rows=64 and rows=512.
    auto compute_ref_rows = [&](int32_t rows, std::vector<int32_t>& checked_rows, std::vector<float>& ref_out) {
        checked_rows.clear();
        ref_out.clear();
        const int32_t step = std::max<int32_t>(1, rows / 8);
        std::vector<float> x_f((size_t)hidden_dim), g_out, u_out, act((size_t)inter_dim), d_out_v;
        for (int32_t r = 0; r < rows; r += step) {
            checked_rows.push_back(r);
            for (int d = 0; d < hidden_dim; ++d) x_f[d] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + d]);
            std::vector<float> acc((size_t)hidden_dim, 0.0f);
            for (int k = 0; k < top_k; ++k) {
                int eid = h_ids_pruned[(size_t)r * top_k + k];
                float wt = h_wts_pruned[(size_t)r * top_k + k];
                if (eid < 0 || wt == 0.0f) continue;
                const auto& ex = exps[eid];
                ref_linear_had_vec(x_f.data(), ex.g_w, ex.g_suh, ex.g_svh, hidden_dim, inter_dim, g_out);
                ref_linear_had_vec(x_f.data(), ex.u_w, ex.u_suh, ex.u_svh, hidden_dim, inter_dim, u_out);
                for (int i = 0; i < inter_dim; ++i) {
                    float gv = g_out[i];
                    act[i] = (gv / (1.0f + std::exp(-gv))) * u_out[i];
                }
                ref_linear_had_vec(act.data(), ex.d_w, ex.d_suh, ex.d_svh, inter_dim, hidden_dim, d_out_v);
                for (int d = 0; d < hidden_dim; ++d) acc[d] += wt * d_out_v[d];
            }
            ref_out.insert(ref_out.end(), acc.begin(), acc.end());
        }
    };

    std::vector<int32_t> check_rows_64, check_rows_512;
    std::vector<float> ref_64, ref_512;
    compute_ref_rows(64, check_rows_64, ref_64);
    compute_ref_rows(512, check_rows_512, ref_512);

    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));

    struct PathSpec {
        int32_t rows;
        int32_t nvfp4_en;
        float rel_l2_lim;
        bool need_sm120;
    };
    const PathSpec paths[3] = {
        {64,  0, 4.0e-2f, false},  // EXL3 grouped
        {512, 0, 1.5e-1f, false},  // FP8 strided
        {512, 1, 3.0e-1f, true},   // NVFP4 prefill
    };

    int32_t prev_nvfp4 = es_get_prefill_nvfp4_enabled();
    bool all_ok = true;
    int64_t total_diff_bits = 0;
    int64_t non_finite = 0;
    float worst_rel_l2 = 0.0f;

    for (int pi = 0; pi < 3; ++pi) {
        if (paths[pi].need_sm120 && major < 12) continue;
        const int32_t rows = paths[pi].rows;
        const size_t out_elems = (size_t)rows * hidden_dim;
        const size_t out_bytes = out_elems * sizeof(half);
        es_set_prefill_nvfp4_enabled(paths[pi].nvfp4_en);

        // 1. Dirty run: populate ws.prefill_det_partials with high-magnitude stale values.
        ES_CHECK(es_moe_experts_exl3(
            d_hidden, d_ids_dirty, d_wts_dirty,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out,
            max_rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        // 2. Pruned run x10 with NaN-poisoned out_f16 (0x7E7E).
        std::vector<half> h_first(out_elems), h_cur(out_elems);
        for (int run = 0; run < 10; ++run) {
            CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
            ES_CHECK(es_moe_experts_exl3(
                d_hidden, d_ids_pruned, d_wts_pruned,
                d_g_tr, d_g_suh, d_g_svh,
                d_u_tr, d_u_suh, d_u_svh,
                d_d_tr, d_d_suh, d_d_svh,
                d_scratch, d_out,
                rows, hidden_dim, inter_dim, top_k, bpw, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            if (run == 0) {
                CUDA_CHECK(cudaMemcpy(h_first.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < out_elems; ++i) {
                    if (!std::isfinite(f16_to_f32(h_first[i]))) {
                        ++non_finite;
                        all_ok = false;
                    }
                }
            } else {
                CUDA_CHECK(cudaMemcpy(h_cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(h_first.data(), h_cur.data(), out_bytes) != 0) {
                    const uint16_t* a = reinterpret_cast<const uint16_t*>(h_first.data());
                    const uint16_t* b = reinterpret_cast<const uint16_t*>(h_cur.data());
                    for (size_t i = 0; i < out_elems; ++i) {
                        uint16_t x = a[i] ^ b[i];
                        if (x) total_diff_bits += __builtin_popcount((unsigned)x);
                    }
                    all_ok = false;
                }
            }
        }

        const auto& c_rows = (rows == 64) ? check_rows_64 : check_rows_512;
        const auto& c_ref = (rows == 64) ? ref_64 : ref_512;
        std::vector<half> got_sub;
        got_sub.reserve(c_ref.size());
        for (int32_t r : c_rows) {
            got_sub.insert(got_sub.end(),
                           h_first.begin() + (size_t)r * hidden_dim,
                           h_first.begin() + (size_t)(r + 1) * hidden_dim);
        }
        ErrStats err = compute_err_f16(got_sub.data(), c_ref.data(), got_sub.size());
        worst_rel_l2 = std::max(worst_rel_l2, err.rel_l2);
        if (!(err.rel_l2 < paths[pi].rel_l2_lim)) all_ok = false;
    }

    es_set_prefill_nvfp4_enabled(prev_nvfp4);

    report_case("moe_prefill_zero_memset_pruned_dirty_guard",
                all_ok && non_finite == 0 && total_diff_bits == 0,
                (float)total_diff_bits, worst_rel_l2, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids_dirty)); CUDA_CHECK(cudaFree(d_wts_dirty));
    CUDA_CHECK(cudaFree(d_ids_pruned)); CUDA_CHECK(cudaFree(d_wts_pruned));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    for (int e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
        CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_suh[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
        CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
    }
}

void run_moe_decode_chunk_contiguous_multi_chunk_and_tail(const TestArgs& /*args*/, int& fails) {
    struct DecodeConfig {
        int32_t hidden_dim;
        int32_t inter_dim;
        int32_t num_experts;
        int32_t top_k;
        bool use_hid_had;
    };
    const DecodeConfig configs[2] = {
        {2048, 512, 16, 10, true},   // Multi-chunk: dn_nchunks=16
        {528,  512, 8,  4,  false},  // Non-128-multiple tail: n0+128 > hidden_dim (16-elem tail)
    };
    const int32_t bpw = 4;
    int32_t prev_ballot = es_get_moe_ballot_verify_enabled();

    bool all_ok = true;
    int64_t total_diff_bits = 0;
    int64_t non_finite = 0;
    float worst_rel_l2 = 0.0f;

    for (int ci = 0; ci < 2; ++ci) {
        const auto& cfg = configs[ci];
        const int32_t hidden_dim = cfg.hidden_dim;
        const int32_t inter_dim = cfg.inter_dim;
        const int32_t num_experts = cfg.num_experts;
        const int32_t top_k = cfg.top_k;

        Xorshift32 rng(0xC0C000u ^ (uint32_t)hidden_dim);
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
            ex.g_tr.resize(gu_u32); ex.u_tr.resize(gu_u32); ex.d_tr.resize(dn_u32);
            exl3_ref::fill_rand_trellis(ex.g_tr, rng);
            exl3_ref::fill_rand_trellis(ex.u_tr, rng);
            exl3_ref::fill_rand_trellis(ex.d_tr, rng);
            make_signs(ex.g_svh, inter_dim, 0.25f);
            make_signs(ex.u_svh, inter_dim, 0.25f);
            make_signs(ex.d_suh, inter_dim, 1.0f);
            if (cfg.use_hid_had) {
                make_signs(ex.g_suh, hidden_dim, 1.0f);
                make_signs(ex.u_suh, hidden_dim, 1.0f);
                make_signs(ex.d_svh, hidden_dim, 0.25f);
            }
            exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), hidden_dim, inter_dim, bpw, ex.g_w);
            exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), hidden_dim, inter_dim, bpw, ex.u_w);
            exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), inter_dim, hidden_dim, bpw, ex.d_w);

            h_g_tr[e]  = upload(ex.g_tr.data(), gu_u32 * 4);
            h_g_svh[e] = upload(ex.g_svh.data(), (size_t)inter_dim * 2);
            h_u_tr[e]  = upload(ex.u_tr.data(), gu_u32 * 4);
            h_u_svh[e] = upload(ex.u_svh.data(), (size_t)inter_dim * 2);
            h_d_tr[e]  = upload(ex.d_tr.data(), dn_u32 * 4);
            h_d_suh[e] = upload(ex.d_suh.data(), (size_t)inter_dim * 2);
            if (cfg.use_hid_had) {
                h_g_suh[e] = upload(ex.g_suh.data(), (size_t)hidden_dim * 2);
                h_u_suh[e] = upload(ex.u_suh.data(), (size_t)hidden_dim * 2);
                h_d_svh[e] = upload(ex.d_svh.data(), (size_t)hidden_dim * 2);
            }
        }

        auto upload_ptrs = [&](const std::vector<void*>& ptrs) -> const void* const* {
            void** d = nullptr;
            CUDA_CHECK(cudaMalloc(&d, ptrs.size() * sizeof(void*)));
            CUDA_CHECK(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
            return (const void* const*)d;
        };
        const void* const* d_g_tr  = upload_ptrs(h_g_tr);
        const void* const* d_g_suh = cfg.use_hid_had ? upload_ptrs(h_g_suh) : nullptr;
        const void* const* d_g_svh = upload_ptrs(h_g_svh);
        const void* const* d_u_tr  = upload_ptrs(h_u_tr);
        const void* const* d_u_suh = cfg.use_hid_had ? upload_ptrs(h_u_suh) : nullptr;
        const void* const* d_u_svh = upload_ptrs(h_u_svh);
        const void* const* d_d_tr  = upload_ptrs(h_d_tr);
        const void* const* d_d_suh = upload_ptrs(h_d_suh);
        const void* const* d_d_svh = cfg.use_hid_had ? upload_ptrs(h_d_svh) : nullptr;

        struct SubCase {
            int32_t rows;
            int32_t ballot_en;
        };
        const SubCase subcases[3] = {
            {1, 0},  // moe_exl3_dn_decode split_k=2
            {4, 0},  // moe_exl3_dn_decode split_k=1
            {4, 1},  // moe_exl3_ballot_verify split_k=1
        };

        for (int si = 0; si < 3; ++si) {
            const int32_t rows = subcases[si].rows;
            es_set_moe_ballot_verify_enabled(subcases[si].ballot_en);

            std::vector<half> h_hidden((size_t)rows * hidden_dim);
            fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);

            std::vector<int32_t> h_ids((size_t)rows * top_k);
            std::vector<float> h_wts((size_t)rows * top_k);
            for (int r = 0; r < rows; ++r) {
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const size_t idx = (size_t)r * top_k + k;
                    if (((r + k) % 4) == 3) {
                        h_ids[idx] = -1;
                        h_wts[idx] = 0.0f;
                    } else {
                        h_ids[idx] = (r * 2 + k) % num_experts;
                        float w = rng.next_f32(0.15f, 1.0f);
                        h_wts[idx] = w;
                        sum += w;
                    }
                }
                if (sum > 0.0f) {
                    for (int k = 0; k < top_k; ++k) {
                        const size_t idx = (size_t)r * top_k + k;
                        if (h_ids[idx] >= 0) h_wts[idx] /= sum;
                    }
                }
            }

            // CPU FP32 reference across all rows.
            std::vector<float> ref_all((size_t)rows * hidden_dim, 0.0f);
            std::vector<float> x_f((size_t)hidden_dim), g_out, u_out, act((size_t)inter_dim), d_out_v;
            for (int r = 0; r < rows; ++r) {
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
                    for (int d = 0; d < hidden_dim; ++d) {
                        ref_all[(size_t)r * hidden_dim + d] += wt * d_out_v[d];
                    }
                }
            }

            const size_t out_elems = (size_t)rows * hidden_dim;
            const size_t out_bytes = out_elems * sizeof(half);
            half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
            int32_t* d_ids = nullptr;
            float* d_wts = nullptr;
            CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
            CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

            std::vector<half> h_first(out_elems), h_cur(out_elems);
            for (int run = 0; run < 20; ++run) {
                CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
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
                    for (size_t i = 0; i < out_elems; ++i) {
                        if (!std::isfinite(f16_to_f32(h_first[i]))) {
                            ++non_finite;
                            all_ok = false;
                        }
                    }
                } else {
                    CUDA_CHECK(cudaMemcpy(h_cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
                    if (std::memcmp(h_first.data(), h_cur.data(), out_bytes) != 0) {
                        const uint16_t* a = reinterpret_cast<const uint16_t*>(h_first.data());
                        const uint16_t* b = reinterpret_cast<const uint16_t*>(h_cur.data());
                        for (size_t i = 0; i < out_elems; ++i) {
                            uint16_t x = a[i] ^ b[i];
                            if (x) total_diff_bits += __builtin_popcount((unsigned)x);
                        }
                        all_ok = false;
                    }
                }
            }

            ErrStats err = compute_err_f16(h_first.data(), ref_all.data(), out_elems);
            worst_rel_l2 = std::max(worst_rel_l2, err.rel_l2);
            if (!(err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f)) all_ok = false;

            CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
            CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
        }

        CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_svh));
        CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_svh));
        CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh));
        if (d_g_suh) CUDA_CHECK(cudaFree((void*)d_g_suh));
        if (d_u_suh) CUDA_CHECK(cudaFree((void*)d_u_suh));
        if (d_d_svh) CUDA_CHECK(cudaFree((void*)d_d_svh));
        for (int e = 0; e < num_experts; ++e) {
            CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
            CUDA_CHECK(cudaFree(h_u_tr[e])); CUDA_CHECK(cudaFree(h_u_svh[e]));
            CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e]));
            if (cfg.use_hid_had) {
                CUDA_CHECK(cudaFree(h_g_suh[e]));
                CUDA_CHECK(cudaFree(h_u_suh[e]));
                CUDA_CHECK(cudaFree(h_d_svh[e]));
            }
        }
    }

    es_set_moe_ballot_verify_enabled(prev_ballot);

    report_case("moe_decode_chunk_contiguous_multi_chunk_and_tail",
                all_ok && non_finite == 0 && total_diff_bits == 0,
                (float)total_diff_bits, worst_rel_l2, 0.0f, 0.0, 0.0, fails);
}

void run_moe_swap_ab_tm8_parity(const TestArgs& args, int& fails) {
    // Parity cases covering TM=8 SWAP_AB (rows=2,4,8,15,16) for both GU and DN paths,
    // including shared vs separate suh, multi-tile (>8 tokens/expert), and rows=8 Split-K.
    struct CaseCfg {
        int32_t rows;
        int32_t hidden_dim;
        int32_t inter_dim;
        int32_t num_experts;
        int32_t top_k;
        bool shared_gu_suh;
    };
    const CaseCfg cases[] = {
        {2,  512, 512,  4,  2, false},
        {4,  512, 512,  4,  2, true},
        {8,  512, 512,  4,  2, false},
        {15, 512, 512,  4,  2, true},
        {16, 512, 512,  4,  2, false},
        {8, 2048, 512, 16, 10, false},
    };
    const int32_t bpw = 4;
    bool all_ok = true;
    float worst_abs = 0.0f;
    float worst_rel = 0.0f;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const CaseCfg& c = cases[ci];
        Xorshift32 rng(0x5AB8u + (uint32_t)ci * 97u);
        const size_t gu_u32 = ((size_t)(c.hidden_dim >> 4) * (size_t)(c.inter_dim >> 4)) * (size_t)(8 * bpw);
        const size_t dn_u32 = ((size_t)(c.inter_dim >> 4) * (size_t)(c.hidden_dim >> 4)) * (size_t)(8 * bpw);

        struct Exp {
            std::vector<uint32_t> g_tr, u_tr, d_tr;
            std::vector<half> g_suh, g_svh, u_suh, u_svh, d_suh, d_svh;
            std::vector<float> g_w, u_w, d_w;
        };
        std::vector<Exp> exps((size_t)c.num_experts);
        std::vector<void*> h_g_tr(c.num_experts), h_g_suh(c.num_experts), h_g_svh(c.num_experts);
        std::vector<void*> h_u_tr(c.num_experts), h_u_suh(c.num_experts), h_u_svh(c.num_experts);
        std::vector<void*> h_d_tr(c.num_experts), h_d_suh(c.num_experts), h_d_svh(c.num_experts);

        auto make_signs = [&](std::vector<half>& v, int32_t n, float sc) {
            v.resize((size_t)n);
            for (int i = 0; i < n; ++i) v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * sc);
        };
        auto upload = [](const void* src, size_t bytes) -> void* {
            void* p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, bytes));
            CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
            return p;
        };

        for (int e = 0; e < c.num_experts; ++e) {
            auto& ex = exps[e];
            ex.g_tr.resize(gu_u32); ex.u_tr.resize(gu_u32); ex.d_tr.resize(dn_u32);
            exl3_ref::fill_rand_trellis(ex.g_tr, rng);
            exl3_ref::fill_rand_trellis(ex.u_tr, rng);
            exl3_ref::fill_rand_trellis(ex.d_tr, rng);
            make_signs(ex.g_suh, c.hidden_dim, 1.0f); make_signs(ex.g_svh, c.inter_dim, 0.25f);
            if (c.shared_gu_suh) ex.u_suh = ex.g_suh;
            else make_signs(ex.u_suh, c.hidden_dim, 1.0f);
            make_signs(ex.u_svh, c.inter_dim, 0.25f);
            make_signs(ex.d_suh, c.inter_dim, 1.0f);  make_signs(ex.d_svh, c.hidden_dim, 0.25f);
            exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), c.hidden_dim, c.inter_dim, bpw, ex.g_w);
            exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), c.hidden_dim, c.inter_dim, bpw, ex.u_w);
            exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), c.inter_dim, c.hidden_dim, bpw, ex.d_w);

            h_g_tr[e]  = upload(ex.g_tr.data(), gu_u32 * 4);
            h_g_suh[e] = upload(ex.g_suh.data(), (size_t)c.hidden_dim * 2);
            h_g_svh[e] = upload(ex.g_svh.data(), (size_t)c.inter_dim * 2);
            h_u_tr[e]  = upload(ex.u_tr.data(), gu_u32 * 4);
            h_u_suh[e] = c.shared_gu_suh ? h_g_suh[e] : upload(ex.u_suh.data(), (size_t)c.hidden_dim * 2);
            h_u_svh[e] = upload(ex.u_svh.data(), (size_t)c.inter_dim * 2);
            h_d_tr[e]  = upload(ex.d_tr.data(), dn_u32 * 4);
            h_d_suh[e] = upload(ex.d_suh.data(), (size_t)c.inter_dim * 2);
            h_d_svh[e] = upload(ex.d_svh.data(), (size_t)c.hidden_dim * 2);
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
        const void* const* d_u_suh = c.shared_gu_suh ? d_g_suh : upload_ptrs(h_u_suh);
        const void* const* d_u_svh = upload_ptrs(h_u_svh);
        const void* const* d_d_tr  = upload_ptrs(h_d_tr);
        const void* const* d_d_suh = upload_ptrs(h_d_suh);
        const void* const* d_d_svh = upload_ptrs(h_d_svh);

        std::vector<half> h_hidden((size_t)c.rows * c.hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);
        std::vector<int32_t> h_ids((size_t)c.rows * c.top_k);
        std::vector<float> h_wts((size_t)c.rows * c.top_k);
        for (int r = 0; r < c.rows; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < c.top_k; ++k) {
                h_ids[(size_t)r * c.top_k + k] = (r + k) % c.num_experts;
                float w = rng.next_f32(0.2f, 1.0f);
                h_wts[(size_t)r * c.top_k + k] = w;
                sum += w;
            }
            for (int k = 0; k < c.top_k; ++k) h_wts[(size_t)r * c.top_k + k] /= sum;
        }

        half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)c.rows * c.top_k * c.inter_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)c.rows * c.hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_moe_prealloc_workspace(c.rows, c.hidden_dim, c.top_k, nullptr));
        ES_CHECK(es_moe_experts_exl3(
            d_hidden, d_ids, d_wts,
            d_g_tr, d_g_suh, d_g_svh,
            d_u_tr, d_u_suh, d_u_svh,
            d_d_tr, d_d_suh, d_d_svh,
            d_scratch, d_out,
            c.rows, c.hidden_dim, c.inter_dim, c.top_k, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_out((size_t)c.rows * c.hidden_dim);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_all((size_t)c.rows * c.hidden_dim, 0.0f);
        std::vector<float> x_f((size_t)c.hidden_dim), g_out, u_out, act((size_t)c.inter_dim), d_out_v;
        for (int r = 0; r < c.rows; ++r) {
            for (int d = 0; d < c.hidden_dim; ++d) x_f[d] = f16_to_f32(h_hidden[(size_t)r * c.hidden_dim + d]);
            for (int k = 0; k < c.top_k; ++k) {
                int eid = h_ids[(size_t)r * c.top_k + k];
                float wt = h_wts[(size_t)r * c.top_k + k];
                const auto& ex = exps[eid];
                ref_linear_had_vec(x_f.data(), ex.g_w, ex.g_suh, ex.g_svh, c.hidden_dim, c.inter_dim, g_out);
                ref_linear_had_vec(x_f.data(), ex.u_w, ex.u_suh, ex.u_svh, c.hidden_dim, c.inter_dim, u_out);
                for (int i = 0; i < c.inter_dim; ++i) {
                    float gv = g_out[i];
                    act[i] = (gv / (1.0f + std::exp(-gv))) * u_out[i];
                }
                ref_linear_had_vec(act.data(), ex.d_w, ex.d_suh, ex.d_svh, c.inter_dim, c.hidden_dim, d_out_v);
                for (int d = 0; d < c.hidden_dim; ++d) ref_all[(size_t)r * c.hidden_dim + d] += wt * d_out_v[d];
            }
        }

        ErrStats err = compute_err_f16(h_out.data(), ref_all.data(), ref_all.size());
        worst_abs = std::max(worst_abs, err.max_abs);
        worst_rel = std::max(worst_rel, err.rel_l2);
        if (!(err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
        CUDA_CHECK(cudaFree((void*)d_u_tr));
        if (!c.shared_gu_suh) CUDA_CHECK(cudaFree((void*)d_u_suh));
        CUDA_CHECK(cudaFree((void*)d_u_svh));
        CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
        for (int e = 0; e < c.num_experts; ++e) {
            CUDA_CHECK(cudaFree(h_g_tr[e])); CUDA_CHECK(cudaFree(h_g_suh[e])); CUDA_CHECK(cudaFree(h_g_svh[e]));
            CUDA_CHECK(cudaFree(h_u_tr[e]));
            if (!c.shared_gu_suh) CUDA_CHECK(cudaFree(h_u_suh[e]));
            CUDA_CHECK(cudaFree(h_u_svh[e]));
            CUDA_CHECK(cudaFree(h_d_tr[e])); CUDA_CHECK(cudaFree(h_d_suh[e])); CUDA_CHECK(cudaFree(h_d_svh[e]));
        }
    }

    (void)args;
    report_case("moe_swap_ab_tm8_r2_4_8_15_16_parity", all_ok, worst_abs, worst_rel, 0.0f, 0.0, 0.0, fails);
}

void run_moe_ws_shape_bench_bpw(int32_t bpw, const TestArgs& args, int& fails) {
    constexpr int32_t hidden_dim = 2560;
    constexpr int32_t inter_dim = 512;
    constexpr int32_t num_experts = 512;
    constexpr int32_t top_k = 10;
    constexpr int32_t max_rows = 15;
    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

    Xorshift32 rng(0x5753u + (uint32_t)bpw * 17u);
    std::vector<uint32_t> h_g_tr_one(gu_u32), h_u_tr_one(gu_u32), h_d_tr_one(dn_u32);
    exl3_ref::fill_rand_trellis(h_g_tr_one, rng);
    exl3_ref::fill_rand_trellis(h_u_tr_one, rng);
    exl3_ref::fill_rand_trellis(h_d_tr_one, rng);

    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int i = 0; i < n; ++i) v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
    };
    std::vector<half> h_g_suh_one, h_g_svh_one, h_u_suh_one, h_u_svh_one, h_d_suh_one, h_d_svh_one;
    make_signs(h_g_suh_one, hidden_dim, 1.0f);
    make_signs(h_g_svh_one, inter_dim, 0.25f);
    make_signs(h_u_suh_one, hidden_dim, 1.0f);
    make_signs(h_u_svh_one, inter_dim, 0.25f);
    make_signs(h_d_suh_one, inter_dim, 1.0f);
    make_signs(h_d_svh_one, hidden_dim, 0.25f);

    // Allocate per-expert slabs on device so all 512 experts occupy distinct HBM addresses
    // and gate/up use distinct suh tensors (g_suh != u_suh).
    uint32_t *d_g_tr_slab = nullptr, *d_u_tr_slab = nullptr, *d_d_tr_slab = nullptr;
    half *d_g_suh_slab = nullptr, *d_g_svh_slab = nullptr;
    half *d_u_suh_slab = nullptr, *d_u_svh_slab = nullptr;
    half *d_d_suh_slab = nullptr, *d_d_svh_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_g_tr_slab, (size_t)num_experts * gu_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_tr_slab, (size_t)num_experts * gu_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_d_tr_slab, (size_t)num_experts * dn_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_g_suh_slab, (size_t)num_experts * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g_svh_slab, (size_t)num_experts * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_u_suh_slab, (size_t)num_experts * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_u_svh_slab, (size_t)num_experts * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_d_suh_slab, (size_t)num_experts * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_d_svh_slab, (size_t)num_experts * hidden_dim * sizeof(half)));

    std::vector<void*> h_g_tr(num_experts), h_g_suh(num_experts), h_g_svh(num_experts);
    std::vector<void*> h_u_tr(num_experts), h_u_suh(num_experts), h_u_svh(num_experts);
    std::vector<void*> h_d_tr(num_experts), h_d_suh(num_experts), h_d_svh(num_experts);
    for (int e = 0; e < num_experts; ++e) {
        uint32_t* gp = d_g_tr_slab + (size_t)e * gu_u32;
        uint32_t* up = d_u_tr_slab + (size_t)e * gu_u32;
        uint32_t* dp = d_d_tr_slab + (size_t)e * dn_u32;
        half* gsu = d_g_suh_slab + (size_t)e * hidden_dim;
        half* gsv = d_g_svh_slab + (size_t)e * inter_dim;
        half* usu = d_u_suh_slab + (size_t)e * hidden_dim;
        half* usv = d_u_svh_slab + (size_t)e * inter_dim;
        half* dsu = d_d_suh_slab + (size_t)e * inter_dim;
        half* dsv = d_d_svh_slab + (size_t)e * hidden_dim;
        if (e == 0) {
            CUDA_CHECK(cudaMemcpy(gp, h_g_tr_one.data(), gu_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(up, h_u_tr_one.data(), gu_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dp, h_d_tr_one.data(), dn_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gsu, h_g_suh_one.data(), hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gsv, h_g_svh_one.data(), inter_dim * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(usu, h_u_suh_one.data(), hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(usv, h_u_svh_one.data(), inter_dim * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dsu, h_d_suh_one.data(), inter_dim * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dsv, h_d_svh_one.data(), hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(gp, d_g_tr_slab, gu_u32 * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(up, d_u_tr_slab, gu_u32 * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dp, d_d_tr_slab, dn_u32 * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(gsu, d_g_suh_slab, hidden_dim * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(gsv, d_g_svh_slab, inter_dim * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(usu, d_u_suh_slab, hidden_dim * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(usv, d_u_svh_slab, inter_dim * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dsu, d_d_suh_slab, inter_dim * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dsv, d_d_svh_slab, hidden_dim * sizeof(half), cudaMemcpyDeviceToDevice));
        }
        h_g_tr[e] = gp; h_g_suh[e] = gsu; h_g_svh[e] = gsv;
        h_u_tr[e] = up; h_u_suh[e] = usu; h_u_svh[e] = usv;
        h_d_tr[e] = dp; h_d_suh[e] = dsu; h_d_svh[e] = dsv;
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

    // Precompute single-expert CPU reference once (all experts share identical quantized weights).
    std::vector<float> ref_g_w, ref_u_w, ref_d_w;
    exl3_ref::dequant_exl3_cb0(h_g_tr_one.data(), hidden_dim, inter_dim, bpw, ref_g_w);
    exl3_ref::dequant_exl3_cb0(h_u_tr_one.data(), hidden_dim, inter_dim, bpw, ref_u_w);
    exl3_ref::dequant_exl3_cb0(h_d_tr_one.data(), inter_dim, hidden_dim, bpw, ref_d_w);

    half *d_hidden = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, (size_t)max_rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)max_rows * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, (size_t)max_rows * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)max_rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)max_rows * hidden_dim * sizeof(half)));
    ES_CHECK(es_moe_prealloc_workspace(max_rows, hidden_dim, top_k, nullptr));

    const int32_t bench_rows[] = {8, 15};
    const int warmup = args.bench ? std::max(args.warmup, 5) : 2;
    const int iters = args.bench ? std::max(args.iters, 50) : 10;

    for (int32_t rows : bench_rows) {
        std::vector<half> h_hidden((size_t)rows * hidden_dim);
        fill_rand_f16(h_hidden, rng, -0.3f, 0.3f);

        std::vector<int32_t> h_ids((size_t)rows * top_k);
        std::vector<float> h_wts((size_t)rows * top_k);
        std::set<int32_t> uniq_all;
        for (int r = 0; r < rows; ++r) {
            std::set<int32_t> row_seen;
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int32_t eid = (int32_t)(rng.next_u32() % (uint32_t)num_experts);
                while (row_seen.count(eid)) eid = (eid + 1) % num_experts;
                row_seen.insert(eid);
                uniq_all.insert(eid);
                h_ids[(size_t)r * top_k + k] = eid;
                float w = rng.next_f32(0.1f, 1.0f);
                h_wts[(size_t)r * top_k + k] = w;
                sum += w;
            }
            for (int k = 0; k < top_k; ++k) h_wts[(size_t)r * top_k + k] /= sum;
        }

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
        }, warmup, iters);

        std::vector<half> h_out((size_t)rows * hidden_dim);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

        // Verify row 0 and last row against host reference (weights sum to 1.0 across identical experts).
        std::vector<float> x_f((size_t)hidden_dim), g_out, u_out, act((size_t)inter_dim), ref_row;
        const int32_t check_idx[] = {0, rows - 1};
        ErrStats worst_err{};
        for (int32_t cr : check_idx) {
            for (int d = 0; d < hidden_dim; ++d) x_f[d] = f16_to_f32(h_hidden[(size_t)cr * hidden_dim + d]);
            ref_linear_had_vec(x_f.data(), ref_g_w, h_g_suh_one, h_g_svh_one, hidden_dim, inter_dim, g_out);
            ref_linear_had_vec(x_f.data(), ref_u_w, h_u_suh_one, h_u_svh_one, hidden_dim, inter_dim, u_out);
            for (int i = 0; i < inter_dim; ++i) {
                float gv = g_out[i];
                act[i] = (gv / (1.0f + std::exp(-gv))) * u_out[i];
            }
            ref_linear_had_vec(act.data(), ref_d_w, h_d_suh_one, h_d_svh_one, inter_dim, hidden_dim, ref_row);
            ErrStats e = compute_err_f16(h_out.data() + (size_t)cr * hidden_dim, ref_row.data(), (size_t)hidden_dim);
            if (e.max_abs > worst_err.max_abs) worst_err.max_abs = e.max_abs;
            if (e.rel_l2 > worst_err.rel_l2) worst_err.rel_l2 = e.rel_l2;
        }
        bool all_finite = true;
        for (size_t i = 0; i < h_out.size(); ++i) {
            if (!std::isfinite(f16_to_f32(h_out[i]))) { all_finite = false; break; }
        }
        bool pass = all_finite && (worst_err.rel_l2 < 4.0e-2f && worst_err.max_abs < 0.35f);

        std::printf("  [ws_shape] rows=%d hidden=%d inter=%d E=%d K=%d uniq=%zu bpw=%d: %.2f us/layer (48L=%.2f ms)\n",
                    rows, hidden_dim, inter_dim, num_experts, top_k, uniq_all.size(), bpw,
                    (double)us, (double)us * 48.0 / 1000.0);
        char label[96];
        std::snprintf(label, sizeof(label), "moe_ws_shape_r%d_h%d_i%d_e%d_k%d_bpw%d",
                      rows, hidden_dim, inter_dim, num_experts, top_k, bpw);
        double flops = 6.0 * (double)rows * (double)top_k * (double)hidden_dim * (double)inter_dim;
        report_case(label, pass, worst_err.max_abs, worst_err.rel_l2, us, 0.0, flops, fails);
    }

    CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree((void*)d_g_tr)); CUDA_CHECK(cudaFree((void*)d_g_suh)); CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr)); CUDA_CHECK(cudaFree((void*)d_u_suh)); CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr)); CUDA_CHECK(cudaFree((void*)d_d_suh)); CUDA_CHECK(cudaFree((void*)d_d_svh));
    CUDA_CHECK(cudaFree(d_g_tr_slab)); CUDA_CHECK(cudaFree(d_u_tr_slab)); CUDA_CHECK(cudaFree(d_d_tr_slab));
    CUDA_CHECK(cudaFree(d_g_suh_slab)); CUDA_CHECK(cudaFree(d_g_svh_slab));
    CUDA_CHECK(cudaFree(d_u_suh_slab)); CUDA_CHECK(cudaFree(d_u_svh_slab));
    CUDA_CHECK(cudaFree(d_d_suh_slab)); CUDA_CHECK(cudaFree(d_d_svh_slab));
}

void run_moe_ws_shape_bench(const TestArgs& args, int& fails) {
    run_moe_ws_shape_bench_bpw(3, args, fails);
    run_moe_ws_shape_bench_bpw(4, args, fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_moe_route_experts (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_router_case(1, 2048, 512, 10, args, fails);
    run_router_case(4, 2048, 512, 10, args, fails);
    run_router_case(8, 2048, 512, 10, args, fails);
    run_router_case(9, 2048, 512, 10, args, fails);
    run_router_case(15, 2048, 512, 10, args, fails);
    run_router_case(16, 2048, 512, 10, args, fails);
    run_router_case(4096, 2048, 512, 10, args, fails);

    const int32_t moe_rows[] = {1, 2, 4, 8, 15, 16, 32, 64};
    for (int32_t r : moe_rows) {
        run_experts_case(r, 512, 512, 8, 2, 4, args, fails);
    }
    if (args.bench) {
        run_experts_case(256, 512, 512, 8, 2, 4, args, fails);
    }
    run_moe_decode_evict_first_r1_r2_r4(args, fails);
    run_moe_decode_bit_exact_determinism(args, fails);
    run_moe_prefill_bit_exact_determinism(args, fails);
    run_moe_prefill_nvfp4_small_r64(args, fails);
    run_moe_prefill_nvfp4_bit_exact_determinism_case(64, "moe_prefill_nvfp4_bit_exact_determinism", false, args, fails);
    run_moe_prefill_nvfp4_bit_exact_determinism_case(512, "moe_prefill_nvfp4_r512_bit_exact_determinism", true, args, fails);

    run_moe_spec_budget_case(8, 10, 512, 24, true, args, fails);
    run_moe_spec_budget_case(6, 10, 512, 6, true, args, fails);
    run_moe_spec_budget_case(1, 10, 512, 24, true, args, fails);
    run_moe_spec_budget_case(8, 10, 512, 0, false, args, fails);

    run_treewy_kv_attn_and_compact_case(args, fails);
    run_treewy_ple_case(args, fails);

    run_ballot_verify_case(4, 2048, 512, 256, 8, 4, args, fails);
    run_ballot_verify_case(8, 2048, 512, 256, 8, 4, args, fails);
    run_ballot_verify_case(4, 2048, 512, 512, 10, 4, args, fails);
    run_ballot_verify_case(8, 2048, 512, 512, 10, 4, args, fails);

    run_sample_raw_f16_case(152064, args, fails);
    run_sample_raw_f16_case(248320, args, fails);

    run_moe_lda_prune_case(4, 2048, 512, 10, 0.90f, args, fails);
    run_moe_lda_prune_case(64, 2048, 512, 10, 0.90f, args, fails);
    run_moe_decode_graph_survives_prefill_growth(args, fails);
    run_moe_ballot_verify_det10(args, fails);
    run_moe_prefill_zero_memset_pruned_dirty_guard(args, fails);
    run_moe_decode_chunk_contiguous_multi_chunk_and_tail(args, fails);
    run_moe_swap_ab_tm8_parity(args, fails);
    run_moe_ws_shape_bench(args, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
