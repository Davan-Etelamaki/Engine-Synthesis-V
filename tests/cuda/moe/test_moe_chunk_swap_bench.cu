// Scope: MoE contiguous multi-chunk decode, swap-AB TM8 parity, workstation shape bench, and 48-layer router graph stress.
// Targets: es_moe_experts_exl3_mixed, es_moe_topk_with_shared_f32, es_set_moe_lda_enabled, es_get_moe_lda_enabled.
// Invariants: Parity and tail correctness, NaN poison/readback, OOB canary sabotage, CUDA-event roofline.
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

void run_moe_decode_chunk_contiguous_multi_chunk_and_tail(const TestArgs& args, int& fails) {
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
            ex.g_tr.resize(gu_u32);
            ex.u_tr.resize(gu_u32);
            ex.d_tr.resize(dn_u32);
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
        }
        auto deq_exp = [&](int32_t e) {
            auto& ex = exps[e];
            exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), hidden_dim, inter_dim, bpw, ex.g_w);
            exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), hidden_dim, inter_dim, bpw, ex.u_w);
            exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), inter_dim, hidden_dim, bpw, ex.d_w);
        };
        if (!args.bench) parallel_for(num_experts, deq_exp, 8);
        else for (int32_t e = 0; e < num_experts; ++e) deq_exp(e);
        for (int e = 0; e < num_experts; ++e) {
            auto& ex = exps[e];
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
            const int det_runs = args.bench ? 20 : 5;
            for (int run = 0; run < det_runs; ++run) {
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

            CUDA_CHECK(cudaFree(d_hidden));
            CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_wts));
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
            ex.g_tr.resize(gu_u32);
            ex.u_tr.resize(gu_u32);
            ex.d_tr.resize(dn_u32);
            exl3_ref::fill_rand_trellis(ex.g_tr, rng);
            exl3_ref::fill_rand_trellis(ex.u_tr, rng);
            exl3_ref::fill_rand_trellis(ex.d_tr, rng);
            make_signs(ex.g_suh, c.hidden_dim, 1.0f); make_signs(ex.g_svh, c.inter_dim, 0.25f);
            if (c.shared_gu_suh) ex.u_suh = ex.g_suh;
            else make_signs(ex.u_suh, c.hidden_dim, 1.0f);
            make_signs(ex.u_svh, c.inter_dim, 0.25f);
            make_signs(ex.d_suh, c.inter_dim, 1.0f);  make_signs(ex.d_svh, c.hidden_dim, 0.25f);
        }
        auto deq_exp = [&](int32_t e) {
            auto& ex = exps[e];
            exl3_ref::dequant_exl3_cb0(ex.g_tr.data(), c.hidden_dim, c.inter_dim, bpw, ex.g_w);
            exl3_ref::dequant_exl3_cb0(ex.u_tr.data(), c.hidden_dim, c.inter_dim, bpw, ex.u_w);
            exl3_ref::dequant_exl3_cb0(ex.d_tr.data(), c.inter_dim, c.hidden_dim, bpw, ex.d_w);
        };
        if (!args.bench) parallel_for(c.num_experts, deq_exp, 8);
        else for (int32_t e = 0; e < c.num_experts; ++e) deq_exp(e);
        for (int e = 0; e < c.num_experts; ++e) {
            auto& ex = exps[e];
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

        CUDA_CHECK(cudaFree(d_hidden));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree((void*)d_g_tr));
        CUDA_CHECK(cudaFree((void*)d_g_suh));
        CUDA_CHECK(cudaFree((void*)d_g_svh));
        CUDA_CHECK(cudaFree((void*)d_u_tr));
        if (!c.shared_gu_suh) CUDA_CHECK(cudaFree((void*)d_u_suh));
        CUDA_CHECK(cudaFree((void*)d_u_svh));
        CUDA_CHECK(cudaFree((void*)d_d_tr));
        CUDA_CHECK(cudaFree((void*)d_d_suh));
        CUDA_CHECK(cudaFree((void*)d_d_svh));
        for (int e = 0; e < c.num_experts; ++e) {
            CUDA_CHECK(cudaFree(h_g_tr[e]));
            CUDA_CHECK(cudaFree(h_g_suh[e]));
            CUDA_CHECK(cudaFree(h_g_svh[e]));
            CUDA_CHECK(cudaFree(h_u_tr[e]));
            if (!c.shared_gu_suh) CUDA_CHECK(cudaFree(h_u_suh[e]));
            CUDA_CHECK(cudaFree(h_u_svh[e]));
            CUDA_CHECK(cudaFree(h_d_tr[e]));
            CUDA_CHECK(cudaFree(h_d_suh[e]));
            CUDA_CHECK(cudaFree(h_d_svh[e]));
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
            CUDA_CHECK(cudaMemcpyAsync(gp, d_g_tr_slab, gu_u32 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(up, d_u_tr_slab, gu_u32 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(dp, d_d_tr_slab, dn_u32 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(gsu, d_g_suh_slab, hidden_dim * sizeof(half), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(gsv, d_g_svh_slab, inter_dim * sizeof(half), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(usu, d_u_suh_slab, hidden_dim * sizeof(half), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(usv, d_u_svh_slab, inter_dim * sizeof(half), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(dsu, d_d_suh_slab, inter_dim * sizeof(half), cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(dsv, d_d_svh_slab, hidden_dim * sizeof(half), cudaMemcpyDeviceToDevice, nullptr));
        }
        h_g_tr[e] = gp;
        h_g_suh[e] = gsu;
        h_g_svh[e] = gsv;
        h_u_tr[e] = up;
        h_u_suh[e] = usu;
        h_u_svh[e] = usv;
        h_d_tr[e] = dp;
        h_d_suh[e] = dsu;
        h_d_svh[e] = dsv;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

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

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree((void*)d_g_tr));
    CUDA_CHECK(cudaFree((void*)d_g_suh));
    CUDA_CHECK(cudaFree((void*)d_g_svh));
    CUDA_CHECK(cudaFree((void*)d_u_tr));
    CUDA_CHECK(cudaFree((void*)d_u_suh));
    CUDA_CHECK(cudaFree((void*)d_u_svh));
    CUDA_CHECK(cudaFree((void*)d_d_tr));
    CUDA_CHECK(cudaFree((void*)d_d_suh));
    CUDA_CHECK(cudaFree((void*)d_d_svh));
    CUDA_CHECK(cudaFree(d_g_tr_slab));
    CUDA_CHECK(cudaFree(d_u_tr_slab));
    CUDA_CHECK(cudaFree(d_d_tr_slab));
    CUDA_CHECK(cudaFree(d_g_suh_slab)); CUDA_CHECK(cudaFree(d_g_svh_slab));
    CUDA_CHECK(cudaFree(d_u_suh_slab)); CUDA_CHECK(cudaFree(d_u_svh_slab));
    CUDA_CHECK(cudaFree(d_d_suh_slab)); CUDA_CHECK(cudaFree(d_d_svh_slab));
}

void run_moe_ws_shape_bench(const TestArgs& args, int& fails) {
    run_moe_ws_shape_bench_bpw(3, args, fails);
    run_moe_ws_shape_bench_bpw(4, args, fails);
}

void ref_router_row_ext_f32(
    const half* hidden_row,
    const half* gate_w,
    const half* shared_w,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float conf_prune_thresh,
    bool lda_enabled,
    std::vector<int32_t>& ref_ids,
    std::vector<float>& ref_wts,
    float& ref_sg)
{
    std::vector<float> logits((size_t)num_experts, 0.0f);
    float max_all = -1e30f;
    for (int e = 0; e < num_experts; ++e) {
        const half* w = gate_w + (size_t)e * hidden_dim;
        float acc = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) {
            acc = std::fma(f16_to_f32(hidden_row[d]), f16_to_f32(w[d]), acc);
        }
        logits[e] = acc;
        if (acc > max_all) max_all = acc;
    }

    std::vector<int32_t> order((size_t)num_experts);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });

    double sum_all_e = 0.0;
    if (!norm_topk_prob) {
        for (int e = 0; e < num_experts; ++e) {
            sum_all_e += std::exp((double)(logits[e] - max_all));
        }
    }

    float max_top = logits[order[0]];
    ref_ids.resize((size_t)top_k);
    ref_wts.resize((size_t)top_k);
    double sum_top_e = 0.0;
    for (int k = 0; k < top_k; ++k) {
        ref_ids[k] = order[k];
        float ev = std::exp(logits[order[k]] - (norm_topk_prob ? max_top : max_all));
        ref_wts[k] = ev;
        sum_top_e += (double)ev;
    }
    float denom = (float)(norm_topk_prob ? sum_top_e : sum_all_e);
    float inv_denom = 1.0f / (denom + 1e-20f);
    float tot_w = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        ref_wts[k] *= inv_denom;
        tot_w += ref_wts[k];
    }

    if (conf_prune_thresh > 0.0f && conf_prune_thresh < 1.0f && top_k > 2 && tot_w > 0.0f) {
        float target_mass = conf_prune_thresh * tot_w;
        float cum_w = 0.0f;
        float sum_sq_all = 0.0f;
        float sum_sq_kept = 0.0f;
        int keep = 0;
        for (int k = 0; k < top_k; ++k) {
            float w = ref_wts[k];
            sum_sq_all += w * w;
            if (keep == k && !(k >= 2 && cum_w >= target_mass)) {
                cum_w += w;
                sum_sq_kept += w * w;
                keep = k + 1;
            }
        }
        if (keep < top_k && cum_w > 0.0f) {
            float l1_scale = tot_w / cum_w;
            float scale = l1_scale;
            if (lda_enabled && sum_sq_kept > 0.0f) {
                float lda_scale = std::sqrt(sum_sq_all / sum_sq_kept);
                scale = std::min(std::max(lda_scale, 1.0f), l1_scale);
            }
            for (int k = 0; k < keep; ++k) ref_wts[k] *= scale;
            for (int k = keep; k < top_k; ++k) {
                ref_ids[k] = -1;
                ref_wts[k] = 0.0f;
            }
        }
    }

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

void run_wave25_router_shape_case(
    const char* tag, int32_t rows, int32_t hidden_dim, int32_t num_experts,
    int32_t top_k, bool has_shared, bool norm_topk_prob, float conf_prune_thresh,
    const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x25B0u ^ (uint32_t)(rows * 37 + num_experts * 13 + (norm_topk_prob ? 7 : 0) + (has_shared ? 3 : 0)));
    const int32_t stride = has_shared ? (top_k + 1) : top_k;
    std::vector<half> h_hidden((size_t)rows * hidden_dim);
    std::vector<half> h_gate((size_t)num_experts * hidden_dim);
    std::vector<half> h_sgw((size_t)hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.35f, 0.35f);
    fill_rand_f16(h_gate, rng, -0.35f, 0.35f);
    fill_rand_f16(h_sgw, rng, -0.35f, 0.35f);

    // When testing conf_prune, boost 3 experts so cumulative weight crosses threshold cleanly.
    if (conf_prune_thresh > 0.0f) {
        for (int d = 0; d < hidden_dim; ++d) {
            float hv = f16_to_f32(h_hidden[d]);
            h_gate[(size_t)0 * hidden_dim + d] = f32_to_f16(hv * 0.45f);
            h_gate[(size_t)1 * hidden_dim + d] = f32_to_f16(hv * 0.38f);
            h_gate[(size_t)2 * hidden_dim + d] = f32_to_f16(hv * 0.32f);
        }
    }

    half *d_hidden = nullptr, *d_gate = nullptr, *d_sgw = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_sg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)rows * stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, (size_t)rows * stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        if (has_shared) {
            ES_CHECK(es_moe_topk_with_shared_f32(
                d_hidden, d_gate, d_sgw, d_ids, d_wts, d_sg,
                rows, hidden_dim, num_experts, top_k, norm_topk_prob ? 1 : 0, nullptr));
        } else {
            ES_CHECK(es_moe_topk_f32(
                d_hidden, d_gate, d_ids, d_wts, d_sg, d_sgw,
                rows, hidden_dim, num_experts, top_k, conf_prune_thresh, nullptr));
        }
    }, args.warmup, args.iters);

    std::vector<int32_t> h_ids((size_t)rows * stride);
    std::vector<float> h_wts((size_t)rows * stride);
    std::vector<float> h_sg((size_t)rows);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sg.data(), d_sg, h_sg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const bool lda_en = (es_get_moe_lda_enabled() != 0);
    float max_w_err = 0.0f;
    int id_mismatches = 0;
    int pruned_count = 0;
    for (int32_t r = 0; r < rows; ++r) {
        std::vector<int32_t> r_ids;
        std::vector<float> r_wts;
        float r_sg = 0.0f;
        ref_router_row_ext_f32(
            h_hidden.data() + (size_t)r * hidden_dim, h_gate.data(), h_sgw.data(),
            hidden_dim, num_experts, top_k, has_shared ? norm_topk_prob : true,
            has_shared ? 0.0f : conf_prune_thresh, lda_en, r_ids, r_wts, r_sg);
        max_w_err = std::max(max_w_err, std::fabs(h_sg[r] - r_sg));
        if (has_shared) {
            if (h_ids[(size_t)r * stride + top_k] != num_experts) ++id_mismatches;
            max_w_err = std::max(max_w_err, std::fabs(h_wts[(size_t)r * stride + top_k] - r_sg));
        }
        std::vector<std::pair<int32_t, float>> got_p((size_t)top_k), ref_p((size_t)top_k);
        for (int k = 0; k < top_k; ++k) {
            int32_t gid = h_ids[(size_t)r * stride + k];
            if (gid < 0) ++pruned_count;
            got_p[k] = {gid, h_wts[(size_t)r * stride + k]};
            ref_p[k] = {r_ids[k], r_wts[k]};
        }
        // Compute kth reference logit to distinguish true ID bugs from FP16-vs-FP32 boundary ties.
        float kth_ref_logit = -1e30f;
        if (r_ids.back() >= 0) {
            float acc = 0.0f;
            const half* hr = h_hidden.data() + (size_t)r * hidden_dim;
            const half* gr = h_gate.data() + (size_t)r_ids.back() * hidden_dim;
            for (int d = 0; d < hidden_dim; ++d) acc = std::fma(f16_to_f32(hr[d]), f16_to_f32(gr[d]), acc);
            kth_ref_logit = acc;
        }
        for (int k = 0; k < top_k; ++k) {
            int32_t gid = got_p[k].first;
            bool found = false;
            for (int j = 0; j < top_k; ++j) {
                if (ref_p[j].first == gid) {
                    found = true;
                    max_w_err = std::max(max_w_err, std::fabs(got_p[k].second - ref_p[j].second));
                    break;
                }
            }
            if (!found) {
                if (gid < 0) {
                    ++id_mismatches;
                } else {
                    float acc = 0.0f;
                    const half* hr = h_hidden.data() + (size_t)r * hidden_dim;
                    const half* gr = h_gate.data() + (size_t)gid * hidden_dim;
                    for (int d = 0; d < hidden_dim; ++d) acc = std::fma(f16_to_f32(hr[d]), f16_to_f32(gr[d]), acc);
                    if (std::fabs(acc - kth_ref_logit) >= 2.0e-2f) {
                        ++id_mismatches;
                    }
                }
            }
        }
    }

    bool prune_ok = (conf_prune_thresh <= 0.0f) || (pruned_count > 0);
    bool pass = prune_ok && (id_mismatches == 0) && (max_w_err < 1.5e-2f);
    report_case(tag, pass, max_w_err, (float)id_mismatches, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_sgw));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_sg));
}

void run_wave25_router_48layer_graph_stress(const TestArgs& args, int& fails) {
    (void)args;
    const int32_t num_layers = 48;
    const int32_t rows = 1;
    const int32_t hidden_dim = 2560;
    const int32_t num_experts = 512;
    const int32_t top_k = 10;
    const int32_t stride = top_k + 1;

    Xorshift32 rng(0x2548u);
    std::vector<half> h_hidden((size_t)num_layers * rows * hidden_dim);
    std::vector<half> h_gate((size_t)num_layers * num_experts * hidden_dim);
    std::vector<half> h_sgw((size_t)num_layers * hidden_dim);
    fill_rand_f16(h_hidden, rng, -0.35f, 0.35f);
    if (!args.bench) {
        parallel_for(num_layers, [&](int32_t l) {
            Xorshift32 lrng(0x2548u ^ ((uint32_t)(l + 1) * 0x9E3779B9u));
            half* dst = h_gate.data() + (size_t)l * num_experts * hidden_dim;
            const size_t cnt = (size_t)num_experts * hidden_dim;
            for (size_t i = 0; i < cnt; ++i) dst[i] = f32_to_f16(lrng.next_f32(-0.35f, 0.35f));
        }, 8);
    } else {
        fill_rand_f16(h_gate, rng, -0.35f, 0.35f);
    }
    fill_rand_f16(h_sgw, rng, -0.35f, 0.35f);

    // Precompute CPU reference for all 48 layers.
    std::vector<std::vector<int32_t>> ref_ids((size_t)num_layers);
    std::vector<std::vector<float>> ref_wts((size_t)num_layers);
    std::vector<float> ref_sg((size_t)num_layers, 0.0f);
    auto eval_layer = [&](int32_t l) {
        ref_router_row_ext_f32(
            h_hidden.data() + (size_t)l * hidden_dim,
            h_gate.data() + (size_t)l * num_experts * hidden_dim,
            h_sgw.data() + (size_t)l * hidden_dim,
            hidden_dim, num_experts, top_k, true, 0.0f, false,
            ref_ids[l], ref_wts[l], ref_sg[l]);
    };
    if (!args.bench) {
        parallel_for(num_layers, eval_layer, 8);
    } else {
        for (int32_t l = 0; l < num_layers; ++l) eval_layer(l);
    }

    half *d_hidden = nullptr, *d_gate = nullptr, *d_sgw = nullptr;
    int32_t *d_ids_eager = nullptr, *d_ids_graph = nullptr;
    float *d_wts_eager = nullptr, *d_wts_graph = nullptr;
    float *d_sg_eager = nullptr, *d_sg_graph = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sgw, h_sgw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids_eager, (size_t)num_layers * stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ids_graph, (size_t)num_layers * stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts_eager, (size_t)num_layers * stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wts_graph, (size_t)num_layers * stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg_eager, (size_t)num_layers * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sg_graph, (size_t)num_layers * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sgw, h_sgw.data(), h_sgw.size() * sizeof(half), cudaMemcpyHostToDevice));

    // 1. Eager 48-layer sequential execution into shared g_moe_router_partials / g_moe_router_done[0].
    for (int32_t l = 0; l < num_layers; ++l) {
        ES_CHECK(es_moe_topk_with_shared_f32(
            d_hidden + (size_t)l * hidden_dim,
            d_gate + (size_t)l * num_experts * hidden_dim,
            d_sgw + (size_t)l * hidden_dim,
            d_ids_eager + (size_t)l * stride,
            d_wts_eager + (size_t)l * stride,
            d_sg_eager + (size_t)l,
            rows, hidden_dim, num_experts, top_k, 1, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> eager_ids((size_t)num_layers * stride);
    std::vector<float> eager_wts((size_t)num_layers * stride);
    std::vector<float> eager_sg((size_t)num_layers);
    CUDA_CHECK(cudaMemcpy(eager_ids.data(), d_ids_eager, eager_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(eager_wts.data(), d_wts_eager, eager_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(eager_sg.data(), d_sg_eager, eager_sg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int eager_id_mismatches = 0;
    float eager_max_w_err = 0.0f;
    for (int32_t l = 0; l < num_layers; ++l) {
        if (eager_ids[(size_t)l * stride + top_k] != num_experts) ++eager_id_mismatches;
        eager_max_w_err = std::max(eager_max_w_err, std::fabs(eager_wts[(size_t)l * stride + top_k] - ref_sg[l]));
        eager_max_w_err = std::max(eager_max_w_err, std::fabs(eager_sg[l] - ref_sg[l]));
        std::vector<std::pair<int32_t, float>> got_p((size_t)top_k), ref_p((size_t)top_k);
        for (int k = 0; k < top_k; ++k) {
            got_p[k] = {eager_ids[(size_t)l * stride + k], eager_wts[(size_t)l * stride + k]};
            ref_p[k] = {ref_ids[l][k], ref_wts[l][k]};
        }
        std::sort(got_p.begin(), got_p.end());
        std::sort(ref_p.begin(), ref_p.end());
        for (int k = 0; k < top_k; ++k) {
            if (got_p[k].first != ref_p[k].first) ++eager_id_mismatches;
            else eager_max_w_err = std::max(eager_max_w_err, std::fabs(got_p[k].second - ref_p[k].second));
        }
    }
    report_case("w25_moe_router_48L_eager", (eager_id_mismatches == 0 && eager_max_w_err < 1.5e-2f),
                eager_max_w_err, (float)eager_id_mismatches, 0.0f, 0.0, 0.0, fails);

    // 2. CUDA Graph capture of all 48 layers + 5x replay.
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    for (int32_t l = 0; l < num_layers; ++l) {
        ES_CHECK(es_moe_topk_with_shared_f32(
            d_hidden + (size_t)l * hidden_dim,
            d_gate + (size_t)l * num_experts * hidden_dim,
            d_sgw + (size_t)l * hidden_dim,
            d_ids_graph + (size_t)l * stride,
            d_wts_graph + (size_t)l * stride,
            d_sg_graph + (size_t)l,
            rows, hidden_dim, num_experts, top_k, 1, reinterpret_cast<es_stream_t>(cap_stream)));
    }
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    int graph_id_mismatches = 0;
    float graph_max_w_err = 0.0f;
    std::vector<int32_t> graph_ids((size_t)num_layers * stride);
    std::vector<float> graph_wts((size_t)num_layers * stride);
    std::vector<float> graph_sg((size_t)num_layers);
    for (int rep = 0; rep < 5; ++rep) {
        CUDA_CHECK(cudaMemsetAsync(d_ids_graph, 0xFF, graph_ids.size() * sizeof(int32_t), cap_stream));
        CUDA_CHECK(cudaMemsetAsync(d_wts_graph, 0, graph_wts.size() * sizeof(float), cap_stream));
        CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));

        CUDA_CHECK(cudaMemcpy(graph_ids.data(), d_ids_graph, graph_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(graph_wts.data(), d_wts_graph, graph_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(graph_sg.data(), d_sg_graph, graph_sg.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int32_t l = 0; l < num_layers; ++l) {
            for (int k = 0; k < stride; ++k) {
                size_t idx = (size_t)l * stride + k;
                if (graph_ids[idx] != eager_ids[idx]) ++graph_id_mismatches;
                graph_max_w_err = std::max(graph_max_w_err, std::fabs(graph_wts[idx] - eager_wts[idx]));
            }
            graph_max_w_err = std::max(graph_max_w_err, std::fabs(graph_sg[l] - eager_sg[l]));
        }
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));

    report_case("w25_moe_router_48L_graph5x", (graph_id_mismatches == 0 && graph_max_w_err < 1e-6f),
                graph_max_w_err, (float)graph_id_mismatches, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_sgw));
    CUDA_CHECK(cudaFree(d_ids_eager));
    CUDA_CHECK(cudaFree(d_ids_graph));
    CUDA_CHECK(cudaFree(d_wts_eager));
    CUDA_CHECK(cudaFree(d_wts_graph));
    CUDA_CHECK(cudaFree(d_sg_eager));
    CUDA_CHECK(cudaFree(d_sg_graph));
}

void run_wave25_moe_router_suite(const TestArgs& args, int& fails) {
    // a) Prod shape (H=2560, E=512, K=10, has_shared=1) across rows in {1, 4, 8, 9, 16}.
    const int32_t prod_rows[] = {1, 4, 8, 9, 16};
    for (int32_t r : prod_rows) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "w25_router_prod_r%d_e512_norm1", r);
        run_wave25_router_shape_case(tag, r, 2560, 512, 10, true, true, 0.0f, args, fails);
    }
    // norm_topk_prob = false, num_experts = 514 (>512 SMEM path), and conf_prune active.
    run_wave25_router_shape_case("w25_router_prod_r1_e512_norm0", 1, 2560, 512, 10, true, false, 0.0f, args, fails);
    run_wave25_router_shape_case("w25_router_prod_r4_e514_norm1", 4, 2560, 514, 10, true, true, 0.0f, args, fails);
    run_wave25_router_shape_case("w25_router_prod_r4_e514_norm0", 4, 2560, 514, 10, true, false, 0.0f, args, fails);
    run_wave25_router_shape_case("w25_router_prod_r1_e512_cprune", 1, 2560, 512, 10, false, true, 0.70f, args, fails);
    // b) 48-layer L1 coherence & CUDA Graph 5x replay stress test.
    run_wave25_router_48layer_graph_stress(args, fails);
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
    std::printf("=== test_moe_chunk_swap_bench (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;
    run_moe_decode_chunk_contiguous_multi_chunk_and_tail(args, fails);
    run_moe_swap_ab_tm8_parity(args, fails);
    run_moe_ws_shape_bench(args, fails);
    run_wave25_moe_router_suite(args, fails);
    run_moe_law33_guard("moe_chunk_swap_bench_law33", args, fails);
    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
