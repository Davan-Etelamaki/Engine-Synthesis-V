// Scope: MoE prefill bit-exact determinism, NVFP4 r64/r512 determinism, decode graph survival, ballot det10, and dirty-guard proofs.
// Targets: es_moe_experts_exl3_mixed, es_get_moe_ballot_verify_enabled, es_set_moe_ballot_verify_enabled.
// Invariants: Zero-memset pruned dirty guard, bit-exact determinism, NaN poison/readback, OOB canary sabotage, roofline.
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
        bpw, bpw, nullptr, nullptr, nullptr, cb, reinterpret_cast<es_stream_t>(stream));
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

namespace es_internal {
cudaError_t launch_moe_gather_had_padded_nvfp4(
    cudaStream_t stream,
    const half* hidden_f16,
    const int32_t* sorted_pairs,
    const int32_t* d_batch_eids,
    const int32_t* d_batch_pair_off,
    const int32_t* d_batch_counts,
    const void* const* d_gate_suh,
    const void* const* d_up_suh,
    uint8_t* x_gate_fp4,
    uint8_t* x_gate_sf,
    uint8_t* x_up_fp4,
    uint8_t* x_up_sf,
    int32_t B,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k,
    int use_4over6);

cudaError_t launch_moe_svh_swiglu_dsuh_padded_nvfp4(
    cudaStream_t stream,
    const half* gate_in,
    const half* up_in,
    const int32_t* d_batch_eids,
    const int32_t* d_batch_counts,
    const void* const* d_gate_svh,
    const void* const* d_up_svh,
    const void* const* d_down_suh,
    uint8_t* act_fp4,
    uint8_t* act_sf,
    float* row_token_scales,
    int32_t B,
    int32_t n_pad,
    int32_t inter_dim,
    int use_4over6);
}  // namespace es_internal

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

void run_moe_prefill_nvfp4_bit_exact_determinism_case(
    int32_t rows, const char* name, bool require_nvfp4_vs_fp8_diff, const TestArgs& args, int& fails)
{
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 12) {
        std::fprintf(stderr, "  FAIL: %s requires sm_120+ (got sm_%d0)\n", name, major);
        ++fails;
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

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out_fp8));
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
    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_out_dec));
    CUDA_CHECK(cudaFree(d_out_pre));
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
        CUDA_CHECK(cudaFree(d_hidden));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_wts));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    }
    es_set_moe_ballot_verify_enabled(prev_en);

    report_case("moe_ballot_verify_det10_r4_r8", all_ok && total_diff_bits == 0,
                (float)total_diff_bits, 0.0f, 0.0f, 0.0, 0.0, fails);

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
        if (paths[pi].need_sm120 && major < 12) {
            std::fprintf(stderr, "  FAIL: NVFP4 prefill determinism path requires sm_120+ (got sm_%d0)\n", major);
            ++fails;
            continue;
        }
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



static void run_moe_nvfp4_sf_tail_poison_case(
    const char* name, int32_t n_pad, int32_t c0, int32_t c1, uint32_t seed, int& fails)
{
    constexpr int32_t B = 2;
    const int32_t n_sf_pad = (n_pad + 127) & ~127;
    constexpr int32_t dim = 512;
    constexpr int32_t top_k = 2;
    const int32_t rows = c0 + c1;
    constexpr int32_t k_sf_tiles = dim >> 6;
    const size_t sf_batch_bytes = (size_t)(n_sf_pad >> 7) * (size_t)k_sf_tiles * 512ULL;
    const size_t total_sf_bytes = (size_t)B * sf_batch_bytes;
    const size_t total_fp4_bytes = (size_t)B * (size_t)n_pad * (size_t)(dim >> 1);
    const size_t total_act_elems = (size_t)B * (size_t)n_pad * (size_t)dim;

    Xorshift32 rng(seed);
    std::vector<half> h_hidden((size_t)rows * (size_t)dim);
    std::vector<half> h_gate_in(total_act_elems);
    std::vector<half> h_up_in(total_act_elems);
    std::vector<half> h_g_suh(dim), h_u_suh(dim), h_g_svh(dim), h_u_svh(dim), h_d_suh(dim);
    fill_rand_f16(h_hidden, rng, -1.5f, 1.5f);
    fill_rand_f16(h_gate_in, rng, -2.0f, 2.0f);
    fill_rand_f16(h_up_in, rng, -2.0f, 2.0f);
    for (int i = 0; i < dim; ++i) {
        h_g_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        h_u_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        h_g_svh[i] = f32_to_f16((rng.next_u32() & 1u) ? 0.5f : -0.5f);
        h_u_svh[i] = f32_to_f16((rng.next_u32() & 1u) ? 0.5f : -0.5f);
        h_d_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    }

    const std::vector<int32_t> h_eids = {0, 1};
    const std::vector<int32_t> h_poff = {0, c0};
    const std::vector<int32_t> h_cnts = {c0, c1};
    std::vector<int32_t> h_pairs((size_t)rows);
    for (int32_t i = 0; i < rows; ++i) h_pairs[i] = ((i * 3) % rows) * top_k + (i & 1);

    law33::GuardedBuf<half> d_hidden(h_hidden.size()), d_gate_in(h_gate_in.size()), d_up_in(h_up_in.size());
    law33::GuardedBuf<half> d_g_suh_v(dim), d_u_suh_v(dim), d_g_svh_v(dim), d_u_svh_v(dim), d_d_suh_v(dim);
    law33::GuardedBuf<int32_t> d_eids(B), d_poff(B), d_cnts(B), d_pairs(h_pairs.size());
    d_hidden.upload(h_hidden);
    d_gate_in.upload(h_gate_in);
    d_up_in.upload(h_up_in);
    d_g_suh_v.upload(h_g_suh);
    d_u_suh_v.upload(h_u_suh);
    d_g_svh_v.upload(h_g_svh);
    d_u_svh_v.upload(h_u_svh);
    d_d_suh_v.upload(h_d_suh);
    d_eids.upload(h_eids);
    d_poff.upload(h_poff);
    d_cnts.upload(h_cnts);
    d_pairs.upload(h_pairs);

    auto upload_pair_ptrs = [](const void* p0, const void* p1) -> const void* const* {
        const void* h[2] = {p0, p1};
        void** d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, sizeof(h)));
        CUDA_CHECK(cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice));
        return (const void* const*)d;
    };
    const void* const* d_gate_suh = upload_pair_ptrs(d_g_suh_v.cptr(), d_u_suh_v.cptr());
    const void* const* d_up_suh   = upload_pair_ptrs(d_u_suh_v.cptr(), d_g_suh_v.cptr());
    const void* const* d_gate_svh = upload_pair_ptrs(d_g_svh_v.cptr(), d_u_svh_v.cptr());
    const void* const* d_up_svh   = upload_pair_ptrs(d_u_svh_v.cptr(), d_g_svh_v.cptr());
    const void* const* d_down_suh = upload_pair_ptrs(d_d_suh_v.cptr(), d_d_suh_v.cptr());

    law33::GuardedBuf<uint8_t> d_g_fp4(total_fp4_bytes), d_u_fp4(total_fp4_bytes), d_a_fp4(total_fp4_bytes);
    law33::GuardedBuf<uint8_t> d_g_sf(total_sf_bytes), d_u_sf(total_sf_bytes), d_a_sf(total_sf_bytes);
    law33::GuardedBuf<float> d_ts((size_t)B * (size_t)n_pad);

    auto sf_off = [&](int32_t b, int32_t r, int32_t kt) -> size_t {
        const size_t r_tile = (size_t)(r >> 7), sub_r = (size_t)((r >> 5) & 3), r32 = (size_t)(r & 31);
        return (size_t)b * sf_batch_bytes + (r_tile * (size_t)k_sf_tiles + (size_t)kt) * 512ULL + r32 * 16ULL + sub_r * 4ULL;
    };

    auto run_once = [&](uint8_t fill_byte) {
        CUDA_CHECK(cudaMemset(d_g_fp4.ptr(), fill_byte, total_fp4_bytes));
        CUDA_CHECK(cudaMemset(d_u_fp4.ptr(), fill_byte, total_fp4_bytes));
        CUDA_CHECK(cudaMemset(d_a_fp4.ptr(), fill_byte, total_fp4_bytes));
        CUDA_CHECK(cudaMemset(d_g_sf.ptr(), fill_byte, total_sf_bytes));
        CUDA_CHECK(cudaMemset(d_u_sf.ptr(), fill_byte, total_sf_bytes));
        CUDA_CHECK(cudaMemset(d_a_sf.ptr(), fill_byte, total_sf_bytes));
        CUDA_CHECK(cudaMemset(d_ts.ptr(), fill_byte, (size_t)B * (size_t)n_pad * sizeof(float)));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (fill_byte == 0xFFu) {
            const auto pre_g = d_g_sf.download(), pre_u = d_u_sf.download(), pre_a = d_a_sf.download();
            for (int32_t b = 0; b < B; ++b) {
                const size_t tail0 = sf_off(b, n_pad, 0);
                if (pre_g[tail0] != 0xFFu || pre_u[tail0] != 0xFFu || pre_a[tail0] != 0xFFu) {
                    std::fprintf(stderr, "  FAIL: 0xFF poison did not land on %s batch=%d tail\n", name, b);
                    ++fails;
                }
            }
        }
        CUDA_CHECK(es_internal::launch_moe_gather_had_padded_nvfp4(
            nullptr, d_hidden.cptr(), d_pairs.cptr(), d_eids.cptr(), d_poff.cptr(), d_cnts.cptr(),
            d_gate_suh, d_up_suh, d_g_fp4.ptr(), d_g_sf.ptr(), d_u_fp4.ptr(), d_u_sf.ptr(),
            B, n_pad, dim, top_k, 1));
        CUDA_CHECK(es_internal::launch_moe_svh_swiglu_dsuh_padded_nvfp4(
            nullptr, d_gate_in.cptr(), d_up_in.cptr(), d_eids.cptr(), d_cnts.cptr(),
            d_gate_svh, d_up_svh, d_down_suh, d_a_fp4.ptr(), d_a_sf.ptr(), d_ts.ptr(),
            B, n_pad, dim, 1));
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    run_once(0x00u);
    const auto base_g_sf = d_g_sf.download(), base_u_sf = d_u_sf.download(), base_a_sf = d_a_sf.download();
    const auto base_g_fp4 = d_g_fp4.download(), base_u_fp4 = d_u_fp4.download(), base_a_fp4 = d_a_fp4.download();
    const auto base_ts = d_ts.download();

    run_once(0xFFu);
    const auto got_g_sf = d_g_sf.download(), got_u_sf = d_u_sf.download(), got_a_sf = d_a_sf.download();
    const auto got_g_fp4 = d_g_fp4.download(), got_u_fp4 = d_u_fp4.download(), got_a_fp4 = d_a_fp4.download();
    const auto got_ts = d_ts.download();

    const bool canary_ok =
        d_g_fp4.verify_canaries("nvfp4_sf_tail_g_fp4") && d_u_fp4.verify_canaries("nvfp4_sf_tail_u_fp4") &&
        d_a_fp4.verify_canaries("nvfp4_sf_tail_a_fp4") && d_g_sf.verify_canaries("nvfp4_sf_tail_g_sf") &&
        d_u_sf.verify_canaries("nvfp4_sf_tail_u_sf") && d_a_sf.verify_canaries("nvfp4_sf_tail_a_sf") &&
        d_ts.verify_canaries("nvfp4_sf_tail_ts");

    int mism = 0;
    if (std::memcmp(base_g_sf.data(), got_g_sf.data(), total_sf_bytes) != 0) ++mism;
    if (std::memcmp(base_u_sf.data(), got_u_sf.data(), total_sf_bytes) != 0) ++mism;
    if (std::memcmp(base_a_sf.data(), got_a_sf.data(), total_sf_bytes) != 0) ++mism;
    if (std::memcmp(base_g_fp4.data(), got_g_fp4.data(), total_fp4_bytes) != 0) ++mism;
    if (std::memcmp(base_u_fp4.data(), got_u_fp4.data(), total_fp4_bytes) != 0) ++mism;
    if (std::memcmp(base_a_fp4.data(), got_a_fp4.data(), total_fp4_bytes) != 0) ++mism;
    if (std::memcmp(base_ts.data(), got_ts.data(), base_ts.size() * sizeof(float)) != 0) ++mism;

    int tail_nz = 0;
    bool active_nz = true;
    for (int32_t b = 0; b < B; ++b) {
        size_t g_nz = 0, u_nz = 0, a_nz = 0;
        for (int32_t r = 0; r < h_cnts[b]; ++r) {
            for (int32_t kt = 0; kt < k_sf_tiles; ++kt) {
                const size_t off = sf_off(b, r, kt);
                for (int j = 0; j < 4; ++j) {
                    if (got_g_sf[off + j] != 0u) ++g_nz;
                    if (got_u_sf[off + j] != 0u) ++u_nz;
                    if (got_a_sf[off + j] != 0u) ++a_nz;
                }
            }
        }
        if (g_nz == 0 || u_nz == 0 || a_nz == 0) active_nz = false;
        for (int32_t r = n_pad; r < n_sf_pad; ++r) {
            for (int32_t kt = 0; kt < k_sf_tiles; ++kt) {
                const size_t off = sf_off(b, r, kt);
                for (int j = 0; j < 4; ++j) {
                    if (got_g_sf[off + j] != 0u || got_u_sf[off + j] != 0u || got_a_sf[off + j] != 0u) ++tail_nz;
                }
            }
        }
    }
    report_case(name, canary_ok && active_nz && mism == 0 && tail_nz == 0,
                (float)(mism + tail_nz + (active_nz ? 0 : 1)), 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree((void*)d_gate_suh));
    CUDA_CHECK(cudaFree((void*)d_up_suh));
    CUDA_CHECK(cudaFree((void*)d_gate_svh));
    CUDA_CHECK(cudaFree((void*)d_up_svh));
    CUDA_CHECK(cudaFree((void*)d_down_suh));
}

static void run_moe_nvfp4_sf_tail_poison_guard(int& fails) {
    run_moe_nvfp4_sf_tail_poison_case("moe_nvfp4_sf_tail_0xff_n16", 16, 11, 14, 0x5F7A1101u, fails);
    run_moe_nvfp4_sf_tail_poison_case("moe_nvfp4_sf_tail_0xff_n144", 144, 130, 141, 0x5F7A1144u, fails);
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
    std::printf("=== test_moe_determinism_graph (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;
    run_moe_prefill_bit_exact_determinism(args, fails);
    run_moe_prefill_nvfp4_bit_exact_determinism_case(64, "moe_prefill_nvfp4_bit_exact_determinism", false, args, fails);
    run_moe_prefill_nvfp4_bit_exact_determinism_case(512, "moe_prefill_nvfp4_r512_bit_exact_determinism", true, args, fails);
    run_moe_decode_graph_survives_prefill_growth(args, fails);
    run_moe_ballot_verify_det10(args, fails);
    run_moe_prefill_zero_memset_pruned_dirty_guard(args, fails);
    run_moe_nvfp4_sf_tail_poison_guard(fails);
    run_moe_law33_guard("moe_determinism_graph_law33", args, fails);
    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
