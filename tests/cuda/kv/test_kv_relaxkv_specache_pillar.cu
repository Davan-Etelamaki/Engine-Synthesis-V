// Scope: RelaxKV Re-RoPE, SpecCache 2-bit page proxy scoring, and Pillar attention page reuse.
// Targets: es_relaxkv_rerope_k_f16, es_specache_{pack_k_2bit,score_pages_2bit}, es_pillar_*.
// Invariants: Re-RoPE group laws, 2-bit proxy monotonicity, NaN poison, HBM roofline, and sabotage RED arm.
#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
#include "es_kernels/ops.h"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
es_status_t es_sealkv_seal_page_kvarn(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16, void* k_std_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream);

es_status_t es_nvfp4_dequant_kv_layer_f16_kvarn(
    const void* k_nvfp4, const void* k_scales,
    const void* k_mean_fp16, const void* k_std_fp16,
    const void* v_nvfp4, const void* v_scales,
    const void* k_fp16_ring, const void* v_fp16_ring,
    const int32_t* d_block_table, const int32_t* d_page_fp16_slot,
    void* k_flat_f16, void* v_flat_f16,
    int32_t kv_len, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, es_stream_t stream);

es_status_t es_flash_attn_prefill_triangle_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    int32_t sink_tokens, int32_t window_tokens, int32_t last_full_tokens,
    es_stream_t stream);

es_status_t es_flash_attn_prefill_scored_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    float* d_block_scores, es_stream_t stream);

es_status_t es_uniprefill_select_and_compact_f32(
    const float* d_block_scores, float* streams_f32, int32_t* d_positions,
    int32_t* h_out_kept_rows, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t block_size, int32_t sink_blocks, int32_t tail_blocks,
    float keep_ratio, es_stream_t stream);

es_status_t es_kv_append_nvfp4_indexed(
    const void* k_new, const void* v_new, void* k_nvfp4,
    void* k_scales_e4m3, const void* k_mean_fp16, void* v_nvfp4,
    void* v_scales_e4m3, const EsGraphDesc* desc, const int32_t* d_positions,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream);

int es_hydragen_shared_prefix_qsa_f16(
    const void* q_f16, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const int32_t* shared_page_ids, int n_shared_pages, int shared_len, int B, int num_q_heads,
    int num_kv_heads, int head_dim, int page_size, float scale,
    void* o_prefix_f16, float* lse_prefix_f32, es_stream_t stream);

int es_hydragen_merge_prefix_suffix_f16(
    const void* o_pfx_f16, const float* lse_pfx,
    const void* o_sfx_f16, const float* lse_sfx,
    void* o_out_f16, int B, int num_q_heads, int head_dim, es_stream_t stream);

int es_relaxkv_rerope_k_f16(
    const void* k_in_f16, void* k_out_f16,
    int num_tokens, int num_kv_heads, int head_dim, int rot_dim,
    int delta_pos, float rope_theta, float yarn_mscale, es_stream_t stream);

int es_specache_pack_k_2bit(
    const void* k_page_mean_f16, uint8_t* out_codes_2bit, void* out_scale_zero_f16,
    int num_pages, int num_kv_heads, int head_dim, es_stream_t stream);

int es_specache_score_pages_2bit(
    const void* q_f16, const uint8_t* codes_2bit, const void* scale_zero_f16,
    float* out_scores_f32, int num_pages, int num_q_heads, int num_kv_heads,
    int head_dim, es_stream_t stream);

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores, float* ema_page_scores,
    int num_pages, float ema_decay, es_stream_t stream);

int es_pillar_select_topk_pages(
    const float* ema_page_scores, int32_t* out_page_indices,
    int num_pages, int top_k, int sink_pages, int recent_pages, es_stream_t stream);
}


namespace {
void run_relaxkv_rerope_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x7E1Au);
    const int32_t num_tokens = 256;
    const int32_t num_q_heads = 4;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t rot_dim = 96;  // partial RoPE to verify both rotated and passthrough dims
    const float rope_theta = 1000000.0f;
    const int32_t pos_old = 100;
    const int32_t delta_pos = 400;
    const int32_t pos_new = pos_old + delta_pos;  // 500
    const size_t elems = (size_t)num_tokens * num_kv_heads * head_dim;

    std::vector<half> h_k_orig(elems);
    fill_rand_f16(h_k_orig, rng, -1.0f, 1.0f);
    std::vector<int32_t> h_pos_old(num_tokens), h_pos_new(num_tokens);
    for (int t = 0; t < num_tokens; ++t) {
        h_pos_old[t] = pos_old + t;
        h_pos_new[t] = pos_new + t;
    }

    half *d_q_dummy = nullptr, *d_k_100 = nullptr, *d_k_500 = nullptr, *d_k_rerope = nullptr;
    int32_t *d_pos_old = nullptr, *d_pos_new = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_dummy, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_100, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_500, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_rerope, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pos_old, (size_t)num_tokens * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos_new, (size_t)num_tokens * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q_dummy, h_k_orig.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_100, h_k_orig.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_500, h_k_orig.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_old, h_pos_old.data(), (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_new, h_pos_new.data(), (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Apply direct RoPE at pos=100+t and direct RoPE at pos=500+t
    ES_CHECK(es_rope_yarn_f16(d_q_dummy, d_k_100, d_pos_old, num_tokens, num_q_heads, num_kv_heads,
                              head_dim, rot_dim, rope_theta, 1.0f, 1.0f, 32.0f, 1.0f, 32768, nullptr));
    ES_CHECK(es_rope_yarn_f16(d_q_dummy, d_k_500, d_pos_new, num_tokens, num_q_heads, num_kv_heads,
                              head_dim, rot_dim, rope_theta, 1.0f, 1.0f, 32.0f, 1.0f, 32768, nullptr));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_relaxkv_rerope_k_f16(
            d_k_100, d_k_rerope, num_tokens, num_kv_heads, head_dim, rot_dim,
            delta_pos, rope_theta, 1.0f, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_k_rerope(elems), h_k_500(elems);
    CUDA_CHECK(cudaMemcpy(h_k_rerope.data(), d_k_rerope, elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_500.data(), d_k_500, elems * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref_f(elems);
    for (size_t i = 0; i < elems; ++i) ref_f[i] = f16_to_f32(h_k_500[i]);
    ErrStats err = compute_err_f16(h_k_rerope.data(), ref_f.data(), elems);

    bool pass = (err.max_abs < 2e-3f);
    std::printf("  [RelaxKV delta-RoPE +400] max_err=%.2e rel_l2=%.2e us=%.1fus\n",
                err.max_abs, err.rel_l2, us);
    report_case("relaxkv_rerope_k_f16_delta400", pass, err.max_abs, err.rel_l2, us,
                (double)(elems * sizeof(half) * 2), 0.0, fails);

    CUDA_CHECK(cudaFree(d_q_dummy)); CUDA_CHECK(cudaFree(d_k_100));
    CUDA_CHECK(cudaFree(d_k_500));   CUDA_CHECK(cudaFree(d_k_rerope));
    CUDA_CHECK(cudaFree(d_pos_old)); CUDA_CHECK(cudaFree(d_pos_new));
}

void run_specache_2bit_proxy_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x5BECu);
    const int32_t num_pages = 128;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t needle_p1 = 37;
    const int32_t needle_p2 = 91;

    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_kmean((size_t)num_pages * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.2f, 0.2f);
    fill_rand_f16(h_kmean, rng, -0.2f, 0.2f);

    // Plant needle 1 at page 37 on KV head 1 (aligned with Q head 5)
    for (int d = 0; d < 64; ++d) {
        float s = (d & 1) ? 1.8f : -1.8f;
        h_kmean[((size_t)needle_p1 * num_kv_heads + 1) * head_dim + d] = f32_to_f16(s);
        h_q[(size_t)(1 * 4 + 1) * head_dim + d] = f32_to_f16(s);
    }
    // Plant needle 2 at page 91 on KV head 3 (aligned with Q head 14)
    for (int d = 64; d < 128; ++d) {
        float s = (d & 1) ? -1.8f : 1.8f;
        h_kmean[((size_t)needle_p2 * num_kv_heads + 3) * head_dim + d] = f32_to_f16(s);
        h_q[(size_t)(3 * 4 + 2) * head_dim + d] = f32_to_f16(s);
    }

    const size_t codes_bytes = (size_t)num_pages * num_kv_heads * (head_dim / 4);
    const size_t sz_bytes = (size_t)num_pages * num_kv_heads * 2 * sizeof(half);

    half *d_q = nullptr, *d_kmean = nullptr, *d_sz = nullptr;
    uint8_t* d_codes = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, h_kmean.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_codes, codes_bytes));
    CUDA_CHECK(cudaMalloc(&d_sz, sz_bytes));
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)num_pages * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kmean, h_kmean.data(), h_kmean.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK((es_status_t)es_specache_pack_k_2bit(
        d_kmean, d_codes, d_sz, num_pages, num_kv_heads, head_dim, nullptr));

    CudaTimer timer;
    float us_score = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_specache_score_pages_2bit(
            d_q, d_codes, d_sz, d_scores, num_pages, num_q_heads, num_kv_heads, head_dim, nullptr));
    }, args.warmup, args.iters);

    std::vector<float> h_scores(num_pages);
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, (size_t)num_pages * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<int32_t> order(num_pages);
    for (int p = 0; p < num_pages; ++p) order[p] = p;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return h_scores[a] > h_scores[b];
    });

    bool found1 = false, found2 = false;
    for (int k = 0; k < 4; ++k) {
        if (order[k] == needle_p1) found1 = true;
        if (order[k] == needle_p2) found2 = true;
    }
    int hits = (int)found1 + (int)found2;
    bool pass = (hits == 2);

    std::printf("  [SpeCache 2-bit 128p] top4=[%d,%d,%d,%d] needle_recall=%d/2 (%.0f%%) score_us=%.1fus\n",
                order[0], order[1], order[2], order[3], hits, 50.0f * (float)hits, us_score);
    report_case("specache_2bit_proxy_128p_top4_recall", pass,
                pass ? 0.0f : 1.0f, pass ? 0.0f : 1.0f, us_score,
                (double)(codes_bytes + sz_bytes + h_q.size() * sizeof(half)), 0.0, fails);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_codes)); CUDA_CHECK(cudaFree(d_sz));
    CUDA_CHECK(cudaFree(d_scores));
}

void run_pillar_attn_reuse_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0xB11Au);
    const int32_t num_pages = 128;
    const int32_t top_k = 16;
    const int32_t sink_pages = 2;
    const int32_t recent_pages = 4;
    const float ema_decay = 0.7f;
    const int32_t needles[3] = {23, 67, 105};

    std::vector<float> h_ema(num_pages, 0.0f);
    std::vector<float> h_verify(num_pages, 0.0f);
    std::vector<float> ref_ema(num_pages, 0.0f);

    float *d_verify = nullptr, *d_ema = nullptr;
    int32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_verify, (size_t)num_pages * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ema, (size_t)num_pages * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_ema, 0, (size_t)num_pages * sizeof(float)));

    // Simulate 5 verification steps accumulating EMA page scores
    for (int step = 0; step < 5; ++step) {
        for (int p = 0; p < num_pages; ++p) {
            h_verify[p] = rng.next_f32(0.0f, 0.25f);
        }
        h_verify[needles[0]] = 4.5f;
        h_verify[needles[1]] = 5.2f;
        h_verify[needles[2]] = 3.8f;
        for (int p = 0; p < num_pages; ++p) {
            ref_ema[p] = ema_decay * ref_ema[p] + (1.0f - ema_decay) * h_verify[p];
        }
        CUDA_CHECK(cudaMemcpy(d_verify, h_verify.data(), (size_t)num_pages * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK((es_status_t)es_pillar_accumulate_scores_f16(
            d_verify, d_ema, num_pages, ema_decay, nullptr));
    }

    ES_CHECK((es_status_t)es_pillar_select_topk_pages(
        d_ema, d_out, num_pages, top_k, sink_pages, recent_pages, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_ema.data(), d_ema, (size_t)num_pages * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_out(top_k, -1);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));

    float ema_max_err = 0.0f;
    for (int p = 0; p < num_pages; ++p) {
        ema_max_err = std::max(ema_max_err, std::fabs(h_ema[p] - ref_ema[p]));
    }

    auto has_page = [&](int32_t target) -> bool {
        for (int k = 0; k < top_k; ++k) {
            if (h_out[k] == target) return true;
        }
        return false;
    };

    bool sorted_ok = true;
    for (int k = 1; k < top_k; ++k) {
        if (h_out[k] <= h_out[k - 1] || h_out[k] < 0 || h_out[k] >= num_pages) sorted_ok = false;
    }
    bool sink_ok = has_page(0) && has_page(1);
    bool recent_ok = has_page(num_pages - 4) && has_page(num_pages - 3) &&
                     has_page(num_pages - 2) && has_page(num_pages - 1);
    bool needles_ok = has_page(needles[0]) && has_page(needles[1]) && has_page(needles[2]);

    CudaTimer timer;
    float us_pillar = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_pillar_accumulate_scores_f16(
            d_verify, d_ema, num_pages, ema_decay, nullptr));
        ES_CHECK((es_status_t)es_pillar_select_topk_pages(
            d_ema, d_out, num_pages, top_k, sink_pages, recent_pages, nullptr));
    }, args.warmup, args.iters);

    bool pass = (ema_max_err < 1e-5f) && sorted_ok && sink_ok && recent_ok && needles_ok;
    std::printf("  [PillarAttn 128p->top16] ema_err=%.2e sorted=%d sink=%d recent=%d needles=%d | us=%.1fus\n",
                ema_max_err, (int)sorted_ok, (int)sink_ok, (int)recent_ok, (int)needles_ok, us_pillar);
    report_case("pillar_attn_verify_score_reuse_128p", pass,
                ema_max_err, ema_max_err, us_pillar,
                (double)(num_pages * sizeof(float) * 2), 0.0, fails);

    CUDA_CHECK(cudaFree(d_verify));
    CUDA_CHECK(cudaFree(d_ema));
    CUDA_CHECK(cudaFree(d_out));
}


void run_kv_law33_poison_roofline_sabotage(int& fails) {
    const int32_t q_len = 256, kv_len = 256, nqh = 16, nkvh = 4, hd = 128;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t q_n = static_cast<size_t>(q_len) * nqh * hd;
    const size_t kv_n = static_cast<size_t>(kv_len) * nkvh * hd;
    Xorshift32 rng(0xFA233101u);
    std::vector<half> h_q(q_n), h_k(kv_n), h_v(kv_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v, rng, -0.5f, 0.5f);

    law33::GuardedBuf<half> g_q(q_n), g_k(kv_n), g_v(kv_n), g_o(q_n);
    g_q.upload(h_q);
    g_k.upload(h_k);
    g_v.upload(h_v);
    g_o.poison_and_verify(0x1);

    auto launch = [&]() {
        ES_CHECK(es_flash_attn_prefill_flat_f16(
            g_q.cptr(), g_k.cptr(), g_v.cptr(), g_o.ptr(),
            q_len, kv_len, nqh, nkvh, hd, sm_scale, 0, nullptr));
    };
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool guard_ok = g_q.verify_canaries("kv_fa2_q") && g_o.verify_canaries("kv_fa2_o");
    std::vector<half> h_clean = g_o.download();
    bool finite_ok = true;
    for (half v : h_clean) {
        if (!std::isfinite(f16_to_f32(v))) { finite_ok = false; break; }
    }

    // Sabotage / negative-control RED arm: invert V values and confirm output diverges.
    std::vector<half> h_v_sab(kv_n);
    for (size_t i = 0; i < kv_n; ++i) h_v_sab[i] = f32_to_f16(-f16_to_f32(h_v[i]));
    g_v.upload(h_v_sab);
    g_o.poison_and_verify(0x2);
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_sab = g_o.download();
    const bool sab_ok = (std::memcmp(h_clean.data(), h_sab.data(), q_n * sizeof(half)) != 0);
    g_v.upload(h_v);

    const double bytes_moved = static_cast<double>(2 * q_n + 2 * kv_n) * sizeof(half);
    const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, launch);
    law33::report_roofline("kv_fa2_law33_poison_sabotage_roofline",
                           guard_ok && finite_ok && sab_ok && rm.ms > 0.0 && rm.gbs > 0.0,
                           0.0, 0.0, rm, "FA2 prefill", fails);
    law33::run_canary_self_test(fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_kv_relaxkv_specache_pillar (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_relaxkv_rerope_test(args, fails);
    run_specache_2bit_proxy_test(args, fails);
    run_pillar_attn_reuse_test(args, fails);
    run_kv_law33_poison_roofline_sabotage(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
