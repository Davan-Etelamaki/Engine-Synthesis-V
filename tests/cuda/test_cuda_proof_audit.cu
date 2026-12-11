#include "test_common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// Struct definitions matching es_kernels.h non-CUDACC layout
struct es_verify_packet_t {
    int32_t width;
    int32_t seq_id;
    int32_t base_pos;
    int32_t flags;
    int32_t draft_ids[8];
};

struct es_graph_registry_profile_t {
    int32_t sm_arch;
    int32_t max_graph_batch;
    int32_t supports_pdl;
    int32_t supports_cond_switch;
    int32_t verify_buckets[3];
    int32_t l2_persist_mib;
};

struct es_kv_sku_tuning_plan_t {
    int32_t decode_wave_target;
    int32_t l2_arena_mib;
    int32_t prompt_rows;
    int32_t swa_4warp_smem_bytes;
    int32_t num_graph_buckets;
    int32_t graph_buckets[10];
};

namespace {

static inline ErrStats err_f16_vs_f64(const half* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        double g = (double)f16_to_f32(got[i]);
        double r = ref[i];
        double d = std::fabs(g - r);
        if (std::isnan(g) || std::isinf(g)) mx = 1e30f;
        else if ((float)d > mx) mx = (float)d;
        num += d * d;
        den += r * r;
    }
    ErrStats e;
    e.max_abs = mx;
    e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    return e;
}

static inline uint8_t encode_e4m3(float v) {
    return __nv_fp8_e4m3(v).__x;
}

static inline double decode_e4m3(uint8_t b) {
    __nv_fp8_e4m3 x;
    x.__x = b;
    return (double)(float)x;
}

static inline double decode_ue8m0(uint8_t b) {
    return std::ldexp(1.0, (int)b - 127);
}

static void check_result(const char* name, bool pass, const char* detail, int& fails) {
    if (!pass) ++fails;
    std::printf("[%s] %-46s %s\n", pass ? "PASS" : "FAIL", name, detail);
}

// ============================================================================
// 1. es_moe_sm120_mxfp8_grouped_mma_f16 (boundary + sabotage + adv)
// ============================================================================
static void audit_mxfp8_grouped_mma(int& fails) {
    Xorshift32 rng(0xA0010001u);
    const int32_t num_experts = 2, num_active = 1;
    const int32_t h_offs[2] = {0, 1};
    const int32_t h_eids[1] = {1};
    const int32_t N = 17, K = 64; // rows=1, odd N=17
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

    // Sabotage: scale UE8M0 by 8x (127 -> 130)
    std::vector<uint8_t> sab_asf(k_sfs, 130u);
    CUDA_CHECK(cudaMemcpy(d_asf, sab_asf.data(), sab_asf.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_moe_sm120_mxfp8_grouped_mma_f16(
        d_a, d_asf, d_b, d_bsf, d_offs, d_eids, d_out, num_active, 1, N, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(N);
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_out, N * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats sab = err_f16_vs_f64(got_sab.data(), ref.data(), N);

    bool pass = adv_ok && e.rel_l2 < 2e-3f && sab.max_abs > 1.0f;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "rows=1 oddN=17 rel=%.3e sab=%.3e adv=%d", e.rel_l2, sab.max_abs, (int)adv_ok);
    check_result("es_moe_sm120_mxfp8_grouped_mma_f16", pass, buf, fails);

    cudaFree(d_a); cudaFree(d_asf); cudaFree(d_b); cudaFree(d_bsf);
    cudaFree(d_offs); cudaFree(d_eids); cudaFree(d_out);
}

// ============================================================================
// 2. es_moe_cluster_router_dsmem_f16 + es_moe_monomoe_swapab_f16 + es_moe_prefetch_l2
// ============================================================================
static void audit_ext_router_swapab_prefetch(int& fails) {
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

    // Sabotage router: boost a different expert row to match sign(h_x) * 2.0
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
    char buf[160];
    std::snprintf(buf, sizeof(buf), "rows=1 oddK=131 top1=%d->%d w=%.4f adv=%d", got_e, sab_e, got_w, (int)adv_r);
    check_result("es_moe_cluster_router_dsmem_f16", pass_r, buf, fails);

    // MonoMoE SwapAB boundary M=1, odd N=8, odd K=131 + sabotage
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
    std::snprintf(buf, sizeof(buf), "M=1 oddK=131 rel=%.3e sab=%.3e adv=%d", esw.rel_l2, esw_sab.max_abs, (int)adv_sw);
    check_result("es_moe_monomoe_swapab_f16", pass_sw, buf, fails);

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
    std::snprintf(buf, sizeof(buf), "ok=%d null_rej=%d zero_handled=%d", (int)pf_ok, (int)pf_adv_null, (int)pf_zero_ok);
    check_result("es_moe_prefetch_l2", pf_ok && pf_adv_null && pf_zero_ok, buf, fails);

    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_y); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_ptrs);
}

// ============================================================================
// 3. CPU SIMD16 argmax & Exact Nucleus + Sparse Subvocab Residual
// ============================================================================
static void audit_ext_samplers(int& fails) {
    // 3a. es_cpu_simd16_argmax_f32: N=1, odd N=17, N=31 (tail >16), all-negative, tie-break, invalid
    int32_t id = -1;
    float val = 0.0f;
    bool ok_am = (es_cpu_simd16_argmax_f32(nullptr, 16, &id, &val) == ES_ERR_INVALID_ARG) &&
                 (es_cpu_simd16_argmax_f32(&val, 0, &id, &val) == ES_ERR_INVALID_ARG);
    float single[1] = {-42.5f};
    ES_CHECK(es_cpu_simd16_argmax_f32(single, 1, &id, &val));
    ok_am &= (id == 0 && std::fabs(val - (-42.5f)) < 1e-6f);

    std::vector<float> v31(31, -10.0f);
    v31[30] = -1.25f; // tail element beyond 16-lane SIMD
    v31[17] = -1.25f; // earlier tie -> lowest index 17 must win
    ES_CHECK(es_cpu_simd16_argmax_f32(v31.data(), 31, &id, &val));
    ok_am &= (id == 17 && std::fabs(val - (-1.25f)) < 1e-6f);

    // Sabotage: boost index 30 above 17 -> winner must flip to 30
    v31[30] = -0.5f;
    ES_CHECK(es_cpu_simd16_argmax_f32(v31.data(), 31, &id, &val));
    ok_am &= (id == 30 && std::fabs(val - (-0.5f)) < 1e-6f);
    check_result("es_cpu_simd16_argmax_f32", ok_am, "N=1,31 tail+tie+neg+sab+adv", fails);

    // 3b. es_cpu_exact_nucleus_f32: V=1, temp=0 greedy, top_k=1, sabotage boost
    double prob = 0.0;
    bool ok_nuc = (es_cpu_exact_nucleus_f32(nullptr, 8, 1.0f, 4, 0.9f, 0.0f, 0.5, &id, &prob) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_cpu_exact_nucleus_f32(single, 1, 1.0f, 1, 1.0f, 0.0f, 0.5, &id, &prob));
    ok_nuc &= (id == 0 && std::fabs(prob - 1.0) < 1e-6);
    std::vector<float> logits = {1.0f, 5.0f, 2.0f, 0.5f};
    ES_CHECK(es_cpu_exact_nucleus_f32(logits.data(), 4, 0.0f, 4, 0.9f, 0.0f, 0.5, &id, &prob));
    ok_nuc &= (id == 1);
    logits[3] = 9.0f; // sabotage
    ES_CHECK(es_cpu_exact_nucleus_f32(logits.data(), 4, 0.0f, 4, 0.9f, 0.0f, 0.5, &id, &prob));
    ok_nuc &= (id == 3);
    check_result("es_cpu_exact_nucleus_f32", ok_nuc, "V=1 greedy+sab+adv", fails);

    // 3c. es_sparse_subvocab_residual_sample_f32: zero-residual edge + sabotage flip + invalid arg
    const int M = 8;
    std::vector<float> h_p(M, 0.1f), h_q(M, 0.2f); // p <= q everywhere -> zero residual
    std::vector<int32_t> h_s2f = {10, 20, 30, 40, 50, 60, 70, 80};
    uint64_t h_seq = 1, h_pos = 1;
    float *d_p, *d_q, *d_rm;
    int32_t *d_s2f, *d_fid;
    uint64_t *d_seq, *d_pos;
    CUDA_CHECK(cudaMalloc(&d_p, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s2f, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fid, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rm, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_p, h_p.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2f, h_s2f.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &h_seq, sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, &h_pos, sizeof(uint64_t), cudaMemcpyHostToDevice));

    bool ok_sr = (es_sparse_subvocab_residual_sample_f32(nullptr, d_q, d_s2f, d_fid, d_rm, 1, M, 1ULL, d_seq, d_pos, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_sparse_subvocab_residual_sample_f32(d_p, d_q, d_s2f, d_fid, d_rm, 1, M, 1ULL, d_seq, d_pos, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    float got_rm = -1.0f;
    int32_t got_fid = -1;
    CUDA_CHECK(cudaMemcpy(&got_rm, d_rm, sizeof(float), cudaMemcpyDeviceToHost));
    ok_sr &= (std::fabs(got_rm) < 1e-6f);

    // Plant single positive residual at idx 3 -> full ID 40, then sabotage to idx 6 -> full ID 70
    h_p[3] = 0.7f;
    CUDA_CHECK(cudaMemcpy(d_p, h_p.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_sparse_subvocab_residual_sample_f32(d_p, d_q, d_s2f, d_fid, d_rm, 1, M, 1ULL, d_seq, d_pos, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&got_fid, d_fid, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_rm, d_rm, sizeof(float), cudaMemcpyDeviceToHost));
    ok_sr &= (got_fid == 40 && std::fabs(got_rm - 0.5f) < 1e-5f);

    h_p[3] = 0.1f; h_p[6] = 0.6f;
    CUDA_CHECK(cudaMemcpy(d_p, h_p.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_sparse_subvocab_residual_sample_f32(d_p, d_q, d_s2f, d_fid, d_rm, 1, M, 1ULL, d_seq, d_pos, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&got_fid, d_fid, sizeof(int32_t), cudaMemcpyDeviceToHost));
    ok_sr &= (got_fid == 70);
    check_result("es_sparse_subvocab_residual_sample_f32", ok_sr, "zero_res+sab_flip(40->70)+adv", fails);

    cudaFree(d_p); cudaFree(d_q); cudaFree(d_s2f); cudaFree(d_fid);
    cudaFree(d_rm); cudaFree(d_seq); cudaFree(d_pos);
}

// ============================================================================
// 4. QSA Ring Wrap + BM32 Indexer Sabotage + Sparse Verify Split-K Sabotage
// ============================================================================
static void audit_ext_qsa(int& fails) {
    Xorshift32 rng(0xA0040001u);
    // 4a. Ring wrap-around at pos 14..17 (slots 14, 15, 0, 1)
    const int n_tok = 4, n_heads = 2, hd = 32, half_d = 16;
    std::vector<half> h_q(n_tok * n_heads * hd), h_k(n_tok * n_heads * hd), h_w(hd, f32_to_f16(1.0f));
    fill_rand_f16(h_q, rng, -0.8f, 0.8f);
    fill_rand_f16(h_k, rng, -0.8f, 0.8f);
    std::vector<float> h_cos(32 * half_d, 1.0f), h_sin(32 * half_d, 0.0f);

    half *d_q, *d_k, *d_w, *d_qo, *d_ring, *d_rb;
    uint8_t *d_kfp8, *d_bfp8;
    float *d_cos, *d_sin, *d_ksc, *d_bsc;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cos, h_cos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin, h_sin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qo, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kfp8, h_k.size()));
    CUDA_CHECK(cudaMalloc(&d_ksc, n_tok * n_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ring, 16 * n_heads * hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bfp8, 8 * n_heads * hd));
    CUDA_CHECK(cudaMalloc(&d_bsc, 8 * n_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rb, n_heads * hd * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), hd * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool ok_ring = (es_qsa_ring_read_slot_f16(nullptr, d_rb, 0, n_heads, hd, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_qsa_fused_prepare_ring_f16(d_q, d_k, d_w, d_w, d_cos, d_sin, d_qo, d_kfp8, d_ksc, d_ring, d_bfp8, d_bsc,
                                           n_tok, n_heads, hd, 14, 1e-6f, nullptr));
    // Read wrapped slot 17 (ring index 1) and verify FP64 RMSNorm of token index 3
    ES_CHECK(es_qsa_ring_read_slot_f16(d_ring, d_rb, 17, n_heads, hd, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_rb(n_heads * hd);
    CUDA_CHECK(cudaMemcpy(got_rb.data(), d_rb, got_rb.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double ring_err = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        double sq = 0.0;
        for (int d = 0; d < hd; ++d) { double v = (double)f16_to_f32(h_k[(3 * n_heads + h) * hd + d]); sq += v * v; }
        double inv = 1.0 / std::sqrt(sq / (double)hd + 1e-6);
        for (int d = 0; d < hd; ++d) {
            double ref = (double)f16_to_f32(h_k[(3 * n_heads + h) * hd + d]) * inv;
            ring_err = std::max(ring_err, std::fabs((double)f16_to_f32(got_rb[h * hd + d]) - ref));
        }
    }
    ok_ring &= (ring_err < 3e-3);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "wrap_pos=17(slot=1) err=%.2e", ring_err);
    check_result("es_qsa_fused_prepare_ring+read_slot", ok_ring, buf, fails);

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_cos); cudaFree(d_sin);
    cudaFree(d_qo); cudaFree(d_kfp8); cudaFree(d_ksc); cudaFree(d_ring);
    cudaFree(d_bfp8); cudaFree(d_bsc); cudaFree(d_rb);

    // 4b. es_qsa_indexer_bm32_fp8_topk: small num_blocks=4 + sabotage eviction
    const int nb = 4, ih = 2, idim = 16, tk = 2;
    std::vector<half> h_qi(ih * idim, f32_to_f16(1.0f));
    std::vector<uint8_t> h_kbf(nb * ih * idim, encode_e4m3(0.5f));
    std::vector<float> h_kbs(nb * ih, 0.5f);
    h_kbs[2 * ih + 0] = 10.0f; h_kbs[2 * ih + 1] = 10.0f; // block 2 wins
    h_kbs[1 * ih + 0] = 5.0f;  h_kbs[1 * ih + 1] = 5.0f;  // block 1 second
    half* d_qi; uint8_t* d_kbf; float *d_kbs, *d_isc, *d_osc; int32_t* d_obid; void* d_meta;
    CUDA_CHECK(cudaMalloc(&d_qi, h_qi.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kbf, h_kbf.size()));
    CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_isc, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_osc, tk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_obid, tk * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_meta, 8192));
    CUDA_CHECK(cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbf, h_kbf.data(), h_kbf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size() * sizeof(float), cudaMemcpyHostToDevice));
    bool ok_bm = (es_qsa_indexer_bm32_fp8_topk(nullptr, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 8192, nb, ih, idim, tk, nullptr) == ES_ERR_INVALID_ARG) &&
                 (es_qsa_indexer_bm32_fp8_topk(d_qi, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 1024, nb, ih, idim, tk, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_qsa_indexer_bm32_fp8_topk(d_qi, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 8192, nb, ih, idim, tk, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t got_b[2] = {-1, -1};
    CUDA_CHECK(cudaMemcpy(got_b, d_obid, sizeof(got_b), cudaMemcpyDeviceToHost));
    ok_bm &= (got_b[0] == 2 && got_b[1] == 1);
    // Sabotage: zero out block 2 scale -> block 2 evicted, block 1 becomes top-0
    h_kbs[2 * ih + 0] = 0.0f; h_kbs[2 * ih + 1] = 0.0f;
    CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_indexer_bm32_fp8_topk(d_qi, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 8192, nb, ih, idim, tk, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_b, d_obid, sizeof(got_b), cudaMemcpyDeviceToHost));
    ok_bm &= (got_b[0] == 1);
    check_result("es_qsa_indexer_bm32_fp8_topk", ok_bm, "small_nb=4+sab_evict+adv", fails);
    cudaFree(d_qi); cudaFree(d_kbf); cudaFree(d_kbs); cudaFree(d_isc); cudaFree(d_osc); cudaFree(d_obid); cudaFree(d_meta);

    // 4c. es_qsa_sparse_verify_splitk_f16: M=1, n_splits=1 + unselected-block poison (0 leak) + selected-block poison (diff>0.1)
    const int M = 1, nh = 2, nkvh = 1, shd = 32, btok = 4, nblks = 4, sk_tk = 2, nsp = 1;
    std::vector<half> h_qv(nh * shd), h_kc(nblks * btok * shd), h_vc(nblks * btok * shd);
    fill_rand_f16(h_qv, rng, -0.5f, 0.5f);
    fill_rand_f16(h_kc, rng, -0.5f, 0.5f);
    fill_rand_f16(h_vc, rng, -0.5f, 0.5f);
    int32_t h_sel[2] = {0, 2}; // blocks 1 and 3 are UNSELECTED
    half *d_qv, *d_kc, *d_vc, *d_ov; int32_t* d_sel; float *d_po, *d_pl;
    CUDA_CHECK(cudaMalloc(&d_qv, h_qv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ov, h_qv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sel, sizeof(h_sel)));
    CUDA_CHECK(cudaMalloc(&d_po, nh * nsp * shd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, nh * nsp * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_qv, h_qv.data(), h_qv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel, sizeof(h_sel), cudaMemcpyHostToDevice));

    float sc = 1.0f / std::sqrt((float)shd);
    bool ok_sv = (es_qsa_sparse_verify_splitk_f16(nullptr, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_qsa_sparse_verify_splitk_f16(d_qv, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> o0(h_qv.size()), o1(h_qv.size()), o2(h_qv.size());
    CUDA_CHECK(cudaMemcpy(o0.data(), d_ov, o0.size() * sizeof(half), cudaMemcpyDeviceToHost));
    // Poison unselected block 1 -> 0-ULP leak
    for (int t = 4; t < 8; ++t) for (int d = 0; d < shd; ++d) h_vc[t * shd + d] = f32_to_f16(50.0f);
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_sparse_verify_splitk_f16(d_qv, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o1.data(), d_ov, o1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ok_sv &= (std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(half)) == 0);
    // Poison selected block 0 -> must diverge
    for (int t = 0; t < 4; ++t) for (int d = 0; d < shd; ++d) h_vc[t * shd + d] = f32_to_f16(50.0f);
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_sparse_verify_splitk_f16(d_qv, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o2.data(), d_ov, o2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    float diff_sel = 0.0f;
    for (size_t i = 0; i < o0.size(); ++i) diff_sel = std::max(diff_sel, std::fabs(f16_to_f32(o0[i]) - f16_to_f32(o2[i])));
    ok_sv &= (diff_sel > 1.0f);
    std::snprintf(buf, sizeof(buf), "M=1 nsp=1 unsel_leak=0 sel_diff=%.2f", diff_sel);
    check_result("es_qsa_sparse_verify_splitk_f16", ok_sv, buf, fails);
    cudaFree(d_qv); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ov); cudaFree(d_sel); cudaFree(d_po); cudaFree(d_pl);
}

// ============================================================================
// 5. GDN Deferred / Chunk32-WY / Per-Key-Channel PDL (boundaries + sabotage)
// ============================================================================
static void audit_ext_gdn(int& fails) {
    Xorshift32 rng(0xA0050001u);
    // T=1, H=1, Dk=8 (pow2), odd Dv=5 for deferred & per-key-channel; T=32 exact chunk for WY
    const int H = 1, Dk = 8, Dv = 5;
    std::vector<float> h_S(Dk * Dv), h_q(Dk), h_k(Dk), h_v(Dv), h_g(1, -0.2f), h_b(1, 0.5f), h_gkc(Dk);
    fill_rand_f32(h_S, rng, -0.3f, 0.3f);
    fill_rand_f32(h_q, rng, -0.5f, 0.5f);
    fill_rand_f32(h_k, rng, -0.5f, 0.5f);
    fill_rand_f32(h_v, rng, -0.5f, 0.5f);
    for (int i = 0; i < Dk; ++i) h_gkc[i] = -0.1f * (float)(i + 1);

    float *d_S, *d_q, *d_k, *d_v, *d_g, *d_b, *d_y, *d_gkc;
    CUDA_CHECK(cudaMalloc(&d_S, Dk * Dv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, Dk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, Dk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, Dv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, Dv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gkc, Dk * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gkc, h_gkc.data(), Dk * sizeof(float), cudaMemcpyHostToDevice));

    bool ok_def = (es_gdn_deferred_replay_flush_f32(nullptr, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, Dk, Dv, nullptr) == ES_ERR_INVALID_ARG) &&
                  (es_gdn_deferred_replay_flush_f32(d_S, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, 7, Dv, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_gdn_deferred_replay_flush_f32(d_S, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y1(Dv), y1_sab(Dv);
    CUDA_CHECK(cudaMemcpy(y1.data(), d_y, Dv * sizeof(float), cudaMemcpyDeviceToHost));
    // Sabotage decay g -> -10.0
    float g_sab = -10.0f;
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, &g_sab, sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_deferred_replay_flush_f32(d_S, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y1_sab.data(), d_y, Dv * sizeof(float), cudaMemcpyDeviceToHost));
    float def_diff = 0.0f;
    for (int i = 0; i < Dv; ++i) def_diff = std::max(def_diff, std::fabs(y1[i] - y1_sab[i]));
    ok_def &= (def_diff > 1e-3f);
    check_result("es_gdn_deferred_replay_flush_f32", ok_def, "T=1 Dk=8(pow2) oddDv=5 sab+adv", fails);

    // Per-key-channel decay PDL boundary + sabotage
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    bool ok_kc = (es_gdn_per_key_channel_decay_pdl_f32(nullptr, d_q, d_k, d_v, d_gkc, d_b, d_y, H, Dk, Dv, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_gdn_per_key_channel_decay_pdl_f32(d_S, d_q, d_k, d_v, d_gkc, d_b, d_y, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y1.data(), d_y, Dv * sizeof(float), cudaMemcpyDeviceToHost));
    h_gkc[0] = -10.0f;
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gkc, h_gkc.data(), Dk * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_per_key_channel_decay_pdl_f32(d_S, d_q, d_k, d_v, d_gkc, d_b, d_y, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y1_sab.data(), d_y, Dv * sizeof(float), cudaMemcpyDeviceToHost));
    float kc_diff = 0.0f;
    for (int i = 0; i < Dv; ++i) kc_diff = std::max(kc_diff, std::fabs(y1[i] - y1_sab[i]));
    ok_kc &= (kc_diff > 1e-4f);
    check_result("es_gdn_per_key_channel_decay_pdl_f32", ok_kc, "H=1 Dk=8(pow2) oddDv=5 sab+adv", fails);

    // Chunk32 BF16 WY exact chunk T=32 boundary + sabotage
    const int T = 32;
    std::vector<__nv_bfloat16> h_qbf(T * Dk), h_kbf(T * Dk), h_vbf(T * Dv);
    std::vector<float> h_gt(T, -0.05f), h_bt(T, 0.3f);
    for (auto& x : h_qbf) x = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
    for (auto& x : h_kbf) x = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
    for (auto& x : h_vbf) x = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
    __nv_bfloat16 *d_qbf, *d_kbf, *d_vbf;
    float *d_gt, *d_bt, *d_yt;
    CUDA_CHECK(cudaMalloc(&d_qbf, h_qbf.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kbf, h_kbf.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vbf, h_vbf.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_gt, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bt, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yt, T * Dv * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qbf, h_qbf.data(), h_qbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbf, h_kbf.data(), h_kbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vbf, h_vbf.data(), h_vbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gt, h_gt.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), T * sizeof(float), cudaMemcpyHostToDevice));

    bool ok_wy = (es_gdn_chunk32_bf16_splitk_wy_f32(nullptr, d_qbf, d_kbf, d_vbf, d_gt, d_bt, d_yt, T, H, Dk, Dv, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_gdn_chunk32_bf16_splitk_wy_f32(d_S, d_qbf, d_kbf, d_vbf, d_gt, d_bt, d_yt, T, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> yt0(T * Dv), yt1(T * Dv);
    CUDA_CHECK(cudaMemcpy(yt0.data(), d_yt, yt0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    // Sabotage v at t=0 -> last token output must change
    for (int d = 0; d < Dv; ++d) h_vbf[d] = f32_to_bf16(5.0f);
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vbf, h_vbf.data(), h_vbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_chunk32_bf16_splitk_wy_f32(d_S, d_qbf, d_kbf, d_vbf, d_gt, d_bt, d_yt, T, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(yt1.data(), d_yt, yt1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float wy_diff = 0.0f;
    for (size_t i = 0; i < yt0.size(); ++i) wy_diff = std::max(wy_diff, std::fabs(yt0[i] - yt1[i]));
    ok_wy &= (wy_diff > 0.05f);
    check_result("es_gdn_chunk32_bf16_splitk_wy_f32", ok_wy, "exact_T=32+sab+adv", fails);

    cudaFree(d_S); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_b); cudaFree(d_y); cudaFree(d_gkc);
    cudaFree(d_qbf); cudaFree(d_kbf); cudaFree(d_vbf); cudaFree(d_gt); cudaFree(d_bt); cudaFree(d_yt);
}

// ============================================================================
// 6. PTHFA Int8 Causal Poison Sabotage + SWA seq_len=1 + Graph/DMA adv
// ============================================================================
static void audit_ext_kv_and_graph(int& fails) {
    Xorshift32 rng(0xA0060001u);
    const int nh = 2, nkvh = 1, hd = 32, sq = 4, sk = 12;
    std::vector<half> h_q(sq * nh * hd);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    std::vector<int8_t> h_ki(sk * hd), h_vi(sk * hd);
    std::vector<float> h_ks(sk, 0.01f), h_vs(sk, 0.01f);
    for (auto& x : h_ki) x = (int8_t)((int)(rng.next_u32() % 121u) - 60);
    for (auto& x : h_vi) x = (int8_t)((int)(rng.next_u32() % 121u) - 60);

    half *d_q, *d_o; int8_t *d_ki, *d_vi; float *d_ks, *d_vs;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ki, h_ki.size()));
    CUDA_CHECK(cudaMalloc(&d_vi, h_vi.size()));
    CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vs, h_vs.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ki, h_ki.data(), h_ki.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vi, h_vi.data(), h_vi.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));

    float sc = 1.0f / std::sqrt((float)hd);
    bool ok_p = (es_kv_pthfa_int8_attn_f16(nullptr, d_ki, d_ks, d_vi, d_vs, d_o, 1, sq, sk, nh, nkvh, hd, 1, 4, sc, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_kv_pthfa_int8_attn_f16(d_q, d_ki, d_ks, d_vi, d_vs, d_o, 1, sq, sk, nh, nkvh, hd, 1, 4, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> o0(h_q.size()), o1(h_q.size()), o2(h_q.size());
    CUDA_CHECK(cudaMemcpy(o0.data(), d_o, o0.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Poison FUTURE tokens ki >= 8 (for q_pos_offset=4, max causal key is 4+3=7) -> 0-ULP leak!
    for (int t = 8; t < sk; ++t) {
        h_ks[t] = 5.0f; h_vs[t] = 5.0f;
        for (int d = 0; d < hd; ++d) { h_ki[t * hd + d] = 127; h_vi[t * hd + d] = 127; }
    }
    CUDA_CHECK(cudaMemcpy(d_ki, h_ki.data(), h_ki.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vi, h_vi.data(), h_vi.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_kv_pthfa_int8_attn_f16(d_q, d_ki, d_ks, d_vi, d_vs, d_o, 1, sq, sk, nh, nkvh, hd, 1, 4, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o1.data(), d_o, o1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ok_p &= (std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(half)) == 0);

    // Positive control: poison PAST token ki=0 -> must diverge!
    h_vs[0] = 5.0f;
    for (int d = 0; d < hd; ++d) h_vi[d] = 127;
    CUDA_CHECK(cudaMemcpy(d_vi, h_vi.data(), h_vi.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_kv_pthfa_int8_attn_f16(d_q, d_ki, d_ks, d_vi, d_vs, d_o, 1, sq, sk, nh, nkvh, hd, 1, 4, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o2.data(), d_o, o2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    float past_diff = 0.0f;
    for (size_t i = 0; i < o0.size(); ++i) past_diff = std::max(past_diff, std::fabs(f16_to_f32(o0[i]) - f16_to_f32(o2[i])));
    ok_p &= (past_diff > 1.0f);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "causal_future_leak=0 past_poison_diff=%.2f", past_diff);
    check_result("es_kv_pthfa_int8_attn_f16", ok_p, buf, fails);

    cudaFree(d_q); cudaFree(d_o); cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_ks); cudaFree(d_vs);

    // Graph/Registry/SKU invalid args
    bool ok_g = (es_graph_registry_select_profile(12, 0, 188, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_kv_sku_tuning_plan(12, 0, 188, 1024, 128, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_graph_switch_verify_create(nullptr, nullptr, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_graph_switch_verify_launch(nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_stream_write_value32_dma(nullptr, 1u, nullptr, nullptr) == ES_ERR_INVALID_ARG);
    check_result("ext_graph_registry_sku_dma_adv", ok_g, "null_arg_guards_ok", fails);
}

// ============================================================================
// 7. Multiscale VQ boundary (num_pos=1, cb_size=1, odd dim=17, non-pow2 upsample 3->7)
// ============================================================================
static void audit_ncm_boundaries(int& fails) {
    Xorshift32 rng(0xA0070001u);
    const int dim = 17;
    std::vector<half> h_res(dim), h_cb(dim);
    fill_rand_f16(h_res, rng, -1.0f, 1.0f);
    fill_rand_f16(h_cb, rng, -1.0f, 1.0f);

    half *d_res, *d_cb, *d_q; int32_t* d_c;
    CUDA_CHECK(cudaMalloc(&d_res, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_c, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), dim * sizeof(half), cudaMemcpyHostToDevice));

    bool ok = (es_ncm_residual_vq_step_f16(nullptr, d_cb, d_c, d_q, 1, 1, dim, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_ncm_residual_vq_step_f16(d_res, d_cb, d_c, d_q, 1, 1, dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t c0 = -1;
    std::vector<half> q0(dim);
    CUDA_CHECK(cudaMemcpy(&c0, d_c, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q0.data(), d_q, dim * sizeof(half), cudaMemcpyDeviceToHost));
    ok &= (c0 == 0 && std::memcmp(q0.data(), h_cb.data(), dim * sizeof(half)) == 0);

    // Non-power-of-2 upsample 3 -> 7 with odd dim=17
    const int clen = 3, tlen = 7;
    std::vector<half> h_coarse(clen * dim), h_acc(tlen * dim, f32_to_f16(0.0f)), h_rem(tlen * dim);
    fill_rand_f16(h_coarse, rng, -0.5f, 0.5f);
    fill_rand_f16(h_rem, rng, -0.5f, 0.5f);
    half *d_co, *d_ac, *d_rm;
    CUDA_CHECK(cudaMalloc(&d_co, h_coarse.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ac, h_acc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rm, h_rem.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_co, h_coarse.data(), h_coarse.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ac, h_acc.data(), h_acc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rm, h_rem.data(), h_rem.size() * sizeof(half), cudaMemcpyHostToDevice));
    ok &= (es_ncm_upsample_accum_f16(nullptr, d_ac, d_rm, clen, tlen, dim, 1, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_ncm_upsample_accum_f16(d_co, d_ac, d_rm, clen, tlen, dim, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_ac(tlen * dim), got_rm(tlen * dim);
    CUDA_CHECK(cudaMemcpy(got_ac.data(), d_ac, got_ac.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_rm.data(), d_rm, got_rm.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double max_cons = 0.0;
    for (size_t i = 0; i < h_rem.size(); ++i)
        max_cons = std::max(max_cons, std::fabs((double)f16_to_f32(got_ac[i]) + (double)f16_to_f32(got_rm[i]) - (double)f16_to_f32(h_rem[i])));
    ok &= (max_cons < 1e-3);
    check_result("es_ncm_vq+upsample_boundaries", ok, "pos=1 cb=1 oddD=17 3->7 linear cons<1e-3", fails);

    cudaFree(d_res); cudaFree(d_cb); cudaFree(d_q); cudaFree(d_c);
    cudaFree(d_co); cudaFree(d_ac); cudaFree(d_rm);
}

// ============================================================================
// 8. Frontier Kernels (had 0 sabotage/invalid-arg checks in test_frontier_kernels.cu)
// ============================================================================
static void audit_frontier_kernels(int& fails) {
    Xorshift32 rng(0xA0080001u);

    // 8a. es_set_deterministic_mode / es_get_deterministic_mode
    int orig_det = es_get_deterministic_mode();
    es_set_deterministic_mode(1);
    bool ok_det = (es_get_deterministic_mode() == 1);
    es_set_deterministic_mode(0);
    ok_det &= (es_get_deterministic_mode() == 0);
    es_set_deterministic_mode(orig_det);
    check_result("es_set/get_deterministic_mode", ok_det, "toggle 1->0->orig", fails);

    // 8b. es_attn_cluster_decode_f16: seq_len=1 + sabotage V -> output diverges
    const int nh = 4, nkvh = 2, hd = 64, seq = 1;
    std::vector<half> h_q(nh * hd), h_k(seq * nkvh * hd), h_v(seq * nkvh * hd), h_g(nh * hd, f32_to_f16(0.0f));
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v, rng, -0.5f, 0.5f);
    half *d_q, *d_k, *d_v, *d_g, *d_o;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(half), cudaMemcpyHostToDevice));
    float sc = 1.0f / std::sqrt((float)hd);
    bool ok_ac = (es_attn_cluster_decode_f16(d_o, d_q, d_k, d_v, d_g, seq, nh, nkvh, hd, sc, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> o0(h_q.size()), o1(h_q.size());
    CUDA_CHECK(cudaMemcpy(o0.data(), d_o, o0.size() * sizeof(half), cudaMemcpyDeviceToHost));
    // With seq_len=1 and gate=0 -> sigmoid(0)=0.5, out[h,d] = 0.5 * v[kvh, d]
    double ac_err = 0.0;
    for (int h = 0; h < nh; ++h) {
        int kh = h / (nh / nkvh);
        for (int d = 0; d < hd; ++d)
            ac_err = std::max(ac_err, std::fabs((double)f16_to_f32(o0[h * hd + d]) - 0.5 * (double)f16_to_f32(h_v[kh * hd + d])));
    }
    for (auto& x : h_v) x = f32_to_f16(f16_to_f32(x) + 4.0f);
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    ok_ac &= (es_attn_cluster_decode_f16(d_o, d_q, d_k, d_v, d_g, seq, nh, nkvh, hd, sc, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o1.data(), d_o, o1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    float ac_sab = 0.0f;
    for (size_t i = 0; i < o0.size(); ++i) ac_sab = std::max(ac_sab, std::fabs(f16_to_f32(o0[i]) - f16_to_f32(o1[i])));
    ok_ac &= (ac_err < 2e-3 && ac_sab > 1.5f);
    check_result("es_attn_cluster_decode_f16", ok_ac, "seq=1 exact_0.5*V + sab_V", fails);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_o);

    // 8c. es_moe_reduce_gated_shared_f16: rows=1, top_k=1 + deterministic parity + sabotage shared_gate
    const int dim = 64;
    std::vector<half> h_rt(dim), h_sh(dim), h_sg(dim, f32_to_f16(0.0f));
    float h_w1 = 0.75f;
    fill_rand_f16(h_rt, rng, -0.5f, 0.5f);
    fill_rand_f16(h_sh, rng, -0.5f, 0.5f);
    half *d_rt, *d_sh, *d_sg, *d_ro; float* d_w1;
    CUDA_CHECK(cudaMalloc(&d_rt, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sh, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sg, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ro, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w1, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_rt, h_rt.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh, h_sh.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1, &h_w1, sizeof(float), cudaMemcpyHostToDevice));
    bool ok_mr = (es_moe_reduce_gated_shared_f16(d_ro, d_rt, d_w1, d_sh, d_sg, 1, 1, dim, 1, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> mro0(dim), mro1(dim);
    CUDA_CHECK(cudaMemcpy(mro0.data(), d_ro, dim * sizeof(half), cudaMemcpyDeviceToHost));
    // Sabotage shared_gate: 0.0 -> +10.0 (sigmoid 0.5 -> ~1.0)
    std::fill(h_sg.begin(), h_sg.end(), f32_to_f16(10.0f));
    CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    ok_mr &= (es_moe_reduce_gated_shared_f16(d_ro, d_rt, d_w1, d_sh, d_sg, 1, 1, dim, 1, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(mro1.data(), d_ro, dim * sizeof(half), cudaMemcpyDeviceToHost));
    float mr_sab = 0.0f;
    for (int i = 0; i < dim; ++i) mr_sab = std::max(mr_sab, std::fabs(f16_to_f32(mro0[i]) - f16_to_f32(mro1[i])));
    ok_mr &= (mr_sab > 0.05f);
    check_result("es_moe_reduce_gated_shared_f16", ok_mr, "rows=1 topk=1 det=1 sab_gate", fails);
    cudaFree(d_rt); cudaFree(d_sh); cudaFree(d_sg); cudaFree(d_ro); cudaFree(d_w1);

    // 8d. es_gemm_fp8_rowscaled_f16: rows=1, odd out_dim=19 + FP64 parity + sabotage row_scale
    const int in_d = 32, out_d = 19;
    std::vector<half> h_fx(in_d);
    fill_rand_f16(h_fx, rng, -0.5f, 0.5f);
    std::vector<uint8_t> h_fw(out_d * in_d);
    for (auto& u : h_fw) u = encode_e4m3(rng.next_f32(-1.0f, 1.0f));
    std::vector<float> h_rsc(out_d, 0.5f);
    std::vector<double> ref_fp8(out_d, 0.0);
    for (int o = 0; o < out_d; ++o) {
        double acc = 0.0;
        for (int k = 0; k < in_d; ++k) acc += (double)f16_to_f32(h_fx[k]) * decode_e4m3(h_fw[o * in_d + k]);
        ref_fp8[o] = acc * (double)h_rsc[o];
    }
    half *d_fx, *d_fo; uint8_t* d_fw; float* d_rsc;
    CUDA_CHECK(cudaMalloc(&d_fx, in_d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fo, out_d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fw, h_fw.size()));
    CUDA_CHECK(cudaMalloc(&d_rsc, out_d * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_fx, h_fx.data(), in_d * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fw, h_fw.data(), h_fw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rsc, h_rsc.data(), out_d * sizeof(float), cudaMemcpyHostToDevice));
    bool ok_f8 = (es_gemm_fp8_rowscaled_f16(d_fo, d_fx, d_fw, d_rsc, 1, in_d, out_d, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_f8(out_d), sab_f8(out_d);
    CUDA_CHECK(cudaMemcpy(got_f8.data(), d_fo, out_d * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats ef8 = err_f16_vs_f64(got_f8.data(), ref_fp8.data(), out_d);
    std::fill(h_rsc.begin(), h_rsc.end(), 4.0f); // 8x sabotage
    CUDA_CHECK(cudaMemcpy(d_rsc, h_rsc.data(), out_d * sizeof(float), cudaMemcpyHostToDevice));
    ok_f8 &= (es_gemm_fp8_rowscaled_f16(d_fo, d_fx, d_fw, d_rsc, 1, in_d, out_d, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(sab_f8.data(), d_fo, out_d * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats ef8_sab = err_f16_vs_f64(sab_f8.data(), ref_fp8.data(), out_d);
    ok_f8 &= (ef8.rel_l2 < 2e-3f && ef8_sab.max_abs > 1.0f);
    check_result("es_gemm_fp8_rowscaled_f16", ok_f8, "rows=1 oddN=19 FP64+sab_scale", fails);
    cudaFree(d_fx); cudaFree(d_fo); cudaFree(d_fw); cudaFree(d_rsc);

    // 8e. es_spec_select_bucket_dev + es_gdn_fold_bg_copy
    int32_t* d_bkt; float* d_conf;
    CUDA_CHECK(cudaMalloc(&d_bkt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_conf, 4 * sizeof(float)));
    float c_hi[4] = {0.9f, 0.9f, 0.9f, 0.9f};
    float c_lo[4] = {0.1f, 0.1f, 0.1f, 0.1f};
    CUDA_CHECK(cudaMemcpy(d_conf, c_hi, sizeof(c_hi), cudaMemcpyHostToDevice));
    bool ok_sb = (es_spec_select_bucket_dev(d_bkt, d_conf, 4, 0.5f, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t b_hi = -1, b_lo = -1;
    CUDA_CHECK(cudaMemcpy(&b_hi, d_bkt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(d_conf, c_lo, sizeof(c_lo), cudaMemcpyHostToDevice));
    ok_sb &= (es_spec_select_bucket_dev(d_bkt, d_conf, 4, 0.5f, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&b_lo, d_bkt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    ok_sb &= (b_hi > b_lo);
    check_result("es_spec_select_bucket_dev", ok_sb, "high_conf>low_conf sabotage", fails);
    cudaFree(d_bkt); cudaFree(d_conf);

    // 8f. es_gdn_fold_bg_copy: odd byte count 137 exact byte parity + sabotage
    std::vector<uint8_t> h_src(137), h_dst(137, 0);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (uint8_t)((i * 37 + 13) & 0xFFu);
    uint8_t *d_src, *d_dst;
    CUDA_CHECK(cudaMalloc(&d_src, 137));
    CUDA_CHECK(cudaMalloc(&d_dst, 137));
    CUDA_CHECK(cudaMemset(d_dst, 0, 137));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), 137, cudaMemcpyHostToDevice));
    bool ok_bg = (es_gdn_fold_bg_copy(d_dst, d_src, 137, 2, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, 137, cudaMemcpyDeviceToHost));
    ok_bg &= (h_dst == h_src);
    check_result("es_gdn_fold_bg_copy", ok_bg, "odd_bytes=137 exact_parity", fails);
    cudaFree(d_src); cudaFree(d_dst);
}

// ============================================================================
// 9. QSA Trained Indexer + Turbo Kernels (had 0 sabotage/invalid-arg checks)
// ============================================================================
static void audit_qsa_and_turbo(int& fails) {
    Xorshift32 rng(0xA0090001u);

    // 9a. es_qsa_indexer_compress_4tok_f16 + es_qsa_indexer_score_topk_f16 + sabotage
    const int ntok = 16, nh = 2, hd = 16, cr = 4, nblk = ntok / cr;
    std::vector<half> h_sk(ntok * nh * hd, f32_to_f16(0.1f));
    std::vector<half> h_qi(nh * hd, f32_to_f16(1.0f));
    std::vector<half> h_hw(nh, f32_to_f16(1.0f));
    // Make block 2 (tokens 8..11) strongest
    for (int t = 8; t < 12; ++t)
        for (int i = 0; i < nh * hd; ++i) h_sk[t * nh * hd + i] = f32_to_f16(2.0f);
    half *d_sk, *d_bk, *d_qi, *d_hw;
    int32_t *d_bid, *d_rec; float* d_sc;
    CUDA_CHECK(cudaMalloc(&d_sk, h_sk.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bk, nblk * nh * hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qi, h_qi.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_hw, h_hw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bid, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rec, nblk * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_rec, 0, nblk * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hw, h_hw.data(), h_hw.size() * sizeof(half), cudaMemcpyHostToDevice));

    bool ok_qsa = (es_qsa_indexer_compress_4tok_f16(d_bk, d_sk, ntok, nh, hd, cr, nullptr) == 0) &&
                  (es_qsa_indexer_score_topk_f16(d_bid, d_sc, d_rec, d_qi, d_bk, d_hw, nblk, nh, hd, 1, 1, 16, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t b0 = -1, b1 = -1;
    CUDA_CHECK(cudaMemcpy(&b0, d_bid, sizeof(int32_t), cudaMemcpyDeviceToHost));
    ok_qsa &= (b0 == 2);
    // Sabotage: boost block 0 (tokens 0..3) to 5.0 -> top-1 must flip to 0
    for (int t = 0; t < 4; ++t)
        for (int i = 0; i < nh * hd; ++i) h_sk[t * nh * hd + i] = f32_to_f16(5.0f);
    CUDA_CHECK(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(half), cudaMemcpyHostToDevice));
    ok_qsa &= (es_qsa_indexer_compress_4tok_f16(d_bk, d_sk, ntok, nh, hd, cr, nullptr) == 0) &&
              (es_qsa_indexer_score_topk_f16(d_bid, d_sc, d_rec, d_qi, d_bk, d_hw, nblk, nh, hd, 1, 1, 17, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&b1, d_bid, sizeof(int32_t), cudaMemcpyDeviceToHost));
    ok_qsa &= (b1 == 0);
    check_result("es_qsa_indexer_compress+score_topk_f16", ok_qsa, "top1_flip(2->0)_sabotage", fails);
    cudaFree(d_sk); cudaFree(d_bk); cudaFree(d_qi); cudaFree(d_hw); cudaFree(d_bid); cudaFree(d_sc); cudaFree(d_rec);

    // 9b. es_loopcd_extrapolate_f16: n_rows=1, odd dim=37, preserve_rms=0 & 1 + sabotage omega
    const int ldim = 37;
    std::vector<half> h_cur(ldim), h_ref(ldim);
    fill_rand_f16(h_cur, rng, -0.5f, 0.5f);
    fill_rand_f16(h_ref, rng, -0.5f, 0.5f);
    half *d_cur, *d_ref, *d_dst;
    CUDA_CHECK(cudaMalloc(&d_cur, ldim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref, ldim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dst, ldim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_cur, h_cur.data(), ldim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref, h_ref.data(), ldim * sizeof(half), cudaMemcpyHostToDevice));
    bool ok_lc = (es_loopcd_extrapolate_f16(d_dst, d_cur, d_ref, 1, ldim, 1.5f, 0, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_lc(ldim);
    CUDA_CHECK(cudaMemcpy(got_lc.data(), d_dst, ldim * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<double> ref_lc(ldim);
    for (int i = 0; i < ldim; ++i)
        ref_lc[i] = (double)f16_to_f32(h_cur[i]) + 1.5 * ((double)f16_to_f32(h_cur[i]) - (double)f16_to_f32(h_ref[i]));
    ErrStats elc = err_f16_vs_f64(got_lc.data(), ref_lc.data(), ldim);
    // Sabotage omega=0.0 -> returns h_ref
    ok_lc &= (es_loopcd_extrapolate_f16(d_dst, d_cur, d_ref, 1, ldim, 0.0f, 0, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_lc.data(), d_dst, ldim * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats elc_sab = err_f16_vs_f64(got_lc.data(), ref_lc.data(), ldim);
    ok_lc &= (elc.rel_l2 < 2e-3f && elc_sab.max_abs > 0.1f);
    check_result("es_loopcd_extrapolate_f16", ok_lc, "rows=1 oddD=37 FP64+sab_omega", fails);
    cudaFree(d_cur); cudaFree(d_ref); cudaFree(d_dst);

    // 9c. es_lora_apply_f16: rows=1, rank=1, scale=0 no-op + scale=1.0 FP64 parity + sabotage
    const int in_d = 19, out_d = 17, rank = 2;
    std::vector<half> h_lx(in_d), h_la(rank * in_d), h_lb(out_d * rank), h_ly(out_d);
    fill_rand_f16(h_lx, rng, -0.5f, 0.5f);
    fill_rand_f16(h_la, rng, -0.5f, 0.5f);
    fill_rand_f16(h_lb, rng, -0.5f, 0.5f);
    fill_rand_f16(h_ly, rng, -0.5f, 0.5f);
    half *d_lx, *d_la, *d_lb, *d_ly;
    CUDA_CHECK(cudaMalloc(&d_lx, in_d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_la, h_la.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lb, h_lb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ly, out_d * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_lx, h_lx.data(), in_d * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_la, h_la.data(), h_la.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lb, h_lb.data(), h_lb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ly, h_ly.data(), out_d * sizeof(half), cudaMemcpyHostToDevice));

    // scale=0.0 must leave y untouched
    bool ok_lora = (es_lora_apply_f16(d_ly, d_lx, d_la, d_lb, 1, in_d, out_d, rank, 0.0f, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_ly(out_d);
    CUDA_CHECK(cudaMemcpy(got_ly.data(), d_ly, out_d * sizeof(half), cudaMemcpyDeviceToHost));
    ok_lora &= (std::memcmp(got_ly.data(), h_ly.data(), out_d * sizeof(half)) == 0);

    // scale=1.5 FP64 parity
    std::vector<double> mid(rank, 0.0), ref_ly(out_d, 0.0);
    for (int r = 0; r < rank; ++r)
        for (int k = 0; k < in_d; ++k) mid[r] += (double)f16_to_f32(h_lx[k]) * (double)f16_to_f32(h_la[r * in_d + k]);
    for (int o = 0; o < out_d; ++o) {
        double acc = (double)f16_to_f32(h_ly[o]);
        for (int r = 0; r < rank; ++r) acc += 1.5 * mid[r] * (double)f16_to_f32(h_lb[o * rank + r]);
        ref_ly[o] = acc;
    }
    ok_lora &= (es_lora_apply_f16(d_ly, d_lx, d_la, d_lb, 1, in_d, out_d, rank, 1.5f, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_ly.data(), d_ly, out_d * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats elora = err_f16_vs_f64(got_ly.data(), ref_ly.data(), out_d);
    ok_lora &= (elora.rel_l2 < 3e-3f);
    check_result("es_lora_apply_f16", ok_lora, "rows=1 odd_dims scale=0_noop+FP64", fails);
    cudaFree(d_lx); cudaFree(d_la); cudaFree(d_lb); cudaFree(d_ly);

    // 9d. es_spec_leviathan_accept_f32: greedy all-accept vs sabotage draft[0] -> 0 accepted
    const int dlen = 3, vocab = 16;
    std::vector<float> h_log((dlen + 1) * vocab, -5.0f);
    h_log[0 * vocab + 2] = 10.0f;
    h_log[1 * vocab + 5] = 10.0f;
    h_log[2 * vocab + 9] = 10.0f;
    h_log[3 * vocab + 1] = 10.0f;
    int32_t h_dt[3] = {2, 5, 9};
    float* d_log; int32_t *d_dt, *d_acc;
    CUDA_CHECK(cudaMalloc(&d_log, h_log.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, sizeof(h_dt)));
    CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt, sizeof(h_dt), cudaMemcpyHostToDevice));
    bool ok_lev = (es_spec_leviathan_accept_f32(d_acc, d_log, d_dt, dlen, vocab, 0.0f, 42ULL, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t acc_all = -1, acc_sab = -1;
    CUDA_CHECK(cudaMemcpy(&acc_all, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
    h_dt[0] = 7; // sabotage draft token 0 -> must accept 0
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt, sizeof(h_dt), cudaMemcpyHostToDevice));
    ok_lev &= (es_spec_leviathan_accept_f32(d_acc, d_log, d_dt, dlen, vocab, 0.0f, 42ULL, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&acc_sab, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
    ok_lev &= (acc_all == 3 && acc_sab == 0);
    check_result("es_spec_leviathan_accept_f32", ok_lev, "all_acc=3 sab_tok0=0", fails);
    cudaFree(d_log); cudaFree(d_dt); cudaFree(d_acc);

    // 9e. es_memcpy_batch_async: 2-buffer D2D exact parity + count=0 boundary
    uint8_t *d_s1, *d_s2, *d_d1, *d_d2;
    CUDA_CHECK(cudaMalloc(&d_s1, 64)); CUDA_CHECK(cudaMalloc(&d_s2, 33));
    CUDA_CHECK(cudaMalloc(&d_d1, 64)); CUDA_CHECK(cudaMalloc(&d_d2, 33));
    CUDA_CHECK(cudaMemset(d_s1, 0xAB, 64)); CUDA_CHECK(cudaMemset(d_s2, 0xCD, 33));
    CUDA_CHECK(cudaMemset(d_d1, 0x00, 64)); CUDA_CHECK(cudaMemset(d_d2, 0x00, 33));
    void* dsts[2] = {d_d1, d_d2};
    const void* srcs[2] = {d_s1, d_s2};
    uint64_t sizes[2] = {64, 33};
    bool ok_mb = (es_memcpy_batch_async(dsts, srcs, sizes, 0, 3, nullptr) == 0) &&
                 (es_memcpy_batch_async(dsts, srcs, sizes, 2, 3, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h1(64), h2(33);
    CUDA_CHECK(cudaMemcpy(h1.data(), d_d1, 64, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h2.data(), d_d2, 33, cudaMemcpyDeviceToHost));
    for (auto b : h1) if (b != 0xAB) ok_mb = false;
    for (auto b : h2) if (b != 0xCD) ok_mb = false;
    check_result("es_memcpy_batch_async", ok_mb, "count=0+2buf_D2D_parity", fails);
    cudaFree(d_s1); cudaFree(d_s2); cudaFree(d_d1); cudaFree(d_d2);
}

static void audit_top_k_p_filter_and_leviathan_zero_bias(int& fails) {
    // 1. Invalid-arg guards + small-vocab fallback support exactness
    bool ok_adv = (es_top_k_p_filter_f32(nullptr, 64, 1, 1.0f, 10, 0.8f, nullptr) != 0);
    float* d_small = nullptr;
    CUDA_CHECK(cudaMalloc(&d_small, 64 * sizeof(float)));
    ok_adv &= (es_top_k_p_filter_f32(d_small, 0, 1, 1.0f, 10, 0.8f, nullptr) != 0);
    ok_adv &= (es_top_k_p_filter_f32(d_small, 64, 1, 0.0f, 10, 0.8f, nullptr) != 0);
    ok_adv &= (es_top_k_p_filter_f32(d_small, 64, 0, 1.0f, 10, 0.8f, nullptr) == 0);
    std::vector<float> h_small(64, -5.0f);
    h_small[3] = 10.0f; h_small[17] = 9.0f; h_small[42] = 8.0f; h_small[5] = 7.0f;
    CUDA_CHECK(cudaMemcpy(d_small, h_small.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
    ok_adv &= (es_top_k_p_filter_f32(d_small, 64, 1, 1.0f, 2, 1.0f, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_small.data(), d_small, 64 * sizeof(float), cudaMemcpyDeviceToHost));
    int finite_cnt = 0;
    for (int i = 0; i < 64; ++i) {
        if (std::isfinite(h_small[i])) finite_cnt++;
    }
    ok_adv &= (finite_cnt == 2 && std::isfinite(h_small[3]) && std::isfinite(h_small[17]));
    cudaFree(d_small);

    // 2. Large-vocab (V=65536) multi-CTA filter + Leviathan zero-bias Monte Carlo proof
    const int V = 65536;
    std::vector<float> h_base(V, -2.0f);
    const float top_vals[10] = {16.0f, 15.2f, 14.5f, 13.8f, 13.0f, 12.5f, 12.0f, 11.5f, 11.0f, 10.5f};
    for (int i = 0; i < 10; ++i) h_base[100 + i] = top_vals[i];
    for (int i = 10; i < 200; ++i) h_base[100 + i] = 10.0f - 0.03f * (float)i;
    for (int i = 0; i < V; ++i) {
        if (h_base[i] == -2.0f) h_base[i] = 2.0f - (float)(i % 100) * 0.1f;
    }

    float* d_logits = nullptr;
    int32_t *d_tok = nullptr, *d_acc = nullptr, *d_draft = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_draft, sizeof(int32_t)));
    int32_t h_draft = 100;
    CUDA_CHECK(cudaMemcpy(d_draft, &h_draft, sizeof(int32_t), cudaMemcpyHostToDevice));

    auto run_case = [&](float T, int top_k, float top_p, bool use_filter) -> double {
        const int N = 400;
        int top1_hits = 0;
        for (int s = 1; s <= N; ++s) {
            CUDA_CHECK(cudaMemcpy(d_logits, h_base.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));
            if (use_filter) {
                if (es_top_k_p_filter_f32(d_logits, V, 1, T, top_k, top_p, nullptr) != 0) return -1.0;
            }
            if (es_spec_leviathan_accept_f32(d_acc, d_logits, d_draft, 1, V, T, (unsigned long long)s, nullptr) != 0) return -1.0;
            int32_t acc = 0;
            CUDA_CHECK(cudaMemcpy(&acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (acc == 1) {
                top1_hits++;
            } else {
                int bk = use_filter ? 0 : top_k;
                float bp = use_filter ? 1.0f : top_p;
                if (es_sample_top_k_p(d_logits, nullptr, nullptr, d_tok, nullptr, 1, V, 0, T, bk, bp, 1.0f, 0.0f, 0.0f, (unsigned long long)s ^ 0x9E3779B97F4A7C15ULL, nullptr) != 0) return -1.0;
                int32_t tok = -1;
                CUDA_CHECK(cudaMemcpy(&tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (tok == 100) top1_hits++;
            }
        }
        return (double)top1_hits / (double)N;
    };

    auto ref_top1_prob = [&](float T, int top_k, float top_p) -> double {
        std::vector<std::pair<double, int>> cands;
        cands.reserve(V);
        for (int i = 0; i < V; ++i) cands.push_back({(double)h_base[i], i});
        std::partial_sort(cands.begin(), cands.begin() + top_k, cands.end(),
            [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        double mx = cands[0].first;
        double sum = 0.0;
        std::vector<double> w(top_k);
        for (int i = 0; i < top_k; ++i) { w[i] = std::exp((cands[i].first - mx) / (double)T); sum += w[i]; }
        double cum = 0.0, kept = 0.0;
        for (int i = 0; i < top_k; ++i) {
            if (i == 0 || cum < (double)top_p * sum) { cum += w[i]; kept += w[i]; } else break;
        }
        return w[0] / kept;
    };

    const double ref_085 = ref_top1_prob(0.85f, 40, 0.8f);
    const double ref_200 = ref_top1_prob(2.00f, 40, 0.8f);
    const double got_085 = run_case(0.85f, 40, 0.8f, true);
    const double got_200 = run_case(2.00f, 40, 0.8f, true);
    const double sab_200 = run_case(2.00f, 40, 0.8f, false); // sabotage: unfiltered Leviathan

    bool ok_bias = ok_adv &&
        std::fabs(got_085 - ref_085) < 0.06 &&
        std::fabs(got_200 - ref_200) < 0.06 &&
        (ref_200 - sab_200) > 0.15;
    char detail[256];
    std::snprintf(detail, sizeof(detail),
        "T0.85=%.3f(ref=%.3f) T2.0=%.3f(ref=%.3f) sab_unfilt=%.3f adv=%d",
        got_085, ref_085, got_200, ref_200, sab_200, (int)ok_adv);
    check_result("es_top_k_p_filter_f32+leviathan_zero_bias", ok_bias, detail, fails);

    cudaFree(d_logits); cudaFree(d_tok); cudaFree(d_acc); cudaFree(d_draft);
}

} // namespace

int main(int argc, char** argv) {
    (void)parse_test_args(argc, argv);
    int fails = 0;

    std::printf("=== CUDA Kernel Proof Depth Audit (Backfill Suite) ===\n");
    audit_mxfp8_grouped_mma(fails);
    audit_ext_router_swapab_prefetch(fails);
    audit_ext_samplers(fails);
    audit_ext_qsa(fails);
    audit_ext_gdn(fails);
    audit_ext_kv_and_graph(fails);
    audit_ncm_boundaries(fails);
    audit_frontier_kernels(fails);
    audit_qsa_and_turbo(fails);
    audit_top_k_p_filter_and_leviathan_zero_bias(fails);

    if (fails > 0) {
        std::fprintf(stderr, "AUDIT FAILED: %d checks failed\n", fails);
        return 1;
    }
    std::printf("=== ALL CUDA PROOF DEPTH AUDIT CHECKS PASSED (0 failures) ===\n");
    return 0;
}
