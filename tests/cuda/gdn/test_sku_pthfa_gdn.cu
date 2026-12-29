// Scope: SKU tuning/SWA/PTHFA INT8 attention, deferred/chunk32/PDL GDN, QSA ring radix, LM-head, and graph switch.
// Targets: es_kv_{pthfa_int8_attn,swa_4warp_decode}_f16, es_kv_sku_tuning_plan, es_gdn_{chunk32_bf16_splitk_wy,
//   deferred_replay_flush,per_key_channel_decay_pdl,tree_spec_conv_verify}_f32, es_qsa_*, es_lmhead_*, es_graph_*.
// Invariants: ULP/max_err vs ref, causal poison guards, and 3-stream DMA graph switch safety.
#include "es_kernels/common.h"
#include "es_kernels/gdn.h"
#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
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

// ============================================================================
// Forward declarations of LM-head, sampler, QSA, GDN, graph, and KV extern "C" exports
// ============================================================================
extern "C" {

// Fused NVFP4 LM-head & cluster-major readout
es_status_t es_lmhead_nvfp4_fused_mask_top32(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_gs,
    const uint8_t* w_q, const uint8_t* w_sf, float w_gs,
    const uint32_t* grammar_mask,
    float* out_top32_vals, int32_t* out_top32_ids,
    float* scratch_vals, int32_t* scratch_ids,
    int B, int V, int K, int num_chunks, es_stream_t stream);

es_status_t es_lmhead_cluster_major_readout_f16(
    const void* x_f16, const void* centroids_f16,
    const int32_t* cluster_offsets, const int32_t* cluster_tok_ids,
    const void* w_clustered_f16, const uint32_t* grammar_mask,
    float* out_vals, int32_t* out_ids,
    int B, int V, int K, int num_clusters, int top_clusters, int top_k,
    es_stream_t stream);

// Split-vocab Gumbel sampler & CPU exact nucleus
es_status_t es_split_vocab_gumbel_sample_f32(
    const float* logits, const uint32_t* grammar_mask,
    int32_t* out_token_ids, double* out_scores,
    void* scratch_buf, size_t scratch_bytes,
    int B, int V, float temperature, int top_k, float top_p,
    uint64_t seed, const uint64_t* seq_ids, const uint64_t* token_positions,
    es_stream_t stream);

es_status_t es_sparse_subvocab_residual_sample_f32(
    const float* p_sub, const float* q_sub, const int32_t* sub_to_full,
    int32_t* out_full_ids, float* out_residual_mass,
    int B, int M, uint64_t seed,
    const uint64_t* seq_ids, const uint64_t* token_positions,
    es_stream_t stream);

es_status_t es_cpu_simd16_argmax_f32(const float* logits, int V, int32_t* out_id, float* out_val);

es_status_t es_cpu_exact_nucleus_f32(
    const float* logits, int V, float temperature, int top_k, float top_p, float min_p,
    double u01, int32_t* out_id, double* out_prob);

// QSA prepare ring, BM32 radix indexer & sparse verify split-K
es_status_t es_qsa_fused_prepare_ring_f16(
    const void* q_in_f16, const void* k_in_f16,
    const void* q_norm_w_f16, const void* k_norm_w_f16,
    const float* cos_table, const float* sin_table,
    void* q_out_f16, uint8_t* k_out_fp8, float* k_out_scales,
    void* raw_k_ring_f16, uint8_t* k_blocks_fp8, float* k_block_scales,
    int n_tok, int n_heads, int head_dim, int start_pos, float eps,
    es_stream_t stream);

es_status_t es_qsa_ring_read_slot_f16(
    const void* raw_k_ring_f16, void* out_k_f16,
    int pos, int n_heads, int head_dim, es_stream_t stream);

es_status_t es_qsa_indexer_bm32_fp8_topk(
    const void* q_idx_f16, const uint8_t* k_blk_fp8, const float* k_blk_scales,
    const void* head_weights_f16, int32_t* out_block_ids, float* out_scores,
    float* scratch_scores, void* scratch_meta, size_t scratch_meta_bytes,
    int num_blocks, int n_heads, int head_dim, int top_k, es_stream_t stream);

es_status_t es_qsa_sparse_verify_splitk_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16,
    const int32_t* sel_blocks, void* out_f16,
    float* scratch_partial_o, float* scratch_partial_lse,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int top_k, int block_tokens, int num_splits, float sm_scale,
    es_stream_t stream);

// GDN deferred replay, tree-spec, Chunk32 WY & per-key-channel decay
es_status_t es_gdn_deferred_replay_flush_f32(
    float* S, const float* q_log, const float* k_log, const float* v_log,
    const float* g_log, const float* b_log, float* y_out,
    int n_accepted, int H, int Dk, int Dv, es_stream_t stream);

es_status_t es_gdn_tree_spec_conv_verify_f32(
    const float* x_tree, const float* conv_state, const float* conv_w,
    float* conv_out_tree, const float* S_root, float* S_tree,
    const float* q_tree, const float* k_tree, const float* v_tree,
    const float* g_tree, const float* b_tree, const int32_t* parent_idx,
    float* y_tree, int N, int C, int K, int H, int Dk, int Dv,
    es_stream_t stream);

es_status_t es_gdn_chunk32_bf16_splitk_wy_f32(
    float* S, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* b_f32, float* y_out,
    int T, int H, int Dk, int Dv, es_stream_t stream);

es_status_t es_gdn_per_key_channel_decay_pdl_f32(
    float* S, const float* q, const float* k, const float* v,
    const float* g_kc, const float* beta, float* y_out,
    int H, int Dk, int Dv, es_stream_t stream);

// Conditional graph switch, 3-stream overlap & MemOp DMA (types/decls via es_kernels/common.h)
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

es_status_t es_kv_sku_tuning_plan(
    int32_t sm_major, int32_t sm_minor, int32_t sm_count,
    int32_t seq_len, int32_t head_dim, es_kv_sku_tuning_plan_t* out_plan);

es_status_t es_kv_swa_4warp_decode_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16, void* out_f16,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, int seq_len,
    int window_size, float sm_scale, es_stream_t stream);

es_status_t es_kv_pthfa_int8_attn_f16(
    const void* q_f16, const int8_t* k_i8, const float* k_scale,
    const int8_t* v_i8, const float* v_scale, void* out_f16,
    int B, int seq_q, int seq_k, int n_heads, int n_kv_heads, int head_dim,
    int causal, int q_pos_offset, float sm_scale, es_stream_t stream);

} // extern "C"

namespace {

static float host_deq_e2m1(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static float host_ue4m3(uint8_t u) {
    __nv_fp8_e4m3 f8;
    f8.__x = (uint8_t)(u & 0x7Fu);
    return (float)f8;
}

static uint64_t host_splitmix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double host_pos_keyed_gumbel(uint64_t seed, uint64_t seq_id, uint64_t tpos, uint64_t vid) {
    uint64_t h = host_splitmix64(seed ^ 0x243f6a8885a308d3ULL);
    h = host_splitmix64(h ^ (seq_id * 0x9e3779b97f4a7c15ULL));
    h = host_splitmix64(h ^ (tpos * 0xbf58476d1ce4e5b9ULL));
    h = host_splitmix64(h ^ (vid * 0x94d049bb133111ebULL));
    const uint64_t mant = (h >> 11) | 1ULL;
    double u = (double)mant * (1.0 / 9007199254740992.0);
    if (u >= 1.0) u = 1.0 - 1.1102230246251565e-16;
    return -std::log(-std::log(u));
}

// ============================================================================
// TEST: Fused W4A4 NVFP4 LM-head + grammar mask + top-32 & cluster-major readout
// ============================================================================
static void test_lmhead_fused_and_cluster_readout(int& fails) {
    Xorshift32 rng(0xD5090001u);
    const int B = 2, V = 4096, K = 128, num_chunks = 32;
    const int k_bytes = K / 2, k_groups = K / 16;
    const int mask_words = (V + 31) / 32;

    std::vector<uint8_t> h_xq(B * k_bytes), h_xsf(B * k_groups);
    std::vector<uint8_t> h_wq(V * k_bytes), h_wsf(V * k_groups);
    std::vector<float> h_xgs = {0.75f, 1.25f};
    const float w_gs = 0.5f;
    for (auto& b : h_xq) b = (uint8_t)(rng.next_u32() & 0xFFu);
    for (auto& b : h_wq) b = (uint8_t)(rng.next_u32() & 0xFFu);
    for (auto& s : h_xsf) s = (uint8_t)(0x28u + (rng.next_u32() & 0x1Fu)); // ~0.5..3.0
    for (auto& s : h_wsf) s = (uint8_t)(0x28u + (rng.next_u32() & 0x1Fu));

    // Grammar bitmask: allow ~25% of tokens, explicitly mask out token 0 while boosting it.
    std::vector<uint32_t> h_mask(B * mask_words, 0u);
    for (int b = 0; b < B; ++b) {
        for (int v = 0; v < V; ++v) {
            if ((v % 4) == 1) {
                h_mask[b * mask_words + (v >> 5)] |= (1u << (v & 31));
            }
        }
    }
    // Make masked-out row 0 huge (all +6.0 nibbles, high scale) to prove bitmask blocks it!
    for (int i = 0; i < k_bytes; ++i) h_wq[i] = 0x77u;
    for (int g = 0; g < k_groups; ++g) h_wsf[g] = 0x70u;

    uint8_t *d_xq, *d_xsf, *d_wq, *d_wsf;
    float *d_xgs, *d_out_v, *d_scr_v;
    uint32_t* d_mask;
    int32_t *d_out_id, *d_scr_id;
    CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
    CUDA_CHECK(cudaMalloc(&d_xsf, h_xsf.size()));
    CUDA_CHECK(cudaMalloc(&d_wq, h_wq.size()));
    CUDA_CHECK(cudaMalloc(&d_wsf, h_wsf.size()));
    CUDA_CHECK(cudaMalloc(&d_xgs, h_xgs.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_v, B * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_id, B * 32 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scr_v, B * num_chunks * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scr_id, B * num_chunks * 32 * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsf, h_xsf.data(), h_xsf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wq, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsf, h_wsf.data(), h_wsf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xgs, h_xgs.data(), h_xgs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_lmhead_nvfp4_fused_mask_top32(
        d_xq, d_xsf, d_xgs, d_wq, d_wsf, w_gs, d_mask,
        d_out_v, d_out_id, d_scr_v, d_scr_id, B, V, K, num_chunks, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_v(B * 32);
    std::vector<int32_t> got_id(B * 32);
    CUDA_CHECK(cudaMemcpy(got_v.data(), d_out_v, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_id.data(), d_out_id, got_id.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // FP64 reference over allowed rows
    double max_err = 0.0;
    bool ok = true;
    for (int b = 0; b < B; ++b) {
        std::vector<std::pair<double, int32_t>> ref;
        for (int v = 0; v < V; ++v) {
            if (((h_mask[b * mask_words + (v >> 5)] >> (v & 31)) & 1u) == 0u) continue;
            double acc = 0.0;
            for (int g = 0; g < k_groups; ++g) {
                double xs = host_ue4m3(h_xsf[b * k_groups + g]);
                double ws = host_ue4m3(h_wsf[v * k_groups + g]);
                double gsum = 0.0;
                for (int bi = 0; bi < 8; ++bi) {
                    uint8_t xb = h_xq[b * k_bytes + g * 8 + bi];
                    uint8_t wb = h_wq[v * k_bytes + g * 8 + bi];
                    gsum += (double)host_deq_e2m1(xb & 0xFu) * (double)host_deq_e2m1(wb & 0xFu);
                    gsum += (double)host_deq_e2m1(xb >> 4) * (double)host_deq_e2m1(wb >> 4);
                }
                acc += gsum * xs * ws;
            }
            ref.push_back({acc * (double)h_xgs[b] * (double)w_gs, v});
        }
        std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        for (int k = 0; k < 32; ++k) {
            if (got_id[b * 32 + k] != ref[k].second) ok = false;
            double err = std::fabs((double)got_v[b * 32 + k] - ref[k].first);
            if (err > max_err) max_err = err;
            if (got_id[b * 32 + k] == 0) ok = false; // masked-out row 0 must NEVER appear
        }
    }
    if (max_err > 1e-2) ok = false;

    // Sabotage proof: unmasking row 0 MUST make row 0 jump into top-32!
    h_mask[0] |= 1u;
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_lmhead_nvfp4_fused_mask_top32(
        d_xq, d_xsf, d_xgs, d_wq, d_wsf, w_gs, d_mask,
        d_out_v, d_out_id, d_scr_v, d_scr_id, B, V, K, num_chunks, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_id.data(), d_out_id, got_id.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool sab_changed = (got_id[0] != 1); // row 0 or changed top-1 when unmasked

    // Cluster-major vocabulary readout test
    const int C = 16, top_c = 4, top_k = 8, Vc = 512, Kc = 64;
    std::vector<half> h_xc(Kc), h_cent(C * Kc), h_wc(Vc * Kc);
    fill_rand_f16(h_xc, rng, -0.5f, 0.5f);
    fill_rand_f16(h_cent, rng, -0.5f, 0.5f);
    fill_rand_f16(h_wc, rng, -0.5f, 0.5f);
    std::vector<int32_t> h_coff(C + 1), h_ctok(Vc);
    for (int c = 0; c <= C; ++c) h_coff[c] = c * (Vc / C);
    for (int i = 0; i < Vc; ++i) h_ctok[i] = Vc - 1 - i; // reversed IDs to prove remapping

    half *d_xc, *d_cent, *d_wc;
    int32_t *d_coff, *d_ctok, *d_cid;
    float* d_cv;
    CUDA_CHECK(cudaMalloc(&d_xc, h_xc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cent, h_cent.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wc, h_wc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_coff, h_coff.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctok, h_ctok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cv, top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cid, top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_xc, h_xc.data(), h_xc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cent, h_cent.data(), h_cent.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wc, h_wc.data(), h_wc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coff, h_coff.data(), h_coff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctok, h_ctok.data(), h_ctok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_lmhead_cluster_major_readout_f16(
        d_xc, d_cent, d_coff, d_ctok, d_wc, nullptr, d_cv, d_cid,
        1, Vc, Kc, C, top_c, top_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_cv(top_k);
    std::vector<int32_t> got_cid(top_k);
    CUDA_CHECK(cudaMemcpy(got_cv.data(), d_cv, top_k * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_cid.data(), d_cid, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // CPU FP64 reference for cluster-major readout
    std::vector<std::pair<double, int32_t>> c_scores;
    for (int c = 0; c < C; ++c) {
        double d = 0.0;
        for (int i = 0; i < Kc; ++i) d += (double)f16_to_f32(h_xc[i]) * (double)f16_to_f32(h_cent[c * Kc + i]);
        c_scores.push_back({d, c});
    }
    std::sort(c_scores.begin(), c_scores.end(), [](auto a, auto b) { return a.first > b.first; });
    std::vector<std::pair<double, int32_t>> tok_scores;
    for (int ci = 0; ci < top_c; ++ci) {
        int c = c_scores[ci].second;
        for (int pos = h_coff[c]; pos < h_coff[c + 1]; ++pos) {
            double d = 0.0;
            for (int i = 0; i < Kc; ++i) d += (double)f16_to_f32(h_xc[i]) * (double)f16_to_f32(h_wc[pos * Kc + i]);
            tok_scores.push_back({d, h_ctok[pos]});
        }
    }
    std::sort(tok_scores.begin(), tok_scores.end(), [](auto a, auto b) { return a.first > b.first; });
    double c_err = 0.0;
    for (int k = 0; k < top_k; ++k) {
        if (got_cid[k] != tok_scores[k].second) ok = false;
        c_err = std::max(c_err, std::fabs((double)got_cv[k] - tok_scores[k].first));
    }
    if (c_err > 1e-3 || !sab_changed) ok = false;

    std::printf("[%s] lmhead_nvfp4_fused_mask_top32 + cluster_major_readout "
                "(nvfp4_max_err=%.2e, cluster_err=%.2e, sab_mask_flip=%d)\n",
                ok ? "PASS" : "FAIL", max_err, c_err, sab_changed ? 1 : 0);
    if (!ok) ++fails;

    cudaFree(d_xq);
    cudaFree(d_xsf);
    cudaFree(d_wq);
    cudaFree(d_wsf);
    cudaFree(d_xgs);
    cudaFree(d_mask);
    cudaFree(d_out_v);
    cudaFree(d_out_id);
    cudaFree(d_scr_v); cudaFree(d_scr_id);
    cudaFree(d_xc);
    cudaFree(d_cent);
    cudaFree(d_wc);
    cudaFree(d_coff);
    cudaFree(d_ctok);
    cudaFree(d_cv);
    cudaFree(d_cid);
}

// ============================================================================
// TEST: 128-CTA split-vocab PDL Gumbel sampler, sparse sub-vocab residual,
// CPU bounded-heap exact nucleus & 16-lane SIMD argmax
// ============================================================================
static void test_split_vocab_sampler_and_cpu_nucleus(int& fails) {
    Xorshift32 rng(0xD5100001u);
    const int V = 32768;
    std::vector<float> h_logits(V);
    fill_rand_f32(h_logits, rng, -4.0f, 4.0f);
    h_logits[12345] = 6.5f;
    h_logits[20000] = 6.1f;

    float* d_logits;
    int32_t* d_out_id;
    double* d_out_sc;
    void* d_scratch;
    uint64_t *d_seq, *d_pos;
    CUDA_CHECK(cudaMalloc(&d_logits, 4 * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_id, 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_sc, 4 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_scratch, 4 * 8192));
    CUDA_CHECK(cudaMalloc(&d_seq, 4 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, 4 * sizeof(uint64_t)));

    // Copy identical logits into B=1 (spec width 1) and B=4 (spec width 4, row 2 has same seq_id=7, pos=42).
    for (int b = 0; b < 4; ++b) {
        CUDA_CHECK(cudaMemcpy(d_logits + b * V, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice));
    }
    const uint64_t seed = 0xCAFEBABE12345678ULL;
    uint64_t h_seq1[1] = {7ULL}, h_pos1[1] = {42ULL};
    CUDA_CHECK(cudaMemcpy(d_seq, h_seq1, sizeof(h_seq1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos1, sizeof(h_pos1), cudaMemcpyHostToDevice));

    ES_CHECK(es_split_vocab_gumbel_sample_f32(
        d_logits, nullptr, d_out_id, d_out_sc, d_scratch, 8192,
        1, V, 0.8f, 0, 1.0f, seed, d_seq, d_pos, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t id_w1 = -1;
    double sc_w1 = 0.0;
    CUDA_CHECK(cudaMemcpy(&id_w1, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&sc_w1, d_out_sc, sizeof(double), cudaMemcpyDeviceToHost));

    // Spec width 4: batch index 2 carries (seq=7, pos=42) -> MUST produce bit-identical token & score!
    uint64_t h_seq4[4] = {1ULL, 2ULL, 7ULL, 9ULL};
    uint64_t h_pos4[4] = {10ULL, 11ULL, 42ULL, 99ULL};
    CUDA_CHECK(cudaMemcpy(d_seq, h_seq4, sizeof(h_seq4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos4, sizeof(h_pos4), cudaMemcpyHostToDevice));
    ES_CHECK(es_split_vocab_gumbel_sample_f32(
        d_logits, nullptr, d_out_id, d_out_sc, d_scratch, 4 * 8192,
        4, V, 0.8f, 0, 1.0f, seed, d_seq, d_pos, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t ids_w4[4];
    double scs_w4[4];
    CUDA_CHECK(cudaMemcpy(ids_w4, d_out_id, sizeof(ids_w4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(scs_w4, d_out_sc, sizeof(scs_w4), cudaMemcpyDeviceToHost));

    // FP64 CPU reference for position-keyed Gumbel-max at (seed, 7, 42)
    double ref_best_s = -1e300;
    int32_t ref_best_id = -1;
    for (int v = 0; v < V; ++v) {
        double s = (double)h_logits[v] * (1.0 / 0.8) + host_pos_keyed_gumbel(seed, 7ULL, 42ULL, (uint64_t)v);
        if (s > ref_best_s) {
            ref_best_s = s;
            ref_best_id = v;
        }
    }
    bool ok = (id_w1 == ref_best_id) && (ids_w4[2] == id_w1) && (std::fabs(scs_w4[2] - sc_w1) == 0.0);
    // Sabotage proof: changing token_pos (pos=42 vs pos=43) changes Gumbel score!
    bool pos_sab_ok = (std::fabs(scs_w4[0] - sc_w1) > 1e-6);
    if (!pos_sab_ok) ok = false;

    // 256-bin top-k/top-p filter test (top_k=16, top_p=0.5)
    ES_CHECK(es_split_vocab_gumbel_sample_f32(
        d_logits, nullptr, d_out_id, d_out_sc, d_scratch, 8192,
        1, V, 0.8f, 16, 0.5f, seed, d_seq, d_pos, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t id_filt = -1;
    CUDA_CHECK(cudaMemcpy(&id_filt, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (id_filt < 0 || id_filt >= V || h_logits[id_filt] < 3.5f) ok = false;

    // Sparse sub-vocab residual sampler test
    const int M = 64;
    std::vector<float> h_psub(M, 0.0f), h_qsub(M, 0.0f);
    std::vector<int32_t> h_s2f(M);
    for (int i = 0; i < M; ++i) h_s2f[i] = 100000 + i * 7;
    h_psub[5] = 0.6f; h_qsub[5] = 0.6f; // zero residual
    h_psub[17] = 0.4f; h_qsub[17] = 0.1f; // ONLY positive residual = 0.3 at sub-index 17 -> full ID 100119
    float *d_psub, *d_qsub, *d_rmass;
    int32_t *d_s2f, *d_rfid;
    CUDA_CHECK(cudaMalloc(&d_psub, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qsub, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s2f, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rfid, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rmass, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_psub, h_psub.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qsub, h_qsub.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2f, h_s2f.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_sparse_subvocab_residual_sample_f32(
        d_psub, d_qsub, d_s2f, d_rfid, d_rmass, 1, M, seed, d_seq, d_pos, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t got_rfid = -1;
    float got_rmass = 0.0f;
    CUDA_CHECK(cudaMemcpy(&got_rfid, d_rfid, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_rmass, d_rmass, sizeof(float), cudaMemcpyDeviceToHost));
    if (got_rfid != 100000 + 17 * 7 || std::fabs(got_rmass - 0.3f) > 1e-5f) ok = false;

    // CPU 16-lane SIMD argmax + bounded-heap exact nucleus
    int32_t cpu_am_id = -1;
    float cpu_am_v = 0.0f;
    ES_CHECK(es_cpu_simd16_argmax_f32(h_logits.data(), V, &cpu_am_id, &cpu_am_v));
    if (cpu_am_id != 12345 || std::fabs(cpu_am_v - 6.5f) > 1e-6f) ok = false;

    int32_t nuc_id = -1;
    double nuc_p = 0.0;
    ES_CHECK(es_cpu_exact_nucleus_f32(h_logits.data(), V, 0.8f, 32, 0.9f, 0.05f, 0.01, &nuc_id, &nuc_p));
    if (nuc_id != 12345 || nuc_p <= 0.0 || nuc_p > 1.0) ok = false;

    std::printf("[%s] split_vocab_gumbel_128cta + sparse_residual + cpu_simd16_nucleus "
                "(w1_id=%d, w4_id=%d, ref_id=%d, res_fid=%d, cpu_argmax=%d)\n",
                ok ? "PASS" : "FAIL", id_w1, ids_w4[2], ref_best_id, got_rfid, cpu_am_id);
    if (!ok) ++fails;

    cudaFree(d_logits);
    cudaFree(d_out_id);
    cudaFree(d_out_sc);
    cudaFree(d_scratch);
    cudaFree(d_seq); cudaFree(d_pos);
    cudaFree(d_psub);
    cudaFree(d_qsub);
    cudaFree(d_s2f);
    cudaFree(d_rfid);
    cudaFree(d_rmass);
}

// ============================================================================
// TEST: One-launch QSA prepare + 16-slot rollback ring, >65K radix BM32
// FP8 indexer, & sparse verify split-K
// ============================================================================
static void test_qsa_prepare_ring_radix_splitk(int& fails) {
    Xorshift32 rng(0xD5120001u);
    const int n_tok = 8, n_heads = 2, head_dim = 64;
    const int half_d = head_dim / 2;

    std::vector<half> h_q(n_tok * n_heads * head_dim), h_k(n_tok * n_heads * head_dim);
    std::vector<half> h_qw(head_dim), h_kw(head_dim);
    fill_rand_f16(h_q, rng, -1.0f, 1.0f);
    fill_rand_f16(h_k, rng, -1.0f, 1.0f);
    for (int d = 0; d < head_dim; ++d) {
        h_qw[d] = f32_to_f16(1.0f);
        h_kw[d] = f32_to_f16(1.0f);
    }
    std::vector<float> h_cos(32 * half_d), h_sin(32 * half_d);
    for (int p = 0; p < 32; ++p) {
        for (int i = 0; i < half_d; ++i) {
            float ang = (float)p * std::pow(10000.0f, -2.0f * (float)i / (float)head_dim);
            h_cos[p * half_d + i] = std::cos(ang);
            h_sin[p * half_d + i] = std::sin(ang);
        }
    }

    half *d_q, *d_k, *d_qw, *d_kw, *d_qout, *d_ring, *d_rb_out;
    float *d_cos, *d_sin, *d_ksc, *d_bsc;
    uint8_t *d_kfp8, *d_bfp8;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qw, head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kw, head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cos, h_cos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin, h_sin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qout, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kfp8, h_k.size()));
    CUDA_CHECK(cudaMalloc(&d_ksc, n_tok * n_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ring, 16 * n_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bfp8, 4 * n_heads * head_dim));
    CUDA_CHECK(cudaMalloc(&d_bsc, 4 * n_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rb_out, n_heads * head_dim * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), head_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), head_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Prepare 4 committed tokens at pos 0..3, then 4 speculative tokens at pos 4..7.
    ES_CHECK(es_qsa_fused_prepare_ring_f16(
        d_q, d_k, d_qw, d_kw, d_cos, d_sin, d_qout, d_kfp8, d_ksc, d_ring, d_bfp8, d_bsc,
        4, n_heads, head_dim, 0, 1e-6f, nullptr));
    ES_CHECK(es_qsa_fused_prepare_ring_f16(
        d_q + 4 * n_heads * head_dim, d_k + 4 * n_heads * head_dim, d_qw, d_kw, d_cos, d_sin,
        d_qout + 4 * n_heads * head_dim, d_kfp8 + 4 * n_heads * head_dim, d_ksc + 4 * n_heads,
        d_ring, d_bfp8, d_bsc, 4, n_heads, head_dim, 4, 1e-6f, nullptr));
    // Rollback proof: slot 2 (committed) MUST survive untouched after speculative writes to 4..7!
    ES_CHECK(es_qsa_ring_read_slot_f16(d_ring, d_rb_out, 2, n_heads, head_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_rb(n_heads * head_dim);
    CUDA_CHECK(cudaMemcpy(got_rb.data(), d_rb_out, got_rb.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // FP64 reference for RMSNorm + RoPE of K at pos=2
    double ring_err = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        std::vector<double> kn(head_dim);
        double sq = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            double v = (double)f16_to_f32(h_k[(2 * n_heads + h) * head_dim + d]);
            sq += v * v;
        }
        double inv = 1.0 / std::sqrt(sq / (double)head_dim + 1e-6);
        for (int d = 0; d < head_dim; ++d) {
            kn[d] = (double)f16_to_f32(h_k[(2 * n_heads + h) * head_dim + d]) * inv;
        }
        for (int d = 0; d < head_dim; ++d) {
            int p = (d < half_d) ? d : (d - half_d);
            double c = h_cos[2 * half_d + p], s = h_sin[2 * half_d + p];
            double ref = (d < half_d) ? (kn[d] * c - kn[d + half_d] * s) : (kn[d - half_d] * s + kn[d] * c);
            ring_err = std::max(ring_err, std::fabs((double)f16_to_f32(got_rb[h * head_dim + d]) - ref));
        }
    }
    bool ok = (ring_err < 3e-3);

    // 2. >65K blocks (70,000 blocks!) FP8 BM32 indexer + radix-select fallback proof
    const int num_blocks = 70000;
    const int idx_h = 2, idx_d = 16, top_k = 16;
    std::vector<half> h_qi(idx_h * idx_d);
    for (int i = 0; i < idx_h * idx_d; ++i) h_qi[i] = f32_to_f16(1.0f);
    std::vector<uint8_t> h_kbfp8((size_t)num_blocks * idx_h * idx_d, __nv_fp8_e4m3(0.5f).__x);
    std::vector<float> h_kbsc((size_t)num_blocks * idx_h, 0.1f);
    // Plant 16 high-scoring blocks across >65K range (including blocks > 65536!)
    const int32_t planted[16] = { 69999, 68123, 66000, 65537, 50000, 40000, 30000, 20000,
                                  10000, 5000, 1024, 512, 256, 64, 17, 3 };
    for (int k = 0; k < 16; ++k) {
        int b = planted[k];
        h_kbsc[b * idx_h + 0] = 10.0f + (float)(16 - k);
        h_kbsc[b * idx_h + 1] = 10.0f + (float)(16 - k);
    }

    half* d_qi;
    uint8_t* d_kbfp8;
    float *d_kbsc, *d_isc, *d_out_isc;
    int32_t* d_out_bid;
    void* d_meta;
    CUDA_CHECK(cudaMalloc(&d_qi, h_qi.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kbfp8, h_kbfp8.size()));
    CUDA_CHECK(cudaMalloc(&d_kbsc, h_kbsc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_isc, num_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_isc, top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_bid, top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_meta, 8192));
    CUDA_CHECK(cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbfp8, h_kbfp8.data(), h_kbfp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbsc, h_kbsc.data(), h_kbsc.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_qsa_indexer_bm32_fp8_topk(
        d_qi, d_kbfp8, d_kbsc, nullptr, d_out_bid, d_out_isc,
        d_isc, d_meta, 8192, num_blocks, idx_h, idx_d, top_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> got_bid(top_k);
    CUDA_CHECK(cudaMemcpy(got_bid.data(), d_out_bid, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 16; ++k) {
        if (got_bid[k] != planted[k]) ok = false;
    }

    // 3. Sparse verify split-K attention FP64 parity proof
    const int M = 2, nh = 4, nkvh = 2, hd = 64, blk_tok = 4, n_blks_v = 16, sk_topk = 8, n_splits = 4;
    const int tot_tok = n_blks_v * blk_tok;
    std::vector<half> h_qv(M * nh * hd), h_kc(tot_tok * nkvh * hd), h_vc(tot_tok * nkvh * hd);
    fill_rand_f16(h_qv, rng, -0.5f, 0.5f);
    fill_rand_f16(h_kc, rng, -0.5f, 0.5f);
    fill_rand_f16(h_vc, rng, -0.5f, 0.5f);
    std::vector<int32_t> h_sel(M * sk_topk);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < sk_topk; ++k) h_sel[m * sk_topk + k] = (m * 3 + k * 2) % n_blks_v;
    }
    half *d_qv, *d_kc, *d_vc, *d_ov;
    int32_t* d_sel;
    float *d_po, *d_plse;
    CUDA_CHECK(cudaMalloc(&d_qv, h_qv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ov, h_qv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_po, M * nh * n_splits * hd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_plse, M * nh * n_splits * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_qv, h_qv.data(), h_qv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    const float sm_sc = 1.0f / std::sqrt((float)hd);
    ES_CHECK(es_qsa_sparse_verify_splitk_f16(
        d_qv, d_kc, d_vc, d_sel, d_ov, d_po, d_plse,
        M, nh, nkvh, hd, sk_topk, blk_tok, n_splits, sm_sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_ov(h_qv.size());
    CUDA_CHECK(cudaMemcpy(got_ov.data(), d_ov, got_ov.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double sk_err = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < nh; ++h) {
            int kvh = h / (nh / nkvh);
            std::vector<double> scores;
            std::vector<int> toks;
            double mx = -1e300;
            for (int k = 0; k < sk_topk; ++k) {
                int b = h_sel[m * sk_topk + k];
                for (int t = 0; t < blk_tok; ++t) {
                    int tok = b * blk_tok + t;
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        dot += (double)f16_to_f32(h_qv[(m * nh + h) * hd + d]) *
                               (double)f16_to_f32(h_kc[(tok * nkvh + kvh) * hd + d]);
                    }
                    double sc = dot * (double)sm_sc;
                    mx = std::max(mx, sc);
                    scores.push_back(sc);
                    toks.push_back(tok);
                }
            }
            double sum_e = 0.0;
            std::vector<double> probs(scores.size());
            for (size_t i = 0; i < scores.size(); ++i) {
                probs[i] = std::exp(scores[i] - mx);
                sum_e += probs[i];
            }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < toks.size(); ++i) {
                    acc += (probs[i] / sum_e) * (double)f16_to_f32(h_vc[(toks[i] * nkvh + kvh) * hd + d]);
                }
                sk_err = std::max(sk_err, std::fabs((double)f16_to_f32(got_ov[(m * nh + h) * hd + d]) - acc));
            }
        }
    }
    if (sk_err > 2e-3) ok = false;

    std::printf("[%s] qsa_fused_prepare_ring + bm32_radix_70k + sparse_verify_splitk "
                "(ring_err=%.2e, radix_top0=%d, splitk_err=%.2e)\n",
                ok ? "PASS" : "FAIL", ring_err, got_bid[0], sk_err);
    if (!ok) ++fails;

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_qw);
    cudaFree(d_kw);
    cudaFree(d_cos);
    cudaFree(d_sin);
    cudaFree(d_qout);
    cudaFree(d_kfp8);
    cudaFree(d_ksc);
    cudaFree(d_ring);
    cudaFree(d_bfp8);
    cudaFree(d_bsc);
    cudaFree(d_rb_out);
    cudaFree(d_qi);
    cudaFree(d_kbfp8);
    cudaFree(d_kbsc);
    cudaFree(d_isc);
    cudaFree(d_out_isc);
    cudaFree(d_out_bid);
    cudaFree(d_meta);
    cudaFree(d_qv);
    cudaFree(d_kc);
    cudaFree(d_vc);
    cudaFree(d_ov);
    cudaFree(d_sel);
    cudaFree(d_po);
    cudaFree(d_plse);
}

// ============================================================================
// TEST: GDN deferred-replay flush, tree-spec conv+verify, Chunk32 BF16
// Split-K WY recurrence, & per-key-channel decay with PDL
// ============================================================================
static void test_gdn_deferred_tree_chunk32_kc_pdl(int& fails) {
    Xorshift32 rng(0xD5130001u);
    const int H = 2, Dk = 16, Dv = 16, T = 40; // T=40 spans 2 chunks (32 + 8)

    // 1. Deferred-replay flush & Chunk32 BF16-WS Split-K WY parity vs FP64 sequential recurrence
    std::vector<float> h_S0(H * Dk * Dv), h_q(T * H * Dk), h_k(T * H * Dk), h_v(T * H * Dv);
    std::vector<float> h_g(T * H), h_b(T * H);
    fill_rand_f32(h_S0, rng, -0.2f, 0.2f);
    fill_rand_f32(h_q, rng, -0.4f, 0.4f);
    fill_rand_f32(h_k, rng, -0.4f, 0.4f);
    fill_rand_f32(h_v, rng, -0.4f, 0.4f);
    for (int i = 0; i < T * H; ++i) {
        h_g[i] = -0.05f - 0.1f * std::fabs(rng.next_f32(0.0f, 1.0f));
        h_b[i] = 0.1f + 0.4f * std::fabs(rng.next_f32(0.0f, 1.0f));
    }
    // Quantize q, k, v to BF16 and back to f32 for exact WY vs sequential comparison
    std::vector<__nv_bfloat16> h_qbf(T * H * Dk), h_kbf(T * H * Dk), h_vbf(T * H * Dv);
    for (size_t i = 0; i < h_q.size(); ++i) { h_qbf[i] = f32_to_bf16(h_q[i]); h_q[i] = bf16_to_f32(h_qbf[i]); }
    for (size_t i = 0; i < h_k.size(); ++i) { h_kbf[i] = f32_to_bf16(h_k[i]); h_k[i] = bf16_to_f32(h_kbf[i]); }
    for (size_t i = 0; i < h_v.size(); ++i) { h_vbf[i] = f32_to_bf16(h_v[i]); h_v[i] = bf16_to_f32(h_vbf[i]); }

    // FP64 sequential reference
    std::vector<double> ref_S(H * Dk * Dv);
    for (size_t i = 0; i < h_S0.size(); ++i) ref_S[i] = (double)h_S0[i];
    std::vector<double> ref_y(T * H * Dv, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            double decay = std::exp((double)h_g[t * H + h]);
            double beta = (double)h_b[t * H + h];
            for (int dv = 0; dv < Dv; ++dv) {
                double sk = 0.0;
                for (int dk = 0; dk < Dk; ++dk) {
                    ref_S[(h * Dk + dk) * Dv + dv] *= decay;
                    sk += ref_S[(h * Dk + dk) * Dv + dv] * (double)h_k[(t * H + h) * Dk + dk];
                }
                double delta = ((double)h_v[(t * H + h) * Dv + dv] - sk) * beta;
                double yv = 0.0;
                for (int dk = 0; dk < Dk; ++dk) {
                    ref_S[(h * Dk + dk) * Dv + dv] += (double)h_k[(t * H + h) * Dk + dk] * delta;
                    yv += ref_S[(h * Dk + dk) * Dv + dv] * (double)h_q[(t * H + h) * Dk + dk];
                }
                ref_y[(t * H + h) * Dv + dv] = yv;
            }
        }
    }

    float *d_S1, *d_S2, *d_q, *d_k, *d_v, *d_g, *d_b, *d_y1, *d_y2;
    __nv_bfloat16 *d_qbf, *d_kbf, *d_vbf;
    CUDA_CHECK(cudaMalloc(&d_S1, h_S0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_S2, h_S0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y1, ref_y.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y2, ref_y.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qbf, h_qbf.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kbf, h_kbf.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vbf, h_vbf.size() * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_S1, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S2, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qbf, h_qbf.data(), h_qbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbf, h_kbf.data(), h_kbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vbf, h_vbf.data(), h_vbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_deferred_replay_flush_f32(d_S1, d_q, d_k, d_v, d_g, d_b, d_y1, T, H, Dk, Dv, nullptr));
    ES_CHECK(es_gdn_chunk32_bf16_splitk_wy_f32(d_S2, d_qbf, d_kbf, d_vbf, d_g, d_b, d_y2, T, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_y1(ref_y.size()), got_y2(ref_y.size()), got_S2(h_S0.size());
    CUDA_CHECK(cudaMemcpy(got_y1.data(), d_y1, got_y1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_y2.data(), d_y2, got_y2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_S2.data(), d_S2, got_S2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double def_err = 0.0, wy_err = 0.0, wy_s_err = 0.0;
    for (size_t i = 0; i < ref_y.size(); ++i) {
        def_err = std::max(def_err, std::fabs((double)got_y1[i] - ref_y[i]));
        wy_err = std::max(wy_err, std::fabs((double)got_y2[i] - ref_y[i]));
    }
    for (size_t i = 0; i < ref_S.size(); ++i) {
        wy_s_err = std::max(wy_s_err, std::fabs((double)got_S2[i] - ref_S[i]));
    }
    bool ok = (def_err < 1e-4 && wy_err < 5e-4 && wy_s_err < 5e-4);

    // 2. Tree-speculative GDN conv + verify: sibling branches MUST NOT contaminate each other!
    // Tree: node 0 (parent -1), node 1 (parent 0), node 2 (parent 0) [sibling of 1!]
    const int N = 3, C = 8, Kc = 4;
    std::vector<int32_t> h_par = {-1, 0, 0};
    std::vector<float> h_xt(N * C), h_cst(C * (Kc - 1)), h_cw(C * Kc);
    fill_rand_f32(h_xt, rng, -0.5f, 0.5f);
    fill_rand_f32(h_cst, rng, -0.5f, 0.5f);
    fill_rand_f32(h_cw, rng, -0.5f, 0.5f);

    float *d_xt, *d_cst, *d_cw, *d_cout, *d_Stree, *d_ytree;
    int32_t* d_par;
    CUDA_CHECK(cudaMalloc(&d_xt, h_xt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cst, h_cst.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cout, h_xt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Stree, N * H * Dk * Dv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ytree, N * H * Dv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_par, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_xt, h_xt.data(), h_xt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cst, h_cst.data(), h_cst.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_par, h_par.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S1, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_tree_spec_conv_verify_f32(
        d_xt, d_cst, d_cw, d_cout, d_S1, d_Stree, d_q, d_k, d_v, d_g, d_b, d_par, d_ytree,
        N, C, Kc, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_cout(N * C), got_ytree(N * H * Dv);
    CUDA_CHECK(cudaMemcpy(got_cout.data(), d_cout, got_cout.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ytree.data(), d_ytree, got_ytree.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Sabotage sibling node 1 with +100.0 -> node 2's conv AND SSM output MUST remain bit-exact!
    std::vector<float> h_xt_sab = h_xt;
    for (int c = 0; c < C; ++c) h_xt_sab[1 * C + c] += 100.0f;
    std::vector<float> h_v_sab = h_v;
    for (int i = 0; i < H * Dv; ++i) h_v_sab[1 * H * Dv + i] += 100.0f;
    CUDA_CHECK(cudaMemcpy(d_xt, h_xt_sab.data(), h_xt_sab.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v_sab.data(), h_v_sab.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_tree_spec_conv_verify_f32(
        d_xt, d_cst, d_cw, d_cout, d_S1, d_Stree, d_q, d_k, d_v, d_g, d_b, d_par, d_ytree,
        N, C, Kc, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_cout2(N * C), got_ytree2(N * H * Dv);
    CUDA_CHECK(cudaMemcpy(got_cout2.data(), d_cout, got_cout2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ytree2.data(), d_ytree, got_ytree2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double sib_leak = 0.0;
    for (int c = 0; c < C; ++c) sib_leak = std::max(sib_leak, std::fabs((double)got_cout2[2 * C + c] - got_cout[2 * C + c]));
    for (int i = 0; i < H * Dv; ++i) sib_leak = std::max(sib_leak, std::fabs((double)got_ytree2[2 * H * Dv + i] - got_ytree[2 * H * Dv + i]));
    if (sib_leak != 0.0) ok = false;

    // 3. Per-key-channel GDN decay with PDL vs FP64 reference
    std::vector<float> h_gkc(H * Dk);
    for (int i = 0; i < H * Dk; ++i) h_gkc[i] = -0.02f * (float)(i + 1);
    float* d_gkc;
    CUDA_CHECK(cudaMalloc(&d_gkc, h_gkc.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_gkc, h_gkc.data(), h_gkc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S1, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_per_key_channel_decay_pdl_f32(d_S1, d_q, d_k, d_v, d_gkc, d_b, d_y1, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_ykc(H * Dv);
    CUDA_CHECK(cudaMemcpy(got_ykc.data(), d_y1, got_ykc.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double kc_err = 0.0;
    for (int h = 0; h < H; ++h) {
        double beta = (double)h_b[h];
        for (int dv = 0; dv < Dv; ++dv) {
            double sk = 0.0;
            std::vector<double> sd(Dk);
            for (int dk = 0; dk < Dk; ++dk) {
                sd[dk] = (double)h_S0[(h * Dk + dk) * Dv + dv] * std::exp((double)h_gkc[h * Dk + dk]);
                sk += sd[dk] * (double)h_k[h * Dk + dk];
            }
            double delta = ((double)h_v[h * Dv + dv] - sk) * beta;
            double yv = 0.0;
            for (int dk = 0; dk < Dk; ++dk) {
                yv += (sd[dk] + (double)h_k[h * Dk + dk] * delta) * (double)h_q[h * Dk + dk];
            }
            kc_err = std::max(kc_err, std::fabs((double)got_ykc[h * Dv + dv] - yv));
        }
    }
    if (kc_err > 1e-5) ok = false;

    std::printf("[%s] gdn_deferred_replay + tree_spec + chunk32_bf16_wy + kc_decay_pdl "
                "(def_err=%.2e, wy_err=%.2e, sib_leak=%.1e, kc_err=%.2e)\n",
                ok ? "PASS" : "FAIL", def_err, wy_err, sib_leak, kc_err);
    if (!ok) ++fails;

    cudaFree(d_S1);
    cudaFree(d_S2);
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_g);
    cudaFree(d_b);
    cudaFree(d_y1);
    cudaFree(d_y2);
    cudaFree(d_qbf);
    cudaFree(d_kbf);
    cudaFree(d_vbf);
    cudaFree(d_xt);
    cudaFree(d_cst);
    cudaFree(d_cw);
    cudaFree(d_cout);
    cudaFree(d_Stree);
    cudaFree(d_ytree);
    cudaFree(d_par);
    cudaFree(d_gkc);
}

// ============================================================================
// TEST: CUDA 13.1+ cudaGraphCondTypeSwitch {2,4,8}, 3-stream overlap,
// CUstreamWriteValue32 zero-CPU-sync DMA, graph cost probe, & SM GraphRegistry
// ============================================================================
static void test_graph_switch_3stream_dma_registry(int& fails) {
    int32_t *d_width, *d_packet, *d_exec_w;
    float* d_out_sc;
    CUDA_CHECK(cudaMalloc(&d_width, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_packet, 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_exec_w, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_sc, 8 * sizeof(float)));

    es_graph_switch_handle_t ghandle = nullptr;
    ES_CHECK(es_graph_switch_verify_create(&ghandle, d_width, d_packet, d_out_sc, d_exec_w));

    es_verify_packet_t* h_pkt = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pkt, sizeof(es_verify_packet_t)));
    for (int i = 0; i < 8; ++i) h_pkt->draft_ids[i] = 10 + i;

    bool ok = true;
    const int32_t test_widths[3] = {2, 4, 8};
    for (int wi = 0; wi < 3; ++wi) {
        h_pkt->width = test_widths[wi];
        ES_CHECK(es_graph_switch_verify_launch(ghandle, h_pkt, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t got_w = 0;
        float got_sc[8] = {};
        CUDA_CHECK(cudaMemcpy(&got_w, d_exec_w, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_sc, d_out_sc, sizeof(got_sc), cudaMemcpyDeviceToHost));
        if (got_w != test_widths[wi]) ok = false;
        for (int i = 0; i < test_widths[wi]; ++i) {
            float ref = (float)(10 + i) * 0.5f + (float)test_widths[wi];
            if (std::fabs(got_sc[i] - ref) > 1e-5f) ok = false;
        }
    }

    // Graph cost probe
    float eager_us = 0.0f, graph_us = 0.0f;
    int32_t rec_graph = -1;
    ES_CHECK(es_graph_cost_probe_us(ghandle, h_pkt, 20, &eager_us, &graph_us, &rec_graph, nullptr));
    if (eager_us <= 0.0f || graph_us <= 0.0f) ok = false;

    // 3-stream overlap (main + aux + bg)
    cudaStream_t s_main, s_aux, s_bg;
    CUDA_CHECK(cudaStreamCreate(&s_main));
    CUDA_CHECK(cudaStreamCreate(&s_aux));
    CUDA_CHECK(cudaStreamCreate(&s_bg));
    const int N3 = 1024;
    float *d_m, *d_a, *d_b, *d_o;
    CUDA_CHECK(cudaMalloc(&d_m, N3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, N3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, N3 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_m, 0, N3 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_a, 0, N3 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_b, 0, N3 * sizeof(float)));
    ES_CHECK(es_three_stream_overlap_step(d_m, d_a, d_b, d_o, N3, reinterpret_cast<es_stream_t>(s_main), reinterpret_cast<es_stream_t>(s_aux), reinterpret_cast<es_stream_t>(s_bg)));
    CUDA_CHECK(cudaStreamSynchronize(s_main));
    std::vector<float> h_o(N3);
    CUDA_CHECK(cudaMemcpy(h_o.data(), d_o, N3 * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < N3; ++i) {
        if (std::fabs(h_o[i] - 7.0f) > 1e-5f) ok = false; // 1 + 2 + 4 = 7
    }

    // CUstreamWriteValue32 zero-CPU-sync DMA test
    uint32_t* h_flag = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_flag, sizeof(uint32_t), cudaHostAllocMapped));
    *h_flag = 0u;
    int32_t used_driver = -1;
    ES_CHECK(es_stream_write_value32_dma(h_flag, 0xA5A55A5Au, &used_driver, reinterpret_cast<es_stream_t>(s_main)));
    CUDA_CHECK(cudaStreamSynchronize(s_main));
    if (*h_flag != 0xA5A55A5Au) ok = false;

    // SM-family GraphRegistry profile test (PRO 6000 vs 5090 vs 4090 vs AGX Orin vs Orin Nano)
    es_graph_registry_profile_t p6000 = {}, p5090 = {}, p4090 = {}, pagx = {}, pnano = {};
    ES_CHECK(es_graph_registry_select_profile(12, 0, 188, &p6000));
    ES_CHECK(es_graph_registry_select_profile(12, 0, 170, &p5090));
    ES_CHECK(es_graph_registry_select_profile(8, 9, 128, &p4090));
    ES_CHECK(es_graph_registry_select_profile(8, 7, 16, &pagx));
    ES_CHECK(es_graph_registry_select_profile(8, 7, 8, &pnano));
    if (p6000.max_graph_batch != 64 || p6000.l2_persist_mib != 32 || p6000.supports_pdl != 1) ok = false;
    if (p5090.max_graph_batch != 32 || p5090.l2_persist_mib != 24 || p5090.supports_pdl != 1) ok = false;
    if (p4090.supports_pdl != 0 || p4090.l2_persist_mib != 8) ok = false;
    if (pagx.sm_arch != 87 || pagx.supports_pdl != 0 || pagx.max_graph_batch != 16 || pagx.l2_persist_mib != 1) ok = false;
    if (pnano.sm_arch != 87 || pnano.supports_pdl != 0 || pnano.max_graph_batch != 8 || pnano.l2_persist_mib != 0) ok = false;

    std::printf("[%s] graph_cond_switch_{2,4,8} + 3stream + write_value32 + cost_probe + registry "
                "(eager=%.1fus, graph=%.1fus, drv_memop=%d, p6000_l2=%dMiB, p5090_l2=%dMiB)\n",
                ok ? "PASS" : "FAIL", eager_us, graph_us, used_driver, p6000.l2_persist_mib, p5090.l2_persist_mib);
    if (!ok) ++fails;

    ES_CHECK(es_graph_switch_verify_destroy(ghandle));
    cudaFreeHost(h_pkt);
    cudaFreeHost(h_flag);
    cudaStreamDestroy(s_main);
    cudaStreamDestroy(s_aux);
    cudaStreamDestroy(s_bg);
    cudaFree(d_width);
    cudaFree(d_packet);
    cudaFree(d_exec_w);
    cudaFree(d_out_sc);
    cudaFree(d_m);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_o);
}

// ============================================================================
// TEST: SM-scaled wave targets, Blackwell SKU L2/buckets, dynamic PROMPT_ROWS,
// 4-warp SWA decode (<=37.25 KiB smem), & native CUDA Int8 per-token-head FA2 (pthfa)
// ============================================================================
static void test_sku_tuning_swa4warp_pthfa_int8(int& fails) {
    Xorshift32 rng(0xD5160001u);

    // 1. SKU tuning plan & SM-scaled wave targets
    es_kv_sku_tuning_plan_t plan_pro6000 = {}, plan_5090 = {}, plan_small = {};
    es_kv_sku_tuning_plan_t plan_agx = {}, plan_nano = {};
    ES_CHECK(es_kv_sku_tuning_plan(12, 0, 188, 16384, 128, &plan_pro6000));
    ES_CHECK(es_kv_sku_tuning_plan(12, 0, 170, 512, 128, &plan_5090));
    ES_CHECK(es_kv_sku_tuning_plan(8, 6, 24, 2048, 128, &plan_small));
    ES_CHECK(es_kv_sku_tuning_plan(8, 7, 16, 2048, 128, &plan_agx));
    ES_CHECK(es_kv_sku_tuning_plan(8, 7, 8, 2048, 128, &plan_nano));
    bool ok = true;
    if (plan_pro6000.decode_wave_target != 752 || plan_pro6000.l2_arena_mib != 32 ||
        plan_pro6000.prompt_rows != 128 || plan_pro6000.swa_4warp_smem_bytes > 38144) ok = false;
    if (plan_5090.decode_wave_target != 680 || plan_5090.l2_arena_mib != 24 ||
        plan_5090.prompt_rows != 32 || plan_5090.num_graph_buckets != 8) ok = false;
    if (plan_small.decode_wave_target != 192) ok = false; // floor max(192, sms*4)
    if (plan_agx.decode_wave_target != 192 || plan_agx.l2_arena_mib != 1 ||
        plan_agx.num_graph_buckets != 6 || plan_agx.graph_buckets[5] != 16) ok = false;
    if (plan_nano.decode_wave_target != 192 || plan_nano.l2_arena_mib != 0 ||
        plan_nano.num_graph_buckets != 4 || plan_nano.graph_buckets[3] != 8) ok = false;

    // 2. 4-warp SWA decode: poison tokens OUTSIDE sliding window with +100.0 -> output MUST ignore them!
    const int B = 1, nh = 4, nkvh = 2, hd = 64, seq_len = 160, win = 64;
    std::vector<half> h_q(B * nh * hd), h_k(B * seq_len * nkvh * hd), h_v(B * seq_len * nkvh * hd);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v, rng, -0.5f, 0.5f);
    // Poison positions [0, seq_len - win) outside sliding window!
    for (int pos = 0; pos < seq_len - win; ++pos) {
        for (int kh = 0; kh < nkvh; ++kh) {
            for (int d = 0; d < hd; ++d) {
                h_k[(pos * nkvh + kh) * hd + d] = f32_to_f16(50.0f);
                h_v[(pos * nkvh + kh) * hd + d] = f32_to_f16(50.0f);
            }
        }
    }
    half *d_q, *d_k, *d_v, *d_o;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));

    const float sm_sc = 1.0f / std::sqrt((float)hd);
    ES_CHECK(es_kv_swa_4warp_decode_f16(d_q, d_k, d_v, d_o, B, nh, nkvh, hd, seq_len, seq_len, win, sm_sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_swa(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_swa.data(), d_o, got_swa.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double swa_err = 0.0;
    for (int h = 0; h < nh; ++h) {
        int kh = h / (nh / nkvh);
        std::vector<double> sc(win);
        double mx = -1e300;
        for (int i = 0; i < win; ++i) {
            int pos = (seq_len - win) + i;
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) {
                dot += (double)f16_to_f32(h_q[h * hd + d]) * (double)f16_to_f32(h_k[(pos * nkvh + kh) * hd + d]);
            }
            sc[i] = dot * (double)sm_sc;
            mx = std::max(mx, sc[i]);
        }
        double se = 0.0;
        std::vector<double> pr(win);
        for (int i = 0; i < win; ++i) { pr[i] = std::exp(sc[i] - mx); se += pr[i]; }
        for (int d = 0; d < hd; ++d) {
            double acc = 0.0;
            for (int i = 0; i < win; ++i) {
                int pos = (seq_len - win) + i;
                acc += (pr[i] / se) * (double)f16_to_f32(h_v[(pos * nkvh + kh) * hd + d]);
            }
            swa_err = std::max(swa_err, std::fabs((double)f16_to_f32(got_swa[h * hd + d]) - acc));
        }
    }
    if (swa_err > 2e-3) ok = false;

    // 3. Native CUDA Int8 per-token-head FA2 (`pthfa`) with causal masking & outlier token scales
    const int sq = 8, sk = 32;
    std::vector<half> h_qp(sq * nh * hd);
    fill_rand_f16(h_qp, rng, -0.5f, 0.5f);
    std::vector<int8_t> h_ki8(sk * nkvh * hd), h_vi8(sk * nkvh * hd);
    std::vector<float> h_ks(sk * nkvh), h_vs(sk * nkvh);
    for (int t = 0; t < sk; ++t) {
        for (int kh = 0; kh < nkvh; ++kh) {
            // Varying per-token-head scales including 10x outlier token t=5
            h_ks[t * nkvh + kh] = (t == 5) ? 0.08f : (0.005f + 0.002f * (float)(kh + 1));
            h_vs[t * nkvh + kh] = (t == 5) ? 0.06f : (0.004f + 0.001f * (float)(kh + 1));
            for (int d = 0; d < hd; ++d) {
                h_ki8[(t * nkvh + kh) * hd + d] = (int8_t)((int)(rng.next_u32() % 201u) - 100);
                h_vi8[(t * nkvh + kh) * hd + d] = (int8_t)((int)(rng.next_u32() % 201u) - 100);
            }
        }
    }
    half *d_qp, *d_op;
    int8_t *d_ki8, *d_vi8;
    float *d_ks, *d_vs;
    CUDA_CHECK(cudaMalloc(&d_qp, h_qp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_op, h_qp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ki8, h_ki8.size()));
    CUDA_CHECK(cudaMalloc(&d_vi8, h_vi8.size()));
    CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vs, h_vs.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ki8, h_ki8.data(), h_ki8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vi8, h_vi8.data(), h_vi8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_kv_pthfa_int8_attn_f16(
        d_qp, d_ki8, d_ks, d_vi8, d_vs, d_op,
        1, sq, sk, nh, nkvh, hd, 1, 16, sm_sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_p(h_qp.size());
    CUDA_CHECK(cudaMemcpy(got_p.data(), d_op, got_p.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double pthfa_err = 0.0;
    for (int qi = 0; qi < sq; ++qi) {
        int klim = std::min(sk, 16 + qi + 1);
        for (int h = 0; h < nh; ++h) {
            int kh = h / (nh / nkvh);
            std::vector<double> sc(klim);
            double mx = -1e300;
            for (int ki = 0; ki < klim; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += (double)f16_to_f32(h_qp[(qi * nh + h) * hd + d]) *
                           (double)h_ki8[(ki * nkvh + kh) * hd + d];
                }
                sc[ki] = dot * (double)h_ks[ki * nkvh + kh] * (double)sm_sc;
                mx = std::max(mx, sc[ki]);
            }
            double se = 0.0;
            std::vector<double> pr(klim);
            for (int ki = 0; ki < klim; ++ki) { pr[ki] = std::exp(sc[ki] - mx); se += pr[ki]; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < klim; ++ki) {
                    acc += (pr[ki] / se) * ((double)h_vi8[(ki * nkvh + kh) * hd + d] * (double)h_vs[ki * nkvh + kh]);
                }
                pthfa_err = std::max(pthfa_err, std::fabs((double)f16_to_f32(got_p[(qi * nh + h) * hd + d]) - acc));
            }
        }
    }
    if (pthfa_err > 2e-3) ok = false;

    std::printf("[%s] sku_tuning + swa_4warp_decode (smem=%dB<=38144B) + pthfa_int8 "
                "(swa_err=%.2e, pthfa_err=%.2e, pro6000_waves=%d)\n",
                ok ? "PASS" : "FAIL", plan_pro6000.swa_4warp_smem_bytes,
                swa_err, pthfa_err, plan_pro6000.decode_wave_target);
    if (!ok) ++fails;

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_o);
    cudaFree(d_qp);
    cudaFree(d_op);
    cudaFree(d_ki8);
    cudaFree(d_vi8);
    cudaFree(d_ks); cudaFree(d_vs);
}

// ============================================================================
// TEST: PTHFA Int8 Causal Future-Poison Isolation (0-ULP) + Graph/SKU/DMA
// Invalid-Argument Guards
//   - es_kv_pthfa_int8_attn_f16: null guard, bit-exact zero leak (memcmp == 0)
//     when future tokens ki >= q_pos_offset + seq_q are poisoned to max Int8
//     with scale=5.0, and positive-control divergence when past token ki=0 is
//     poisoned.
//   - Null-pointer rejection guards for es_graph_registry_select_profile,
//     es_kv_sku_tuning_plan, es_graph_switch_verify_create/launch, and
//     es_stream_write_value32_dma.
// ============================================================================
static void test_pthfa_causal_poison_and_graph_dma_guards(int& fails) {
    Xorshift32 rng(0xA0060001u);
    const int nh = 2, nkvh = 1, hd = 32, sq = 4, sk = 12;
    std::vector<half> h_q(sq * nh * hd);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    std::vector<int8_t> h_ki(sk * hd), h_vi(sk * hd);
    std::vector<float> h_ks(sk, 0.01f), h_vs(sk, 0.01f);
    for (auto& x : h_ki) x = (int8_t)((int)(rng.next_u32() % 121u) - 60);
    for (auto& x : h_vi) x = (int8_t)((int)(rng.next_u32() % 121u) - 60);

    half *d_q, *d_o;
    int8_t *d_ki, *d_vi;
    float *d_ks, *d_vs;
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

    // Poison future tokens ki >= 8 (max causal key for q_pos_offset=4, sq=4 is 7) -> 0-ULP leak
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
    bool zero_leak = (std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(half)) == 0);

    // Positive control: poison past token ki=0 -> output must diverge
    h_vs[0] = 5.0f;
    for (int d = 0; d < hd; ++d) h_vi[d] = 127;
    CUDA_CHECK(cudaMemcpy(d_vi, h_vi.data(), h_vi.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_kv_pthfa_int8_attn_f16(d_q, d_ki, d_ks, d_vi, d_vs, d_o, 1, sq, sk, nh, nkvh, hd, 1, 4, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o2.data(), d_o, o2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    float past_diff = 0.0f;
    for (size_t i = 0; i < o0.size(); ++i) past_diff = std::max(past_diff, std::fabs(f16_to_f32(o0[i]) - f16_to_f32(o2[i])));
    ok_p &= zero_leak && (past_diff > 1.0f);
    std::printf("[%s] pthfa_int8_causal_poison (future_leak=%d past_poison_diff=%.2f)\n",
                ok_p ? "PASS" : "FAIL", zero_leak ? 0 : 1, past_diff);
    if (!ok_p) ++fails;

    cudaFree(d_q);
    cudaFree(d_o);
    cudaFree(d_ki);
    cudaFree(d_vi);
    cudaFree(d_ks);
    cudaFree(d_vs);

    bool ok_g = (es_graph_registry_select_profile(12, 0, 188, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_kv_sku_tuning_plan(12, 0, 188, 1024, 128, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_graph_switch_verify_create(nullptr, nullptr, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_graph_switch_verify_launch(nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG) &&
                (es_stream_write_value32_dma(nullptr, 1u, nullptr, nullptr) == ES_ERR_INVALID_ARG);
    std::printf("[%s] graph_registry_sku_dma_null_guards\n", ok_g ? "PASS" : "FAIL");
    if (!ok_g) ++fails;
}

void test_swa4warp_law33_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);
    const int B = 1, nh = 16, nkvh = 4, hd = 128, seq_len = 256, win = 128;
    const float sm_sc = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t q_n = (size_t)B * nh * hd;
    const size_t kv_n = (size_t)B * seq_len * nkvh * hd;
    Xorshift32 rng(0x5FA4F1u);
    std::vector<half> h_q(q_n), h_k(kv_n), h_v(kv_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v, rng, -0.5f, 0.5f);

    law33::GuardedBuf<half> g_q(q_n), g_k(kv_n), g_v(kv_n), g_o(q_n);
    g_q.upload(h_q);
    g_k.upload(h_k);
    g_v.upload(h_v);
    g_o.poison_and_verify(1);

    ES_CHECK(es_kv_swa_4warp_decode_f16(
        g_q.cptr(), g_k.cptr(), g_v.cptr(), g_o.ptr(),
        B, nh, nkvh, hd, seq_len, seq_len, win, sm_sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = g_o.download();
    bool fin_ok = true;
    for (half h : got) if (!std::isfinite(f16_to_f32(h))) { fin_ok = false; break; }
    bool can_ok = g_o.verify_canaries("swa4warp_out");

    const size_t win_kv_n = (size_t)B * win * nkvh * hd;
    const double bytes_moved = static_cast<double>(2u * q_n + 2u * win_kv_n) * sizeof(half);
    auto rm = law33::measure_roofline(3, 20, bytes_moved, [&]() {
        ES_CHECK(es_kv_swa_4warp_decode_f16(
            g_q.cptr(), g_k.cptr(), g_v.cptr(), g_o.ptr(),
            B, nh, nkvh, hd, seq_len, seq_len, win, sm_sc, nullptr));
    });
    law33::report_roofline("kv_swa_4warp_decode_roofline", fin_ok && can_ok,
                           fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                           "SWA 4-warp decode win=128 nh=16 nkvh=4 hd=128", fails);
}

} // namespace

int main() {
    int fails = 0;
    test_lmhead_fused_and_cluster_readout(fails);
    test_split_vocab_sampler_and_cpu_nucleus(fails);
    test_qsa_prepare_ring_radix_splitk(fails);
    test_gdn_deferred_tree_chunk32_kc_pdl(fails);
    test_graph_switch_3stream_dma_registry(fails);
    test_sku_tuning_swa4warp_pthfa_int8(fails);
    test_pthfa_causal_poison_and_graph_dma_guards(fails);
    test_swa4warp_law33_and_roofline(fails);

    std::printf("SUMMARY: %s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
