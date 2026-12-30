// Scope: Trained QSA 4-token indexer compression and top-k scoring verification.
// Targets: es_qsa_indexer_compress_4tok_f16, es_qsa_indexer_score_topk_f16.
// Invariants: max_abs/max_err/rel_l2 vs CPU ref, deterministic tie-breaking, hot-page recency, sabotage flip.
#include "es_kernels/kv_cache.h"
#include "test_common.cuh"
#include <algorithm>
#include <numeric>
#include <utility>

extern "C" int es_qsa_indexer_compress_4tok_f16(
    void* dst_blocks_f16,
    const void* src_keys_f16,
    int num_tokens,
    int n_heads,
    int head_dim,
    int compress_ratio,
    es_stream_t stream);

extern "C" int es_qsa_indexer_score_topk_f16(
    int* out_block_ids,
    float* out_scores,
    int* hot_page_recency,
    const void* q_idx_f16,
    const void* k_blocks_f16,
    const void* head_weights_f16,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    int page_blocks,
    int token_pos,
    es_stream_t stream);

namespace es_internal {
cudaError_t launch_qsa_indexer_compress_4tok_f16(
    cudaStream_t stream,
    half* dst_blocks,
    const half* src_keys,
    int num_blocks,
    int src_rows,
    int n_heads,
    int head_dim,
    int compress_ratio);
} // namespace es_internal

namespace {

static std::vector<double> cpu_ref_scores_fp64(
    const std::vector<half>& q_idx,
    const std::vector<half>& k_blocks,
    const std::vector<half>* head_weights,
    int num_blocks,
    int n_heads,
    int head_dim)
{
    std::vector<double> scores(num_blocks, 0.0);
    for (int b = 0; b < num_blocks; ++b) {
        double acc = 0.0;
        for (int h = 0; h < n_heads; ++h) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double qv = (double)f16_to_f32(q_idx[(size_t)h * head_dim + d]);
                double kv = (double)f16_to_f32(k_blocks[((size_t)b * n_heads + h) * head_dim + d]);
                dot += qv * kv;
            }
            double relu = (dot > 0.0) ? dot : 0.0;
            double w = head_weights ? (double)f16_to_f32((*head_weights)[h]) : 1.0;
            acc += w * relu;
        }
        scores[b] = acc;
    }
    return scores;
}

static std::vector<float> cpu_ref_scores_fp32(
    const std::vector<half>& q_idx,
    const std::vector<half>& k_blocks,
    const std::vector<half>* head_weights,
    int num_blocks,
    int n_heads,
    int head_dim)
{
    std::vector<float> scores(num_blocks, 0.0f);
    for (int b = 0; b < num_blocks; ++b) {
        float acc = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float qv = f16_to_f32(q_idx[(size_t)h * head_dim + d]);
                float kv = f16_to_f32(k_blocks[((size_t)b * n_heads + h) * head_dim + d]);
                dot += qv * kv;
            }
            float relu = (dot > 0.0f) ? dot : 0.0f;
            float w = head_weights ? f16_to_f32((*head_weights)[h]) : 1.0f;
            acc += w * relu;
        }
        scores[b] = acc;
    }
    return scores;
}

static void test_compress_4tok(int& fail_count) {
    const int num_tokens = 2048;
    const int n_heads = 4;
    const int head_dim = 128;
    const int cr = 4;
    const int num_blocks = num_tokens / cr;

    Xorshift32 rng(0x51A001u);
    std::vector<half> h_src((size_t)num_tokens * n_heads * head_dim);
    fill_rand_f16(h_src, rng, -2.0f, 2.0f);

    std::vector<float> ref_f32((size_t)num_blocks * n_heads * head_dim, 0.0f);
    for (int b = 0; b < num_blocks; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                double sum = 0.0;
                for (int t = 0; t < cr; ++t) {
                    int tok = b * cr + t;
                    sum += (double)f16_to_f32(h_src[((size_t)tok * n_heads + h) * head_dim + d]);
                }
                ref_f32[((size_t)b * n_heads + h) * head_dim + d] = (float)(sum / (double)cr);
            }
        }
    }

    half* d_src = nullptr;
    half* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, h_src.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dst, ref_f32.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        int rc = es_qsa_indexer_compress_4tok_f16(d_dst, d_src, num_tokens, n_heads, head_dim, cr, nullptr);
        if (rc != 0) {
            std::fprintf(stderr, "es_qsa_indexer_compress_4tok_f16 failed: rc=%d\n", rc);
            std::exit(1);
        }
    }, 2, 10);

    std::vector<half> h_dst(ref_f32.size());
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats st = compute_err_f16(h_dst.data(), ref_f32.data(), h_dst.size());
    bool pass = (st.max_abs < 2e-3f);
    report_case("qsa_indexer_compress_4tok_f16", pass, st.max_abs, st.rel_l2, us,
                (double)(h_src.size() + h_dst.size()) * sizeof(half),
                (double)h_src.size(), fail_count);
    std::printf("\n");

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
}

static void test_score_topk_distinct(int& fail_count) {
    const int num_blocks = 1536;
    const int n_heads = 4;
    const int head_dim = 128;
    const int top_k = 128;

    Xorshift32 rng(0x51A002u);
    std::vector<half> h_q((size_t)n_heads * head_dim);
    std::vector<half> h_k((size_t)num_blocks * n_heads * head_dim);
    std::vector<half> h_w(n_heads);
    fill_rand_f16(h_q, rng, -1.0f, 1.0f);
    fill_rand_f16(h_k, rng, -1.0f, 1.0f);
    fill_rand_f16(h_w, rng, 0.25f, 1.75f);

    auto ref_fp64 = cpu_ref_scores_fp64(h_q, h_k, &h_w, num_blocks, n_heads, head_dim);
    std::vector<int> order(num_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (ref_fp64[a] != ref_fp64[b]) return ref_fp64[a] > ref_fp64[b];
        return a < b;
    });

    half *d_q = nullptr, *d_k = nullptr, *d_w = nullptr;
    int* d_ids = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, top_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        int rc = es_qsa_indexer_score_topk_f16(
            d_ids, d_scores, nullptr, d_q, d_k, d_w,
            num_blocks, n_heads, head_dim, top_k, 0, 0, nullptr);
        if (rc != 0) {
            std::fprintf(stderr, "es_qsa_indexer_score_topk_f16 failed: rc=%d\n", rc);
            std::exit(1);
        }
    }, 2, 10);

    std::vector<int> h_ids(top_k);
    std::vector<float> h_scores(top_k);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, top_k * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, top_k * sizeof(float), cudaMemcpyDeviceToHost));

    int id_mismatches = 0;
    float max_score_err = 0.0f;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < top_k; ++i) {
        if (h_ids[i] != order[i]) ++id_mismatches;
        float ref_s = (float)ref_fp64[order[i]];
        float d = std::fabs(h_scores[i] - ref_s);
        if (d > max_score_err) max_score_err = d;
        num += (double)d * (double)d;
        den += (double)ref_s * (double)ref_s;
    }
    float rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    bool pass = (id_mismatches == 0 && max_score_err < 1e-3f);
    report_case("qsa_indexer_score_topk_distinct", pass, max_score_err, rel_l2, us,
                (double)(h_k.size() + h_q.size()) * sizeof(half),
                2.0 * (double)num_blocks * n_heads * head_dim, fail_count);
    std::printf("  id_mismatches=%d\n", id_mismatches);

    // Also verify head_weights_f16 == NULL (implicit 1.0f weight) and num_blocks < top_k.
    const int small_blocks = 37;
    auto ref_nullw = cpu_ref_scores_fp64(h_q, h_k, nullptr, small_blocks, n_heads, head_dim);
    std::vector<int> small_order(small_blocks);
    std::iota(small_order.begin(), small_order.end(), 0);
    std::sort(small_order.begin(), small_order.end(), [&](int a, int b) {
        if (ref_nullw[a] != ref_nullw[b]) return ref_nullw[a] > ref_nullw[b];
        return a < b;
    });
    int rc_nw = es_qsa_indexer_score_topk_f16(
        d_ids, d_scores, nullptr, d_q, d_k, nullptr,
        small_blocks, n_heads, head_dim, top_k, 0, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, small_blocks * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, small_blocks * sizeof(float), cudaMemcpyDeviceToHost));
    int nw_mismatches = (rc_nw != 0) ? 1 : 0;
    float nw_max_err = 0.0f;
    for (int i = 0; i < small_blocks; ++i) {
        if (h_ids[i] != small_order[i]) ++nw_mismatches;
        float d = std::fabs(h_scores[i] - (float)ref_nullw[small_order[i]]);
        if (d > nw_max_err) nw_max_err = d;
    }
    bool nw_pass = (nw_mismatches == 0 && nw_max_err < 1e-3f);
    report_case("qsa_indexer_score_topk_nullw_small", nw_pass, nw_max_err, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    std::printf("  id_mismatches=%d\n", nw_mismatches);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_scores));
}

static void test_tie_breaking_and_hot_page_recency(int& fail_count) {
    const int num_blocks = 1280; // spans 3 bitonic chunks (0..511, 512..1023, 1024..1279)
    const int n_heads = 4;
    const int head_dim = 128;
    const int top_k = 64;
    const int page_blocks = 64;
    const int num_pages = (num_blocks + page_blocks - 1) / page_blocks;

    // Build deterministic query = all +1.0f, head weights = [1.0, 0.5, 0.25, 0.75]
    std::vector<half> h_q((size_t)n_heads * head_dim, f32_to_f16(1.0f));
    std::vector<half> h_w = {f32_to_f16(1.0f), f32_to_f16(0.5f), f32_to_f16(0.25f), f32_to_f16(0.75f)};
    std::vector<half> h_k((size_t)num_blocks * n_heads * head_dim, f32_to_f16(-0.5f)); // default negative -> ReLU=0

    // Assign exact quantized score tiers so many blocks tie across chunk boundaries:
    // Tier A (highest): 12 blocks across all 3 chunks -> all must appear first, strictly ascending by block ID.
    // Tier B (second):  80 blocks across all 3 chunks -> lowest 52 IDs must fill slots 12..63, strictly ascending!
    auto set_block_const = [&](int b, float val) {
        half hv = f32_to_f16(val);
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                h_k[((size_t)b * n_heads + h) * head_dim + d] = hv;
            }
        }
    };

    const int tier_a_ids[] = {1200, 1025, 900, 515, 512, 400, 256, 128, 64, 19, 7, 2};
    for (int id : tier_a_ids) set_block_const(id, 0.5f);

    for (int i = 0; i < 80; ++i) {
        int id = 3 + i * 15; // spans 3 .. 1188 across all 3 chunks
        if (id < num_blocks) {
            bool is_a = false;
            for (int aid : tier_a_ids) if (aid == id) is_a = true;
            if (!is_a) set_block_const(id, 0.25f);
        }
    }

    auto ref_fp32 = cpu_ref_scores_fp32(h_q, h_k, &h_w, num_blocks, n_heads, head_dim);
    std::vector<int> order(num_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (ref_fp32[a] != ref_fp32[b]) return ref_fp32[a] > ref_fp32[b];
        return a < b;
    });

    // Prepare pre-existing hot_page_recency bitmap with mixed values (<, ==, > token_pos)
    std::vector<int> h_recency_init(num_pages, -1);
    h_recency_init[0] = 5000; // already newer than token_pos=4096 -> must remain 5000
    h_recency_init[2] = 1024; // older than token_pos=4096 -> if touched, must become 4096
    h_recency_init[5] = 4096; // equal

    const int token_pos_1 = 4096;
    const int token_pos_2 = 4607; // simulating prefill-tail warm-up over last 512 prompt tokens

    std::vector<int> ref_recency = h_recency_init;
    for (int i = 0; i < top_k; ++i) {
        int pg = order[i] / page_blocks;
        ref_recency[pg] = std::max(ref_recency[pg], token_pos_1);
    }
    for (int i = 0; i < top_k; ++i) {
        int pg = order[i] / page_blocks;
        ref_recency[pg] = std::max(ref_recency[pg], token_pos_2);
    }

    half *d_q = nullptr, *d_k = nullptr, *d_w = nullptr;
    int *d_ids = nullptr, *d_recency = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_recency, num_pages * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_recency, h_recency_init.data(), num_pages * sizeof(int), cudaMemcpyHostToDevice));

    int rc1 = es_qsa_indexer_score_topk_f16(
        d_ids, d_scores, d_recency, d_q, d_k, d_w,
        num_blocks, n_heads, head_dim, top_k, page_blocks, token_pos_1, nullptr);
    int rc2 = es_qsa_indexer_score_topk_f16(
        d_ids, d_scores, d_recency, d_q, d_k, d_w,
        num_blocks, n_heads, head_dim, top_k, page_blocks, token_pos_2, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_ids(top_k);
    std::vector<float> h_scores(top_k);
    std::vector<int> h_recency(num_pages);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, top_k * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, top_k * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_recency.data(), d_recency, num_pages * sizeof(int), cudaMemcpyDeviceToHost));

    int tie_mismatches = (rc1 != 0 || rc2 != 0) ? 1 : 0;
    float max_err = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        if (h_ids[i] != order[i]) ++tie_mismatches;
        float d = std::fabs(h_scores[i] - ref_fp32[order[i]]);
        if (d > max_err) max_err = d;
    }
    bool tie_pass = (tie_mismatches == 0 && max_err < 1e-4f);
    report_case("qsa_indexer_tiebreak_lowest_block_id", tie_pass, max_err, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    std::printf("  tie_mismatches=%d\n", tie_mismatches);

    int recency_mismatches = 0;
    for (int p = 0; p < num_pages; ++p) {
        if (h_recency[p] != ref_recency[p]) {
            ++recency_mismatches;
            std::fprintf(stderr, "  recency mismatch page=%d got=%d ref=%d\n", p, h_recency[p], ref_recency[p]);
        }
    }
    bool rec_pass = (recency_mismatches == 0);
    report_case("qsa_indexer_hot_page_recency", rec_pass, (float)recency_mismatches, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    std::printf("  recency_mismatches=%d\n", recency_mismatches);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_recency));
}

// ============================================================================
// Sabotage Proof: Compress 4-Token + Score Top-K Ranking Flip
//   Verifies that es_qsa_indexer_compress_4tok_f16 + score_topk_f16 rank the
//   planted dominant block 2 first (ntok=16, nh=2, hd=16, cr=4), and boosting
//   block 0 to 5.0 flips the returned top-1 block ID from 2 to 0.
// ============================================================================
static void test_compress_score_sabotage_flip(int& fail_count) {
    const int ntok = 16, nh = 2, hd = 16, cr = 4, nblk = ntok / cr;
    std::vector<half> h_sk(ntok * nh * hd, f32_to_f16(0.1f));
    std::vector<half> h_qi(nh * hd, f32_to_f16(1.0f));
    std::vector<half> h_hw(nh, f32_to_f16(1.0f));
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

    report_case("qsa_indexer_compress+score_sab_flip", ok_qsa, (b0 == 2 && b1 == 0) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    std::printf("  top1_flip=%d->%d\n", b0, b1);

    cudaFree(d_sk);
    cudaFree(d_bk);
    cudaFree(d_qi);
    cudaFree(d_hw);
    cudaFree(d_bid);
    cudaFree(d_sc);
    cudaFree(d_rec);
}

static void test_compress_poison_and_roofline(int& fail_count) {
    const int ntok = 1024, nh = 8, hd = 128, cr = 4, nblk = ntok / cr;
    std::vector<half> h_sk((size_t)ntok * nh * hd);
    Xorshift32 rng(0x705A128u);
    fill_rand_f16(h_sk, rng, -0.5f, 0.5f);

    law33::GuardedBuf<half> g_sk(h_sk.size());
    law33::GuardedBuf<half> g_bk((size_t)nblk * nh * hd);
    g_sk.upload(h_sk);
    g_bk.poison_and_verify(0x1);

    const bool rc_ok = (es_qsa_indexer_compress_4tok_f16(g_bk.ptr(), g_sk.cptr(), ntok, nh, hd, cr, nullptr) == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool canary_ok = g_sk.verify_canaries("qsa_compress_sk") && g_bk.verify_canaries("qsa_compress_bk");
    std::vector<half> h_bk = g_bk.download();
    bool finite_ok = true;
    for (half v : h_bk) {
        if (!std::isfinite(f16_to_f32(v))) { finite_ok = false; break; }
    }
    report_case("qsa_compress_nan_poison_and_canaries", rc_ok && canary_ok && finite_ok,
                (rc_ok && canary_ok && finite_ok) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);

    const double bytes_moved = (double)(h_sk.size() + h_bk.size()) * sizeof(half);
    const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, [&]() {
        if (es_qsa_indexer_compress_4tok_f16(g_bk.ptr(), g_sk.cptr(), ntok, nh, hd, cr, nullptr) != 0) {
            std::fprintf(stderr, "FATAL: qsa_indexer_compress_4tok_f16 failed during roofline\n");
            std::exit(1);
        }
    });
    law33::report_roofline("qsa_compress_4tok_ntok1024", rm.ms > 0.0 && rm.gbs > 0.0,
                           0.0, 0.0, rm, "mem-bound 4tok pool", fail_count);
    law33::run_canary_self_test(fail_count);
}

static void test_cert_screen_exact_1024(int& fail_count) {
    const int num_blocks = 1024;
    const int n_heads = 4;
    const int head_dim = 128;
    const int top_k = 64;

    Xorshift32 rng(0xCE471024u);
    std::vector<half> h_q((size_t)n_heads * head_dim, f32_to_f16(1.0f));
    std::vector<half> h_k((size_t)num_blocks * n_heads * head_dim);
    std::vector<half> h_w = {f32_to_f16(1.0f), f32_to_f16(0.5f), f32_to_f16(1.5f), f32_to_f16(0.75f)};
    // First 512 blocks strictly negative (prunable by cert screen),
    // next 256 mixed-sign, last 256 positive.
    for (int b = 0; b < num_blocks; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                float r = (float)(rng.next_u32() & 0xFFFFu) / 65535.0f;
                float v = (b < 512) ? -(0.1f + 0.9f * r)
                        : (b < 768) ? (-1.0f + 2.0f * r)
                                    : (0.05f + 0.95f * r);
                h_k[((size_t)b * n_heads + h) * head_dim + d] = f32_to_f16(v);
            }
        }
    }
    auto ref_fp64 = cpu_ref_scores_fp64(h_q, h_k, &h_w, num_blocks, n_heads, head_dim);
    std::vector<int> order(num_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (ref_fp64[a] != ref_fp64[b]) return ref_fp64[a] > ref_fp64[b];
        return a < b;
    });

    half *d_q = nullptr, *d_k = nullptr, *d_w = nullptr;
    int* d_ids = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scores, top_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    int rc = es_qsa_indexer_score_topk_f16(
        d_ids, d_scores, nullptr, d_q, d_k, d_w,
        num_blocks, n_heads, head_dim, top_k, 0, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> h_ids(top_k);
    std::vector<float> h_scores(top_k);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, top_k * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, top_k * sizeof(float), cudaMemcpyDeviceToHost));
    int mismatches = (rc != 0) ? 1 : 0;
    float max_err = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        if (h_ids[i] != order[i]) ++mismatches;
        float d = std::fabs(h_scores[i] - (float)ref_fp64[order[i]]);
        if (d > max_err) max_err = d;
    }
    report_case("qsa_cert_screen_exact_1024", mismatches == 0 && max_err < 1e-3f,
                max_err, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    std::printf("  mismatches=%d\n", mismatches);

    // Non-finite query guard: +Inf q_idx must NOT be pruned (must propagate +Inf score).
    std::vector<half> h_q_inf = h_q;
    h_q_inf[0] = __ushort_as_half(0x7C00u);  // +Inf in FP16
    CUDA_CHECK(cudaMemcpy(d_q, h_q_inf.data(), h_q_inf.size() * sizeof(half), cudaMemcpyHostToDevice));
    int rc_inf = es_qsa_indexer_score_topk_f16(
        d_ids, d_scores, nullptr, d_q, d_k, d_w,
        num_blocks, n_heads, head_dim, top_k, 0, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, top_k * sizeof(float), cudaMemcpyDeviceToHost));
    const float inf_top0 = h_scores[0];
    bool inf_ok = (rc_inf == 0) && std::isinf(inf_top0) && (inf_top0 > 0.0f);

    // NaN query guard: verify NaN in head 0 matches exact CPU FP32 oracle (fmaxf(0, NaN)==0,
    // heads 1..3 remain active so positive blocks 768..1023 are NOT pruned to 0.0).
    std::vector<half> h_q_nan = h_q;
    h_q_nan[0] = __ushort_as_half(0x7E00u);
    auto nan_ref_scores = cpu_ref_scores_fp32(h_q_nan, h_k, &h_w, num_blocks, n_heads, head_dim);
    std::vector<int> nan_order(num_blocks);
    std::iota(nan_order.begin(), nan_order.end(), 0);
    std::sort(nan_order.begin(), nan_order.end(), [&](int a, int b) {
        if (nan_ref_scores[a] != nan_ref_scores[b]) return nan_ref_scores[a] > nan_ref_scores[b];
        return a < b;
    });
    CUDA_CHECK(cudaMemcpy(d_q, h_q_nan.data(), h_q_nan.size() * sizeof(half), cudaMemcpyHostToDevice));
    int rc_nan = es_qsa_indexer_score_topk_f16(
        d_ids, d_scores, nullptr, d_q, d_k, d_w,
        num_blocks, n_heads, head_dim, top_k, 0, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, top_k * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, top_k * sizeof(float), cudaMemcpyDeviceToHost));
    float nan_max_err = 0.0f;
    int nan_id_mismatches = 0;
    for (int i = 0; i < top_k; ++i) {
        if (h_ids[i] != nan_order[i]) ++nan_id_mismatches;
        float d = std::fabs(h_scores[i] - nan_ref_scores[nan_order[i]]);
        if (d > nan_max_err) nan_max_err = d;
    }
    bool nan_ok = (rc_nan == 0) && inf_ok && (nan_id_mismatches == 0) &&
                  (nan_max_err < 1e-3f) && (h_scores[0] > 100.0f);
    report_case("qsa_cert_screen_nan_q_guard", nan_ok, nan_ok ? nan_max_err : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    std::printf("  inf_top0=%s nan_top0=%.4f nan_ref0=%.4f id_mismatches=%d\n",
                std::isinf(inf_top0) ? "+Inf" : "FINITE", h_scores[0],
                nan_ref_scores[nan_order[0]], nan_id_mismatches);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_scores));
}

static void run_nan_sort_subcase(
    const char* name,
    int num_blocks,
    int finite_count,
    const std::vector<int>& nan_ids,
    int expected_neg_inf_in_topk,
    int& fail_count)
{
    const int n_heads = 4;
    const int head_dim = 128;
    const int top_k = 64;
    const int k_out = (top_k < num_blocks) ? top_k : num_blocks;

    std::vector<half> h_q((size_t)n_heads * head_dim, f32_to_f16(1.0f));
    // Opposite-signed weights on heads 0 & 1 produce (+Inf) + (-Inf) = NaN when both keys are +Inf.
    std::vector<half> h_w = {f32_to_f16(1.0f), f32_to_f16(-1.0f), f32_to_f16(0.5f), f32_to_f16(0.25f)};
    std::vector<half> h_k((size_t)num_blocks * n_heads * head_dim, f32_to_f16(-0.25f));

    auto set_block = [&](int b, float v) {
        half hv = f32_to_f16(v);
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                h_k[((size_t)b * n_heads + h) * head_dim + d] = hv;
            }
        }
    };
    const int step = (num_blocks > finite_count * 15) ? 15 : 1;
    for (int i = 0; i < finite_count; ++i) {
        const int bid = (step == 15) ? (5 + i * 15) : (i + 2);
        if (bid < num_blocks) {
            set_block(bid, 0.05f + 0.005f * (float)i);
        }
    }
    const half pos_inf = __ushort_as_half(0x7C00u);
    for (int bid : nan_ids) {
        h_k[((size_t)bid * n_heads + 0) * head_dim] = pos_inf;
        h_k[((size_t)bid * n_heads + 1) * head_dim] = pos_inf;
    }

    auto ref_scores = cpu_ref_scores_fp32(h_q, h_k, &h_w, num_blocks, n_heads, head_dim);
    for (float& s : ref_scores) {
        if (std::isnan(s)) s = -INFINITY;
    }
    std::vector<int> order(num_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (ref_scores[a] != ref_scores[b]) return ref_scores[a] > ref_scores[b];
        return a < b;
    });

    law33::GuardedBuf<half> d_q(h_q.size());
    law33::GuardedBuf<half> d_k(h_k.size());
    law33::GuardedBuf<half> d_w(h_w.size());
    law33::GuardedBuf<int> d_ids(top_k);
    law33::GuardedBuf<float> d_scores(top_k);
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_w.upload(h_w);
    d_ids.poison_and_verify();
    d_scores.poison_and_verify();

    int rc = es_qsa_indexer_score_topk_f16(
        d_ids.ptr(), d_scores.ptr(), nullptr, d_q.cptr(), d_k.cptr(), d_w.cptr(),
        num_blocks, n_heads, head_dim, top_k, 0, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto h_ids = d_ids.download();
    const auto h_scores = d_scores.download();
    const bool canary_ok = d_ids.verify_canaries("qsa_nan_ids") && d_scores.verify_canaries("qsa_nan_scores");
    int mism = (rc != 0) ? 1 : 0;
    int nan_out = 0;
    int neg_inf_seen = 0;
    float max_err = 0.0f;
    for (int i = 0; i < k_out; ++i) {
        if (std::isnan(h_scores[i])) ++nan_out;
        if (h_ids[i] != order[i]) ++mism;
        const float ref_s = ref_scores[order[i]];
        if (std::isinf(h_scores[i]) || std::isinf(ref_s)) {
            if (!(std::isinf(h_scores[i]) && std::isinf(ref_s) &&
                  std::signbit(h_scores[i]) == std::signbit(ref_s))) {
                ++mism;
            } else if (h_scores[i] < 0.0f) {
                ++neg_inf_seen;
            }
        } else {
            const float d = std::fabs(h_scores[i] - ref_s);
            if (d > max_err) max_err = d;
        }
    }
    const bool ok = canary_ok && mism == 0 && nan_out == 0 &&
                    neg_inf_seen == expected_neg_inf_in_topk && max_err < 1e-3f;
    report_case(name, ok, (float)(mism + nan_out), max_err, 0.0f, 0.0, 0.0, fail_count);
}

static void test_score_topk_nan_strict_weak_order(int& fail_count) {
    run_nan_sort_subcase(
        "qsa_indexer_nan_sort_strict_weak_order",
        1280, 80, {1, 17, 300, 512, 700, 1023, 1024, 1200}, 0, fail_count);
    // Fewer than top_k blocks so sanitized -INFINITY entries land directly in top-k output.
    run_nan_sort_subcase(
        "qsa_indexer_nan_sort_neginf_in_topk",
        56, 40, {0, 1, 15, 22, 33, 44, 50, 55}, 8, fail_count);
}

static void test_compress_direct_bounds_and_zero_fill(int& fail_count) {
    const int n_heads = 4;
    const int head_dim = 128;
    const int cr = 4;
    const int num_blocks = 4;
    const int src_rows = 7; // block 0: full 4 rows, block 1: partial 3 rows, blocks 2..3: out-of-range zero-fill
    const size_t tok_stride = (size_t)n_heads * head_dim;

    Xorshift32 rng(0x51A007u);
    std::vector<half> h_src((size_t)src_rows * tok_stride);
    fill_rand_f16(h_src, rng, -2.0f, 2.0f);
    std::vector<float> ref((size_t)num_blocks * tok_stride, 0.0f);
    for (int b = 0; b < num_blocks; ++b) {
        const int base = b * cr;
        if (base >= src_rows) continue;
        const int t_lim = std::min(cr, src_rows - base);
        for (size_t rem = 0; rem < tok_stride; ++rem) {
            double sum = 0.0;
            for (int t = 0; t < t_lim; ++t) {
                sum += (double)f16_to_f32(h_src[(size_t)(base + t) * tok_stride + rem]);
            }
            ref[(size_t)b * tok_stride + rem] = (float)(sum / (double)t_lim);
        }
    }

    law33::GuardedBuf<half> g_src(h_src.size());
    law33::GuardedBuf<half> g_dst(ref.size());
    g_src.upload(h_src);
    g_dst.poison_and_verify(0x5);
    cudaError_t err1 = es_internal::launch_qsa_indexer_compress_4tok_f16(
        nullptr, g_dst.ptr(), g_src.cptr(), num_blocks, src_rows, n_heads, head_dim, cr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool can1 = g_src.verify_canaries("qsa_cmp_direct_src") && g_dst.verify_canaries("qsa_cmp_direct_dst");
    const auto h_dst1 = g_dst.download();
    ErrStats st1 = compute_err_f16(h_dst1.data(), ref.data(), h_dst1.size());
    int tail_nz1 = 0;
    for (size_t i = 2 * tok_stride; i < h_dst1.size(); ++i) {
        if (__half_as_ushort(h_dst1[i]) != 0u) ++tail_nz1;
    }

    // src_rows == 0 must zero-fill all dst_blocks instead of leaving stale poisoned bytes.
    g_dst.poison_and_verify(0x6);
    cudaError_t err0 = es_internal::launch_qsa_indexer_compress_4tok_f16(
        nullptr, g_dst.ptr(), nullptr, num_blocks, 0, n_heads, head_dim, cr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool can0 = g_dst.verify_canaries("qsa_cmp_zero_dst");
    const auto h_dst0 = g_dst.download();
    int stale_nz0 = 0;
    for (half v : h_dst0) {
        if (__half_as_ushort(v) != 0u) ++stale_nz0;
    }

    const bool ok = (err1 == cudaSuccess) && (err0 == cudaSuccess) && can1 && can0 &&
                    (st1.max_abs < 2e-3f) && (tail_nz1 == 0) && (stale_nz0 == 0);
    report_case("qsa_indexer_compress_partial_and_zero_src", ok,
                std::max(st1.max_abs, (float)(tail_nz1 + stale_nz0)), st1.rel_l2, 0.0f, 0.0, 0.0, fail_count);
}

static void test_compress_non_multiple_src_rows_canary(int& fail_count) {
    const int num_tokens = 2051; // non-multiple of compress_ratio=4
    const int n_heads = 4;
    const int head_dim = 128;
    const int cr = 4;
    const int num_blocks = num_tokens / cr;

    Xorshift32 rng(0x51A2051u);
    std::vector<half> h_src((size_t)num_tokens * n_heads * head_dim);
    fill_rand_f16(h_src, rng, -2.0f, 2.0f);
    std::vector<float> ref((size_t)num_blocks * n_heads * head_dim, 0.0f);
    for (int b = 0; b < num_blocks; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                double sum = 0.0;
                for (int t = 0; t < cr; ++t) {
                    sum += (double)f16_to_f32(h_src[((size_t)(b * cr + t) * n_heads + h) * head_dim + d]);
                }
                ref[((size_t)b * n_heads + h) * head_dim + d] = (float)(sum / (double)cr);
            }
        }
    }

    law33::GuardedBuf<half> g_src(h_src.size()), g_dst(ref.size());
    g_src.upload(h_src);
    g_dst.poison_and_verify(0x2);
    int rc = es_qsa_indexer_compress_4tok_f16(g_dst.ptr(), g_src.cptr(), num_tokens, n_heads, head_dim, cr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool canary_ok = g_src.verify_canaries("qsa_cmp_tail_src") && g_dst.verify_canaries("qsa_cmp_tail_dst");
    const auto h_dst = g_dst.download();
    ErrStats st = compute_err_f16(h_dst.data(), ref.data(), h_dst.size());
    const bool ok = (rc == 0) && canary_ok && (st.max_abs < 2e-3f);
    report_case("qsa_indexer_compress_src_rows_bound_canary", ok, st.max_abs, st.rel_l2, 0.0f, 0.0, 0.0, fail_count);
}

} // namespace

int main(int argc, char** argv) {
    (void)parse_test_args(argc, argv);
    int fail_count = 0;
    test_compress_4tok(fail_count);
    test_score_topk_distinct(fail_count);
    test_tie_breaking_and_hot_page_recency(fail_count);
    test_compress_score_sabotage_flip(fail_count);
    test_compress_poison_and_roofline(fail_count);
    test_cert_screen_exact_1024(fail_count);
    test_score_topk_nan_strict_weak_order(fail_count);
    test_compress_non_multiple_src_rows_canary(fail_count);
    test_compress_direct_bounds_and_zero_fill(fail_count);
    std::printf("SUMMARY: %s (failures=%d)\n", fail_count == 0 ? "ALL PASS" : "FAILED", fail_count);
    return fail_count == 0 ? 0 : 1;
}
