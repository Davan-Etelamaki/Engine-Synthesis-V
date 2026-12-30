// Scope: 8-pillar soundness proof for es_kv_kdtree_dual_bound_prune_f32 (H58) & fpcube cum_and (H68).
// Targets: es_kv_kdtree_dual_bound_prune_f32, es_kv_cert::fpcube_* (directed-rounding __dadd_ru/__dmul_ru + cum_and).
// Invariants: 0 false prunes vs unpruned CPU FP64 oracle across 1e6..1e12, NaN/Inf/subnormal/negative/partial-warp,
//   Law 33 NaN poison + 256B OOB canaries, eval-reduction + CUDA-event speedup/roofline, and sabotage mutants.
// Roofline: latency-bound best-first tree traversal & bandwidth-bound fpcube plane screen (< 128 MiB VRAM).
#include "es_kernels/kv_cache.h"
#include "kv/index_photon/kv_cert_screen_internal.cuh"
#include "test_common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {

static int g_failures = 0;

#define REQUIRE(cond, msg, ...)                                                \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n",                    \
                         __FILE__, __LINE__, ##__VA_ARGS__);                   \
            ++g_failures;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

struct KdTree {
    std::vector<float> centroids;
    std::vector<double> radii;
    std::vector<float> aabb_min;
    std::vector<float> aabb_max;
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<int32_t> leaf_offset;
    std::vector<int32_t> leaf_count;
    std::vector<int32_t> leaf_row_ids;
    int32_t num_nodes = 0;
};

static int32_t build_node(
    KdTree& tree,
    const std::vector<float>& keys,
    std::vector<int32_t>& idxs,
    int32_t begin,
    int32_t end,
    int32_t dim,
    int32_t leaf_cap)
{
    const int32_t nid = tree.num_nodes++;
    tree.centroids.resize(static_cast<size_t>(tree.num_nodes) * dim, 0.0f);
    tree.radii.resize(tree.num_nodes, 0.0);
    tree.aabb_min.resize(static_cast<size_t>(tree.num_nodes) * dim, FLT_MAX);
    tree.aabb_max.resize(static_cast<size_t>(tree.num_nodes) * dim, -FLT_MAX);
    tree.left.push_back(-1);
    tree.right.push_back(-1);
    tree.leaf_offset.push_back(0);
    tree.leaf_count.push_back(0);

    const int32_t cnt = end - begin;
    std::vector<double> c_sum(dim, 0.0);
    for (int32_t p = begin; p < end; ++p) {
        const float* row = keys.data() + static_cast<size_t>(idxs[p]) * dim;
        for (int32_t j = 0; j < dim; ++j) {
            const float v = row[j];
            c_sum[j] += static_cast<double>(v);
            float& mn = tree.aabb_min[static_cast<size_t>(nid) * dim + j];
            float& mx = tree.aabb_max[static_cast<size_t>(nid) * dim + j];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    for (int32_t j = 0; j < dim; ++j) {
        tree.centroids[static_cast<size_t>(nid) * dim + j] = static_cast<float>(c_sum[j] / cnt);
    }
    double max_rad = 0.0;
    for (int32_t p = begin; p < end; ++p) {
        const float* row = keys.data() + static_cast<size_t>(idxs[p]) * dim;
        double d2 = 0.0;
        for (int32_t j = 0; j < dim; ++j) {
            const double diff = static_cast<double>(row[j]) -
                                static_cast<double>(tree.centroids[static_cast<size_t>(nid) * dim + j]);
            d2 += diff * diff;
        }
        const double r = std::sqrt(d2);
        if (r > max_rad) max_rad = r;
    }
    tree.radii[nid] = max_rad;

    if (cnt <= leaf_cap) {
        tree.leaf_offset[nid] = static_cast<int32_t>(tree.leaf_row_ids.size());
        tree.leaf_count[nid] = cnt;
        for (int32_t p = begin; p < end; ++p) tree.leaf_row_ids.push_back(idxs[p]);
        return nid;
    }

    int32_t split_dim = 0;
    double best_span = -1.0;
    for (int32_t j = 0; j < dim; ++j) {
        const double span = static_cast<double>(tree.aabb_max[static_cast<size_t>(nid) * dim + j]) -
                            static_cast<double>(tree.aabb_min[static_cast<size_t>(nid) * dim + j]);
        if (span > best_span) {
            best_span = span;
            split_dim = j;
        }
    }
    const int32_t mid = begin + cnt / 2;
    std::nth_element(
        idxs.begin() + begin, idxs.begin() + mid, idxs.begin() + end,
        [&](int32_t a, int32_t b) {
            return keys[static_cast<size_t>(a) * dim + split_dim] <
                   keys[static_cast<size_t>(b) * dim + split_dim];
        });
    const int32_t lc = build_node(tree, keys, idxs, begin, mid, dim, leaf_cap);
    const int32_t rc = build_node(tree, keys, idxs, mid, end, dim, leaf_cap);
    tree.left[nid] = lc;
    tree.right[nid] = rc;
    return nid;
}

static KdTree build_kdtree(const std::vector<float>& keys, int32_t n, int32_t dim, int32_t leaf_cap) {
    KdTree tree;
    std::vector<int32_t> idxs(n);
    for (int32_t i = 0; i < n; ++i) idxs[i] = i;
    build_node(tree, keys, idxs, 0, n, dim, leaf_cap);
    return tree;
}

static void brute_force_topk(
    const std::vector<float>& keys,
    const std::vector<float>& queries,
    int32_t num_queries,
    int32_t num_keys,
    int32_t dim,
    int32_t top_k,
    std::vector<int32_t>& ref_ids,
    std::vector<double>& ref_scores)
{
    ref_ids.resize(static_cast<size_t>(num_queries) * top_k);
    ref_scores.resize(static_cast<size_t>(num_queries) * top_k);
    for (int32_t q = 0; q < num_queries; ++q) {
        std::vector<std::pair<double, int32_t>> scored(num_keys);
        for (int32_t i = 0; i < num_keys; ++i) {
            double dot = 0.0;
            for (int32_t j = 0; j < dim; ++j) {
                dot += static_cast<double>(keys[static_cast<size_t>(i) * dim + j]) *
                       static_cast<double>(queries[static_cast<size_t>(q) * dim + j]);
            }
            scored[i] = {dot, i};
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        });
        for (int32_t k = 0; k < top_k; ++k) {
            ref_scores[static_cast<size_t>(q) * top_k + k] = scored[k].first;
            ref_ids[static_cast<size_t>(q) * top_k + k] = scored[k].second;
        }
    }
}

struct KdDevice {
    law33::GuardedBuf<float> cent, bmin, bmax, keys, queries, out_sc;
    law33::GuardedBuf<double> rad;
    law33::GuardedBuf<int32_t> left, right, loff, lcnt, lids, out_id, dec, pruned;
    int32_t num_nodes;

    KdDevice(const KdTree& tree, const std::vector<float>& hk, const std::vector<float>& hq,
             int32_t q, int32_t k)
        : cent(tree.centroids.size()),
          bmin(tree.aabb_min.size()),
          bmax(tree.aabb_max.size()),
          keys(hk.size()),
          queries(hq.size()),
          out_sc(static_cast<size_t>(q) * k),
          rad(tree.radii.size()),
          left(tree.left.size()),
          right(tree.right.size()),
          loff(tree.leaf_offset.size()),
          lcnt(tree.leaf_count.size()),
          lids(tree.leaf_row_ids.size()),
          out_id(static_cast<size_t>(q) * k),
          dec(q),
          pruned(q),
          num_nodes(tree.num_nodes)
    {
        cent.upload(tree.centroids);
        rad.upload(tree.radii);
        bmin.upload(tree.aabb_min);
        bmax.upload(tree.aabb_max);
        left.upload(tree.left);
        right.upload(tree.right);
        loff.upload(tree.leaf_offset);
        lcnt.upload(tree.leaf_count);
        lids.upload(tree.leaf_row_ids);
        keys.upload(hk);
        queries.upload(hq);
        out_id.poison_and_verify(1);
        out_sc.poison_and_verify(2);
        dec.poison_and_verify(3);
        pruned.poison_and_verify(4);
    }

    bool verify_all_canaries(const char* label) const {
        return out_id.verify_canaries(label) && out_sc.verify_canaries(label) &&
               dec.verify_canaries(label) && pruned.verify_canaries(label);
    }
};

// Pillar 1: invalid args rejected with Law 33 poison untouched.
static void test_invalid_args_and_poison() {
    law33::GuardedBuf<float> f1(16), out_sc(4);
    law33::GuardedBuf<double> d1(1);
    law33::GuardedBuf<int32_t> i1(4), out_id(4), dec(2), pruned(2);
    out_id.poison_and_verify(5);
    out_sc.poison_and_verify(6);
    dec.poison_and_verify(7);
    pruned.poison_and_verify(8);

    const es_status_t r_null = es_kv_kdtree_dual_bound_prune_f32(
        nullptr, d1.cptr(), f1.cptr(), f1.cptr(), i1.cptr(), i1.cptr(),
        i1.cptr(), i1.cptr(), i1.cptr(), f1.cptr(), f1.cptr(),
        out_id.ptr(), out_sc.ptr(), dec.ptr(), pruned.ptr(), 1, 1, 1, 16, 1, nullptr);
    const es_status_t r_badk = es_kv_kdtree_dual_bound_prune_f32(
        f1.cptr(), d1.cptr(), f1.cptr(), f1.cptr(), i1.cptr(), i1.cptr(),
        i1.cptr(), i1.cptr(), i1.cptr(), f1.cptr(), f1.cptr(),
        out_id.ptr(), out_sc.ptr(), dec.ptr(), pruned.ptr(), 1, 2, 1, 16, 257, nullptr);
    const es_status_t r_badd = es_kv_kdtree_dual_bound_prune_f32(
        f1.cptr(), d1.cptr(), f1.cptr(), f1.cptr(), i1.cptr(), i1.cptr(),
        i1.cptr(), i1.cptr(), i1.cptr(), f1.cptr(), f1.cptr(),
        out_id.ptr(), out_sc.ptr(), dec.ptr(), pruned.ptr(), 1, 1, 1, 0, 1, nullptr);

    REQUIRE(r_null == ES_ERR_INVALID_ARG && r_badk == ES_ERR_INVALID_ARG &&
                r_badd == ES_ERR_INVALID_ARG,
            "Invalid args did not return ES_ERR_INVALID_ARG");
    REQUIRE(out_id.verify_poison_intact(5) && out_sc.verify_poison_intact(6) &&
                dec.verify_poison_intact(7) && pruned.verify_poison_intact(8),
            "Poison corrupted on rejected call");
    std::printf("PASS [1] invalid_args_and_poison_intact\n");
}

// Pillar 2 + 3: 1e6..1e12 outlier + cancelling-pair + mixed-scale exactness & pruning.
static void test_outlier_soundness(bool quick) {
    Xorshift32 rng(0x2C00BEEFu);
    const int32_t N = quick ? 1024 : 2048;
    const int32_t D = 128;
    const int32_t Q = 16;
    const int32_t K = 16;

    std::vector<float> h_keys(static_cast<size_t>(N) * D);
    std::vector<float> h_queries(static_cast<size_t>(Q) * D);
    for (int32_t i = 0; i < N; ++i) {
        float scale = 1.0f;
        if (i % 16 == 0) scale = 1e6f;
        else if (i % 32 == 1) scale = 1e9f;
        else if (i % 64 == 2) scale = 1e12f;
        else if (i % 16 == 3) scale = 1e-6f;
        for (int32_t j = 0; j < D; ++j) {
            float v = rng.next_f32(-1.0f, 1.0f) * scale;
            if (i % 64 == 2) {
                v = ((j & 1) == 0 ? 1.0e12f : -1.0e12f) + rng.next_f32(-1.0f, 1.0f) * 1.0e6f;
            }
            h_keys[static_cast<size_t>(i) * D + j] = v;
        }
    }
    for (int32_t q = 0; q < Q; ++q) {
        float q_scale = 1.0f;
        if (q < 4) q_scale = 1e12f;
        else if (q < 8) q_scale = 1e6f;
        else if (q < 12) q_scale = 1.0f;
        else q_scale = 1e-6f;
        for (int32_t j = 0; j < D; ++j) {
            float v = rng.next_f32(-1.0f, 1.0f) * q_scale;
            if (q == 0 || q == 1) {
                v = (j < D / 2) ? 1.0e12f : ((j & 1) ? -1.0e12f : 1.0e12f);
            }
            h_queries[static_cast<size_t>(q) * D + j] = v;
        }
    }

    KdTree tree = build_kdtree(h_keys, N, D, 8);
    std::vector<int32_t> ref_ids;
    std::vector<double> ref_scores;
    brute_force_topk(h_keys, h_queries, Q, N, D, K, ref_ids, ref_scores);

    KdDevice dev(tree, h_keys, h_queries, Q, K);
    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        dev.cent.cptr(), dev.rad.cptr(), dev.bmin.cptr(), dev.bmax.cptr(),
        dev.left.cptr(), dev.right.cptr(), dev.loff.cptr(), dev.lcnt.cptr(), dev.lids.cptr(),
        dev.keys.cptr(), dev.queries.cptr(),
        dev.out_id.ptr(), dev.out_sc.ptr(), dev.dec.ptr(), dev.pruned.ptr(),
        Q, N, dev.num_nodes, D, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto h_id = dev.out_id.download();
    const auto h_sc = dev.out_sc.download();
    const auto h_dec = dev.dec.download();
    const auto h_pruned = dev.pruned.download();
    REQUIRE(dev.verify_all_canaries("outlier_soundness"), "OOB canary corrupted");

    int64_t tot_dec = 0, tot_pruned = 0;
    double max_rel = 0.0;
    for (int32_t q = 0; q < Q; ++q) {
        tot_dec += h_dec[q];
        tot_pruned += h_pruned[q];
        for (int32_t k = 0; k < K; ++k) {
            const size_t idx = static_cast<size_t>(q) * K + k;
            REQUIRE(h_id[idx] == ref_ids[idx],
                    "False prune / top-K mismatch at q=%d k=%d: got=%d ref=%d (got_sc=%.6e ref_sc=%.6e)",
                    q, k, h_id[idx], ref_ids[idx], static_cast<double>(h_sc[idx]), ref_scores[idx]);
            const double ref_f = static_cast<double>(static_cast<float>(ref_scores[idx]));
            const double rel = std::fabs(static_cast<double>(h_sc[idx]) - ref_f) /
                               std::max(1e-30, std::fabs(ref_f));
            if (rel > max_rel) max_rel = rel;
        }
    }
    REQUIRE(max_rel <= 1e-6, "Score relative error too large: %.3e", max_rel);
    std::printf("PASS [2-3] outlier_soundness_1e6_1e12: 0 false prunes (%d/%d QxK), mean_dec=%.1f/%d, pruned=%lld, max_rel=%.3e\n",
                Q * K, Q * K, static_cast<double>(tot_dec) / Q, N, static_cast<long long>(tot_pruned), max_rel);

    // Sublinear pruning check on well-clustered normal+outlier keys.
    std::vector<float> hk_c(static_cast<size_t>(N) * D), hq_c(static_cast<size_t>(Q) * D);
    for (int32_t i = 0; i < N; ++i) {
        const float mag = (i < 16) ? 1e8f : 1.0f;
        const int32_t cid = i % 16;
        for (int32_t j = 0; j < D; ++j) {
            const float center = (j == (cid % D)) ? 10.0f : 0.0f;
            hk_c[static_cast<size_t>(i) * D + j] = (center + rng.next_f32(-0.25f, 0.25f)) * mag;
        }
    }
    for (int32_t q = 0; q < Q; ++q) {
        const float qmag = (q < 4) ? 1e8f : 1.0f;
        for (int32_t j = 0; j < D; ++j) {
            hq_c[static_cast<size_t>(q) * D + j] = ((j == (q % 16)) ? 10.0f : rng.next_f32(-0.1f, 0.1f)) * qmag;
        }
    }
    KdTree tree_c = build_kdtree(hk_c, N, D, 8);
    brute_force_topk(hk_c, hq_c, Q, N, D, K, ref_ids, ref_scores);
    KdDevice dev_c(tree_c, hk_c, hq_c, Q, K);
    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        dev_c.cent.cptr(), dev_c.rad.cptr(), dev_c.bmin.cptr(), dev_c.bmax.cptr(),
        dev_c.left.cptr(), dev_c.right.cptr(), dev_c.loff.cptr(), dev_c.lcnt.cptr(), dev_c.lids.cptr(),
        dev_c.keys.cptr(), dev_c.queries.cptr(),
        dev_c.out_id.ptr(), dev_c.out_sc.ptr(), dev_c.dec.ptr(), dev_c.pruned.ptr(),
        Q, N, dev_c.num_nodes, D, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto cid = dev_c.out_id.download();
    const auto cdec = dev_c.dec.download();
    const auto cpruned = dev_c.pruned.download();
    REQUIRE(dev_c.verify_all_canaries("clustered_outlier"), "OOB canary corrupted");
    int64_t ct_dec = 0, ct_pr = 0;
    for (int32_t q = 0; q < Q; ++q) {
        ct_dec += cdec[q];
        ct_pr += cpruned[q];
        for (int32_t k = 0; k < K; ++k) {
            REQUIRE(cid[static_cast<size_t>(q) * K + k] == ref_ids[static_cast<size_t>(q) * K + k],
                    "Clustered outlier mismatch q=%d k=%d", q, k);
        }
    }
    REQUIRE(static_cast<double>(ct_dec) / Q < N * 0.5 && ct_pr > 0,
            "Expected sublinear pruning on clustered outlier dataset (mean_dec=%.1f/%d, pruned=%lld)",
            static_cast<double>(ct_dec) / Q, N, static_cast<long long>(ct_pr));
    std::printf("PASS [3b] clustered_outlier_pruning: 0 false prunes, mean_dec=%.1f/%d (%.1f%%), pruned=%lld\n",
                static_cast<double>(ct_dec) / Q, N, 100.0 * static_cast<double>(ct_dec) / (Q * N),
                static_cast<long long>(ct_pr));

    // Pillar 6: CUDA-event roofline bandwidth measurement on the real clustered outlier tree.
    for (int w = 0; w < 2; ++w) {
        ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
            dev_c.cent.cptr(), dev_c.rad.cptr(), dev_c.bmin.cptr(), dev_c.bmax.cptr(),
            dev_c.left.cptr(), dev_c.right.cptr(), dev_c.loff.cptr(), dev_c.lcnt.cptr(), dev_c.lids.cptr(),
            dev_c.keys.cptr(), dev_c.queries.cptr(),
            dev_c.out_id.ptr(), dev_c.out_sc.ptr(), dev_c.dec.ptr(), dev_c.pruned.ptr(),
            Q, N, dev_c.num_nodes, D, K, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const int iters = quick ? 10 : 50;
    cudaEvent_t start_ev = nullptr, stop_ev = nullptr;
    CUDA_CHECK(cudaEventCreate(&start_ev));
    CUDA_CHECK(cudaEventCreate(&stop_ev));
    CUDA_CHECK(cudaEventRecord(start_ev, nullptr));
    for (int it = 0; it < iters; ++it) {
        ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
            dev_c.cent.cptr(), dev_c.rad.cptr(), dev_c.bmin.cptr(), dev_c.bmax.cptr(),
            dev_c.left.cptr(), dev_c.right.cptr(), dev_c.loff.cptr(), dev_c.lcnt.cptr(), dev_c.lids.cptr(),
            dev_c.keys.cptr(), dev_c.queries.cptr(),
            dev_c.out_id.ptr(), dev_c.out_sc.ptr(), dev_c.dec.ptr(), dev_c.pruned.ptr(),
            Q, N, dev_c.num_nodes, D, K, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(stop_ev, nullptr));
    CUDA_CHECK(cudaEventSynchronize(stop_ev));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_ev, stop_ev));
    CUDA_CHECK(cudaEventDestroy(start_ev));
    CUDA_CHECK(cudaEventDestroy(stop_ev));
    REQUIRE(dev_c.verify_all_canaries("roofline"), "OOB canary corrupted during roofline");
    const float avg_ms = elapsed_ms / static_cast<float>(iters);
    const double node_bytes = static_cast<double>(Q + ct_pr) *
                              (3.0 * static_cast<double>(D) * sizeof(float) + sizeof(double));
    const double leaf_key_bytes = static_cast<double>(ct_dec) *
                                  (static_cast<double>(D) * sizeof(float) + sizeof(int32_t));
    const double query_bytes = static_cast<double>(Q) * static_cast<double>(D) * sizeof(float);
    const double out_bytes = static_cast<double>(Q) *
                             (static_cast<double>(K) * (sizeof(int32_t) + sizeof(float)) +
                              2.0 * sizeof(int32_t));
    const double bytes_moved = node_bytes + leaf_key_bytes + query_bytes + out_bytes;
    const double gb_per_s = (avg_ms > 0.0f) ? ((bytes_moved / 1e9) / (static_cast<double>(avg_ms) / 1e3)) : 0.0;
    REQUIRE(std::isfinite(avg_ms) && avg_ms > 0.0f && std::isfinite(gb_per_s) && gb_per_s > 0.0,
            "Invalid roofline measurement: avg_ms=%.6f gb_per_s=%.6f", avg_ms, gb_per_s);
    std::printf("PASS [6] roofline: iters=%d, avg_ms=%.4f, bytes_moved=%.0f, bw=%.2f GB/s\n",
                iters, avg_ms, bytes_moved, gb_per_s);
}

// Pillar 4: pending-heap overflow (>1024 active nodes) triggers exact exhaustive fallback
// + negative/NaN radius guard prevents false prunes.
static void test_overflow_fallback_and_bad_radius() {
    // 1025 leaves (2049 nodes) with identical bounding boxes and radius so all internal nodes tie
    // and push both children into s_pending_ub until kKdMaxPending (1024) overflows.
    const int32_t N = 2048;
    const int32_t D = 16;
    const int32_t Q = 2;
    const int32_t K = 8;
    Xorshift32 rng(0x0F10BEEFu);
    std::vector<float> hk(static_cast<size_t>(N) * D), hq(static_cast<size_t>(Q) * D);
    for (int32_t i = 0; i < N; ++i) {
        const float sgn = (i & 1) ? 1.0f : -1.0f;
        for (int32_t j = 0; j < D; ++j) hk[static_cast<size_t>(i) * D + j] = sgn * 100.0f;
    }
    // Give one row a distinct slightly higher score along q so top-1 is unique and verifiable.
    hk[static_cast<size_t>(1777) * D + 0] = 101.0f;
    for (int32_t q = 0; q < Q; ++q) {
        for (int32_t j = 0; j < D; ++j) hq[static_cast<size_t>(q) * D + j] = (j == 0) ? 1.0f : rng.next_f32(-0.01f, 0.01f);
    }

    KdTree tree;
    tree.num_nodes = 0;
    std::vector<int32_t> idxs(N);
    for (int32_t i = 0; i < N; ++i) idxs[i] = i;
    // Balanced binary tree with leaf_cap=1 -> 2048 leaves, 4095 nodes.
    build_node(tree, hk, idxs, 0, N, D, 1);
    // Widen all non-leaf bounds equally so no node gets pruned before heap overflows past 1024.
    for (int32_t nid = 0; nid < tree.num_nodes; ++nid) {
        if (tree.left[nid] >= 0) {
            for (int32_t j = 0; j < D; ++j) {
                tree.centroids[static_cast<size_t>(nid) * D + j] = 0.0f;
                tree.aabb_min[static_cast<size_t>(nid) * D + j] = -200.0f;
                tree.aabb_max[static_cast<size_t>(nid) * D + j] = 200.0f;
            }
            tree.radii[nid] = 1000.0;
        }
    }

    std::vector<int32_t> ref_ids;
    std::vector<double> ref_scores;
    brute_force_topk(hk, hq, Q, N, D, K, ref_ids, ref_scores);

    KdDevice dev(tree, hk, hq, Q, K);
    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        dev.cent.cptr(), dev.rad.cptr(), dev.bmin.cptr(), dev.bmax.cptr(),
        dev.left.cptr(), dev.right.cptr(), dev.loff.cptr(), dev.lcnt.cptr(), dev.lids.cptr(),
        dev.keys.cptr(), dev.queries.cptr(),
        dev.out_id.ptr(), dev.out_sc.ptr(), dev.dec.ptr(), dev.pruned.ptr(),
        Q, N, dev.num_nodes, D, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_id = dev.out_id.download();
    const auto h_dec = dev.dec.download();
    const auto h_pr = dev.pruned.download();
    REQUIRE(dev.verify_all_canaries("overflow_fallback"), "OOB canary corrupted");
    for (int32_t q = 0; q < Q; ++q) {
        REQUIRE(h_dec[q] == N && h_pr[q] == 0,
                "Expected exact overflow fallback (decoded=%d/%d, pruned=%d)", h_dec[q], N, h_pr[q]);
        for (int32_t k = 0; k < K; ++k) {
            REQUIRE(h_id[static_cast<size_t>(q) * K + k] == ref_ids[static_cast<size_t>(q) * K + k],
                    "Overflow fallback mismatch q=%d k=%d", q, k);
        }
    }

    // Corrupt negative/NaN radii must fall back to +INFINITY bound (never falsely prune).
    std::vector<double> bad_rad(tree.radii.size(), -1.0);
    if (!bad_rad.empty()) bad_rad[0] = std::numeric_limits<double>::quiet_NaN();
    dev.rad.upload(bad_rad);
    dev.out_id.poison_and_verify(9);
    dev.out_sc.poison_and_verify(10);
    dev.dec.poison_and_verify(11);
    dev.pruned.poison_and_verify(12);
    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        dev.cent.cptr(), dev.rad.cptr(), dev.bmin.cptr(), dev.bmax.cptr(),
        dev.left.cptr(), dev.right.cptr(), dev.loff.cptr(), dev.lcnt.cptr(), dev.lids.cptr(),
        dev.keys.cptr(), dev.queries.cptr(),
        dev.out_id.ptr(), dev.out_sc.ptr(), dev.dec.ptr(), dev.pruned.ptr(),
        Q, N, dev.num_nodes, D, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto br_id = dev.out_id.download();
    const auto br_sc = dev.out_sc.download();
    REQUIRE(dev.verify_all_canaries("bad_radius"), "OOB canary corrupted on corrupt-radius run");
    for (int32_t i = 0; i < Q * K; ++i) {
        REQUIRE(br_id[i] == ref_ids[i], "Corrupt radius caused false prune at %d", i);
        const double ref_f = static_cast<double>(static_cast<float>(ref_scores[i]));
        const double rel = std::fabs(static_cast<double>(br_sc[i]) - ref_f) /
                           std::max(1e-30, std::fabs(ref_f));
        REQUIRE(std::isfinite(br_sc[i]) && rel <= 1e-6,
                "Corrupt radius score mismatch at %d: got=%.6e ref=%.6e rel=%.3e",
                i, static_cast<double>(br_sc[i]), ref_f, rel);
    }
    std::printf("PASS [4] overflow_fallback_and_bad_radius: decoded=%d/%d pruned=0, 0 false prunes\n",
                h_dec[0], N);
}

// Pillar 5: sabotage mutants — (a) zeroed radii, (b) old unscaled s_slack kernel on 1e12 outlier.
__global__ void sabotage_old_unscaled_slack_probe_kernel(
    const float* __restrict__ node_centroids,
    const double* __restrict__ node_radii,
    const float* __restrict__ keys,
    const float* __restrict__ q_ptr,
    int32_t dim,
    int32_t* __restrict__ out_pruned)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double q_sq = 0.0;
    for (int32_t j = 0; j < dim; ++j) {
        const double qj = static_cast<double>(q_ptr[j]);
        q_sq += qj * qj;
    }
    const double q_norm = sqrt(q_sq);
    const double old_slack = 1e-11 * (1.0 + q_norm) * static_cast<double>(dim);
    double dot_c = 0.0;
    double dot_k0 = 0.0;
    double dot_k1 = 0.0;
    for (int32_t j = 0; j < dim; ++j) {
        const double qj = static_cast<double>(q_ptr[j]);
        dot_c += static_cast<double>(node_centroids[j]) * qj;
        dot_k0 += static_cast<double>(keys[j]) * qj;
        dot_k1 += static_cast<double>(keys[dim + j]) * qj;
    }
    const double ub_old = dot_c + node_radii[0] * q_norm + old_slack;
    // Prunes leaf containing k1 when ub_old < dot_k0 even though true dot_k1 > dot_k0.
    *out_pruned = (dot_k1 > dot_k0 && ub_old < dot_k0) ? 1 : 0;
}

static void test_sabotage_mutants() {
    const int32_t N = 256;
    const int32_t D = 128;
    const int32_t Q = 4;
    const int32_t K = 8;
    Xorshift32 rng(0x5AB07A6Eu);
    std::vector<float> hk(static_cast<size_t>(N) * D), hq(static_cast<size_t>(Q) * D);
    for (int32_t i = 0; i < N; ++i) {
        const float mag = (i % 4 == 0) ? 1e8f : 1.0f;
        for (int32_t j = 0; j < D; ++j) hk[static_cast<size_t>(i) * D + j] = rng.next_f32(-1.0f, 1.0f) * mag;
    }
    for (int32_t q = 0; q < Q; ++q) {
        for (int32_t j = 0; j < D; ++j) hq[static_cast<size_t>(q) * D + j] = rng.next_f32(-1.0f, 1.0f) * 1e6f;
    }
    KdTree tree = build_kdtree(hk, N, D, 4);
    std::vector<int32_t> ref_ids;
    std::vector<double> ref_scores;
    brute_force_topk(hk, hq, Q, N, D, K, ref_ids, ref_scores);
    KdDevice dev(tree, hk, hq, Q, K);

    // (a) Zero radii must break exactness.
    std::vector<double> zrad(tree.radii.size(), 0.0);
    dev.rad.upload(zrad);
    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        dev.cent.cptr(), dev.rad.cptr(), dev.bmin.cptr(), dev.bmax.cptr(),
        dev.left.cptr(), dev.right.cptr(), dev.loff.cptr(), dev.lcnt.cptr(), dev.lids.cptr(),
        dev.keys.cptr(), dev.queries.cptr(),
        dev.out_id.ptr(), dev.out_sc.ptr(), dev.dec.ptr(), dev.pruned.ptr(),
        Q, N, dev.num_nodes, D, K, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto sab_id = dev.out_id.download();
    int32_t zero_rad_misses = 0;
    for (int32_t i = 0; i < Q * K; ++i) {
        if (sab_id[i] != ref_ids[i]) ++zero_rad_misses;
    }
    REQUIRE(zero_rad_misses > 0, "Sabotage (a) zero radii did not produce mismatches");

    // (b) Old unscaled s_slack false-prunes an adversarial 1e12 vector whose host-rounded radius
    // is 1 ULP below exact, whereas the fixed directed-rounding + gamma_leaf kernel keeps it.
    std::vector<float> ok(static_cast<size_t>(2) * D, 0.0f);
    std::vector<float> oq(D, 0.0f);
    std::vector<float> oc(static_cast<size_t>(3) * D, 0.0f);
    std::vector<float> obmin(static_cast<size_t>(3) * D, 0.0f);
    std::vector<float> obmax(static_cast<size_t>(3) * D, 0.0f);
    std::vector<double> orad(3, 0.0);
    for (int32_t j = 0; j < D; ++j) {
        if (j < D - 1) {
            oq[j] = 1.0e12f;
            ok[j] = 1.0e12f;
            ok[D + j] = 1.0e12f;
        } else {
            // Exact collinearity (k1 == oq) makes Cauchy-Schwarz ball bound tight; k1 beats k0 by
            // 4e10 (~2.3 ULPs at 1.27e26). Shaving 8 ULPs off rad models host rounding error.
            oq[j] = 2.0e5f;
            ok[j] = 0.0f;
            ok[D + j] = 2.0e5f;
        }
    }
    // Root splits into leaf 0 (key 0) and leaf 1 (key 1). Put leaf 1 centroid at origin so
    // dot_c + rad * q_norm is ~1.27e26, and shave 8 ULPs off rad to model host rounding.
    double k1_sq = 0.0;
    for (int32_t j = 0; j < D; ++j) {
        const double v = static_cast<double>(ok[D + j]);
        k1_sq += v * v;
        oc[1 * D + j] = ok[j];
        obmin[1 * D + j] = ok[j];
        obmax[1 * D + j] = ok[j];
        oc[2 * D + j] = 0.0f;
        // Wide box so ball bound is the tighter bound in min(ub_ball, ub_box).
        obmin[2 * D + j] = -2.0e12f;
        obmax[2 * D + j] = 2.0e12f;
        oc[0 * D + j] = 0.0f;
        obmin[0 * D + j] = -2.0e12f;
        obmax[0 * D + j] = 2.0e12f;
    }
    const double exact_r = std::sqrt(k1_sq);
    // Step down by 8 ULPs on exact_r (within host FP64 rounding margin covered by rad_rel_eps).
    double rounded_r = exact_r;
    for (int s = 0; s < 8; ++s) rounded_r = std::nextafter(rounded_r, 0.0);
    orad[0] = exact_r * 2.0;
    orad[1] = 0.0;
    orad[2] = rounded_r;
    std::vector<int32_t> oleft = {1, -1, -1};
    std::vector<int32_t> oright = {2, -1, -1};
    std::vector<int32_t> oloff = {0, 0, 1};
    std::vector<int32_t> olcnt = {0, 1, 1};
    std::vector<int32_t> olids = {0, 1};

    law33::GuardedBuf<float> d_oc(oc.size()), d_ok(ok.size()), d_oq(oq.size());
    law33::GuardedBuf<double> d_or(1);
    law33::GuardedBuf<int32_t> d_sab_pruned(1);
    d_oc.upload(oc);
    d_ok.upload(ok);
    d_oq.upload(oq);
    d_or.upload({rounded_r});
    d_sab_pruned.poison_and_verify(1);
    sabotage_old_unscaled_slack_probe_kernel<<<1, 1>>>(
        d_oc.cptr() + 2 * D, d_or.cptr(), d_ok.cptr(), d_oq.cptr(), D, d_sab_pruned.ptr());
    CUDA_CHECK(cudaDeviceSynchronize());
    const int32_t old_false_prune = d_sab_pruned.download()[0];
    REQUIRE(old_false_prune == 1, "Sabotage (b) old unscaled s_slack did not false-prune");

    KdTree otree;
    otree.num_nodes = 3;
    otree.centroids = oc;
    otree.radii = orad;
    otree.aabb_min = obmin;
    otree.aabb_max = obmax;
    otree.left = oleft;
    otree.right = oright;
    otree.leaf_offset = oloff;
    otree.leaf_count = olcnt;
    otree.leaf_row_ids = olids;
    KdDevice odev(otree, ok, oq, 1, 1);
    ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
        odev.cent.cptr(), odev.rad.cptr(), odev.bmin.cptr(), odev.bmax.cptr(),
        odev.left.cptr(), odev.right.cptr(), odev.loff.cptr(), odev.lcnt.cptr(), odev.lids.cptr(),
        odev.keys.cptr(), odev.queries.cptr(),
        odev.out_id.ptr(), odev.out_sc.ptr(), odev.dec.ptr(), odev.pruned.ptr(),
        1, 2, 3, D, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const int32_t fixed_top1 = odev.out_id.download()[0];
    REQUIRE(odev.verify_all_canaries("sabotage_fixed"), "OOB canary corrupted");
    REQUIRE(fixed_top1 == 1, "Fixed kernel falsely pruned key 1 (got=%d)", fixed_top1);
    std::printf("PASS [5] sabotage_mutants: zero_rad_misses=%d, old_unscaled_slack_false_prune=%d, fixed_top1=%d\n",
                zero_rad_misses, old_false_prune, fixed_top1);
}

// ============================================================================
// Pillars 7-8: H68 fpcube cum_and Multi-Plane Parity, Edge Domains & Sabotage
// ============================================================================

struct FpcubePlane {
    float nx, ny, nz, d;
};

__device__ __forceinline__ double fpcube_plane_corner_ub_ru(
    const FpcubePlane& pl,
    double x,
    double y,
    double z,
    double gamma4)
{
    if (!isfinite(pl.nx) || !isfinite(pl.ny) || !isfinite(pl.nz) || !isfinite(pl.d) ||
        !isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(gamma4)) {
        return INFINITY;
    }
    const double nx = static_cast<double>(pl.nx);
    const double ny = static_cast<double>(pl.ny);
    const double nz = static_cast<double>(pl.nz);
    const double pd = static_cast<double>(pl.d);
    const double p0 = __dmul_ru(nx, x);
    const double p1 = __dmul_ru(ny, y);
    const double p2 = __dmul_ru(nz, z);
    const double sum = __dadd_ru(__dadd_ru(__dadd_ru(p0, p1), p2), pd);
    const double abs_sum = __dadd_ru(
        __dadd_ru(__dadd_ru(__dmul_ru(fabs(nx), fabs(x)), __dmul_ru(fabs(ny), fabs(y))),
                  __dmul_ru(fabs(nz), fabs(z))),
        fabs(pd));
    return es_kv_cert::fpcube_box_upper_bound_ru(sum, abs_sum, gamma4);
}

// Partial-warp-safe test helper: lane p corresponds to plane bit p.
__device__ __forceinline__ uint32_t fpcube_ballot_outside_mask(
    unsigned active_mask,
    uint32_t cum_and,
    bool is_outside)
{
    const uint32_t outside = __ballot_sync(active_mask, is_outside);
    return es_kv_cert::fpcube_cum_and_step(cum_and, outside);
}

// Fair short-circuiting plane-outer baseline: breaks on first inside corner and first separating plane.
__global__ void fpcube_naive_box_cull_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const FpcubePlane* __restrict__ planes,
    int32_t* __restrict__ out_culled,
    int32_t* __restrict__ out_evals,
    int32_t n_boxes,
    int32_t np)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (idx >= n_boxes) return;
    const double u = 1.1102230246251565e-16;
    const double nu = __dmul_ru(12.0, u);
    const double gamma4 = __ddiv_ru(nu, __dsub_rd(1.0, nu));
    const float* mn = bmin + static_cast<size_t>(idx) * 3;
    const float* mx = bmax + static_cast<size_t>(idx) * 3;
    if (mn[0] > mx[0] || mn[1] > mx[1] || mn[2] > mx[2]) {
        out_culled[idx] = 0;
        out_evals[idx] = 1;
        return;
    }
    int32_t culled = 0;
    int32_t evals = 0;
    for (int32_t p = 0; p < np; ++p) {
        bool all_out = true;
        for (int32_t c = 0; c < 8; ++c) {
            const double x = static_cast<double>((c & 1) ? mx[0] : mn[0]);
            const double y = static_cast<double>((c & 2) ? mx[1] : mn[1]);
            const double z = static_cast<double>((c & 4) ? mx[2] : mn[2]);
            ++evals;
            const double ub = fpcube_plane_corner_ub_ru(planes[p], x, y, z, gamma4);
            if (!es_kv_cert::fpcube_is_strictly_outside(ub, 0.0)) {
                all_out = false;
                break;
            }
        }
        if (all_out) {
            culled = 1;
            break;
        }
    }
    out_culled[idx] = culled;
    out_evals[idx] = evals;
}

// Fair 1-thread-per-box H68 fpcube cum_and screen (matches short-circuit baseline grid/block layout).
__global__ void fpcube_cum_and_box_cull_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const FpcubePlane* __restrict__ planes,
    int32_t* __restrict__ out_culled,
    int32_t* __restrict__ out_evals,
    int32_t n_boxes,
    int32_t np)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (idx >= n_boxes) return;
    const double u = 1.1102230246251565e-16;
    const double nu = __dmul_ru(12.0, u);
    const double gamma4 = __ddiv_ru(nu, __dsub_rd(1.0, nu));
    const float* mn = bmin + static_cast<size_t>(idx) * 3;
    const float* mx = bmax + static_cast<size_t>(idx) * 3;
    if (mn[0] > mx[0] || mn[1] > mx[1] || mn[2] > mx[2]) {
        out_culled[idx] = 0;
        out_evals[idx] = 1;
        return;
    }
    uint32_t cum_and = es_kv_cert::fpcube_init_plane_mask(np);
    int32_t evals = 0;
    for (int32_t c = 0; c < 8; ++c) {
        const double x = static_cast<double>((c & 1) ? mx[0] : mn[0]);
        const double y = static_cast<double>((c & 2) ? mx[1] : mn[1]);
        const double z = static_cast<double>((c & 4) ? mx[2] : mn[2]);
        uint32_t m = cum_and;
        uint32_t out_c = 0u;
        while (m != 0u) {
            const int32_t p = __ffs(static_cast<int>(m)) - 1;
            m &= (m - 1u);
            ++evals;
            const double ub = fpcube_plane_corner_ub_ru(planes[p], x, y, z, gamma4);
            if (es_kv_cert::fpcube_is_strictly_outside(ub, 0.0)) {
                out_c |= (1u << p);
            }
        }
        cum_and = es_kv_cert::fpcube_cum_and_step(cum_and, out_c);
        if (cum_and == 0u) break;
    }
    out_culled[idx] = (cum_and != 0u) ? 1 : 0;
    out_evals[idx] = evals;
}

// One warp per box; partial-warp active_mask matches exact np lanes in [1..32].
__global__ void fpcube_cum_and_warp_cull_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const FpcubePlane* __restrict__ planes,
    int32_t* __restrict__ out_culled,
    int32_t* __restrict__ out_evals,
    int32_t n_boxes,
    int32_t np)
{
    const int32_t warp_global = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                                 static_cast<int32_t>(threadIdx.x)) >> 5;
    if (warp_global >= n_boxes) return;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const uint32_t active_mask = es_kv_cert::fpcube_init_plane_mask(np);
    if (lane >= np) return;

    const float* mn = bmin + static_cast<size_t>(warp_global) * 3;
    const float* mx = bmax + static_cast<size_t>(warp_global) * 3;
    if (mn[0] > mx[0] || mn[1] > mx[1] || mn[2] > mx[2]) {
        if (lane == 0) {
            out_culled[warp_global] = 0;
            out_evals[warp_global] = 1;
        }
        return;
    }
    const double u = 1.1102230246251565e-16;
    const double nu = __dmul_ru(12.0, u);
    const double gamma4 = __ddiv_ru(nu, __dsub_rd(1.0, nu));
    const FpcubePlane pl = planes[lane];

    uint32_t cum_and = active_mask;
    int32_t evals = 0;
    for (int32_t c = 0; c < 8; ++c) {
        if (lane == 0) evals += __popc(cum_and);
        const bool plane_active = ((cum_and & (1u << lane)) != 0u);
        bool outside = false;
        if (plane_active) {
            const double x = static_cast<double>((c & 1) ? mx[0] : mn[0]);
            const double y = static_cast<double>((c & 2) ? mx[1] : mn[1]);
            const double z = static_cast<double>((c & 4) ? mx[2] : mn[2]);
            const double ub = fpcube_plane_corner_ub_ru(pl, x, y, z, gamma4);
            outside = es_kv_cert::fpcube_is_strictly_outside(ub, 0.0);
        }
        cum_and = fpcube_ballot_outside_mask(active_mask, cum_and, outside);
        if (cum_and == 0u) break;
    }
    if (lane == 0) {
        out_culled[warp_global] = (cum_and != 0u) ? 1 : 0;
        out_evals[warp_global] = evals;
    }
}

// Sabotage modes: 0 = OR instead of AND, 1 = unguarded non-finite plane eval, 2 = zero init mask.
__global__ void fpcube_sabotage_mutant_kernel(
    const float* __restrict__ bmin,
    const float* __restrict__ bmax,
    const FpcubePlane* __restrict__ planes,
    int32_t* __restrict__ out_culled,
    int32_t n_boxes,
    int32_t np,
    int32_t mode)
{
    const int32_t warp_global = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                                 static_cast<int32_t>(threadIdx.x)) >> 5;
    if (warp_global >= n_boxes) return;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const uint32_t active_mask = es_kv_cert::fpcube_init_plane_mask(np);
    if (lane >= np) return;

    const float* mn = bmin + static_cast<size_t>(warp_global) * 3;
    const float* mx = bmax + static_cast<size_t>(warp_global) * 3;
    const FpcubePlane pl = planes[lane];
    uint32_t cum_and = (mode == 2) ? 0u : active_mask;
    for (int32_t c = 0; c < 8; ++c) {
        const double x = static_cast<double>((c & 1) ? mx[0] : mn[0]);
        const double y = static_cast<double>((c & 2) ? mx[1] : mn[1]);
        const double z = static_cast<double>((c & 4) ? mx[2] : mn[2]);
        const double ub = static_cast<double>(pl.nx) * x + static_cast<double>(pl.ny) * y +
                          static_cast<double>(pl.nz) * z + static_cast<double>(pl.d);
        const bool outside = (mode == 1)
            ? (ub < 0.0)
            : es_kv_cert::fpcube_is_strictly_outside(ub, 0.0);
        const uint32_t out_mask = __ballot_sync(active_mask, outside);
        cum_and = (mode == 0) ? (cum_and | out_mask)
                              : es_kv_cert::fpcube_cum_and_step(cum_and, out_mask);
        if (cum_and == 0u) break;
    }
    if (lane == 0) out_culled[warp_global] = (cum_and != 0u) ? 1 : 0;
}

// Independent exact-arithmetic oracle via Shewchuk TwoSum expansion (zero gamma4 echo).
// Every finite float*float product is exact in FP64 (24+24 <= 53 mantissa bits).
static void exact_two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    const double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

static int exact_plane_corner_sign(const FpcubePlane& pl, double x, double y, double z) {
    const double t0 = static_cast<double>(pl.nx) * x;
    const double t1 = static_cast<double>(pl.ny) * y;
    const double t2 = static_cast<double>(pl.nz) * z;
    const double t3 = static_cast<double>(pl.d);
    const double vals[4] = {t0, t1, t2, t3};
    double exp_buf[4] = {0.0, 0.0, 0.0, 0.0};
    int len = 0;
    for (int k = 0; k < 4; ++k) {
        double q = vals[k];
        if (!std::isfinite(q)) return 0;
        int out_len = 0;
        for (int i = 0; i < len; ++i) {
            double s = 0.0;
            double e = 0.0;
            exact_two_sum(q, exp_buf[i], s, e);
            q = s;
            if (e != 0.0) exp_buf[out_len++] = e;
        }
        exp_buf[out_len++] = q;
        len = out_len;
    }
    // Most significant non-zero component gives the exact sign of the true sum.
    for (int i = len - 1; i >= 0; --i) {
        if (exp_buf[i] < 0.0) return -1;
        if (exp_buf[i] > 0.0) return 1;
    }
    return 0;
}

// Returns 1 if strictly separated by >=1 valid finite plane in exact arithmetic, 0 otherwise.
static int32_t cpu_exact_fpcube_oracle(
    const float* mn,
    const float* mx,
    const std::vector<FpcubePlane>& planes,
    int32_t np,
    bool* out_is_boundary)
{
    if (out_is_boundary != nullptr) *out_is_boundary = false;
    if (!std::isfinite(mn[0]) || !std::isfinite(mn[1]) || !std::isfinite(mn[2]) ||
        !std::isfinite(mx[0]) || !std::isfinite(mx[1]) || !std::isfinite(mx[2]) ||
        mn[0] > mx[0] || mn[1] > mx[1] || mn[2] > mx[2]) {
        return 0;
    }
    bool near_boundary = false;
    for (int32_t p = 0; p < np; ++p) {
        const FpcubePlane& pl = planes[p];
        if (!std::isfinite(pl.nx) || !std::isfinite(pl.ny) ||
            !std::isfinite(pl.nz) || !std::isfinite(pl.d)) {
            continue;
        }
        bool all_neg = true;
        bool plane_margin_tight = false;
        for (int32_t c = 0; c < 8; ++c) {
            const double x = static_cast<double>((c & 1) ? mx[0] : mn[0]);
            const double y = static_cast<double>((c & 2) ? mx[1] : mn[1]);
            const double z = static_cast<double>((c & 4) ? mx[2] : mn[2]);
            const int sgn = exact_plane_corner_sign(pl, x, y, z);
            if (sgn >= 0) {
                all_neg = false;
                break;
            }
            const double s_approx = static_cast<double>(pl.nx) * x + static_cast<double>(pl.ny) * y +
                                    static_cast<double>(pl.nz) * z + static_cast<double>(pl.d);
            const double abs_sum = std::fabs(static_cast<double>(pl.nx) * x) +
                                   std::fabs(static_cast<double>(pl.ny) * y) +
                                   std::fabs(static_cast<double>(pl.nz) * z) +
                                   std::fabs(static_cast<double>(pl.d));
            if (std::fabs(s_approx) <= 1e-12 * abs_sum) plane_margin_tight = true;
        }
        if (all_neg) {
            if (!plane_margin_tight) return 1;
            near_boundary = true;
        }
    }
    if (out_is_boundary != nullptr) *out_is_boundary = near_boundary;
    return 0;
}

static void test_fpcube_cum_and_parity_and_roofline(bool quick) {
    Xorshift32 rng(0xF9C0BE68u);
    const int32_t N = quick ? 16384 : 65536;
    const int32_t NP = 16;
    std::vector<FpcubePlane> planes(NP);
    for (int32_t p = 0; p < NP; ++p) {
        float a = rng.next_f32(-1.0f, 1.0f);
        float b = rng.next_f32(-1.0f, 1.0f);
        float c = rng.next_f32(-1.0f, 1.0f);
        const float n2 = a * a + b * b + c * c;
        if (n2 < 1e-4f) {
            a = 1.0f;
            b = 0.0f;
            c = 0.0f;
        } else {
            const float inv = 1.0f / std::sqrt(n2);
            a *= inv;
            b *= inv;
            c *= inv;
        }
        planes[p] = {-a, -b, -c, 1.0f};
    }

    law33::GuardedBuf<FpcubePlane> d_planes(NP);
    d_planes.upload(planes);
    const float spreads[6] = {1.5f, 3.0f, 6.0f, 1e6f, 1e9f, 1e12f};
    const int grid_naive = (N + 127) / 128;

    for (int si = 0; si < 6; ++si) {
        const float sp = spreads[si];
        std::vector<float> h_bmin(static_cast<size_t>(N) * 3), h_bmax(static_cast<size_t>(N) * 3);
        const float hs_scale = (sp > 10.0f) ? (0.05f * sp) : 1.0f;
        for (int32_t i = 0; i < N; ++i) {
            const float cx = rng.next_f32(-sp, sp);
            const float cy = rng.next_f32(-sp, sp);
            const float cz = rng.next_f32(-sp, sp);
            const float hs = rng.next_f32(0.25f, 0.60f) * hs_scale;
            h_bmin[static_cast<size_t>(i) * 3 + 0] = cx - hs;
            h_bmax[static_cast<size_t>(i) * 3 + 0] = cx + hs;
            h_bmin[static_cast<size_t>(i) * 3 + 1] = cy - hs;
            h_bmax[static_cast<size_t>(i) * 3 + 1] = cy + hs;
            h_bmin[static_cast<size_t>(i) * 3 + 2] = cz - hs;
            h_bmax[static_cast<size_t>(i) * 3 + 2] = cz + hs;
        }
        law33::GuardedBuf<float> d_bmin(h_bmin.size()), d_bmax(h_bmax.size());
        law33::GuardedBuf<int32_t> d_cn(N), d_en(N), d_cf(N), d_ef(N);
        d_bmin.upload(h_bmin);
        d_bmax.upload(h_bmax);
        d_cn.poison_and_verify(21);
        d_en.poison_and_verify(22);
        d_cf.poison_and_verify(23);
        d_ef.poison_and_verify(24);

        fpcube_naive_box_cull_kernel<<<grid_naive, 128>>>(
            d_bmin.cptr(), d_bmax.cptr(), d_planes.cptr(), d_cn.ptr(), d_en.ptr(), N, NP);
        fpcube_cum_and_box_cull_kernel<<<grid_naive, 128>>>(
            d_bmin.cptr(), d_bmax.cptr(), d_planes.cptr(), d_cf.ptr(), d_ef.ptr(), N, NP);
        CUDA_CHECK(cudaDeviceSynchronize());
        REQUIRE(d_cn.verify_canaries("fpcube_short_circuit") && d_en.verify_canaries("fpcube_short_circuit") &&
                    d_cf.verify_canaries("fpcube_cum_and") && d_ef.verify_canaries("fpcube_cum_and"),
                "OOB canary corrupted in fpcube spread=%.1e", sp);

        const auto h_cn = d_cn.download();
        const auto h_en = d_en.download();
        const auto h_cf = d_cf.download();
        const auto h_ef = d_ef.download();
        int64_t eval_n = 0, eval_f = 0;
        int32_t rej_n = 0, false_prunes = 0, mismatches = 0, boundary_kept = 0;
        for (int32_t i = 0; i < N; ++i) {
            REQUIRE(h_en[i] >= 1 && h_en[i] <= NP * 8 && h_ef[i] >= 1 && h_ef[i] <= NP * 8,
                    "Eval count out of bounds spread=%.1e idx=%d en=%d ef=%d",
                    sp, i, h_en[i], h_ef[i]);
            bool is_bnd = false;
            const int32_t ref = cpu_exact_fpcube_oracle(
                h_bmin.data() + static_cast<size_t>(i) * 3,
                h_bmax.data() + static_cast<size_t>(i) * 3, planes, NP, &is_bnd);
            eval_n += h_en[i];
            eval_f += h_ef[i];
            rej_n += h_cn[i];
            if (h_cf[i] != h_cn[i]) ++mismatches;
            if (h_cf[i] != 0 && ref == 0 && !is_bnd) ++false_prunes;
            if (h_cf[i] == 0 && ref != 0) ++mismatches;
            if (h_cf[i] == 0 && is_bnd) ++boundary_kept;
        }
        const double eval_ratio = static_cast<double>(eval_n) / static_cast<double>(eval_f);
        REQUIRE(false_prunes == 0 && mismatches == 0,
                "fpcube parity failed spread=%.1e: fp=%d mm=%d", sp, false_prunes, mismatches);

        const int iters = quick ? 10 : 50;
        cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventCreate(&e2));
        CUDA_CHECK(cudaEventCreate(&e3));
        CUDA_CHECK(cudaEventRecord(e0, nullptr));
        for (int it = 0; it < iters; ++it) {
            fpcube_naive_box_cull_kernel<<<grid_naive, 128>>>(
                d_bmin.cptr(), d_bmax.cptr(), d_planes.cptr(), d_cn.ptr(), d_en.ptr(), N, NP);
        }
        CUDA_CHECK(cudaEventRecord(e1, nullptr));
        CUDA_CHECK(cudaEventRecord(e2, nullptr));
        for (int it = 0; it < iters; ++it) {
            fpcube_cum_and_box_cull_kernel<<<grid_naive, 128>>>(
                d_bmin.cptr(), d_bmax.cptr(), d_planes.cptr(), d_cf.ptr(), d_ef.ptr(), N, NP);
        }
        CUDA_CHECK(cudaEventRecord(e3, nullptr));
        CUDA_CHECK(cudaEventSynchronize(e3));
        REQUIRE(d_cn.verify_canaries("fpcube_sc_post_bench") && d_en.verify_canaries("fpcube_sc_post_bench") &&
                    d_cf.verify_canaries("fpcube_ca_post_bench") && d_ef.verify_canaries("fpcube_ca_post_bench"),
                "OOB canary corrupted after timed loop spread=%.1e", sp);
        float ms_n = 0.0f, ms_f = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_n, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&ms_f, e2, e3));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaEventDestroy(e2));
        CUDA_CHECK(cudaEventDestroy(e3));
        const double bytes = static_cast<double>(N) * (6.0 * sizeof(float) + 2.0 * sizeof(int32_t)) +
                             static_cast<double>(NP) * sizeof(FpcubePlane);
        const double gbps_f = (ms_f > 0.0f) ? ((bytes * iters / 1e9) / (ms_f / 1e3)) : 0.0;
        std::printf("PASS [7a] fpcube_vs_short_circuit sp=%.1e rej=%.1f%% evals=%lld->%lld (%.2fx) ms=%.4f->%.4f (%.2fx) bw=%.1f GB/s fp=0 mm=0 bnd_kept=%d\n",
                    sp, 100.0 * rej_n / N, static_cast<long long>(eval_n), static_cast<long long>(eval_f),
                    eval_ratio, ms_n / iters, ms_f / iters, (ms_f > 0.0f) ? (ms_n / ms_f) : 0.0, gbps_f,
                    boundary_kept);
    }

    // [7b] fpcube_init_plane_mask edge tests + partial-warp active masks + extreme/non-finite/inverted cases.
    REQUIRE(es_kv_cert::fpcube_init_plane_mask(-5) == 0u &&
                es_kv_cert::fpcube_init_plane_mask(0) == 0u &&
                es_kv_cert::fpcube_init_plane_mask(1) == 1u &&
                es_kv_cert::fpcube_init_plane_mask(7) == 0x7Fu &&
                es_kv_cert::fpcube_init_plane_mask(16) == 0xFFFFu &&
                es_kv_cert::fpcube_init_plane_mask(31) == 0x7FFFFFFFu &&
                es_kv_cert::fpcube_init_plane_mask(32) == 0xFFFFFFFFu &&
                es_kv_cert::fpcube_init_plane_mask(33) == 0xFFFFFFFFu &&
                es_kv_cert::fpcube_init_plane_mask(100) == 0xFFFFFFFFu,
            "fpcube_init_plane_mask edge check failed");

    const int32_t np_list[6] = {1, 7, 16, 17, 31, 32};
    const int32_t edge_n = 128;
    std::vector<float> e_bmin(static_cast<size_t>(edge_n) * 3), e_bmax(static_cast<size_t>(edge_n) * 3);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float subn = std::numeric_limits<float>::denorm_min();
    for (int32_t i = 0; i < edge_n; ++i) {
        const float sc = (i < 16) ? 1e12f : (i < 32 ? 1e9f : (i < 48 ? 1e6f : 1.0f));
        float cx = rng.next_f32(-4.0f, 4.0f) * sc;
        float cy = rng.next_f32(-4.0f, 4.0f) * sc;
        float cz = rng.next_f32(-4.0f, 4.0f) * sc;
        float hs = 0.25f * sc;
        if (i == 60) {
            cx = qnan;
        } else if (i == 61) {
            cx = pinf;
        } else if (i == 62) {
            cx = -pinf;
        } else if (i == 63) {
            cx = -subn;
            cy = subn;
            cz = -0.0f;
            hs = subn;
        } else if (i == 64) {
            cx = -2.0f;
            cy = -0.0f;
            cz = 0.0f;
            hs = 0.0f;
        }
        e_bmin[static_cast<size_t>(i) * 3 + 0] = cx - hs;
        e_bmax[static_cast<size_t>(i) * 3 + 0] = cx + hs;
        e_bmin[static_cast<size_t>(i) * 3 + 1] = cy - hs;
        e_bmax[static_cast<size_t>(i) * 3 + 1] = cy + hs;
        e_bmin[static_cast<size_t>(i) * 3 + 2] = cz - hs;
        e_bmax[static_cast<size_t>(i) * 3 + 2] = cz + hs;
        // Inverted boxes (bmin > bmax) must never be pruned.
        if (i == 65) {
            e_bmin[static_cast<size_t>(i) * 3 + 0] = 5.0f;
            e_bmax[static_cast<size_t>(i) * 3 + 0] = -5.0f;
        } else if (i == 66) {
            e_bmin[static_cast<size_t>(i) * 3 + 1] = 1e6f;
            e_bmax[static_cast<size_t>(i) * 3 + 1] = -1e6f;
        }
    }
    law33::GuardedBuf<float> d_ebmin(e_bmin.size()), d_ebmax(e_bmax.size());
    law33::GuardedBuf<int32_t> d_ecf(edge_n), d_eef(edge_n);
    d_ebmin.upload(e_bmin);
    d_ebmax.upload(e_bmax);
    for (int32_t np : np_list) {
        std::vector<FpcubePlane> ep(np);
        for (int32_t p = 0; p < np; ++p) {
            float a = rng.next_f32(-1.0f, 1.0f);
            float b = rng.next_f32(-1.0f, 1.0f);
            float c = rng.next_f32(-1.0f, 1.0f);
            const float inv = 1.0f / std::max(1e-3f, std::sqrt(a * a + b * b + c * c));
            ep[p] = {-a * inv, -b * inv, -c * inv, (p % 3 == 0) ? 1e6f : 1.0f};
        }
        // Inject non-finite planes (NaN, +Inf, -Inf) when room permits.
        if (np >= 7) {
            ep[1].d = qnan;
            ep[2].d = pinf;
            ep[3].d = -pinf;
            ep[4].nx = qnan;
        }
        law33::GuardedBuf<FpcubePlane> d_ep(np);
        d_ep.upload(ep);
        d_ecf.poison_and_verify(30 + np);
        d_eef.poison_and_verify(70 + np);
        fpcube_cum_and_warp_cull_kernel<<<(edge_n + 3) / 4, 128>>>(
            d_ebmin.cptr(), d_ebmax.cptr(), d_ep.cptr(), d_ecf.ptr(), d_eef.ptr(), edge_n, np);
        CUDA_CHECK(cudaDeviceSynchronize());
        REQUIRE(d_ecf.verify_canaries("fpcube_partial") && d_eef.verify_canaries("fpcube_partial"),
                "Canary corrupted for partial-warp np=%d", np);
        const auto h_ecf = d_ecf.download();
        const auto h_eef = d_eef.download();
        for (int32_t i = 0; i < edge_n; ++i) {
            REQUIRE(h_eef[i] >= 1 && h_eef[i] <= np * 8,
                    "Partial-warp np=%d eval count out of bounds at box=%d: %d", np, i, h_eef[i]);
            bool is_bnd = false;
            const int32_t ref = cpu_exact_fpcube_oracle(
                e_bmin.data() + static_cast<size_t>(i) * 3,
                e_bmax.data() + static_cast<size_t>(i) * 3, ep, np, &is_bnd);
            REQUIRE(!(h_ecf[i] != 0 && ref == 0 && !is_bnd),
                    "Partial-warp np=%d false prune at box=%d", np, i);
            REQUIRE(!(h_ecf[i] == 0 && ref != 0),
                    "Partial-warp np=%d unexpected miss at box=%d", np, i);
            if ((i >= 60 && i <= 62) || i == 65 || i == 66) {
                REQUIRE(h_ecf[i] == 0, "Non-finite/inverted box=%d falsely pruned (np=%d)", i, np);
            }
        }
    }
    std::printf("PASS [7b] fpcube_partial_warps_and_edges: np={1,7,16,17,31,32}, init_mask, nonfinite_planes, inverted_boxes, 0 false prunes\n");

    // [7c] KD-tree unaligned/partial-warp dims (incl. >512 global fallback) + edge values.
    const int32_t dims[5] = {1, 17, 31, 127, 513};
    for (int32_t dim : dims) {
        const int32_t kn = 128, kq = 4, kk = 8;
        std::vector<float> hk(static_cast<size_t>(kn) * dim), hq(static_cast<size_t>(kq) * dim);
        for (int32_t i = 0; i < kn; ++i) {
            const float sc = (i % 16 == 0) ? 1e8f : ((i % 16 == 1) ? subn : ((i % 16 == 2) ? -1.0f : 1.0f));
            for (int32_t j = 0; j < dim; ++j) hk[static_cast<size_t>(i) * dim + j] = rng.next_f32(-1.0f, 1.0f) * sc;
        }
        for (int32_t q = 0; q < kq; ++q) {
            const float qs = (q == 0) ? 1e8f : ((q == 1) ? -1.0f : 1.0f);
            for (int32_t j = 0; j < dim; ++j) hq[static_cast<size_t>(q) * dim + j] = rng.next_f32(-1.0f, 1.0f) * qs;
        }
        KdTree dt = build_kdtree(hk, kn, dim, 8);
        std::vector<int32_t> r_id;
        std::vector<double> r_sc;
        brute_force_topk(hk, hq, kq, kn, dim, kk, r_id, r_sc);
        KdDevice ddev(dt, hk, hq, kq, kk);
        ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
            ddev.cent.cptr(), ddev.rad.cptr(), ddev.bmin.cptr(), ddev.bmax.cptr(),
            ddev.left.cptr(), ddev.right.cptr(), ddev.loff.cptr(), ddev.lcnt.cptr(), ddev.lids.cptr(),
            ddev.keys.cptr(), ddev.queries.cptr(),
            ddev.out_id.ptr(), ddev.out_sc.ptr(), ddev.dec.ptr(), ddev.pruned.ptr(),
            kq, kn, ddev.num_nodes, dim, kk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        REQUIRE(ddev.verify_all_canaries("kdtree_unaligned_dim"), "Canary corrupted dim=%d", dim);
        const auto got_id = ddev.out_id.download();
        const auto got_sc = ddev.out_sc.download();
        const auto got_dec = ddev.dec.download();
        const auto got_pr = ddev.pruned.download();
        for (int32_t q = 0; q < kq; ++q) {
            REQUIRE(got_dec[q] >= 1 && got_dec[q] <= kn && got_pr[q] >= 0 && got_pr[q] <= ddev.num_nodes,
                    "KD-tree dim=%d dec/pruned out of bounds q=%d dec=%d pr=%d", dim, q, got_dec[q], got_pr[q]);
        }
        for (int32_t i = 0; i < kq * kk; ++i) {
            REQUIRE(got_id[i] == r_id[i], "KD-tree dim=%d mismatch at %d: got=%d ref=%d",
                    dim, i, got_id[i], r_id[i]);
            const double ref_f = static_cast<double>(static_cast<float>(r_sc[i]));
            const double rel = std::fabs(static_cast<double>(got_sc[i]) - ref_f) /
                               std::max(1e-30, std::fabs(ref_f));
            REQUIRE(std::isfinite(got_sc[i]) && rel <= 1e-6,
                    "KD-tree dim=%d score mismatch at %d: got=%.6e ref=%.6e rel=%.3e",
                    dim, i, static_cast<double>(got_sc[i]), ref_f, rel);
        }
    }
    // Non-finite query safety check: NaN/+Inf/-Inf queries must not crash or corrupt canaries.
    {
        const int32_t kn = 64, dim = 32, kq = 3, kk = 4;
        std::vector<float> hk(static_cast<size_t>(kn) * dim), hq(static_cast<size_t>(kq) * dim, 1.0f);
        for (size_t i = 0; i < hk.size(); ++i) hk[i] = rng.next_f32(-1.0f, 1.0f);
        hq[0 * dim + 3] = qnan;
        hq[1 * dim + 5] = pinf;
        hq[2 * dim + 7] = -pinf;
        KdTree nt = build_kdtree(hk, kn, dim, 8);
        KdDevice ndev(nt, hk, hq, kq, kk);
        ES_CHECK(es_kv_kdtree_dual_bound_prune_f32(
            ndev.cent.cptr(), ndev.rad.cptr(), ndev.bmin.cptr(), ndev.bmax.cptr(),
            ndev.left.cptr(), ndev.right.cptr(), ndev.loff.cptr(), ndev.lcnt.cptr(), ndev.lids.cptr(),
            ndev.keys.cptr(), ndev.queries.cptr(),
            ndev.out_id.ptr(), ndev.out_sc.ptr(), ndev.dec.ptr(), ndev.pruned.ptr(),
            kq, kn, ndev.num_nodes, dim, kk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        REQUIRE(ndev.verify_all_canaries("kdtree_nonfinite_q"), "Canary corrupted on non-finite query");
        const auto ndec = ndev.dec.download();
        const auto npr = ndev.pruned.download();
        for (int32_t q = 0; q < kq; ++q) {
            REQUIRE(ndec[q] == kn && npr[q] == 0,
                    "Non-finite query q=%d falsely pruned rows (%d/%d, pr=%d)", q, ndec[q], kn, npr[q]);
        }
    }
    std::printf("PASS [7c] kdtree_unaligned_dims_and_nonfinite_q: dims={1,17,31,127,513} id+score exact, nonfinite decoded 100%%\n");

    // [8] Sabotage mutants: (a) OR instead of AND, (b) unguarded -Inf plane, (c) zero init mask.
    const int32_t sn = 1024;
    std::vector<float> s_bmin(static_cast<size_t>(sn) * 3), s_bmax(static_cast<size_t>(sn) * 3);
    for (int32_t i = 0; i < sn; ++i) {
        const float cx = rng.next_f32(-3.0f, 3.0f);
        const float cy = rng.next_f32(-3.0f, 3.0f);
        const float cz = rng.next_f32(-3.0f, 3.0f);
        const float hs = 0.5f;
        s_bmin[static_cast<size_t>(i) * 3 + 0] = cx - hs;
        s_bmax[static_cast<size_t>(i) * 3 + 0] = cx + hs;
        s_bmin[static_cast<size_t>(i) * 3 + 1] = cy - hs;
        s_bmax[static_cast<size_t>(i) * 3 + 1] = cy + hs;
        s_bmin[static_cast<size_t>(i) * 3 + 2] = cz - hs;
        s_bmax[static_cast<size_t>(i) * 3 + 2] = cz + hs;
    }
    std::vector<FpcubePlane> ninf_planes = planes;
    ninf_planes[0].d = -pinf;
    law33::GuardedBuf<FpcubePlane> d_ninf_planes(NP);
    d_ninf_planes.upload(ninf_planes);

    law33::GuardedBuf<float> d_sbmin(s_bmin.size()), d_sbmax(s_bmax.size());
    law33::GuardedBuf<int32_t> d_sm(sn);
    d_sbmin.upload(s_bmin);
    d_sbmax.upload(s_bmax);
    int32_t false_or = 0, false_ninf = 0, missed_zero = 0;
    for (int32_t mode = 0; mode < 3; ++mode) {
        d_sm.poison_and_verify(90 + mode);
        const FpcubePlane* pl_ptr = (mode == 1) ? d_ninf_planes.cptr() : d_planes.cptr();
        fpcube_sabotage_mutant_kernel<<<(sn + 3) / 4, 128>>>(
            d_sbmin.cptr(), d_sbmax.cptr(), pl_ptr, d_sm.ptr(), sn, NP, mode);
        CUDA_CHECK(cudaDeviceSynchronize());
        REQUIRE(d_sm.verify_canaries("sabotage_fpcube"), "Canary corrupted in sabotage mode=%d", mode);
        const auto h_sm = d_sm.download();
        for (int32_t i = 0; i < sn; ++i) {
            bool is_bnd = false;
            const int32_t ref = cpu_exact_fpcube_oracle(
                s_bmin.data() + static_cast<size_t>(i) * 3,
                s_bmax.data() + static_cast<size_t>(i) * 3,
                (mode == 1) ? ninf_planes : planes, NP, &is_bnd);
            if (mode == 0 && h_sm[i] != 0 && ref == 0 && !is_bnd) ++false_or;
            if (mode == 1 && h_sm[i] != 0 && ref == 0 && !is_bnd) ++false_ninf;
            if (mode == 2 && h_sm[i] == 0 && ref != 0) ++missed_zero;
        }
    }
    REQUIRE(false_or > 0 && false_ninf > 0 && missed_zero > 0,
            "Sabotage [8] failed to trigger mutants: false_or=%d false_ninf=%d missed_zero=%d",
            false_or, false_ninf, missed_zero);
    REQUIRE(!es_kv_cert::fpcube_is_strictly_outside(-INFINITY, 0.0) &&
                !es_kv_cert::fpcube_is_strictly_outside(NAN, 0.0) &&
                !es_kv_cert::fpcube_is_strictly_outside(INFINITY, 0.0) &&
                es_kv_cert::fpcube_is_strictly_outside(-1.0, 0.0),
            "Host fpcube_is_strictly_outside edge guard failed");
    std::printf("PASS [8] sabotage_fpcube_mutants: or_false_prunes=%d, ninf_false_prunes=%d, zero_init_misses=%d\n",
                false_or, false_ninf, missed_zero);
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    const bool quick = !args.bench;
    law33::run_canary_self_test(g_failures);
    test_invalid_args_and_poison();
    test_outlier_soundness(quick);
    test_overflow_fallback_and_bad_radius();
    test_sabotage_mutants();
    test_fpcube_cum_and_parity_and_roofline(quick);
    if (g_failures > 0) {
        std::fprintf(stderr, "FAIL: test_kdtree_outlier_soundness (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASS: test_kdtree_outlier_soundness\n");
    return 0;
}
