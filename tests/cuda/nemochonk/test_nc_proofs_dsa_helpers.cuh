#pragma once
// FP64 CPU reference helpers for DSA sparse-attention CUDA proofs.
static std::vector<double> ref_dsa_sparse_attn(
    const std::vector<half>& hq,
    const std::vector<half>& hk,
    const std::vector<half>& hv,
    const std::vector<int32_t>& hidx,
    int32_t rows,
    int32_t kv_len,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t topk,
    float sm_scale,
    int32_t q_pos_offset) {
    std::vector<double> ref(static_cast<size_t>(rows) * q_heads * head_dim, 0.0);
    const int32_t group = q_heads / kv_heads;
    std::vector<double> sc(topk);
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t climit = q_pos_offset + r;
        for (int32_t qh = 0; qh < q_heads; ++qh) {
            const int32_t kvh = qh / group;
            double mx = -1e300;
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t pos = hidx[static_cast<size_t>(r) * topk + k];
                if (pos < 0 || pos >= kv_len || pos > climit) {
                    sc[k] = -1e300;
                    continue;
                }
                double dot = 0.0;
                const half* qp = hq.data() + (static_cast<size_t>(r) * q_heads + qh) * head_dim;
                const half* kp = hk.data() + (static_cast<size_t>(pos) * kv_heads + kvh) * head_dim;
                for (int32_t d = 0; d < head_dim; ++d) {
                    dot += h_to_d(qp[d]) * h_to_d(kp[d]);
                }
                sc[k] = dot * static_cast<double>(sm_scale);
                if (sc[k] > mx) mx = sc[k];
            }
            double sum = 0.0;
            for (int32_t k = 0; k < topk; ++k) {
                if (sc[k] > -1e200) {
                    sc[k] = std::exp(sc[k] - mx);
                    sum += sc[k];
                } else {
                    sc[k] = 0.0;
                }
            }
            const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
            for (int32_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int32_t k = 0; k < topk; ++k) {
                    if (sc[k] > 0.0) {
                        const int32_t pos = hidx[static_cast<size_t>(r) * topk + k];
                        acc += sc[k] * h_to_d(hv[(static_cast<size_t>(pos) * kv_heads + kvh) * head_dim + d]);
                    }
                }
                ref[(static_cast<size_t>(r) * q_heads + qh) * head_dim + d] = acc * inv_sum;
            }
        }
    }
    return ref;
}

static void test_dsa_sparse_attn_guards_and_misaligned() {
    Rng rng(6006);
    const int32_t rows = 2;
    const int32_t kv_len = 64;
    const int32_t topk = 16;
    const int32_t q_heads = 8;
    const int32_t kv_heads = 2;
    const int32_t head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<half> hq(rows * q_heads * head_dim);
    std::vector<half> hk(kv_len * kv_heads * head_dim);
    std::vector<half> hv(kv_len * kv_heads * head_dim);
    for (auto& v : hq) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& v : hk) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
    for (auto& v : hv) v = f32_to_h(rng.uniform(-0.8f, 0.8f));
    std::vector<int32_t> hidx(rows * topk);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t k = 0; k < topk; ++k) hidx[r * topk + k] = (r * 7 + k * 3) % kv_len;
    }

    // (a) Host API guard: kv_len > topk && idx_topk == nullptr
    {
        GuardedBuf<half> gq(hq.size()), gk(hk.size()), gv(hv.size()), gout(hq.size());
        gq.upload(hq);
        gk.upload(hk);
        gv.upload(hv);
        gout.poison_and_verify();
        es_status_t st = es_nc_dsa_sparse_attn_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), nullptr, gout.ptr(),
            rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, kv_len - rows, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = (st == ES_ERR_INVALID_ARG) && gout.verify_poison_intact() &&
                  gout.verify_canaries("dsa_null_host");
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        report("bug9_dsa_sparse_attn_null_topk_host", ok, e, 0.0, 0.0,
               "[ES_ERR_INVALID_ARG, poison intact]");
    }

    // (b) Device-side guard in nc_dsa_sparse_attn_f16_impl via batched_dpos
    {
        GuardedBuf<half> gq(q_heads * head_dim), gk(hk.size()), gv(hv.size()), gout(q_heads * head_dim);
        gq.upload(std::vector<half>(hq.begin(), hq.begin() + q_heads * head_dim));
        gk.upload(hk); gv.upload(hv);
        gout.poison_and_verify();
        void* pk = gk.ptr();
        void* pv = gv.ptr();
        void** dpk = nullptr; void** dpv = nullptr;
        CUDA_CHECK(cudaMalloc(&dpk, sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&dpv, sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dpk, &pk, sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpv, &pv, sizeof(void*), cudaMemcpyHostToDevice));
        GuardedBuf<int32_t> gslot(1), gpos(1);
        gslot.upload(std::vector<int32_t>{0});
        gpos.upload(std::vector<int32_t>{kv_len - 1});

        ES_CHECK(es_nc_dsa_sparse_attn_batched_dpos_f16(
            gq.cptr(), dpk, dpv, nullptr, gout.ptr(),
            gslot.cptr(), gpos.cptr(), 1, q_heads, kv_heads, head_dim, topk, sm_scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        std::vector<double> zref(q_heads * head_dim, 0.0);
        Err e = compare_f16_vs_f64(got, zref);
        bool cok = gout.verify_canaries("dsa_null_dev");
        report("bug9_dsa_sparse_attn_null_topk_device", cok && !e.has_nan_inf && e.max_abs == 0.0,
               e, 0.0, 0.0, "[zeroed cleanly, canary intact]");
        CUDA_CHECK(cudaFree(dpk));
        CUDA_CHECK(cudaFree(dpv));
    }

    // (c) 2-byte-shifted misaligned pointers vs aligned baseline & FP64 ref
    {
        GuardedBuf<half> gq_a(hq.size(), 0), gk_a(hk.size(), 0), gv_a(hv.size(), 0), go_a(hq.size(), 0);
        GuardedBuf<half> gq_m(hq.size(), 2), gk_m(hk.size(), 2), gv_m(hv.size(), 2), go_m(hq.size(), 2);
        GuardedBuf<int32_t> gidx(hidx.size());
        gq_a.upload(hq);
        gk_a.upload(hk);
        gv_a.upload(hv);
        go_a.poison_and_verify();
        gq_m.upload(hq);
        gk_m.upload(hk);
        gv_m.upload(hv);
        go_m.poison_and_verify();
        gidx.upload(hidx);

        ES_CHECK(es_nc_dsa_sparse_attn_f16(
            gq_a.cptr(), gk_a.cptr(), gv_a.cptr(), gidx.cptr(), go_a.ptr(),
            rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, kv_len - rows, nullptr));
        ES_CHECK(es_nc_dsa_sparse_attn_f16(
            gq_m.cptr(), gk_m.cptr(), gv_m.cptr(), gidx.cptr(), go_m.ptr(),
            rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, kv_len - rows, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto oa = go_a.download();
        auto om = go_m.download();
        std::vector<double> oa_d(oa.size());
        for (size_t i = 0; i < oa.size(); ++i) oa_d[i] = h_to_d(oa[i]);
        Err e_par = compare_f16_vs_f64(om, oa_d);
        auto ref = ref_dsa_sparse_attn(hq, hk, hv, hidx, rows, kv_len, q_heads, kv_heads,
                                       head_dim, topk, sm_scale, kv_len - rows);
        Err e_ref = compare_f16_vs_f64(om, ref);
        bool cok = go_m.verify_canaries("dsa_misalign_out") && gq_m.verify_canaries("dsa_misalign_q");
        char extra[96];
        std::snprintf(extra, sizeof(extra), "[vs_aligned max_abs=%.4g]", e_par.max_abs);
        report("bug16_dsa_sparse_attn_2B_misaligned",
               cok && !e_ref.has_nan_inf && e_ref.max_abs <= 3e-3 && e_ref.rel_l2 <= 2e-3 &&
                   e_par.max_abs <= 3e-3,
               e_ref, 3e-3, 2e-3, extra);
    }
}

static void test_dsa_sparse_attn_32h_topk2048(int32_t head_dim) {
    Rng rng(6100u + static_cast<uint32_t>(head_dim));
    const int32_t rows = 1;
    const int32_t kv_len = 4096;  // > topk=2048 to exercise sparse gather path
    const int32_t topk = 2048;
    const int32_t q_heads = 32;
    const int32_t kv_heads = 2;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<half> hq(static_cast<size_t>(q_heads) * head_dim);
    std::vector<half> hk(static_cast<size_t>(kv_len) * kv_heads * head_dim);
    std::vector<half> hv(static_cast<size_t>(kv_len) * kv_heads * head_dim);
    for (auto& v : hq) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& v : hk) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
    for (auto& v : hv) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
    std::vector<int32_t> hidx(topk);
    for (int32_t k = 0; k < topk; ++k) {
        hidx[k] = (k * 2) % kv_len;  // strided gather across full 4096 cache
    }

    auto ref = ref_dsa_sparse_attn(hq, hk, hv, hidx, rows, kv_len, q_heads, kv_heads,
                                   head_dim, topk, sm_scale, kv_len - 1);

    GuardedBuf<half> gq(hq.size()), gk(hk.size()), gv(hv.size()), gout(hq.size());
    GuardedBuf<int32_t> gidx(hidx.size());
    gq.upload(hq);
    gk.upload(hk);
    gv.upload(hv);
    gidx.upload(hidx);
    gout.poison_and_verify();

    ES_CHECK(es_nc_dsa_sparse_attn_f16(
        gq.cptr(), gk.cptr(), gv.cptr(), gidx.cptr(), gout.ptr(),
        rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, kv_len - 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = gout.download();
    bool cok = gout.verify_canaries("dsa_32h_out");
    Err e = compare_f16_vs_f64(got, ref);

    // Minimum unique bytes moved (K + V fetched for topk indices across kv_heads + q + idx + out).
    const double kv_unique_bytes = static_cast<double>(topk) * kv_heads * head_dim * 2.0 * 2.0;
    const double io_bytes = static_cast<double>(q_heads * head_dim * 2) * 2.0 +
                            static_cast<double>(topk) * 4.0;
    const double min_bytes = kv_unique_bytes + io_bytes;
    RooflineMetrics rm = measure_roofline(5, 50, min_bytes, [&]() {
        ES_CHECK(es_nc_dsa_sparse_attn_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), gidx.cptr(), gout.ptr(),
            rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, kv_len - 1, nullptr));
    });

    char name[64];
    std::snprintf(name, sizeof(name), "dsa_sparse_attn_32h_topk2048_hd%d_roofline", head_dim);
    char note[96];
    std::snprintf(note, sizeof(note), "q=32,kv=2,kv_len=%d,topk=%d,hd=%d", kv_len, topk, head_dim);
    report_roofline(name,
                    cok && !e.has_nan_inf && e.max_abs <= 5e-3 && e.rel_l2 <= 3e-3,
                    e, 5e-3, 3e-3, rm,
                    "32-CTA sparse strided KV gather (2-8MB L2-hot)", note);
    if (head_dim == 256) std::printf("BENCH nc_dsa_attn_32h_hd256_us %.4f\n", rm.ms * 1000.0);
}

static void test_dsa_indexer_topk_nan_ties_and_393k() {
    Rng rng(9009);

    // (a) Adversarial NaN rejection at N=4096, topk=64
    {
        const int32_t kv_len = 4096, topk = 64, h_idx = 4, d_idx = 128;
        std::vector<half> hq(h_idx * d_idx), hk(static_cast<size_t>(kv_len) * d_idx), hw(h_idx);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& v : hk) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& v : hw) v = f32_to_h(rng.uniform(0.2f, 1.0f));
        const int32_t nan_rows[4] = {0, 17, 255, 2048};
        for (int32_t nr : nan_rows) hk[static_cast<size_t>(nr) * d_idx] = nan_h();

        GuardedBuf<half> gq(hq.size()), gk(hk.size()), gw(hw.size());
        GuardedBuf<int32_t> gout(topk);
        gq.upload(hq);
        gk.upload(hk);
        gw.upload(hw);
        gout.poison_and_verify();

        ES_CHECK(es_nc_dsa_indexer_topk_f16(
            gq.cptr(), gk.cptr(), gw.cptr(), gout.ptr(),
            1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        int nan_hits = 0;
        for (int32_t idx : got) {
            for (int32_t nr : nan_rows) {
                if (idx == nr) ++nan_hits;
            }
        }
        Err e;
        e.max_abs = static_cast<double>(nan_hits);
        bool cok = gout.verify_canaries("dsa_topk_nan");
        report("bug19_dsa_indexer_topk_rejects_nan", cok && nan_hits == 0, e, 0.0, 0.0,
               "[N=4096, topk=64, NaN rows {0,17,255,2048}]");
    }

    // (b) Exact lowest-index tie-breaking across multi-CTA radix gather (all-zero & all-NaN)
    {
        const int32_t kv_len = 8192, topk = 2048, h_idx = 4, d_idx = 128;
        std::vector<half> hq(h_idx * d_idx, f32_to_h(0.0f));
        std::vector<half> hw(h_idx, f32_to_h(1.0f));
        std::vector<half> hk_zero(static_cast<size_t>(kv_len) * d_idx, f32_to_h(0.0f));
        std::vector<half> hk_nan(static_cast<size_t>(kv_len) * d_idx, nan_h());

        GuardedBuf<half> gq(hq.size()), gk(hk_zero.size()), gw(hw.size());
        GuardedBuf<int32_t> gout(topk);
        gq.upload(hq); gw.upload(hw);

        int32_t bad_zero = 0, bad_nan = 0;
        gk.upload(hk_zero);
        gout.poison_and_verify();
        ES_CHECK(es_nc_dsa_indexer_topk_f16(
            gq.cptr(), gk.cptr(), gw.cptr(), gout.ptr(),
            1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto gz = gout.download();
        for (int32_t i = 0; i < topk; ++i) {
            if (gz[i] != i) ++bad_zero;
        }
        bool cok = gout.verify_canaries("dsa_topk_ties_zero");

        gk.upload(hk_nan);
        gout.poison_and_verify();
        ES_CHECK(es_nc_dsa_indexer_topk_f16(
            gq.cptr(), gk.cptr(), gw.cptr(), gout.ptr(),
            1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto gn = gout.download();
        for (int32_t i = 0; i < topk; ++i) {
            if (gn[i] != i) ++bad_nan;
        }
        cok = cok && gout.verify_canaries("dsa_topk_ties_nan");

        Err e;
        e.max_abs = static_cast<double>(bad_zero + bad_nan);
        char extra[96];
        std::snprintf(extra, sizeof(extra), "[N=8192,topk=2048,bad_zero=%d,bad_nan=%d]", bad_zero, bad_nan);
        report("bug19_dsa_indexer_topk_all_ties_and_all_nan",
               cok && bad_zero == 0 && bad_nan == 0, e, 0.0, 0.0, extra);
    }

    // (c) FULL-SCALE dsa_indexer_topk at N=393,216, topk=2048, h_idx=4, d_idx=128
    {
        const int32_t kv_len = 393216;
        const int32_t topk = 2048;
        const int32_t h_idx = 4;
        const int32_t d_idx = 128;

        std::vector<half> hq(h_idx * d_idx), hw(h_idx);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& v : hw) v = f32_to_h(rng.uniform(0.2f, 1.0f));

        std::vector<half> hk(static_cast<size_t>(kv_len) * d_idx);
        const float w_scale = 1.0f / std::sqrt(static_cast<float>(h_idx * d_idx));
        std::vector<std::pair<float, int32_t>> ref_scores(kv_len);
        auto score_j = [&](int32_t j) {
            float sc = 0.0f;
            const half* kv = hk.data() + static_cast<size_t>(j) * d_idx;
            for (int32_t h = 0; h < h_idx; ++h) {
                float dot = 0.0f; const half* qv = hq.data() + h * d_idx;
                for (int32_t d = 0; d < d_idx; ++d) dot += __half2float(kv[d]) * __half2float(qv[d]);
                sc += (__half2float(hw[h]) * w_scale) * (dot > 0.0f ? dot : 0.0f);
            }
            ref_scores[j] = {sc, j};
        };
        if (g_quick_mode) {
            parallel_for(kv_len, [&](int32_t j) {
                Rng lrng(9009u ^ (static_cast<uint32_t>(j + 1) * 0x9E3779B9u));
                half* kv = hk.data() + static_cast<size_t>(j) * d_idx;
                for (int32_t d = 0; d < d_idx; ++d) kv[d] = f32_to_h(lrng.uniform(-0.25f, 0.25f));
                score_j(j);
            }, 8);
        } else {
            for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_h(rng.uniform(-0.25f, 0.25f));
            for (int32_t j = 0; j < kv_len; ++j) score_j(j);
        }
        std::partial_sort(
            ref_scores.begin(), ref_scores.begin() + topk, ref_scores.end(),
            [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
        std::vector<int32_t> ref_set(topk);
        for (int32_t i = 0; i < topk; ++i) ref_set[i] = ref_scores[i].second;
        std::sort(ref_set.begin(), ref_set.end());
        const float thresh_score = ref_scores[topk - 1].first;

        GuardedBuf<half> gq(hq.size()), gk(hk.size()), gw(hw.size());
        GuardedBuf<int32_t> gout(topk);
        gq.upload(hq);
        gk.upload(hk);
        gw.upload(hw);
        gout.poison_and_verify();

        ES_CHECK(es_nc_dsa_indexer_topk_f16(
            gq.cptr(), gk.cptr(), gw.cptr(), gout.ptr(),
            1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        bool cok = gout.verify_canaries("dsa_topk_393k");

        int32_t exact_matches = 0;
        std::vector<float> score_by_idx(kv_len);
        for (const auto& p : ref_scores) score_by_idx[p.second] = p.first;
        int32_t bad_non_tie = 0;
        for (int32_t idx : got) {
            if (idx < 0 || idx >= kv_len) {
                ++bad_non_tie;
                continue;
            }
            if (std::binary_search(ref_set.begin(), ref_set.end(), idx)) {
                ++exact_matches;
            } else if (std::fabs(score_by_idx[idx] - thresh_score) > 1e-3f) {
                ++bad_non_tie;
            }
        }

        const double min_bytes = static_cast<double>(kv_len) * d_idx * 2.0 +
                                 static_cast<double>(kv_len) * 4.0 +
                                 static_cast<double>(topk) * 4.0;
        RooflineMetrics rm = measure_roofline(3, 20, min_bytes, [&]() {
            ES_CHECK(es_nc_dsa_indexer_topk_f16(
                gq.cptr(), gk.cptr(), gw.cptr(), gout.ptr(),
                1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr));
        });

        Err e;
        e.max_abs = static_cast<double>(bad_non_tie);
        e.rel_l2 = 1.0 - static_cast<double>(exact_matches) / static_cast<double>(topk);
        char note[64];
        std::snprintf(note, sizeof(note), "match=%d/%d bad=%d", exact_matches, topk, bad_non_tie);
        report_roofline("nc_dsa_indexer_topk_393216_parity_roofline",
                        cok && bad_non_tie == 0, e, 0.0, 0.05, rm,
                        "multi-CTA 11/11/10-bit radix select + 1-CTA bitonic sort", note);
    }
}
#include "es_kernels/nemochonk.h"
