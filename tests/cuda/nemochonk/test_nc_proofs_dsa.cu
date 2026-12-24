// Domain Proof Suite: NemoChonk DSA Indexer Top-K & Sparse Attention — nc_gdp_dsa.cu
//
// Mathematical spec:
//   1. Indexer scoring (host + batched_dpos):
//      s[j] = rsqrt(h_idx * d_idx) * sum_{h=0}^{h_idx-1} w[h] * max(0, dot(k_idx[j], q_idx[h]))
//      Top-K selects exact K highest finite scores with lowest-index tie-breaking;
//      NaN maps to ordinal key 0u (< -Inf < finite) and is rejected when >= K finite scores exist.
//   2. Multi-CTA parallel 3-pass radix select (11 / 11 / 10-bit MSB) with exact tie-break finalize.
//   3. kv_append_batched_dpos: writes k/v/idx_k at row d_positions[b] of slot d_slot_ids[b],
//      skipping sid < 0, pos < 0, or pos >= kv_cap.
//   4. Sparse & TC causal prefill attention (0 < head_dim <= 256, hd in {128, 256}):
//      out[qh] = softmax(sm_scale * q[qh] @ K[idx]^T) @ V[idx] with causal mask.
//
// Analytical error-bound derivation:
//   - Top-K parity: exact set match vs CPU FP32 scores with bad_non_tie == 0.
//   - kv_append_batched_dpos: bit-exact copy (max_abs == 0.0), OOB/sid=-1 leave poison intact.
//   - Sparse & TC attention: FP16 io, FP32 softmax -> max_abs <= 5e-3, rel_l2 <= 3e-3 vs FP64.
//
// Adversarial invariants:
//   - Law 33 canary poison + 1-byte tail sabotage self-test fires RED.
//   - kv_len > topk && idx_topk == nullptr -> ES_ERR_INVALID_ARG (host) / zeroed (device).
//   - 2-byte-misaligned pointers match 16B-aligned baseline and FP64 ref.
//   - NaN rows in k_idx rejected; all-equal and all-NaN tie-break return [0..K-1].
//   - batched_dpos handles pos = 0, pos = -1, sid = -1, pos = kv_cap (OOB), null idx_k_in.
//
// Roofline formula (device-probed memory bandwidth roof):
//   - Indexer top-k (N=393,216 & batched_dpos 2x32,768): k_idx_r + scores_w + out_w.
//   - Sparse/TC attn (q=32,kv=2,hd in {128,256}): unique KV + q + out (+ idx).

#include "nc_proof_common.cuh"
#include "../../../kernels/cuda/nemochonk/nc_dsa_fp8_common.cuh"

extern "C" {
es_status_t es_nc_dsa_indexer_prewarm_scratch(int32_t max_batch_size, es_stream_t stream);
es_status_t es_nc_dsa_attn_prewarm_scratch(int32_t max_batch_size, int32_t max_q_heads,
                                           int32_t max_head_dim, es_stream_t stream);
es_status_t es_nc_dsa_attn_mqa_prewarm_scratch(int32_t max_batch_size, int32_t max_q_heads,
                                               int32_t max_head_dim, es_stream_t stream);
es_status_t es_nc_dsa_indexer_fp8_prewarm_scratch(int32_t max_batch_size, es_stream_t stream);
es_status_t es_nc_dsa_kv_quant_append_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* k_fp8, float* k_scale, void* v_fp8, float* v_scale, void* idx_k_fp8, float* idx_k_scale,
    int32_t rows, int32_t dst_pos, int32_t kv_heads, int32_t head_dim, int32_t idx_dim, int32_t kv_cap, es_stream_t stream);
es_status_t es_nc_dsa_kv_append_batched_dpos_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* const* k_fp8_ptrs, float* const* k_scale_ptrs, void* const* v_fp8_ptrs, float* const* v_scale_ptrs,
    void* const* idx_k_fp8_ptrs, float* const* idx_k_scale_ptrs, const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t kv_heads, int32_t head_dim, int32_t idx_dim, int32_t kv_cap, es_stream_t stream);
es_status_t es_nc_dsa_sparse_attn_fp8(
    const void* q_f16, const void* k_fp8, const float* k_scale, const void* v_fp8, const float* v_scale,
    const int32_t* idx_topk, void* out_f16, int32_t rows, int32_t kv_len, int32_t q_heads,
    int32_t kv_heads, int32_t head_dim, int32_t topk, float sm_scale, int32_t q_pos_offset, es_stream_t stream);
es_status_t es_nc_dsa_sparse_attn_batched_dpos_fp8(
    const void* q_f16, void* const* k_fp8_ptrs, float* const* k_scale_ptrs,
    void* const* v_fp8_ptrs, float* const* v_scale_ptrs, const int32_t* idx_topk, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions, int32_t batch_size, int32_t q_heads,
    int32_t kv_heads, int32_t head_dim, int32_t topk, float sm_scale, es_stream_t stream);
es_status_t es_nc_dsa_indexer_topk_fp8(
    const void* q_idx_f16, const void* k_idx_fp8, const float* k_idx_scale, const void* w_idx_f16,
    int32_t* out_topk, int32_t num_queries, int32_t kv_len, int32_t q_pos_offset,
    int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream);
es_status_t es_nc_dsa_indexer_topk_batched_dpos_fp8(
    const void* q_idx_f16, void* const* k_idx_fp8_ptrs, float* const* k_idx_scale_ptrs,
    const void* w_idx_f16, int32_t* out_topk, const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream);
}

namespace {

using namespace nc_proof;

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
        gq.upload(hq); gk.upload(hk); gv.upload(hv);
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
        gq_a.upload(hq); gk_a.upload(hk); gv_a.upload(hv); go_a.poison_and_verify();
        gq_m.upload(hq); gk_m.upload(hk); gv_m.upload(hv); go_m.poison_and_verify();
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
    gq.upload(hq); gk.upload(hk); gv.upload(hv); gidx.upload(hidx);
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
        gq.upload(hq); gk.upload(hk); gw.upload(hw);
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
        gq.upload(hq); gk.upload(hk); gw.upload(hw);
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

static void test_dsa_sparse_attn_tc_prefill_1024(int32_t head_dim) {
    Rng rng(6500u + static_cast<uint32_t>(head_dim));
    const int32_t rows = 1024, kv_len = 1024, topk = 2048;
    const int32_t q_heads = 32, kv_heads = 2;
    const int32_t group = q_heads / kv_heads;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<half> hq(static_cast<size_t>(rows) * q_heads * head_dim);
    std::vector<half> hk(static_cast<size_t>(kv_len) * kv_heads * head_dim);
    std::vector<half> hv(static_cast<size_t>(kv_len) * kv_heads * head_dim);
    for (auto& v : hq) v = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& v : hk) v = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& v : hv) v = f32_to_h(rng.uniform(-0.4f, 0.4f));

    GuardedBuf<half> gq(hq.size()), gk(hk.size()), gv(hv.size()), gout(hq.size());
    gq.upload(hq); gk.upload(hk); gv.upload(hv);
    gout.poison_and_verify();

    ES_CHECK(es_nc_dsa_sparse_attn_f16(
        gq.cptr(), gk.cptr(), gv.cptr(), nullptr, gout.ptr(),
        rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = gout.download();
    bool cok = gout.verify_canaries("dsa_tc_prefill_out");

    const int32_t check_rows[] = {0, 1, 15, 16, 63, 64, 511, 512, 1022, 1023};
    Err e;
    double num = 0.0, den = 0.0;
    std::vector<double> sc(kv_len);
    for (int32_t r : check_rows) {
        for (int32_t qh = 0; qh < q_heads; ++qh) {
            const int32_t kvh = qh / group;
            double mx = -1e300;
            const half* qp = hq.data() + (static_cast<size_t>(r) * q_heads + qh) * head_dim;
            for (int32_t t = 0; t <= r; ++t) {
                const half* kp = hk.data() + (static_cast<size_t>(t) * kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (int32_t d = 0; d < head_dim; ++d) dot += h_to_d(qp[d]) * h_to_d(kp[d]);
                sc[t] = dot * static_cast<double>(sm_scale);
                if (sc[t] > mx) mx = sc[t];
            }
            double sum = 0.0;
            for (int32_t t = 0; t <= r; ++t) {
                sc[t] = std::exp(sc[t] - mx);
                sum += sc[t];
            }
            const double inv = 1.0 / sum;
            for (int32_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int32_t t = 0; t <= r; ++t) {
                    acc += sc[t] * h_to_d(hv[(static_cast<size_t>(t) * kv_heads + kvh) * head_dim + d]);
                }
                const double ref_v = acc * inv;
                const double got_v = h_to_d(got[(static_cast<size_t>(r) * q_heads + qh) * head_dim + d]);
                if (!std::isfinite(got_v)) {
                    e.has_nan_inf = true;
                    e.max_abs = std::numeric_limits<double>::infinity();
                    continue;
                }
                const double df = std::fabs(got_v - ref_v);
                if (df > e.max_abs) e.max_abs = df;
                num += df * df;
                den += ref_v * ref_v;
            }
        }
    }
    e.rel_l2 = std::sqrt(num / (den + 1e-24));

    const double min_bytes = static_cast<double>(hq.size() + hk.size() + hv.size() + got.size()) * 2.0;
    RooflineMetrics rm = measure_roofline(3, 20, min_bytes, [&]() {
        ES_CHECK(es_nc_dsa_sparse_attn_f16(
            gq.cptr(), gk.cptr(), gv.cptr(), nullptr, gout.ptr(),
            rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, 0, nullptr));
    });
    const double flops = 2.0 * q_heads * static_cast<double>(rows) * (static_cast<double>(rows) + 1.0) * head_dim;
    const double tflops = (rm.ms > 0.0) ? ((flops / 1e12) / (rm.ms / 1e3)) : 0.0;
    char name[64];
    std::snprintf(name, sizeof(name), "nc_dsa_sparse_attn_tc_prefill_1024_hd%d", head_dim);
    char note[96];
    std::snprintf(note, sizeof(note), "causal_tc %.1f TFLOP/s q=32,kv=2,seq=1024", tflops);
    report_roofline(name, cok && !e.has_nan_inf && e.max_abs <= 5e-3 && e.rel_l2 <= 3e-3,
                    e, 5e-3, 3e-3, rm, "compute-bound mma.sync.m16n8k16 causal FA2", note);
}

static void test_dsa_kv_append_batched_dpos() {
    Rng rng(6700);
    const int32_t batch = 4, num_slots = 3, kv_dim = 512, idx_dim = 128, kv_cap = 128;
    std::vector<int32_t> slot_ids = {2, 0, -1, 1};
    std::vector<int32_t> positions = {0, kv_cap - 1, 5, kv_cap};  // pos=0, last valid, sid=-1, OOB pos==kv_cap

    std::vector<std::unique_ptr<GuardedBuf<half>>> gkc, gvc, gic;
    std::vector<void*> pk(num_slots), pv(num_slots), pi(num_slots);
    for (int32_t s = 0; s < num_slots; ++s) {
        gkc.emplace_back(new GuardedBuf<half>(static_cast<size_t>(kv_cap) * kv_dim));
        gvc.emplace_back(new GuardedBuf<half>(static_cast<size_t>(kv_cap) * kv_dim));
        gic.emplace_back(new GuardedBuf<half>(static_cast<size_t>(kv_cap) * idx_dim));
        gkc[s]->poison_and_verify();
        gvc[s]->poison_and_verify();
        gic[s]->poison_and_verify();
        pk[s] = gkc[s]->ptr(); pv[s] = gvc[s]->ptr(); pi[s] = gic[s]->ptr();
    }
    void** dpk = nullptr; void** dpv = nullptr; void** dpi = nullptr;
    CUDA_CHECK(cudaMalloc(&dpk, num_slots * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dpv, num_slots * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dpi, num_slots * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(dpk, pk.data(), num_slots * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpv, pv.data(), num_slots * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpi, pi.data(), num_slots * sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<half> hki(batch * kv_dim), hvi(batch * kv_dim), hii(batch * idx_dim);
    for (auto& v : hki) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& v : hvi) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
    for (auto& v : hii) v = f32_to_h(rng.uniform(-1.0f, 1.0f));

    GuardedBuf<half> gki(hki.size()), gvi(hvi.size()), gii(hii.size());
    GuardedBuf<int32_t> gsl(batch), gpo(batch);
    gki.upload(hki); gvi.upload(hvi); gii.upload(hii);
    gsl.upload(slot_ids); gpo.upload(positions);

    ES_CHECK(es_nc_dsa_kv_append_batched_dpos_f16(
        gki.cptr(), gvi.cptr(), gii.cptr(), dpk, dpv, dpi,
        gsl.cptr(), gpo.cptr(), batch, kv_dim, idx_dim, kv_cap, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    bool ok_bits = true, cok = true;
    for (int32_t s = 0; s < num_slots; ++s) {
        cok = cok && gkc[s]->verify_canaries("kv_app_k") &&
              gvc[s]->verify_canaries("kv_app_v") && gic[s]->verify_canaries("kv_app_i");
    }
    auto check_slot = [&](int32_t s, int32_t written_b, int32_t written_pos) {
        auto dk = gkc[s]->download();
        auto dv = gvc[s]->download();
        auto di = gic[s]->download();
        for (int32_t p = 0; p < kv_cap; ++p) {
            if (p == written_pos) {
                if (std::memcmp(&dk[p * kv_dim], &hki[written_b * kv_dim], kv_dim * 2) != 0) ok_bits = false;
                if (std::memcmp(&dv[p * kv_dim], &hvi[written_b * kv_dim], kv_dim * 2) != 0) ok_bits = false;
                if (std::memcmp(&di[p * idx_dim], &hii[written_b * idx_dim], idx_dim * 2) != 0) ok_bits = false;
            } else {
                uint16_t rk = 0, rv = 0, ri = 0;
                std::memcpy(&rk, &dk[p * kv_dim], 2);
                std::memcpy(&rv, &dv[p * kv_dim], 2);
                std::memcpy(&ri, &di[p * idx_dim], 2);
                if (rk != kPoisonNanF16 || rv != kPoisonNanF16 || ri != kPoisonNanF16) ok_bits = false;
            }
        }
    };
    check_slot(2, 0, 0);
    check_slot(0, 1, kv_cap - 1);
    check_slot(1, -1, -1);  // OOB pos == kv_cap must leave all rows poisoned

    // Optional null idx_k_in + idx_dim=0 + invalid kv_cap=0
    es_status_t st_noidx = es_nc_dsa_kv_append_batched_dpos_f16(
        gki.cptr(), gvi.cptr(), nullptr, dpk, dpv, nullptr,
        gsl.cptr(), gpo.cptr(), batch, kv_dim, 0, kv_cap, nullptr);
    es_status_t st_bad = es_nc_dsa_kv_append_batched_dpos_f16(
        gki.cptr(), gvi.cptr(), gii.cptr(), dpk, dpv, dpi,
        gsl.cptr(), gpo.cptr(), batch, kv_dim, idx_dim, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    bool ok_g = (st_noidx == ES_OK) && (st_bad == ES_ERR_INVALID_ARG);

    const double min_bytes = static_cast<double>(2 * (kv_dim * 2 + idx_dim)) * 2.0 * 2.0;
    RooflineMetrics rm = measure_roofline(10, 100, min_bytes, [&]() {
        ES_CHECK(es_nc_dsa_kv_append_batched_dpos_f16(
            gki.cptr(), gvi.cptr(), gii.cptr(), dpk, dpv, dpi,
            gsl.cptr(), gpo.cptr(), batch, kv_dim, idx_dim, kv_cap, nullptr));
    });
    Err e;
    e.max_abs = (cok && ok_bits && ok_g) ? 0.0 : 1.0;
    report_roofline("nc_dsa_kv_append_batched_dpos_f16_roofline",
                    cok && ok_bits && ok_g, e, 0.0, 0.0, rm,
                    "9.2KB scatter-append launch-bound",
                    "pos={0,127,OOB=128},sid=-1,null_idx_ok");

    CUDA_CHECK(cudaFree(dpk)); CUDA_CHECK(cudaFree(dpv)); CUDA_CHECK(cudaFree(dpi));
}

static void test_dsa_indexer_topk_batched_dpos() {
    Rng rng(6800);
    const int32_t h_idx = 4, d_idx = 128;

    // (a) Mixed boundary batch: pos={0, 4095, 8191(NaNs), -1}, topk=64, sid={2, 0, 1, 0}
    {
        const int32_t batch = 4, topk = 64, cap = 8192, num_slots = 3;
        std::vector<int32_t> slot_ids = {2, 0, 1, 0};
        std::vector<int32_t> positions = {0, 4095, 8191, -1};

        std::vector<std::vector<half>> hk(num_slots, std::vector<half>(static_cast<size_t>(cap) * d_idx));
        std::vector<std::unique_ptr<GuardedBuf<half>>> gkc;
        std::vector<void*> pk(num_slots);
        for (int32_t s = 0; s < num_slots; ++s) {
            for (auto& v : hk[s]) v = f32_to_h(rng.uniform(-0.3f, 0.3f));
            if (s == 1) {
                for (int32_t nr : {0, 17, 255, 2048}) hk[s][static_cast<size_t>(nr) * d_idx] = nan_h();
            }
            gkc.emplace_back(new GuardedBuf<half>(hk[s].size()));
            gkc[s]->upload(hk[s]);
            pk[s] = gkc[s]->ptr();
        }
        void** dpk = nullptr;
        CUDA_CHECK(cudaMalloc(&dpk, num_slots * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dpk, pk.data(), num_slots * sizeof(void*), cudaMemcpyHostToDevice));

        std::vector<half> hq(batch * h_idx * d_idx), hw(batch * h_idx);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (auto& v : hw) v = f32_to_h(rng.uniform(0.2f, 1.0f));
        GuardedBuf<half> gq(hq.size()), gw(hw.size());
        GuardedBuf<int32_t> gout(batch * topk), gsl(batch), gpo(batch);
        gq.upload(hq); gw.upload(hw); gsl.upload(slot_ids); gpo.upload(positions);
        gout.poison_and_verify();

        ES_CHECK(es_nc_dsa_indexer_topk_batched_dpos_f16(
            gq.cptr(), dpk, gw.cptr(), gout.ptr(), gsl.cptr(), gpo.cptr(),
            batch, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        bool cok = gout.verify_canaries("topk_bdpos_mix");

        bool ok_p0 = (got[0] == 0);
        bool ok_neg = true;
        for (int32_t i = 0; i < topk; ++i) {
            if (got[3 * topk + i] != -1) ok_neg = false;
        }
        int32_t bad_nan = 0, bad_b1 = 0, bad_b2 = 0;
        const float w_scale = 1.0f / std::sqrt(static_cast<float>(h_idx * d_idx));
        auto check_batch = [&](int32_t b, int32_t sid, int32_t valid_len, int32_t& bad_cnt, bool check_nan) {
            std::vector<std::pair<float, int32_t>> ref_sc(valid_len);
            std::vector<float> sby(valid_len);
            for (int32_t j = 0; j < valid_len; ++j) {
                float sc = 0.0f;
                const half* kv = hk[sid].data() + static_cast<size_t>(j) * d_idx;
                for (int32_t h = 0; h < h_idx; ++h) {
                    float dot = 0.0f;
                    const half* qv = hq.data() + (b * h_idx + h) * d_idx;
                    for (int32_t d = 0; d < d_idx; ++d) dot += __half2float(kv[d]) * __half2float(qv[d]);
                    sc += (__half2float(hw[b * h_idx + h]) * w_scale) * (dot > 0.0f ? dot : 0.0f);
                }
                sby[j] = sc;
                ref_sc[j] = {std::isnan(sc) ? -1e30f : sc, j};
            }
            std::partial_sort(ref_sc.begin(), ref_sc.begin() + topk, ref_sc.end(),
                              [](const auto& a, const auto& c) {
                                  return (a.first != c.first) ? (a.first > c.first) : (a.second < c.second);
                              });
            const float thresh = ref_sc[topk - 1].first;
            std::vector<int32_t> rset(topk);
            for (int32_t i = 0; i < topk; ++i) rset[i] = ref_sc[i].second;
            std::sort(rset.begin(), rset.end());
            for (int32_t i = 0; i < topk; ++i) {
                const int32_t idx = got[b * topk + i];
                if (check_nan && (idx == 0 || idx == 17 || idx == 255 || idx == 2048)) ++bad_nan;
                if (idx < 0 || idx >= valid_len) { ++bad_cnt; continue; }
                if (!std::binary_search(rset.begin(), rset.end(), idx) &&
                    std::fabs(sby[idx] - thresh) > 1e-3f) {
                    ++bad_cnt;
                }
            }
        };
        check_batch(1, 0, 4096, bad_b1, false);
        check_batch(2, 1, 8192, bad_b2, true);

        // Roofline on batch=2, valid_len=32,768, topk=2048
        const int32_t rl_b = 2, rl_len = 32768, rl_k = 2048;
        std::vector<std::unique_ptr<GuardedBuf<half>>> gkr;
        std::vector<void*> pkr(rl_b);
        for (int32_t b = 0; b < rl_b; ++b) {
            std::vector<half> tmp(static_cast<size_t>(rl_len) * d_idx);
            for (auto& v : tmp) v = f32_to_h(rng.uniform(-0.25f, 0.25f));
            gkr.emplace_back(new GuardedBuf<half>(tmp.size()));
            gkr[b]->upload(tmp);
            pkr[b] = gkr[b]->ptr();
        }
        void** dpkr = nullptr;
        CUDA_CHECK(cudaMalloc(&dpkr, rl_b * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dpkr, pkr.data(), rl_b * sizeof(void*), cudaMemcpyHostToDevice));
        GuardedBuf<int32_t> gro(rl_b * rl_k), grs(rl_b), grp(rl_b);
        grs.upload(std::vector<int32_t>{0, 1});
        grp.upload(std::vector<int32_t>{rl_len - 1, rl_len - 1});
        const double min_bytes = static_cast<double>(rl_b) * (rl_len * d_idx * 2.0 + rl_len * 4.0 + rl_k * 4.0);
        RooflineMetrics rm = measure_roofline(3, 20, min_bytes, [&]() {
            ES_CHECK(es_nc_dsa_indexer_topk_batched_dpos_f16(
                gq.cptr(), dpkr, gw.cptr(), gro.ptr(), grs.cptr(), grp.cptr(),
                rl_b, h_idx, d_idx, rl_k, nullptr));
        });
        // Guard: sid = -1 must leave poison intact
        GuardedBuf<int32_t> gsn(1), gpn(1), gon(topk);
        gsn.upload(std::vector<int32_t>{-1});
        gpn.upload(std::vector<int32_t>{128});
        gon.poison_and_verify();
        ES_CHECK(es_nc_dsa_indexer_topk_batched_dpos_f16(
            gq.cptr(), dpk, gw.cptr(), gon.ptr(), gsn.cptr(), gpn.cptr(),
            1, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok_sidneg = gon.verify_poison_intact() && gon.verify_canaries("topk_bdpos_sidneg");
        CUDA_CHECK(cudaFree(dpkr));
        CUDA_CHECK(cudaFree(dpk));

        Err e;
        e.max_abs = static_cast<double>(bad_nan + bad_b1 + bad_b2 + (ok_p0 ? 0 : 1) + (ok_neg ? 0 : 1) +
                                        (ok_sidneg ? 0 : 1));
        char note[128];
        std::snprintf(note, sizeof(note), "p0=%d neg=%d sid-1=%d b1=%d b2=%d nan=%d",
                      ok_p0 ? 1 : 0, ok_neg ? 1 : 0, ok_sidneg ? 1 : 0, bad_b1, bad_b2, bad_nan);
        report_roofline("nc_dsa_indexer_topk_batched_dpos_f16_roofline",
                        cok && ok_p0 && ok_neg && ok_sidneg && bad_nan == 0 && bad_b1 == 0 && bad_b2 == 0,
                        e, 0.0, 0.0, rm, "multi-CTA dpos radix select (2x32K)", note);
    }

    // (b) Regression: seq_len=16 fast-exit (valid_len <= topk), dpos scalar tail (199%4==3),
    //     and batched_dpos mixed fast-exit + short non-divisible-by-4 rows (pos=6 -> valid_len=7)
    //     with 0xbf000000 poison verifying empty radix CTAs do not double-count tail elements.
    {
        // (b1) seq_len=16, topk=2048, num_queries=2, q_pos_offset=14 -> fast-exit [0..valid_len-1, -1...]
        const int32_t fq = 2, fseq = 16, fqoff = 14, fh = 4, fd = 128, fk = 2048;
        std::vector<half> hq_f(fq * fh * fd), hk_f(fseq * fd), hw_f(fq * fh);
        for (size_t i = 0; i < hq_f.size(); ++i) hq_f[i] = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (size_t i = 0; i < hk_f.size(); ++i) hk_f[i] = f32_to_h(rng.uniform(-0.5f, 0.5f));
        for (size_t i = 0; i < hw_f.size(); ++i) hw_f[i] = f32_to_h(rng.uniform(0.3f, 1.0f));
        GuardedBuf<half> gqf(hq_f.size()), gkf(hk_f.size()), gwf(hw_f.size());
        GuardedBuf<int32_t> goutf(fq * fk);
        gqf.upload(hq_f); gkf.upload(hk_f); gwf.upload(hw_f);
        goutf.poison_and_verify();
        ES_CHECK(es_nc_dsa_indexer_topk_f16(
            gqf.cptr(), gkf.cptr(), gwf.cptr(), goutf.ptr(),
            fq, fseq, fqoff, fh, fd, fk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto gotf = goutf.download();
        int32_t bad_fast = 0;
        for (int32_t r = 0; r < fq; ++r) {
            const int32_t vlen = std::min(fseq, fqoff + r + 1);
            for (int32_t i = 0; i < fk; ++i) {
                const int32_t want = (i < vlen) ? i : -1;
                if (gotf[r * fk + i] != want) ++bad_fast;
            }
        }
        bool cok_fast = goutf.verify_canaries("topk_fast_exit_16");

        // (b2) dpos_scalar_tail: num_queries=2, kv_len=200, q_pos_offset=198, h_idx=2, d_idx=127, topk=32
        const int32_t sq = 2, skv = 200, sqoff = 198, sh = 2, sd = 127, sk = 32;
        std::vector<half> hq_s(sq * sh * sd), hk_s(skv * sd), hw_s(sq * sh);
        for (size_t i = 0; i < hq_s.size(); ++i) hq_s[i] = f32_to_h(rng.uniform(-0.4f, 0.7f));
        for (size_t i = 0; i < hk_s.size(); ++i) hk_s[i] = f32_to_h(rng.uniform(-0.45f, 0.55f));
        for (size_t i = 0; i < hw_s.size(); ++i) hw_s[i] = f32_to_h(0.35f + static_cast<float>(i % sh) * 0.17f);
        GuardedBuf<half> gqs(hq_s.size()), gks(hk_s.size()), gws(hw_s.size());
        GuardedBuf<int32_t> gouts_std(sq * sk), gouts_dpos(sq * sk), gsls(sq), gpos(sq);
        gqs.upload(hq_s); gks.upload(hk_s); gws.upload(hw_s);
        gsls.upload(std::vector<int32_t>{0, 0});
        gpos.upload(std::vector<int32_t>{sqoff, sqoff + 1});
        gouts_std.poison_and_verify();
        gouts_dpos.poison_and_verify();
        void* pks = gks.ptr();
        void** dpks = nullptr;
        CUDA_CHECK(cudaMalloc(&dpks, sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dpks, &pks, sizeof(void*), cudaMemcpyHostToDevice));
        ES_CHECK(es_nc_dsa_indexer_topk_f16(
            gqs.cptr(), gks.cptr(), gws.cptr(), gouts_std.ptr(),
            sq, skv, sqoff, sh, sd, sk, nullptr));
        ES_CHECK(es_nc_dsa_indexer_topk_batched_dpos_f16(
            gqs.cptr(), dpks, gws.cptr(), gouts_dpos.ptr(), gsls.cptr(), gpos.cptr(),
            sq, sh, sd, sk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_s_std = gouts_std.download();
        auto got_s_dpos = gouts_dpos.download();
        int32_t bad_stail = 0;
        for (int32_t r = 0; r < sq; ++r) {
            const int32_t vlen = sqoff + r + 1;
            const float ws = 1.0f / std::sqrt(static_cast<float>(sh * sd));
            std::vector<std::pair<float, int32_t>> ref_sc(vlen);
            for (int32_t j = 0; j < vlen; ++j) {
                float sc = 0.0f;
                for (int32_t h = 0; h < sh; ++h) {
                    float dot = 0.0f;
                    for (int32_t d = 0; d < sd; ++d) {
                        dot += __half2float(hq_s[(r * sh + h) * sd + d]) * __half2float(hk_s[j * sd + d]);
                    }
                    if (dot > 0.0f) sc += __half2float(hw_s[r * sh + h]) * ws * dot;
                }
                ref_sc[j] = {sc, j};
            }
            std::sort(ref_sc.begin(), ref_sc.end(), [](const auto& a, const auto& c) {
                return (a.first != c.first) ? (a.first > c.first) : (a.second < c.second);
            });
            for (int32_t i = 0; i < sk; ++i) {
                if (got_s_std[r * sk + i] != ref_sc[i].second ||
                    got_s_dpos[r * sk + i] != ref_sc[i].second) {
                    ++bad_stail;
                }
            }
        }
        bool cok_stail = gouts_std.verify_canaries("topk_stail_std") &&
                         gouts_dpos.verify_canaries("topk_stail_dpos");
        CUDA_CHECK(cudaFree(dpks));

        // (b3) batched_dpos with 0xbf000000 poisoned output, bsz=4, topk=4, pos={2,5,1,6}, sid={3,1,0,2}
        const int32_t pb = 4, pslots = 4, pcap = 16, pk = 4;
        std::vector<int32_t> psids = {3, 1, 0, 2};
        std::vector<int32_t> ppos = {2, 5, 1, 6};
        std::vector<std::unique_ptr<GuardedBuf<half>>> gkp;
        std::vector<void*> pkp(pslots);
        for (int32_t s = 0; s < pslots; ++s) {
            std::vector<half> ikh(static_cast<size_t>(pcap) * d_idx);
            for (size_t i = 0; i < ikh.size(); ++i) {
                ikh[i] = f32_to_h(static_cast<float>(((static_cast<int32_t>(i) + s * 3) % 9) - 4) * 0.1f);
            }
            gkp.emplace_back(new GuardedBuf<half>(ikh.size()));
            gkp[s]->upload(ikh);
            pkp[s] = gkp[s]->ptr();
        }
        void** dpkp = nullptr;
        CUDA_CHECK(cudaMalloc(&dpkp, pslots * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dpkp, pkp.data(), pslots * sizeof(void*), cudaMemcpyHostToDevice));
        std::vector<half> hqp(pb * h_idx * d_idx), hwp(pb * h_idx, f32_to_h(1.0f));
        for (size_t i = 0; i < hqp.size(); ++i) {
            hqp[i] = f32_to_h(static_cast<float>(((static_cast<int32_t>(i) * 11) % 19) - 9) * 0.1f);
        }
        GuardedBuf<half> gqp(hqp.size()), gwp(hwp.size());
        GuardedBuf<int32_t> gslp(pb), gpop(pb), got_bat(pb * pk), got_ref(pb * pk);
        gqp.upload(hqp); gwp.upload(hwp); gslp.upload(psids); gpop.upload(ppos);
        const int32_t kPoisonBf00 = static_cast<int32_t>(0xbf000000u);
        got_bat.upload(std::vector<int32_t>(pb * pk, kPoisonBf00));
        got_ref.upload(std::vector<int32_t>(pb * pk, kPoisonBf00));
        ES_CHECK(es_nc_dsa_indexer_topk_batched_dpos_f16(
            gqp.cptr(), dpkp, gwp.cptr(), got_bat.ptr(), gslp.cptr(), gpop.cptr(),
            pb, h_idx, d_idx, pk, nullptr));
        for (int32_t b = 0; b < pb; ++b) {
            ES_CHECK(es_nc_dsa_indexer_topk_f16(
                gqp.cptr() + static_cast<size_t>(b) * h_idx * d_idx,
                pkp[psids[b]],
                gwp.cptr() + static_cast<size_t>(b) * h_idx,
                got_ref.ptr() + static_cast<size_t>(b) * pk,
                1, ppos[b] + 1, ppos[b], h_idx, d_idx, pk, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto hbat = got_bat.download();
        auto href = got_ref.download();
        int32_t bad_bat = 0;
        for (int32_t i = 0; i < pb * pk; ++i) {
            if (hbat[i] == kPoisonBf00 || hbat[i] != href[i]) ++bad_bat;
        }
        bool cok_bat = got_bat.verify_canaries("topk_bdpos_poison_bat") &&
                       got_ref.verify_canaries("topk_bdpos_poison_ref");
        CUDA_CHECK(cudaFree(dpkp));

        Err e;
        e.max_abs = static_cast<double>(bad_fast + bad_stail + bad_bat);
        char extra[128];
        std::snprintf(extra, sizeof(extra), "[fast16=%d stail=%d bdpos_tail=%d]",
                      bad_fast, bad_stail, bad_bat);
        report("nc_dsa_indexer_topk_empty_cta_tail_regression",
               cok_fast && cok_stail && cok_bat && bad_fast == 0 && bad_stail == 0 && bad_bat == 0,
               e, 0.0, 0.0, extra);
    }
}

static void test_dsa_prewarm_and_graph_capture_24k() {
    // (a) Argument validation guards on both prewarm entrypoints.
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

    const bool guards_ok =
        (es_nc_dsa_indexer_prewarm_scratch(0, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_indexer_prewarm_scratch(-1, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_indexer_prewarm_scratch(65, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(0, 32, 128, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(-2, 32, 128, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(65, 32, 128, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(4, 0, 128, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(4, 129, 128, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(4, 32, 64, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(4, 32, 192, cap_stream) == ES_ERR_INVALID_ARG) &&
        (es_nc_dsa_attn_prewarm_scratch(4, 32, 0, cap_stream) == ES_ERR_INVALID_ARG);

    // (b) Prewarm cold dpos pools BEFORE any eager batched_dpos launch (idempotent re-call ok).
    constexpr int32_t kMaxBsz = 4;
    constexpr int32_t kKvLen = 24576;
    constexpr int32_t kHIdx = 4;
    constexpr int32_t kDIdx = 128;
    constexpr int32_t kTopk = 2048;
    constexpr int32_t kQHeads = 32;
    constexpr int32_t kKvHeads = 2;
    constexpr int32_t kHeadDim = 128;
    constexpr int32_t kSlots = 2;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    const bool prewarm_ok =
        (es_nc_dsa_indexer_prewarm_scratch(kMaxBsz, cap_stream) == ES_OK) &&
        (es_nc_dsa_indexer_prewarm_scratch(kMaxBsz, cap_stream) == ES_OK) &&
        (es_nc_dsa_attn_prewarm_scratch(kMaxBsz, kQHeads, kHeadDim, cap_stream) == ES_OK) &&
        (es_nc_dsa_attn_prewarm_scratch(kMaxBsz, kQHeads, kHeadDim, cap_stream) == ES_OK);

    // Allocate 2 slots of kv_len=24576 (~60 MiB total).
    Rng rng(6424);
    std::vector<std::unique_ptr<GuardedBuf<half>>> g_kidx, g_kc, g_vc;
    std::vector<void*> hp_kidx(kSlots), hp_kc(kSlots), hp_vc(kSlots);
    for (int32_t s = 0; s < kSlots; ++s) {
        std::vector<half> hkidx(static_cast<size_t>(kKvLen) * kDIdx);
        std::vector<half> hkv(static_cast<size_t>(kKvLen) * kKvHeads * kHeadDim);
        for (auto& v : hkidx) v = f32_to_h(rng.uniform(-0.3f, 0.3f));
        g_kidx.emplace_back(new GuardedBuf<half>(hkidx.size()));
        g_kidx[s]->upload(hkidx);
        hp_kidx[s] = g_kidx[s]->ptr();

        for (auto& v : hkv) v = f32_to_h(rng.uniform(-0.35f, 0.35f));
        g_kc.emplace_back(new GuardedBuf<half>(hkv.size()));
        g_kc[s]->upload(hkv);
        hp_kc[s] = g_kc[s]->ptr();

        for (auto& v : hkv) v = f32_to_h(rng.uniform(-0.35f, 0.35f));
        g_vc.emplace_back(new GuardedBuf<half>(hkv.size()));
        g_vc[s]->upload(hkv);
        hp_vc[s] = g_vc[s]->ptr();
    }
    void** dp_kidx = nullptr;
    void** dp_kc = nullptr;
    void** dp_vc = nullptr;
    CUDA_CHECK(cudaMalloc(&dp_kidx, kSlots * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dp_kc, kSlots * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dp_vc, kSlots * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(dp_kidx, hp_kidx.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp_kc, hp_kc.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp_vc, hp_vc.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<half> hq_idx(static_cast<size_t>(kMaxBsz) * kHIdx * kDIdx);
    std::vector<half> hw_idx(static_cast<size_t>(kMaxBsz) * kHIdx);
    std::vector<half> hq_attn(static_cast<size_t>(kMaxBsz) * kQHeads * kHeadDim);
    for (auto& v : hq_idx) v = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& v : hw_idx) v = f32_to_h(rng.uniform(0.2f, 0.9f));
    for (auto& v : hq_attn) v = f32_to_h(rng.uniform(-0.4f, 0.4f));
    std::vector<int32_t> h_sids = {0, 1, 0, 1};
    std::vector<int32_t> h_pos = {kKvLen - 1, kKvLen - 1, 20000, kKvLen - 6};

    GuardedBuf<half> gq_idx(hq_idx.size()), gw_idx(hw_idx.size()), gq_attn(hq_attn.size());
    GuardedBuf<int32_t> g_sids(kMaxBsz), g_pos(kMaxBsz);
    gq_idx.upload(hq_idx);
    gw_idx.upload(hw_idx);
    gq_attn.upload(hq_attn);
    g_sids.upload(h_sids);
    g_pos.upload(h_pos);

    const int32_t test_bsz[2] = {1, 4};
    int32_t bad_rc = 0;
    int32_t idx_mismatch = 0;
    bool cok = true;
    Err e_out;
    double ms_b1 = 0.0, ms_b4 = 0.0;
    bool sab_detected = true;

    for (int ci = 0; ci < 2; ++ci) {
        const int32_t bsz = test_bsz[ci];
        GuardedBuf<int32_t> g_idx_cap(static_cast<size_t>(bsz) * kTopk);
        GuardedBuf<int32_t> g_idx_ref(static_cast<size_t>(bsz) * kTopk);
        GuardedBuf<half> g_out_cap(static_cast<size_t>(bsz) * kQHeads * kHeadDim);
        GuardedBuf<half> g_out_ref(static_cast<size_t>(bsz) * kQHeads * kHeadDim);

        // Capture directly from prewarmed scratch (zero prior eager calls).
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        if (es_nc_dsa_indexer_topk_batched_dpos_f16(
                gq_idx.cptr(), dp_kidx, gw_idx.cptr(), g_idx_cap.ptr(),
                g_sids.cptr(), g_pos.cptr(), bsz, kHIdx, kDIdx, kTopk, cap_stream) != ES_OK) {
            ++bad_rc;
        }
        if (es_nc_dsa_sparse_attn_batched_dpos_f16(
                gq_attn.cptr(), dp_kc, dp_vc, g_idx_cap.cptr(), g_out_cap.ptr(),
                g_sids.cptr(), g_pos.cptr(), bsz, kQHeads, kKvHeads, kHeadDim, kTopk,
                sm_scale, cap_stream) != ES_OK) {
            ++bad_rc;
        }
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Eager reference after capture.
        g_idx_ref.poison_and_verify();
        g_out_ref.poison_and_verify();
        if (es_nc_dsa_indexer_topk_batched_dpos_f16(
                gq_idx.cptr(), dp_kidx, gw_idx.cptr(), g_idx_ref.ptr(),
                g_sids.cptr(), g_pos.cptr(), bsz, kHIdx, kDIdx, kTopk, cap_stream) != ES_OK) {
            ++bad_rc;
        }
        if (es_nc_dsa_sparse_attn_batched_dpos_f16(
                gq_attn.cptr(), dp_kc, dp_vc, g_idx_ref.cptr(), g_out_ref.ptr(),
                g_sids.cptr(), g_pos.cptr(), bsz, kQHeads, kKvHeads, kHeadDim, kTopk,
                sm_scale, cap_stream) != ES_OK) {
            ++bad_rc;
        }
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        auto href_idx = g_idx_ref.download();
        auto href_out = g_out_ref.download();

        // Poison captured outputs, replay, check bit-exact parity + canaries.
        g_idx_cap.poison_and_verify();
        g_out_cap.poison_and_verify();
        CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        if (cudaGetLastError() != cudaSuccess) ++bad_rc;
        auto hgot_idx = g_idx_cap.download();
        auto hgot_out = g_out_cap.download();
        cok = cok && g_idx_cap.verify_canaries("dsa_prewarm_idx") &&
              g_out_cap.verify_canaries("dsa_prewarm_out") &&
              g_idx_ref.verify_canaries("dsa_prewarm_idx_ref") &&
              g_out_ref.verify_canaries("dsa_prewarm_out_ref");

        for (size_t i = 0; i < href_idx.size(); ++i) {
            if (hgot_idx[i] != href_idx[i]) ++idx_mismatch;
        }
        Err eb = compare_f16_bits(hgot_out, href_out);
        if (eb.max_abs > e_out.max_abs) e_out.max_abs = eb.max_abs;
        if (eb.rel_l2 > e_out.rel_l2) e_out.rel_l2 = eb.rel_l2;
        if (eb.has_nan_inf) e_out.has_nan_inf = true;

        // Sabotage self-test: flipping 1 bit in output copy must trip compare_f16_bits RED.
        if (ci == 0 && !href_out.empty()) {
            std::vector<half> hsab = href_out;
            const uint16_t bits = static_cast<uint16_t>(__half_as_ushort(hsab[0]) ^ 0x0001u);
            hsab[0] = __ushort_as_half(bits);
            Err esab = compare_f16_bits(hsab, href_out);
            sab_detected = (esab.max_abs > 0.0 || esab.has_nan_inf);
        }

        // Measure graph replay latency (indexer + split-KV attention at kv_len=24576).
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        constexpr int kIters = 20;
        CUDA_CHECK(cudaEventRecord(ev0, cap_stream));
        for (int it = 0; it < kIters; ++it) CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        CUDA_CHECK(cudaEventRecord(ev1, cap_stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        const double avg_ms = static_cast<double>(total_ms) / static_cast<double>(kIters);
        if (bsz == 1) ms_b1 = avg_ms;
        else ms_b4 = avg_ms;
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    CUDA_CHECK(cudaFree(dp_kidx));
    CUDA_CHECK(cudaFree(dp_kc));
    CUDA_CHECK(cudaFree(dp_vc));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));

    Err e;
    e.max_abs = std::max(e_out.max_abs, static_cast<double>(idx_mismatch + bad_rc));
    e.rel_l2 = e_out.rel_l2;
    e.has_nan_inf = e_out.has_nan_inf;
    char extra[160];
    std::snprintf(extra, sizeof(extra),
                  "[guards=%d prewarm=%d sab=%d rc=%d idx_bad=%d b1=%.3fms b4=%.3fms kv=%d]",
                  guards_ok ? 1 : 0, prewarm_ok ? 1 : 0, sab_detected ? 1 : 0,
                  bad_rc, idx_mismatch, ms_b1, ms_b4, kKvLen);
    report("dsa_prewarm_graph_capture_24k_b1_b4",
           guards_ok && prewarm_ok && sab_detected && cok && bad_rc == 0 &&
               idx_mismatch == 0 && !e_out.has_nan_inf && e_out.max_abs == 0.0,
           e, 0.0, 0.0, extra);
}

static void test_dsa_4k_prefill_preserves_decode_graph() {
    Rng rng(6099);
    constexpr int32_t kHIdx = 4;
    constexpr int32_t kDIdx = 128;
    constexpr int32_t kTopk = 2048;
    constexpr int32_t kPrefillSeq = 4104;
    constexpr int32_t kMaxBsz = 4;
    constexpr int32_t kGrowBsz = 10;
    constexpr int32_t kSlots = 4;

    std::vector<std::unique_ptr<GuardedBuf<half>>> gk_slots;
    std::vector<void*> h_k_ptrs(kSlots);
    for (int32_t s = 0; s < kSlots; ++s) {
        std::vector<half> hk(static_cast<size_t>(kPrefillSeq) * kDIdx);
        for (auto& v : hk) v = f32_to_h(rng.uniform(-0.35f, 0.35f));
        gk_slots.emplace_back(new GuardedBuf<half>(hk.size()));
        gk_slots[s]->upload(hk);
        h_k_ptrs[s] = gk_slots[s]->ptr();
    }
    void** d_k_ptrs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k_ptrs, kSlots * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(d_k_ptrs, h_k_ptrs.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<half> hq_grow(static_cast<size_t>(kGrowBsz) * kHIdx * kDIdx);
    std::vector<half> hw_grow(static_cast<size_t>(kGrowBsz) * kHIdx);
    for (auto& v : hq_grow) v = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& v : hw_grow) v = f32_to_h(rng.uniform(0.1f, 0.9f));
    std::vector<int32_t> h_sids(kGrowBsz);
    std::vector<int32_t> h_pos(kGrowBsz);
    for (int32_t b = 0; b < kGrowBsz; ++b) {
        h_sids[b] = b % kSlots;
        h_pos[b] = 3000 + (b * 111) % (kPrefillSeq - 3000);
    }

    GuardedBuf<half> gq_dec(hq_grow.size()), gw_dec(hw_grow.size());
    GuardedBuf<int32_t> gsids(kGrowBsz), gpos(kGrowBsz);
    gq_dec.upload(hq_grow);
    gw_dec.upload(hw_grow);
    gsids.upload(h_sids);
    gpos.upload(h_pos);

    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

    std::vector<std::unique_ptr<GuardedBuf<int32_t>>> gout_ref(kMaxBsz + 1);
    std::vector<std::unique_ptr<GuardedBuf<int32_t>>> gout_cap(kMaxBsz + 1);
    std::vector<std::vector<int32_t>> h_ref(kMaxBsz + 1);
    cudaGraph_t graphs[kMaxBsz + 1] = {};
    cudaGraphExec_t execs[kMaxBsz + 1] = {};
    bool ok = true;
    int32_t total_bad = 0;
    int32_t bad_rc = 0;

    // Warm up and capture bsz=1..4 batched_dpos decode graphs.
    for (int32_t bsz = 1; bsz <= kMaxBsz; ++bsz) {
        const size_t n_out = static_cast<size_t>(bsz) * kTopk;
        gout_ref[bsz].reset(new GuardedBuf<int32_t>(n_out)); gout_cap[bsz].reset(new GuardedBuf<int32_t>(n_out));
        gout_ref[bsz]->poison_and_verify();
        if (es_nc_dsa_indexer_topk_batched_dpos_f16(gq_dec.cptr(), d_k_ptrs, gw_dec.cptr(), gout_ref[bsz]->ptr(), gsids.cptr(), gpos.cptr(), bsz, kHIdx, kDIdx, kTopk, cap_stream) != ES_OK) ++bad_rc;
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        h_ref[bsz] = gout_ref[bsz]->download(); ok = ok && gout_ref[bsz]->verify_canaries("dsa_4k_graph_ref");
        gout_cap[bsz]->poison_and_verify();
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        if (es_nc_dsa_indexer_topk_batched_dpos_f16(gq_dec.cptr(), d_k_ptrs, gw_dec.cptr(), gout_cap[bsz]->ptr(), gsids.cptr(), gpos.cptr(), bsz, kHIdx, kDIdx, kTopk, cap_stream) != ES_OK) ++bad_rc;
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graphs[bsz]));
        CUDA_CHECK(cudaGraphInstantiate(&execs[bsz], graphs[bsz], nullptr, nullptr, 0));
    }
    std::vector<half> hq_pre(static_cast<size_t>(kPrefillSeq) * kHIdx * kDIdx), hw_pre(static_cast<size_t>(kPrefillSeq) * kHIdx);
    for (size_t i = 0; i < hq_pre.size(); ++i) hq_pre[i] = f32_to_h(static_cast<float>(static_cast<int32_t>(i % 13) - 6) * 0.05f);
    for (size_t i = 0; i < hw_pre.size(); ++i) hw_pre[i] = f32_to_h(0.25f + static_cast<float>(i % kHIdx) * 0.1f);
    GuardedBuf<half> gq_pre(hq_pre.size()), gw_pre(hw_pre.size()); GuardedBuf<int32_t> gout_pre(static_cast<size_t>(kPrefillSeq) * kTopk);
    gq_pre.upload(hq_pre); gw_pre.upload(hw_pre); gout_pre.poison_and_verify();
    if (es_nc_dsa_indexer_topk_f16(gq_pre.cptr(), gk_slots[0]->cptr(), gw_pre.cptr(), gout_pre.ptr(), kPrefillSeq, kPrefillSeq, 0, kHIdx, kDIdx, kTopk, nullptr) != ES_OK) ++bad_rc;
    CUDA_CHECK(cudaDeviceSynchronize()); ok = ok && gout_pre.verify_canaries("dsa_4k_prefill_out");
    GuardedBuf<int32_t> gout_grow(static_cast<size_t>(kGrowBsz) * kTopk); gout_grow.poison_and_verify();
    if (es_nc_dsa_indexer_topk_batched_dpos_f16(gq_dec.cptr(), d_k_ptrs, gw_dec.cptr(), gout_grow.ptr(), gsids.cptr(), gpos.cptr(), kGrowBsz, kHIdx, kDIdx, kTopk, nullptr) != ES_OK) ++bad_rc;
    CUDA_CHECK(cudaDeviceSynchronize()); ok = ok && gout_grow.verify_canaries("dsa_4k_dpos_grow_out");
    for (int32_t bsz = 1; bsz <= kMaxBsz; ++bsz) {
        gout_cap[bsz]->poison_and_verify();
        CUDA_CHECK(cudaGraphLaunch(execs[bsz], cap_stream)); CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        if (cudaGetLastError() != cudaSuccess) ++bad_rc;
        auto got = gout_cap[bsz]->download(); ok = ok && gout_cap[bsz]->verify_canaries("dsa_4k_graph_replay");
        for (size_t i = 0; i < h_ref[bsz].size(); ++i) if (got[i] != h_ref[bsz][i]) ++total_bad;
    }

    for (int32_t bsz = 1; bsz <= kMaxBsz; ++bsz) {
        if (execs[bsz]) CUDA_CHECK(cudaGraphExecDestroy(execs[bsz]));
        if (graphs[bsz]) CUDA_CHECK(cudaGraphDestroy(graphs[bsz]));
    }
    CUDA_CHECK(cudaStreamDestroy(cap_stream)); CUDA_CHECK(cudaFree(d_k_ptrs));
    Err e; e.max_abs = static_cast<double>(total_bad + bad_rc);
    char extra[128]; std::snprintf(extra, sizeof(extra), "[bad_rc=%d mismatch=%d seq=%d topk=%d]", bad_rc, total_bad, kPrefillSeq, kTopk);
    report("dsa_4k_prefill_preserves_decode_graph", ok && bad_rc == 0 && total_bad == 0, e, 0.0, 0.0, extra);
}
static void quant_host_fp8(const std::vector<half>& src, int32_t rows, int32_t dim, std::vector<uint8_t>& dst, std::vector<float>& sc) {
    dst.assign(static_cast<size_t>(rows) * dim, 0u); sc.assign(static_cast<size_t>(rows), 1e-6f);
    auto do_row = [&](int32_t r) {
        float amax = 0.0f; const size_t base = static_cast<size_t>(r) * dim;
        for (int32_t d = 0; d < dim; ++d) { const float v = __half2float(src[base + d]); if (std::isfinite(v)) amax = std::max(amax, std::fabs(v)); }
        const float s = es_nc_dsa_fp8::nc_compute_row_scale(amax), inv = 1.0f / s; sc[r] = s;
        for (int32_t d = 0; d < dim; ++d) { const float v = __half2float(src[base + d]); dst[base + d] = es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw(std::isfinite(v) ? v * inv : 0.0f); }
    };
    if (g_quick_mode && rows >= 1024) parallel_for(rows, do_row, 8);
    else for (int32_t r = 0; r < rows; ++r) do_row(r);
}
static void test_dsa_fp8_poison_and_kv_append() {
    GuardedBuf<uint8_t> ubuf(256); ubuf.poison_and_verify(0x03u);
    bool u_ok = ubuf.verify_poison_intact(0x03u) && !ubuf.verify_poison_intact(0x02u);
    uint8_t b0 = 0; CUDA_CHECK(cudaMemcpy(&b0, ubuf.cptr(), 1, cudaMemcpyDeviceToHost));
    uint8_t bf = static_cast<uint8_t>(b0 ^ 0x01u); CUDA_CHECK(cudaMemcpy(ubuf.ptr(), &bf, 1, cudaMemcpyHostToDevice));
    u_ok = u_ok && !ubuf.verify_poison_intact(0x03u) && ubuf.verify_canaries("u8_sab");
    Rng rng(7101); const int32_t kv_h = 2, hd = 256, idx_d = 128, cap = 64, batch = 4, nslots = 3;
    std::vector<half> hk(batch * kv_h * hd), hv(batch * kv_h * hd), hi(batch * idx_d);
    for (auto& v : hk) v = f32_to_h(rng.uniform(-2.0f, 2.0f));
    for (auto& v : hv) v = f32_to_h(rng.uniform(-2.0f, 2.0f));
    for (auto& v : hi) v = f32_to_h(rng.uniform(-1.0f, 1.0f));
    hk[0] = f32_to_h(0.0f); hk[1] = f32_to_h(1e-4f); hk[2] = f32_to_h(500.0f); hk[3] = nan_h();
    for (int32_t d = 0; d < hd; ++d) hv[hd + d] = f32_to_h(0.0f);
    std::vector<uint8_t> rk, rv, ri; std::vector<float> rks, rvs, ris;
    quant_host_fp8(hk, batch * kv_h, hd, rk, rks); quant_host_fp8(hv, batch * kv_h, hd, rv, rvs); quant_host_fp8(hi, batch, idx_d, ri, ris);
    GuardedBuf<half> gki(hk.size()), gvi(hv.size()), gii(hi.size()); gki.upload(hk); gvi.upload(hv); gii.upload(hi);
    GuardedBuf<uint8_t> gk8(cap * kv_h * hd), gv8(cap * kv_h * hd), gi8(cap * idx_d);
    GuardedBuf<float> gks(cap * kv_h), gvs(cap * kv_h), gis(cap);
    gk8.poison_and_verify(); gv8.poison_and_verify(); gi8.poison_and_verify(); gks.poison_and_verify(); gvs.poison_and_verify(); gis.poison_and_verify();
    es_status_t st_oob = es_nc_dsa_kv_quant_append_fp8(gki.cptr(), gvi.cptr(), gii.cptr(), gk8.ptr(), gks.ptr(), gv8.ptr(), gvs.ptr(), gi8.ptr(), gis.ptr(), batch, cap - 1, kv_h, hd, idx_d, cap, nullptr);
    ES_CHECK(es_nc_dsa_kv_quant_append_fp8(gki.cptr(), gvi.cptr(), gii.cptr(), gk8.ptr(), gks.ptr(), gv8.ptr(), gvs.ptr(), gi8.ptr(), gis.ptr(), batch, 4, kv_h, hd, idx_d, cap, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto dk8 = gk8.download(), dv8 = gv8.download(), di8 = gi8.download(); auto dks = gks.download(), dvs = gvs.download(), dis = gis.download();
    int32_t bad_q = 0;
    for (int32_t b = 0; b < batch; ++b) {
        const size_t p = static_cast<size_t>(4 + b);
        for (int32_t h = 0; h < kv_h; ++h) {
            if (std::fabs(dks[p * kv_h + h] - rks[b * kv_h + h]) > 1e-6f * std::max(1.0f, rks[b * kv_h + h]) || std::fabs(dvs[p * kv_h + h] - rvs[b * kv_h + h]) > 1e-6f * std::max(1.0f, rvs[b * kv_h + h])) ++bad_q;
            if (std::memcmp(&dk8[(p * kv_h + h) * hd], &rk[(b * kv_h + h) * hd], hd) != 0 || std::memcmp(&dv8[(p * kv_h + h) * hd], &rv[(b * kv_h + h) * hd], hd) != 0) ++bad_q;
        }
        if (std::fabs(dis[p] - ris[b]) > 1e-6f * std::max(1.0f, ris[b]) || std::memcmp(&di8[p * idx_d], &ri[b * idx_d], idx_d) != 0) ++bad_q;
    }
    bool cok = gk8.verify_canaries("fp8_qa_k") && gv8.verify_canaries("fp8_qa_v") && gi8.verify_canaries("fp8_qa_i") && gks.verify_canaries("fp8_qa_ks") && gvs.verify_canaries("fp8_qa_vs") && gis.verify_canaries("fp8_qa_is");
    std::vector<std::unique_ptr<GuardedBuf<uint8_t>>> sk8, sv8, si8; std::vector<std::unique_ptr<GuardedBuf<float>>> sks, svs, sis;
    std::vector<void*> pk8(nslots), pv8(nslots), pi8(nslots); std::vector<float*> pks(nslots), pvs(nslots), pis(nslots);
    for (int32_t s = 0; s < nslots; ++s) {
        sk8.emplace_back(new GuardedBuf<uint8_t>(cap * kv_h * hd)); sk8[s]->poison_and_verify(1); pk8[s] = sk8[s]->ptr();
        sv8.emplace_back(new GuardedBuf<uint8_t>(cap * kv_h * hd)); sv8[s]->poison_and_verify(2); pv8[s] = sv8[s]->ptr();
        si8.emplace_back(new GuardedBuf<uint8_t>(cap * idx_d));     si8[s]->poison_and_verify(3); pi8[s] = si8[s]->ptr();
        sks.emplace_back(new GuardedBuf<float>(cap * kv_h));        sks[s]->poison_and_verify(1); pks[s] = sks[s]->ptr();
        svs.emplace_back(new GuardedBuf<float>(cap * kv_h));        svs[s]->poison_and_verify(2); pvs[s] = svs[s]->ptr();
        sis.emplace_back(new GuardedBuf<float>(cap));               sis[s]->poison_and_verify(3); pis[s] = sis[s]->ptr();
    }
    auto upload_ptrs = [](auto& v) { using P = typename std::decay_t<decltype(v)>::value_type; P* dp = nullptr; CUDA_CHECK(cudaMalloc(&dp, v.size() * sizeof(P))); CUDA_CHECK(cudaMemcpy(dp, v.data(), v.size() * sizeof(P), cudaMemcpyHostToDevice)); return dp; };
    auto dpk8 = upload_ptrs(pk8), dpv8 = upload_ptrs(pv8), dpi8 = upload_ptrs(pi8); auto dpks = upload_ptrs(pks), dpvs = upload_ptrs(pvs), dpis = upload_ptrs(pis);
    GuardedBuf<int32_t> gsl(batch), gpo(batch); gsl.upload(std::vector<int32_t>{2, 0, -1, 1}); gpo.upload(std::vector<int32_t>{0, cap - 1, 5, cap});
    ES_CHECK(es_nc_dsa_kv_append_batched_dpos_fp8(gki.cptr(), gvi.cptr(), gii.cptr(), dpk8, dpks, dpv8, dpvs, dpi8, dpis, gsl.cptr(), gpo.cptr(), batch, kv_h, hd, idx_d, cap, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    bool dpos_ok = sk8[1]->verify_poison_intact(1) && sv8[1]->verify_poison_intact(2) && si8[1]->verify_poison_intact(3) && sks[1]->verify_poison_intact(1) && svs[1]->verify_poison_intact(2) && sis[1]->verify_poison_intact(3);
    auto s2k = sk8[2]->download(), s0v = sv8[0]->download();
    dpos_ok = dpos_ok && (std::memcmp(&s2k[0], &rk[0], kv_h * hd) == 0) && (std::memcmp(&s0v[(cap - 1) * kv_h * hd], &rv[kv_h * hd], kv_h * hd) == 0);
    for (int32_t s = 0; s < nslots; ++s) cok = cok && sk8[s]->verify_canaries("bdpos_k8") && sv8[s]->verify_canaries("bdpos_v8") && si8[s]->verify_canaries("bdpos_i8");
    CUDA_CHECK(cudaFree(dpk8)); CUDA_CHECK(cudaFree(dpv8)); CUDA_CHECK(cudaFree(dpi8)); CUDA_CHECK(cudaFree(dpks)); CUDA_CHECK(cudaFree(dpvs)); CUDA_CHECK(cudaFree(dpis));
    Err e; e.max_abs = static_cast<double>(bad_q + (u_ok ? 0 : 1) + (dpos_ok ? 0 : 1) + (st_oob == ES_ERR_INVALID_ARG ? 0 : 1));
    report("w7a_fp8_poison_and_kv_append_dpos", cok && u_ok && dpos_ok && bad_q == 0 && st_oob == ES_ERR_INVALID_ARG, e, 0.0, 0.0, "[u8_poison+sab, bit-exact quant, NaN->0, OOB/sid=-1 intact]");
}
static void test_dsa_mqa_and_fp8_attn_proofs() {
    Rng rng(7201); const int32_t q_h = 16, kv_h = 1, hd = 256, topk = 2048; const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    {
        const int32_t rows = 4096, kv_len = 4096;
        std::vector<half> hq(static_cast<size_t>(rows) * q_h * hd), hk(static_cast<size_t>(kv_len) * hd), hv(static_cast<size_t>(kv_len) * hd);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.3f, 0.3f));
        for (auto& v : hk) v = f32_to_h(rng.uniform(-0.3f, 0.3f));
        for (auto& v : hv) v = f32_to_h(rng.uniform(-0.3f, 0.3f));
        std::vector<int32_t> hidx(static_cast<size_t>(rows) * topk, -1);
        for (int32_t r = 0; r < rows; ++r) for (int32_t j = 0, n = std::min(r + 1, topk); j < n; ++j) hidx[static_cast<size_t>(r) * topk + j] = (r < topk) ? j : ((r - topk + j) % (r + 1));
        std::vector<uint8_t> hk8, hv8; std::vector<float> hks, hvs; quant_host_fp8(hk, kv_len, hd, hk8, hks); quant_host_fp8(hv, kv_len, hd, hv8, hvs);
        GuardedBuf<half> gq(hq.size()), gk(hk.size()), gv(hv.size()), go16(hq.size()), go8(hq.size());
        GuardedBuf<uint8_t> gk8(hk8.size()), gv8(hv8.size()); GuardedBuf<float> gks(hks.size()), gvs(hvs.size()); GuardedBuf<int32_t> gidx(hidx.size());
        gq.upload(hq); gk.upload(hk); gv.upload(hv); gk8.upload(hk8); gv8.upload(hv8); gks.upload(hks); gvs.upload(hvs); gidx.upload(hidx); go16.poison_and_verify(); go8.poison_and_verify();
        ES_CHECK(es_nc_dsa_sparse_attn_f16(gq.cptr(), gk.cptr(), gv.cptr(), gidx.cptr(), go16.ptr(), rows, kv_len, q_h, kv_h, hd, topk, sm_scale, 0, nullptr));
        ES_CHECK(es_nc_dsa_sparse_attn_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gv8.cptr(), gvs.cptr(), gidx.cptr(), go8.ptr(), rows, kv_len, q_h, kv_h, hd, topk, sm_scale, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto o16 = go16.download(), o8 = go8.download(); std::vector<half> s16, s8; std::vector<double> ref;
        for (int32_t r : {0, 15, 2047, 2048, 4095}) {
            std::vector<half> qr(hq.begin() + static_cast<size_t>(r) * q_h * hd, hq.begin() + static_cast<size_t>(r + 1) * q_h * hd);
            std::vector<int32_t> ir(hidx.begin() + static_cast<size_t>(r) * topk, hidx.begin() + static_cast<size_t>(r + 1) * topk);
            auto rr = ref_dsa_sparse_attn(qr, hk, hv, ir, 1, kv_len, q_h, kv_h, hd, topk, sm_scale, r); ref.insert(ref.end(), rr.begin(), rr.end());
            s16.insert(s16.end(), o16.begin() + static_cast<size_t>(r) * q_h * hd, o16.begin() + static_cast<size_t>(r + 1) * q_h * hd);
            s8.insert(s8.end(), o8.begin() + static_cast<size_t>(r) * q_h * hd, o8.begin() + static_cast<size_t>(r + 1) * q_h * hd);
        }
        Err e16 = compare_f16_vs_f64(s16, ref), e8 = compare_f16_vs_f64(s8, ref);
        const double pairs = 0.5 * 2048.0 * 2049.0 + 2048.0 * 2048.0;
        RooflineMetrics rm16 = measure_roofline(2, 5, pairs * (hd * 4.0), [&]() { ES_CHECK(es_nc_dsa_sparse_attn_f16(gq.cptr(), gk.cptr(), gv.cptr(), gidx.cptr(), go16.ptr(), rows, kv_len, q_h, kv_h, hd, topk, sm_scale, 0, nullptr)); });
        RooflineMetrics rm8 = measure_roofline(2, 5, pairs * (hd * 2.0 + 8.0), [&]() { ES_CHECK(es_nc_dsa_sparse_attn_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gv8.cptr(), gvs.cptr(), gidx.cptr(), go8.ptr(), rows, kv_len, q_h, kv_h, hd, topk, sm_scale, 0, nullptr)); });
        bool cok = go16.verify_canaries("mqa_4k_16") && go8.verify_canaries("mqa_4k_8");
        report_roofline("w7a_mqa_tc_4k_pf_f16_q16_hd256", cok && !e16.has_nan_inf && e16.max_abs <= 5e-3 && e16.rel_l2 <= 3e-3, e16, 5e-3, 3e-3, rm16, "MQA16 TC sparse-gather + dense r<topk", "rows=4096,topk=2048");
        report_roofline("w7a_mqa_tc_4k_pf_fp8_q16_hd256", cok && !e8.has_nan_inf && e8.max_abs <= 5e-2 && e8.rel_l2 <= 4e-2, e8, 5e-2, 4e-2, rm8, "MQA16 TC FP8 inline dequant", "rows=4096,topk=2048");
    }
    for (int32_t kv_len : {24576, 393216}) {
        std::vector<half> hq(q_h * hd), hk(static_cast<size_t>(kv_len) * hd), hv(static_cast<size_t>(kv_len) * hd);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.35f, 0.35f));
        auto fill_kv = [&](int32_t r) { const size_t base = static_cast<size_t>(r) * hd; for (int32_t d = 0; d < hd; ++d) { const size_t i = base + d; hk[i] = f32_to_h(static_cast<float>(static_cast<int32_t>(i * 7 % 29) - 14) * 0.02f); hv[i] = f32_to_h(static_cast<float>(static_cast<int32_t>(i * 11 % 31) - 15) * 0.02f); } };
        if (g_quick_mode) parallel_for(kv_len, fill_kv, 8);
        else for (int32_t r = 0; r < kv_len; ++r) fill_kv(r);
        std::vector<int32_t> hidx(topk); for (int32_t j = 0; j < topk; ++j) hidx[j] = (j * (kv_len / topk)) % kv_len;
        std::vector<uint8_t> hk8, hv8; std::vector<float> hks, hvs; quant_host_fp8(hk, kv_len, hd, hk8, hks); quant_host_fp8(hv, kv_len, hd, hv8, hvs);
        GuardedBuf<half> gq(hq.size()), gk(hk.size()), gv(hv.size()), go16(hq.size()), go8(hq.size());
        GuardedBuf<uint8_t> gk8(hk8.size()), gv8(hv8.size()); GuardedBuf<float> gks(hks.size()), gvs(hvs.size()); GuardedBuf<int32_t> gidx(hidx.size());
        gq.upload(hq); gk.upload(hk); gv.upload(hv); gk8.upload(hk8); gv8.upload(hv8); gks.upload(hks); gvs.upload(hvs); gidx.upload(hidx);
        ES_CHECK(es_nc_dsa_sparse_attn_f16(gq.cptr(), gk.cptr(), gv.cptr(), gidx.cptr(), go16.ptr(), 1, kv_len, q_h, kv_h, hd, topk, sm_scale, kv_len - 1, nullptr));
        ES_CHECK(es_nc_dsa_sparse_attn_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gv8.cptr(), gvs.cptr(), gidx.cptr(), go8.ptr(), 1, kv_len, q_h, kv_h, hd, topk, sm_scale, kv_len - 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ref = ref_dsa_sparse_attn(hq, hk, hv, hidx, 1, kv_len, q_h, kv_h, hd, topk, sm_scale, kv_len - 1);
        Err e16 = compare_f16_vs_f64(go16.download(), ref), e8 = compare_f16_vs_f64(go8.download(), ref);
        RooflineMetrics rm16 = measure_roofline(5, 30, static_cast<double>(topk) * hd * 4.0, [&]() { ES_CHECK(es_nc_dsa_sparse_attn_f16(gq.cptr(), gk.cptr(), gv.cptr(), gidx.cptr(), go16.ptr(), 1, kv_len, q_h, kv_h, hd, topk, sm_scale, kv_len - 1, nullptr)); });
        RooflineMetrics rm8 = measure_roofline(5, 30, static_cast<double>(topk) * (hd * 2.0 + 8.0), [&]() { ES_CHECK(es_nc_dsa_sparse_attn_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gv8.cptr(), gvs.cptr(), gidx.cptr(), go8.ptr(), 1, kv_len, q_h, kv_h, hd, topk, sm_scale, kv_len - 1, nullptr)); });
        char n16[64], n8[64]; std::snprintf(n16, sizeof(n16), "w7a_mqa_tc_dec_%dk_f16_hd256", kv_len / 1024); std::snprintf(n8, sizeof(n8), "w7a_mqa_tc_dec_%dk_fp8_hd256", kv_len / 1024);
        report_roofline(n16, !e16.has_nan_inf && e16.max_abs <= 5e-3 && e16.rel_l2 <= 3e-3, e16, 5e-3, 3e-3, rm16, "MQA16 Split-KV FP16 decode", "q=16,kv=1,topk=2048");
        report_roofline(n8, !e8.has_nan_inf && e8.max_abs <= 5e-2 && e8.rel_l2 <= 4e-2, e8, 5e-2, 4e-2, rm8, "MQA16 Split-KV FP8 decode", "q=16,kv=1,topk=2048");
    }
    {
        const int32_t kv_len = 64, tk = 64;
        std::vector<float> hks(kv_len, 1.0f), hvs(kv_len, 1e-20f); hvs[5] = 1000.0f; hks[7] = hvs[7] = std::numeric_limits<float>::quiet_NaN();
        GuardedBuf<half> gq(q_h * hd), go(q_h * hd); GuardedBuf<uint8_t> gk8(kv_len * hd), gv8(kv_len * hd); GuardedBuf<float> gks(kv_len), gvs(kv_len);
        gq.upload(std::vector<half>(q_h * hd, f32_to_h(0.1f))); gk8.upload(std::vector<uint8_t>(kv_len * hd, es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw(1.0f)));
        gv8.upload(std::vector<uint8_t>(kv_len * hd, es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw(1.0f))); gks.upload(hks); gvs.upload(hvs); go.poison_and_verify();
        bool ok_null = (es_nc_dsa_sparse_attn_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gv8.cptr(), gvs.cptr(), nullptr, go.ptr(), 1, kv_len, q_h, kv_h, hd, 16, sm_scale, kv_len - 1, nullptr) == ES_ERR_INVALID_ARG) && go.verify_poison_intact();
        ES_CHECK(es_nc_dsa_sparse_attn_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gv8.cptr(), gvs.cptr(), nullptr, go.ptr(), 1, kv_len, q_h, kv_h, hd, tk, sm_scale, kv_len - 1, nullptr));
        GuardedBuf<half> gqs(8 * 96, 2), gos(8 * 96, 2); GuardedBuf<uint8_t> gks8(16 * 2 * 96, 1), gvs8(16 * 2 * 96, 1); GuardedBuf<float> gkss(32), gvss(32);
        gqs.upload(std::vector<half>(8 * 96, f32_to_h(0.1f))); gks8.upload(std::vector<uint8_t>(16 * 2 * 96, es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw(1.0f)));
        gvs8.upload(std::vector<uint8_t>(16 * 2 * 96, es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw(0.5f))); gkss.upload(std::vector<float>(32, 1.0f)); gvss.upload(std::vector<float>(32, 1.0f));
        ES_CHECK(es_nc_dsa_sparse_attn_fp8(gqs.cptr(), gks8.cptr(), gkss.cptr(), gvs8.cptr(), gvss.cptr(), nullptr, gos.ptr(), 1, 16, 8, 2, 96, 16, 1.0f / std::sqrt(96.0f), 15, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        bool finite_sc = true, finite_out = true;
        for (auto v : gos.download()) if (!std::isfinite(__half2float(v)) || std::fabs(__half2float(v) - 0.5f) > 5e-2f) finite_sc = false;
        for (auto v : go.download()) if (!std::isfinite(__half2float(v)) || __half2float(v) <= 0.0f) finite_out = false;
        Err e; e.max_abs = (ok_null && finite_sc && finite_out) ? 0.0 : 1.0;
        report("w7a_fp8_attn_outlier_nan_and_misaligned", ok_null && finite_sc && finite_out && go.verify_canaries("fp8_out") && gos.verify_canaries("fp8_sc"), e, 0.0, 0.0, "[v_scale=1000/1e-20, NaN scale->0, null_topk, q=8 hd=96 misaligned]");
    }
}
static void test_dsa_fp8_indexer_4k_h16_and_393k() {
    Rng rng(7301); const int32_t d_idx = 128, topk = 2048;
    {
        const int32_t rows = 4096, kv_len = 4096, h_idx = 4;
        std::vector<half> hq(static_cast<size_t>(rows) * h_idx * d_idx), hw(static_cast<size_t>(rows) * h_idx), hk(static_cast<size_t>(kv_len) * d_idx);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.35f, 0.35f));
        for (auto& v : hw) v = f32_to_h(rng.uniform(0.2f, 1.0f));
        for (auto& v : hk) v = f32_to_h(rng.uniform(-0.35f, 0.35f));
        std::vector<uint8_t> hk8; std::vector<float> hks; quant_host_fp8(hk, kv_len, d_idx, hk8, hks);
        GuardedBuf<half> gq(hq.size()), gw(hw.size()); GuardedBuf<uint8_t> gk8(hk8.size()); GuardedBuf<float> gks(hks.size()); GuardedBuf<int32_t> gout(static_cast<size_t>(rows) * topk);
        gq.upload(hq); gw.upload(hw); gk8.upload(hk8); gks.upload(hks); gout.poison_and_verify();
        ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), gout.ptr(), rows, kv_len, 0, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize()); auto got = gout.download(); int32_t bad_pfx = 0, bad_hi = 0;
        for (int32_t r : {0, 17, 2047}) for (int32_t i = 0; i < topk; ++i) if (got[static_cast<size_t>(r) * topk + i] != (i <= r ? i : -1)) ++bad_pfx;
        const float ws = 1.0f / std::sqrt(static_cast<float>(h_idx * d_idx));
        for (int32_t r : {2048, 3072, 4095}) {
            std::vector<std::pair<float, int32_t>> ref(r + 1); std::vector<float> sby(r + 1);
            for (int32_t j = 0; j <= r; ++j) {
                float sc = 0.0f;
                for (int32_t h = 0; h < h_idx; ++h) {
                    float dot = 0.0f; for (int32_t d = 0; d < d_idx; ++d) dot += __half2float(hq[(static_cast<size_t>(r) * h_idx + h) * d_idx + d]) * es_nc_dsa_fp8::nc_e4m3fn_to_f32_sw(hk8[static_cast<size_t>(j) * d_idx + d]);
                    sc += (__half2float(hw[static_cast<size_t>(r) * h_idx + h]) * ws) * std::max(0.0f, dot);
                }
                sc *= hks[j]; sby[j] = sc; ref[j] = {sc, j};
            }
            std::partial_sort(ref.begin(), ref.begin() + topk, ref.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            std::vector<int32_t> rset(topk); for (int32_t i = 0; i < topk; ++i) rset[i] = ref[i].second; std::sort(rset.begin(), rset.end());
            for (int32_t i = 0; i < topk; ++i) { const int32_t id = got[static_cast<size_t>(r) * topk + i]; if (id < 0 || id > r || (!std::binary_search(rset.begin(), rset.end(), id) && std::fabs(sby[id] - ref[topk - 1].first) > 1e-3f)) ++bad_hi; }
        }
        RooflineMetrics rm = measure_roofline(2, 5, static_cast<double>(2048) * kv_len * 4.0, [&]() { ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), gout.ptr(), rows, kv_len, 0, h_idx, d_idx, topk, nullptr)); });
        Err e; e.max_abs = static_cast<double>(bad_pfx + bad_hi);
        report_roofline("w7a_idx_fp8_4k_pf_rows_hi_tc", gout.verify_canaries("idx_fp8_4k") && bad_pfx == 0 && bad_hi == 0, e, 0.0, 0.0, rm, "rows_hi=2048 TC scorer + prefix bypass", "seq=4096,h=4,topk=2048");
    }
    {
        const int32_t h16 = 16, kv_len = 4096;
        std::vector<half> hq(32 * h16 * d_idx), hw(32 * h16), hk(kv_len * d_idx);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.3f, 0.3f)); for (auto& v : hw) v = f32_to_h(rng.uniform(0.2f, 1.0f)); for (auto& v : hk) v = f32_to_h(rng.uniform(-0.3f, 0.3f));
        std::vector<uint8_t> hk8; std::vector<float> hks; quant_host_fp8(hk, kv_len, d_idx, hk8, hks);
        GuardedBuf<half> gq(hq.size()), gw(hw.size()); GuardedBuf<uint8_t> gk8(hk8.size()); GuardedBuf<float> gks(hks.size()); GuardedBuf<int32_t> gout(32 * topk);
        gq.upload(hq); gw.upload(hw); gk8.upload(hk8); gks.upload(hks);
        es_status_t st_bad = es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), gout.ptr(), 1, kv_len, kv_len - 1, 17, d_idx, topk, nullptr);
        ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), gout.ptr(), 32, kv_len, kv_len - 32, h16, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize()); auto gtc = gout.download();
        ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), gout.ptr(), 1, kv_len, kv_len - 32, h16, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize()); auto gvec = gout.download();
        int32_t bad_h16 = 0; for (int32_t i = 0; i < topk; ++i) if (gtc[i] != gvec[i]) ++bad_h16;
        Err e; e.max_abs = static_cast<double>(bad_h16 + (st_bad == ES_ERR_INVALID_ARG ? 0 : 1));
        report("w7a_idx_fp8_h16_tc_and_vec_parity", st_bad == ES_ERR_INVALID_ARG && bad_h16 == 0, e, 0.0, 0.0, "[h=16 TC==vec, h=17 rejected]");
    }
    for (int32_t kv_len : {24576, 393216}) {
        const int32_t h_idx = 4; std::vector<half> hq(h_idx * d_idx), hw(h_idx), hk(static_cast<size_t>(kv_len) * d_idx);
        for (auto& v : hq) v = f32_to_h(rng.uniform(-0.5f, 0.5f)); for (auto& v : hw) v = f32_to_h(rng.uniform(0.3f, 1.0f));
        if (g_quick_mode) { parallel_for(kv_len, [&](int32_t j) { Rng lrng(7301u ^ (static_cast<uint32_t>(j + 1) * 0x9E3779B9u)); const float amp = ((j % 64) == 0) ? 1.5f : 0.25f; for (int32_t d = 0; d < d_idx; ++d) hk[static_cast<size_t>(j) * d_idx + d] = f32_to_h(lrng.uniform(-amp, amp)); }, 8); }
        else { for (int32_t j = 0; j < kv_len; ++j) { const float amp = ((j % 64) == 0) ? 1.5f : 0.25f; for (int32_t d = 0; d < d_idx; ++d) hk[static_cast<size_t>(j) * d_idx + d] = f32_to_h(rng.uniform(-amp, amp)); } }
        std::vector<uint8_t> hk8; std::vector<float> hks; quant_host_fp8(hk, kv_len, d_idx, hk8, hks);
        GuardedBuf<half> gq(hq.size()), gw(hw.size()), gk16(hk.size()); GuardedBuf<uint8_t> gk8(hk8.size()); GuardedBuf<float> gks(hks.size()); GuardedBuf<int32_t> go16(topk), go8(topk);
        gq.upload(hq); gw.upload(hw); gk16.upload(hk); gk8.upload(hk8); gks.upload(hks);
        ES_CHECK(es_nc_dsa_indexer_topk_f16(gq.cptr(), gk16.cptr(), gw.cptr(), go16.ptr(), 1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr));
        ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), go8.ptr(), 1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize()); auto r16 = go16.download(), r8 = go8.download(); std::sort(r16.begin(), r16.end());
        int32_t hit = 0; for (int32_t id : r8) if (std::binary_search(r16.begin(), r16.end(), id)) ++hit;
        const double recall = static_cast<double>(hit) / static_cast<double>(topk);
        RooflineMetrics rm = measure_roofline(3, 20, static_cast<double>(kv_len) * (d_idx + 8.0) + topk * 4.0, [&]() { ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), go8.ptr(), 1, kv_len, kv_len - 1, h_idx, d_idx, topk, nullptr)); });
        Err e; e.rel_l2 = 1.0 - recall; char name[64], note[64];
        std::snprintf(name, sizeof(name), "w7a_idx_fp8_%dk_recall_roofline", kv_len / 1024); std::snprintf(note, sizeof(note), "recall@2048=%.4f (%d/%d)", recall, hit, topk);
        report_roofline(name, recall >= 0.90, e, 0.0, 0.10, rm, "uint2 FP8 16-thr/tok + 11/11/10 radix", note);
        if (kv_len == 393216) std::printf("BENCH nc_dsa_idx_fp8_384k_us %.4f\n", rm.ms * 1000.0);
    }
}
static void test_dsa_fp8_graph_capture_24k_and_4k_pf() {
    constexpr int32_t kBsz = 4, kKv = 24576, kH = 4, kD = 128, kTopk = 2048, kQH = 16, kKVH = 1, kHD = 256, kSlots = 2;
    const float sm = 1.0f / std::sqrt(static_cast<float>(kHD));
    cudaStream_t cs = nullptr; CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    const bool pw = (es_nc_dsa_indexer_fp8_prewarm_scratch(kBsz, cs) == ES_OK) && (es_nc_dsa_attn_mqa_prewarm_scratch(kBsz, kQH, kHD, cs) == ES_OK);
    std::vector<std::unique_ptr<GuardedBuf<uint8_t>>> sk8, sv8, si8; std::vector<std::unique_ptr<GuardedBuf<float>>> sks, svs, sis;
    std::vector<void*> pk8(kSlots), pv8(kSlots), pi8(kSlots); std::vector<float*> pks(kSlots), pvs(kSlots), pis(kSlots);
    for (int32_t s = 0; s < kSlots; ++s) {
        std::vector<uint8_t> z(static_cast<size_t>(kKv) * kHD, es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw(0.25f));
        sk8.emplace_back(new GuardedBuf<uint8_t>(z.size())); sk8[s]->upload(z); pk8[s] = sk8[s]->ptr();
        sv8.emplace_back(new GuardedBuf<uint8_t>(z.size())); sv8[s]->upload(z); pv8[s] = sv8[s]->ptr();
        si8.emplace_back(new GuardedBuf<uint8_t>(static_cast<size_t>(kKv) * kD)); si8[s]->upload(std::vector<uint8_t>(static_cast<size_t>(kKv) * kD, es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw(0.2f))); pi8[s] = si8[s]->ptr();
        sks.emplace_back(new GuardedBuf<float>(kKv)); sks[s]->upload(std::vector<float>(kKv, 1.0f)); pks[s] = sks[s]->ptr();
        svs.emplace_back(new GuardedBuf<float>(kKv)); svs[s]->upload(std::vector<float>(kKv, 1.0f)); pvs[s] = svs[s]->ptr();
        sis.emplace_back(new GuardedBuf<float>(kKv)); sis[s]->upload(std::vector<float>(kKv, 1.0f)); pis[s] = sis[s]->ptr();
    }
    auto upload_ptrs = [](auto& v) { using P = typename std::decay_t<decltype(v)>::value_type; P* dp = nullptr; CUDA_CHECK(cudaMalloc(&dp, v.size() * sizeof(P))); CUDA_CHECK(cudaMemcpy(dp, v.data(), v.size() * sizeof(P), cudaMemcpyHostToDevice)); return dp; };
    auto dpk8 = upload_ptrs(pk8), dpv8 = upload_ptrs(pv8), dpi8 = upload_ptrs(pi8); auto dpks = upload_ptrs(pks), dpvs = upload_ptrs(pvs), dpis = upload_ptrs(pis);
    GuardedBuf<half> gqi(kBsz * kH * kD), gwi(kBsz * kH), gqa(kBsz * kQH * kHD), go_c(kBsz * kQH * kHD), go_r(kBsz * kQH * kHD);
    GuardedBuf<int32_t> gsl(kBsz), gpo(kBsz), gid_c(kBsz * kTopk), gid_r(kBsz * kTopk);
    gqi.upload(std::vector<half>(kBsz * kH * kD, f32_to_h(0.25f))); gwi.upload(std::vector<half>(kBsz * kH, f32_to_h(0.5f)));
    gqa.upload(std::vector<half>(kBsz * kQH * kHD, f32_to_h(0.2f))); gsl.upload(std::vector<int32_t>{0, 1, 0, 1}); gpo.upload(std::vector<int32_t>{kKv - 1, kKv - 1, 20000, kKv - 8});
    cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
    ES_CHECK(es_nc_dsa_indexer_topk_batched_dpos_fp8(gqi.cptr(), dpi8, dpis, gwi.cptr(), gid_c.ptr(), gsl.cptr(), gpo.cptr(), kBsz, kH, kD, kTopk, cs));
    ES_CHECK(es_nc_dsa_sparse_attn_batched_dpos_fp8(gqa.cptr(), dpk8, dpks, dpv8, dpvs, gid_c.cptr(), go_c.ptr(), gsl.cptr(), gpo.cptr(), kBsz, kQH, kKVH, kHD, kTopk, sm, cs));
    CUDA_CHECK(cudaStreamEndCapture(cs, &gr)); CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    ES_CHECK(es_nc_dsa_indexer_topk_batched_dpos_fp8(gqi.cptr(), dpi8, dpis, gwi.cptr(), gid_r.ptr(), gsl.cptr(), gpo.cptr(), kBsz, kH, kD, kTopk, cs));
    ES_CHECK(es_nc_dsa_sparse_attn_batched_dpos_fp8(gqa.cptr(), dpk8, dpks, dpv8, dpvs, gid_r.cptr(), go_r.ptr(), gsl.cptr(), gpo.cptr(), kBsz, kQH, kKVH, kHD, kTopk, sm, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs)); gid_c.poison_and_verify(); go_c.poison_and_verify();
    CUDA_CHECK(cudaGraphLaunch(ex, cs)); CUDA_CHECK(cudaStreamSynchronize(cs));
    Err eb = compare_f16_bits(go_c.download(), go_r.download());
    int32_t bad_id = 0; auto hc = gid_c.download(), hr = gid_r.download(); for (size_t i = 0; i < hc.size(); ++i) if (hc[i] != hr[i]) ++bad_id;
    CUDA_CHECK(cudaGraphExecDestroy(ex)); CUDA_CHECK(cudaGraphDestroy(gr)); CUDA_CHECK(cudaStreamDestroy(cs));
    CUDA_CHECK(cudaFree(dpk8)); CUDA_CHECK(cudaFree(dpv8)); CUDA_CHECK(cudaFree(dpi8)); CUDA_CHECK(cudaFree(dpks)); CUDA_CHECK(cudaFree(dpvs)); CUDA_CHECK(cudaFree(dpis));
    report("w7a_fp8_graph_capture_24k_b4", pw && bad_id == 0 && !eb.has_nan_inf && eb.max_abs == 0.0 && go_c.verify_canaries("fp8_g_out"), eb, 0.0, 0.0, "[cold prewarm, FP8 idx+MQA dpos graph bit-exact]");
}

}  // namespace

int main(int argc, char** argv) {
    nc_proof::parse_quick_arg(argc, argv);
    print_vram_header("test_nc_proofs_dsa");
    run_canary_self_test();
    test_dsa_prewarm_and_graph_capture_24k();
    test_dsa_sparse_attn_guards_and_misaligned();
    test_dsa_sparse_attn_32h_topk2048(128);
    test_dsa_sparse_attn_32h_topk2048(256);
    test_dsa_sparse_attn_tc_prefill_1024(128);
    test_dsa_sparse_attn_tc_prefill_1024(256);
    test_dsa_kv_append_batched_dpos();
    test_dsa_indexer_topk_nan_ties_and_393k();
    test_dsa_indexer_topk_batched_dpos();
    test_dsa_4k_prefill_preserves_decode_graph();
    test_dsa_fp8_poison_and_kv_append();
    test_dsa_mqa_and_fp8_attn_proofs();
    test_dsa_fp8_indexer_4k_h16_and_393k();
    test_dsa_fp8_graph_capture_24k_and_4k_pf();
    return print_suite_summary("test_nc_proofs_dsa");
}
