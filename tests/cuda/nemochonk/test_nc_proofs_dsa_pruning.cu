// Domain Proof Suite: Lossless Mixed-Sign CS+Box DSA Block Pruning & Shared-Prefix LSE Combine.
// Mathematical spec: k_tilde_j = k_scale_j * e4m3fn(k_fp8_j), sigma_j >= 0 => exact ReLU pull-in.
//   UB_h = w_h >= 0 ? w_h * max(0, min(UB_box, UB_cs)) : w_h * max(0, max(LB_box, LB_cs)).
//   Prune block B strictly when sum_h UB_h + eps_w < tau_2048 => recall@2048 == 1.0000 exact.
//   Shared-prefix LSE combine: exact associative base-2 log-sum-exp merge for prefix + suffix attention.

#include "es_kernels/nemochonk.h"
#include "nc_proof_common.cuh"
#include "../../../kernels/cuda/nemochonk/dsa/nc_dsa_fp8_common.cuh"

extern "C" {
es_status_t es_nc_dsa_kv_quant_append_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* k_fp8, float* k_scale, void* v_fp8, float* v_scale, void* idx_k_fp8, float* idx_k_scale,
    int32_t rows, int32_t dst_pos, int32_t kv_heads, int32_t head_dim, int32_t idx_dim, int32_t kv_cap, es_stream_t stream);
es_status_t es_nc_dsa_indexer_topk_f16(
    const void* q_idx, const void* k_idx, const void* w_idx,
    int32_t* out_topk_indices, int32_t num_queries, int32_t kv_len, int32_t q_pos_offset,
    int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream);
es_status_t es_nc_dsa_indexer_topk_fp8(
    const void* q_idx_f16, const void* k_idx_fp8, const float* k_idx_scale, const void* w_idx_f16,
    int32_t* out_topk, int32_t num_queries, int32_t kv_len, int32_t q_pos_offset,
    int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream);
es_status_t es_nc_dsa_sparse_attn_fp8(
    const void* q_f16, const void* k_fp8, const float* k_scale, const void* v_fp8, const float* v_scale,
    const int32_t* idx_topk, void* out_f16, int32_t rows, int32_t kv_len, int32_t q_heads,
    int32_t kv_heads, int32_t head_dim, int32_t topk, float sm_scale, int32_t q_pos_offset, es_stream_t stream);
}

namespace {

using namespace nc_proof;
using es_nc_dsa_fp8::kDsaBlkSize;
using es_nc_dsa_fp8::kDsaBlkUnprunable;
using es_nc_dsa_fp8::kDsaBlkValid;
using es_nc_dsa_fp8::nc_dsa_block_weighted_ub;
using es_nc_dsa_fp8::nc_dsa_eval_block_ub_scalar;
using es_nc_dsa_fp8::nc_dsa_finalize_head_bound;
using es_nc_dsa_fp8::nc_e4m3fn_to_f32_sw;
using es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw;
using es_nc_dsa_fp8::nc_f32_to_f16_rd;
using es_nc_dsa_fp8::nc_f32_to_f16_ru;
using es_nc_dsa_fp8::nc_prefix_lse_combine_norm_log2;
using es_nc_dsa_fp8::nc_prefix_lse_combine_unnorm_log2;
using es_nc_dsa_fp8::nc_load_scale_safe;
using es_nc_dsa_fp8::NcDsaBlockDigest;
using es_nc_dsa_fp8::NcDsaHeadDotBound;

__global__ void test_round_f16_dir_k(const float* in, __half* out_rd, __half* out_ru, int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (i < n) { out_rd[i] = nc_f32_to_f16_rd(in[i]); out_ru[i] = nc_f32_to_f16_ru(in[i]); }
}

__global__ void test_prefix_lse_k(
    const float* o_p, const float* m_p, const float* l_p,
    const float* o_s, const float* m_s, const float* l_s,
    float* o_norm_out, float* lse_norm_out, float* o_unnorm_out, float* m_out, float* l_out,
    int32_t n_cases, int32_t dim) {
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    if (c >= n_cases || threadIdx.x != 0) return;
    const float* op = o_p + static_cast<int64_t>(c) * dim;
    const float* os = o_s + static_cast<int64_t>(c) * dim;
    float* onu = o_unnorm_out + static_cast<int64_t>(c) * dim;
    float* ono = o_norm_out + static_cast<int64_t>(c) * dim;
    nc_prefix_lse_combine_unnorm_log2(op, m_p[c], l_p[c], os, m_s[c], l_s[c], onu, m_out[c], l_out[c], dim);
    const float lse_p = (l_p[c] > 0.0f && isfinite(m_p[c])) ? (m_p[c] + log2f(l_p[c])) : -INFINITY;
    const float lse_s = (l_s[c] > 0.0f && isfinite(m_s[c])) ? (m_s[c] + log2f(l_s[c])) : -INFINITY;
    const float inv_lp = (l_p[c] > 0.0f) ? (1.0f / l_p[c]) : 0.0f;
    const float inv_ls = (l_s[c] > 0.0f) ? (1.0f / l_s[c]) : 0.0f;
    float wp = 0.0f, ws = 0.0f;
    es_nc_dsa_fp8::nc_prefix_lse_weights_norm_log2(lse_p, lse_s, lse_norm_out[c], wp, ws);
    for (int32_t d = 0; d < dim; ++d) ono[d] = fmaf(wp, op[d] * inv_lp, ws * (os[d] * inv_ls));
}

static NcDsaBlockDigest build_host_digest(
    const std::vector<uint8_t>& k8, const std::vector<float>& ksc, int32_t tok0, int32_t d_idx) {
    NcDsaBlockDigest dig{};
    bool bad = false;
    std::vector<float> mu(d_idx, 0.0f);
    for (int32_t d = 0; d < d_idx; ++d) {
        float sum = 0.0f, mn = INFINITY, mx = -INFINITY;
        for (int32_t j = 0; j < kDsaBlkSize; ++j) {
            const float sc = nc_load_scale_safe(ksc.data(), tok0 + j);
            const float kv = sc * nc_e4m3fn_to_f32_sw(k8[static_cast<size_t>(tok0 + j) * d_idx + d]);
            if (!std::isfinite(kv) || std::fabs(kv) > 65504.0f) { bad = true; break; }
            sum += kv;
            mn = std::min(mn, kv);
            mx = std::max(mx, kv);
        }
        if (bad) break;
        const half h_mu = __float2half_rn(sum / static_cast<float>(kDsaBlkSize));
        mu[d] = __half2float(h_mu);
        dig.k_mean[d] = h_mu;
        dig.k_min[d] = nc_f32_to_f16_rd(mn);
        dig.k_max[d] = nc_f32_to_f16_ru(mx);
    }
    float r_sq = 0.0f;
    if (!bad) {
        for (int32_t j = 0; j < kDsaBlkSize; ++j) {
            const float sc = nc_load_scale_safe(ksc.data(), tok0 + j);
            float dsq = 0.0f;
            for (int32_t d = 0; d < d_idx; ++d) {
                const float diff = sc * nc_e4m3fn_to_f32_sw(k8[static_cast<size_t>(tok0 + j) * d_idx + d]) - mu[d];
                dsq = std::fmaf(diff, diff, dsq);
            }
            r_sq = std::max(r_sq, dsq);
        }
    }
    dig.r_block = (!bad && std::isfinite(r_sq)) ? (std::sqrt(r_sq) * (1.0f + 16.0f * FLT_EPSILON) + 1e-30f) : INFINITY;
    dig.flags = kDsaBlkValid | (bad ? kDsaBlkUnprunable : 0u);
    dig.dim = d_idx;
    dig.count = kDsaBlkSize;
    return dig;
}

static float exact_token_score_host(
    const std::vector<half>& q, const std::vector<half>& w,
    const std::vector<uint8_t>& k8, const std::vector<float>& ksc,
    int32_t tok, int32_t h_idx, int32_t d_idx) {
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(h_idx * d_idx));
    const float sc = nc_load_scale_safe(ksc.data(), tok);
    float total = 0.0f;
    for (int32_t h = 0; h < h_idx; ++h) {
        float dot = 0.0f;
        for (int32_t d = 0; d < d_idx; ++d) {
            dot = std::fmaf(__half2float(q[h * d_idx + d]),
                            nc_e4m3fn_to_f32_sw(k8[static_cast<size_t>(tok) * d_idx + d]), dot);
        }
        total += (__half2float(w[h]) * w_scale) * std::max(0.0f, dot);
    }
    return total * sc;
}

static void test_f16_outward_rounding_exact() {
    Rng rng(0x10B01u);
    std::vector<float> vals = {0.0f, -0.0f, 1.0f, -1.0f, 1e-7f, -1e-7f, 65503.9f, -65503.9f, 65504.0f, -65504.0f};
    for (int32_t i = 0; i < 4096; ++i) vals.push_back(rng.uniform(-1000.0f, 1000.0f));
    for (int32_t i = 0; i < 1024; ++i) vals.push_back(rng.uniform(-1e-4f, 1e-4f));
    const int32_t n = static_cast<int32_t>(vals.size());
    int32_t bad_h = 0, bad_d = 0;
    for (float x : vals) {
        if (__half2float(nc_f32_to_f16_rd(x)) > x || __half2float(nc_f32_to_f16_ru(x)) < x) ++bad_h;
    }
    GuardedBuf<float> gin(n); GuardedBuf<half> grd(n), gru(n);
    gin.upload(vals);
    test_round_f16_dir_k<<<(n + 255) / 256, 256>>>(gin.cptr(), grd.ptr(), gru.ptr(), n);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto hrd = grd.download(), hru = gru.download();
    for (int32_t i = 0; i < n; ++i) {
        if (__half2float(hrd[i]) > vals[i] || __half2float(hru[i]) < vals[i]) ++bad_d;
    }
    Err e; e.max_abs = static_cast<double>(bad_h + bad_d);
    report("p10b_f16_outward_rounding_exact",
           bad_h == 0 && bad_d == 0 && grd.verify_canaries("rd") && gru.verify_canaries("ru"),
           e, 0.0, 0.0, "[host+device rd<=x<=ru]");
}

static void test_dsa_block_ub_adversarial_mixed_sign() {
    Rng rng(0x10B02u);
    constexpr int32_t kH = 8, kD = 128;
    int32_t viol = 0, nan_fail = 0, tighten_viol = 0;
    double max_slack_ratio = 0.0;

    for (int32_t regime = 0; regime < 6; ++regime) {
        std::vector<uint8_t> k8(kDsaBlkSize * kD);
        std::vector<float> ksc(kDsaBlkSize, 1.0f);
        for (int32_t j = 0; j < kDsaBlkSize; ++j) {
            if (regime == 1) {
                const float scales[4] = {1e-6f, 1e-2f, 1.0f, 100.0f};
                ksc[j] = scales[j & 3];
            } else if (regime == 4) {
                ksc[j] = 1e-6f;
            } else if (regime == 5 && j == 17) {
                k8[j * kD + 3] = 0x7Fu; // E4M3FN NaN
            }
            for (int32_t d = 0; d < kD; ++d) {
                if (regime == 5 && j == 17 && d == 3) continue;
                float v = rng.uniform(-1.0f, 1.0f);
                if (regime == 0) v = 0.5f + rng.uniform(-0.08f, 0.08f);
                if (regime == 2) v = rng.uniform(-2.0f, -0.1f);
                if (regime == 3) v = (j == 0) ? 10.0f : rng.uniform(-0.2f, 0.2f);
                k8[j * kD + d] = nc_f32_to_e4m3fn_sw(v);
            }
        }
        const NcDsaBlockDigest dig = build_host_digest(k8, ksc, 0, kD);
        if (regime == 5) {
            if ((dig.flags & kDsaBlkUnprunable) == 0u) ++nan_fail;
            continue;
        }
        for (int32_t trial = 0; trial < 24; ++trial) {
            std::vector<half> q(kH * kD), w(kH);
            std::vector<float> wt(kH), qn(kH, 0.0f);
            const float w_scale = 1.0f / std::sqrt(static_cast<float>(kH * kD));
            for (int32_t h = 0; h < kH; ++h) {
                const float wv = (trial % 3 == 0) ? rng.uniform(0.1f, 2.0f)
                               : (trial % 3 == 1) ? rng.uniform(-2.0f, -0.1f)
                                                  : rng.uniform(-2.0f, 2.0f);
                w[h] = f32_to_h(wv);
                wt[h] = __half2float(w[h]) * w_scale;
                float ns = 0.0f;
                for (int32_t d = 0; d < kD; ++d) {
                    const float qv = (regime == 2) ? rng.uniform(0.1f, 1.0f) : rng.uniform(-1.0f, 1.0f);
                    q[h * kD + d] = f32_to_h(qv);
                    const float qf = __half2float(q[h * kD + d]);
                    ns = std::fmaf(qf, qf, ns);
                }
                qn[h] = std::sqrt(ns);
            }
            const float ub = nc_dsa_eval_block_ub_scalar(q.data(), wt.data(), qn.data(), kH, kD, dig);
            float max_exact = -INFINITY;
            for (int32_t j = 0; j < kDsaBlkSize; ++j) {
                max_exact = std::max(max_exact, exact_token_score_host(q, w, k8, ksc, j, kH, kD));
            }
            if (!(ub >= max_exact)) ++viol;
            if (max_exact > 1e-4f) max_slack_ratio = std::max(max_slack_ratio, static_cast<double>(ub / max_exact));

            // Verify min(UB_box, UB_cs) <= UB_box and <= UB_cs on head 0.
            float box_lb = 0.0f, box_ub = 0.0f, abs_b = 0.0f, cs_m = 0.0f;
            for (int32_t d = 0; d < kD; ++d) {
                const float qv = __half2float(q[d]);
                const float kmn = __half2float(dig.k_min[d]), kmx = __half2float(dig.k_max[d]), kmu = __half2float(dig.k_mean[d]);
                box_ub += (qv >= 0.0f) ? (qv * kmx) : (qv * kmn);
                box_lb += (qv >= 0.0f) ? (qv * kmn) : (qv * kmx);
                abs_b += std::fabs(qv) * std::max(std::fabs(kmn), std::fabs(kmx));
                cs_m = std::fmaf(qv, kmu, cs_m);
            }
            const NcDsaHeadDotBound hb = nc_dsa_finalize_head_bound(box_lb, box_ub, abs_b, cs_m, qn[0] * dig.r_block);
            if (!(hb.ub_dot <= hb.ub_box && hb.ub_dot <= hb.ub_cs && hb.lb_dot >= hb.lb_box && hb.lb_dot >= hb.lb_cs)) ++tighten_viol;
        }
    }
    Err e; e.max_abs = static_cast<double>(viol + nan_fail + tighten_viol);
    char note[96];
    std::snprintf(note, sizeof(note), "viol=%d nan_fail=%d max_ub_ratio=%.2f", viol, nan_fail, max_slack_ratio);
    report("p10b_block_ub_adversarial_mixed_sign", viol == 0 && nan_fail == 0 && tighten_viol == 0, e, 0.0, 0.0, note);
}

static void test_dsa_block_ub_sabotage_red() {
    constexpr int32_t kH = 2, kD = 128;
    std::vector<uint8_t> k8(kDsaBlkSize * kD);
    std::vector<float> ksc(kDsaBlkSize, 1.0f);
    for (int32_t j = 0; j < kDsaBlkSize; ++j) {
        for (int32_t d = 0; d < kD; ++d) k8[j * kD + d] = nc_f32_to_e4m3fn_sw(1.0f + ((j & 1) ? 0.4f : -0.4f));
    }
    const NcDsaBlockDigest dig = build_host_digest(k8, ksc, 0, kD);
    std::vector<half> q(kH * kD, f32_to_h(0.5f)), w(kH);
    w[0] = f32_to_h(-1.0f); w[1] = f32_to_h(0.25f);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(kH * kD));
    std::vector<float> wt = {__half2float(w[0]) * w_scale, __half2float(w[1]) * w_scale};
    std::vector<float> qn(kH, std::sqrt(static_cast<float>(kD) * 0.25f));

    float max_exact = -INFINITY;
    for (int32_t j = 0; j < kDsaBlkSize; ++j) max_exact = std::max(max_exact, exact_token_score_host(q, w, k8, ksc, j, kH, kD));
    const float good_ub = nc_dsa_eval_block_ub_scalar(q.data(), wt.data(), qn.data(), kH, kD, dig);

    // Sabotage 1: forget sign flip when w_h < 0 (use ub_dot instead of lb_dot).
    float bad_sign_ub = 0.0f;
    // Sabotage 2: drop Cauchy-Schwarz radius ||q|| * r_block.
    float bad_rad_ub = 0.0f;
    for (int32_t h = 0; h < kH; ++h) {
        float box_lb = 0.0f, box_ub = 0.0f, abs_b = 0.0f, cs_m = 0.0f;
        for (int32_t d = 0; d < kD; ++d) {
            const float qv = __half2float(q[h * kD + d]);
            const float kmn = __half2float(dig.k_min[d]), kmx = __half2float(dig.k_max[d]), kmu = __half2float(dig.k_mean[d]);
            box_ub += qv * kmx;
            box_lb += qv * kmn;
            abs_b += std::fabs(qv) * std::max(std::fabs(kmn), std::fabs(kmx));
            cs_m = std::fmaf(qv, kmu, cs_m);
        }
        const NcDsaHeadDotBound hb = nc_dsa_finalize_head_bound(box_lb, box_ub, abs_b, cs_m, qn[h] * dig.r_block);
        bad_sign_ub += wt[h] * std::max(0.0f, hb.ub_dot);
        bad_rad_ub += nc_dsa_block_weighted_ub(wt[h], cs_m, cs_m);
    }
    const bool sign_caught = !(bad_sign_ub >= max_exact);
    const bool rad_caught = !(bad_rad_ub >= max_exact);
    const bool good_ok = (good_ub >= max_exact);
    Err e; e.max_abs = static_cast<double>(good_ub - max_exact);
    char note[128];
    std::snprintf(note, sizeof(note), "good=%.4f bad_sign=%.4f bad_rad=%.4f exact=%.4f", good_ub, bad_sign_ub, bad_rad_ub, max_exact);
    report("p10b_block_ub_sabotage_red", good_ok && sign_caught && rad_caught, e, 0.0, 0.0, note);
}

static void test_dsa_pruned_exact_recall_scales() {
    Rng rng(0x10B03u);
    constexpr int32_t kH = 4, kD = 128, kTopk = 2048;
    const int32_t lens[] = {4096, 32768, 131072, 393216};
    for (int32_t kv_len : lens) {
        std::vector<half> hq(kH * kD), hw(kH), hk_src(static_cast<size_t>(kv_len) * kD);
        for (int32_t d = 0; d < kD; ++d) {
            for (int32_t h = 0; h < kH; ++h) hq[h * kD + d] = f32_to_h(rng.uniform(0.15f, 0.45f));
        }
        for (int32_t h = 0; h < kH; ++h) hw[h] = f32_to_h((h == 0) ? 1.2f : rng.uniform(-0.2f, 0.8f));
        // Coherent low blocks interspersed with high-score needle blocks and strong recent window.
        for (int32_t j = 0; j < kv_len; ++j) {
            const bool recent = (j >= kv_len - kTopk);
            const bool needle = ((j / kDsaBlkSize) % 64 == 7);
            const float base = recent ? 0.8f : (needle ? 1.5f : -0.6f);
            for (int32_t d = 0; d < kD; ++d) {
                hk_src[static_cast<size_t>(j) * kD + d] = f32_to_h(base + rng.uniform(-0.08f, 0.08f));
            }
        }
        // Populate buffer A via es_nc_dsa_kv_quant_append_fp8 (enables pruned digest path).
        GuardedBuf<half> gq(hq.size()), gw(hw.size()), gk_src(hk_src.size());
        GuardedBuf<half> gdummy_kv(static_cast<size_t>(kv_len) * 8);
        GuardedBuf<uint8_t> gdummy_kv8(static_cast<size_t>(kv_len) * 8), gk8_pruned(static_cast<size_t>(kv_len) * kD);
        GuardedBuf<float> gdummy_sc(kv_len), gks_pruned(kv_len);
        gq.upload(hq);
        gw.upload(hw);
        gk_src.upload(hk_src);
        gdummy_kv.upload(std::vector<half>(static_cast<size_t>(kv_len) * 8, f32_to_h(0.0f)));
        ES_CHECK(es_nc_dsa_kv_quant_append_fp8(
            gdummy_kv.cptr(), gdummy_kv.cptr(), gk_src.cptr(),
            gdummy_kv8.ptr(), gdummy_sc.ptr(), gdummy_kv8.ptr(), gdummy_sc.ptr(),
            gk8_pruned.ptr(), gks_pruned.ptr(), kv_len, 0, 1, 8, kD, kv_len, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        // Populate buffer B via direct copy (unpopulated digest -> automatic exact full-scan fallback).
        auto h_k8 = gk8_pruned.download(); auto h_ks = gks_pruned.download();
        GuardedBuf<uint8_t> gk8_ref(h_k8.size()); GuardedBuf<float> gks_ref(h_ks.size());
        gk8_ref.upload(h_k8); gks_ref.upload(h_ks);

        GuardedBuf<int32_t> go_p(kTopk), go_r(kTopk);
        go_p.poison_and_verify(); go_r.poison_and_verify();
        // Warm digest build once before timed run.
        ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8_pruned.cptr(), gks_pruned.cptr(), gw.cptr(), go_p.ptr(), 1, kv_len, kv_len - 1, kH, kD, kTopk, nullptr));
        ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8_ref.cptr(), gks_ref.cptr(), gw.cptr(), go_r.ptr(), 1, kv_len, kv_len - 1, kH, kD, kTopk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto rp = go_p.download(), rr = go_r.download();
        int32_t mismatch = 0;
        for (int32_t i = 0; i < kTopk; ++i) if (rp[i] != rr[i]) ++mismatch;
        std::vector<int32_t> sref = rr; std::sort(sref.begin(), sref.end());
        int32_t hit = 0; for (int32_t id : rp) if (std::binary_search(sref.begin(), sref.end(), id)) ++hit;
        const double recall = static_cast<double>(hit) / static_cast<double>(kTopk);

        RooflineMetrics rm = measure_roofline(3, 15, static_cast<double>(kv_len) * (kD + 4.0) + kTopk * 4.0, [&]() {
            ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8_pruned.cptr(), gks_pruned.cptr(), gw.cptr(), go_p.ptr(), 1, kv_len, kv_len - 1, kH, kD, kTopk, nullptr));
        });
        Err e;
        e.max_abs = static_cast<double>(mismatch);
        e.rel_l2 = 1.0 - recall;
        char name[64], note[64];
        std::snprintf(name, sizeof(name), "p10b_idx_pruned_%dk_recall_exact", kv_len / 1024);
        std::snprintf(note, sizeof(note), "recall@2048=%.4f mismatch=%d", recall, mismatch);
        report_roofline(name, mismatch == 0 && recall == 1.0 && go_p.verify_canaries("idx_p") && go_r.verify_canaries("idx_r"),
                        e, 0.0, 0.0, rm, "CS+Box UB block pruning (B=64)", note);
        if (kv_len == 393216) std::printf("BENCH nc_dsa_idx_fp8_pruned_384k_us %.4f\n", rm.ms * 1000.0);

        // Overwrite invalidation proof at 32K: replace a pruned block with strong spikes.
        if (kv_len == 32768) {
            const int32_t ov_pos = 128;
            std::vector<half> spike(kDsaBlkSize * kD, f32_to_h(4.0f));
            GuardedBuf<half> gspike(spike.size()); gspike.upload(spike);
            ES_CHECK(es_nc_dsa_kv_quant_append_fp8(
                gdummy_kv.cptr(), gdummy_kv.cptr(), gspike.cptr(),
                gdummy_kv8.ptr(), gdummy_sc.ptr(), gdummy_kv8.ptr(), gdummy_sc.ptr(),
                gk8_pruned.ptr(), gks_pruned.ptr(), kDsaBlkSize, ov_pos, 1, 8, kD, kv_len, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            h_k8 = gk8_pruned.download(); h_ks = gks_pruned.download();
            gk8_ref.upload(h_k8); gks_ref.upload(h_ks);
            ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8_pruned.cptr(), gks_pruned.cptr(), gw.cptr(), go_p.ptr(), 1, kv_len, kv_len - 1, kH, kD, kTopk, nullptr));
            ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8_ref.cptr(), gks_ref.cptr(), gw.cptr(), go_r.ptr(), 1, kv_len, kv_len - 1, kH, kD, kTopk, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            rp = go_p.download(); rr = go_r.download();
            int32_t ov_bad = 0;
            for (int32_t i = 0; i < kTopk; ++i) {
                if (rp[i] != rr[i]) ++ov_bad;
            }
            Err eo; eo.max_abs = static_cast<double>(ov_bad);
            report("p10b_idx_pruned_overwrite_invalidates", ov_bad == 0 && go_p.verify_canaries("idx_ov"), eo, 0.0, 0.0, "[spike overwrite exact]");
        }
    }
}

static void test_prefix_lse_combine_exact() {
    Rng rng(0x10B04u);
    constexpr int32_t kP = 256, kS = 64, kTot = kP + kS, kDim = 128;
    // Build single-pass exact attention over kP + kS and split (prefix, suffix) LSE merge.
    std::vector<double> q(kDim), k(kTot * kDim), v(kTot * kDim);
    for (int32_t d = 0; d < kDim; ++d) q[d] = rng.uniform(-0.4f, 0.4f);
    for (int32_t t = 0; t < kTot; ++t) {
        for (int32_t d = 0; d < kDim; ++d) {
            k[t * kDim + d] = rng.uniform(-0.4f, 0.4f);
            v[t * kDim + d] = rng.uniform(-0.8f, 0.8f);
        }
    }
    const double sm_log2 = (1.0 / std::sqrt(static_cast<double>(kDim))) * 1.4426950408889634074;
    auto run_range = [&](int32_t lo, int32_t hi, std::vector<double>& out_acc, double& m_out, double& l_out) {
        out_acc.assign(kDim, 0.0);
        m_out = -1e300;
        l_out = 0.0;
        std::vector<double> sc(hi - lo);
        for (int32_t t = lo; t < hi; ++t) {
            double dot = 0.0;
            for (int32_t d = 0; d < kDim; ++d) dot += q[d] * k[t * kDim + d];
            sc[t - lo] = dot * sm_log2; m_out = std::max(m_out, sc[t - lo]);
        }
        for (int32_t t = lo; t < hi; ++t) {
            const double p = std::exp2(sc[t - lo] - m_out); l_out += p;
            for (int32_t d = 0; d < kDim; ++d) out_acc[d] += p * v[t * kDim + d];
        }
    };
    std::vector<double> acc_full, acc_p, acc_s;
    double m_f = 0, l_f = 0, m_p = 0, l_p = 0, m_s = 0, l_s = 0;
    run_range(0, kTot, acc_full, m_f, l_f);
    run_range(0, kP, acc_p, m_p, l_p);
    run_range(kP, kTot, acc_s, m_s, l_s);

    constexpr int32_t kCases = 4;
    std::vector<float> hop(kCases * kDim, 0.0f), hos(kCases * kDim, 0.0f);
    std::vector<float> hmp = {static_cast<float>(m_p), 40.0f, -INFINITY, static_cast<float>(m_p)};
    std::vector<float> hlp = {static_cast<float>(l_p), 3.0f, 0.0f, static_cast<float>(l_p)};
    std::vector<float> hms = {static_cast<float>(m_s), -40.0f, static_cast<float>(m_s), -INFINITY};
    std::vector<float> hls = {static_cast<float>(l_s), 5.0f, static_cast<float>(l_s), 0.0f};
    for (int32_t c = 0; c < kCases; ++c) {
        for (int32_t d = 0; d < kDim; ++d) {
            hop[c * kDim + d] = (c == 2) ? 0.0f : static_cast<float>(acc_p[d]);
            hos[c * kDim + d] = (c == 3) ? 0.0f : static_cast<float>(acc_s[d]);
        }
    }
    GuardedBuf<float> gop(hop.size()), gos(hos.size()), gmp(kCases), glp(kCases), gms(kCases), gls(kCases);
    GuardedBuf<float> gono(hop.size()), gonu(hop.size()), glsen(kCases), gmout(kCases), glout(kCases);
    gop.upload(hop);
    gos.upload(hos);
    gmp.upload(hmp);
    glp.upload(hlp);
    gms.upload(hms);
    gls.upload(hls);
    test_prefix_lse_k<<<kCases, 32>>>(
        gop.cptr(), gmp.cptr(), glp.cptr(), gos.cptr(), gms.cptr(), gls.cptr(),
        gono.ptr(), glsen.ptr(), gonu.ptr(), gmout.ptr(), glout.ptr(), kCases, kDim);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto hono = gono.download(), honu = gonu.download(), hm = gmout.download(), hl = glout.download();
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (int32_t d = 0; d < kDim; ++d) {
        const double ref = acc_full[d] / l_f;
        const double gn = hono[d], gu = honu[d] / hl[0];
        max_abs = std::max(max_abs, std::max(std::fabs(gn - ref), std::fabs(gu - ref)));
        num += (gn - ref) * (gn - ref); den += ref * ref;
    }
    // Check empty-prefix (case 2) and empty-suffix (case 3) identity.
    for (int32_t d = 0; d < kDim; ++d) {
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(honu[2 * kDim + d] - hos[2 * kDim + d])));
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(honu[3 * kDim + d] - hop[3 * kDim + d])));
    }
    const bool shift_ok = std::isfinite(hm[1]) && std::fabs(hm[1] - 40.0f) == 0.0f && std::fabs(hl[1] - 3.0f) < 1e-5f;
    Err e;
    e.max_abs = max_abs;
    e.rel_l2 = std::sqrt(num / std::max(den, 1e-30));
    report("p10b_prefix_lse_combine_exact",
           shift_ok && e.max_abs <= 1e-5 && e.rel_l2 <= 1e-5 && gono.verify_canaries("lse_n") && gonu.verify_canaries("lse_u"),
           e, 1e-5, 1e-5, "[prefix+suffix+shift+empty exact]");
}

static void test_dsa_prefill_multitile_parity() {
    // At kv_len=262144, per_row_bytes ~= 1.04 MiB => max_chunk=48 (rounded down to multiple of 16).
    // num_queries=53 forces two tiles: tile 0 = 48 (TC fast path on FP8), tile 1 = 5 (non-TC tail).
    Rng rng(0xF41601u);
    constexpr int32_t kKvLen = 262144, kQueries = 53, kTile0 = 48, kH = 4, kD = 128, kTopk = 2048;
    const int32_t q_off = kKvLen - kQueries;
    std::vector<half> hq(static_cast<size_t>(kQueries) * kH * kD);
    std::vector<half> hw(static_cast<size_t>(kQueries) * kH);
    for (auto& v : hq) v = f32_to_h(rng.uniform(-0.4f, 0.4f));
    for (auto& v : hw) v = f32_to_h(rng.uniform(0.1f, 0.9f));

    std::vector<uint8_t> hk8(static_cast<size_t>(kKvLen) * kD);
    std::vector<float> hks(kKvLen);
    std::vector<half> hk16(static_cast<size_t>(kKvLen) * kD);
    for (int32_t j = 0; j < kKvLen; ++j) {
        const bool spike = ((j % 127) == 0);
        hks[j] = spike ? 0.5f : 0.125f;
        for (int32_t d = 0; d < kD; ++d) {
            const uint8_t mag = static_cast<uint8_t>(1u + ((j * 17 + d * 31) % 60));
            const uint8_t sign = (((j + d * 3) & 1) != 0) ? 0x80u : 0x00u;
            const uint8_t b = static_cast<uint8_t>(sign | mag);
            hk8[static_cast<size_t>(j) * kD + d] = b;
            hk16[static_cast<size_t>(j) * kD + d] = f32_to_h(nc_e4m3fn_to_f32_sw(b) * hks[j]);
        }
    }

    GuardedBuf<half> gq(hq.size()), gw(hw.size()), gk16(hk16.size());
    GuardedBuf<uint8_t> gk8(hk8.size());
    GuardedBuf<float> gks(hks.size());
    gq.upload(hq);
    gw.upload(hw);
    gk16.upload(hk16);
    gk8.upload(hk8);
    gks.upload(hks);

    GuardedBuf<int32_t> go_mt(static_cast<size_t>(kQueries) * kTopk);
    GuardedBuf<int32_t> go_t0(static_cast<size_t>(kTile0) * kTopk);
    GuardedBuf<int32_t> go_r1(kTopk);
    go_mt.poison_and_verify();
    go_t0.poison_and_verify();
    go_r1.poison_and_verify();

    // FP8 multi-tile (48 + 5) vs single-tile TC reference (tile 0) & single-row vec reference (tile 1).
    ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), go_mt.ptr(), kQueries, kKvLen, q_off, kH, kD, kTopk, nullptr));
    ES_CHECK(es_nc_dsa_indexer_topk_fp8(gq.cptr(), gk8.cptr(), gks.cptr(), gw.cptr(), go_t0.ptr(), kTile0, kKvLen, q_off, kH, kD, kTopk, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto r_mt = go_mt.download(), r_t0 = go_t0.download();
    int32_t bad_fp8 = 0;
    const int32_t t0_rows[] = {0, 15, 16, 47};
    for (int32_t r : t0_rows) {
        for (int32_t i = 0; i < kTopk; ++i) {
            if (r_mt[static_cast<size_t>(r) * kTopk + i] != r_t0[static_cast<size_t>(r) * kTopk + i]) ++bad_fp8;
        }
    }
    const int32_t tail_rows[] = {48, 52};
    for (int32_t r : tail_rows) {
        ES_CHECK(es_nc_dsa_indexer_topk_fp8(
            gq.cptr() + static_cast<size_t>(r) * kH * kD, gk8.cptr(), gks.cptr(),
            gw.cptr() + static_cast<size_t>(r) * kH, go_r1.ptr(), 1, kKvLen, q_off + r, kH, kD, kTopk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto rr = go_r1.download();
        for (int32_t i = 0; i < kTopk; ++i) {
            if (r_mt[static_cast<size_t>(r) * kTopk + i] != rr[i]) ++bad_fp8;
        }
    }
    Err ef8; ef8.max_abs = static_cast<double>(bad_fp8);
    report("f4_dsa_fp8_prefill_multitile_parity",
           bad_fp8 == 0 && go_mt.verify_canaries("f4_fp8_mt") && go_t0.verify_canaries("f4_fp8_t0") && go_r1.verify_canaries("f4_fp8_r1"),
           ef8, 0.0, 0.0, "[256K kv_len, 53 rows => 48(TC)+5(vec) exact]");

    // FP16 multi-tile (48 + 5) vs single-row reference across all boundary rows.
    go_mt.poison_and_verify(); go_r1.poison_and_verify();
    ES_CHECK(es_nc_dsa_indexer_topk_f16(gq.cptr(), gk16.cptr(), gw.cptr(), go_mt.ptr(), kQueries, kKvLen, q_off, kH, kD, kTopk, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto r_mt16 = go_mt.download();
    int32_t bad_f16 = 0;
    const int32_t all_rows[] = {0, 15, 16, 47, 48, 52};
    for (int32_t r : all_rows) {
        ES_CHECK(es_nc_dsa_indexer_topk_f16(
            gq.cptr() + static_cast<size_t>(r) * kH * kD, gk16.cptr(),
            gw.cptr() + static_cast<size_t>(r) * kH, go_r1.ptr(), 1, kKvLen, q_off + r, kH, kD, kTopk, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto rr = go_r1.download();
        for (int32_t i = 0; i < kTopk; ++i) {
            if (r_mt16[static_cast<size_t>(r) * kTopk + i] != rr[i]) ++bad_f16;
        }
    }
    Err ef16; ef16.max_abs = static_cast<double>(bad_f16);
    report("f4_dsa_f16_prefill_multitile_parity",
           bad_f16 == 0 && go_mt.verify_canaries("f4_f16_mt") && go_r1.verify_canaries("f4_f16_r1"),
           ef16, 0.0, 0.0, "[256K kv_len, 53 rows => 48+5 exact]");
}

}  // namespace

int main() {
    print_vram_header("test_nc_proofs_dsa_pruning");
    run_canary_self_test();
    test_f16_outward_rounding_exact();
    test_dsa_block_ub_adversarial_mixed_sign();
    test_dsa_block_ub_sabotage_red();
    test_dsa_pruned_exact_recall_scales();
    test_prefix_lse_combine_exact();
    test_dsa_prefill_multitile_parity();
    return print_suite_summary("test_nc_proofs_dsa_pruning");
}
