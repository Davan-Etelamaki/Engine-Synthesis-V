// Scope: Multi-stream PLE verify isolation, batch/offset & tree CPU oracles, grow race, and graph-capture/retired-pin guards.
// Targets: es_ple_{prealloc_verify,inject_verify_f32,inject_verify_batch_f32,inject_verify_tree_f32,commit_verify_f32,commit_verify_offset_f32,commit_verify_path_f32}, es_internal::es_drain_retired_bufs_device_wide.
// Invariants: 2-stream bit-exact non-aliasing vs CPU FP32 oracle, NaN poison+OOB canary, overflow/cold-commit reject, pinned retired node retention across sibling unpin, CUDA-event roofline.
#include "common/es_stream_scratch.cuh"
#include "es_kernels/common.h"
#include "es_kernels/gr_mix.h"
#include "test_common.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

inline float silu_host(float x) {
    return x / (1.0f + std::exp(-x));
}

void ref_ple_inject_seq(
    std::vector<float>& streams,
    const std::vector<half>& key_f16,
    const std::vector<half>& val_f16,
    const std::vector<half>& norm_key_w,
    const std::vector<half>& norm_query_w,
    const std::vector<half>& norm_conv_w,
    const std::vector<half>& conv1d_w,
    std::vector<float>& conv_state,
    const std::vector<int32_t>& slots_vec,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps)
{
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t win = (conv_k > 1 && dilation > 0) ? (conv_k - 1) * dilation : 0;
    const float gate_scale = 1.0f / std::sqrt((float)hidden_dim);

    for (int32_t r = 0; r < rows; ++r) {
        int32_t slot = (r < (int32_t)slots_vec.size()) ? slots_vec[r] : 0;
        if (slot < 0 || slot >= max_slots) slot = 0;
        for (int32_t h = 0; h < hc_mult; ++h) {
            const int32_t base = h * hidden_dim;
            const size_t s_base = (size_t)r * hc_hidden + base;
            const size_t v_base = (size_t)r * hidden_dim;

            double sq_k = 0.0, sq_q = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float kv = f16_to_f32(key_f16[s_base + d]);
                float qv = streams[s_base + d];
                sq_k += (double)kv * kv;
                sq_q += (double)qv * qv;
            }
            float inv_k = 1.0f / std::sqrt((float)(sq_k / hidden_dim) + eps);
            float inv_q = 1.0f / std::sqrt((float)(sq_q / hidden_dim) + eps);

            double dot = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float kn = f16_to_f32(key_f16[s_base + d]) * inv_k * (1.0f + f16_to_f32(norm_key_w[base + d]));
                float qn = streams[s_base + d] * inv_q * (1.0f + f16_to_f32(norm_query_w[base + d]));
                dot += (double)qn * kn;
            }
            float g = (float)dot * gate_scale;
            float ag = std::max(std::fabs(g), 1e-6f);
            float ss = (g > 0.0f) ? std::sqrt(ag) : ((g < 0.0f) ? -std::sqrt(ag) : 0.0f);
            float sig = 1.0f / (1.0f + std::exp(-ss));

            std::vector<float> gv((size_t)hidden_dim);
            double sq_c = 0.0;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                gv[d] = sig * f16_to_f32(val_f16[v_base + d]);
                streams[s_base + d] += gv[d];
                sq_c += (double)gv[d] * gv[d];
            }
            float inv_c = 1.0f / std::sqrt((float)(sq_c / hidden_dim) + eps);

            const size_t slot_st_base = (size_t)slot * win * hc_hidden + base;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float gn = gv[d] * inv_c * (1.0f + f16_to_f32(norm_conv_w[base + d]));
                int32_t c = base + d;
                float conv_sum = gn * f16_to_f32(conv1d_w[(size_t)c * conv_k + (conv_k - 1)]);
                for (int32_t tap = 0; tap < conv_k - 1; ++tap) {
                    int32_t hist_t = win - (conv_k - 1 - tap) * dilation;
                    if (hist_t >= 0 && hist_t < win) {
                        float hv = conv_state[slot_st_base + (size_t)hist_t * hc_hidden + d];
                        conv_sum += hv * f16_to_f32(conv1d_w[(size_t)c * conv_k + tap]);
                    }
                }
                for (int32_t t = 0; t < win - 1; ++t) {
                    conv_state[slot_st_base + (size_t)t * hc_hidden + d] =
                        conv_state[slot_st_base + (size_t)(t + 1) * hc_hidden + d];
                }
                conv_state[slot_st_base + (size_t)(win - 1) * hc_hidden + d] = gn;
                streams[s_base + d] += silu_host(conv_sum);
            }
        }
    }
}

void run_ple_verify_stream_isolation_and_guards(int& fails) {
    auto all_finite_f32 = [](const std::vector<float>& v) -> bool {
        for (float x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    auto ref_ple_tree = [](std::vector<float>& streams, const std::vector<half>& key,
                           const std::vector<half>& val, const std::vector<half>& nk,
                           const std::vector<half>& nq, const std::vector<half>& nc,
                           const std::vector<half>& cw, const std::vector<float>& cs_init,
                           const std::vector<int32_t>& parent, const std::vector<int32_t>& path,
                           int32_t n_rows, int32_t hd, int32_t hcm, int32_t ck,
                           int32_t dil, int32_t kn, float eps_v, std::vector<float>& out_commit) {
        const int32_t hch = hcm * hd;
        const int32_t win_v = (ck - 1) * dil;
        const float gs = 1.0f / std::sqrt((float)hd);
        std::vector<float> gn((size_t)n_rows * hch, 0.0f);
        for (int h = 0; h < hcm; ++h) {
            int base = h * hd;
            for (int r = 0; r < n_rows; ++r) {
                size_t sb = (size_t)r * hch + base;
                size_t vb = (size_t)r * hd;
                double sqk = 0.0, sqq = 0.0;
                for (int d = 0; d < hd; ++d) {
                    float kv = f16_to_f32(key[sb + d]);
                    float qv = streams[sb + d];
                    sqk += (double)kv * kv;
                    sqq += (double)qv * qv;
                }
                float ik = 1.0f / std::sqrt((float)(sqk / hd) + eps_v);
                float iq = 1.0f / std::sqrt((float)(sqq / hd) + eps_v);
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    float knv = f16_to_f32(key[sb + d]) * ik * (1.0f + f16_to_f32(nk[base + d]));
                    float qnv = streams[sb + d] * iq * (1.0f + f16_to_f32(nq[base + d]));
                    dot += (double)qnv * knv;
                }
                float g = (float)dot * gs;
                float ag = std::max(std::fabs(g), 1e-6f);
                float ss = (g > 0.0f) ? std::sqrt(ag) : ((g < 0.0f) ? -std::sqrt(ag) : 0.0f);
                float sig = 1.0f / (1.0f + std::exp(-ss));
                double sqc = 0.0;
                for (int d = 0; d < hd; ++d) {
                    float gv = sig * f16_to_f32(val[vb + d]);
                    streams[sb + d] += gv;
                    sqc += (double)gv * gv;
                }
                float ic = 1.0f / std::sqrt((float)(sqc / hd) + eps_v);
                for (int d = 0; d < hd; ++d) {
                    float gv = sig * f16_to_f32(val[vb + d]);
                    float gnv = gv * ic * (1.0f + f16_to_f32(nc[base + d]));
                    gn[sb + d] = gnv;
                    int c = base + d;
                    float cs = gnv * f16_to_f32(cw[(size_t)c * ck + (ck - 1)]);
                    for (int tap = 0; tap < ck - 1; ++tap) {
                        int cur = r;
                        int rem = (ck - 1 - tap) * dil;
                        while (rem > 0 && cur >= 0) {
                            cur = parent[cur];
                            --rem;
                        }
                        float hv = 0.0f;
                        if (cur >= 0) {
                            hv = gn[(size_t)cur * hch + base + d];
                        } else {
                            int ht = win_v - 1 - rem;
                            if (ht >= 0 && ht < win_v) hv = cs_init[(size_t)ht * hch + base + d];
                        }
                        cs += hv * f16_to_f32(cw[(size_t)c * ck + tap]);
                    }
                    streams[sb + d] += silu_host(cs);
                }
            }
        }
        out_commit.assign((size_t)win_v * hch, 0.0f);
        for (int t = 0; t < win_v; ++t) {
            int src = kn + t;
            for (int c = 0; c < hch; ++c) {
                out_commit[(size_t)t * hch + c] = (src < win_v)
                    ? cs_init[(size_t)src * hch + c]
                    : gn[(size_t)path[src - win_v] * hch + c];
            }
        }
    };

    Xorshift32 rng(0x51A7E2u);
    const int32_t rows = 4, tree_rows = 6, keep_n = 2, tree_keep_n = 3;
    const int32_t hidden_dim = 128, hc_mult = 4, hc_hidden = hc_mult * hidden_dim;
    const int32_t conv_k = 4, dilation = 2, win = (conv_k - 1) * dilation, max_slots = 2;
    const float eps = 1e-6f;
    const size_t s_elems = (size_t)rows * hc_hidden;
    const size_t v_elems = (size_t)rows * hidden_dim;
    const size_t cs_elems = (size_t)max_slots * win * hc_hidden;
    const size_t slot_cs_elems = (size_t)win * hc_hidden;
    const size_t ts_elems = (size_t)tree_rows * hc_hidden;
    const size_t tv_elems = (size_t)tree_rows * hidden_dim;

    std::vector<half> h_nk(hc_hidden), h_nq(hc_hidden), h_nc(hc_hidden), h_cw((size_t)hc_hidden * conv_k);
    fill_rand_f16(h_nk, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nq, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nc, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cw, rng, -0.25f, 0.25f);
    std::vector<float> h_s1(s_elems), h_s2(s_elems), h_cs1(cs_elems), h_cs2(cs_elems);
    std::vector<half> h_k1(s_elems), h_k2(s_elems), h_v1(v_elems), h_v2(v_elems);
    fill_rand_f32(h_s1, rng, -0.45f, 0.45f);
    fill_rand_f32(h_s2, rng, -0.75f, 0.75f);
    fill_rand_f32(h_cs1, rng, -0.35f, 0.35f);
    fill_rand_f32(h_cs2, rng, -0.65f, 0.65f);
    fill_rand_f16(h_k1, rng, -0.4f, 0.4f);
    fill_rand_f16(h_k2, rng, -0.8f, 0.8f);
    fill_rand_f16(h_v1, rng, -0.4f, 0.4f);
    fill_rand_f16(h_v2, rng, -0.8f, 0.8f);
    std::vector<int32_t> h_slots(rows, 0);

    std::vector<float> ref_s1 = h_s1, ref_s2 = h_s2, ref_cs1_all = h_cs1, ref_cs2_all = h_cs2;
    std::vector<float> ref_sk1 = h_s1, ref_sk2 = h_s2, ref_ck1 = h_cs1, ref_ck2 = h_cs2;
    ref_ple_inject_seq(ref_s1, h_k1, h_v1, h_nk, h_nq, h_nc, h_cw, ref_cs1_all,
                       h_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);
    ref_ple_inject_seq(ref_s2, h_k2, h_v2, h_nk, h_nq, h_nc, h_cw, ref_cs2_all,
                       h_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);
    ref_ple_inject_seq(ref_sk1, h_k1, h_v1, h_nk, h_nq, h_nc, h_cw, ref_ck1,
                       h_slots, keep_n, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);
    ref_ple_inject_seq(ref_sk2, h_k2, h_v2, h_nk, h_nq, h_nc, h_cw, ref_ck2,
                       h_slots, keep_n, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);

    law33::GuardedBuf<half> g_nk(h_nk.size()), g_nq(h_nq.size()), g_nc(h_nc.size()), g_cw(h_cw.size());
    law33::GuardedBuf<half> g_k1(s_elems), g_k2(s_elems), g_v1(v_elems), g_v2(v_elems);
    law33::GuardedBuf<int32_t> g_slots(h_slots.size());
    law33::GuardedBuf<float> g_s1(s_elems), g_s2(s_elems), g_cs1(cs_elems), g_cs2(cs_elems);
    law33::GuardedBuf<float> g_stg1(slot_cs_elems), g_stg2(slot_cs_elems);
    law33::GuardedBuf<float> g_out_c1(slot_cs_elems), g_out_c2(slot_cs_elems);
    g_nk.upload(h_nk);
    g_nq.upload(h_nq);
    g_nc.upload(h_nc);
    g_cw.upload(h_cw);
    g_k1.upload(h_k1);
    g_k2.upload(h_k2);
    g_v1.upload(h_v1);
    g_v2.upload(h_v2);
    g_slots.upload(h_slots);
    std::vector<float> h_stg1(h_cs1.begin(), h_cs1.begin() + (ptrdiff_t)slot_cs_elems);
    std::vector<float> h_stg2(h_cs2.begin(), h_cs2.begin() + (ptrdiff_t)slot_cs_elems);
    g_stg1.upload(h_stg1);
    g_stg2.upload(h_stg2);

    cudaStream_t s1 = nullptr, s2 = nullptr, s_cap = nullptr, s_cold = nullptr, s_sib = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_cap, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_cold, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_sib, cudaStreamNonBlocking));
    auto es_s = [](cudaStream_t s) { return reinterpret_cast<es_stream_t>(s); };

    // Single-stream baselines.
    g_s1.poison_and_verify(1);
    g_cs1.poison_and_verify(2);
    g_out_c1.poison_and_verify(3);
    g_s1.upload(h_s1);
    g_cs1.upload(h_cs1);
    ES_CHECK(es_ple_inject_verify_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                      g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), rows,
                                      hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s1)));
    ES_CHECK(es_ple_commit_verify_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, es_s(s1)));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    std::vector<float> base_s1 = g_s1.download();
    std::vector<float> base_c1 = g_out_c1.download();

    g_s2.poison_and_verify(4);
    g_cs2.poison_and_verify(5);
    g_out_c2.poison_and_verify(6);
    g_s2.upload(h_s2);
    g_cs2.upload(h_cs2);
    ES_CHECK(es_ple_inject_verify_f32(g_s2.ptr(), g_k2.cptr(), g_v2.cptr(), g_nk.cptr(), g_nq.cptr(),
                                      g_nc.cptr(), g_cw.cptr(), g_cs2.ptr(), g_slots.cptr(), rows,
                                      hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s2)));
    ES_CHECK(es_ple_commit_verify_f32(g_out_c2.ptr(), g_stg2.cptr(), keep_n, win, hc_hidden, es_s(s2)));
    CUDA_CHECK(cudaStreamSynchronize(s2));
    std::vector<float> base_s2 = g_s2.download();
    std::vector<float> base_c2 = g_out_c2.download();

    float distinct_diff = 0.0f;
    for (size_t i = 0; i < slot_cs_elems; ++i) {
        distinct_diff = std::max(distinct_diff, std::fabs(base_c1[i] - base_c2[i]));
    }
    ErrStats e1 = compute_err_f32(base_s1.data(), ref_s1.data(), s_elems);
    ErrStats ec1 = compute_err_f32(base_c1.data(), ref_ck1.data(), slot_cs_elems);
    ErrStats e2 = compute_err_f32(base_s2.data(), ref_s2.data(), s_elems);
    ErrStats ec2 = compute_err_f32(base_c2.data(), ref_ck2.data(), slot_cs_elems);
    float worst_abs = std::max(std::max(e1.max_abs, ec1.max_abs), std::max(e2.max_abs, ec2.max_abs));
    float worst_rel = std::max(std::max(e1.rel_l2, ec1.rel_l2), std::max(e2.rel_l2, ec2.rel_l2));
    bool two_ok = (distinct_diff > 1e-2f) && (worst_abs < 2e-4f) &&
                  all_finite_f32(base_s1) && all_finite_f32(base_c1) &&
                  all_finite_f32(base_s2) && all_finite_f32(base_c2);
    for (int iter = 0; iter < 16 && two_ok; ++iter) {
        g_s1.upload(h_s1);
        g_cs1.upload(h_cs1);
        g_out_c1.poison_and_verify((uint8_t)(iter & 15));
        g_s2.upload(h_s2);
        g_cs2.upload(h_cs2);
        g_out_c2.poison_and_verify((uint8_t)((iter + 3) & 15));
        ES_CHECK(es_ple_inject_verify_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                          g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), rows,
                                          hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s1)));
        ES_CHECK(es_ple_inject_verify_f32(g_s2.ptr(), g_k2.cptr(), g_v2.cptr(), g_nk.cptr(), g_nq.cptr(),
                                          g_nc.cptr(), g_cw.cptr(), g_cs2.ptr(), g_slots.cptr(), rows,
                                          hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s2)));
        ES_CHECK(es_ple_commit_verify_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, es_s(s1)));
        ES_CHECK(es_ple_commit_verify_f32(g_out_c2.ptr(), g_stg2.cptr(), keep_n, win, hc_hidden, es_s(s2)));
        CUDA_CHECK(cudaStreamSynchronize(s1));
        CUDA_CHECK(cudaStreamSynchronize(s2));
        auto got_s1 = g_s1.download();
        auto got_c1 = g_out_c1.download();
        auto got_s2 = g_s2.download();
        auto got_c2 = g_out_c2.download();
        if (std::memcmp(got_s1.data(), base_s1.data(), s_elems * sizeof(float)) != 0 ||
            std::memcmp(got_c1.data(), base_c1.data(), slot_cs_elems * sizeof(float)) != 0 ||
            std::memcmp(got_s2.data(), base_s2.data(), s_elems * sizeof(float)) != 0 ||
            std::memcmp(got_c2.data(), base_c2.data(), slot_cs_elems * sizeof(float)) != 0) {
            two_ok = false;
        }
    }
    bool can_ok = g_s1.verify_canaries("ple_s1") && g_cs1.verify_canaries("ple_cs1") &&
                  g_out_c1.verify_canaries("ple_c1") && g_s2.verify_canaries("ple_s2") &&
                  g_cs2.verify_canaries("ple_cs2") && g_out_c2.verify_canaries("ple_c2");
    report_case("ple_verify_two_stream_oracle_and_bitexact", two_ok && can_ok,
                worst_abs, worst_rel, 0.0f, 0.0, 0.0, fails);

    // 2. Positive CPU oracle for es_ple_inject_verify_batch_f32 + es_ple_commit_verify_offset_f32 (row_offset=2, keep_n=2).
    {
        const int32_t bsz = 2, rps = 2;
        std::vector<int32_t> h_bslots = {0, 1}, sl0 = {0, 0}, sl1 = {1, 1};
        std::vector<float> ref_b0(h_s1.begin(), h_s1.begin() + (ptrdiff_t)(rps * hc_hidden));
        std::vector<float> ref_b1(h_s1.begin() + (ptrdiff_t)(rps * hc_hidden), h_s1.end());
        std::vector<half> hk0(h_k1.begin(), h_k1.begin() + (ptrdiff_t)(rps * hc_hidden));
        std::vector<half> hk1(h_k1.begin() + (ptrdiff_t)(rps * hc_hidden), h_k1.end());
        std::vector<half> hv0(h_v1.begin(), h_v1.begin() + (ptrdiff_t)(rps * hidden_dim));
        std::vector<half> hv1(h_v1.begin() + (ptrdiff_t)(rps * hidden_dim), h_v1.end());
        std::vector<float> ref_bcs = h_cs1, ref_off_commit(slot_cs_elems, 0.0f);
        ref_ple_inject_seq(ref_b0, hk0, hv0, h_nk, h_nq, h_nc, h_cw, ref_bcs,
                           sl0, rps, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);
        ref_ple_inject_seq(ref_b1, hk1, hv1, h_nk, h_nq, h_nc, h_cw, ref_bcs,
                           sl1, rps, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);
        std::vector<float> ref_b_all = ref_b0;
        ref_b_all.insert(ref_b_all.end(), ref_b1.begin(), ref_b1.end());
        for (int t = 0; t < win; ++t) {
            int src = 2 + t;
            for (int c = 0; c < hc_hidden; ++c) {
                ref_off_commit[(size_t)t * hc_hidden + c] = (src < win)
                    ? h_stg2[(size_t)src * hc_hidden + c]
                    : ref_bcs[((size_t)win + (size_t)(win - 2 + (src - win))) * hc_hidden + c];
            }
        }
        law33::GuardedBuf<int32_t> g_bsl(2);
        g_bsl.upload(h_bslots);
        g_s1.upload(h_s1);
        g_cs1.upload(h_cs1);
        g_out_c1.poison_and_verify(12);
        ES_CHECK(es_ple_inject_verify_batch_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(),
                                                g_nq.cptr(), g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(),
                                                g_bsl.cptr(), bsz, rps, hidden_dim, hc_mult,
                                                conv_k, dilation, max_slots, eps, es_s(s1)));
        ES_CHECK(es_ple_commit_verify_offset_f32(g_out_c1.ptr(), g_stg2.cptr(), 2, win, hc_hidden, 2, es_s(s1)));
        CUDA_CHECK(cudaStreamSynchronize(s1));
        auto got_bs = g_s1.download();
        auto got_oc = g_out_c1.download();
        ErrStats eb = compute_err_f32(got_bs.data(), ref_b_all.data(), s_elems);
        ErrStats eo = compute_err_f32(got_oc.data(), ref_off_commit.data(), slot_cs_elems);
        bool bo_ok = (eb.max_abs < 2e-4f) && (eo.max_abs < 2e-4f) &&
                     all_finite_f32(got_bs) && all_finite_f32(got_oc) &&
                     g_s1.verify_canaries("ple_batch_s") && g_out_c1.verify_canaries("ple_off_c");
        report_case("ple_verify_batch_offset_oracle", bo_ok,
                    std::max(eb.max_abs, eo.max_abs), std::max(eb.rel_l2, eo.rel_l2), 0.0f, 0.0, 0.0, fails);
    }

    // 3. Tree verify + path commit: CPU oracle, unmodified conv_state, 2-stream isolation, and OOB path guard.
    std::vector<float> h_ts1(ts_elems), h_ts2(ts_elems), ref_ts1, ref_ts2, ref_tc1, ref_tc2;
    std::vector<half> h_tk1(ts_elems), h_tk2(ts_elems), h_tv1(tv_elems), h_tv2(tv_elems);
    fill_rand_f32(h_ts1, rng, -0.4f, 0.4f);
    fill_rand_f32(h_ts2, rng, -0.7f, 0.7f);
    fill_rand_f16(h_tk1, rng, -0.4f, 0.4f);
    fill_rand_f16(h_tk2, rng, -0.7f, 0.7f);
    fill_rand_f16(h_tv1, rng, -0.4f, 0.4f);
    fill_rand_f16(h_tv2, rng, -0.7f, 0.7f);
    std::vector<int32_t> h_parent = {-1, 0, 0, 1, 2, 4};
    std::vector<int32_t> h_path1 = {0, 1, 3}, h_path2 = {0, 2, 5};
    ref_ts1 = h_ts1;
    ref_ts2 = h_ts2;
    ref_ple_tree(ref_ts1, h_tk1, h_tv1, h_nk, h_nq, h_nc, h_cw, h_stg1, h_parent, h_path1,
                 tree_rows, hidden_dim, hc_mult, conv_k, dilation, tree_keep_n, eps, ref_tc1);
    ref_ple_tree(ref_ts2, h_tk2, h_tv2, h_nk, h_nq, h_nc, h_cw, h_stg2, h_parent, h_path2,
                 tree_rows, hidden_dim, hc_mult, conv_k, dilation, tree_keep_n, eps, ref_tc2);

    law33::GuardedBuf<float> g_ts1(ts_elems), g_ts2(ts_elems);
    law33::GuardedBuf<half> g_tk1(ts_elems), g_tk2(ts_elems), g_tv1(tv_elems), g_tv2(tv_elems);
    law33::GuardedBuf<int32_t> g_parent(h_parent.size()), g_path1(h_path1.size()), g_path2(h_path2.size());
    g_tk1.upload(h_tk1);
    g_tk2.upload(h_tk2);
    g_tv1.upload(h_tv1);
    g_tv2.upload(h_tv2);
    g_parent.upload(h_parent);
    g_path1.upload(h_path1);
    g_path2.upload(h_path2);

    g_ts1.upload(h_ts1);
    g_cs1.upload(h_cs1);
    g_out_c1.poison_and_verify(7);
    ES_CHECK(es_ple_inject_verify_tree_f32(g_ts1.ptr(), g_tk1.cptr(), g_tv1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                           g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), tree_rows,
                                           hidden_dim, hc_mult, conv_k, dilation, max_slots, eps,
                                           g_parent.cptr(), es_s(s1)));
    ES_CHECK(es_ple_commit_verify_path_f32(g_out_c1.ptr(), g_stg1.cptr(), g_path1.cptr(), tree_keep_n,
                                           win, hc_hidden, es_s(s1)));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    auto base_ts1 = g_ts1.download();
    auto base_tc1 = g_out_c1.download();
    auto ro_cs1 = g_cs1.download();

    g_ts2.upload(h_ts2);
    g_cs2.upload(h_cs2);
    g_out_c2.poison_and_verify(8);
    ES_CHECK(es_ple_inject_verify_tree_f32(g_ts2.ptr(), g_tk2.cptr(), g_tv2.cptr(), g_nk.cptr(), g_nq.cptr(),
                                           g_nc.cptr(), g_cw.cptr(), g_cs2.ptr(), g_slots.cptr(), tree_rows,
                                           hidden_dim, hc_mult, conv_k, dilation, max_slots, eps,
                                           g_parent.cptr(), es_s(s2)));
    ES_CHECK(es_ple_commit_verify_path_f32(g_out_c2.ptr(), g_stg2.cptr(), g_path2.cptr(), tree_keep_n,
                                           win, hc_hidden, es_s(s2)));
    CUDA_CHECK(cudaStreamSynchronize(s2));
    auto base_ts2 = g_ts2.download();
    auto base_tc2 = g_out_c2.download();
    auto ro_cs2 = g_cs2.download();

    ErrStats ets1 = compute_err_f32(base_ts1.data(), ref_ts1.data(), ts_elems);
    ErrStats etc1 = compute_err_f32(base_tc1.data(), ref_tc1.data(), slot_cs_elems);
    ErrStats ets2 = compute_err_f32(base_ts2.data(), ref_ts2.data(), ts_elems);
    ErrStats etc2 = compute_err_f32(base_tc2.data(), ref_tc2.data(), slot_cs_elems);
    float tree_err = std::max(std::max(ets1.max_abs, etc1.max_abs), std::max(ets2.max_abs, etc2.max_abs));
    float tree_diff = 0.0f;
    for (size_t i = 0; i < slot_cs_elems; ++i) {
        tree_diff = std::max(tree_diff, std::fabs(base_tc1[i] - base_tc2[i]));
    }
    bool tree_ok = (tree_err < 2e-4f) && (tree_diff > 1e-2f) &&
                   (std::memcmp(ro_cs1.data(), h_cs1.data(), cs_elems * sizeof(float)) == 0) &&
                   (std::memcmp(ro_cs2.data(), h_cs2.data(), cs_elems * sizeof(float)) == 0);
    for (int iter = 0; iter < 8 && tree_ok; ++iter) {
        g_ts1.upload(h_ts1);
        g_cs1.upload(h_cs1);
        g_out_c1.poison_and_verify(9);
        g_ts2.upload(h_ts2);
        g_cs2.upload(h_cs2);
        g_out_c2.poison_and_verify(10);
        ES_CHECK(es_ple_inject_verify_tree_f32(g_ts1.ptr(), g_tk1.cptr(), g_tv1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                               g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), tree_rows,
                                               hidden_dim, hc_mult, conv_k, dilation, max_slots, eps,
                                               g_parent.cptr(), es_s(s1)));
        ES_CHECK(es_ple_inject_verify_tree_f32(g_ts2.ptr(), g_tk2.cptr(), g_tv2.cptr(), g_nk.cptr(), g_nq.cptr(),
                                               g_nc.cptr(), g_cw.cptr(), g_cs2.ptr(), g_slots.cptr(), tree_rows,
                                               hidden_dim, hc_mult, conv_k, dilation, max_slots, eps,
                                               g_parent.cptr(), es_s(s2)));
        ES_CHECK(es_ple_commit_verify_path_f32(g_out_c1.ptr(), g_stg1.cptr(), g_path1.cptr(), tree_keep_n,
                                               win, hc_hidden, es_s(s1)));
        ES_CHECK(es_ple_commit_verify_path_f32(g_out_c2.ptr(), g_stg2.cptr(), g_path2.cptr(), tree_keep_n,
                                               win, hc_hidden, es_s(s2)));
        CUDA_CHECK(cudaStreamSynchronize(s1));
        CUDA_CHECK(cudaStreamSynchronize(s2));
        auto got_tc1 = g_out_c1.download();
        auto got_tc2 = g_out_c2.download();
        if (std::memcmp(got_tc1.data(), base_tc1.data(), slot_cs_elems * sizeof(float)) != 0 ||
            std::memcmp(got_tc2.data(), base_tc2.data(), slot_cs_elems * sizeof(float)) != 0) {
            tree_ok = false;
        }
    }
    // OOB accept_path entries must not read OOB or overwrite poisoned slots.
    std::vector<int32_t> h_oob_path = {-1, 99999, 0};
    law33::GuardedBuf<int32_t> g_oob_path(3);
    g_oob_path.upload(h_oob_path);
    g_out_c1.poison_and_verify(13);
    ES_CHECK(es_ple_commit_verify_path_f32(g_out_c1.ptr(), g_stg1.cptr(), g_oob_path.cptr(), 3, win, hc_hidden, es_s(s1)));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    auto oob_out = g_out_c1.download();
    bool oob_ok = std::isnan(oob_out[(size_t)(win - 3) * hc_hidden]) &&
                  std::isnan(oob_out[(size_t)(win - 2) * hc_hidden]) &&
                  std::isfinite(oob_out[(size_t)(win - 1) * hc_hidden]);
    tree_ok = tree_ok && oob_ok && g_out_c1.verify_canaries("ple_tc1") && g_out_c2.verify_canaries("ple_tc2");
    report_case("ple_verify_tree_two_stream_oracle_and_oob", tree_ok, tree_err, 0.0f, 0.0f, 0.0, 0.0, fails);

    // 4. In-flight s1 grow (no pre-sync) + concurrent pool.mu contention on s3 (grow) and s2 (inject+commit).
    std::vector<float> h_nan(slot_cs_elems, std::numeric_limits<float>::quiet_NaN());
    bool mt_grow_ok = true, mt_s1_ok = true, mt_s2_ok = true;
    int cur_dev = 0;
    CUDA_CHECK(cudaGetDevice(&cur_dev));
    cudaStream_t s3 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s3, cudaStreamNonBlocking));
    std::thread t_grow([&]() {
        if (cudaSetDevice(cur_dev) != cudaSuccess) {
            mt_grow_ok = false;
            return;
        }
        const int32_t gsizes[4] = {8, 16, 32, 64};
        for (int i = 0; i < 16 && mt_grow_ok; ++i) {
            if (es_ple_prealloc_verify(gsizes[i & 3], hc_hidden, es_s(s3)) != ES_OK) mt_grow_ok = false;
        }
    });
    std::thread t_s1([&]() {
        if (cudaSetDevice(cur_dev) != cudaSuccess) {
            mt_s1_ok = false;
            return;
        }
        const int32_t gsizes[4] = {8, 16, 32, 64};
        for (int i = 0; i < 16 && mt_s1_ok; ++i) {
            if (cudaMemcpyAsync(g_s1.ptr(), h_s1.data(), s_elems * sizeof(float), cudaMemcpyHostToDevice, s1) != cudaSuccess ||
                cudaMemcpyAsync(g_cs1.ptr(), h_cs1.data(), cs_elems * sizeof(float), cudaMemcpyHostToDevice, s1) != cudaSuccess ||
                cudaMemcpyAsync(g_out_c1.ptr(), h_nan.data(), slot_cs_elems * sizeof(float), cudaMemcpyHostToDevice, s1) != cudaSuccess ||
                es_ple_inject_verify_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                         g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), rows,
                                         hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s1)) != ES_OK ||
                es_ple_commit_verify_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, es_s(s1)) != ES_OK ||
                es_ple_prealloc_verify(gsizes[i & 3], hc_hidden, es_s(s1)) != ES_OK ||
                cudaStreamSynchronize(s1) != cudaSuccess) {
                mt_s1_ok = false;
                break;
            }
            auto gs = g_s1.download();
            auto gc = g_out_c1.download();
            if (std::memcmp(gs.data(), base_s1.data(), s_elems * sizeof(float)) != 0 ||
                std::memcmp(gc.data(), base_c1.data(), slot_cs_elems * sizeof(float)) != 0) {
                mt_s1_ok = false;
            }
        }
    });
    std::thread t_s2([&]() {
        if (cudaSetDevice(cur_dev) != cudaSuccess) {
            mt_s2_ok = false;
            return;
        }
        for (int i = 0; i < 16 && mt_s2_ok; ++i) {
            if (cudaMemcpyAsync(g_s2.ptr(), h_s2.data(), s_elems * sizeof(float), cudaMemcpyHostToDevice, s2) != cudaSuccess ||
                cudaMemcpyAsync(g_cs2.ptr(), h_cs2.data(), cs_elems * sizeof(float), cudaMemcpyHostToDevice, s2) != cudaSuccess ||
                cudaMemcpyAsync(g_out_c2.ptr(), h_nan.data(), slot_cs_elems * sizeof(float), cudaMemcpyHostToDevice, s2) != cudaSuccess ||
                es_ple_inject_verify_f32(g_s2.ptr(), g_k2.cptr(), g_v2.cptr(), g_nk.cptr(), g_nq.cptr(),
                                         g_nc.cptr(), g_cw.cptr(), g_cs2.ptr(), g_slots.cptr(), rows,
                                         hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s2)) != ES_OK ||
                es_ple_commit_verify_f32(g_out_c2.ptr(), g_stg2.cptr(), keep_n, win, hc_hidden, es_s(s2)) != ES_OK ||
                cudaStreamSynchronize(s2) != cudaSuccess) {
                mt_s2_ok = false;
                break;
            }
            auto gs = g_s2.download();
            auto gc = g_out_c2.download();
            if (std::memcmp(gs.data(), base_s2.data(), s_elems * sizeof(float)) != 0 ||
                std::memcmp(gc.data(), base_c2.data(), slot_cs_elems * sizeof(float)) != 0) {
                mt_s2_ok = false;
            }
        }
    });
    t_grow.join();
    t_s1.join();
    t_s2.join();
    es_cublas_release_stream(es_s(s3));
    CUDA_CHECK(cudaStreamDestroy(s3));
    bool mt_can = g_s1.verify_canaries("mt_s1") && g_out_c1.verify_canaries("mt_c1") &&
                  g_s2.verify_canaries("mt_s2") && g_out_c2.verify_canaries("mt_c2");
    report_case("ple_verify_multithread_grow_isolation", mt_grow_ok && mt_s1_ok && mt_s2_ok && mt_can,
                (mt_grow_ok && mt_s1_ok && mt_s2_ok && mt_can) ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    // 5. Named invalid-dim / overflow / cold-commit rejection guards.
    bool guard_ok = true;
    auto chk = [&](const char* name, bool cond) {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] guard=%s\n", name);
            guard_ok = false;
        }
    };
    auto bcall = [&](int32_t b, int32_t r, int32_t hd, int32_t hm, int32_t ck, int32_t dil, int32_t ms, float* cs) {
        return es_ple_inject_verify_batch_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                              g_nc.cptr(), g_cw.cptr(), cs, g_slots.cptr(), b, r, hd, hm,
                                              ck, dil, ms, eps, es_s(s_cold));
    };
    chk("prealloc_zero_rows", es_ple_prealloc_verify(0, hc_hidden, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("prealloc_neg_rows", es_ple_prealloc_verify(-4, hc_hidden, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("prealloc_zero_h", es_ple_prealloc_verify(4, 0, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("prealloc_neg_h", es_ple_prealloc_verify(4, -hc_hidden, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("batch_zero_bsz", bcall(0, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_neg_bsz", bcall(-1, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_neg_rows", bcall(1, -1, hidden_dim, hc_mult, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_zero_rows_noop", bcall(1, 0, hidden_dim, hc_mult, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_OK);
    chk("batch_zero_h", bcall(1, rows, 0, hc_mult, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_zero_hc", bcall(1, rows, hidden_dim, 0, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_zero_slots", bcall(1, rows, hidden_dim, hc_mult, conv_k, dilation, 0, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_size_t_ovf", bcall(65535, 65535, 65535, 65535, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_hch_i32_ovf", bcall(2, 2, 65536, 65536, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_grid_y_ovf", bcall(1, 65536, hidden_dim, hc_mult, 0, 0, max_slots, nullptr) == ES_ERR_INVALID_ARG);
    chk("batch_grid_z_ovf", bcall(65536, 1, hidden_dim, hc_mult, conv_k, dilation, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_win_i32_ovf", bcall(1, 2, hidden_dim, hc_mult, 65536, 65536, max_slots, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("batch_cstate_i64_ovf", bcall(1, 2, 32768, 32768, 1024, 1024, INT32_MAX, g_cs1.ptr()) == ES_ERR_INVALID_ARG);
    chk("commit_neg_keep", es_ple_commit_verify_offset_f32(g_out_c1.ptr(), g_stg1.cptr(), -1, win, hc_hidden, 0, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("commit_neg_off", es_ple_commit_verify_offset_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, -1, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("commit_kw_ovf", es_ple_commit_verify_offset_f32(g_out_c1.ptr(), g_stg1.cptr(), INT32_MAX, win, hc_hidden, 0, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("commit_ok_ovf", es_ple_commit_verify_offset_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, INT32_MAX, es_s(s_cold)) == ES_ERR_INVALID_ARG);
    chk("cold_commit_fail", es_ple_commit_verify_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, es_s(s_cold)) == ES_ERR_CUDA);
    chk("cold_commit_off_fail", es_ple_commit_verify_offset_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, 1, es_s(s_cold)) == ES_ERR_CUDA);
    chk("cold_commit_path_fail", es_ple_commit_verify_path_f32(g_out_c1.ptr(), g_stg1.cptr(), g_path1.cptr(), tree_keep_n, win, hc_hidden, es_s(s_cold)) == ES_ERR_CUDA);
    report_case("ple_verify_invalid_dim_and_overflow_reject", guard_ok,
                guard_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    // 6. EsRetiredBuf pinned_by_graph partition + capture-pin -> grow -> sibling release -> replay -> unpin.
    bool cap_ok = true;
    {
        std::mutex rmu;
        es_internal::EsRetiredBuf* ret[es_internal::kEsMaxDevices] = {};
        void *p_unpin = nullptr, *p_s1_tr = nullptr, *p_s2_un = nullptr;
        CUDA_CHECK(cudaMalloc(&p_unpin, 256));
        CUDA_CHECK(cudaMalloc(&p_s1_tr, 256));
        CUDA_CHECK(cudaMalloc(&p_s2_un, 256));
        ret[cur_dev] = new es_internal::EsRetiredBuf{p_s2_un, nullptr, true, s2, false};
        ret[cur_dev] = new es_internal::EsRetiredBuf{p_s1_tr, ret[cur_dev], true, s1, true};
        ret[cur_dev] = new es_internal::EsRetiredBuf{p_unpin, ret[cur_dev], false, s1, false};
        size_t f1 = es_internal::es_drain_retired_bufs_device_wide(ret, rmu, cur_dev, false);
        size_t f2 = es_internal::es_drain_retired_bufs_device_wide(ret, rmu, cur_dev, true, s1, true);
        bool keep_s2 = (ret[cur_dev] != nullptr && ret[cur_dev]->ptr == p_s2_un && !ret[cur_dev]->tracked_pin);
        size_t f3 = es_internal::es_drain_retired_bufs_device_wide(ret, rmu, cur_dev, true, s2, true);
        if (f1 != 1 || f2 != 1 || !keep_s2 || f3 != 1 || ret[cur_dev] != nullptr) cap_ok = false;
    }
    cudaGraph_t g_rej = nullptr, g_val = nullptr, g_grow = nullptr, g_tree = nullptr;
    cudaGraphExec_t exec_val = nullptr, exec_tree = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeRelaxed));
    if (es_ple_prealloc_verify(rows, hc_hidden, es_s(s_cap)) != ES_ERR_CUDA) cap_ok = false;
    if (es_ple_inject_verify_batch_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                       g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), 1, rows,
                                       hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s_cap)) != ES_ERR_CUDA) {
        cap_ok = false;
    }
    (void)cudaStreamEndCapture(s_cap, &g_rej);
    if (g_rej) CUDA_CHECK(cudaGraphDestroy(g_rej));
    (void)cudaGetLastError();

    if (es_stream_graph_pin_begin(es_s(s_cap)) != ES_OK) cap_ok = false;
    if (es_ple_prealloc_verify(tree_rows, hc_hidden, es_s(s_cap)) != ES_OK) cap_ok = false;
    g_s1.upload(h_s1);
    g_cs1.upload(h_cs1);
    g_out_c1.poison_and_verify(11);
    CUDA_CHECK(cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeRelaxed));
    if (es_ple_inject_verify_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(), g_nq.cptr(), g_nc.cptr(),
                                 g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), rows, hidden_dim, hc_mult,
                                 conv_k, dilation, max_slots, eps, es_s(s_cap)) != ES_OK ||
        es_ple_commit_verify_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, es_s(s_cap)) != ES_OK) {
        cap_ok = false;
    }
    CUDA_CHECK(cudaStreamEndCapture(s_cap, &g_val));
    if (!g_val) {
        cap_ok = false;
    } else {
        CUDA_CHECK(cudaGraphInstantiate(&exec_val, g_val, nullptr, nullptr, 0));
        // Grow s_cap outside capture (retires pinned node) and release sibling stream before replay.
        if (es_ple_prealloc_verify(tree_rows * 4, hc_hidden, es_s(s_cap)) != ES_OK) cap_ok = false;
        if (es_ple_prealloc_verify(rows, hc_hidden, es_s(s_sib)) != ES_OK) cap_ok = false;
        es_cublas_release_stream(es_s(s_sib));
        g_s1.upload(h_s1);
        g_cs1.upload(h_cs1);
        g_out_c1.poison_and_verify(14);
        CUDA_CHECK(cudaGraphLaunch(exec_val, s_cap));
        CUDA_CHECK(cudaStreamSynchronize(s_cap));
        auto cap_s1 = g_s1.download();
        auto cap_c1 = g_out_c1.download();
        if (std::memcmp(cap_s1.data(), base_s1.data(), s_elems * sizeof(float)) != 0 ||
            std::memcmp(cap_c1.data(), base_c1.data(), slot_cs_elems * sizeof(float)) != 0 ||
            !g_out_c1.verify_canaries("ple_cap_c1")) {
            cap_ok = false;
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec_val));
        CUDA_CHECK(cudaGraphDestroy(g_val));
    }
    // Capture + replay of tree inject + commit_verify_path_f32.
    g_ts1.upload(h_ts1);
    g_cs1.upload(h_cs1);
    g_out_c1.poison_and_verify(15);
    CUDA_CHECK(cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeRelaxed));
    if (es_ple_inject_verify_tree_f32(g_ts1.ptr(), g_tk1.cptr(), g_tv1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                      g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), tree_rows,
                                      hidden_dim, hc_mult, conv_k, dilation, max_slots, eps,
                                      g_parent.cptr(), es_s(s_cap)) != ES_OK ||
        es_ple_commit_verify_path_f32(g_out_c1.ptr(), g_stg1.cptr(), g_path1.cptr(), tree_keep_n,
                                      win, hc_hidden, es_s(s_cap)) != ES_OK) {
        cap_ok = false;
    }
    CUDA_CHECK(cudaStreamEndCapture(s_cap, &g_tree));
    if (!g_tree) {
        cap_ok = false;
    } else {
        CUDA_CHECK(cudaGraphInstantiate(&exec_tree, g_tree, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec_tree, s_cap));
        CUDA_CHECK(cudaStreamSynchronize(s_cap));
        auto cap_tc1 = g_out_c1.download();
        if (std::memcmp(cap_tc1.data(), base_tc1.data(), slot_cs_elems * sizeof(float)) != 0 ||
            !g_out_c1.verify_canaries("ple_cap_tc1")) {
            cap_ok = false;
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec_tree));
        CUDA_CHECK(cudaGraphDestroy(g_tree));
    }
    CUDA_CHECK(cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeRelaxed));
    if (es_ple_prealloc_verify(tree_rows * 8, hc_hidden, es_s(s_cap)) != ES_ERR_CUDA) cap_ok = false;
    (void)cudaStreamEndCapture(s_cap, &g_grow);
    if (g_grow) CUDA_CHECK(cudaGraphDestroy(g_grow));
    (void)cudaGetLastError();
    if (es_stream_graph_pin_end(es_s(s_cap)) != ES_OK) cap_ok = false;
    report_case("ple_verify_retired_pin_and_capture_guards", cap_ok, cap_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    // 7. Law 33 roofline measurement on preallocated non-blocking stream s1.
    g_s1.upload(h_s1);
    g_cs1.upload(h_cs1);
    g_out_c1.poison_and_verify(16);
    const size_t inject_f32_elems = 3u * s_elems + 2u * slot_cs_elems;
    const size_t inject_f16_elems = s_elems + v_elems + h_nk.size() + h_nq.size() + h_nc.size() + h_cw.size();
    const size_t commit_f32_elems =
        (size_t)(win - keep_n) * hc_hidden + (size_t)keep_n * hc_hidden + slot_cs_elems;
    const double bytes_moved = static_cast<double>(
        (inject_f32_elems + commit_f32_elems) * sizeof(float) +
        inject_f16_elems * sizeof(half) +
        sizeof(int32_t));
    auto rm = law33::measure_roofline(3, 20, bytes_moved, [&]() {
        ES_CHECK(es_ple_inject_verify_f32(g_s1.ptr(), g_k1.cptr(), g_v1.cptr(), g_nk.cptr(), g_nq.cptr(),
                                          g_nc.cptr(), g_cw.cptr(), g_cs1.ptr(), g_slots.cptr(), rows,
                                          hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, es_s(s1)));
        ES_CHECK(es_ple_commit_verify_f32(g_out_c1.ptr(), g_stg1.cptr(), keep_n, win, hc_hidden, es_s(s1)));
    }, s1);
    CUDA_CHECK(cudaStreamSynchronize(s1));
    auto roof_s1 = g_s1.download();
    auto roof_c1 = g_out_c1.download();
    bool roof_ok = all_finite_f32(roof_s1) && all_finite_f32(roof_c1) &&
                   g_s1.verify_canaries("ple_roof_s1") && g_out_c1.verify_canaries("ple_roof_c1");
    law33::report_roofline("ple_verify_stream_iso_roofline", roof_ok,
                           roof_ok ? 0.0 : 1.0, 0.0, rm,
                           "PLE verify single-slot inject+commit 4x128x4 win=6 keep=2 compulsory HBM bytes",
                           fails);

    for (cudaStream_t st : {s1, s2, s_cap, s_cold, s_sib}) {
        es_cublas_release_stream(es_s(st));
        CUDA_CHECK(cudaStreamDestroy(st));
    }
}

}  // namespace

int main() {
    std::printf("=== test_ple_verify_stream_iso ===\n");
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "FAIL: no CUDA device available\n");
        return 1;
    }
    int fails = 0;
    run_ple_verify_stream_isolation_and_guards(fails);
    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
