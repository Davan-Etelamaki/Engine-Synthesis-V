// Scope: GDN DeltaLog step, rollback, tree-WY, multi-lane replay, and flush verification suite.
// Targets: es_gdn_deltalog_{step,flush_all}_{f16state,f32}.
// Invariants: max_abs/rel_l2 vs sequential ref, rollback exactness, NaN poison+canary, sabotage, and roofline.
#include "es_kernels/gdn.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

inline float silu_host(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_host(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }


void ref_gdn_step_seq(
    const std::vector<half>& qkv,
    const std::vector<half>& conv_w,
    const std::vector<half>& conv_b,
    std::vector<half>& conv_state,
    std::vector<float>& ssm_state,
    const std::vector<half>& a_proj,
    const std::vector<half>& b_proj,
    const std::vector<float>& A_log,
    const std::vector<float>& dt_bias,
    int32_t seqlen, int32_t k_heads, int32_t k_dim, int32_t v_heads, int32_t v_dim,
    int32_t gf,
    std::vector<float>& out_ref)
{
    constexpr int K = 4;
    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const float q_scale = 1.0f / std::sqrt((float)k_dim);
    out_ref.assign((size_t)seqlen * v_heads * v_dim, 0.0f);

    for (int t = 0; t < seqlen; ++t) {
        const half* row = qkv.data() + (size_t)t * width;
        std::vector<float> conv_act((size_t)width, 0.0f);
        for (int c = 0; c < width; ++c) {
            float win[K];
            for (int p = 0; p < K - 1; ++p) win[p] = f16_to_f32(conv_state[(size_t)c * K + p + 1]);
            win[K - 1] = f16_to_f32(row[c]);
            for (int p = 0; p < K; ++p) conv_state[(size_t)c * K + p] = f32_to_f16(win[p]);
            float acc = f16_to_f32(conv_b[c]);
            for (int p = 0; p < K; ++p) acc += win[p] * f16_to_f32(conv_w[(size_t)c * K + p]);
            conv_act[c] = silu_host(acc);
        }

        for (int h = 0; h < v_heads; ++h) {
            int kg = h / gf;
            float qn = 0.0f, kn = 0.0f;
            std::vector<float> qv((size_t)k_dim), kv((size_t)k_dim);
            for (int i = 0; i < k_dim; ++i) {
                qv[i] = conv_act[(size_t)kg * k_dim + i];
                kv[i] = conv_act[(size_t)(k_heads + kg) * k_dim + i];
                qn += qv[i] * qv[i];
                kn += kv[i] * kv[i];
            }
            float q_inv = (1.0f / std::sqrt(qn + 1e-6f)) * q_scale;
            float k_inv = 1.0f / std::sqrt(kn + 1e-6f);
            for (int i = 0; i < k_dim; ++i) { qv[i] *= q_inv; kv[i] *= k_inv; }

            float a_in = f16_to_f32(a_proj[(size_t)t * v_heads + h]);
            float b_in = f16_to_f32(b_proj[(size_t)t * v_heads + h]);
            float g = -std::exp(A_log[h]) * softplus_host(a_in + dt_bias[h]);
            float decay = std::exp(g);
            float beta = sigmoid_host(b_in);

            float* S = ssm_state.data() + (size_t)h * k_dim * v_dim;
            for (int j = 0; j < v_dim; ++j) {
                float vv = conv_act[(size_t)(2 * k_heads * k_dim) + (size_t)h * v_dim + j];
                float v_pred = 0.0f;
                for (int i = 0; i < k_dim; ++i) {
                    S[(size_t)i * v_dim + j] *= decay;
                    v_pred += S[(size_t)i * v_dim + j] * kv[i];
                }
                float delta = beta * (vv - v_pred);
                float o_val = 0.0f;
                for (int i = 0; i < k_dim; ++i) {
                    float s_new = S[(size_t)i * v_dim + j] + kv[i] * delta;
                    S[(size_t)i * v_dim + j] = s_new;
                    o_val += s_new * qv[i];
                }
                out_ref[((size_t)t * v_heads + h) * v_dim + j] = o_val;
            }
        }
    }
}


template <bool IS_F16>
void run_deltalog_decode16_test(int32_t vh, int32_t kh, int32_t d, int32_t num_layers, int& fails) {
    Xorshift32 rng(0xD116u + (uint32_t)vh * 17u + (IS_F16 ? 1u : 0u));
    const int32_t bsz = 1;
    const int32_t steps = 16;
    const int32_t window_w = 16;
    const int32_t max_slots = 1;
    const int32_t gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;
    const size_t ssm_elem_bytes = IS_F16 ? sizeof(half) : sizeof(float);

    std::vector<half> h_qkv((size_t)steps * width);
    std::vector<half> h_cw((size_t)width * 4);
    std::vector<half> h_cb((size_t)width);
    std::vector<half> h_conv0((size_t)num_layers * (size_t)conv_elems);
    std::vector<float> h_ssm0_f32((size_t)num_layers * (size_t)ssm_elems);
    std::vector<half> h_ssm0_f16((size_t)num_layers * (size_t)ssm_elems);
    std::vector<half> h_a((size_t)steps * vh);
    std::vector<half> h_b((size_t)steps * vh);
    std::vector<float> h_Alog((size_t)vh);
    std::vector<float> h_dt((size_t)vh);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0_f32, rng, -0.1f, 0.1f);
    for (size_t i = 0; i < h_ssm0_f32.size(); ++i) {
        h_ssm0_f16[i] = f32_to_f16(h_ssm0_f32[i]);
        if (IS_F16) h_ssm0_f32[i] = f16_to_f32(h_ssm0_f16[i]);
    }
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    // Host reference per layer
    std::vector<std::vector<half>> ref_conv(num_layers);
    std::vector<std::vector<float>> ref_ssm(num_layers);
    std::vector<std::vector<float>> ref_out(num_layers);
    for (int L = 0; L < num_layers; ++L) {
        ref_conv[L].resize((size_t)conv_elems);
        for (int64_t i = 0; i < conv_elems; ++i) {
            ref_conv[L][(size_t)i] = h_conv0[(size_t)L * (size_t)conv_elems + (size_t)i];
        }
        ref_ssm[L].resize((size_t)ssm_elems);
        for (int64_t i = 0; i < ssm_elems; ++i) {
            ref_ssm[L][(size_t)i] = h_ssm0_f32[(size_t)L * (size_t)ssm_elems + (size_t)i];
        }
        ref_gdn_step_seq(h_qkv, h_cw, h_cb, ref_conv[L], ref_ssm[L],
                         h_a, h_b, h_Alog, h_dt, steps, kh, d, vh, d, gf, ref_out[L]);
    }

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_bconv = nullptr, *d_cring = nullptr, *d_dl_k = nullptr, *d_out = nullptr;
    void* d_bssm = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_dl_d = nullptr, *d_dl_g = nullptr;
    int32_t *d_log_len = nullptr, *d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bconv, h_conv0.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cring, (size_t)num_layers * window_w * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, (size_t)num_layers * ssm_elems * ssm_elem_bytes));
    CUDA_CHECK(cudaMalloc(&d_dl_k, (size_t)num_layers * window_w * kh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dl_d, (size_t)num_layers * window_w * vh * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dl_g, (size_t)num_layers * window_w * vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_layers * steps * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_log_len, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), h_conv0.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bssm, IS_F16 ? (const void*)h_ssm0_f16.data() : (const void*)h_ssm0_f32.data(),
                          (size_t)num_layers * ssm_elems * ssm_elem_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int s = 0; s < steps; ++s) {
        int32_t r_cur = s;
        CUDA_CHECK(cudaMemcpy(d_log_len, &r_cur, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int L = 0; L < num_layers; ++L) {
            half* out_ptr = d_out + ((size_t)L * steps + s) * vh * d;
            if constexpr (IS_F16) {
                ES_CHECK(es_gdn_deltalog_step_f16state(
                    d_qkv + (size_t)s * width, d_a + (size_t)s * vh, d_b + (size_t)s * vh,
                    d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                    d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                    out_ptr, bsz, 1, kh, vh, d, d, max_slots, window_w, L, nullptr));
            } else {
                ES_CHECK(es_gdn_deltalog_step_f32(
                    d_qkv + (size_t)s * width, d_a + (size_t)s * vh, d_b + (size_t)s * vh,
                    d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                    d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                    out_ptr, bsz, 1, kh, vh, d, d, max_slots, window_w, L, nullptr));
            }
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify base_ssm_state was NOT touched before flush (bit-for-bit read-only).
    std::vector<uint8_t> pre_flush_ssm((size_t)num_layers * ssm_elems * ssm_elem_bytes);
    CUDA_CHECK(cudaMemcpy(pre_flush_ssm.data(), d_bssm, pre_flush_ssm.size(), cudaMemcpyDeviceToHost));
    const void* init_ptr = IS_F16 ? (const void*)h_ssm0_f16.data() : (const void*)h_ssm0_f32.data();
    bool base_untouched = (std::memcmp(pre_flush_ssm.data(), init_ptr, pre_flush_ssm.size()) == 0);

    // Flush all layers in a single launch.
    int32_t r_full = steps;
    CUDA_CHECK(cudaMemcpy(d_log_len, &r_full, sizeof(int32_t), cudaMemcpyHostToDevice));
    if constexpr (IS_F16) {
        ES_CHECK(es_gdn_deltalog_flush_all_f16state(
            d_bconv, d_bssm, d_cring, d_dl_k, d_dl_d, d_dl_g,
            d_log_len, 0, max_slots, num_layers, kh, vh, d, d, window_w, nullptr));
    } else {
        ES_CHECK(es_gdn_deltalog_flush_all_f32(
            d_bconv, d_bssm, d_cring, d_dl_k, d_dl_d, d_dl_g,
            d_log_len, 0, max_slots, num_layers, kh, vh, d, d, window_w, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t r_after = -1;
    CUDA_CHECK(cudaMemcpy(&r_after, d_log_len, sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<half> got_out((size_t)num_layers * steps * vh * d);
    std::vector<half> got_conv(h_conv0.size());
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_conv.data(), d_bconv, got_conv.size() * sizeof(half), cudaMemcpyDeviceToHost));

    float mx_all = 0.0f, rl2_all = 0.0f;
    for (int L = 0; L < num_layers; ++L) {
        ErrStats eo = compute_err_f16(got_out.data() + (size_t)L * steps * vh * d,
                                      ref_out[L].data(), ref_out[L].size());
        std::vector<float> ref_cf((size_t)conv_elems);
        for (int64_t i = 0; i < conv_elems; ++i) ref_cf[i] = f16_to_f32(ref_conv[L][i]);
        ErrStats ec = compute_err_f16(got_conv.data() + (size_t)L * conv_elems,
                                      ref_cf.data(), (size_t)conv_elems);
        mx_all = std::max(mx_all, std::max(eo.max_abs, ec.max_abs));
        rl2_all = std::max(rl2_all, eo.rel_l2);
    }

    if constexpr (IS_F16) {
        std::vector<half> got_ssm((size_t)num_layers * ssm_elems);
        CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_bssm, got_ssm.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (int L = 0; L < num_layers; ++L) {
            ErrStats es = compute_err_f16(got_ssm.data() + (size_t)L * ssm_elems,
                                          ref_ssm[L].data(), (size_t)ssm_elems);
            mx_all = std::max(mx_all, es.max_abs);
            rl2_all = std::max(rl2_all, es.rel_l2);
        }
    } else {
        std::vector<float> got_ssm((size_t)num_layers * ssm_elems);
        CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_bssm, got_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int L = 0; L < num_layers; ++L) {
            ErrStats es = compute_err_f32(got_ssm.data() + (size_t)L * ssm_elems,
                                          ref_ssm[L].data(), (size_t)ssm_elems);
            mx_all = std::max(mx_all, es.max_abs);
            rl2_all = std::max(rl2_all, es.rel_l2);
        }
    }

    bool pass = base_untouched && (r_after == 0) && (rl2_all < 1.0e-2f) && (mx_all < 2.0e-2f);
    char label[64];
    std::snprintf(label, sizeof(label), "deltalog_dec16_%s_vh%d_kh%d_L%d",
                  IS_F16 ? "f16" : "f32", vh, kh, num_layers);
    report_case(label, pass, mx_all, rl2_all, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a));    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_cring));
    CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_dl_k));
    CUDA_CHECK(cudaFree(d_dl_d));
    CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_log_len));
    CUDA_CHECK(cudaFree(d_slots));
}

template <bool IS_F16>
void run_deltalog_rollback_test(int32_t vh, int32_t kh, int32_t d, int& fails) {
    Xorshift32 rng(0xD1B4u + (IS_F16 ? 1u : 0u));
    const int32_t bsz = 1;
    const int32_t verify_len = 4;
    const int32_t post_steps = 4;
    const int32_t window_w = 16;
    const int32_t max_slots = 1;
    const int32_t gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;
    const size_t ssm_elem_bytes = IS_F16 ? sizeof(half) : sizeof(float);

    std::vector<half> h_qkv_v((size_t)verify_len * width);
    std::vector<half> h_qkv_p((size_t)post_steps * width);
    std::vector<half> h_cw((size_t)width * 4);
    std::vector<half> h_cb((size_t)width);
    std::vector<half> h_conv0((size_t)conv_elems);
    std::vector<float> h_ssm0_f32((size_t)ssm_elems);
    std::vector<half> h_ssm0_f16((size_t)ssm_elems);
    std::vector<half> h_a_v((size_t)verify_len * vh), h_b_v((size_t)verify_len * vh);
    std::vector<half> h_a_p((size_t)post_steps * vh), h_b_p((size_t)post_steps * vh);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f16(h_qkv_v, rng, -0.4f, 0.4f);
    fill_rand_f16(h_qkv_p, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0_f32, rng, -0.1f, 0.1f);
    for (size_t i = 0; i < h_ssm0_f32.size(); ++i) {
        h_ssm0_f16[i] = f32_to_f16(h_ssm0_f32[i]);
        if (IS_F16) h_ssm0_f32[i] = f16_to_f32(h_ssm0_f16[i]);
    }
    fill_rand_f16(h_a_v, rng, -0.5f, 0.5f); fill_rand_f16(h_b_v, rng, -0.5f, 0.5f);
    fill_rand_f16(h_a_p, rng, -0.5f, 0.5f); fill_rand_f16(h_b_p, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    half *d_qkv_v = nullptr, *d_qkv_p = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_a_v = nullptr, *d_b_v = nullptr, *d_a_p = nullptr, *d_b_p = nullptr;
    half *d_bconv = nullptr, *d_cring = nullptr, *d_dl_k = nullptr, *d_out_v = nullptr, *d_out_p = nullptr;
    void* d_bssm = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_dl_d = nullptr, *d_dl_g = nullptr;
    int32_t *d_log_len = nullptr, *d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv_v, h_qkv_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qkv_p, h_qkv_p.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_v, h_a_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_v, h_b_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_p, h_a_p.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_p, h_b_p.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cring, (size_t)window_w * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, (size_t)ssm_elems * ssm_elem_bytes));
    CUDA_CHECK(cudaMalloc(&d_dl_k, (size_t)window_w * kh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dl_d, (size_t)window_w * vh * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dl_g, (size_t)window_w * vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_v, (size_t)verify_len * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_p, (size_t)post_steps * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_log_len, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv_v, h_qkv_v.data(), h_qkv_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv_p, h_qkv_p.data(), h_qkv_p.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_v, h_a_v.data(), h_a_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_v, h_b_v.data(), h_b_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_p, h_a_p.data(), h_a_p.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_p, h_b_p.data(), h_b_p.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    float mx_all = 0.0f, rl2_all = 0.0f;
    bool all_ok = true;

    for (int keep_n = 1; keep_n <= 3; ++keep_n) {
        CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bssm, IS_F16 ? (const void*)h_ssm0_f16.data() : (const void*)h_ssm0_f32.data(),
                              (size_t)ssm_elems * ssm_elem_bytes, cudaMemcpyHostToDevice));

        int32_t r0 = 0;
        CUDA_CHECK(cudaMemcpy(d_log_len, &r0, sizeof(int32_t), cudaMemcpyHostToDevice));

        // 4-row speculative verify
        if constexpr (IS_F16) {
            ES_CHECK(es_gdn_deltalog_step_f16state(
                d_qkv_v, d_a_v, d_b_v, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                d_out_v, bsz, verify_len, kh, vh, d, d, max_slots, window_w, 0, nullptr));
        } else {
            ES_CHECK(es_gdn_deltalog_step_f32(
                d_qkv_v, d_a_v, d_b_v, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                d_out_v, bsz, verify_len, kh, vh, d, d, max_slots, window_w, 0, nullptr));
        }

        // O(1) rollback: simply set d_log_len[0] = keep_n and run 4 more decode steps!
        for (int p = 0; p < post_steps; ++p) {
            int32_t r_cur = keep_n + p;
            CUDA_CHECK(cudaMemcpy(d_log_len, &r_cur, sizeof(int32_t), cudaMemcpyHostToDevice));
            if constexpr (IS_F16) {
                ES_CHECK(es_gdn_deltalog_step_f16state(
                    d_qkv_p + (size_t)p * width, d_a_p + (size_t)p * vh, d_b_p + (size_t)p * vh,
                    d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                    d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                    d_out_p + (size_t)p * vh * d, bsz, 1, kh, vh, d, d, max_slots, window_w, 0, nullptr));
            } else {
                ES_CHECK(es_gdn_deltalog_step_f32(
                    d_qkv_p + (size_t)p * width, d_a_p + (size_t)p * vh, d_b_p + (size_t)p * vh,
                    d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                    d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                    d_out_p + (size_t)p * vh * d, bsz, 1, kh, vh, d, d, max_slots, window_w, 0, nullptr));
            }
        }

        int32_t r_flush = keep_n + post_steps;
        CUDA_CHECK(cudaMemcpy(d_log_len, &r_flush, sizeof(int32_t), cudaMemcpyHostToDevice));
        if constexpr (IS_F16) {
            ES_CHECK(es_gdn_deltalog_flush_all_f16state(
                d_bconv, d_bssm, d_cring, d_dl_k, d_dl_d, d_dl_g,
                d_log_len, 0, max_slots, 1, kh, vh, d, d, window_w, nullptr));
        } else {
            ES_CHECK(es_gdn_deltalog_flush_all_f32(
                d_bconv, d_bssm, d_cring, d_dl_k, d_dl_d, d_dl_g,
                d_log_len, 0, max_slots, 1, kh, vh, d, d, window_w, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Host reference on [verify[0..keep_n-1], post[0..3]]
        int32_t total_len = keep_n + post_steps;
        std::vector<half> ref_qkv((size_t)total_len * width);
        std::vector<half> ref_a((size_t)total_len * vh), ref_b((size_t)total_len * vh);
        std::copy(h_qkv_v.begin(), h_qkv_v.begin() + (size_t)keep_n * width, ref_qkv.begin());
        std::copy(h_qkv_p.begin(), h_qkv_p.end(), ref_qkv.begin() + (size_t)keep_n * width);
        std::copy(h_a_v.begin(), h_a_v.begin() + (size_t)keep_n * vh, ref_a.begin());
        std::copy(h_a_p.begin(), h_a_p.end(), ref_a.begin() + (size_t)keep_n * vh);
        std::copy(h_b_v.begin(), h_b_v.begin() + (size_t)keep_n * vh, ref_b.begin());
        std::copy(h_b_p.begin(), h_b_p.end(), ref_b.begin() + (size_t)keep_n * vh);

        std::vector<half> ref_conv = h_conv0;
        std::vector<float> ref_ssm = h_ssm0_f32;
        std::vector<float> ref_out;
        ref_gdn_step_seq(ref_qkv, h_cw, h_cb, ref_conv, ref_ssm,
                         ref_a, ref_b, h_Alog, h_dt, total_len, kh, d, vh, d, gf, ref_out);

        std::vector<half> got_out_v((size_t)keep_n * vh * d);
        std::vector<half> got_out_p((size_t)post_steps * vh * d);
        std::vector<half> got_conv((size_t)conv_elems);
        CUDA_CHECK(cudaMemcpy(got_out_v.data(), d_out_v, got_out_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_out_p.data(), d_out_p, got_out_p.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_conv.data(), d_bconv, got_conv.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats ev = compute_err_f16(got_out_v.data(), ref_out.data(), got_out_v.size());
        ErrStats ep = compute_err_f16(got_out_p.data(), ref_out.data() + (size_t)keep_n * vh * d, got_out_p.size());
        std::vector<float> ref_cf((size_t)conv_elems);
        for (int64_t i = 0; i < conv_elems; ++i) ref_cf[i] = f16_to_f32(ref_conv[i]);
        ErrStats ec = compute_err_f16(got_conv.data(), ref_cf.data(), (size_t)conv_elems);

        ErrStats es;
        if constexpr (IS_F16) {
            std::vector<half> got_ssm((size_t)ssm_elems);
            CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_bssm, got_ssm.size() * sizeof(half), cudaMemcpyDeviceToHost));
            es = compute_err_f16(got_ssm.data(), ref_ssm.data(), (size_t)ssm_elems);
        } else {
            std::vector<float> got_ssm((size_t)ssm_elems);
            CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_bssm, got_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost));
            es = compute_err_f32(got_ssm.data(), ref_ssm.data(), (size_t)ssm_elems);
        }

        float mx = std::max(std::max(ev.max_abs, ep.max_abs), std::max(ec.max_abs, es.max_abs));
        float rl2 = std::max(std::max(ev.rel_l2, ep.rel_l2), es.rel_l2);
        mx_all = std::max(mx_all, mx);
        rl2_all = std::max(rl2_all, rl2);
        if (!(rl2 < 1.0e-2f && mx < 2.0e-2f && ec.max_abs < 1e-3f)) all_ok = false;
    }

    char label[64];
    std::snprintf(label, sizeof(label), "deltalog_rollback_k123_%s_vh%d",
                  IS_F16 ? "f16" : "f32", vh);
    report_case(label, all_ok, mx_all, rl2_all, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv_v)); CUDA_CHECK(cudaFree(d_qkv_p));
    CUDA_CHECK(cudaFree(d_cw));    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a_v));   CUDA_CHECK(cudaFree(d_b_v));
    CUDA_CHECK(cudaFree(d_a_p));   CUDA_CHECK(cudaFree(d_b_p));
    CUDA_CHECK(cudaFree(d_Alog));  CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_cring));
    CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_dl_k));
    CUDA_CHECK(cudaFree(d_dl_d));
    CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out_v)); CUDA_CHECK(cudaFree(d_out_p));
    CUDA_CHECK(cudaFree(d_log_len)); CUDA_CHECK(cudaFree(d_slots));
}

template <bool IS_F16>
void run_deltalog_treewy_test(int32_t vh, int32_t kh, int32_t d, int& fails) {
    Xorshift32 rng(0x7EEEu + (IS_F16 ? 1u : 0u));
    const int32_t bsz = 1;
    const int32_t prefix_len = 2;
    const int32_t tree_nodes = 6;
    // 6-node tree with 2 branches from root:
    //   Branch A: 0 -> 1 -> 2
    //   Branch B: 0 -> 3 -> 4 -> 5
    const int32_t h_parent[tree_nodes] = {-1, 0, 1, 0, 3, 4};
    const int32_t branch_a[3] = {0, 1, 2};
    const int32_t branch_b[4] = {0, 3, 4, 5};
    const int32_t window_w = 16;
    const int32_t max_slots = 1;
    const int32_t gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;
    const size_t ssm_elem_bytes = IS_F16 ? sizeof(half) : sizeof(float);

    std::vector<half> h_qkv_pre((size_t)prefix_len * width);
    std::vector<half> h_a_pre((size_t)prefix_len * vh), h_b_pre((size_t)prefix_len * vh);
    std::vector<half> h_qkv_tree((size_t)tree_nodes * width);
    std::vector<half> h_a_tree((size_t)tree_nodes * vh), h_b_tree((size_t)tree_nodes * vh);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_conv0((size_t)conv_elems);
    std::vector<float> h_ssm0_f32((size_t)ssm_elems);
    std::vector<half> h_ssm0_f16((size_t)ssm_elems);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);

    fill_rand_f16(h_qkv_pre, rng, -0.4f, 0.4f);
    fill_rand_f16(h_a_pre, rng, -0.5f, 0.5f); fill_rand_f16(h_b_pre, rng, -0.5f, 0.5f);
    fill_rand_f16(h_qkv_tree, rng, -0.4f, 0.4f);
    fill_rand_f16(h_a_tree, rng, -0.5f, 0.5f); fill_rand_f16(h_b_tree, rng, -0.5f, 0.5f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f); fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0_f32, rng, -0.1f, 0.1f);
    for (size_t i = 0; i < h_ssm0_f32.size(); ++i) {
        h_ssm0_f16[i] = f32_to_f16(h_ssm0_f32[i]);
        if (IS_F16) h_ssm0_f32[i] = f16_to_f32(h_ssm0_f16[i]);
    }
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    // Reference after prefix_len
    std::vector<half> conv_after_pre = h_conv0;
    std::vector<float> ssm_after_pre = h_ssm0_f32;
    std::vector<float> out_pre_ref;
    ref_gdn_step_seq(h_qkv_pre, h_cw, h_cb, conv_after_pre, ssm_after_pre,
                     h_a_pre, h_b_pre, h_Alog, h_dt, prefix_len, kh, d, vh, d, gf, out_pre_ref);

    auto run_branch_ref = [&](const int32_t* nodes, int len) {
        std::vector<half> b_qkv((size_t)len * width), b_a((size_t)len * vh), b_b((size_t)len * vh);
        for (int i = 0; i < len; ++i) {
            int n = nodes[i];
            std::copy(h_qkv_tree.begin() + (size_t)n * width,
                      h_qkv_tree.begin() + (size_t)(n + 1) * width,
                      b_qkv.begin() + (size_t)i * width);
            std::copy(h_a_tree.begin() + (size_t)n * vh,
                      h_a_tree.begin() + (size_t)(n + 1) * vh,
                      b_a.begin() + (size_t)i * vh);
            std::copy(h_b_tree.begin() + (size_t)n * vh,
                      h_b_tree.begin() + (size_t)(n + 1) * vh,
                      b_b.begin() + (size_t)i * vh);
        }
        std::vector<half> rc = conv_after_pre;
        std::vector<float> rs = ssm_after_pre;
        std::vector<float> ro;
        ref_gdn_step_seq(b_qkv, h_cw, h_cb, rc, rs, b_a, b_b, h_Alog, h_dt,
                         len, kh, d, vh, d, gf, ro);
        return ro;
    };
    std::vector<float> ref_a_out = run_branch_ref(branch_a, 3);
    std::vector<float> ref_b_out = run_branch_ref(branch_b, 4);

    half *d_qkv_pre = nullptr, *d_a_pre = nullptr, *d_b_pre = nullptr;
    half *d_qkv_tree = nullptr, *d_a_tree = nullptr, *d_b_tree = nullptr;
    half *d_cw = nullptr, *d_cb = nullptr, *d_bconv = nullptr, *d_cring = nullptr;
    half *d_dl_k = nullptr, *d_out_pre = nullptr, *d_out_tree = nullptr;
    void* d_bssm = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_dl_d = nullptr, *d_dl_g = nullptr;
    int32_t *d_log_len = nullptr, *d_slots = nullptr, *d_parent = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv_pre, h_qkv_pre.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_pre, h_a_pre.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_pre, h_b_pre.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qkv_tree, h_qkv_tree.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_tree, h_a_tree.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_tree, h_b_tree.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cring, (size_t)window_w * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, (size_t)ssm_elems * ssm_elem_bytes));
    CUDA_CHECK(cudaMalloc(&d_dl_k, (size_t)window_w * kh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dl_d, (size_t)window_w * vh * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dl_g, (size_t)window_w * vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_pre, (size_t)prefix_len * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_tree, (size_t)tree_nodes * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_log_len, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_parent, sizeof(h_parent)));

    int32_t h_slot0 = 0, r0 = 0, r_pre = prefix_len;
    CUDA_CHECK(cudaMemcpy(d_qkv_pre, h_qkv_pre.data(), h_qkv_pre.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_pre, h_a_pre.data(), h_a_pre.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_pre, h_b_pre.data(), h_b_pre.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv_tree, h_qkv_tree.data(), h_qkv_tree.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_tree, h_a_tree.data(), h_a_tree.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_tree, h_b_tree.data(), h_b_tree.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bssm, IS_F16 ? (const void*)h_ssm0_f16.data() : (const void*)h_ssm0_f32.data(),
                          (size_t)ssm_elems * ssm_elem_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_parent, h_parent, sizeof(h_parent), cudaMemcpyHostToDevice));

    // Step 1: log 2 linear prefix tokens (r=0 -> r=2)
    CUDA_CHECK(cudaMemcpy(d_log_len, &r0, sizeof(int32_t), cudaMemcpyHostToDevice));
    if constexpr (IS_F16) {
        ES_CHECK(es_gdn_deltalog_step_f16state(
            d_qkv_pre, d_a_pre, d_b_pre, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
            d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
            d_out_pre, bsz, prefix_len, kh, vh, d, d, max_slots, window_w, 0, nullptr));
    } else {
        ES_CHECK(es_gdn_deltalog_step_f32(
            d_qkv_pre, d_a_pre, d_b_pre, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
            d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
            d_out_pre, bsz, prefix_len, kh, vh, d, d, max_slots, window_w, 0, nullptr));
    }

    // Step 2: run 6-node TreeWY on top of r=2 prefix
    CUDA_CHECK(cudaMemcpy(d_log_len, &r_pre, sizeof(int32_t), cudaMemcpyHostToDevice));
    if constexpr (IS_F16) {
        ES_CHECK(es_gdn_deltalog_step_f16state(
            d_qkv_tree, d_a_tree, d_b_tree, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
            d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, d_parent,
            d_out_tree, bsz, tree_nodes, kh, vh, d, d, max_slots, window_w, 0, nullptr));
    } else {
        ES_CHECK(es_gdn_deltalog_step_f32(
            d_qkv_tree, d_a_tree, d_b_tree, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
            d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, d_parent,
            d_out_tree, bsz, tree_nodes, kh, vh, d, d, max_slots, window_w, 0, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_tree((size_t)tree_nodes * vh * d);
    CUDA_CHECK(cudaMemcpy(got_tree.data(), d_out_tree, got_tree.size() * sizeof(half), cudaMemcpyDeviceToHost));

    float mx = 0.0f, rl2 = 0.0f;
    for (int i = 0; i < 3; ++i) {
        int n = branch_a[i];
        ErrStats e = compute_err_f16(got_tree.data() + (size_t)n * vh * d,
                                     ref_a_out.data() + (size_t)i * vh * d, (size_t)vh * d);
        mx = std::max(mx, e.max_abs);
        rl2 = std::max(rl2, e.rel_l2);
    }
    for (int i = 0; i < 4; ++i) {
        int n = branch_b[i];
        ErrStats e = compute_err_f16(got_tree.data() + (size_t)n * vh * d,
                                     ref_b_out.data() + (size_t)i * vh * d, (size_t)vh * d);
        mx = std::max(mx, e.max_abs);
        rl2 = std::max(rl2, e.rel_l2);
    }

    bool pass = (rl2 < 1.0e-2f && mx < 2.0e-2f);
    char label[64];
    std::snprintf(label, sizeof(label), "deltalog_treewy_6node_%s_vh%d",
                  IS_F16 ? "f16" : "f32", vh);
    report_case(label, pass, mx, rl2, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv_pre));
    CUDA_CHECK(cudaFree(d_a_pre));
    CUDA_CHECK(cudaFree(d_b_pre));
    CUDA_CHECK(cudaFree(d_qkv_tree));
    CUDA_CHECK(cudaFree(d_a_tree));
    CUDA_CHECK(cudaFree(d_b_tree));
    CUDA_CHECK(cudaFree(d_cw));       CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_Alog));     CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv));    CUDA_CHECK(cudaFree(d_cring));
    CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_dl_k));
    CUDA_CHECK(cudaFree(d_dl_d));
    CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out_pre));  CUDA_CHECK(cudaFree(d_out_tree));
    CUDA_CHECK(cudaFree(d_log_len));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_parent));
}

void run_deltalog_multilane_test(int& fails) {
    Xorshift32 rng(0xB21Au);
    const int32_t bsz = 2;
    const int32_t max_slots = 2;
    const int32_t kh = 16, vh = 32, d = 128;
    const int32_t gf = vh / kh;
    const int32_t window_w = 8;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;

    // Slot 0 starts at r=0 (1 step), slot 1 has 2 prior steps then 1 step (total 3 steps).
    std::vector<half> h_qkv_s0((size_t)width), h_qkv_s1((size_t)3 * width);
    std::vector<half> h_a_s0((size_t)vh), h_b_s0((size_t)vh);
    std::vector<half> h_a_s1((size_t)3 * vh), h_b_s1((size_t)3 * vh);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_conv0((size_t)max_slots * conv_elems);
    std::vector<half> h_ssm0_f16((size_t)max_slots * ssm_elems);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f16(h_qkv_s0, rng, -0.4f, 0.4f); fill_rand_f16(h_qkv_s1, rng, -0.4f, 0.4f);
    fill_rand_f16(h_a_s0, rng, -0.5f, 0.5f);   fill_rand_f16(h_b_s0, rng, -0.5f, 0.5f);
    fill_rand_f16(h_a_s1, rng, -0.5f, 0.5f);   fill_rand_f16(h_b_s1, rng, -0.5f, 0.5f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);     fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);  fill_rand_f16(h_ssm0_f16, rng, -0.1f, 0.1f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);  fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    // Host refs
    std::vector<half> rc0(h_conv0.begin(), h_conv0.begin() + conv_elems);
    std::vector<half> rc1(h_conv0.begin() + conv_elems, h_conv0.end());
    std::vector<float> rs0((size_t)ssm_elems), rs1((size_t)ssm_elems);
    for (int64_t i = 0; i < ssm_elems; ++i) {
        rs0[i] = f16_to_f32(h_ssm0_f16[i]);
        rs1[i] = f16_to_f32(h_ssm0_f16[ssm_elems + i]);
    }
    std::vector<float> ro0, ro1;
    ref_gdn_step_seq(h_qkv_s0, h_cw, h_cb, rc0, rs0, h_a_s0, h_b_s0, h_Alog, h_dt, 1, kh, d, vh, d, gf, ro0);
    ref_gdn_step_seq(h_qkv_s1, h_cw, h_cb, rc1, rs1, h_a_s1, h_b_s1, h_Alog, h_dt, 3, kh, d, vh, d, gf, ro1);

    // Pack bsz=2 batch for final step: b=0 -> slot 0 (step 0), b=1 -> slot 1 (step 2).
    std::vector<half> h_qkv_b2((size_t)2 * width), h_a_b2((size_t)2 * vh), h_b_b2((size_t)2 * vh);
    std::copy(h_qkv_s0.begin(), h_qkv_s0.end(), h_qkv_b2.begin());
    std::copy(h_qkv_s1.begin() + (size_t)2 * width, h_qkv_s1.end(), h_qkv_b2.begin() + width);
    std::copy(h_a_s0.begin(), h_a_s0.end(), h_a_b2.begin());
    std::copy(h_a_s1.begin() + (size_t)2 * vh, h_a_s1.end(), h_a_b2.begin() + vh);
    std::copy(h_b_s0.begin(), h_b_s0.end(), h_b_b2.begin());
    std::copy(h_b_s1.begin() + (size_t)2 * vh, h_b_s1.end(), h_b_b2.begin() + vh);

    half *d_qkv1 = nullptr, *d_a1 = nullptr, *d_b1 = nullptr;
    half *d_qkv2 = nullptr, *d_a2 = nullptr, *d_b2 = nullptr;
    half *d_cw = nullptr, *d_cb = nullptr, *d_bconv = nullptr, *d_cring = nullptr;
    half *d_bssm = nullptr, *d_dl_k = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_dl_d = nullptr, *d_dl_g = nullptr;
    int32_t *d_log_len = nullptr, *d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv1, (size_t)2 * width * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a1, (size_t)2 * vh * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b1, (size_t)2 * vh * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qkv2, h_qkv_b2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a2, h_a_b2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b2, h_b_b2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bconv, h_conv0.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cring, (size_t)max_slots * window_w * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, h_ssm0_f16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dl_k, (size_t)max_slots * window_w * kh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dl_d, (size_t)max_slots * window_w * vh * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dl_g, (size_t)max_slots * window_w * vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out1, (size_t)2 * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out2, (size_t)2 * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_log_len, (size_t)max_slots * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_qkv1, h_qkv_s1.data(), (size_t)2 * width * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a1, h_a_s1.data(), (size_t)2 * vh * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b_s1.data(), (size_t)2 * vh * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv2, h_qkv_b2.data(), h_qkv_b2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a2, h_a_b2.data(), h_a_b2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b_b2.data(), h_b_b2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), h_conv0.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bssm, h_ssm0_f16.data(), h_ssm0_f16.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Seed slot 1 with 2 prior steps
    int32_t h_ll[2] = {0, 0};
    int32_t h_sl1 = 1;
    CUDA_CHECK(cudaMemcpy(d_log_len, h_ll, sizeof(h_ll), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_sl1, sizeof(int32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_deltalog_step_f16state(
        d_qkv1, d_a1, d_b1, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
        d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
        d_out1, 1, 2, kh, vh, d, d, max_slots, window_w, 0, nullptr));

    // Now run bsz=2, seqlen=1 with d_log_len={0, 2}, d_slots={0, 1}
    h_ll[0] = 0; h_ll[1] = 2;
    int32_t h_sl2[2] = {0, 1};
    CUDA_CHECK(cudaMemcpy(d_log_len, h_ll, sizeof(h_ll), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_sl2, sizeof(h_sl2), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_deltalog_step_f16state(
        d_qkv2, d_a2, d_b2, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
        d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
        d_out2, bsz, 1, kh, vh, d, d, max_slots, window_w, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_b2((size_t)2 * vh * d);
    CUDA_CHECK(cudaMemcpy(got_b2.data(), d_out2, got_b2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e0 = compute_err_f16(got_b2.data(), ro0.data(), (size_t)vh * d);
    ErrStats e1 = compute_err_f16(got_b2.data() + (size_t)vh * d, ro1.data() + (size_t)2 * vh * d, (size_t)vh * d);
    float mx = std::max(e0.max_abs, e1.max_abs);
    float rl2 = std::max(e0.rel_l2, e1.rel_l2);
    report_case("deltalog_multilane_b2_f16_vh32", (rl2 < 1.0e-2f && mx < 2.0e-2f), mx, rl2, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv1));
    CUDA_CHECK(cudaFree(d_a1));
    CUDA_CHECK(cudaFree(d_b1));
    CUDA_CHECK(cudaFree(d_qkv2));
    CUDA_CHECK(cudaFree(d_a2));
    CUDA_CHECK(cudaFree(d_b2));
    CUDA_CHECK(cudaFree(d_cw));   CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv));
    CUDA_CHECK(cudaFree(d_cring));
    CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_dl_k));
    CUDA_CHECK(cudaFree(d_dl_d));
    CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out1)); CUDA_CHECK(cudaFree(d_out2));
    CUDA_CHECK(cudaFree(d_log_len)); CUDA_CHECK(cudaFree(d_slots));
}

void run_deltalog_bench_f16(const TestArgs& args, int& fails) {
    Xorshift32 rng(0xB34Cu);
    const int32_t bsz = 1;
    const int32_t kh = 16, vh = 48, d = 128;
    const int32_t gf = vh / kh;
    const int32_t window_w = 16;
    const int32_t max_slots = 1;
    const int32_t seq4 = 4;
    const int32_t num_layers = 36;  // prod hybrid model GDN layer count (54 MB SSM state)
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;

    std::vector<half> h_qkv((size_t)seq4 * width);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_conv0((size_t)conv_elems), h_ssm0((size_t)ssm_elems);
    std::vector<half> h_a((size_t)seq4 * vh), h_b((size_t)seq4 * vh);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f); fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f); fill_rand_f16(h_ssm0, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f); fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f); fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_bconv = nullptr, *d_bssm = nullptr, *d_sconv = nullptr, *d_sssm = nullptr;
    half *d_cring = nullptr, *d_dl_k = nullptr, *d_out = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_dl_d = nullptr, *d_dl_g = nullptr;
    int32_t *d_log_len = nullptr, *d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)num_layers * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, (size_t)num_layers * ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)seq4 * num_layers * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sssm, (size_t)seq4 * num_layers * ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cring, (size_t)num_layers * window_w * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dl_k, (size_t)num_layers * window_w * kh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dl_d, (size_t)num_layers * window_w * vh * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dl_g, (size_t)num_layers * window_w * vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)seq4 * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_log_len, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int L = 0; L < num_layers; ++L) {
        CUDA_CHECK(cudaMemcpy(d_bconv + (size_t)L * conv_elems, h_conv0.data(),
                              (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bssm + (size_t)L * ssm_elems, h_ssm0.data(),
                              (size_t)ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Seed 4 log entries across all 36 layers so r=4 benchmark exercises real log replay.
    int32_t r0 = 0, r4 = 4;
    CUDA_CHECK(cudaMemcpy(d_log_len, &r0, sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int L = 0; L < num_layers; ++L) {
        ES_CHECK(es_gdn_deltalog_step_f16state(
            d_qkv, d_a, d_b, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
            d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
            d_out, bsz, seq4, kh, vh, d, d, max_slots, window_w, L, nullptr));
    }
    CUDA_CHECK(cudaMemcpy(d_log_len, &r4, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    const int wu = std::max(args.warmup, 3);
    const int it = std::max(args.iters, 10);
    CudaTimer timer;

    const double ssm_bytes = (double)ssm_elems * sizeof(half);
    const double conv_bytes = (double)conv_elems * sizeof(half);
    const double log_entry_bytes = (double)(kh * d * sizeof(half) + vh * d * sizeof(float) + vh * sizeof(float));

    // Single-layer (L2-hot) comparison
    float us_base_s1 = timer.measure_us([&]() {
        ES_CHECK(es_gdn_step_v2_f16state(
            d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
            d_a, d_b, d_Alog, d_dt, d_slots, d_out,
            bsz, 1, kh, d, vh, d, num_layers, max_slots, gf, 0, 0, nullptr));
    }, wu, it);
    report_case("bench_gdn_v2_f16_seq1_L1_vh48_d128", true, 0.0f, 0.0f,
                us_base_s1, 2.0 * ssm_bytes + 2.0 * conv_bytes, 0.0, fails);

    float us_dl_s1 = timer.measure_us([&]() {
        ES_CHECK(es_gdn_deltalog_step_f16state(
            d_qkv, d_a, d_b, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
            d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
            d_out, bsz, 1, kh, vh, d, d, max_slots, window_w, 0, nullptr));
    }, wu, it);
    report_case("bench_deltalog_f16_seq1_L1_r4_vh48", true, 0.0f, 0.0f,
                us_dl_s1, ssm_bytes + 2.0 * conv_bytes + 5.0 * log_entry_bytes, 0.0, fails);

    // 36-layer (prod-scale, 54 MB SSM state) comparison: seq=1 and seq=4 ckpt
    float us_base_s1_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK(es_gdn_step_v2_f16state(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, 1, kh, d, vh, d, num_layers, max_slots, gf, L, 0, nullptr));
        }
    }, wu, it);
    report_case("bench_gdn_v2_f16_seq1_L36_vh48_d128", true, 0.0f, 0.0f,
                us_base_s1_36, (double)num_layers * (2.0 * ssm_bytes + 2.0 * conv_bytes), 0.0, fails);

    float us_dl_s1_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK(es_gdn_deltalog_step_f16state(
                d_qkv, d_a, d_b, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                d_out, bsz, 1, kh, vh, d, d, max_slots, window_w, L, nullptr));
        }
    }, wu, it);
    report_case("bench_deltalog_f16_seq1_L36_r4_vh48", true, 0.0f, 0.0f,
                us_dl_s1_36, (double)num_layers * (ssm_bytes + 2.0 * conv_bytes + 5.0 * log_entry_bytes), 0.0, fails);

    float us_base_s4_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK(es_gdn_step_v2_f16state_ckpt(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, seq4, kh, d, vh, d, num_layers, max_slots, gf, L, 1,
                (int64_t)num_layers * conv_elems, (int64_t)num_layers * ssm_elems, nullptr));
        }
    }, wu, it);
    report_case("bench_gdn_v2_f16_ckpt_seq4_L36_vh48", true, 0.0f, 0.0f,
                us_base_s4_36, (double)num_layers * (5.0 * ssm_bytes + 5.0 * conv_bytes), 0.0, fails);

    float us_dl_s4_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK(es_gdn_deltalog_step_f16state(
                d_qkv, d_a, d_b, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                d_out, bsz, seq4, kh, vh, d, d, max_slots, window_w, L, nullptr));
        }
    }, wu, it);
    report_case("bench_deltalog_f16_seq4_L36_r4_vh48", true, 0.0f, 0.0f,
                us_dl_s4_36, (double)num_layers * (ssm_bytes + 5.0 * conv_bytes + 8.0 * log_entry_bytes), 0.0, fails);

    // Flush-all (36 layers, single launch, r=4)
    float us_flush_36 = timer.measure_us([&]() {
        CUDA_CHECK(cudaMemcpyAsync(d_log_len, &r4, sizeof(int32_t), cudaMemcpyHostToDevice, nullptr));
        ES_CHECK(es_gdn_deltalog_flush_all_f16state(
            d_bconv, d_bssm, d_cring, d_dl_k, d_dl_d, d_dl_g,
            d_log_len, 0, max_slots, num_layers, kh, vh, d, d, window_w, nullptr));
    }, wu, it);
    report_case("bench_deltalog_flush_all_f16_L36_r4", true, 0.0f, 0.0f,
                us_flush_36, (double)num_layers * (2.0 * ssm_bytes + 2.0 * conv_bytes + 4.0 * log_entry_bytes), 0.0, fails);

    std::printf("  36-layer DeltaLog vs gdn_v2_f16state: seq=1 %.2fx (%.1f vs %.1f us), seq=4 ckpt %.2fx (%.1f vs %.1f us), flush_all(r=4) %.1f us\n",
                us_base_s1_36 / us_dl_s1_36, us_dl_s1_36, us_base_s1_36,
                us_base_s4_36 / us_dl_s4_36, us_dl_s4_36, us_base_s4_36,
                us_flush_36);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a));     CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));  CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_sconv)); CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_cring)); CUDA_CHECK(cudaFree(d_dl_k));
    CUDA_CHECK(cudaFree(d_dl_d));  CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_log_len));
    CUDA_CHECK(cudaFree(d_slots));
}


void run_deltalog_tests(const TestArgs& args, int& fails) {
    run_deltalog_decode16_test<false>(48, 16, 128, 2, fails);
    run_deltalog_decode16_test<true>(48, 16, 128, 2, fails);
    run_deltalog_decode16_test<true>(32, 16, 128, 1, fails);
    run_deltalog_rollback_test<false>(48, 16, 128, fails);
    run_deltalog_rollback_test<true>(48, 16, 128, fails);
    run_deltalog_treewy_test<false>(48, 16, 128, fails);
    run_deltalog_treewy_test<true>(48, 16, 128, fails);
    run_deltalog_multilane_test(fails);
    run_deltalog_bench_f16(args, fails);
}



void run_deltalog_law33_sabotage_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);
    const int32_t kh = 16, vh = 48, d = 128, bsz = 1, seq = 1, slots = 1, window_w = 8, layer_idx = 0;
    const int32_t width = 2 * kh * d + vh * d;
    const size_t conv_n = (size_t)width * 4;
    const size_t ssm_n = (size_t)vh * d * d;
    const size_t out_n = (size_t)vh * d;
    Xorshift32 rng(0xD317A1u);
    std::vector<half> h_qkv(width), h_a(vh), h_b(vh), h_cw(conv_n), h_cb(width), h_conv0(conv_n), h_ssm0(ssm_n);
    std::vector<float> h_A(vh), h_dt(vh);
    fill_rand_f16(h_qkv, rng, -0.3f, 0.3f);
    fill_rand_f16(h_a, rng, -0.4f, 0.4f);
    fill_rand_f16(h_b, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.2f, 0.2f); fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.2f, 0.2f); fill_rand_f16(h_ssm0, rng, -0.1f, 0.1f);
    fill_rand_f32(h_A, rng, -1.5f, -0.5f); fill_rand_f32(h_dt, rng, -0.3f, 0.3f);

    law33::GuardedBuf<half> g_qkv(width), g_a(vh), g_b(vh), g_cw(conv_n), g_cb(width), g_conv(conv_n), g_ssm(ssm_n);
    law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_dl_d((size_t)window_w * vh * d), g_dl_g((size_t)window_w * vh);
    law33::GuardedBuf<half> g_cring((size_t)window_w * conv_n), g_dl_k((size_t)window_w * kh * d);
    law33::GuardedBuf<half> g_out(out_n), g_out_sab(out_n);
    law33::GuardedBuf<int32_t> g_slots(1), g_log_len(1);
    g_qkv.upload(h_qkv);
    g_a.upload(h_a);
    g_b.upload(h_b);
    g_cw.upload(h_cw);
    g_cb.upload(h_cb);
    g_A.upload(h_A);
    g_dt.upload(h_dt);
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    g_slots.upload(std::vector<int32_t>{0}); g_log_len.upload(std::vector<int32_t>{0});
    g_out.poison_and_verify(1); g_out_sab.poison_and_verify(2);

    ES_CHECK(es_gdn_deltalog_step_f16state(
        g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
        g_conv.ptr(), g_ssm.ptr(), g_cring.ptr(), g_dl_k.ptr(), g_dl_d.ptr(), g_dl_g.ptr(),
        g_log_len.ptr(), g_slots.cptr(), nullptr, g_out.ptr(),
        bsz, seq, kh, vh, d, d, slots, window_w, layer_idx, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ref = g_out.download();
    bool fin_ok = true;
    for (half h : ref) if (!std::isfinite(f16_to_f32(h))) { fin_ok = false; break; }
    bool can_ok = g_out.verify_canaries("deltalog_out") && g_conv.verify_canaries("deltalog_conv") && g_ssm.verify_canaries("deltalog_ssm");

    // Negative-control sabotage arm: perturb qkv and verify DeltaLog output diverges.
    std::vector<half> h_qkv_sab = h_qkv;
    for (size_t i = 0; i < h_qkv_sab.size(); ++i) h_qkv_sab[i] = f32_to_f16(f16_to_f32(h_qkv[i]) * -2.0f + 0.5f);
    g_qkv.upload(h_qkv_sab);
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    g_log_len.upload(std::vector<int32_t>{0});
    ES_CHECK(es_gdn_deltalog_step_f16state(
        g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
        g_conv.ptr(), g_ssm.ptr(), g_cring.ptr(), g_dl_k.ptr(), g_dl_d.ptr(), g_dl_g.ptr(),
        g_log_len.ptr(), g_slots.cptr(), nullptr, g_out_sab.ptr(),
        bsz, seq, kh, vh, d, d, slots, window_w, layer_idx, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto sab = g_out_sab.download();
    float sab_diff = 0.0f;
    for (size_t i = 0; i < out_n; ++i) sab_diff = std::max(sab_diff, std::fabs(f16_to_f32(ref[i]) - f16_to_f32(sab[i])));
    bool sab_ok = (sab_diff > 1e-2f) && g_out_sab.verify_canaries("deltalog_out_sab");
    report_case("deltalog_f16_sabotage_qkv_red", fin_ok && can_ok && sab_ok, sab_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    g_qkv.upload(h_qkv);
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    g_log_len.upload(std::vector<int32_t>{0});
    const double bytes_moved = static_cast<double>(
        (ssm_n + 2u * conv_n + (size_t)width + out_n) * sizeof(half) +
        (size_t)(vh * d + vh) * sizeof(float));
    auto rm = law33::measure_roofline(3, 15, bytes_moved, [&]() {
        ES_CHECK(es_gdn_deltalog_step_f16state(
            g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
            g_conv.ptr(), g_ssm.ptr(), g_cring.ptr(), g_dl_k.ptr(), g_dl_d.ptr(), g_dl_g.ptr(),
            g_log_len.ptr(), g_slots.cptr(), nullptr, g_out.ptr(),
            bsz, seq, kh, vh, d, d, slots, window_w, layer_idx, nullptr));
    });
    law33::report_roofline("deltalog_step_f16_roofline", fin_ok && can_ok,
                           fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                           "DeltaLog 48-head FP16-state step + delta write", fails);
}

void ref_gdn_step_seq_fp64(
    const std::vector<half>& qkv, const std::vector<half>& conv_w, const std::vector<half>& conv_b,
    std::vector<half>& conv_state, std::vector<double>& ssm_state,
    const std::vector<half>& a_proj, const std::vector<half>& b_proj,
    const std::vector<float>& A_log, const std::vector<float>& dt_bias,
    int32_t seqlen, int32_t kh, int32_t dk, int32_t vh, int32_t dv, int32_t gf,
    std::vector<double>& out_ref)
{
    constexpr int K = 4;
    const int width = 2 * kh * dk + vh * dv;
    const double q_scale = 1.0 / std::sqrt((double)dk);
    out_ref.assign((size_t)seqlen * vh * dv, 0.0);
    for (int t = 0; t < seqlen; ++t) {
        const half* row = qkv.data() + (size_t)t * width;
        std::vector<double> conv_act((size_t)width, 0.0);
        for (int c = 0; c < width; ++c) {
            double win[K];
            for (int p = 0; p < K - 1; ++p) {
                win[p] = f16_to_f32(conv_state[(size_t)c * K + p + 1]);
            }
            win[K - 1] = f16_to_f32(row[c]);
            for (int p = 0; p < K; ++p) {
                conv_state[(size_t)c * K + p] = f32_to_f16((float)win[p]);
            }
            double acc = f16_to_f32(conv_b[c]);
            for (int p = 0; p < K; ++p) {
                acc += win[p] * f16_to_f32(conv_w[(size_t)c * K + p]);
            }
            conv_act[c] = acc / (1.0 + std::exp(-acc));
        }
        for (int h = 0; h < vh; ++h) {
            int kg = h / gf; double qn = 0.0, kn = 0.0;
            std::vector<double> qv(dk), kv(dk);
            for (int i = 0; i < dk; ++i) {
                qv[i] = conv_act[(size_t)kg * dk + i];
                kv[i] = conv_act[(size_t)(kh + kg) * dk + i];
                qn += qv[i] * qv[i]; kn += kv[i] * kv[i];
            }
            double q_inv = (1.0 / std::sqrt(qn + 1e-6)) * q_scale;
            double k_inv = 1.0 / std::sqrt(kn + 1e-6);
            for (int i = 0; i < dk; ++i) {
                qv[i] *= q_inv;
                kv[i] *= k_inv;
            }
            double a_in = f16_to_f32(a_proj[(size_t)t * vh + h]);
            double b_in = f16_to_f32(b_proj[(size_t)t * vh + h]);
            double sp_in = a_in + (double)dt_bias[h];
            double sp = std::isfinite(sp_in) ? (sp_in > 20.0 ? sp_in : std::log1p(std::exp(sp_in))) : (sp_in > 0.0 ? 104.0 : 0.0);
            double al = A_log[h];
            double g = 0.0;
            if (std::isfinite(al) && std::isfinite(sp) && sp > 0.0) {
                g = -std::exp(std::clamp(al, -88.0, 88.0)) * sp;
                if (!std::isfinite(g) || g < -104.0) g = -104.0;
            }
            double decay = std::exp(g);
            double beta = std::isfinite(b_in) ? (1.0 / (1.0 + std::exp(-b_in))) : (b_in > 0.0 ? 1.0 : 0.0);
            double* S = ssm_state.data() + (size_t)h * dk * dv;
            for (int j = 0; j < dv; ++j) {
                double vv = conv_act[(size_t)(2 * kh * dk) + (size_t)h * dv + j];
                double vp = 0.0;
                for (int i = 0; i < dk; ++i) {
                    S[(size_t)i * dv + j] *= decay;
                    vp += S[(size_t)i * dv + j] * kv[i];
                }
                double delta = beta * (vv - vp);
                double o_val = 0.0;
                for (int i = 0; i < dk; ++i) {
                    double sn = S[(size_t)i * dv + j] + kv[i] * delta;
                    S[(size_t)i * dv + j] = sn;
                    o_val += sn * qv[i];
                }
                out_ref[((size_t)t * vh + h) * dv + j] = o_val;
            }
        }
    }
}

void run_deltalog_s6_and_w257_tests(int& fails) {
    const int32_t kh = 16, vh = 48, d = 128, gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const size_t conv_n = (size_t)width * 4, ssm_n = (size_t)vh * d * d, out_n = (size_t)vh * d;
    const float f_inf = std::numeric_limits<float>::infinity();
    const float f_nan = std::numeric_limits<float>::quiet_NaN();
    Xorshift32 rng(0x56D1A1u);
    std::vector<half> h_qkv(width), h_cw(conv_n), h_cb(width), h_conv0(conv_n), h_ssm0_h(ssm_n), h_b(vh);
    fill_rand_f16(h_qkv, rng, -0.3f, 0.3f); fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cb, rng, -0.05f, 0.05f); fill_rand_f16(h_conv0, rng, -0.2f, 0.2f);
    fill_rand_f16(h_ssm0_h, rng, -0.1f, 0.1f); fill_rand_f16(h_b, rng, -0.4f, 0.4f);
    std::vector<float> h_ssm0_f(ssm_n);
    for (size_t i = 0; i < ssm_n; ++i) {
        h_ssm0_f[i] = f16_to_f32(h_ssm0_h[i]);
    }

    // S6a: a_log = 90.0f / NaN with a_in + dt_bias in {-100, +100} (f16state + f32)
    bool s6a_ok = true; float s6a_mx = 0.0f, s6a_rl2 = 0.0f;
    {
        const int32_t win = 4;
        std::vector<float> h_A(vh, 90.0f), h_dt(vh, 0.0f);
        std::vector<half> h_a(vh);
        for (int h = 0; h < vh; ++h) {
            if (h % 3 == 0) { h_a[h] = f32_to_f16(-100.0f); }
            else if (h % 3 == 1) { h_a[h] = f32_to_f16(100.0f); }
            else { h_A[h] = f_nan; h_a[h] = f32_to_f16(0.5f); }
        }
        std::vector<half> ref_c = h_conv0;
        std::vector<double> ref_s(h_ssm0_f.begin(), h_ssm0_f.end()), ref_o;
        ref_gdn_step_seq_fp64(h_qkv, h_cw, h_cb, ref_c, ref_s, h_a, h_b, h_A, h_dt, 1, kh, d, vh, d, gf, ref_o);
        std::vector<float> ref_of(out_n), ref_sf(ssm_n);
        for (size_t i = 0; i < out_n; ++i) {
            ref_of[i] = (float)ref_o[i];
        }
        for (size_t i = 0; i < ssm_n; ++i) {
            ref_sf[i] = (float)ref_s[i];
        }
        law33::GuardedBuf<half> g_qkv(width), g_a(vh), g_b(vh), g_cw(conv_n), g_cb(width);
        law33::GuardedBuf<half> g_conv(conv_n), g_cring((size_t)win * conv_n), g_k((size_t)win * kh * d), g_out(out_n), g_s16(ssm_n);
        law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_d((size_t)win * vh * d), g_g((size_t)win * vh), g_s32(ssm_n);
        law33::GuardedBuf<int32_t> g_sl(1), g_ll(1);
        g_qkv.upload(h_qkv);
        g_a.upload(h_a);
        g_b.upload(h_b);
        g_cw.upload(h_cw);
        g_cb.upload(h_cb);
        g_A.upload(h_A);
        g_dt.upload(h_dt);
        g_sl.upload(std::vector<int32_t>{0});
        for (int m = 0; m < 2; ++m) {
            g_conv.upload(h_conv0);
            g_ll.upload(std::vector<int32_t>{0});
            g_out.poison_and_verify((uint8_t)(m + 1));
            if (m == 0) {
                g_s16.upload(h_ssm0_h);
                ES_CHECK(es_gdn_deltalog_step_f16state(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
                    g_conv.ptr(), g_s16.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
                g_ll.upload(std::vector<int32_t>{1});
                ES_CHECK(es_gdn_deltalog_flush_all_f16state(g_conv.ptr(), g_s16.ptr(), g_cring.cptr(), g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
            } else {
                g_s32.upload(h_ssm0_f);
                ES_CHECK(es_gdn_deltalog_step_f32(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
                    g_conv.ptr(), g_s32.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
                g_ll.upload(std::vector<int32_t>{1});
                ES_CHECK(es_gdn_deltalog_flush_all_f32(g_conv.ptr(), g_s32.ptr(), g_cring.cptr(), g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            auto go = g_out.download(); auto gg = g_g.download();
            for (half x : go) if (!std::isfinite(f16_to_f32(x))) s6a_ok = false;
            for (int h = 0; h < vh; ++h) {
                float gv = gg[h];
                if (!std::isfinite(gv)) s6a_ok = false;
                if (h % 3 == 0 && (gv > 0.0f || gv < -1e-4f)) s6a_ok = false;
                if (h % 3 == 2 && gv != 0.0f) s6a_ok = false;
                if (h % 3 == 1 && gv != -104.0f) s6a_ok = false;
            }
            ErrStats eo = compute_err_f16(go.data(), ref_of.data(), out_n);
            ErrStats es = (m == 0) ? compute_err_f16(g_s16.download().data(), ref_sf.data(), ssm_n)
                                   : compute_err_f32(g_s32.download().data(), ref_sf.data(), ssm_n);
            s6a_mx = std::max(s6a_mx, std::max(eo.max_abs, es.max_abs));
            s6a_rl2 = std::max(s6a_rl2, std::max(eo.rel_l2, es.rel_l2));
            bool can_ok = g_out.verify_canaries("s6a_out") && ((m == 0) ? g_s16.verify_canaries("s6a_s16") : g_s32.verify_canaries("s6a_s32"));
            if (eo.rel_l2 > 1e-2f || es.rel_l2 > 1e-2f || !can_ok) s6a_ok = false;
        }
    }
    report_case("deltalog_s6a_alog90_softplus_extremes", s6a_ok, s6a_mx, s6a_rl2, 0.0f, 0.0, 0.0, fails);

    // S6b: g_end > g_j (w clamped to 1.0) and (-Inf, -Inf) (w == 0.0, not 1.0)
    bool s6b_ok = true; float s6b_mx = 0.0f;
    {
        const int32_t win = 4;
        std::vector<half> hk((size_t)win * kh * d, f32_to_f16(0.0f));
        for (int t = 0; t < 2; ++t) {
            for (int kg = 0; kg < kh; ++kg) {
                hk[((size_t)t * kh + kg) * d] = f32_to_f16(1.0f);
            }
        }
        std::vector<float> hd((size_t)win * vh * d, 0.5f), hg((size_t)win * vh, 0.0f);
        for (int h = 0; h < vh; ++h) {
            hg[h] = -50.0f;
            hg[vh + h] = -1.0f;
        }
        std::vector<half> qkv2((size_t)2 * width, f32_to_f16(0.0f));
        std::vector<half> a2((size_t)2 * vh, f32_to_f16(-100.0f)), b2((size_t)2 * vh, f32_to_f16(0.0f));
        law33::GuardedBuf<half> g_qkv(qkv2.size()), g_a(a2.size()), g_b(b2.size()), g_cw(conv_n), g_cb(width);
        law33::GuardedBuf<half> g_conv(conv_n), g_cring((size_t)win * conv_n), g_k(hk.size()), g_out(out_n), g_out2((size_t)2 * out_n), g_s16(ssm_n);
        law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_d(hd.size()), g_g(hg.size()), g_s32(ssm_n);
        law33::GuardedBuf<int32_t> g_sl(1), g_ll(1);
        g_qkv.upload(qkv2);
        g_a.upload(a2);
        g_b.upload(b2);
        g_cw.upload(h_cw); g_cb.upload(h_cb);
        g_A.upload(std::vector<float>(vh, 0.0f)); g_dt.upload(std::vector<float>(vh, 0.0f));
        g_conv.upload(h_conv0); g_s32.upload(std::vector<float>(ssm_n, 0.0f));
        g_sl.upload(std::vector<int32_t>{0}); g_ll.upload(std::vector<int32_t>{0});
        ES_CHECK(es_gdn_deltalog_step_f32(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
            g_conv.ptr(), g_s32.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.ptr(), g_sl.ptr(), nullptr, g_out2.ptr(), 1, 2, kh, vh, d, d, 1, win, 0, nullptr));
        g_k.upload(hk);
        g_d.upload(hd);
        g_g.upload(hg);
        g_s16.upload(std::vector<half>(ssm_n, f32_to_f16(0.0f)));
        g_ll.upload(std::vector<int32_t>{2}); g_out.poison_and_verify(9);
        ES_CHECK(es_gdn_deltalog_step_f16state(g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(),
            g_conv.ptr(), g_s16.cptr(), g_cring.ptr(), g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.ptr(), g_sl.ptr(), nullptr, g_out.ptr(), 1, 1, kh, vh, d, d, 1, win, 0, nullptr));
        ES_CHECK(es_gdn_deltalog_flush_all_f32(nullptr, g_s32.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.ptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (half x : g_out.download()) if (!std::isfinite(f16_to_f32(x))) s6b_ok = false;
        auto s_gt = g_s32.download();
        for (int h = 0; h < vh; ++h) {
            for (int j = 0; j < d; ++j) {
                float err = std::fabs(s_gt[((size_t)h * d) * d + j] - 1.0f);
                s6b_mx = std::max(s6b_mx, err);
                if (!std::isfinite(s_gt[((size_t)h * d) * d + j]) || err > 1e-4f) s6b_ok = false;
            }
        }
        std::fill(hg.begin(), hg.end(), -f_inf); g_g.upload(hg);
        g_s32.upload(std::vector<float>(ssm_n, 0.25f)); g_ll.upload(std::vector<int32_t>{2});
        ES_CHECK(es_gdn_deltalog_flush_all_f32(nullptr, g_s32.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.ptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, win, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (float x : g_s32.download()) if (x != 0.0f) { s6b_ok = false; break; }
        s6b_ok = s6b_ok && g_s32.verify_canaries("s6b_ssm") && g_out.verify_canaries("s6b_out") && g_out2.verify_canaries("s6b_out2");
    }
    report_case("deltalog_s6b_g_end_gt_gj_and_ninf", s6b_ok, s6b_mx, 0.0f, 0.0f, 0.0, 0.0, fails);

    // S6c: OOB target_slot (-1 and max_slots) rejected cleanly without touching state or d_log_len
    bool s6c_ok = true;
    {
        const int32_t max_slots = 2, win = 4;
        law33::GuardedBuf<half> g_s16((size_t)max_slots * ssm_n), g_k((size_t)max_slots * win * kh * d);
        law33::GuardedBuf<float> g_s32((size_t)max_slots * ssm_n), g_d((size_t)max_slots * win * vh * d), g_g((size_t)max_slots * win * vh);
        law33::GuardedBuf<int32_t> g_ll(max_slots);
        g_s16.poison_and_verify(3); g_s32.poison_and_verify(4);
        g_ll.upload(std::vector<int32_t>{1, 2});
        const int32_t bad_slots[2] = {-1, max_slots};
        for (int32_t bs : bad_slots) {
            if (es_gdn_deltalog_flush_all_f16state(nullptr, g_s16.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), bs, max_slots, 1, kh, vh, d, d, win, nullptr) != ES_ERR_INVALID_ARG) s6c_ok = false;
            if (es_gdn_deltalog_flush_all_f32(nullptr, g_s32.ptr(), nullptr, g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), bs, max_slots, 1, kh, vh, d, d, win, nullptr) != ES_ERR_INVALID_ARG) s6c_ok = false;
        }
        auto ll_after = g_ll.download();
        s6c_ok = s6c_ok && (ll_after[0] == 1 && ll_after[1] == 2) && g_s16.verify_poison_intact(3) && g_s32.verify_poison_intact(4) && g_ll.verify_canaries("s6c_ll");
    }
    report_case("deltalog_s6c_oob_target_slot_guard", s6c_ok, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    // S6d: W = 256 (chain_parent path) vs W = 257 (linear fallback past DL_CHAIN_MAX_W)
    bool s6d_ok = true; float s6d_mx = 0.0f, s6d_rl2 = 0.0f;
    {
        const int32_t total = 257;
        std::vector<half> h_qkv_all((size_t)total * width), h_a_all((size_t)total * vh), h_b_all((size_t)total * vh);
        std::vector<float> h_A(vh), h_dt(vh);
        fill_rand_f16(h_qkv_all, rng, -0.25f, 0.25f); fill_rand_f16(h_a_all, rng, -0.4f, 0.4f);
        fill_rand_f16(h_b_all, rng, -0.4f, 0.4f);
        fill_rand_f32(h_A, rng, -2.0f, -0.8f);
        fill_rand_f32(h_dt, rng, -0.3f, 0.3f);
        std::vector<half> ref_c256 = h_conv0; std::vector<double> ref_s256(h_ssm0_f.begin(), h_ssm0_f.end()), ref_o256;
        ref_gdn_step_seq_fp64(h_qkv_all, h_cw, h_cb, ref_c256, ref_s256, h_a_all, h_b_all, h_A, h_dt, 256, kh, d, vh, d, gf, ref_o256);
        std::vector<half> ref_c257 = h_conv0; std::vector<double> ref_s257(h_ssm0_f.begin(), h_ssm0_f.end()), ref_o257;
        ref_gdn_step_seq_fp64(h_qkv_all, h_cw, h_cb, ref_c257, ref_s257, h_a_all, h_b_all, h_A, h_dt, 257, kh, d, vh, d, gf, ref_o257);

        const int32_t ws_cases[2] = {256, 257};
        for (int wi = 0; wi < 2; ++wi) {
            const int32_t W = ws_cases[wi];
            law33::GuardedBuf<half> g_qkv(h_qkv_all.size()), g_a(h_a_all.size()), g_b(h_b_all.size());
            law33::GuardedBuf<half> g_cw(conv_n), g_cb(width), g_conv(conv_n), g_s16(ssm_n);
            law33::GuardedBuf<half> g_cring((size_t)W * conv_n), g_k((size_t)W * kh * d), g_out((size_t)W * out_n);
            law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_d((size_t)W * vh * d), g_g((size_t)W * vh);
            law33::GuardedBuf<int32_t> g_sl(1), g_ll(1);
            g_qkv.upload(h_qkv_all);
            g_a.upload(h_a_all);
            g_b.upload(h_b_all);
            g_cw.upload(h_cw);
            g_cb.upload(h_cb);
            g_A.upload(h_A);
            g_dt.upload(h_dt);
            g_conv.upload(h_conv0);
            g_s16.upload(h_ssm0_h);
            g_sl.upload(std::vector<int32_t>{0}); g_out.poison_and_verify((uint8_t)(5 + wi));
            for (int base = 0; base < W; base += 16) {
                int sl = std::min(16, W - base);
                g_ll.upload(std::vector<int32_t>{base});
                ES_CHECK(es_gdn_deltalog_step_f16state(
                    g_qkv.cptr() + (size_t)base * width, g_a.cptr() + (size_t)base * vh, g_b.cptr() + (size_t)base * vh,
                    g_cw.cptr(), g_cb.cptr(), g_A.cptr(), g_dt.cptr(), g_conv.ptr(), g_s16.cptr(), g_cring.ptr(),
                    g_k.ptr(), g_d.ptr(), g_g.ptr(), g_ll.cptr(), g_sl.cptr(), nullptr, g_out.ptr() + (size_t)base * out_n,
                    1, sl, kh, vh, d, d, 1, W, 0, nullptr));
            }
            g_ll.upload(std::vector<int32_t>{W});
            ES_CHECK(es_gdn_deltalog_flush_all_f16state(
                g_conv.ptr(), g_s16.ptr(), g_cring.cptr(), g_k.cptr(), g_d.cptr(), g_g.cptr(), g_ll.ptr(), 0, 1, 1, kh, vh, d, d, W, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto& rs = (W == 256) ? ref_s256 : ref_s257;
            std::vector<float> rsf(ssm_n);
            for (size_t i = 0; i < ssm_n; ++i) {
                rsf[i] = (float)rs[i];
            }
            ErrStats es = compute_err_f16(g_s16.download().data(), rsf.data(), ssm_n);
            s6d_mx = std::max(s6d_mx, es.max_abs); s6d_rl2 = std::max(s6d_rl2, es.rel_l2);
            if (es.rel_l2 > 2.0e-2f || !g_s16.verify_canaries("s6d_ssm") || !g_out.verify_canaries("s6d_out")) s6d_ok = false;
        }
    }
    report_case("deltalog_s6d_w256_vs_w257_fp64", s6d_ok, s6d_mx, s6d_rl2, 0.0f, 0.0, 0.0, fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gdn_deltalog (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_deltalog_tests(args, fails);
    run_deltalog_s6_and_w257_tests(fails);
    run_deltalog_law33_sabotage_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
