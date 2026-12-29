// Scope: GDN v2 core step/verify/commit, suffix replay, unwrite inversion, PDL INT8 dequant, and NaN poison suite.
// Targets: es_gdn_{step_v2*,suffix_replay_f16,unwrite_*,commit_step_all*}.
// Invariants: max_abs/rel_l2 vs CPU ref, rollback exactness, NaN poison+canary, sabotage RED arm, and roofline.
#include "es_kernels/gdn.h"
#include "es_kernels/gr_mix.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
int es_gdn_suffix_replay_f16(
    const void* q_anchors,
    const void* k_anchors,
    const void* v_anchors,
    const float* alpha_anchors,
    const float* beta_anchors,
    void* state_out_f16,
    int n_anchors,
    int nh_v,
    int nh_k,
    int dk,
    int dv,
    es_stream_t stream);

int es_gdn_unwrite_track_delta_f16(
    void* u_buf_f32,
    const void* k_f16,
    float alpha,
    float beta,
    int nh_v,
    int nh_k,
    int dk,
    int rank,
    es_stream_t stream);

int es_gdn_unwrite_apply_f16(
    void* state_f16,
    const void* u_buf_f32,
    const void* v_buf_f32,
    int nh_v,
    int dk,
    int dv,
    int rank,
    es_stream_t stream);

}  // extern "C"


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

void run_gdn_v2_tests(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x6D42u);
    const int32_t bsz = 1;
    const int32_t num_k_heads = 4, head_k_dim = 128;
    const int32_t num_v_heads = 8, head_v_dim = 128;
    const int32_t gf = num_v_heads / num_k_heads;
    const int32_t num_layers = 1, slots = 1, layer_idx = 0;
    const int32_t width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    const int32_t verify_seqlen = 4;
    const int32_t commit_step_idx = 2;  // commit state after step t=2 (3 tokens)

    std::vector<half> h_qkv((size_t)verify_seqlen * width);
    std::vector<half> h_conv_w((size_t)width * 4);
    std::vector<half> h_conv_b((size_t)width);
    std::vector<half> h_conv0((size_t)conv_elems);
    std::vector<float> h_ssm0((size_t)ssm_elems);
    std::vector<half> h_a((size_t)verify_seqlen * num_v_heads);
    std::vector<half> h_b((size_t)verify_seqlen * num_v_heads);
    std::vector<float> h_Alog((size_t)num_v_heads);
    std::vector<float> h_dt((size_t)num_v_heads);
    fill_rand_f16(h_qkv, rng, -0.5f, 0.5f);
    fill_rand_f16(h_conv_w, rng, -0.3f, 0.3f);
    fill_rand_f16(h_conv_b, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    // 1. Decode (seqlen=1) reference
    std::vector<half> ref_conv_dec = h_conv0;
    std::vector<float> ref_ssm_dec = h_ssm0;
    std::vector<float> ref_out_dec;
    ref_gdn_step_seq(h_qkv, h_conv_w, h_conv_b, ref_conv_dec, ref_ssm_dec,
                     h_a, h_b, h_Alog, h_dt, 1,
                     num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, ref_out_dec);

    // 2. Verify-ring (seqlen=4, commit step_idx=2 -> 3 tokens) reference
    std::vector<half> ref_conv_v = h_conv0;
    std::vector<float> ref_ssm_v = h_ssm0;
    std::vector<float> ref_out_v3;
    ref_gdn_step_seq(h_qkv, h_conv_w, h_conv_b, ref_conv_v, ref_ssm_v,
                     h_a, h_b, h_Alog, h_dt, commit_step_idx + 1,
                     num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, ref_out_v3);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bconv = nullptr, *d_sconv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    float *d_bssm = nullptr, *d_sssm = nullptr, *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_conv_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, (size_t)ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)verify_seqlen * (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sssm, (size_t)verify_seqlen * (size_t)ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)verify_seqlen * num_v_heads * head_v_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_conv_b.data(), h_conv_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Accuracy run for decode (seqlen=1, staged_mode=0)
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bssm, h_ssm0.data(), (size_t)ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_step_v2(
        d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, 1, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_layers, slots, gf, layer_idx, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out_dec((size_t)num_v_heads * head_v_dim);
    std::vector<float> got_ssm_dec((size_t)ssm_elems);
    CUDA_CHECK(cudaMemcpy(got_out_dec.data(), d_out, got_out_dec.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm_dec.data(), d_bssm, got_ssm_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats e_dec_out = compute_err_f16(got_out_dec.data(), ref_out_dec.data(), got_out_dec.size());
    ErrStats e_dec_ssm = compute_err_f32(got_ssm_dec.data(), ref_ssm_dec.data(), got_ssm_dec.size());

    CudaTimer timer;
    float us_dec = timer.measure_us([&]() {
        ES_CHECK(es_gdn_step_v2(
            d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
            d_a, d_b, d_Alog, d_dt, d_slots, d_out,
            bsz, 1, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            num_layers, slots, gf, layer_idx, 0, nullptr));
    }, args.warmup, args.iters);

    double dec_bytes = (double)ssm_elems * 8.0 + (double)conv_elems * 4.0;
    float mx_dec = std::max(e_dec_out.max_abs, e_dec_ssm.max_abs);
    bool pass_dec = (e_dec_out.rel_l2 < 1.0e-2f && e_dec_ssm.rel_l2 < 1.0e-2f && mx_dec < 2.0e-2f);
    report_case("gdn_v2_decode_seq1_vh8_d128", pass_dec, mx_dec, e_dec_out.rel_l2, us_dec, dec_bytes, 0.0, fails);
    if (args.bench) {
        std::printf("BENCH gdn_v2_decode_seq1_us %.2f\n", (double)us_dec);
    }

    // Accuracy run for verify-ring ckpt (seqlen=4, staged_mode=1) + commit step_idx=2
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bssm, h_ssm0.data(), (size_t)ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_step_v2_ckpt(
        d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, verify_seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_layers, slots, gf, layer_idx, 1, conv_elems, ssm_elems, nullptr));
    ES_CHECK(es_gdn_commit_step_all(
        d_bconv, d_bssm, d_sconv, d_sssm,
        commit_step_idx, 0, bsz, conv_elems, ssm_elems, conv_elems, ssm_elems,
        num_layers, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out_v((size_t)(commit_step_idx + 1) * num_v_heads * head_v_dim);
    std::vector<half> got_conv_v((size_t)conv_elems);
    std::vector<float> got_ssm_v((size_t)ssm_elems);
    CUDA_CHECK(cudaMemcpy(got_out_v.data(), d_out, got_out_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_conv_v.data(), d_bconv, got_conv_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm_v.data(), d_bssm, got_ssm_v.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref_conv_vf((size_t)conv_elems);
    for (int64_t i = 0; i < conv_elems; ++i) ref_conv_vf[i] = f16_to_f32(ref_conv_v[i]);
    ErrStats e_v_out = compute_err_f16(got_out_v.data(), ref_out_v3.data(), got_out_v.size());
    ErrStats e_v_conv = compute_err_f16(got_conv_v.data(), ref_conv_vf.data(), got_conv_v.size());
    ErrStats e_v_ssm = compute_err_f32(got_ssm_v.data(), ref_ssm_v.data(), got_ssm_v.size());

    float us_v = timer.measure_us([&]() {
        ES_CHECK(es_gdn_step_v2_ckpt(
            d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
            d_a, d_b, d_Alog, d_dt, d_slots, d_out,
            bsz, verify_seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            num_layers, slots, gf, layer_idx, 1, conv_elems, ssm_elems, nullptr));
        ES_CHECK(es_gdn_commit_step_all(
            d_bconv, d_bssm, d_sconv, d_sssm,
            commit_step_idx, 0, bsz, conv_elems, ssm_elems, conv_elems, ssm_elems,
            num_layers, nullptr));
    }, args.warmup, args.iters);

    float mx_v = std::max(e_v_out.max_abs, std::max(e_v_conv.max_abs, e_v_ssm.max_abs));
    bool pass_v = (e_v_out.rel_l2 < 1.5e-2f && e_v_conv.max_abs < 1e-3f && e_v_ssm.rel_l2 < 1.5e-2f);
    report_case("gdn_v2_verify_ring_seq4_commit2", pass_v, mx_v, e_v_ssm.rel_l2, us_v,
                dec_bytes * (double)verify_seqlen, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_sconv)); CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_a));    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));  CUDA_CHECK(cudaFree(d_slots));
}

void run_gdn_v2_ws_verify_case(int32_t seqlen, const TestArgs& args, int& fails) {
    Xorshift32 rng(0x6D90u ^ (uint32_t)(seqlen * 37));
    const int32_t bsz = 1;
    const int32_t num_k_heads = 16, head_k_dim = 128;
    const int32_t num_v_heads = 48, head_v_dim = 128;
    const int32_t gf = num_v_heads / num_k_heads;
    const int32_t num_layers = 1, slots = 1, layer_idx = 0;
    const int32_t width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)num_v_heads * head_k_dim * head_v_dim;

    std::vector<half> h_qkv((size_t)seqlen * width);
    std::vector<half> h_conv_w((size_t)width * 4);
    std::vector<half> h_conv_b((size_t)width);
    std::vector<half> h_conv0((size_t)conv_elems);
    std::vector<half> h_ssm0_h((size_t)ssm_elems);
    std::vector<float> h_ssm0_f((size_t)ssm_elems);
    std::vector<half> h_a((size_t)seqlen * num_v_heads);
    std::vector<half> h_b((size_t)seqlen * num_v_heads);
    std::vector<float> h_Alog((size_t)num_v_heads);
    std::vector<float> h_dt((size_t)num_v_heads);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_conv_w, rng, -0.25f, 0.25f);
    fill_rand_f16(h_conv_b, rng, -0.05f, 0.05f);
    fill_rand_f16(h_conv0, rng, -0.25f, 0.25f);
    fill_rand_f16(h_ssm0_h, rng, -0.1f, 0.1f);
    for (int64_t i = 0; i < ssm_elems; ++i) h_ssm0_f[(size_t)i] = f16_to_f32(h_ssm0_h[(size_t)i]);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    std::vector<half> ref_conv = h_conv0;
    std::vector<float> ref_ssm = h_ssm0_f;
    std::vector<float> ref_out;
    ref_gdn_step_seq(h_qkv, h_conv_w, h_conv_b, ref_conv, ref_ssm,
                     h_a, h_b, h_Alog, h_dt, seqlen,
                     num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, ref_out);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bconv = nullptr, *d_sconv = nullptr, *d_bssm = nullptr, *d_sssm = nullptr;
    half *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_conv_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, (size_t)ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sssm, (size_t)ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)seqlen * num_v_heads * head_v_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_conv_b.data(), h_conv_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bssm, h_ssm0_h.data(), (size_t)ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_step_v2_f16state(
        d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_layers, slots, gf, layer_idx, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out((size_t)seqlen * num_v_heads * head_v_dim);
    std::vector<half> got_ssm((size_t)ssm_elems);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_sssm, got_ssm.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_out = compute_err_f16(got_out.data(), ref_out.data(), got_out.size());
    ErrStats e_ssm = compute_err_f16(got_ssm.data(), ref_ssm.data(), got_ssm.size());

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gdn_step_v2_f16state(
            d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
            d_a, d_b, d_Alog, d_dt, d_slots, d_out,
            bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            num_layers, slots, gf, layer_idx, 1, nullptr));
    }, args.warmup, args.iters);

    char label[64];
    std::snprintf(label, sizeof(label), "gdn_v2_f16state_verify_r%d_vh48_d128", seqlen);
    float mx = std::max(e_out.max_abs, e_ssm.max_abs);
    bool pass = (e_out.rel_l2 < 1.5e-2f && e_ssm.rel_l2 < 1.5e-2f && mx < 5.0e-2f);
    double bytes = (double)ssm_elems * 4.0 + (double)conv_elems * 4.0;
    report_case(label, pass, mx, std::max(e_out.rel_l2, e_ssm.rel_l2), us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_sconv));
    CUDA_CHECK(cudaFree(d_bssm)); CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_a));    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));  CUDA_CHECK(cudaFree(d_slots));
}

void run_gdn_suffix_replay_tests(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x5F12u);
    const int32_t total_steps = 512;
    const int32_t window_w = 128;
    const int32_t nh_v = 48, nh_k = 16, dk = 128, dv = 128;
    const int32_t gf = nh_v / nh_k;
    const int64_t state_elems = (int64_t)nh_v * dk * dv;

    std::vector<half> h_k((size_t)total_steps * nh_k * dk);
    std::vector<half> h_v((size_t)total_steps * nh_v * dv);
    std::vector<float> h_alpha((size_t)total_steps * nh_v);
    std::vector<float> h_beta((size_t)total_steps * nh_v);

    // L2-normalized keys (matching GDN recurrence), random v, alpha in [0.90, 0.96], beta in [0.1, 0.5]
    for (int t = 0; t < total_steps; ++t) {
        for (int kg = 0; kg < nh_k; ++kg) {
            std::vector<float> tmp((size_t)dk);
            float n2 = 0.0f;
            for (int i = 0; i < dk; ++i) {
                tmp[i] = rng.next_f32(-1.0f, 1.0f);
                n2 += tmp[i] * tmp[i];
            }
            float inv = 1.0f / std::sqrt(n2 + 1e-6f);
            for (int i = 0; i < dk; ++i) {
                h_k[((size_t)t * nh_k + kg) * dk + i] = f32_to_f16(tmp[i] * inv);
            }
        }
        for (int h = 0; h < nh_v; ++h) {
            for (int j = 0; j < dv; ++j) {
                h_v[((size_t)t * nh_v + h) * dv + j] = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
            }
            h_alpha[(size_t)t * nh_v + h] = rng.next_f32(0.90f, 0.96f);
            h_beta[(size_t)t * nh_v + h]  = rng.next_f32(0.10f, 0.50f);
        }
    }

    // Host FP32 reference: full 512-token recurrence AND exact last-128-anchor recurrence
    std::vector<float> ref_full((size_t)state_elems, 0.0f);
    std::vector<float> ref_w128((size_t)state_elems, 0.0f);
    const int start_w = total_steps - window_w;
    for (int t = 0; t < total_steps; ++t) {
        for (int h = 0; h < nh_v; ++h) {
            int kg = h / gf;
            float alpha = h_alpha[(size_t)t * nh_v + h];
            float beta  = h_beta[(size_t)t * nh_v + h];
            const half* kt = h_k.data() + ((size_t)t * nh_k + kg) * dk;
            const half* vt = h_v.data() + ((size_t)t * nh_v + h) * dv;
            float* S_full = ref_full.data() + (size_t)h * dk * dv;
            float* S_w128 = ref_w128.data() + (size_t)h * dk * dv;
            for (int j = 0; j < dv; ++j) {
                float vv = f16_to_f32(vt[j]);
                float vp_f = 0.0f;
                for (int i = 0; i < dk; ++i) {
                    float ki = f16_to_f32(kt[i]);
                    S_full[(size_t)i * dv + j] *= alpha;
                    vp_f += S_full[(size_t)i * dv + j] * ki;
                }
                float df = beta * (vv - vp_f);
                for (int i = 0; i < dk; ++i) {
                    S_full[(size_t)i * dv + j] += f16_to_f32(kt[i]) * df;
                }
                if (t >= start_w) {
                    float vp_w = 0.0f;
                    for (int i = 0; i < dk; ++i) {
                        float ki = f16_to_f32(kt[i]);
                        S_w128[(size_t)i * dv + j] *= alpha;
                        vp_w += S_w128[(size_t)i * dv + j] * ki;
                    }
                    float dw = beta * (vv - vp_w);
                    for (int i = 0; i < dk; ++i) {
                        S_w128[(size_t)i * dv + j] += f16_to_f32(kt[i]) * dw;
                    }
                }
            }
        }
    }

    half *d_k = nullptr, *d_v = nullptr, *d_state = nullptr;
    float *d_alpha = nullptr, *d_beta = nullptr;
    const size_t k_w_elems = (size_t)window_w * nh_k * dk;
    const size_t v_w_elems = (size_t)window_w * nh_v * dv;
    const size_t ab_w_elems = (size_t)window_w * nh_v;

    CUDA_CHECK(cudaMalloc(&d_k, k_w_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, v_w_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_alpha, ab_w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, ab_w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, (size_t)state_elems * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_k, h_k.data() + (size_t)start_w * nh_k * dk, k_w_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data() + (size_t)start_w * nh_v * dv, v_w_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha.data() + (size_t)start_w * nh_v, ab_w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data() + (size_t)start_w * nh_v, ab_w_elems * sizeof(float), cudaMemcpyHostToDevice));

    // Poison state_out to prove kernel zero-initializes it
    CUDA_CHECK(cudaMemset(d_state, 0x3C, (size_t)state_elems * sizeof(half)));

    ES_CHECK((es_status_t)es_gdn_suffix_replay_f16(
        nullptr, d_k, d_v, d_alpha, d_beta, d_state,
        window_w, nh_v, nh_k, dk, dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_state((size_t)state_elems);
    CUDA_CHECK(cudaMemcpy(got_state.data(), d_state, (size_t)state_elems * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats e_exact = compute_err_f16(got_state.data(), ref_w128.data(), (size_t)state_elems);
    ErrStats e_full  = compute_err_f16(got_state.data(), ref_full.data(), (size_t)state_elems);

    const int wu = std::max(args.warmup, 5);
    const int it = std::max(args.iters, 20);
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_gdn_suffix_replay_f16(
            nullptr, d_k, d_v, d_alpha, d_beta, d_state,
            window_w, nh_v, nh_k, dk, dv, nullptr));
    }, wu, it);

    double bytes = (double)(k_w_elems * sizeof(half) + v_w_elems * sizeof(half)
                          + 2 * ab_w_elems * sizeof(float) + (size_t)state_elems * sizeof(half));
    report_case("gdn_suffix_replay_w128_exact", (e_exact.rel_l2 < 2.0e-3f),
                e_exact.max_abs, e_exact.rel_l2, us, bytes, 0.0, fails);
    report_case("gdn_suffix_replay_w128_vs_512", (e_full.rel_l2 < 5.0e-2f),
                e_full.max_abs, e_full.rel_l2, us, bytes, 0.0, fails);
    std::printf("  [SuffixReplay W=%d vs full T=%d, vh=%d d=%d] rel_l2_vs_512=%.4e, rel_l2_vs_w128=%.4e, latency=%.2f us\n",
                window_w, total_steps, nh_v, dk, e_full.rel_l2, e_exact.rel_l2, us);

    CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_alpha)); CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_state));
}

void run_gdn_unwrite_tests(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x04321u);
    const int32_t total_steps = 64;
    const int32_t del_start = 10;
    const int32_t rank = 4; // 4-token record at steps 10..13
    const int32_t nh_v = 48, nh_k = 16, dk = 128, dv = 128;
    const int32_t gf = nh_v / nh_k;
    const int64_t state_elems = (int64_t)nh_v * dk * dv;

    std::vector<half> h_k((size_t)total_steps * nh_k * dk);
    std::vector<half> h_v((size_t)total_steps * nh_v * dv);
    std::vector<float> h_alpha((size_t)total_steps);
    std::vector<float> h_beta((size_t)total_steps);

    for (int t = 0; t < total_steps; ++t) {
        for (int kg = 0; kg < nh_k; ++kg) {
            std::vector<float> tmp((size_t)dk);
            float n2 = 0.0f;
            for (int i = 0; i < dk; ++i) {
                tmp[i] = rng.next_f32(-1.0f, 1.0f);
                n2 += tmp[i] * tmp[i];
            }
            float inv = 1.0f / std::sqrt(n2 + 1e-6f);
            for (int i = 0; i < dk; ++i) {
                h_k[((size_t)t * nh_k + kg) * dk + i] = f32_to_f16(tmp[i] * inv);
            }
        }
        for (int h = 0; h < nh_v; ++h) {
            for (int j = 0; j < dv; ++j) {
                h_v[((size_t)t * nh_v + h) * dv + j] = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
            }
        }
        // Inserted 4-token record uses alpha=1.0 (pure associative write); other steps use alpha in [0.92, 0.98]
        h_alpha[t] = (t >= del_start && t < del_start + rank) ? 1.0f : rng.next_f32(0.92f, 0.98f);
        h_beta[t]  = rng.next_f32(0.15f, 0.50f);
    }

    // Run full 64-token sequence and capture rank-4 excision factors (U0, V) at steps 10..13,
    // and simultaneously run exact omitted-record sequence (steps 0..9, 14..63).
    std::vector<float> s_full((size_t)state_elems, 0.0f);
    std::vector<float> s_omit((size_t)state_elems, 0.0f);
    std::vector<float> h_U((size_t)nh_v * dk * rank, 0.0f);
    std::vector<float> h_V((size_t)nh_v * dv * rank, 0.0f);

    for (int t = 0; t < total_steps; ++t) {
        float alpha = h_alpha[t];
        float beta  = h_beta[t];
        const bool is_del = (t >= del_start && t < del_start + rank);
        const int r_idx = t - del_start;

        for (int h = 0; h < nh_v; ++h) {
            int kg = h / gf;
            const half* kt = h_k.data() + ((size_t)t * nh_k + kg) * dk;
            const half* vt = h_v.data() + ((size_t)t * nh_v + h) * dv;
            float* Sf = s_full.data() + (size_t)h * dk * dv;
            float* So = s_omit.data() + (size_t)h * dk * dv;

            if (is_del) {
                for (int i = 0; i < dk; ++i) {
                    h_U[((size_t)h * dk + i) * rank + r_idx] = -f16_to_f32(kt[i]);
                }
            }

            for (int j = 0; j < dv; ++j) {
                float vv = f16_to_f32(vt[j]);
                float vp_f = 0.0f;
                for (int i = 0; i < dk; ++i) {
                    float ki = f16_to_f32(kt[i]);
                    Sf[(size_t)i * dv + j] *= alpha;
                    vp_f += Sf[(size_t)i * dv + j] * ki;
                }
                float df = beta * (vv - vp_f);
                for (int i = 0; i < dk; ++i) {
                    Sf[(size_t)i * dv + j] += f16_to_f32(kt[i]) * df;
                }
                if (is_del) {
                    h_V[((size_t)h * dv + j) * rank + r_idx] = df;
                } else {
                    float vp_o = 0.0f;
                    for (int i = 0; i < dk; ++i) {
                        float ki = f16_to_f32(kt[i]);
                        So[(size_t)i * dv + j] *= alpha;
                        vp_o += So[(size_t)i * dv + j] * ki;
                    }
                    float do_val = beta * (vv - vp_o);
                    for (int i = 0; i < dk; ++i) {
                        So[(size_t)i * dv + j] += f16_to_f32(kt[i]) * do_val;
                    }
                }
            }
        }
    }

    std::vector<half> h_state_f16((size_t)state_elems);
    for (int64_t i = 0; i < state_elems; ++i) h_state_f16[i] = f32_to_f16(s_full[i]);

    half *d_state = nullptr, *d_k_all = nullptr;
    float *d_U = nullptr, *d_V = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state, (size_t)state_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_all, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_U, h_U.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_state, h_state_f16.data(), (size_t)state_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_all, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_U, h_U.data(), h_U.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Track rank-4 U across steps 14..63 on GPU
    for (int t = del_start + rank; t < total_steps; ++t) {
        ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(
            d_U, d_k_all + (size_t)t * nh_k * dk, h_alpha[t], h_beta[t],
            nh_v, nh_k, dk, rank, nullptr));
    }
    // Apply S <- S + U * V^T in-place
    ES_CHECK((es_status_t)es_gdn_unwrite_apply_f16(
        d_state, d_U, d_V, nh_v, dk, dv, rank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_state((size_t)state_elems);
    CUDA_CHECK(cudaMemcpy(got_state.data(), d_state, (size_t)state_elems * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats e_unw = compute_err_f16(got_state.data(), s_omit.data(), (size_t)state_elems);
    ErrStats e_before = compute_err_f16(h_state_f16.data(), s_omit.data(), (size_t)state_elems);

    const int wu = std::max(args.warmup, 5);
    const int it = std::max(args.iters, 20);
    CudaTimer timer;
    float us_track = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(
            d_U, d_k_all, 0.95f, 0.3f, nh_v, nh_k, dk, rank, nullptr));
    }, wu, it);
    float us_apply = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_gdn_unwrite_apply_f16(
            d_state, d_U, d_V, nh_v, dk, dv, rank, nullptr));
    }, wu, it);

    double apply_bytes = (double)((size_t)state_elems * 2 * sizeof(half) + (h_U.size() + h_V.size()) * sizeof(float));
    report_case("gdn_unwrite_r4_t64_excise", (e_unw.rel_l2 < 1.0e-3f),
                e_unw.max_abs, e_unw.rel_l2, us_apply, apply_bytes, 0.0, fails);
    std::printf("  [Unwrite rank=%d T=%d vh=%d] before_excise=%.4e -> after_excise=%.4e | track=%.2f us/tok, apply=%.2f us\n",
                rank, total_steps, nh_v, e_before.rel_l2, e_unw.rel_l2, us_track, us_apply);

    CUDA_CHECK(cudaFree(d_state)); CUDA_CHECK(cudaFree(d_k_all));
    CUDA_CHECK(cudaFree(d_U));     CUDA_CHECK(cudaFree(d_V));
}


void run_gdn_v2_decode_pdl_f16_i8_dequant(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x18DEu);
    const int32_t bsz = 1;
    const int32_t num_k_heads = 4, head_k_dim = 128;
    const int32_t num_v_heads = 8, head_v_dim = 128;
    const int32_t gf = num_v_heads / num_k_heads;
    const int32_t num_layers = 1, slots = 1, layer_idx = 0;
    const int32_t width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_elems = (int64_t)width * 4;
    const int32_t num_rows = num_v_heads * head_k_dim;
    const int64_t ssm_elems = (int64_t)num_rows * head_v_dim;
    constexpr int32_t kGrp = 64;
    const int32_t groups_per_row = head_v_dim / kGrp;
    const int64_t total_groups = (int64_t)num_rows * groups_per_row;

    std::vector<float> h_ssm_orig((size_t)ssm_elems);
    fill_rand_f32(h_ssm_orig, rng, -0.35f, 0.35f);

    std::vector<int8_t> h_ssm_i8((size_t)ssm_elems);
    std::vector<half> h_sc_f16((size_t)total_groups);
    std::vector<float> h_deq_ref((size_t)ssm_elems);
    for (int64_t g = 0; g < total_groups; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < kGrp; ++i) {
            amax = std::max(amax, std::fabs(h_ssm_orig[(size_t)(g * kGrp + i)]));
        }
        float sc_f = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f / 127.0f;
        half sc_h = f32_to_f16(sc_f);
        h_sc_f16[(size_t)g] = sc_h;
        float sc = f16_to_f32(sc_h);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int i = 0; i < kGrp; ++i) {
            int q = (int)std::lrint(h_ssm_orig[(size_t)(g * kGrp + i)] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            h_ssm_i8[(size_t)(g * kGrp + i)] = (int8_t)q;
            h_deq_ref[(size_t)(g * kGrp + i)] = (float)q * sc;
        }
    }

    int8_t* d_i8 = nullptr;
    half *d_sc = nullptr, *d_ssm_f16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_i8, (size_t)ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, (size_t)total_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_f16, (size_t)ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_i8, h_ssm_i8.data(), (size_t)ssm_elems * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc_f16.data(), (size_t)total_groups * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us_deq = timer.measure_us([&]() {
        ES_CHECK(es_gdn_state_i8_dequant_f16(d_i8, d_sc, d_ssm_f16, num_rows, head_v_dim, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> got_f16((size_t)ssm_elems);
    CUDA_CHECK(cudaMemcpy(got_f16.data(), d_ssm_f16, (size_t)ssm_elems * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_deq = compute_err_f16(got_f16.data(), h_deq_ref.data(), (size_t)ssm_elems);
    ErrStats e_orig = compute_err_f16(got_f16.data(), h_ssm_orig.data(), (size_t)ssm_elems);

    // Run 1-step PDL f16state decode on the dequantized state and verify vs CPU reference.
    std::vector<half> h_qkv((size_t)width), h_cw((size_t)width * 4), h_cb((size_t)width), h_conv0((size_t)conv_elems);
    std::vector<half> h_a((size_t)num_v_heads), h_b((size_t)num_v_heads);
    std::vector<float> h_Alog((size_t)num_v_heads), h_dt((size_t)num_v_heads);
    fill_rand_f16(h_qkv, rng, -0.5f, 0.5f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    std::vector<half> ref_conv = h_conv0;
    std::vector<float> ref_ssm((size_t)ssm_elems);
    for (int64_t i = 0; i < ssm_elems; ++i) ref_ssm[(size_t)i] = f16_to_f32(got_f16[(size_t)i]);
    std::vector<float> ref_out;
    ref_gdn_step_seq(h_qkv, h_cw, h_cb, ref_conv, ref_ssm, h_a, h_b, h_Alog, h_dt, 1,
                     num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, ref_out);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_bconv = nullptr;
    half *d_sconv = nullptr, *d_sssm = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sssm, (size_t)ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_v_heads * head_v_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_step_v2_f16state(
        d_qkv, d_cw, d_cb, d_bconv, d_ssm_f16, d_sconv, d_sssm,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, 1, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_layers, slots, gf, layer_idx, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out((size_t)num_v_heads * head_v_dim);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_out = compute_err_f16(got_out.data(), ref_out.data(), got_out.size());

    bool pass = (e_deq.max_abs < 1.0e-3f) && (e_orig.rel_l2 < 1.5e-2f) &&
                (e_out.rel_l2 < 1.5e-2f) && (e_out.max_abs < 2.5e-2f);
    double bytes = (double)ssm_elems * 3.0 + (double)total_groups * 2.0;
    report_case("gdn_v2_decode_pdl_f16_i8_dequant", pass,
                std::max(e_deq.max_abs, e_out.max_abs), std::max(e_orig.rel_l2, e_out.rel_l2),
                us_deq, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_i8));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_ssm_f16));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv));
    CUDA_CHECK(cudaFree(d_sconv));
    CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_slots));
}

void run_gdn_staged_verify_commit(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x57A9u);
    const int32_t bsz = 1;
    const int32_t num_k_heads = 4, head_k_dim = 128;
    const int32_t num_v_heads = 8, head_v_dim = 128;
    const int32_t gf = num_v_heads / num_k_heads;
    const int32_t num_layers = 2;
    const int32_t slots = 1;
    const int32_t target_slot = 0;
    const int32_t verify_seqlen = 4;
    const int32_t commit_step_idx = 1;  // commit after 2 tokens (0, 1)
    const int32_t width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    const int64_t total_base_conv = (int64_t)num_layers * slots * conv_elems;
    const int64_t total_base_ssm = (int64_t)num_layers * slots * ssm_elems;
    const int64_t step_conv_stride = (int64_t)num_layers * slots * conv_elems;
    const int64_t step_ssm_stride = (int64_t)num_layers * slots * ssm_elems;

    std::vector<half> h_qkv((size_t)verify_seqlen * width);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_a((size_t)verify_seqlen * num_v_heads), h_b((size_t)verify_seqlen * num_v_heads);
    std::vector<float> h_Alog((size_t)num_v_heads), h_dt((size_t)num_v_heads);
    std::vector<half> h_bconv0((size_t)total_base_conv);
    std::vector<half> h_bssm0((size_t)total_base_ssm);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);
    fill_rand_f16(h_bconv0, rng, -0.3f, 0.3f);
    fill_rand_f16(h_bssm0, rng, -0.1f, 0.1f);

    // Build CPU references for each layer at target_slot after commit_step_idx+1 tokens.
    std::vector<std::vector<half>> ref_conv_l((size_t)num_layers);
    std::vector<std::vector<float>> ref_ssm_l((size_t)num_layers);
    for (int l = 0; l < num_layers; ++l) {
        size_t coff = (size_t)((l * slots + target_slot) * conv_elems);
        size_t soff = (size_t)((l * slots + target_slot) * ssm_elems);
        ref_conv_l[l].assign(h_bconv0.begin() + coff, h_bconv0.begin() + coff + conv_elems);
        ref_ssm_l[l].resize((size_t)ssm_elems);
        for (int64_t i = 0; i < ssm_elems; ++i) ref_ssm_l[l][(size_t)i] = f16_to_f32(h_bssm0[soff + (size_t)i]);
        std::vector<float> dummy_out;
        ref_gdn_step_seq(h_qkv, h_cw, h_cb, ref_conv_l[l], ref_ssm_l[l],
                         h_a, h_b, h_Alog, h_dt, commit_step_idx + 1,
                         num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, dummy_out);
    }

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bconv = nullptr, *d_bssm = nullptr, *d_sconv = nullptr, *d_sssm = nullptr;
    half *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)total_base_conv * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm, (size_t)total_base_ssm * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)verify_seqlen * (size_t)step_conv_stride * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sssm, (size_t)verify_seqlen * (size_t)step_ssm_stride * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)verify_seqlen * num_v_heads * head_v_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv, h_bconv0.data(), (size_t)total_base_conv * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bssm, h_bssm0.data(), (size_t)total_base_ssm * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &target_slot, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Phase 1: Staged verify across both layers (base must remain untouched -> rollback safety).
    for (int l = 0; l < num_layers; ++l) {
        ES_CHECK(es_gdn_step_v2_f16state_ckpt(
            d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
            d_a, d_b, d_Alog, d_dt, d_slots, d_out,
            bsz, verify_seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            num_layers, slots, gf, l, 1, step_conv_stride, step_ssm_stride, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> chk_bconv((size_t)total_base_conv), chk_bssm((size_t)total_base_ssm);
    CUDA_CHECK(cudaMemcpy(chk_bconv.data(), d_bconv, (size_t)total_base_conv * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(chk_bssm.data(), d_bssm, (size_t)total_base_ssm * sizeof(half), cudaMemcpyDeviceToHost));
    bool rollback_clean = (std::memcmp(chk_bconv.data(), h_bconv0.data(), (size_t)total_base_conv * sizeof(half)) == 0) &&
                          (std::memcmp(chk_bssm.data(), h_bssm0.data(), (size_t)total_base_ssm * sizeof(half)) == 0);

    // Phase 2: Commit step_idx=1 across all layers for target_slot.
    CudaTimer timer;
    float us_commit = timer.measure_us([&]() {
        ES_CHECK(es_gdn_commit_step_all_f16state(
            d_bconv, d_bssm, d_sconv, d_sssm,
            commit_step_idx, target_slot, slots,
            step_conv_stride, step_ssm_stride, conv_elems, ssm_elems, num_layers, nullptr));
    }, args.warmup, args.iters);

    CUDA_CHECK(cudaMemcpy(chk_bconv.data(), d_bconv, (size_t)total_base_conv * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(chk_bssm.data(), d_bssm, (size_t)total_base_ssm * sizeof(half), cudaMemcpyDeviceToHost));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    for (int l = 0; l < num_layers; ++l) {
        size_t coff1 = (size_t)((l * slots + target_slot) * conv_elems);
        size_t soff1 = (size_t)((l * slots + target_slot) * ssm_elems);
        std::vector<float> ref_cf((size_t)conv_elems);
        for (int64_t i = 0; i < conv_elems; ++i) ref_cf[(size_t)i] = f16_to_f32(ref_conv_l[l][(size_t)i]);
        ErrStats ec = compute_err_f16(&chk_bconv[coff1], ref_cf.data(), (size_t)conv_elems);
        ErrStats es = compute_err_f16(&chk_bssm[soff1], ref_ssm_l[l].data(), (size_t)ssm_elems);
        worst_abs = std::max(worst_abs, std::max(ec.max_abs, es.max_abs));
        worst_rel = std::max(worst_rel, std::max(ec.rel_l2, es.rel_l2));
    }

    bool pass = rollback_clean && (worst_rel < 2.0e-2f) && (worst_abs < 2.5e-2f);
    double bytes = (double)num_layers * (double)(conv_elems + ssm_elems) * 4.0;
    report_case("gdn_staged_verify_commit", pass, worst_abs, worst_rel, us_commit, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_sconv)); CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_slots));
}

void run_gdn_gr_mix_determinism_and_nan_poison(int& fails) {
    constexpr int kRuns = 10;
    bool ok = true;
    float max_xerr = 0.0f;

    auto poison_f16 = [&](half* d_ptr, size_t n, bool verify_landed) -> bool {
        std::vector<uint16_t> h_nan(n, 0x7E00u);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        half probe;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(half), cudaMemcpyDeviceToHost));
        return std::isnan(f16_to_f32(probe));
    };
    auto poison_f32 = [&](float* d_ptr, size_t n, bool verify_landed) -> bool {
        uint32_t nan_bits = 0x7FC00000u;
        float nan_f = 0.0f;
        std::memcpy(&nan_f, &nan_bits, sizeof(nan_f));
        std::vector<float> h_nan(n, nan_f);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        float probe = 0.0f;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(float), cudaMemcpyDeviceToHost));
        return std::isnan(probe);
    };
    auto has_nan_or_inf_f16 = [&](const std::vector<half>& v) -> bool {
        for (half h : v) {
            float f = f16_to_f32(h);
            if (std::isnan(f) || std::isinf(f)) return true;
        }
        return false;
    };
    auto has_nan_or_inf_f32 = [&](const std::vector<float>& v) -> bool {
        for (float f : v) {
            if (std::isnan(f) || std::isinf(f)) return true;
        }
        return false;
    };

    // 1. es_gr_mix_f32: rows=1 and rows=4 10-run bit-exact determinism + NaN poison + cross-row equivalence
    {
        Xorshift32 rng(0xDE7E02u);
        const int32_t hidden_dim = 1024;
        const int32_t hc_mult = 4;
        const int32_t lowrank = 256;
        const int32_t k_dim = hc_mult * hidden_dim;
        const float eps = 1e-6f;
        const int32_t rows4 = 4;

        std::vector<float> h_streams((size_t)rows4 * k_dim);
        std::vector<half> h_nw((size_t)k_dim);
        std::vector<half> h_down((size_t)lowrank * k_dim);
        std::vector<half> h_up((size_t)k_dim * lowrank);
        std::vector<half> h_inj((size_t)hc_mult * k_dim);
        fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
        fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
        fill_rand_f16(h_down, rng, -0.12f, 0.12f);
        fill_rand_f16(h_up, rng, -0.12f, 0.12f);
        fill_rand_f16(h_inj, rng, -0.12f, 0.12f);

        float *d_streams = nullptr, *d_post = nullptr, *d_dots = nullptr;
        half *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr, *d_mix = nullptr;
        CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_post, (size_t)rows4 * hc_mult * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mix, (size_t)rows4 * hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dots, (size_t)rows4 * (lowrank + hc_mult) * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

        std::vector<half> ref_mix_r4((size_t)rows4 * hidden_dim);
        std::vector<float> ref_post_r4((size_t)rows4 * hc_mult);

        const int32_t row_cases[2] = {1, 4};
        for (int ci = 0; ci < 2; ++ci) {
            const int32_t rows = row_cases[ci];
            std::vector<half> ref_m((size_t)rows * hidden_dim), cur_m((size_t)rows * hidden_dim);
            std::vector<float> ref_p((size_t)rows * hc_mult), cur_p((size_t)rows * hc_mult);
            for (int run = 0; run < kRuns; ++run) {
                if (!poison_f32(d_post, (size_t)rows * hc_mult, run == 0)) ok = false;
                if (!poison_f16(d_mix, (size_t)rows * hidden_dim, run == 0)) ok = false;
                if (!poison_f32(d_dots, (size_t)rows * (lowrank + hc_mult), run == 0)) ok = false;
                ES_CHECK(es_gr_mix_f32(d_streams, d_nw, d_down, d_up, d_inj, eps,
                                       d_post, d_mix, d_dots, rows, hidden_dim, hc_mult, lowrank, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(cur_m.data(), d_mix, cur_m.size() * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(cur_p.data(), d_post, cur_p.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (has_nan_or_inf_f16(cur_m) || has_nan_or_inf_f32(cur_p)) ok = false;
                if (run == 0) {
                    ref_m = cur_m;
                    ref_p = cur_p;
                } else if (std::memcmp(cur_m.data(), ref_m.data(), cur_m.size() * sizeof(half)) != 0 ||
                           std::memcmp(cur_p.data(), ref_p.data(), cur_p.size() * sizeof(float)) != 0) {
                    ok = false;
                }
            }
            if (rows == 4) {
                ref_mix_r4 = ref_m;
                ref_post_r4 = ref_p;
            }
        }

        // Cross-path equivalence: rows=4 matches 4 separate rows=1 calls per row
        for (int32_t r = 0; r < rows4; ++r) {
            if (!poison_f32(d_post, (size_t)hc_mult, false)) ok = false;
            if (!poison_f16(d_mix, (size_t)hidden_dim, false)) ok = false;
            if (!poison_f32(d_dots, (size_t)(lowrank + hc_mult), false)) ok = false;
            ES_CHECK(es_gr_mix_f32(d_streams + (size_t)r * k_dim, d_nw, d_down, d_up, d_inj, eps,
                                   d_post, d_mix, d_dots, 1, hidden_dim, hc_mult, lowrank, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> got_m((size_t)hidden_dim);
            std::vector<float> got_p((size_t)hc_mult);
            CUDA_CHECK(cudaMemcpy(got_m.data(), d_mix, got_m.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_p.data(), d_post, got_p.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int32_t d = 0; d < hidden_dim; ++d) {
                float diff = std::fabs(f16_to_f32(got_m[d]) - f16_to_f32(ref_mix_r4[(size_t)r * hidden_dim + d]));
                max_xerr = std::max(max_xerr, diff);
            }
            for (int32_t h = 0; h < hc_mult; ++h) {
                float diff = std::fabs(got_p[h] - ref_post_r4[(size_t)r * hc_mult + h]);
                max_xerr = std::max(max_xerr, diff);
            }
        }
        if (max_xerr > 5.0e-3f) ok = false;

        CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_nw));
        CUDA_CHECK(cudaFree(d_down));    CUDA_CHECK(cudaFree(d_up));
        CUDA_CHECK(cudaFree(d_inj));     CUDA_CHECK(cudaFree(d_post));
        CUDA_CHECK(cudaFree(d_mix));     CUDA_CHECK(cudaFree(d_dots));
    }

    // 2. es_gdn_step_v2 (FP32 state) and es_gdn_step_v2_f16state (FP16 state): 10-run determinism + NaN poison
    {
        Xorshift32 rng(0xDE7E03u);
        const int32_t bsz = 1, seqlen = 1;
        const int32_t num_k_heads = 4, head_k_dim = 128;
        const int32_t num_v_heads = 8, head_v_dim = 128;
        const int32_t gf = num_v_heads / num_k_heads;
        const int32_t num_layers = 1, slots = 1, layer_idx = 0;
        const int32_t width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
        const int64_t conv_elems = (int64_t)width * 4;
        const int64_t ssm_elems = (int64_t)num_v_heads * head_k_dim * head_v_dim;

        std::vector<half> h_qkv((size_t)width), h_cw((size_t)width * 4), h_cb((size_t)width);
        std::vector<half> h_conv0((size_t)conv_elems), h_a((size_t)num_v_heads), h_b((size_t)num_v_heads);
        std::vector<float> h_Alog((size_t)num_v_heads), h_dt((size_t)num_v_heads);
        std::vector<float> h_ssm0_f32((size_t)ssm_elems);
        std::vector<half> h_ssm0_f16((size_t)ssm_elems);
        fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
        fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
        fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
        fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
        fill_rand_f16(h_a, rng, -0.5f, 0.5f);
        fill_rand_f16(h_b, rng, -0.5f, 0.5f);
        fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
        fill_rand_f32(h_dt, rng, -0.5f, 0.5f);
        fill_rand_f32(h_ssm0_f32, rng, -0.2f, 0.2f);
        for (int64_t i = 0; i < ssm_elems; ++i) h_ssm0_f16[(size_t)i] = f32_to_f16(h_ssm0_f32[(size_t)i]);

        half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_bconv = nullptr, *d_sconv = nullptr;
        half *d_bssm16 = nullptr, *d_sssm16 = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
        float *d_bssm32 = nullptr, *d_sssm32 = nullptr, *d_Alog = nullptr, *d_dt = nullptr;
        int32_t* d_slots = nullptr;

        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)conv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)conv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bssm32, (size_t)ssm_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sssm32, (size_t)ssm_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bssm16, (size_t)ssm_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sssm16, (size_t)ssm_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_v_heads * head_v_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

        int32_t h_slot0 = 0;
        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

        // 2a. es_gdn_step_v2 (FP32 SSM state)
        std::vector<half> ref_out32((size_t)num_v_heads * head_v_dim), cur_out((size_t)num_v_heads * head_v_dim);
        std::vector<half> ref_conv32((size_t)conv_elems), cur_conv((size_t)conv_elems);
        std::vector<float> ref_ssm32((size_t)ssm_elems), cur_ssm32((size_t)ssm_elems);
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bssm32, h_ssm0_f32.data(), (size_t)ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
            if (!poison_f16(d_out, cur_out.size(), run == 0)) ok = false;
            ES_CHECK(es_gdn_step_v2(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm32, d_sconv, d_sssm32,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                num_layers, slots, gf, layer_idx, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_out.data(), d_out, cur_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_conv.data(), d_bconv, cur_conv.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_ssm32.data(), d_bssm32, cur_ssm32.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (has_nan_or_inf_f16(cur_out) || has_nan_or_inf_f16(cur_conv) || has_nan_or_inf_f32(cur_ssm32)) ok = false;
            if (run == 0) {
                ref_out32 = cur_out;
                ref_conv32 = cur_conv;
                ref_ssm32 = cur_ssm32;
            } else if (std::memcmp(cur_out.data(), ref_out32.data(), cur_out.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_conv.data(), ref_conv32.data(), cur_conv.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_ssm32.data(), ref_ssm32.data(), cur_ssm32.size() * sizeof(float)) != 0) {
                ok = false;
            }
        }

        // 2b. es_gdn_step_v2_f16state (FP16 SSM state)
        std::vector<half> ref_out16((size_t)num_v_heads * head_v_dim), ref_conv16((size_t)conv_elems);
        std::vector<half> ref_ssm16((size_t)ssm_elems), cur_ssm16((size_t)ssm_elems);
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bssm16, h_ssm0_f16.data(), (size_t)ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
            if (!poison_f16(d_out, cur_out.size(), run == 0)) ok = false;
            ES_CHECK(es_gdn_step_v2_f16state(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm16, d_sconv, d_sssm16,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                num_layers, slots, gf, layer_idx, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_out.data(), d_out, cur_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_conv.data(), d_bconv, cur_conv.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_ssm16.data(), d_bssm16, cur_ssm16.size() * sizeof(half), cudaMemcpyDeviceToHost));
            if (has_nan_or_inf_f16(cur_out) || has_nan_or_inf_f16(cur_conv) || has_nan_or_inf_f16(cur_ssm16)) ok = false;
            if (run == 0) {
                ref_out16 = cur_out;
                ref_conv16 = cur_conv;
                ref_ssm16 = cur_ssm16;
            } else if (std::memcmp(cur_out.data(), ref_out16.data(), cur_out.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_conv.data(), ref_conv16.data(), cur_conv.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_ssm16.data(), ref_ssm16.data(), cur_ssm16.size() * sizeof(half)) != 0) {
                ok = false;
            }
        }

        CUDA_CHECK(cudaFree(d_qkv));
        CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_cb));
        CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_sconv));
        CUDA_CHECK(cudaFree(d_bssm32)); CUDA_CHECK(cudaFree(d_sssm32));
        CUDA_CHECK(cudaFree(d_bssm16)); CUDA_CHECK(cudaFree(d_sssm16));
        CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_slots));
    }

    report_case("gdn_gr_mix_determinism_and_nan_poison", ok, max_xerr, 0.0f, 0.0f, 0.0, 0.0, fails);
}



void run_gdn_v2_law33_sabotage_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);
    const int32_t kh = 16, vh = 48, d = 128, gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const size_t conv_n = (size_t)width * 4;
    const size_t ssm_n = (size_t)vh * d * d;
    const size_t out_n = (size_t)vh * d;
    Xorshift32 rng(0x22EE55u);
    std::vector<half> h_qkv(width), h_cw(conv_n), h_cb(width), h_a(vh), h_b(vh), h_conv0(conv_n);
    std::vector<float> h_A(vh), h_dt(vh), h_ssm0(ssm_n);
    fill_rand_f16(h_qkv, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.4f, 0.4f);
    fill_rand_f16(h_b, rng, -0.4f, 0.4f);
    fill_rand_f16(h_conv0, rng, -0.2f, 0.2f);
    fill_rand_f32(h_A, rng, -1.5f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0, rng, -0.1f, 0.1f);

    law33::GuardedBuf<half> g_qkv(width), g_cw(conv_n), g_cb(width), g_a(vh), g_b(vh), g_conv(conv_n);
    law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_ssm(ssm_n);
    law33::GuardedBuf<half> g_out(out_n), g_out_sab(out_n);
    law33::GuardedBuf<int32_t> g_slots(1);
    g_qkv.upload(h_qkv);
    g_cw.upload(h_cw);
    g_cb.upload(h_cb);
    g_a.upload(h_a);
    g_b.upload(h_b);
    g_A.upload(h_A);
    g_dt.upload(h_dt);
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    g_slots.upload(std::vector<int32_t>{0});
    g_out.poison_and_verify(1); g_out_sab.poison_and_verify(2);

    ES_CHECK(es_gdn_step_v2(
        g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_conv.ptr(), g_ssm.ptr(), nullptr, nullptr,
        g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_slots.cptr(), g_out.ptr(),
        1, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ref = g_out.download();
    bool fin_ok = true;
    for (half h : ref) if (!std::isfinite(f16_to_f32(h))) { fin_ok = false; break; }
    bool can_ok = g_out.verify_canaries("v2_out") && g_ssm.verify_canaries("v2_ssm");

    // Negative-control sabotage arm: perturb qkv and verify step output diverges.
    std::vector<half> h_qkv_sab = h_qkv;
    for (size_t i = 0; i < h_qkv_sab.size(); ++i) h_qkv_sab[i] = f32_to_f16(f16_to_f32(h_qkv[i]) * -2.0f + 0.5f);
    g_qkv.upload(h_qkv_sab);
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    ES_CHECK(es_gdn_step_v2(
        g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_conv.ptr(), g_ssm.ptr(), nullptr, nullptr,
        g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_slots.cptr(), g_out_sab.ptr(),
        1, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto sab = g_out_sab.download();
    float sab_diff = 0.0f;
    for (size_t i = 0; i < out_n; ++i) sab_diff = std::max(sab_diff, std::fabs(f16_to_f32(ref[i]) - f16_to_f32(sab[i])));
    bool sab_ok = (sab_diff > 1e-2f) && g_out_sab.verify_canaries("v2_out_sab");
    report_case("gdn_step_v2_sabotage_qkv_red", fin_ok && can_ok && sab_ok, sab_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    g_qkv.upload(h_qkv);
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    const double bytes_moved = static_cast<double>(
        2u * ssm_n * sizeof(float) + (2u * conv_n + (size_t)width + out_n) * sizeof(half));
    auto rm = law33::measure_roofline(3, 15, bytes_moved, [&]() {
        ES_CHECK(es_gdn_step_v2(
            g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_conv.ptr(), g_ssm.ptr(), nullptr, nullptr,
            g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_slots.cptr(), g_out.ptr(),
            1, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    });
    law33::report_roofline("gdn_step_v2_roofline", fin_ok && can_ok,
                           fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                           "GDN v2 48-head FP32-state step R/W", fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gdn_v2_replay_unwrite (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_gdn_gr_mix_determinism_and_nan_poison(fails);
    run_gdn_v2_tests(args, fails);
    run_gdn_v2_ws_verify_case(8, args, fails);
    run_gdn_v2_ws_verify_case(15, args, fails);
    run_gdn_v2_decode_pdl_f16_i8_dequant(args, fails);
    run_gdn_staged_verify_commit(args, fails);
    run_gdn_suffix_replay_tests(args, fails);
    run_gdn_unwrite_tests(args, fails);
    run_gdn_v2_law33_sabotage_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
