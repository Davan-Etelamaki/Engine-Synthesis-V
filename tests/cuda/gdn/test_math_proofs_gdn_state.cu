// Scope: First-principles math proofs for GDN recurrence, WY equivalence, DeltaLog folding, and unwrite inversion.
// Targets: es_gdn_{chunk32_bf16_splitk_wy,deferred_replay_flush,deltalog_*,per_key_channel_decay_pdl}_f32, es_gdn_{step_v2*,unwrite_*}.
// Invariants: zero-write pure decay, unit-key associative recall, WY equivalence, unwrite inversion, Law 33, sabotage, roofline.
#include "es_kernels/gdn.h"
#include "es_kernels/ops.h"
#include "test_common.cuh"
#include "exl3_ref.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline float host_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float host_softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

inline void make_identity_conv_w(std::vector<half>& cw, int width) {
    cw.assign((size_t)width * 4, f32_to_f16(0.0f));
    for (int c = 0; c < width; ++c) {
        cw[(size_t)c * 4 + 3] = f32_to_f16(1.0f);
    }
}

// ============================================================================
// 1. GDN Closed-Form State-Space Recurrence Theorems
// ============================================================================

void test_gdn_zero_write_pure_decay(const TestArgs& args, int& fails) {
    const int bsz = 1;
    const int seqlen = 4;
    const int kh = 2;
    const int vh = 4;
    const int d = 128;
    const int gf = vh / kh;
    const int num_layers = 1;
    const int slots = 1;
    const int width = 2 * kh * d + vh * d;
    const size_t conv_elems = (size_t)width * 4;
    const size_t ssm_elems = (size_t)vh * d * d;

    Xorshift32 rng(0x1100AA11u);

    std::vector<half> h_qkv((size_t)bsz * seqlen * width);
    fill_rand_f16(h_qkv, rng, -0.8f, 0.8f);

    std::vector<half> h_cw;
    make_identity_conv_w(h_cw, width);

    std::vector<half> h_a((size_t)seqlen * vh);
    std::vector<half> h_b((size_t)seqlen * vh, f32_to_f16(-20.0f));  // sigmoid(-20) ~ 2e-9 -> 0
    fill_rand_f16(h_a, rng, -1.0f, 1.0f);

    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f32(h_Alog, rng, -1.5f, -0.2f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    std::vector<float> h_ssm0_f32(ssm_elems);
    fill_rand_f32(h_ssm0_f32, rng, -0.5f, 0.5f);
    std::vector<half> h_ssm0_f16(ssm_elems);
    for (size_t i = 0; i < ssm_elems; ++i) {
        h_ssm0_f16[i] = f32_to_f16(h_ssm0_f32[i]);
    }
    std::vector<half> h_conv0(conv_elems, f32_to_f16(0.0f));

    // Exact closed-form reference: S_t = exp(sum_{u<=t} g_u) * S_0, o_t = S_t^T q_t
    auto compute_closed_form = [&](const std::vector<float>& s0,
                                   std::vector<float>& ref_ssm_final,
                                   std::vector<float>& ref_out) {
        ref_ssm_final.resize(ssm_elems);
        ref_out.assign((size_t)seqlen * vh * d, 0.0f);
        std::vector<float> cum_g((size_t)vh, 0.0f);
        const float q_scale = 1.0f / std::sqrt((float)d);

        for (int t = 0; t < seqlen; ++t) {
            const half* row = h_qkv.data() + (size_t)t * width;
            // Normalized q per k-head
            std::vector<float> qn((size_t)kh * d, 0.0f);
            for (int kg = 0; kg < kh; ++kg) {
                double sq = 0.0;
                for (int i = 0; i < d; ++i) {
                    float qv = host_silu(f16_to_f32(row[(size_t)kg * d + i]));
                    qn[(size_t)kg * d + i] = qv;
                    sq += (double)qv * (double)qv;
                }
                float inv = (float)(1.0 / std::sqrt(sq + 1e-6)) * q_scale;
                for (int i = 0; i < d; ++i) qn[(size_t)kg * d + i] *= inv;
            }
            for (int h = 0; h < vh; ++h) {
                float a_in = f16_to_f32(h_a[(size_t)t * vh + h]);
                float g = -std::exp(h_Alog[h]) * host_softplus(a_in + h_dt[h]);
                cum_g[h] += g;
                float decay_tot = std::exp(cum_g[h]);
                int kg = h / gf;
                for (int j = 0; j < d; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < d; ++i) {
                        float s_ij = s0[((size_t)h * d + i) * d + j] * decay_tot;
                        acc += (double)s_ij * (double)qn[(size_t)kg * d + i];
                    }
                    ref_out[((size_t)t * vh + h) * d + j] = (float)acc;
                }
            }
        }
        for (int h = 0; h < vh; ++h) {
            float decay_tot = std::exp(cum_g[h]);
            for (int i = 0; i < d * d; ++i) {
                ref_ssm_final[(size_t)h * d * d + i] = s0[(size_t)h * d * d + i] * decay_tot;
            }
        }
    };

    std::vector<float> ref_ssm_f32, ref_out_f32;
    compute_closed_form(h_ssm0_f32, ref_ssm_f32, ref_out_f32);

    std::vector<float> s0_from_f16(ssm_elems);
    for (size_t i = 0; i < ssm_elems; ++i) s0_from_f16[i] = f16_to_f32(h_ssm0_f16[i]);
    std::vector<float> ref_ssm_f16ref, ref_out_f16ref;
    compute_closed_form(s0_from_f16, ref_ssm_f16ref, ref_out_f16ref);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_conv = nullptr, *d_out = nullptr, *d_ssm_f16 = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_ssm_f32 = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_f32, ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssm_f16, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)seqlen * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    // FP32 state proof
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_f32, h_ssm0_f32.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_step_v2(
        d_qkv, d_cw, nullptr, d_conv, d_ssm_f32, nullptr, nullptr,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, seqlen, kh, d, vh, d, num_layers, slots, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_ssm_f32(ssm_elems);
    std::vector<half> got_out_f32((size_t)seqlen * vh * d);
    CUDA_CHECK(cudaMemcpy(got_ssm_f32.data(), d_ssm_f32, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_out_f32.data(), d_out, got_out_f32.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats es_s32 = compute_err_f32(got_ssm_f32.data(), ref_ssm_f32.data(), ssm_elems);
    ErrStats es_o32 = compute_err_f16(got_out_f32.data(), ref_out_f32.data(), ref_out_f32.size());

    CudaTimer timer;
    float us_f32 = 0.0f;
    if (args.bench) {
        us_f32 = timer.measure_us([&]() {
            ES_CHECK(es_gdn_step_v2(
                d_qkv, d_cw, nullptr, d_conv, d_ssm_f32, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, seqlen, kh, d, vh, d, num_layers, slots, gf, 0, 0, nullptr));
        }, args.warmup, args.iters);
    }
    bool pass_f32 = (es_s32.max_abs < 1e-4f) && (es_s32.rel_l2 < 1e-5f) &&
                    (es_o32.max_abs < 5e-3f) && (es_o32.rel_l2 < 3e-3f);
    report_case("gdn_zero_write_pure_decay_f32", pass_f32,
                std::max(es_s32.max_abs, es_o32.max_abs),
                std::max(es_s32.rel_l2, es_o32.rel_l2), us_f32, 0.0, 0.0, fails);

    // FP16 state proof
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_f16, h_ssm0_f16.data(), ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_step_v2_f16state(
        d_qkv, d_cw, nullptr, d_conv, d_ssm_f16, nullptr, nullptr,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, seqlen, kh, d, vh, d, num_layers, slots, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_ssm_f16(ssm_elems);
    std::vector<half> got_out_f16((size_t)seqlen * vh * d);
    CUDA_CHECK(cudaMemcpy(got_ssm_f16.data(), d_ssm_f16, ssm_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_out_f16.data(), d_out, got_out_f16.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats es_s16 = compute_err_f16(got_ssm_f16.data(), ref_ssm_f16ref.data(), ssm_elems);
    ErrStats es_o16 = compute_err_f16(got_out_f16.data(), ref_out_f16ref.data(), ref_out_f16ref.size());
    bool pass_f16 = (es_s16.max_abs < 5e-3f) && (es_s16.rel_l2 < 5e-3f) &&
                    (es_o16.max_abs < 5e-3f) && (es_o16.rel_l2 < 5e-3f);
    report_case("gdn_zero_write_pure_decay_f16state", pass_f16,
                std::max(es_s16.max_abs, es_o16.max_abs),
                std::max(es_s16.rel_l2, es_o16.rel_l2), 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_ssm_f32));
    CUDA_CHECK(cudaFree(d_ssm_f16));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_slots));
}

void test_gdn_unit_key_associative_memory(int& fails) {
    const int bsz = 1;
    const int kh = 2;
    const int vh = 4;
    const int d = 128;
    const int gf = vh / kh;
    const int width = 2 * kh * d + vh * d;
    const size_t conv_elems = (size_t)width * 4;
    const size_t ssm_elems = (size_t)vh * d * d;

    Xorshift32 rng(0x2200BB22u);

    std::vector<half> h_cw;
    make_identity_conv_w(h_cw, width);
    std::vector<half> h_conv0(conv_elems, f32_to_f16(0.0f));
    std::vector<float> h_ssm0(ssm_elems);
    fill_rand_f32(h_ssm0, rng, -0.5f, 0.5f);

    // Step 1: g ~ 0 (a=-20, dt=0, A_log=0), beta ~ 1 (b=+20)
    // k supported ONLY on [0, d/2), q_1 = k; orthogonal probe q_orth supported ONLY on [d/2, d).
    std::vector<half> h_qkv1((size_t)width, f32_to_f16(0.0f));
    std::vector<half> h_qkv2((size_t)width, f32_to_f16(0.0f));
    std::vector<float> k_unit((size_t)kh * d, 0.0f);
    std::vector<float> q_orth_unit((size_t)kh * d, 0.0f);
    std::vector<float> v_target((size_t)vh * d, 0.0f);

    for (int kg = 0; kg < kh; ++kg) {
        double ksq = 0.0;
        for (int i = 0; i < d / 2; ++i) {
            half raw = f32_to_f16(rng.next_f32(0.3f, 1.5f));
            h_qkv1[(size_t)kg * d + i] = raw;            // q_1 = k_1
            h_qkv1[(size_t)(kh + kg) * d + i] = raw;     // k_1
            float kv = host_silu(f16_to_f32(raw));
            k_unit[(size_t)kg * d + i] = kv;
            ksq += (double)kv * (double)kv;
        }
        float k_inv = (float)(1.0 / std::sqrt(ksq + 1e-6));
        for (int i = 0; i < d / 2; ++i) k_unit[(size_t)kg * d + i] *= k_inv;

        double osq = 0.0;
        for (int i = d / 2; i < d; ++i) {
            half raw = f32_to_f16(rng.next_f32(0.3f, 1.5f));
            h_qkv2[(size_t)kg * d + i] = raw;            // q_2 = q_orth
            h_qkv2[(size_t)(kh + kg) * d + i] = raw;     // dummy k_2 (beta=0)
            float ov = host_silu(f16_to_f32(raw));
            q_orth_unit[(size_t)kg * d + i] = ov;
            osq += (double)ov * (double)ov;
        }
        float o_inv = (float)(1.0 / std::sqrt(osq + 1e-6));
        for (int i = d / 2; i < d; ++i) q_orth_unit[(size_t)kg * d + i] *= o_inv;
    }
    for (int h = 0; h < vh; ++h) {
        for (int j = 0; j < d; ++j) {
            half raw = f32_to_f16(rng.next_f32(-1.5f, 1.5f));
            h_qkv1[(size_t)2 * kh * d + (size_t)h * d + j] = raw;
            v_target[(size_t)h * d + j] = host_silu(f16_to_f32(raw));
        }
    }

    std::vector<half> h_a_zero((size_t)vh, f32_to_f16(-20.0f));
    std::vector<half> h_b_one((size_t)vh, f32_to_f16(20.0f));
    std::vector<half> h_b_zero((size_t)vh, f32_to_f16(-20.0f));
    std::vector<float> h_Alog((size_t)vh, 0.0f);
    std::vector<float> h_dt((size_t)vh, 0.0f);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_conv = nullptr, *d_out = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_ssm = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, (size_t)width * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, (size_t)vh * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, (size_t)vh * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm, ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a_zero.data(), (size_t)vh * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b_one.data(), (size_t)vh * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm, h_ssm0.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Step 1: overwrite along k_unit
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv1.data(), (size_t)width * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_step_v2(
        d_qkv, d_cw, nullptr, d_conv, d_ssm, nullptr, nullptr,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_s1(ssm_elems);
    std::vector<half> got_o1((size_t)vh * d);
    CUDA_CHECK(cudaMemcpy(got_s1.data(), d_ssm, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_o1.data(), d_out, got_o1.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Step 2: zero-write probe with q_orth
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv2.data(), (size_t)width * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b_zero.data(), (size_t)vh * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_step_v2(
        d_qkv, d_cw, nullptr, d_conv, d_ssm, nullptr, nullptr,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_o2((size_t)vh * d);
    CUDA_CHECK(cudaMemcpy(got_o2.data(), d_out, got_o2.size() * sizeof(half), cudaMemcpyDeviceToHost));

    const float q_scale = 1.0f / std::sqrt((float)d);
    std::vector<float> retrieved_v((size_t)vh * d, 0.0f);
    std::vector<float> expected_o1((size_t)vh * d, 0.0f);
    std::vector<float> s1_qorth((size_t)vh * d, 0.0f);
    std::vector<float> s0_qorth((size_t)vh * d, 0.0f);
    std::vector<float> expected_o2((size_t)vh * d, 0.0f);

    for (int h = 0; h < vh; ++h) {
        int kg = h / gf;
        for (int j = 0; j < d; ++j) {
            double r_k = 0.0, r_o1 = 0.0, r_o0 = 0.0;
            for (int i = 0; i < d; ++i) {
                r_k  += (double)got_s1[((size_t)h * d + i) * d + j] * (double)k_unit[(size_t)kg * d + i];
                r_o1 += (double)got_s1[((size_t)h * d + i) * d + j] * (double)q_orth_unit[(size_t)kg * d + i];
                r_o0 += (double)h_ssm0[((size_t)h * d + i) * d + j] * (double)q_orth_unit[(size_t)kg * d + i];
            }
            retrieved_v[(size_t)h * d + j] = (float)r_k;
            expected_o1[(size_t)h * d + j] = v_target[(size_t)h * d + j] * q_scale;
            s1_qorth[(size_t)h * d + j] = (float)r_o1;
            s0_qorth[(size_t)h * d + j] = (float)r_o0;
            expected_o2[(size_t)h * d + j] = (float)r_o0 * q_scale;
        }
    }

    ErrStats e_ret  = compute_err_f32(retrieved_v.data(), v_target.data(), v_target.size());
    ErrStats e_o1   = compute_err_f16(got_o1.data(), expected_o1.data(), expected_o1.size());
    ErrStats e_orth = compute_err_f32(s1_qorth.data(), s0_qorth.data(), s0_qorth.size());
    ErrStats e_o2   = compute_err_f16(got_o2.data(), expected_o2.data(), expected_o2.size());

    float max_e = std::max({e_ret.max_abs, e_o1.max_abs, e_orth.max_abs, e_o2.max_abs});
    float max_r = std::max({e_ret.rel_l2, e_o1.rel_l2, e_orth.rel_l2, e_o2.rel_l2});
    bool pass = (e_ret.max_abs < 2e-4f) && (e_ret.rel_l2 < 2e-4f) &&
                (e_orth.max_abs < 2e-4f) && (e_orth.rel_l2 < 2e-4f) &&
                (e_o1.max_abs < 2e-3f) && (e_o2.max_abs < 2e-3f);
    report_case("gdn_unit_key_assoc_mem_overwrite", pass, max_e, max_r, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_ssm));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_slots));
}

void test_gdn_wy_chunk_equivalence(int seqlen, const TestArgs& args, int& fails) {
    const int bsz = 1;
    const int kh = 2;
    const int vh = 4;
    const int d = 128;
    const int gf = vh / kh;
    const int width = 2 * kh * d + vh * d;
    const size_t conv_elems = (size_t)width * 4;
    const size_t ssm_elems = (size_t)vh * d * d;

    Xorshift32 rng(0x3300CC33u ^ (uint32_t)seqlen);

    std::vector<half> h_qkv((size_t)seqlen * width);
    std::vector<half> h_cw(conv_elems), h_cb((size_t)width);
    std::vector<half> h_a((size_t)seqlen * vh), h_b((size_t)seqlen * vh);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    std::vector<half> h_conv0(conv_elems);
    std::vector<float> h_ssm0(ssm_elems);

    fill_rand_f16(h_qkv, rng, -0.5f, 0.5f);
    fill_rand_f16(h_cw, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cb, rng, -0.2f, 0.2f);
    fill_rand_f16(h_a, rng, -1.0f, 1.0f);
    fill_rand_f16(h_b, rng, -1.0f, 1.0f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0, rng, -0.2f, 0.2f);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_conv_wy = nullptr, *d_conv_seq = nullptr, *d_out_wy = nullptr, *d_out_seq = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_ssm_wy = nullptr, *d_ssm_seq = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv_wy, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_seq, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_wy, ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssm_seq, ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_wy, (size_t)seqlen * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_seq, (size_t)seqlen * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Chunked WY prefill (single call, seqlen >= 64)
    CUDA_CHECK(cudaMemcpy(d_conv_wy, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_wy, h_ssm0.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_step_v2(
        d_qkv, d_cw, d_cb, d_conv_wy, d_ssm_wy, nullptr, nullptr,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out_wy,
        bsz, seqlen, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));

    // Exact sequential 1-by-1 recurrence
    CUDA_CHECK(cudaMemcpy(d_conv_seq, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_seq, h_ssm0.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    for (int t = 0; t < seqlen; ++t) {
        ES_CHECK(es_gdn_step_v2(
            d_qkv + (size_t)t * width, d_cw, d_cb, d_conv_seq, d_ssm_seq, nullptr, nullptr,
            d_a + (size_t)t * vh, d_b + (size_t)t * vh, d_Alog, d_dt, d_slots,
            d_out_seq + (size_t)t * vh * d,
            bsz, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out_wy((size_t)seqlen * vh * d), ref_out_seq_h((size_t)seqlen * vh * d);
    std::vector<float> got_ssm_wy(ssm_elems), ref_ssm_seq(ssm_elems);
    std::vector<half> got_conv_wy(conv_elems), ref_conv_seq_h(conv_elems);

    CUDA_CHECK(cudaMemcpy(got_out_wy.data(), d_out_wy, got_out_wy.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_out_seq_h.data(), d_out_seq, ref_out_seq_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm_wy.data(), d_ssm_wy, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_ssm_seq.data(), d_ssm_seq, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_conv_wy.data(), d_conv_wy, conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_conv_seq_h.data(), d_conv_seq, conv_elems * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref_out_f(ref_out_seq_h.size()), ref_conv_f(conv_elems);
    for (size_t i = 0; i < ref_out_seq_h.size(); ++i) ref_out_f[i] = f16_to_f32(ref_out_seq_h[i]);
    for (size_t i = 0; i < conv_elems; ++i) ref_conv_f[i] = f16_to_f32(ref_conv_seq_h[i]);

    ErrStats eo = compute_err_f16(got_out_wy.data(), ref_out_f.data(), ref_out_f.size());
    ErrStats es = compute_err_f32(got_ssm_wy.data(), ref_ssm_seq.data(), ssm_elems);
    ErrStats ec = compute_err_f16(got_conv_wy.data(), ref_conv_f.data(), conv_elems);

    CudaTimer timer;
    float us = 0.0f;
    if (args.bench) {
        us = timer.measure_us([&]() {
            ES_CHECK(es_gdn_step_v2(
                d_qkv, d_cw, d_cb, d_conv_wy, d_ssm_wy, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out_wy,
                bsz, seqlen, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
        }, args.warmup, args.iters);
    }

    bool pass = (eo.rel_l2 < 1.0e-2f) && (eo.max_abs < 2.0e-2f) &&
                (es.rel_l2 < 1.0e-2f) && (es.max_abs < 2.0e-2f) &&
                (ec.max_abs == 0.0f);
    char label[64];
    std::snprintf(label, sizeof(label), "gdn_wy_chunk_equiv_T%d", seqlen);
    report_case(label, pass,
                std::max({eo.max_abs, es.max_abs, ec.max_abs}),
                std::max(eo.rel_l2, es.rel_l2), us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_conv_wy));
    CUDA_CHECK(cudaFree(d_conv_seq));
    CUDA_CHECK(cudaFree(d_ssm_wy));
    CUDA_CHECK(cudaFree(d_ssm_seq));
    CUDA_CHECK(cudaFree(d_out_wy));
    CUDA_CHECK(cudaFree(d_out_seq));
    CUDA_CHECK(cudaFree(d_slots));
}

void test_gdn_deltalog_folding(int& fails) {
    const int bsz = 1;
    const int kh = 2;
    const int vh = 4;
    const int d = 128;
    const int gf = vh / kh;
    const int num_layers = 2;
    const int max_slots = 1;
    const int window_w = 16;
    const int width = 2 * kh * d + vh * d;
    const size_t conv_elems = (size_t)width * 4;
    const size_t ssm_elems = (size_t)vh * d * d;

    Xorshift32 rng(0x4400DD44u);

    // --- Part A: Linear chain (steps = 8, 2 layers) ---
    {
        const int steps = 8;
        std::vector<half> h_qkv((size_t)steps * width);
        std::vector<half> h_cw(conv_elems), h_cb((size_t)width);
        std::vector<half> h_a((size_t)steps * vh), h_b((size_t)steps * vh);
        std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
        std::vector<half> h_conv0((size_t)num_layers * conv_elems);
        std::vector<float> h_ssm0((size_t)num_layers * ssm_elems);

        fill_rand_f16(h_qkv, rng, -0.5f, 0.5f);
        fill_rand_f16(h_cw, rng, -0.4f, 0.4f);
        fill_rand_f16(h_cb, rng, -0.2f, 0.2f);
        fill_rand_f16(h_a, rng, -1.0f, 1.0f);
        fill_rand_f16(h_b, rng, -1.0f, 1.0f);
        fill_rand_f32(h_Alog, rng, -1.8f, -0.4f);
        fill_rand_f32(h_dt, rng, -0.4f, 0.4f);
        fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
        fill_rand_f32(h_ssm0, rng, -0.2f, 0.2f);

        half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_a = nullptr, *d_b = nullptr;
        half *d_bconv = nullptr, *d_cring = nullptr, *d_dl_k = nullptr, *d_out_dl = nullptr;
        half *d_rconv = nullptr, *d_out_ref = nullptr;
        float *d_Alog = nullptr, *d_dt = nullptr, *d_bssm = nullptr, *d_rssm = nullptr;
        float *d_dl_d = nullptr, *d_dl_g = nullptr;
        int32_t *d_log_len = nullptr, *d_slots = nullptr;

        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bconv, h_conv0.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rconv, h_conv0.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cring, (size_t)num_layers * window_w * conv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bssm, h_ssm0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rssm, h_ssm0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dl_k, (size_t)num_layers * window_w * kh * d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dl_d, (size_t)num_layers * window_w * vh * d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dl_g, (size_t)num_layers * window_w * vh * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_dl, (size_t)num_layers * steps * vh * d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t)num_layers * steps * vh * d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_log_len, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

        int32_t slot0 = 0;
        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), h_conv0.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rconv, h_conv0.data(), h_conv0.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bssm, h_ssm0.data(), h_ssm0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rssm, h_ssm0.data(), h_ssm0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int s = 0; s < steps; ++s) {
            int32_t r_cur = s;
            CUDA_CHECK(cudaMemcpy(d_log_len, &r_cur, sizeof(int32_t), cudaMemcpyHostToDevice));
            for (int L = 0; L < num_layers; ++L) {
                half* out_dl = d_out_dl + ((size_t)L * steps + s) * vh * d;
                half* out_rf = d_out_ref + ((size_t)L * steps + s) * vh * d;
                ES_CHECK(es_gdn_deltalog_step_f32(
                    d_qkv + (size_t)s * width, d_a + (size_t)s * vh, d_b + (size_t)s * vh,
                    d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
                    d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, nullptr,
                    out_dl, bsz, 1, kh, vh, d, d, max_slots, window_w, L, nullptr));
                ES_CHECK(es_gdn_step_v2(
                    d_qkv + (size_t)s * width, d_cw, d_cb, d_rconv, d_rssm, nullptr, nullptr,
                    d_a + (size_t)s * vh, d_b + (size_t)s * vh, d_Alog, d_dt, d_slots, out_rf,
                    bsz, 1, kh, d, vh, d, num_layers, max_slots, gf, L, 0, nullptr));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Verify base_ssm_state untouched prior to flush
        std::vector<float> pre_flush(h_ssm0.size());
        CUDA_CHECK(cudaMemcpy(pre_flush.data(), d_bssm, pre_flush.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool untouched = (std::memcmp(pre_flush.data(), h_ssm0.data(), pre_flush.size() * sizeof(float)) == 0);

        int32_t r_full = steps;
        CUDA_CHECK(cudaMemcpy(d_log_len, &r_full, sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_gdn_deltalog_flush_all_f32(
            d_bconv, d_bssm, d_cring, d_dl_k, d_dl_d, d_dl_g,
            d_log_len, 0, max_slots, num_layers, kh, vh, d, d, window_w, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t r_after = -1;
        CUDA_CHECK(cudaMemcpy(&r_after, d_log_len, sizeof(int32_t), cudaMemcpyDeviceToHost));

        std::vector<half> got_out((size_t)num_layers * steps * vh * d), ref_out_h(got_out.size());
        std::vector<float> got_ssm(h_ssm0.size()), ref_ssm(h_ssm0.size());
        std::vector<half> got_conv(h_conv0.size()), ref_conv_h(h_conv0.size());
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out_dl, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_out_h.data(), d_out_ref, ref_out_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_bssm, got_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_ssm.data(), d_rssm, ref_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_conv.data(), d_bconv, got_conv.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_conv_h.data(), d_rconv, ref_conv_h.size() * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_out_f(ref_out_h.size()), ref_conv_f(ref_conv_h.size());
        for (size_t i = 0; i < ref_out_h.size(); ++i) ref_out_f[i] = f16_to_f32(ref_out_h[i]);
        for (size_t i = 0; i < ref_conv_h.size(); ++i) ref_conv_f[i] = f16_to_f32(ref_conv_h[i]);

        ErrStats eo = compute_err_f16(got_out.data(), ref_out_f.data(), ref_out_f.size());
        ErrStats es = compute_err_f32(got_ssm.data(), ref_ssm.data(), ref_ssm.size());
        ErrStats ec = compute_err_f16(got_conv.data(), ref_conv_f.data(), ref_conv_f.size());

        bool pass = untouched && (r_after == 0) &&
                    (eo.rel_l2 < 5e-3f) && (eo.max_abs < 1e-2f) &&
                    (es.rel_l2 < 5e-3f) && (es.max_abs < 1e-2f) &&
                    (ec.max_abs == 0.0f);
        report_case("gdn_deltalog_fold_linear_8step", pass,
                    std::max({eo.max_abs, es.max_abs, ec.max_abs}),
                    std::max(eo.rel_l2, es.rel_l2), 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_qkv));
        CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_cb));
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_Alog));
        CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_bconv));
        CUDA_CHECK(cudaFree(d_rconv));
        CUDA_CHECK(cudaFree(d_cring));
        CUDA_CHECK(cudaFree(d_bssm));
        CUDA_CHECK(cudaFree(d_rssm));
        CUDA_CHECK(cudaFree(d_dl_k));
        CUDA_CHECK(cudaFree(d_dl_d));
        CUDA_CHECK(cudaFree(d_dl_g));
        CUDA_CHECK(cudaFree(d_out_dl));
        CUDA_CHECK(cudaFree(d_out_ref));
        CUDA_CHECK(cudaFree(d_log_len));
        CUDA_CHECK(cudaFree(d_slots));
    }

    // --- Part B: Non-contiguous tree parent chain [0, 3] ---
    {
        const int tree_len = 4;
        const int32_t h_parent[4] = {-1, 0, 0, 0};  // node 3's ancestor chain is [0, 3] (skips 1 & 2)

        std::vector<half> h_qkv((size_t)tree_len * width);
        std::vector<half> h_cw(conv_elems), h_cb((size_t)width);
        std::vector<half> h_a((size_t)tree_len * vh), h_b((size_t)tree_len * vh);
        std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
        std::vector<half> h_conv0(conv_elems);
        std::vector<float> h_ssm0(ssm_elems);

        fill_rand_f16(h_qkv, rng, -0.6f, 0.6f);
        fill_rand_f16(h_cw, rng, -0.4f, 0.4f);
        fill_rand_f16(h_cb, rng, -0.2f, 0.2f);
        fill_rand_f16(h_a, rng, -1.0f, 1.0f);
        fill_rand_f16(h_b, rng, -1.0f, 1.0f);
        fill_rand_f32(h_Alog, rng, -1.8f, -0.4f);
        fill_rand_f32(h_dt, rng, -0.4f, 0.4f);
        fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
        fill_rand_f32(h_ssm0, rng, -0.2f, 0.2f);

        half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_a = nullptr, *d_b = nullptr;
        half *d_bconv = nullptr, *d_cring = nullptr, *d_dl_k = nullptr, *d_out_dl = nullptr;
        half *d_rconv = nullptr, *d_out_ref = nullptr;
        float *d_Alog = nullptr, *d_dt = nullptr, *d_bssm = nullptr, *d_rssm = nullptr;
        float *d_dl_d = nullptr, *d_dl_g = nullptr;
        int32_t *d_log_len = nullptr, *d_slots = nullptr, *d_parent = nullptr;

        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bconv, conv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rconv, conv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cring, (size_t)window_w * conv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bssm, ssm_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rssm, ssm_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dl_k, (size_t)window_w * kh * d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dl_d, (size_t)window_w * vh * d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dl_g, (size_t)window_w * vh * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_dl, (size_t)tree_len * vh * d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t)2 * vh * d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_log_len, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_parent, (size_t)tree_len * sizeof(int32_t)));

        int32_t slot0 = 0, r0 = 0, r4 = tree_len;
        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rconv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bssm, h_ssm0.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rssm, h_ssm0.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_log_len, &r0, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_parent, h_parent, (size_t)tree_len * sizeof(int32_t), cudaMemcpyHostToDevice));

        // DeltaLog tree step + flush (folds chain [0, 3])
        ES_CHECK(es_gdn_deltalog_step_f32(
            d_qkv, d_a, d_b, d_cw, d_cb, d_Alog, d_dt, d_bconv, d_bssm, d_cring,
            d_dl_k, d_dl_d, d_dl_g, d_log_len, d_slots, d_parent,
            d_out_dl, bsz, tree_len, kh, vh, d, d, max_slots, window_w, 0, nullptr));
        CUDA_CHECK(cudaMemcpy(d_log_len, &r4, sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_gdn_deltalog_flush_all_f32(
            d_bconv, d_bssm, d_cring, d_dl_k, d_dl_d, d_dl_g,
            d_log_len, 0, max_slots, 1, kh, vh, d, d, window_w, nullptr));

        // Exact sequential 1-by-1 reference on chain [0, 3] ONLY
        const int chain_toks[2] = {0, 3};
        for (int ci = 0; ci < 2; ++ci) {
            int tok = chain_toks[ci];
            ES_CHECK(es_gdn_step_v2(
                d_qkv + (size_t)tok * width, d_cw, d_cb, d_rconv, d_rssm, nullptr, nullptr,
                d_a + (size_t)tok * vh, d_b + (size_t)tok * vh, d_Alog, d_dt, d_slots,
                d_out_ref + (size_t)ci * vh * d,
                bsz, 1, kh, d, vh, d, 1, max_slots, gf, 0, 0, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_out_tree((size_t)tree_len * vh * d);
        std::vector<half> ref_out_h((size_t)2 * vh * d);
        std::vector<float> got_ssm(ssm_elems), ref_ssm(ssm_elems);
        std::vector<half> got_conv(conv_elems), ref_conv_h(conv_elems);

        CUDA_CHECK(cudaMemcpy(got_out_tree.data(), d_out_dl, got_out_tree.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_out_h.data(), d_out_ref, ref_out_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_bssm, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_ssm.data(), d_rssm, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_conv.data(), d_bconv, conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_conv_h.data(), d_rconv, conv_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_o0((size_t)vh * d), ref_o3((size_t)vh * d), ref_conv_f(conv_elems);
        for (size_t i = 0; i < (size_t)vh * d; ++i) {
            ref_o0[i] = f16_to_f32(ref_out_h[i]);
            ref_o3[i] = f16_to_f32(ref_out_h[(size_t)vh * d + i]);
        }
        for (size_t i = 0; i < conv_elems; ++i) ref_conv_f[i] = f16_to_f32(ref_conv_h[i]);

        ErrStats eo0 = compute_err_f16(got_out_tree.data(), ref_o0.data(), ref_o0.size());
        ErrStats eo3 = compute_err_f16(got_out_tree.data() + (size_t)3 * vh * d, ref_o3.data(), ref_o3.size());
        ErrStats es  = compute_err_f32(got_ssm.data(), ref_ssm.data(), ssm_elems);
        ErrStats ec  = compute_err_f16(got_conv.data(), ref_conv_f.data(), conv_elems);

        bool pass = (eo0.rel_l2 < 5e-3f) && (eo3.rel_l2 < 5e-3f) &&
                    (es.rel_l2 < 5e-3f) && (es.max_abs < 1e-2f) &&
                    (ec.max_abs == 0.0f);
        report_case("gdn_deltalog_fold_tree_chain_0_3", pass,
                    std::max({eo0.max_abs, eo3.max_abs, es.max_abs, ec.max_abs}),
                    std::max({eo0.rel_l2, eo3.rel_l2, es.rel_l2}), 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_qkv));
        CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_cb));
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_Alog));
        CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_bconv));
        CUDA_CHECK(cudaFree(d_rconv));
        CUDA_CHECK(cudaFree(d_cring));
        CUDA_CHECK(cudaFree(d_bssm));
        CUDA_CHECK(cudaFree(d_rssm));
        CUDA_CHECK(cudaFree(d_dl_k));
        CUDA_CHECK(cudaFree(d_dl_d));
        CUDA_CHECK(cudaFree(d_dl_g));
        CUDA_CHECK(cudaFree(d_out_dl));
        CUDA_CHECK(cudaFree(d_out_ref));
        CUDA_CHECK(cudaFree(d_log_len));
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_parent));
    }
}

void test_gdn_unwrite_exact_inversion(int& fails) {
    const int bsz = 1;
    const int kh = 2;
    const int vh = 4;
    const int d = 128;
    const int gf = vh / kh;
    const int width = 2 * kh * d + vh * d;
    const size_t conv_elems = (size_t)width * 4;
    const size_t ssm_elems = (size_t)vh * d * d;
    const int m_subseq = 4;
    const int total_steps = 1 + m_subseq;

    Xorshift32 rng(0x5500EE55u);

    std::vector<half> h_cw;
    make_identity_conv_w(h_cw, width);
    std::vector<half> h_conv0(conv_elems, f32_to_f16(0.0f));
    std::vector<half> h_ssm0(ssm_elems);
    fill_rand_f16(h_ssm0, rng, -0.4f, 0.4f);

    std::vector<half> h_qkv((size_t)total_steps * width);
    fill_rand_f16(h_qkv, rng, -0.8f, 0.8f);

    // Uniform per-step (alpha_t, beta_t) across heads; step 0 has alpha_0 = 1 (a=-20).
    std::vector<half> h_a((size_t)total_steps * vh);
    std::vector<half> h_b((size_t)total_steps * vh);
    std::vector<float> h_Alog((size_t)vh, -1.0f);
    std::vector<float> h_dt((size_t)vh, 0.0f);

    std::vector<float> step_alpha((size_t)total_steps, 1.0f);
    std::vector<float> step_beta((size_t)total_steps, 0.5f);
    for (int t = 0; t < total_steps; ++t) {
        half a_val = (t == 0) ? f32_to_f16(-20.0f) : f32_to_f16(rng.next_f32(-0.5f, 0.5f));
        half b_val = f32_to_f16(rng.next_f32(-0.8f, 0.8f));
        float g = -std::exp(h_Alog[0]) * host_softplus(f16_to_f32(a_val) + h_dt[0]);
        step_alpha[t] = std::exp(g);
        step_beta[t] = host_sigmoid(f16_to_f32(b_val));
        for (int h = 0; h < vh; ++h) {
            h_a[(size_t)t * vh + h] = a_val;
            h_b[(size_t)t * vh + h] = b_val;
        }
    }

    // Compute normalized k_t for each step t, and initial rank-1 excision factors U_0 = -k_0, V_0 = delta_0
    std::vector<std::vector<half>> k_norm_steps((size_t)total_steps, std::vector<half>((size_t)kh * d));
    std::vector<float> h_u0((size_t)vh * d, 0.0f);
    std::vector<float> h_v0((size_t)vh * d, 0.0f);

    for (int t = 0; t < total_steps; ++t) {
        const half* row = h_qkv.data() + (size_t)t * width;
        for (int kg = 0; kg < kh; ++kg) {
            std::vector<float> kv((size_t)d);
            double sq = 0.0;
            for (int i = 0; i < d; ++i) {
                kv[i] = host_silu(f16_to_f32(row[(size_t)(kh + kg) * d + i]));
                sq += (double)kv[i] * (double)kv[i];
            }
            float inv = (float)(1.0 / std::sqrt(sq + 1e-6));
            for (int i = 0; i < d; ++i) {
                k_norm_steps[t][(size_t)kg * d + i] = f32_to_f16(kv[i] * inv);
            }
        }
    }

    // Step 0 rank-1 delta_0 = beta_0 * (v_0 - S_0^T k_0), U_0 = -k_0
    {
        const half* row0 = h_qkv.data();
        for (int h = 0; h < vh; ++h) {
            int kg = h / gf;
            for (int i = 0; i < d; ++i) {
                h_u0[(size_t)h * d + i] = -f16_to_f32(k_norm_steps[0][(size_t)kg * d + i]);
            }
            for (int j = 0; j < d; ++j) {
                double vp = 0.0;
                for (int i = 0; i < d; ++i) {
                    vp += (double)f16_to_f32(h_ssm0[((size_t)h * d + i) * d + j]) *
                          (double)f16_to_f32(k_norm_steps[0][(size_t)kg * d + i]);
                }
                float v0_val = host_silu(f16_to_f32(row0[(size_t)2 * kh * d + (size_t)h * d + j]));
                h_v0[(size_t)h * d + j] = step_beta[0] * (v0_val - (float)vp);
            }
        }
    }

    half *d_qkv = nullptr, *d_cw = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_conv = nullptr, *d_ssm_direct = nullptr, *d_ssm_A = nullptr, *d_ssm_B = nullptr;
    half *d_out = nullptr, *d_k_step = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_u = nullptr, *d_v = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_direct, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_A, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_B, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)total_steps * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_step, (size_t)kh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_u, h_u0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Part A: Direct 1-step inversion (step 0 -> unwrite_apply -> S_0)
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_direct, h_ssm0.data(), ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u0.data(), h_u0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v0.data(), h_v0.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_step_v2_f16state(
        d_qkv, d_cw, nullptr, d_conv, d_ssm_direct, nullptr, nullptr,
        d_a, d_b, d_Alog, d_dt, d_slots, d_out,
        bsz, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    ES_CHECK((es_status_t)es_gdn_unwrite_apply_f16(d_ssm_direct, d_u, d_v, vh, d, d, 1, nullptr));

    // Part B: Multi-step tracked excision (step [0..4] + track_delta[1..4] + apply == step [1..4])
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_A, h_ssm0.data(), ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
    for (int t = 0; t < total_steps; ++t) {
        ES_CHECK(es_gdn_step_v2_f16state(
            d_qkv + (size_t)t * width, d_cw, nullptr, d_conv, d_ssm_A, nullptr, nullptr,
            d_a + (size_t)t * vh, d_b + (size_t)t * vh, d_Alog, d_dt, d_slots, d_out,
            bsz, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    }
    for (int t = 1; t < total_steps; ++t) {
        CUDA_CHECK(cudaMemcpy(d_k_step, k_norm_steps[t].data(), (size_t)kh * d * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK((es_status_t)es_gdn_unwrite_track_delta_f16(
            d_u, d_k_step, step_alpha[t], step_beta[t], vh, kh, d, 1, nullptr));
    }
    ES_CHECK((es_status_t)es_gdn_unwrite_apply_f16(d_ssm_A, d_u, d_v, vh, d, d, 1, nullptr));

    // Ground truth Sequence B: run ONLY steps [1..4] from S_0
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv0.data(), conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_B, h_ssm0.data(), ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
    for (int t = 1; t < total_steps; ++t) {
        ES_CHECK(es_gdn_step_v2_f16state(
            d_qkv + (size_t)t * width, d_cw, nullptr, d_conv, d_ssm_B, nullptr, nullptr,
            d_a + (size_t)t * vh, d_b + (size_t)t * vh, d_Alog, d_dt, d_slots, d_out,
            bsz, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_direct(ssm_elems), got_A(ssm_elems), got_B(ssm_elems);
    CUDA_CHECK(cudaMemcpy(got_direct.data(), d_ssm_direct, ssm_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_A.data(), d_ssm_A, ssm_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_B.data(), d_ssm_B, ssm_elems * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> s0_f(ssm_elems), sB_f(ssm_elems);
    for (size_t i = 0; i < ssm_elems; ++i) {
        s0_f[i] = f16_to_f32(h_ssm0[i]);
        sB_f[i] = f16_to_f32(got_B[i]);
    }
    ErrStats e_dir = compute_err_f16(got_direct.data(), s0_f.data(), ssm_elems);
    ErrStats e_trk = compute_err_f16(got_A.data(), sB_f.data(), ssm_elems);

    bool pass = (e_dir.max_abs < 3e-3f) && (e_dir.rel_l2 < 3e-3f) &&
                (e_trk.max_abs < 5e-3f) && (e_trk.rel_l2 < 5e-3f);
    report_case("gdn_unwrite_exact_inversion_and_track", pass,
                std::max(e_dir.max_abs, e_trk.max_abs),
                std::max(e_dir.rel_l2, e_trk.rel_l2), 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_ssm_direct));
    CUDA_CHECK(cudaFree(d_ssm_A));
    CUDA_CHECK(cudaFree(d_ssm_B));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_k_step));
    CUDA_CHECK(cudaFree(d_u));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_slots));
}

// ============================================================================
// 2. RoPE Orthogonality & Relative-Position Invariance
// ============================================================================


void test_gdn_ext_boundaries_and_sabotage(int& fails) {
    Xorshift32 rng(0xA0050001u);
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

    // Deferred replay flush boundary + FP64 sequential recurrence oracle + decay sabotage
    bool ok_def = (es_gdn_deferred_replay_flush_f32(nullptr, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, Dk, Dv, nullptr) == ES_ERR_INVALID_ARG) &&
                  (es_gdn_deferred_replay_flush_f32(d_S, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, 7, Dv, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_gdn_deferred_replay_flush_f32(d_S, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y1(Dv), s1(Dk * Dv), y1_sab(Dv);
    CUDA_CHECK(cudaMemcpy(y1.data(), d_y, Dv * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s1.data(), d_S, s1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Independent sequential FP64 recurrence oracle for n_accepted=1, H=1
    std::vector<double> s_ref(Dk * Dv), y_ref(Dv, 0.0);
    const double decay_ref = std::exp((double)h_g[0]);
    const double beta_ref = (double)h_b[0];
    double y_max_abs = 0.0, y_err_l2 = 0.0, y_ref_l2 = 0.0;
    double s_max_abs = 0.0, s_err_l2 = 0.0, s_ref_l2 = 0.0;
    for (int dv = 0; dv < Dv; ++dv) {
        double kv_mem = 0.0;
        for (int dk = 0; dk < Dk; ++dk) {
            const int idx = dk * Dv + dv;
            const double sd = (double)h_S[idx] * decay_ref;
            s_ref[idx] = sd;
            kv_mem += sd * (double)h_k[dk];
        }
        const double delta = ((double)h_v[dv] - kv_mem) * beta_ref;
        double y_acc = 0.0;
        for (int dk = 0; dk < Dk; ++dk) {
            const int idx = dk * Dv + dv;
            const double sd = s_ref[idx] + (double)h_k[dk] * delta;
            s_ref[idx] = sd;
            y_acc += sd * (double)h_q[dk];
            if (!std::isfinite(s1[idx])) ok_def = false;
            const double se = std::fabs((double)s1[idx] - sd);
            s_max_abs = std::max(s_max_abs, se);
            s_err_l2 += se * se;
            s_ref_l2 += sd * sd;
        }
        y_ref[dv] = y_acc;
        if (!std::isfinite(y1[dv])) ok_def = false;
        const double ye = std::fabs((double)y1[dv] - y_acc);
        y_max_abs = std::max(y_max_abs, ye);
        y_err_l2 += ye * ye;
        y_ref_l2 += y_acc * y_acc;
    }
    const double y_rel_l2 = std::sqrt(y_err_l2) / std::max(std::sqrt(y_ref_l2), 1e-12);
    const double s_rel_l2 = std::sqrt(s_err_l2) / std::max(std::sqrt(s_ref_l2), 1e-12);
    const float def_max_abs = (float)std::max(y_max_abs, s_max_abs);
    const float def_rel_l2 = (float)std::max(y_rel_l2, s_rel_l2);
    ok_def &= (def_max_abs < 1e-5f) && (def_rel_l2 < 1e-5f);

    float g_sab = -10.0f;
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, &g_sab, sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_deferred_replay_flush_f32(d_S, d_q, d_k, d_v, d_g, d_b, d_y, 1, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y1_sab.data(), d_y, Dv * sizeof(float), cudaMemcpyDeviceToHost));
    float def_diff = 0.0f;
    for (int i = 0; i < Dv; ++i) def_diff = std::max(def_diff, std::fabs(y1[i] - y1_sab[i]));
    ok_def &= (def_diff > 1e-3f);
    report_case("gdn_deferred_replay_T1_oddDv5_fp64_sab", ok_def, def_max_abs, def_rel_l2, 0.0f, 0.0, 0.0, fails);

    // Per-key-channel decay PDL boundary + channel-0 sabotage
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
    report_case("gdn_per_key_channel_decay_pdl_oddDv5_sab", ok_kc, kc_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    // Chunk32 BF16 WY exact chunk T=32 boundary + t=0 value sabotage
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
    for (int d = 0; d < Dv; ++d) h_vbf[d] = f32_to_bf16(5.0f);
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vbf, h_vbf.data(), h_vbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_chunk32_bf16_splitk_wy_f32(d_S, d_qbf, d_kbf, d_vbf, d_gt, d_bt, d_yt, T, H, Dk, Dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(yt1.data(), d_yt, yt1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float wy_diff = 0.0f;
    for (size_t i = 0; i < yt0.size(); ++i) wy_diff = std::max(wy_diff, std::fabs(yt0[i] - yt1[i]));
    ok_wy &= (wy_diff > 0.05f);
    report_case("gdn_chunk32_bf16_wy_exact_T32_sab", ok_wy, wy_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_gkc));
    CUDA_CHECK(cudaFree(d_qbf));
    CUDA_CHECK(cudaFree(d_kbf));
    CUDA_CHECK(cudaFree(d_vbf));
    CUDA_CHECK(cudaFree(d_gt));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_yt));
}

void test_gdn_law33_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);

    const int32_t kh = 16, vh = 48, d = 128, gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;  // 10240
    const size_t conv_n = (size_t)width * 4;
    const size_t ssm_n = (size_t)vh * d * d;    // 786,432 floats = 3.0 MiB
    const int32_t seq_prefill = 128;

    Xorshift32 rng(0x6D04F1u);
    std::vector<half> h_qkv((size_t)seq_prefill * width), h_cw(conv_n), h_cb(width);
    std::vector<half> h_a((size_t)seq_prefill * vh), h_b((size_t)seq_prefill * vh);
    std::vector<float> h_A(vh), h_dt(vh), h_ssm0(ssm_n);
    std::vector<half> h_conv0(conv_n);
    fill_rand_f16(h_qkv, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_A, rng, -1.5f, -0.4f);
    fill_rand_f32(h_dt, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.1f, 0.1f);

    law33::GuardedBuf<half> g_qkv(h_qkv.size()), g_cw(h_cw.size()), g_cb(h_cb.size());
    law33::GuardedBuf<half> g_a(h_a.size()), g_b(h_b.size()), g_conv(conv_n);
    law33::GuardedBuf<float> g_A(h_A.size()), g_dt(h_dt.size()), g_ssm(ssm_n);
    law33::GuardedBuf<half> g_out((size_t)seq_prefill * vh * d);
    law33::GuardedBuf<int32_t> g_slots(1);
    g_qkv.upload(h_qkv);
    g_cw.upload(h_cw);
    g_cb.upload(h_cb);
    g_a.upload(h_a);
    g_b.upload(h_b);
    g_A.upload(h_A);
    g_dt.upload(h_dt);
    g_slots.upload(std::vector<int32_t>{0});

    // 1. Real-dim GDN decode (kh=16, vh=48, d=128, seq=1)
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    g_out.poison_and_verify(1);
    ES_CHECK(es_gdn_step_v2(
        g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_conv.ptr(), g_ssm.ptr(), nullptr, nullptr,
        g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_slots.cptr(), g_out.ptr(),
        1, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto dec_out = g_out.download();
    bool dec_fin = true;
    for (int i = 0; i < vh * d; ++i) {
        if (!std::isfinite(f16_to_f32(dec_out[i]))) { dec_fin = false; break; }
    }
    bool dec_can = g_conv.verify_canaries("gdn_dec_conv") && g_ssm.verify_canaries("gdn_dec_ssm") &&
                   g_out.verify_canaries("gdn_dec_out");
    double dec_bytes = (double)(ssm_n * sizeof(float) * 2 + conv_n * sizeof(half) * 2 + (size_t)width * 2 + (size_t)vh * d * 2);
    auto rm_dec = law33::measure_roofline(3, 15, dec_bytes, [&]() {
        ES_CHECK(es_gdn_step_v2(
            g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_conv.ptr(), g_ssm.ptr(), nullptr, nullptr,
            g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_slots.cptr(), g_out.ptr(),
            1, 1, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    });
    law33::report_roofline("gdn_decode_vh48_d128_law33_roofline", dec_fin && dec_can,
                           dec_fin && dec_can ? 0.0 : 1.0, 0.0, rm_dec,
                           "48-head SSM state R/W L2-hot (6.3 MiB), 48 CTAs on 188 SMs", fails);

    // 2. Real-dim GDN WY prefill (kh=16, vh=48, d=128, seq=128)
    g_conv.upload(h_conv0);
    g_ssm.upload(h_ssm0);
    g_out.poison_and_verify(2);
    ES_CHECK(es_gdn_step_v2(
        g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_conv.ptr(), g_ssm.ptr(), nullptr, nullptr,
        g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_slots.cptr(), g_out.ptr(),
        1, seq_prefill, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto pf_out = g_out.download();
    bool pf_fin = true;
    for (half h : pf_out) {
        if (!std::isfinite(f16_to_f32(h))) { pf_fin = false; break; }
    }
    bool pf_can = g_conv.verify_canaries("gdn_pf_conv") && g_ssm.verify_canaries("gdn_pf_ssm") &&
                  g_out.verify_canaries("gdn_pf_out");
    double pf_bytes = (double)(ssm_n * sizeof(float) * 2 + (size_t)seq_prefill * (width + vh * d) * sizeof(half));
    auto rm_pf = law33::measure_roofline(2, 8, pf_bytes, [&]() {
        ES_CHECK(es_gdn_step_v2(
            g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_conv.ptr(), g_ssm.ptr(), nullptr, nullptr,
            g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_slots.cptr(), g_out.ptr(),
            1, seq_prefill, kh, d, vh, d, 1, 1, gf, 0, 0, nullptr));
    });
    law33::report_roofline("gdn_wy_prefill_T128_vh48_d128_roofline", pf_fin && pf_can,
                           pf_fin && pf_can ? 0.0 : 1.0, 0.0, rm_pf,
                           "chunked WY multi-stage scratch + 48-head state R/W", fails);

    // 3. Real-dim SwiGLU (rows=16, inter=6912)
    const size_t sw_n = (size_t)16 * 6912;
    std::vector<half> h_sw(sw_n);
    fill_rand_f16(h_sw, rng, -2.0f, 2.0f);
    law33::GuardedBuf<half> g_sg(sw_n), g_su(sw_n), g_so(sw_n);
    g_sg.upload(h_sw); g_su.upload(h_sw);
    g_so.poison_and_verify(3);
    ES_CHECK(es_swiglu_f16(g_sg.cptr(), g_su.cptr(), g_so.ptr(), 16, 6912, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    bool sw_can = g_so.verify_canaries("swiglu_out");
    auto rm_sw = law33::measure_roofline(3, 20, (double)sw_n * 6.0, [&]() {
        ES_CHECK(es_swiglu_f16(g_sg.cptr(), g_su.cptr(), g_so.ptr(), 16, 6912, nullptr));
    });
    law33::report_roofline("swiglu_f16_16x6912_law33_roofline", sw_can, sw_can ? 0.0 : 1.0, 0.0, rm_sw,
                           "663 KiB L2-hot vec8 bandwidth kernel, launch floor", fails);
}

}  // namespace


int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_math_proofs_gdn_state (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    test_gdn_zero_write_pure_decay(args, fails);
    test_gdn_unit_key_associative_memory(fails);
    test_gdn_wy_chunk_equivalence(64, args, fails);
    test_gdn_wy_chunk_equivalence(128, args, fails);
    test_gdn_deltalog_folding(fails);
    test_gdn_unwrite_exact_inversion(fails);
    test_gdn_ext_boundaries_and_sabotage(fails);
    test_gdn_law33_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
