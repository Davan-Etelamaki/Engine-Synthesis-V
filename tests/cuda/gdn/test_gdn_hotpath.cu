// Gated DeltaNet (GDN) hot-path kernel verification suite.
//
// Proven invariants:
// 1. es_gdn_step_v2_f16state_fused_norm_had: causal conv1d + L2-normalized Q/K
//    delta-rule recurrence + gated RMSNorm (SiLU and Sigmoid) + SUH sign flip
//    + orthonormal FWHT-128 matches FP32 CPU reference (max_abs < 2e-2, rel_l2 < 1e-2)
//    with zero non-finite outputs after NaN-poisoning output buffers.
// 2. es_gdn_gated_rmsnorm_f16: matches FP32 RMSNorm * (w + unit_offset) * gate
//    across both SiLU and Sigmoid modes (max_abs < 5e-3, rel_l2 < 3e-3).
// 3. es_gdn_gated_rmsnorm_suh_had_v2_f16: matches fused gated RMSNorm + SUH +
//    FWHT-128 across SiLU and Sigmoid modes (max_abs < 5e-3, rel_l2 < 3e-3).
// 4. es_gdn_commit_step_all: exact (max_abs == 0) copy of staged conv/SSM state
//    into target_slot across all layers without mutating non-target slots,
//    overwriting NaN-poisoned target entries cleanly.
// 5. es_gdn_state_pack_bf16 / es_gdn_state_unpack_bf16: bit-exact roundtrip
//    against IEEE-754 BF16 conversion on unaligned lengths (numel = 4096 + 17)
//    with bounded FP32 reconstruction error (rel_l2 < 5e-3).
// 6. Cross-phase CUDA Graph replay: captured decode sequence stays bit-identical
//    after an intervening WY chunk prefill (seqlen = 128) on a separate slot.
// 7. Determinism (10 runs): es_gdn_step_v2_f16state WY prefill produces
//    bit-identical FP16 output across 10 independent NaN-poisoned launches.
#include "es_kernels/gdn.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr float kHad128Scale = 0.08838834764831845f;  // 1 / sqrt(128)

inline void poison_f16_dev(void* d_ptr, size_t n) {
    std::vector<uint16_t> h(n, 0x7E00u);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

inline void poison_bf16_dev(void* d_ptr, size_t n) {
    std::vector<uint16_t> h(n, 0x7FC0u);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

inline void poison_f32_dev(void* d_ptr, size_t n) {
    std::vector<uint32_t> h(n, 0x7FC00000u);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

inline bool has_nonfinite_f16(const std::vector<half>& v) {
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline bool has_nonfinite_f32(const std::vector<float>& v) {
    for (float f : v) {
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline float silu_ref(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_ref(float x) {
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

inline void fwht128_inplace(float x[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; ++i) x[i] *= kHad128Scale;
}

inline void ref_gdn_v2_step_f16state(
    const std::vector<half>& qkv,
    const std::vector<half>& conv_w,
    const std::vector<half>& conv_b,
    std::vector<half>& conv_state,
    std::vector<half>& ssm_state_f16,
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
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
    out_ref.assign(static_cast<size_t>(seqlen) * v_heads * v_dim, 0.0f);

    std::vector<float> ssm_f32(ssm_state_f16.size());
    for (size_t i = 0; i < ssm_state_f16.size(); ++i) ssm_f32[i] = f16_to_f32(ssm_state_f16[i]);

    for (int t = 0; t < seqlen; ++t) {
        const half* row = qkv.data() + static_cast<size_t>(t) * width;
        std::vector<float> conv_act(static_cast<size_t>(width), 0.0f);
        for (int c = 0; c < width; ++c) {
            float win[K];
            for (int p = 0; p < K - 1; ++p) win[p] = f16_to_f32(conv_state[static_cast<size_t>(c) * K + p + 1]);
            win[K - 1] = f16_to_f32(row[c]);
            for (int p = 0; p < K; ++p) conv_state[static_cast<size_t>(c) * K + p] = f32_to_f16(win[p]);
            float acc = f16_to_f32(conv_b[c]);
            for (int p = 0; p < K; ++p) acc += win[p] * f16_to_f32(conv_w[static_cast<size_t>(c) * K + p]);
            conv_act[c] = silu_ref(acc);
        }

        for (int h = 0; h < v_heads; ++h) {
            int kg = h / gf;
            float qn = 0.0f, kn = 0.0f;
            std::vector<float> qv(static_cast<size_t>(k_dim)), kv(static_cast<size_t>(k_dim));
            for (int i = 0; i < k_dim; ++i) {
                qv[i] = conv_act[static_cast<size_t>(kg) * k_dim + i];
                kv[i] = conv_act[static_cast<size_t>(k_heads + kg) * k_dim + i];
                qn += qv[i] * qv[i];
                kn += kv[i] * kv[i];
            }
            float q_inv = (1.0f / std::sqrt(qn + 1e-6f)) * q_scale;
            float k_inv = 1.0f / std::sqrt(kn + 1e-6f);
            for (int i = 0; i < k_dim; ++i) {
                qv[i] *= q_inv;
                kv[i] *= k_inv;
            }

            float a_in = f16_to_f32(a_proj[static_cast<size_t>(t) * v_heads + h]);
            float b_in = f16_to_f32(b_proj[static_cast<size_t>(t) * v_heads + h]);
            float g = -std::exp(A_log[h]) * softplus_ref(a_in + dt_bias[h]);
            float decay = std::exp(g);
            float beta = sigmoid_ref(b_in);

            float* S = ssm_f32.data() + static_cast<size_t>(h) * k_dim * v_dim;
            for (int j = 0; j < v_dim; ++j) {
                float vv = conv_act[static_cast<size_t>(2 * k_heads * k_dim) + static_cast<size_t>(h) * v_dim + j];
                float v_pred = 0.0f;
                for (int i = 0; i < k_dim; ++i) {
                    S[static_cast<size_t>(i) * v_dim + j] *= decay;
                    v_pred += S[static_cast<size_t>(i) * v_dim + j] * kv[i];
                }
                float delta = beta * (vv - v_pred);
                float o_val = 0.0f;
                for (int i = 0; i < k_dim; ++i) {
                    float s_new = S[static_cast<size_t>(i) * v_dim + j] + kv[i] * delta;
                    S[static_cast<size_t>(i) * v_dim + j] = s_new;
                    o_val += s_new * qv[i];
                }
                out_ref[(static_cast<size_t>(t) * v_heads + h) * v_dim + j] = o_val;
            }
        }
    }
    for (size_t i = 0; i < ssm_state_f16.size(); ++i) ssm_state_f16[i] = f32_to_f16(ssm_f32[i]);
}

void test_gdn_step_v2_f16state_fused_norm_had(const TestArgs& args, int& fails) {
    const int32_t bsz = 1;
    const int32_t seqlen = 1;
    const int32_t k_heads = 2;
    const int32_t k_dim = 128;
    const int32_t v_heads = 4;
    const int32_t v_dim = 128;
    const int32_t num_layers = 2;
    const int32_t slots = 2;
    const int32_t gf = 2;
    const int32_t layer_idx = 1;
    const int32_t width = 2 * k_heads * k_dim + v_heads * v_dim;
    const size_t conv_per_ls = static_cast<size_t>(width) * 4;
    const size_t ssm_per_ls = static_cast<size_t>(v_heads) * k_dim * v_dim;
    const size_t total_conv = static_cast<size_t>(num_layers) * slots * conv_per_ls;
    const size_t total_ssm = static_cast<size_t>(num_layers) * slots * ssm_per_ls;
    const size_t out_elems = static_cast<size_t>(bsz) * seqlen * v_heads * v_dim;
    const float norm_eps = 1e-6f;

    Xorshift32 rng(0x1001u);
    std::vector<half> h_qkv(static_cast<size_t>(bsz) * seqlen * width);
    std::vector<half> h_conv_w(conv_per_ls);
    std::vector<half> h_conv_b(static_cast<size_t>(width));
    std::vector<half> h_base_conv(total_conv);
    std::vector<half> h_base_ssm(total_ssm);
    std::vector<half> h_a(static_cast<size_t>(bsz) * seqlen * v_heads);
    std::vector<half> h_b(static_cast<size_t>(bsz) * seqlen * v_heads);
    std::vector<float> h_A_log(static_cast<size_t>(v_heads));
    std::vector<float> h_dt_bias(static_cast<size_t>(v_heads));
    std::vector<half> h_z(out_elems);
    std::vector<half> h_norm_w(static_cast<size_t>(v_dim));
    std::vector<half> h_suh(static_cast<size_t>(v_heads) * v_dim);

    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_conv_w, rng, -0.3f, 0.3f);
    fill_rand_f16(h_conv_b, rng, -0.1f, 0.1f);
    fill_rand_f16(h_base_conv, rng, -0.3f, 0.3f);
    fill_rand_f16(h_base_ssm, rng, -0.25f, 0.25f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_A_log, rng, -1.5f, -0.2f);
    fill_rand_f32(h_dt_bias, rng, -0.5f, 0.5f);
    fill_rand_f16(h_z, rng, -0.7f, 0.7f);
    fill_rand_f16(h_norm_w, rng, 0.6f, 1.4f);
    for (size_t i = 0; i < h_suh.size(); ++i) {
        h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    }
    const int32_t h_slot = 1;

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bc = nullptr, *d_bs = nullptr, *d_sc = nullptr, *d_ss = nullptr;
    half *d_a = nullptr, *d_b = nullptr, *d_z = nullptr, *d_nw = nullptr, *d_suh = nullptr;
    half *d_y_scratch = nullptr, *d_out_had = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_conv_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bc, total_conv * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bs, total_ssm * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sc, total_conv * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ss, total_ssm * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_A_log.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_norm_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y_scratch, out_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_had, out_elems * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_conv_b.data(), h_conv_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_A_log.data(), h_A_log.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt_bias.data(), h_dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_norm_w.data(), h_norm_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));

    bool all_ok = true;
    float worst_abs = 0.0f, worst_rel = 0.0f;

    for (int is_sig = 0; is_sig <= 1; ++is_sig) {
        CUDA_CHECK(cudaMemcpy(d_bc, h_base_conv.data(), total_conv * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bs, h_base_ssm.data(), total_ssm * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16_dev(d_y_scratch, out_elems);
        poison_f16_dev(d_out_had, out_elems);

        ES_CHECK(es_gdn_step_v2_f16state_fused_norm_had(
            d_qkv, d_cw, d_cb, d_bc, d_bs, d_sc, d_ss,
            d_a, d_b, d_Alog, d_dt, d_slots, d_y_scratch,
            d_z, d_nw, d_suh, d_out_had, norm_eps, is_sig,
            bsz, seqlen, k_heads, k_dim, v_heads, v_dim,
            num_layers, slots, gf, layer_idx, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_had(out_elems);
        CUDA_CHECK(cudaMemcpy(got_had.data(), d_out_had, out_elems * sizeof(half), cudaMemcpyDeviceToHost));

        const size_t ls = static_cast<size_t>(layer_idx) * slots + static_cast<size_t>(h_slot);
        std::vector<half> ref_conv(h_base_conv.begin() + static_cast<ptrdiff_t>(ls * conv_per_ls),
                                   h_base_conv.begin() + static_cast<ptrdiff_t>((ls + 1) * conv_per_ls));
        std::vector<half> ref_ssm(h_base_ssm.begin() + static_cast<ptrdiff_t>(ls * ssm_per_ls),
                                  h_base_ssm.begin() + static_cast<ptrdiff_t>((ls + 1) * ssm_per_ls));
        std::vector<float> ref_y;
        ref_gdn_v2_step_f16state(h_qkv, h_conv_w, h_conv_b, ref_conv, ref_ssm,
                                 h_a, h_b, h_A_log, h_dt_bias,
                                 seqlen, k_heads, k_dim, v_heads, v_dim, gf, ref_y);

        std::vector<float> ref_had(out_elems, 0.0f);
        for (int h = 0; h < v_heads; ++h) {
            float sq = 0.0f;
            for (int d = 0; d < 128; ++d) {
                float yv = ref_y[static_cast<size_t>(h) * 128 + d];
                sq += yv * yv;
            }
            float inv_rms = 1.0f / std::sqrt(sq / 128.0f + norm_eps);
            float buf[128];
            for (int d = 0; d < 128; ++d) {
                size_t idx = static_cast<size_t>(h) * 128 + d;
                float zv = f16_to_f32(h_z[idx]);
                float gv = is_sig ? sigmoid_ref(zv) : silu_ref(zv);
                buf[d] = ref_y[idx] * inv_rms * f16_to_f32(h_norm_w[d]) * gv * f16_to_f32(h_suh[idx]);
            }
            fwht128_inplace(buf);
            for (int d = 0; d < 128; ++d) ref_had[static_cast<size_t>(h) * 128 + d] = buf[d];
        }

        ErrStats e = compute_err_f16(got_had.data(), ref_had.data(), out_elems);
        worst_abs = std::max(worst_abs, e.max_abs);
        worst_rel = std::max(worst_rel, e.rel_l2);
        if (has_nonfinite_f16(got_had) || e.max_abs >= 2e-2f || e.rel_l2 >= 1e-2f) all_ok = false;
    }

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gdn_step_v2_f16state_fused_norm_had(
            d_qkv, d_cw, d_cb, d_bc, d_bs, d_sc, d_ss,
            d_a, d_b, d_Alog, d_dt, d_slots, d_y_scratch,
            d_z, d_nw, d_suh, d_out_had, norm_eps, 0,
            bsz, seqlen, k_heads, k_dim, v_heads, v_dim,
            num_layers, slots, gf, layer_idx, 0, nullptr));
    }, args.warmup, args.iters);

    report_case("es_gdn_step_v2_f16state_fused_norm_had", all_ok, worst_abs, worst_rel,
                us, static_cast<double>(ssm_per_ls * 4), 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bc));
    CUDA_CHECK(cudaFree(d_bs));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_ss));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_y_scratch));
    CUDA_CHECK(cudaFree(d_out_had));
}

void test_gdn_gated_rmsnorm_f16(const TestArgs& args, int& fails) {
    const int32_t rows = 4, num_heads = 4, head_dim = 128;
    const size_t n = static_cast<size_t>(rows) * num_heads * head_dim;
    const float eps = 1e-6f;

    Xorshift32 rng(0x1002u);
    std::vector<half> h_x(n), h_z(n), h_w(static_cast<size_t>(head_dim));
    fill_rand_f16(h_x, rng, -0.8f, 0.8f);
    fill_rand_f16(h_z, rng, -1.0f, 1.0f);
    fill_rand_f16(h_w, rng, 0.5f, 1.5f);

    half *d_x = nullptr, *d_z = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_z, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(head_dim) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), static_cast<size_t>(head_dim) * sizeof(half), cudaMemcpyHostToDevice));

    bool all_ok = true;
    float worst_abs = 0.0f, worst_rel = 0.0f;

    for (int mode = 0; mode < 2; ++mode) {
        int32_t unit_offset = mode;
        int32_t is_sigmoid = mode;
        poison_f16_dev(d_out, n);
        ES_CHECK(es_gdn_gated_rmsnorm_f16(d_x, d_w, d_z, d_out, rows, num_heads, head_dim, eps, unit_offset, is_sigmoid, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got(n);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> ref(n, 0.0f);
        for (int s = 0; s < rows * num_heads; ++s) {
            double sq = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double xv = f16_to_f32(h_x[static_cast<size_t>(s) * head_dim + d]);
                sq += xv * xv;
            }
            double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(head_dim) + static_cast<double>(eps));
            for (int d = 0; d < head_dim; ++d) {
                size_t idx = static_cast<size_t>(s) * head_dim + d;
                double xv = f16_to_f32(h_x[idx]);
                double wv = f16_to_f32(h_w[d]) + (unit_offset ? 1.0 : 0.0);
                float zv = f16_to_f32(h_z[idx]);
                double gv = is_sigmoid ? static_cast<double>(sigmoid_ref(zv)) : static_cast<double>(silu_ref(zv));
                ref[idx] = static_cast<float>(xv * inv_rms * wv * gv);
            }
        }
        ErrStats e = compute_err_f16(got.data(), ref.data(), n);
        worst_abs = std::max(worst_abs, e.max_abs);
        worst_rel = std::max(worst_rel, e.rel_l2);
        if (has_nonfinite_f16(got) || e.max_abs >= 5e-3f || e.rel_l2 >= 3e-3f) all_ok = false;
    }

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gdn_gated_rmsnorm_f16(d_x, d_w, d_z, d_out, rows, num_heads, head_dim, eps, 0, 0, nullptr));
    }, args.warmup, args.iters);

    report_case("es_gdn_gated_rmsnorm_f16", all_ok, worst_abs, worst_rel,
                us, static_cast<double>(n * 6), 0.0, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_out));
}

void test_gdn_gated_rmsnorm_suh_had(const TestArgs& args, int& fails) {
    const int32_t rows = 4, num_heads = 4, head_dim = 128;
    const size_t n = static_cast<size_t>(rows) * num_heads * head_dim;
    const float eps = 1e-6f;

    Xorshift32 rng(0x1003u);
    std::vector<half> h_y(n), h_z(n), h_w(128), h_suh(static_cast<size_t>(num_heads) * 128);
    fill_rand_f16(h_y, rng, -0.7f, 0.7f);
    fill_rand_f16(h_z, rng, -1.0f, 1.0f);
    fill_rand_f16(h_w, rng, 0.5f, 1.5f);
    for (size_t i = 0; i < h_suh.size(); ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);

    half *d_y = nullptr, *d_z = nullptr, *d_w = nullptr, *d_suh = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_z, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, 128 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), 128 * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));

    auto make_ref = [&](int is_sigmoid) {
        std::vector<float> ref(n, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < num_heads; ++h) {
                size_t base = (static_cast<size_t>(r) * num_heads + h) * 128;
                double sq = 0.0;
                for (int d = 0; d < 128; ++d) {
                    double yv = f16_to_f32(h_y[base + d]);
                    sq += yv * yv;
                }
                float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / 128.0 + static_cast<double>(eps)));
                float buf[128];
                for (int d = 0; d < 128; ++d) {
                    float yv = f16_to_f32(h_y[base + d]);
                    float zv = f16_to_f32(h_z[base + d]);
                    float gv = is_sigmoid ? sigmoid_ref(zv) : silu_ref(zv);
                    buf[d] = yv * inv_rms * f16_to_f32(h_w[d]) * gv * f16_to_f32(h_suh[static_cast<size_t>(h) * 128 + d]);
                }
                fwht128_inplace(buf);
                for (int d = 0; d < 128; ++d) ref[base + d] = buf[d];
            }
        }
        return ref;
    };

    bool ok = true;
    float worst_abs = 0.0f, worst_rel = 0.0f;
    for (int is_sig = 0; is_sig <= 1; ++is_sig) {
        poison_f16_dev(d_out, n);
        ES_CHECK(es_gdn_gated_rmsnorm_suh_had_v2_f16(d_y, d_z, d_w, d_suh, d_out, rows, num_heads, head_dim, eps, is_sig, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got(n);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> ref = make_ref(is_sig);
        ErrStats e = compute_err_f16(got.data(), ref.data(), n);
        worst_abs = std::max(worst_abs, e.max_abs);
        worst_rel = std::max(worst_rel, e.rel_l2);
        if (has_nonfinite_f16(got) || e.max_abs >= 5e-3f || e.rel_l2 >= 3e-3f) ok = false;
    }
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gdn_gated_rmsnorm_suh_had_v2_f16(d_y, d_z, d_w, d_suh, d_out, rows, num_heads, head_dim, eps, 1, nullptr));
    }, args.warmup, args.iters);
    report_case("es_gdn_gated_rmsnorm_suh_had_v2_f16", ok, worst_abs, worst_rel, us, static_cast<double>(n * 6), 0.0, fails);

    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_out));
}

void test_gdn_commit_step_all(const TestArgs& args, int& fails) {
    const int32_t num_layers = 3;
    const int32_t max_slots = 4;
    const int32_t target_slot = 2;
    const int32_t num_steps = 3;
    const int32_t step_idx = 1;
    const int64_t conv_per_slot = 256;
    const int64_t ssm_per_slot = 512;
    const int64_t step_conv_stride = static_cast<int64_t>(num_layers) * conv_per_slot;
    const int64_t step_ssm_stride = static_cast<int64_t>(num_layers) * ssm_per_slot;

    const size_t base_conv_n = static_cast<size_t>(num_layers) * max_slots * conv_per_slot;
    const size_t base_ssm_n = static_cast<size_t>(num_layers) * max_slots * ssm_per_slot;
    const size_t stage_conv_n = static_cast<size_t>(num_steps) * step_conv_stride;
    const size_t stage_ssm_n = static_cast<size_t>(num_steps) * step_ssm_stride;

    Xorshift32 rng(0x1005u);
    std::vector<half> h_base_conv(base_conv_n);
    std::vector<float> h_base_ssm(base_ssm_n);
    std::vector<half> h_stage_conv(stage_conv_n);
    std::vector<float> h_stage_ssm(stage_ssm_n);
    fill_rand_f16(h_base_conv, rng, -0.5f, 0.5f);
    fill_rand_f32(h_base_ssm, rng, -0.5f, 0.5f);
    fill_rand_f16(h_stage_conv, rng, -1.0f, 1.0f);
    fill_rand_f32(h_stage_ssm, rng, -1.0f, 1.0f);

    // Poison target_slot in base buffers with NaN before launch.
    std::vector<half> h_base_conv_init = h_base_conv;
    std::vector<float> h_base_ssm_init = h_base_ssm;
    __half_raw nan16_raw;
    nan16_raw.x = 0x7E00u;
    half f16_nan(nan16_raw);
    float f32_nan;
    uint32_t nan32 = 0x7FC00000u;
    std::memcpy(&f32_nan, &nan32, sizeof(float));

    for (int li = 0; li < num_layers; ++li) {
        size_t ls = static_cast<size_t>(li) * max_slots + target_slot;
        for (int64_t i = 0; i < conv_per_slot; ++i) h_base_conv_init[ls * conv_per_slot + i] = f16_nan;
        for (int64_t i = 0; i < ssm_per_slot; ++i) h_base_ssm_init[ls * ssm_per_slot + i] = f32_nan;
    }

    half *d_bc = nullptr, *d_sc = nullptr;
    float *d_bs = nullptr, *d_ss = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bc, base_conv_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bs, base_ssm_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc, stage_conv_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ss, stage_ssm_n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_bc, h_base_conv_init.data(), base_conv_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bs, h_base_ssm_init.data(), base_ssm_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_stage_conv.data(), stage_conv_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ss, h_stage_ssm.data(), stage_ssm_n * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_commit_step_all(
        d_bc, d_bs, d_sc, d_ss, step_idx, target_slot, max_slots,
        step_conv_stride, step_ssm_stride, conv_per_slot, ssm_per_slot, num_layers, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_bc(base_conv_n);
    std::vector<float> got_bs(base_ssm_n);
    CUDA_CHECK(cudaMemcpy(got_bc.data(), d_bc, base_conv_n * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_bs.data(), d_bs, base_ssm_n * sizeof(float), cudaMemcpyDeviceToHost));

    // Only target_slot is updated from step_idx; other slots remain unchanged.
    std::vector<float> ref_bc(base_conv_n), ref_bs = h_base_ssm;
    for (size_t i = 0; i < base_conv_n; ++i) ref_bc[i] = f16_to_f32(h_base_conv[i]);
    for (int li = 0; li < num_layers; ++li) {
        size_t dst_ls = static_cast<size_t>(li) * max_slots + target_slot;
        size_t src_c = static_cast<size_t>(step_idx) * step_conv_stride + static_cast<size_t>(li) * conv_per_slot;
        size_t src_s = static_cast<size_t>(step_idx) * step_ssm_stride + static_cast<size_t>(li) * ssm_per_slot;
        for (int64_t i = 0; i < conv_per_slot; ++i) ref_bc[dst_ls * conv_per_slot + i] = f16_to_f32(h_stage_conv[src_c + i]);
        for (int64_t i = 0; i < ssm_per_slot; ++i) ref_bs[dst_ls * ssm_per_slot + i] = h_stage_ssm[src_s + i];
    }

    ErrStats ec = compute_err_f16(got_bc.data(), ref_bc.data(), base_conv_n);
    ErrStats es = compute_err_f32(got_bs.data(), ref_bs.data(), base_ssm_n);
    float max_err = std::max(ec.max_abs, es.max_abs);
    float rel_l2 = std::max(ec.rel_l2, es.rel_l2);
    bool ok = !has_nonfinite_f16(got_bc) && !has_nonfinite_f32(got_bs) && max_err == 0.0f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gdn_commit_step_all(
            d_bc, d_bs, d_sc, d_ss, step_idx, target_slot, max_slots,
            step_conv_stride, step_ssm_stride, conv_per_slot, ssm_per_slot, num_layers, nullptr));
    }, args.warmup, args.iters);

    report_case("es_gdn_commit_step_all", ok, max_err, rel_l2,
                us, static_cast<double>(num_layers * (conv_per_slot * 4 + ssm_per_slot * 8)), 0.0, fails);

    CUDA_CHECK(cudaFree(d_bc));
    CUDA_CHECK(cudaFree(d_bs));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_ss));
}

void test_gdn_state_pack_unpack_bf16(const TestArgs& args, int& fails) {
    const int64_t numel = 4096 + 17;
    Xorshift32 rng(0x1008u);
    std::vector<float> h_src(static_cast<size_t>(numel));
    fill_rand_f32(h_src, rng, -2.0f, 2.0f);

    float *d_src = nullptr, *d_dst = nullptr;
    __nv_bfloat16* d_bf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, static_cast<size_t>(numel) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bf16, static_cast<size_t>(numel) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dst, static_cast<size_t>(numel) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), static_cast<size_t>(numel) * sizeof(float), cudaMemcpyHostToDevice));

    // Pack FP32 -> BF16
    poison_bf16_dev(d_bf16, static_cast<size_t>(numel));
    ES_CHECK(es_gdn_state_pack_bf16(d_src, d_bf16, numel, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_bf16(static_cast<size_t>(numel));
    CUDA_CHECK(cudaMemcpy(got_bf16.data(), d_bf16, static_cast<size_t>(numel) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<float> ref_bf16_as_f32(static_cast<size_t>(numel));
    float pack_max_err = 0.0f;
    bool pack_nan = false;
    for (int64_t i = 0; i < numel; ++i) {
        __nv_bfloat16 r = f32_to_bf16(h_src[static_cast<size_t>(i)]);
        float rf = bf16_to_f32(r);
        float gf = bf16_to_f32(got_bf16[static_cast<size_t>(i)]);
        ref_bf16_as_f32[static_cast<size_t>(i)] = rf;
        if (std::isnan(gf) || std::isinf(gf)) pack_nan = true;
        pack_max_err = std::max(pack_max_err, std::fabs(gf - rf));
    }
    CudaTimer timer;
    float us_pack = timer.measure_us([&]() {
        ES_CHECK(es_gdn_state_pack_bf16(d_src, d_bf16, numel, nullptr));
    }, args.warmup, args.iters);
    report_case("es_gdn_state_pack_bf16", !pack_nan && pack_max_err == 0.0f, pack_max_err, 0.0f,
                us_pack, static_cast<double>(numel * 6), 0.0, fails);

    // Unpack BF16 -> FP32
    poison_f32_dev(d_dst, static_cast<size_t>(numel));
    ES_CHECK(es_gdn_state_unpack_bf16(d_bf16, d_dst, numel, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_dst(static_cast<size_t>(numel));
    CUDA_CHECK(cudaMemcpy(got_dst.data(), d_dst, static_cast<size_t>(numel) * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats eu = compute_err_f32(got_dst.data(), ref_bf16_as_f32.data(), static_cast<size_t>(numel));
    ErrStats ert = compute_err_f32(got_dst.data(), h_src.data(), static_cast<size_t>(numel));
    bool unpack_ok = !has_nonfinite_f32(got_dst) && eu.max_abs == 0.0f && ert.rel_l2 < 5e-3f;

    float us_unpack = timer.measure_us([&]() {
        ES_CHECK(es_gdn_state_unpack_bf16(d_bf16, d_dst, numel, nullptr));
    }, args.warmup, args.iters);
    report_case("es_gdn_state_unpack_bf16", unpack_ok, eu.max_abs, ert.rel_l2,
                us_unpack, static_cast<double>(numel * 6), 0.0, fails);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_bf16));
    CUDA_CHECK(cudaFree(d_dst));
}

void test_gdn_decode_graph_cross_phase(const TestArgs& /*args*/, int& fails) {
    Xorshift32 rng(0x6BA944u);
    const int32_t bsz = 1, dec_seq = 1, pre_seq = 128;
    const int32_t num_k_heads = 4, head_k_dim = 64, num_v_heads = 8, head_v_dim = 64;
    const int32_t num_gdn_layers = 1, slots = 2, group_factor = 2, layer_idx = 0;
    const int32_t width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int32_t conv_k = 4;

    std::vector<half> h_qkv((size_t)pre_seq * width);
    std::vector<half> h_cw((size_t)width * conv_k), h_cb((size_t)width);
    std::vector<half> h_a((size_t)pre_seq * num_v_heads), h_b((size_t)pre_seq * num_v_heads);
    std::vector<float> h_Alog((size_t)num_v_heads), h_dt((size_t)num_v_heads);
    std::vector<half> h_norm_w((size_t)head_v_dim), h_z((size_t)num_v_heads * head_v_dim);
    fill_rand_f16(h_qkv, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.2f, 0.2f);
    fill_rand_f16(h_b, rng, -0.2f, 0.2f);
    fill_rand_f32(h_Alog, rng, -1.0f, 0.0f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);
    fill_rand_f16(h_norm_w, rng, 0.5f, 1.5f);
    fill_rand_f16(h_z, rng, -0.5f, 0.5f);

    const size_t conv_elems = (size_t)slots * width * conv_k;
    const size_t ssm_elems = (size_t)slots * num_v_heads * head_k_dim * head_v_dim;
    const size_t dec_out_bytes = (size_t)num_v_heads * head_v_dim * sizeof(half);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_conv_init = nullptr, *d_conv = nullptr;
    half *d_ssm_init = nullptr, *d_ssm = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_out_dec = nullptr, *d_out_pre = nullptr, *d_norm_w = nullptr, *d_z = nullptr, *d_norm_out = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr;
    int32_t *d_slot_dec = nullptr, *d_slot_pre = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_init, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_init, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_dec, dec_out_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_pre, (size_t)pre_seq * num_v_heads * head_v_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_w, h_norm_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_norm_out, dec_out_bytes));
    CUDA_CHECK(cudaMalloc(&d_slot_dec, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slot_pre, sizeof(int32_t)));

    int32_t s0 = 0, s1 = 1;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_conv_init, 0, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_ssm_init, 0, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_w, h_norm_w.data(), h_norm_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot_dec, &s0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot_pre, &s1, sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = true;

    auto run_dec = [&](cudaStream_t s) -> bool {
        if (cudaMemcpyAsync(d_conv, d_conv_init, conv_elems * sizeof(half), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d_ssm, d_ssm_init, ssm_elems * sizeof(half), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        if (es_gdn_step_v2_f16state(
                d_qkv, d_cw, d_cb, d_conv, d_ssm, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slot_dec, d_out_dec,
                bsz, dec_seq, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                num_gdn_layers, slots, group_factor, layer_idx, 0, (es_stream_t)s) != ES_OK) return false;
        if (es_gdn_gated_rmsnorm_f16(
                d_out_dec, d_norm_w, d_z, d_norm_out,
                1, num_v_heads, head_v_dim, 1e-6f, 0, 0, (es_stream_t)s) != ES_OK) return false;
        return true;
    };

    if (!run_dec(stream) || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    std::vector<half> ref_out((size_t)num_v_heads * head_v_dim), got_out((size_t)num_v_heads * head_v_dim);
    CUDA_CHECK(cudaMemcpy(ref_out.data(), d_norm_out, dec_out_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok && !run_dec(stream)) ok = false;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) ok = false;
    if (ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;

    // Run GDN WY prefill (seqlen=128) between capture and replay.
    if (ok) {
        if (es_gdn_step_v2_f16state(
                d_qkv, d_cw, d_cb, d_conv, d_ssm, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slot_pre, d_out_pre,
                bsz, pre_seq, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                num_gdn_layers, slots, group_factor, layer_idx, 0, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    }

    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_norm_out, 0x7E, dec_out_bytes, stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_norm_out, dec_out_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(got_out.data(), ref_out.data(), dec_out_bytes) != 0) ok = false;
    }

    report_case("gdn_decode_graph_cross_phase", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_conv_init));
    CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_ssm_init));
    CUDA_CHECK(cudaFree(d_ssm));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out_dec));
    CUDA_CHECK(cudaFree(d_out_pre));
    CUDA_CHECK(cudaFree(d_norm_w));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_norm_out));
    CUDA_CHECK(cudaFree(d_slot_dec));
    CUDA_CHECK(cudaFree(d_slot_pre));
}

void test_gdn_wy_f16state_det10(const TestArgs& /*args*/, int& fails) {
    constexpr int kRuns = 10;
    Xorshift32 rng(0xDE76D4u);
    const int32_t bsz = 1, seq = 128;
    const int32_t num_k_heads = 4, head_k_dim = 64, num_v_heads = 8, head_v_dim = 64;
    const int32_t width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int32_t conv_k = 4;

    std::vector<half> h_qkv((size_t)seq * width), h_cw((size_t)width * conv_k), h_cb((size_t)width);
    std::vector<half> h_a((size_t)seq * num_v_heads), h_b((size_t)seq * num_v_heads);
    std::vector<float> h_Alog((size_t)num_v_heads), h_dt((size_t)num_v_heads);
    fill_rand_f16(h_qkv, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.2f, 0.2f);
    fill_rand_f16(h_b, rng, -0.2f, 0.2f);
    fill_rand_f32(h_Alog, rng, -1.0f, 0.0f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    const size_t conv_elems = (size_t)width * conv_k;
    const size_t ssm_elems = (size_t)num_v_heads * head_k_dim * head_v_dim;
    const size_t out_bytes = (size_t)seq * num_v_heads * head_v_dim * sizeof(half);
    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_conv = nullptr, *d_ssm = nullptr;
    half *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slot = nullptr;
    int32_t s0 = 0;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv, conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm, ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_slot, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot, &s0, sizeof(int32_t), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<half> ref((size_t)seq * num_v_heads * head_v_dim), cur((size_t)seq * num_v_heads * head_v_dim);
    for (int run = 0; run < kRuns; ++run) {
        CUDA_CHECK(cudaMemset(d_conv, 0, conv_elems * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_ssm, 0, ssm_elems * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
        ES_CHECK(es_gdn_step_v2_f16state(
            d_qkv, d_cw, d_cb, d_conv, d_ssm, nullptr, nullptr,
            d_a, d_b, d_Alog, d_dt, d_slot, d_out,
            bsz, seq, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            1, 1, 2, 0, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
        if (run == 0) ref = cur;
        else if (std::memcmp(ref.data(), cur.data(), out_bytes) != 0) ok = false;
    }
    report_case("gdn_wy_f16state_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_ssm));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_slot));
}

void test_gdn_hotpath_sabotage_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);

    const int32_t rows = 16, num_heads = 16, head_dim = 128;
    const size_t n = (size_t)rows * num_heads * head_dim;
    const float eps = 1e-6f;
    Xorshift32 rng(0xB07A9Eu);
    std::vector<half> h_x(n), h_z(n), h_w(head_dim);
    fill_rand_f16(h_x, rng, -1.0f, 1.0f);
    fill_rand_f16(h_z, rng, -1.0f, 1.0f);
    fill_rand_f16(h_w, rng, 0.5f, 1.5f);

    law33::GuardedBuf<half> g_x(n), g_z(n), g_w(head_dim), g_out_ref(n), g_out_sab(n);
    g_x.upload(h_x);
    g_z.upload(h_z);
    g_w.upload(h_w);
    g_out_ref.poison_and_verify(1);
    g_out_sab.poison_and_verify(2);

    ES_CHECK(es_gdn_gated_rmsnorm_f16(g_x.cptr(), g_w.cptr(), g_z.cptr(), g_out_ref.ptr(),
                                      rows, num_heads, head_dim, eps, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ref = g_out_ref.download();
    bool ok_fin = true;
    for (half h : ref) {
        if (!std::isfinite(f16_to_f32(h))) { ok_fin = false; break; }
    }
    bool ok_can = g_out_ref.verify_canaries("hotpath_rmsnorm_ref");

    // Negative-control sabotage arm: flip gate mode (SiLU=0 vs Sigmoid=1) and assert divergence.
    ES_CHECK(es_gdn_gated_rmsnorm_f16(g_x.cptr(), g_w.cptr(), g_z.cptr(), g_out_sab.ptr(),
                                      rows, num_heads, head_dim, eps, 0, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto sab = g_out_sab.download();
    float sab_diff = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sab_diff = std::max(sab_diff, std::fabs(f16_to_f32(ref[i]) - f16_to_f32(sab[i])));
    }
    bool sab_caught = (sab_diff > 1e-2f) && g_out_sab.verify_canaries("hotpath_rmsnorm_sab");
    report_case("hotpath_rmsnorm_sabotage_gate_mode_red", ok_fin && ok_can && sab_caught,
                sab_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    const double bytes_moved = static_cast<double>(3u * n + (size_t)head_dim) * sizeof(half);
    auto rm = law33::measure_roofline(3, 20, bytes_moved, [&]() {
        ES_CHECK(es_gdn_gated_rmsnorm_f16(g_x.cptr(), g_w.cptr(), g_z.cptr(), g_out_ref.ptr(),
                                          rows, num_heads, head_dim, eps, 0, 0, nullptr));
    });
    law33::report_roofline("hotpath_gated_rmsnorm_roofline", ok_fin && ok_can,
                           ok_fin && ok_can ? 0.0 : 1.0, 0.0, rm,
                           "gated RMSNorm 16x16x128 L2-hot vec read/write", fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gdn_hotpath (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    test_gdn_step_v2_f16state_fused_norm_had(args, fails);
    test_gdn_gated_rmsnorm_f16(args, fails);
    test_gdn_gated_rmsnorm_suh_had(args, fails);
    test_gdn_commit_step_all(args, fails);
    test_gdn_state_pack_unpack_bf16(args, fails);
    test_gdn_decode_graph_cross_phase(args, fails);
    test_gdn_wy_f16state_det10(args, fails);
    test_gdn_hotpath_sabotage_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
