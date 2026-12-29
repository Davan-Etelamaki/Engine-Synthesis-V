// Scope: GDN INT8 state quantization/step and INT8 error-feedback (EF) pack/unpack/decode suite.
// Targets: es_gdn_state_{quant,dequant}_i8, es_gdn_step_v2_int8state, es_gdn_v2_{pack,unpack}_int8_ef*, es_gdn_v2_decode_int8_ef_f16.
// Invariants: max_abs/rel_l2 vs FP32 ref, NaN poison+canary readback, sabotage divergence, and CUDA-event roofline.
#include "es_kernels/gdn.h"
#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
es_status_t es_gdn_state_quant_i8(
    const float* ssm_f32,
    int8_t* ssm_i8,
    float* ssm_scales,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream);

es_status_t es_gdn_state_dequant_i8(
    const int8_t* ssm_i8,
    const float* ssm_scales,
    float* ssm_f32,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream);

es_status_t es_gdn_step_v2_int8state(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    int8_t* base_ssm_i8,
    float* base_ssm_scales,
    void* stage_conv_state,
    int8_t* stage_ssm_i8,
    float* stage_ssm_scales,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    es_stream_t stream);

int es_gdn_v2_pack_int8_ef_from_f16(
    const void* ssm_f16,
    int8_t* ssm_i8,
    float* ssm_scales,
    uint8_t* ssm_err_i4,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream);

int es_gdn_v2_unpack_int8_ef_to_f16(
    const int8_t* ssm_i8,
    const float* ssm_scales,
    const uint8_t* ssm_err_i4,
    void* ssm_f16,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream);

int es_gdn_v2_decode_int8_ef_f16(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    int8_t* base_ssm_i8,
    float* base_ssm_scales,
    uint8_t* base_ssm_err_i4,
    void* stage_conv_state,
    int8_t* stage_ssm_i8,
    float* stage_ssm_scales,
    uint8_t* stage_ssm_err_i4,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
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


void run_gdn_int8_state_exact(int32_t vh, int32_t kh, int32_t d, int& fails) {
    Xorshift32 rng(0x18D4u + (uint32_t)vh * 13u);
    const int32_t bsz = 1;
    const int32_t steps = 16;
    const int32_t num_layers = 1, slots = 1, layer_idx = 0;
    const int32_t gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;
    const int64_t scale_elems = (int64_t)vh * d * (d / 64);

    std::vector<half> h_qkv((size_t)steps * width);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_conv0((size_t)conv_elems);
    std::vector<float> h_ssm0((size_t)ssm_elems);
    std::vector<half> h_a((size_t)steps * vh), h_b((size_t)steps * vh);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_ssm0, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    std::vector<half> ref_conv = h_conv0;
    std::vector<float> ref_ssm = h_ssm0;
    std::vector<float> ref_out;
    ref_gdn_step_seq(h_qkv, h_cw, h_cb, ref_conv, ref_ssm,
                     h_a, h_b, h_Alog, h_dt, steps, kh, d, vh, d, gf, ref_out);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bconv = nullptr, *d_sconv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    float *d_ssm_f32 = nullptr, *d_bscale = nullptr, *d_sscale = nullptr, *d_Alog = nullptr, *d_dt = nullptr;
    int8_t *d_bi8 = nullptr, *d_si8 = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_f32, (size_t)ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bi8, (size_t)ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_si8, (size_t)ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_bscale, (size_t)scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sscale, (size_t)scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)steps * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_f32, h_ssm0.data(), (size_t)ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_state_quant_i8(d_ssm_f32, d_bi8, d_bscale, (int64_t)vh * d, d, nullptr));

    // Run 16 single-token decode steps (requantizing state every token).
    for (int s = 0; s < steps; ++s) {
        ES_CHECK(es_gdn_step_v2_int8state(
            d_qkv + (size_t)s * width, d_cw, d_cb,
            d_bconv, d_bi8, d_bscale,
            d_sconv, d_si8, d_sscale,
            d_a + (size_t)s * vh, d_b + (size_t)s * vh, d_Alog, d_dt, d_slots,
            d_out + (size_t)s * vh * d,
            bsz, 1, kh, d, vh, d, num_layers, slots, gf, layer_idx, 0, nullptr));
    }
    ES_CHECK(es_gdn_state_dequant_i8(d_bi8, d_bscale, d_ssm_f32, (int64_t)vh * d, d, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out((size_t)steps * vh * d);
    std::vector<half> got_conv((size_t)conv_elems);
    std::vector<float> got_ssm((size_t)ssm_elems);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_conv.data(), d_bconv, got_conv.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_ssm_f32, got_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref_cf((size_t)conv_elems);
    for (int64_t i = 0; i < conv_elems; ++i) ref_cf[i] = f16_to_f32(ref_conv[i]);
    ErrStats eo = compute_err_f16(got_out.data(), ref_out.data(), got_out.size());
    ErrStats ec = compute_err_f16(got_conv.data(), ref_cf.data(), (size_t)conv_elems);
    ErrStats es = compute_err_f32(got_ssm.data(), ref_ssm.data(), (size_t)ssm_elems);

    float mx = std::max(eo.max_abs, std::max(ec.max_abs, es.max_abs));
    float rl2 = std::max(eo.rel_l2, es.rel_l2);
    bool pass = (eo.rel_l2 < 2.5e-2f && es.rel_l2 < 2.5e-2f && ec.max_abs < 1e-3f && mx < 5.0e-2f);
    char label[64];
    std::snprintf(label, sizeof(label), "gdn_v2_int8state_dec16_vh%d_kh%d_d%d", vh, kh, d);
    report_case(label, pass, mx, rl2, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_sconv));
    CUDA_CHECK(cudaFree(d_ssm_f32));
    CUDA_CHECK(cudaFree(d_bi8));   CUDA_CHECK(cudaFree(d_si8));
    CUDA_CHECK(cudaFree(d_bscale)); CUDA_CHECK(cudaFree(d_sscale));
    CUDA_CHECK(cudaFree(d_a));     CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));  CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));   CUDA_CHECK(cudaFree(d_slots));
}

void run_gdn_int8_state_bench(int32_t vh, int32_t kh, int32_t d, int32_t bsz, const TestArgs& args, int& fails) {
    Xorshift32 rng(0x18B0u + (uint32_t)vh * 31u + (uint32_t)bsz);
    const int32_t num_layers = 36;
    const int32_t slots = bsz;
    const int32_t gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;
    const int64_t scale_elems = (int64_t)vh * d * (d / 64);

    std::vector<half> h_qkv((size_t)bsz * width);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_a((size_t)bsz * vh), h_b((size_t)bsz * vh);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_slots((size_t)bsz);
    for (int i = 0; i < bsz; ++i) h_slots[i] = i;

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bconv = nullptr, *d_bssm_f16 = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    int8_t* d_bssm_i8 = nullptr;
    float *d_bscales = nullptr, *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)num_layers * slots * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm_f16, (size_t)num_layers * slots * ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm_i8, (size_t)num_layers * slots * ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_bscales, (size_t)num_layers * slots * scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)bsz * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bconv, 0, (size_t)num_layers * slots * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_bssm_f16, 0, (size_t)num_layers * slots * ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_bssm_i8, 0, (size_t)num_layers * slots * ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMemset(d_bscales, 0, (size_t)num_layers * slots * scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int wu = std::max(args.warmup, 3);
    const int it = std::max(args.iters, 10);
    CudaTimer timer;

    const double conv_bytes = (double)bsz * conv_elems * sizeof(half);
    const double f16_bytes_layer = (double)bsz * ssm_elems * sizeof(half);
    const double i8_bytes_layer = (double)bsz * (ssm_elems * sizeof(int8_t) + scale_elems * sizeof(float));

    float us_f16_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK(es_gdn_step_v2_f16state(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm_f16, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, 1, kh, d, vh, d, num_layers, slots, gf, L, 0, nullptr));
        }
    }, wu, it);

    float us_i8_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK(es_gdn_step_v2_int8state(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm_i8, d_bscales, nullptr, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, 1, kh, d, vh, d, num_layers, slots, gf, L, 0, nullptr));
        }
    }, wu, it);

    char lbl_f16[64], lbl_i8[64];
    std::snprintf(lbl_f16, sizeof(lbl_f16), "bench_gdn_f16_L36_b%d_vh%d_d%d", bsz, vh, d);
    std::snprintf(lbl_i8, sizeof(lbl_i8), "bench_gdn_i8_L36_b%d_vh%d_d%d", bsz, vh, d);
    report_case(lbl_f16, true, 0.0f, 0.0f, us_f16_36,
                (double)num_layers * (2.0 * f16_bytes_layer + 2.0 * conv_bytes), 0.0, fails);
    report_case(lbl_i8, true, 0.0f, 0.0f, us_i8_36,
                (double)num_layers * (2.0 * i8_bytes_layer + 2.0 * conv_bytes), 0.0, fails);
    std::printf("  INT8 vs FP16 state (L=36, b=%d, vh=%d): %.2fx (%.1f vs %.1f us total, %.2f vs %.2f us/layer)\n",
                bsz, vh, us_f16_36 / us_i8_36, us_i8_36, us_f16_36,
                us_i8_36 / num_layers, us_f16_36 / num_layers);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv));    CUDA_CHECK(cudaFree(d_bssm_f16));
    CUDA_CHECK(cudaFree(d_bssm_i8));  CUDA_CHECK(cudaFree(d_bscales));
    CUDA_CHECK(cudaFree(d_a));        CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));     CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));      CUDA_CHECK(cudaFree(d_slots));
}

void run_gdn_int8_ef_exact(int32_t vh, int32_t kh, int32_t d, int& fails) {
    Xorshift32 rng(0xEF32u + (uint32_t)vh * 17u);
    const int32_t bsz = 1;
    const int32_t steps = 32;
    const int32_t num_layers = 1, slots = 1, layer_idx = 0;
    const int32_t gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;
    const int64_t scale_elems = (int64_t)vh * d * (d / 64);
    const int64_t err_elems = (int64_t)vh * d * (d / 2);

    std::vector<half> h_qkv((size_t)steps * width);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_conv0((size_t)conv_elems);
    std::vector<half> h_ssm0_f16((size_t)ssm_elems);
    std::vector<float> h_ssm0((size_t)ssm_elems);
    std::vector<half> h_a((size_t)steps * vh), h_b((size_t)steps * vh);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_conv0, rng, -0.3f, 0.3f);
    fill_rand_f16(h_ssm0_f16, rng, -0.1f, 0.1f);
    for (int64_t i = 0; i < ssm_elems; ++i) h_ssm0[i] = f16_to_f32(h_ssm0_f16[i]);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    std::vector<half> ref_conv = h_conv0;
    std::vector<float> ref_ssm = h_ssm0;
    std::vector<float> ref_out;
    ref_gdn_step_seq(h_qkv, h_cw, h_cb, ref_conv, ref_ssm,
                     h_a, h_b, h_Alog, h_dt, steps, kh, d, vh, d, gf, ref_out);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bconv_n = nullptr, *d_bconv_ef = nullptr, *d_a = nullptr, *d_b = nullptr;
    half *d_out_n = nullptr, *d_out_ef = nullptr, *d_ssm_f16 = nullptr;
    float *d_ssm_f32 = nullptr, *d_sc_n = nullptr, *d_sc_ef = nullptr, *d_Alog = nullptr, *d_dt = nullptr;
    int8_t *d_i8_n = nullptr, *d_i8_ef = nullptr;
    uint8_t *d_err_ef = nullptr;
    int32_t *d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv_n, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv_ef, (size_t)conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_f16, (size_t)ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm_f32, (size_t)ssm_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_i8_n, (size_t)ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_i8_ef, (size_t)ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_sc_n, (size_t)scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc_ef, (size_t)scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_err_ef, (size_t)err_elems * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_n, (size_t)steps * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_ef, (size_t)steps * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv_n, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bconv_ef, h_conv0.data(), (size_t)conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_f16, h_ssm0_f16.data(), (size_t)ssm_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm_f32, h_ssm0.data(), (size_t)ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Pack initial state for naive INT8 and INT8+EF4
    ES_CHECK(es_gdn_state_quant_i8(d_ssm_f32, d_i8_n, d_sc_n, (int64_t)vh * d, d, nullptr));
    ES_CHECK((es_status_t)es_gdn_v2_pack_int8_ef_from_f16(
        d_ssm_f16, d_i8_ef, d_sc_ef, d_err_ef, (int64_t)vh * d, d, nullptr));

    // Verify pack -> unpack roundtrip
    ES_CHECK((es_status_t)es_gdn_v2_unpack_int8_ef_to_f16(
        d_i8_ef, d_sc_ef, d_err_ef, d_ssm_f16, (int64_t)vh * d, d, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> rt_f16((size_t)ssm_elems);
    CUDA_CHECK(cudaMemcpy(rt_f16.data(), d_ssm_f16, (size_t)ssm_elems * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_rt = compute_err_f16(rt_f16.data(), h_ssm0.data(), (size_t)ssm_elems);
    report_case("gdn_v2_int8_ef_pack_unpack_f16", (e_rt.rel_l2 < 1.0e-3f), e_rt.max_abs, e_rt.rel_l2, 0.0f, 0.0, 0.0, fails);

    // Run 32 single-token autoregressive decode steps for both naive INT8 and INT8+EF4
    for (int s = 0; s < steps; ++s) {
        ES_CHECK(es_gdn_step_v2_int8state(
            d_qkv + (size_t)s * width, d_cw, d_cb,
            d_bconv_n, d_i8_n, d_sc_n,
            nullptr, nullptr, nullptr,
            d_a + (size_t)s * vh, d_b + (size_t)s * vh, d_Alog, d_dt, d_slots,
            d_out_n + (size_t)s * vh * d,
            bsz, 1, kh, d, vh, d, num_layers, slots, gf, layer_idx, 0, nullptr));
        ES_CHECK((es_status_t)es_gdn_v2_decode_int8_ef_f16(
            d_qkv + (size_t)s * width, d_cw, d_cb,
            d_bconv_ef, d_i8_ef, d_sc_ef, d_err_ef,
            nullptr, nullptr, nullptr, nullptr,
            d_a + (size_t)s * vh, d_b + (size_t)s * vh, d_Alog, d_dt, d_slots,
            d_out_ef + (size_t)s * vh * d,
            bsz, 1, kh, d, vh, d, num_layers, slots, gf, layer_idx, 0, nullptr));
    }
    ES_CHECK(es_gdn_state_dequant_i8(d_i8_n, d_sc_n, d_ssm_f32, (int64_t)vh * d, d, nullptr));
    ES_CHECK((es_status_t)es_gdn_v2_unpack_int8_ef_to_f16(
        d_i8_ef, d_sc_ef, d_err_ef, d_ssm_f16, (int64_t)vh * d, d, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out_n((size_t)steps * vh * d);
    std::vector<half> got_out_ef((size_t)steps * vh * d);
    std::vector<float> got_ssm_n((size_t)ssm_elems);
    std::vector<half> got_ssm_ef((size_t)ssm_elems);
    CUDA_CHECK(cudaMemcpy(got_out_n.data(), d_out_n, got_out_n.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_out_ef.data(), d_out_ef, got_out_ef.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm_n.data(), d_ssm_f32, got_ssm_n.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm_ef.data(), d_ssm_f16, got_ssm_ef.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats eo_n  = compute_err_f16(got_out_n.data(), ref_out.data(), got_out_n.size());
    ErrStats es_n  = compute_err_f32(got_ssm_n.data(), ref_ssm.data(), (size_t)ssm_elems);
    ErrStats eo_ef = compute_err_f16(got_out_ef.data(), ref_out.data(), got_out_ef.size());
    ErrStats es_ef = compute_err_f16(got_ssm_ef.data(), ref_ssm.data(), (size_t)ssm_elems);

    float rl2_ef = std::max(eo_ef.rel_l2, es_ef.rel_l2);
    float mx_ef  = std::max(eo_ef.max_abs, es_ef.max_abs);
    bool pass = (eo_ef.rel_l2 < 2.0e-3f && es_ef.rel_l2 < 2.0e-3f &&
                 es_ef.rel_l2 < es_n.rel_l2 * 0.25f);
    char label[64];
    std::snprintf(label, sizeof(label), "gdn_v2_int8_ef_dec32_vh%d_kh%d_d%d", vh, kh, d);
    report_case(label, pass, mx_ef, rl2_ef, 0.0f, 0.0, 0.0, fails);
    std::printf("  [INT8+EF4 32-step vh=%d] naive_i8(out=%.2e ssm=%.2e) vs ef4(out=%.2e ssm=%.2e) -> %.1fx lower state err\n",
                vh, eo_n.rel_l2, es_n.rel_l2, eo_ef.rel_l2, es_ef.rel_l2,
                es_n.rel_l2 / std::max(es_ef.rel_l2, 1e-12f));

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv_n));  CUDA_CHECK(cudaFree(d_bconv_ef));
    CUDA_CHECK(cudaFree(d_ssm_f16));  CUDA_CHECK(cudaFree(d_ssm_f32));
    CUDA_CHECK(cudaFree(d_i8_n));     CUDA_CHECK(cudaFree(d_i8_ef));
    CUDA_CHECK(cudaFree(d_sc_n));     CUDA_CHECK(cudaFree(d_sc_ef));
    CUDA_CHECK(cudaFree(d_err_ef));
    CUDA_CHECK(cudaFree(d_a));        CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));     CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out_n));    CUDA_CHECK(cudaFree(d_out_ef));
    CUDA_CHECK(cudaFree(d_slots));
}

void run_gdn_int8_ef_bench(int32_t vh, int32_t kh, int32_t d, int32_t bsz, const TestArgs& args, int& fails) {
    Xorshift32 rng(0xEFB0u + (uint32_t)vh * 31u + (uint32_t)bsz);
    const int32_t num_layers = 36;
    const int32_t slots = bsz;
    const int32_t gf = vh / kh;
    const int32_t width = 2 * kh * d + vh * d;
    const int64_t conv_elems = (int64_t)width * 4;
    const int64_t ssm_elems = (int64_t)vh * d * d;
    const int64_t scale_elems = (int64_t)vh * d * (d / 64);
    const int64_t err_elems = (int64_t)vh * d * (d / 2);

    std::vector<half> h_qkv((size_t)bsz * width);
    std::vector<half> h_cw((size_t)width * 4), h_cb((size_t)width);
    std::vector<half> h_a((size_t)bsz * vh), h_b((size_t)bsz * vh);
    std::vector<float> h_Alog((size_t)vh), h_dt((size_t)vh);
    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
    fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
    fill_rand_f32(h_dt, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_slots((size_t)bsz);
    for (int i = 0; i < bsz; ++i) h_slots[i] = i;

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_bconv = nullptr, *d_bssm_f16 = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    int8_t* d_bssm_i8 = nullptr;
    uint8_t* d_bssm_err = nullptr;
    float *d_bscales = nullptr, *d_Alog = nullptr, *d_dt = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bconv, (size_t)num_layers * slots * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm_f16, (size_t)num_layers * slots * ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bssm_i8, (size_t)num_layers * slots * ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_bscales, (size_t)num_layers * slots * scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bssm_err, (size_t)num_layers * slots * err_elems * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)bsz * vh * d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bconv, 0, (size_t)num_layers * slots * conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_bssm_f16, 0, (size_t)num_layers * slots * ssm_elems * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_bssm_i8, 0, (size_t)num_layers * slots * ssm_elems * sizeof(int8_t)));
    CUDA_CHECK(cudaMemset(d_bscales, 0, (size_t)num_layers * slots * scale_elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bssm_err, 0, (size_t)num_layers * slots * err_elems * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int wu = std::max(args.warmup, 3);
    const int it = std::max(args.iters, 10);
    CudaTimer timer;

    const double conv_bytes = (double)bsz * conv_elems * sizeof(half);
    const double f16_bytes_layer = (double)bsz * ssm_elems * sizeof(half);
    const double ef_bytes_layer = (double)bsz * (ssm_elems * sizeof(int8_t) + scale_elems * sizeof(float) + err_elems * sizeof(uint8_t));

    float us_f16_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK(es_gdn_step_v2_f16state(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm_f16, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, 1, kh, d, vh, d, num_layers, slots, gf, L, 0, nullptr));
        }
    }, wu, it);

    float us_ef_36 = timer.measure_us([&]() {
        for (int L = 0; L < num_layers; ++L) {
            ES_CHECK((es_status_t)es_gdn_v2_decode_int8_ef_f16(
                d_qkv, d_cw, d_cb, d_bconv, d_bssm_i8, d_bscales, d_bssm_err,
                nullptr, nullptr, nullptr, nullptr,
                d_a, d_b, d_Alog, d_dt, d_slots, d_out,
                bsz, 1, kh, d, vh, d, num_layers, slots, gf, L, 0, nullptr));
        }
    }, wu, it);

    char lbl_ef[64];
    std::snprintf(lbl_ef, sizeof(lbl_ef), "bench_gdn_i8_ef_L36_b%d_vh%d_d%d", bsz, vh, d);
    report_case(lbl_ef, true, 0.0f, 0.0f, us_ef_36,
                (double)num_layers * (2.0 * ef_bytes_layer + 2.0 * conv_bytes), 0.0, fails);
    std::printf("  INT8+EF4 vs FP16 state (L=36, b=%d, vh=%d): %.2fx (%.1f vs %.1f us total, %.2f vs %.2f us/layer, BW=%.0f%% of FP16)\n",
                bsz, vh, us_f16_36 / us_ef_36, us_ef_36, us_f16_36,
                us_ef_36 / num_layers, us_f16_36 / num_layers,
                100.0 * ef_bytes_layer / f16_bytes_layer);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv));    CUDA_CHECK(cudaFree(d_bssm_f16));
    CUDA_CHECK(cudaFree(d_bssm_i8));
    CUDA_CHECK(cudaFree(d_bscales));
    CUDA_CHECK(cudaFree(d_bssm_err));
    CUDA_CHECK(cudaFree(d_a));        CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));     CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));      CUDA_CHECK(cudaFree(d_slots));
}



void run_int8_ef_law33_sabotage_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);
    const int32_t vh = 48, d = 128;
    const size_t ssm_n = (size_t)vh * d * d;
    const size_t sc_n = (size_t)vh * d * (d / 64);
    Xorshift32 rng(0x18EF99u);
    std::vector<float> h_ssm(ssm_n);
    fill_rand_f32(h_ssm, rng, -0.3f, 0.3f);

    law33::GuardedBuf<float> g_ssm(ssm_n), g_deq(ssm_n), g_deq_sab(ssm_n), g_sc(sc_n);
    law33::GuardedBuf<int8_t> g_i8(ssm_n);
    g_ssm.upload(h_ssm);
    g_deq.poison_and_verify(1);
    g_deq_sab.poison_and_verify(2);

    ES_CHECK(es_gdn_state_quant_i8(g_ssm.cptr(), g_i8.ptr(), g_sc.ptr(), (int64_t)vh * d, d, nullptr));
    ES_CHECK(es_gdn_state_dequant_i8(g_i8.cptr(), g_sc.cptr(), g_deq.ptr(), (int64_t)vh * d, d, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto deq = g_deq.download();
    bool fin_ok = true;
    for (float v : deq) if (!std::isfinite(v)) { fin_ok = false; break; }
    bool can_ok = g_i8.verify_canaries("i8_state") && g_deq.verify_canaries("i8_deq");

    // Negative-control sabotage arm: scale factor * 4.0 and verify dequantized state diverges.
    auto sc_sab = g_sc.download();
    for (float& s : sc_sab) s *= 4.0f;
    g_sc.upload(sc_sab);
    ES_CHECK(es_gdn_state_dequant_i8(g_i8.cptr(), g_sc.cptr(), g_deq_sab.ptr(), (int64_t)vh * d, d, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto deq_sab = g_deq_sab.download();
    float sab_diff = 0.0f;
    for (size_t i = 0; i < ssm_n; ++i) sab_diff = std::max(sab_diff, std::fabs(deq[i] - deq_sab[i]));
    bool sab_ok = (sab_diff > 0.1f) && g_deq_sab.verify_canaries("i8_deq_sab");
    report_case("gdn_i8_dequant_sabotage_scale_red", fin_ok && can_ok && sab_ok, sab_diff, 0.0f, 0.0f, 0.0, 0.0, fails);

    const double bytes_moved = static_cast<double>(ssm_n * sizeof(int8_t) + (sc_n + ssm_n) * sizeof(float));
    auto rm = law33::measure_roofline(3, 20, bytes_moved, [&]() {
        ES_CHECK(es_gdn_state_dequant_i8(g_i8.cptr(), g_sc.cptr(), g_deq.ptr(), (int64_t)vh * d, d, nullptr));
    });
    law33::report_roofline("gdn_i8_dequant_roofline", fin_ok && can_ok,
                           fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                           "INT8 SSM dequant 48x128x128 bytes moved", fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gdn_int8_and_ef (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_gdn_int8_state_exact(32, 16, 128, fails);
    run_gdn_int8_state_exact(48, 16, 128, fails);
    run_gdn_int8_state_bench(32, 16, 128, 1, args, fails);
    run_gdn_int8_state_bench(48, 16, 128, 1, args, fails);
    run_gdn_int8_state_bench(48, 16, 128, 8, args, fails);
    run_gdn_int8_ef_exact(48, 16, 128, fails);
    run_gdn_int8_ef_bench(48, 16, 128, 1, args, fails);
    run_gdn_int8_ef_bench(48, 16, 128, 8, args, fails);
    run_int8_ef_law33_sabotage_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
