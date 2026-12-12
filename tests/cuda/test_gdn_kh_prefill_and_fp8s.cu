#include "test_common.cuh"

extern "C" {

es_status_t es_gdn_prefill_kh_direct_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* stage_conv_state,
    void* stage_ssm_state,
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
    int32_t state_is_f16,
    es_stream_t stream);

es_status_t es_gdn_step_v2_fp8s_state(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* base_ssm_scales,
    void* stage_conv_state,
    void* stage_ssm_state,
    void* stage_ssm_scales,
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
    int32_t mode,
    uint64_t fp32_mask,
    es_stream_t stream);

}  // extern "C"

namespace {

constexpr int32_t kConvK = 4;

inline float host_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float host_softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

void gdn_cpu_ref(
    const std::vector<half>& qkv,
    const std::vector<half>& conv_w,
    const std::vector<half>& conv_b,
    std::vector<half>& conv_state,
    std::vector<float>& ssm_state,
    const std::vector<half>& a_proj,
    const std::vector<half>& b_proj,
    const std::vector<float>& A_log,
    const std::vector<float>& dt_bias,
    std::vector<float>& out_f32,
    int32_t bsz,
    int32_t seqlen,
    int32_t nk,
    int32_t dk,
    int32_t nv,
    int32_t dv,
    int32_t slots,
    int32_t layer_idx)
{
    const int32_t gf = nv / nk;
    const int32_t width = 2 * nk * dk + nv * dv;
    const int64_t conv_per_ls = (int64_t)width * kConvK;
    const int64_t ssm_per_ls  = (int64_t)nv * dk * dv;
    const float q_scale = 1.0f / std::sqrt((float)dk);

    out_f32.assign((size_t)bsz * seqlen * nv * dv, 0.0f);

    std::vector<float> q_buf((size_t)dk);
    std::vector<float> k_buf((size_t)dk);
    std::vector<float> v_buf((size_t)dv);

    for (int32_t b = 0; b < bsz; ++b) {
        int64_t ls = (int64_t)layer_idx * slots + b;
        half* c_ptr = conv_state.data() + ls * conv_per_ls;
        float* s_ptr = ssm_state.data() + ls * ssm_per_ls;

        for (int32_t t = 0; t < seqlen; ++t) {
            int64_t tok = (int64_t)b * seqlen + t;
            const half* row = qkv.data() + tok * width;

            for (int32_t kg = 0; kg < nk; ++kg) {
                float q2 = 0.0f;
                float k2 = 0.0f;
                for (int32_t i = 0; i < dk; ++i) {
                    int32_t qci = kg * dk + i;
                    int32_t kci = nk * dk + kg * dk + i;
                    half* cq = c_ptr + (int64_t)qci * kConvK;
                    half* ck = c_ptr + (int64_t)kci * kConvK;
                    cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = cq[3]; cq[3] = row[qci];
                    ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ck[3]; ck[3] = row[kci];

                    float sq = f16_to_f32(conv_b[qci]);
                    float sk = f16_to_f32(conv_b[kci]);
                    for (int32_t p = 0; p < kConvK; ++p) {
                        sq += f16_to_f32(cq[p]) * f16_to_f32(conv_w[(int64_t)qci * kConvK + p]);
                        sk += f16_to_f32(ck[p]) * f16_to_f32(conv_w[(int64_t)kci * kConvK + p]);
                    }
                    float qv = host_silu(sq);
                    float kv = host_silu(sk);
                    q_buf[i] = qv;
                    k_buf[i] = kv;
                    q2 += qv * qv;
                    k2 += kv * kv;
                }
                float inv_q = (1.0f / std::sqrt(q2 + 1e-6f)) * q_scale;
                float inv_k = 1.0f / std::sqrt(k2 + 1e-6f);
                for (int32_t i = 0; i < dk; ++i) {
                    q_buf[i] *= inv_q;
                    k_buf[i] *= inv_k;
                }

                for (int32_t g = 0; g < gf; ++g) {
                    int32_t h = kg * gf + g;
                    for (int32_t j = 0; j < dv; ++j) {
                        int32_t vci = 2 * nk * dk + h * dv + j;
                        half* cv = c_ptr + (int64_t)vci * kConvK;
                        cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = cv[3]; cv[3] = row[vci];
                        float sv = f16_to_f32(conv_b[vci]);
                        for (int32_t p = 0; p < kConvK; ++p) {
                            sv += f16_to_f32(cv[p]) * f16_to_f32(conv_w[(int64_t)vci * kConvK + p]);
                        }
                        v_buf[j] = host_silu(sv);
                    }

                    float a_in = f16_to_f32(a_proj[tok * nv + h]);
                    float b_in = f16_to_f32(b_proj[tok * nv + h]);
                    float decay = std::exp(-std::exp(A_log[h]) * host_softplus(a_in + dt_bias[h]));
                    float beta  = host_sigmoid(b_in);

                    float* sh = s_ptr + (int64_t)h * dk * dv;
                    for (int32_t j = 0; j < dv; ++j) {
                        float vp = 0.0f;
                        for (int32_t i = 0; i < dk; ++i) {
                            sh[(int64_t)i * dv + j] *= decay;
                            vp += sh[(int64_t)i * dv + j] * k_buf[i];
                        }
                        float delta = beta * (v_buf[j] - vp);
                        float op = 0.0f;
                        for (int32_t i = 0; i < dk; ++i) {
                            float sv = sh[(int64_t)i * dv + j] + k_buf[i] * delta;
                            sh[(int64_t)i * dv + j] = sv;
                            op += sv * q_buf[i];
                        }
                        out_f32[tok * (int64_t)nv * dv + (int64_t)h * dv + j] = op;
                    }
                }
            }
        }
    }
}

void test_kh_direct_prefill() {
    const int32_t bsz = 1;
    const int32_t seqlen = 256;
    const int32_t nk = 16;
    const int32_t nv = 32;
    const int32_t dk = 128;
    const int32_t dv = 128;
    const int32_t num_layers = 2;
    const int32_t slots = 2;
    const int32_t layer_idx = 1;
    const int32_t width = 2 * nk * dk + nv * dv;

    Xorshift32 rng(0x51A7C0DEu);
    std::vector<half> h_qkv((size_t)bsz * seqlen * width);
    std::vector<half> h_conv_w((size_t)width * kConvK);
    std::vector<half> h_conv_b((size_t)width);
    std::vector<half> h_a((size_t)bsz * seqlen * nv);
    std::vector<half> h_b((size_t)bsz * seqlen * nv);
    std::vector<float> h_A_log((size_t)nv);
    std::vector<float> h_dt_bias((size_t)nv);
    std::vector<half> h_conv_init((size_t)num_layers * slots * width * kConvK);
    std::vector<float> h_ssm_init((size_t)num_layers * slots * nv * dk * dv);

    fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
    fill_rand_f16(h_conv_w, rng, -0.3f, 0.3f);
    fill_rand_f16(h_conv_b, rng, -0.1f, 0.1f);
    fill_rand_f16(h_a, rng, -0.5f, 0.5f);
    fill_rand_f16(h_b, rng, -0.5f, 0.5f);
    fill_rand_f32(h_A_log, rng, -2.0f, -0.2f);
    fill_rand_f32(h_dt_bias, rng, -0.5f, 0.5f);
    fill_rand_f16(h_conv_init, rng, -0.2f, 0.2f);
    fill_rand_f32(h_ssm_init, rng, -0.15f, 0.15f);

    std::vector<half> ref_conv = h_conv_init;
    std::vector<float> ref_ssm = h_ssm_init;
    std::vector<float> ref_out;
    gdn_cpu_ref(h_qkv, h_conv_w, h_conv_b, ref_conv, ref_ssm,
                h_a, h_b, h_A_log, h_dt_bias, ref_out,
                bsz, seqlen, nk, dk, nv, dv, slots, layer_idx);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_a = nullptr, *d_b = nullptr, *d_conv = nullptr, *d_out = nullptr;
    float *d_A = nullptr, *d_dt = nullptr, *d_ssm = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_conv_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_A, h_A_log.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv, h_conv_init.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm, h_ssm_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)bsz * seqlen * nv * dv * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_conv_b.data(), h_conv_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A, h_A_log.data(), h_A_log.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt_bias.data(), h_dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv, h_conv_init.data(), h_conv_init.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssm, h_ssm_init.data(), h_ssm_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_prefill_kh_direct_v2(
        d_qkv, d_cw, d_cb, d_conv, d_ssm, nullptr, nullptr,
        d_a, d_b, d_A, d_dt, nullptr, d_out,
        bsz, seqlen, nk, dk, nv, dv, num_layers, slots, -1, layer_idx,
        0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out((size_t)bsz * seqlen * nv * dv);
    std::vector<float> got_ssm(h_ssm_init.size());
    std::vector<half> got_conv(h_conv_init.size());
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssm.data(), d_ssm, got_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_conv.data(), d_conv, got_conv.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats e_out = compute_err_f16(got_out.data(), ref_out.data(), ref_out.size());
    ErrStats e_ssm = compute_err_f32(got_ssm.data(), ref_ssm.data(), ref_ssm.size());
    float max_conv_diff = 0.0f;
    for (size_t i = 0; i < got_conv.size(); ++i) {
        float d = std::fabs(f16_to_f32(got_conv[i]) - f16_to_f32(ref_conv[i]));
        if (d > max_conv_diff) max_conv_diff = d;
    }

    std::printf("[kh_direct_prefill] rows=%d NK=%d NV=%d D=%d out_max=%.6f ssm_max=%.6f conv_max=%.6f\n",
                seqlen, nk, nv, dv, e_out.max_abs, e_ssm.max_abs, max_conv_diff);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_ssm));
    CUDA_CHECK(cudaFree(d_out));

    if (e_out.max_abs >= 1e-3f || e_ssm.max_abs >= 1e-3f || max_conv_diff > 1e-6f) {
        std::fprintf(stderr, "FAIL: kh_direct_prefill exceeded tolerance\n");
        std::exit(1);
    }
}

void test_fp8s_state_mode(int32_t mode, int32_t rows, float tol) {
    const int32_t bsz = 1;
    const int32_t nk = 4;
    const int32_t nv = 8;
    const int32_t dk = 128;
    const int32_t dv = 128;
    const int32_t num_layers = 2;
    const int32_t slots = 1;
    const int32_t layer_idx = 0;
    const int32_t width = 2 * nk * dk + nv * dv;

    Xorshift32 rng(0x20261212u ^ (uint32_t)(mode * 131 + rows * 17));
    std::vector<half> h_qkv((size_t)bsz * rows * width);
    std::vector<half> h_conv_w((size_t)width * kConvK);
    std::vector<half> h_conv_b((size_t)width);
    std::vector<half> h_a((size_t)bsz * rows * nv);
    std::vector<half> h_b((size_t)bsz * rows * nv);
    std::vector<float> h_A_log((size_t)nv);
    std::vector<float> h_dt_bias((size_t)nv);
    std::vector<half> h_conv_init((size_t)num_layers * slots * width * kConvK, f32_to_f16(0.0f));
    std::vector<float> h_ssm_zero((size_t)num_layers * slots * nv * dk * dv, 0.0f);

    fill_rand_f16(h_qkv, rng, -0.35f, 0.35f);
    fill_rand_f16(h_conv_w, rng, -0.25f, 0.25f);
    fill_rand_f16(h_conv_b, rng, -0.05f, 0.05f);
    fill_rand_f16(h_a, rng, -0.4f, 0.4f);
    fill_rand_f16(h_b, rng, -0.4f, 0.4f);
    fill_rand_f32(h_A_log, rng, -2.0f, -0.3f);
    fill_rand_f32(h_dt_bias, rng, -0.4f, 0.4f);

    // Run 2 consecutive calls (warm state store + compressed state load/update) to exercise both paths.
    std::vector<half> ref_conv = h_conv_init;
    std::vector<float> ref_ssm = h_ssm_zero;
    std::vector<float> ref_out1, ref_out2;
    gdn_cpu_ref(h_qkv, h_conv_w, h_conv_b, ref_conv, ref_ssm,
                h_a, h_b, h_A_log, h_dt_bias, ref_out1,
                bsz, rows, nk, dk, nv, dv, slots, layer_idx);
    gdn_cpu_ref(h_qkv, h_conv_w, h_conv_b, ref_conv, ref_ssm,
                h_a, h_b, h_A_log, h_dt_bias, ref_out2,
                bsz, rows, nk, dk, nv, dv, slots, layer_idx);

    half *d_qkv = nullptr, *d_cw = nullptr, *d_cb = nullptr;
    half *d_a = nullptr, *d_b = nullptr, *d_conv = nullptr, *d_out = nullptr;
    float *d_A = nullptr, *d_dt = nullptr;
    void *d_ssm = nullptr, *d_scales = nullptr;

    const size_t ssm_elems = (size_t)num_layers * slots * nv * dk * dv;
    const size_t ssm_bytes = (mode == 1) ? ssm_elems : (mode == 2 ? ssm_elems * sizeof(half) : ssm_elems * sizeof(float));
    const size_t sc_bytes  = (mode == 1)
        ? ((size_t)num_layers * slots * nv * dk * (dv / 32) * sizeof(float))
        : ((size_t)num_layers * slots * nv * dk * sizeof(uint8_t));

    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cb, h_conv_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_A, h_A_log.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv, h_conv_init.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ssm, ssm_bytes));
    CUDA_CHECK(cudaMalloc(&d_scales, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)bsz * rows * nv * dv * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_conv_b.data(), h_conv_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A, h_A_log.data(), h_A_log.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt_bias.data(), h_dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_conv, 0, h_conv_init.size() * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_ssm, 0, ssm_bytes));
    CUDA_CHECK(cudaMemset(d_scales, 0, sc_bytes));

    const uint64_t fp32_mask = (mode == 0) ? (1ULL << layer_idx) : 0ULL;
    const int32_t call_mode = (mode == 0) ? 1 : mode;

    ES_CHECK(es_gdn_step_v2_fp8s_state(
        d_qkv, d_cw, d_cb, d_conv, d_ssm, d_scales, nullptr, nullptr, nullptr,
        d_a, d_b, d_A, d_dt, nullptr, d_out,
        bsz, rows, nk, dk, nv, dv, num_layers, slots, -1, layer_idx,
        0, call_mode, fp32_mask, nullptr));
    ES_CHECK(es_gdn_step_v2_fp8s_state(
        d_qkv, d_cw, d_cb, d_conv, d_ssm, d_scales, nullptr, nullptr, nullptr,
        d_a, d_b, d_A, d_dt, nullptr, d_out,
        bsz, rows, nk, dk, nv, dv, num_layers, slots, -1, layer_idx,
        0, call_mode, fp32_mask, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out((size_t)bsz * rows * nv * dv);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e = compute_err_f16(got_out.data(), ref_out2.data(), ref_out2.size());

    std::printf("[fp8s_state] mode=%d rows=%d max_abs=%.6f rel_l2=%.6f tol=%.6f\n",
                mode, rows, e.max_abs, e.rel_l2, tol);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_conv));
    CUDA_CHECK(cudaFree(d_ssm));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_out));

    if (e.max_abs >= tol) {
        std::fprintf(stderr, "FAIL: fp8s_state mode=%d rows=%d exceeded tol=%.6f (got %.6f)\n",
                     mode, rows, tol, e.max_abs);
        std::exit(1);
    }
}

}  // namespace

int main() {
    test_kh_direct_prefill();

    const int32_t row_cases[3] = {1, 8, 32};
    for (int32_t r : row_cases) {
        test_fp8s_state_mode(1, r, 2e-2f);
        test_fp8s_state_mode(2, r, 5e-3f);
    }
    // Verify fp32_mask bypass routes to exact FP32 state.
    test_fp8s_state_mode(0, 8, 1e-3f);

    std::printf("PASS: test_gdn_kh_prefill_and_fp8s\n");
    return 0;
}
