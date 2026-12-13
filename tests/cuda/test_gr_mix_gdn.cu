#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {

es_status_t es_gdn_deltalog_step_f16state(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* conv_w,
    const void* conv_b,
    const void* a_log,
    const void* dt_bias,
    void* base_conv_state,
    const void* base_ssm_state,
    void* conv_ring,
    void* deltalog_k,
    void* deltalog_delta,
    void* deltalog_g,
    const int32_t* d_log_len,
    const int32_t* d_slots,
    const int32_t* d_parent_idx,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t max_slots,
    int32_t window_w,
    int32_t layer_idx,
    es_stream_t stream);

es_status_t es_gdn_deltalog_step_f32(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* conv_w,
    const void* conv_b,
    const void* a_log,
    const void* dt_bias,
    void* base_conv_state,
    const void* base_ssm_state,
    void* conv_ring,
    void* deltalog_k,
    void* deltalog_delta,
    void* deltalog_g,
    const int32_t* d_log_len,
    const int32_t* d_slots,
    const int32_t* d_parent_idx,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t max_slots,
    int32_t window_w,
    int32_t layer_idx,
    es_stream_t stream);

es_status_t es_gdn_deltalog_flush_all_f16state(
    void* base_conv_state,
    void* base_ssm_state,
    const void* conv_ring,
    const void* deltalog_k,
    const void* deltalog_delta,
    const void* deltalog_g,
    int32_t* d_log_len,
    int32_t target_slot,
    int32_t max_slots,
    int32_t num_gdn_layers,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t window_w,
    es_stream_t stream);

es_status_t es_gdn_deltalog_flush_all_f32(
    void* base_conv_state,
    void* base_ssm_state,
    const void* conv_ring,
    const void* deltalog_k,
    const void* deltalog_delta,
    const void* deltalog_g,
    int32_t* d_log_len,
    int32_t target_slot,
    int32_t max_slots,
    int32_t num_gdn_layers,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t window_w,
    es_stream_t stream);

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

void ref_gr_mix_row_f32(
    const float* s_row,
    const half* hc_norm_w,
    const half* down_w,
    const half* up_w,
    const half* inject_w,
    float rms_eps,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    float* post_out,
    float* mixed_out)
{
    const int32_t k_dim = hc_mult * hidden_dim;
    const float inv_hc = 1.0f / (float)hc_mult;
    std::vector<float> norm_s((size_t)k_dim);
    for (int h = 0; h < hc_mult; ++h) {
        const float* sh = s_row + (size_t)h * hidden_dim;
        float sq = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) sq += sh[d] * sh[d];
        float rmr = 1.0f / std::sqrt(sq / (float)hidden_dim + rms_eps);
        for (int d = 0; d < hidden_dim; ++d) {
            float nw = hc_norm_w ? (1.0f + f16_to_f32(hc_norm_w[(size_t)h * hidden_dim + d])) : 1.0f;
            norm_s[(size_t)h * hidden_dim + d] = sh[d] * rmr * nw;
        }
    }

    std::vector<float> t((size_t)lowrank, 0.0f);
    for (int m = 0; m < lowrank; ++m) {
        const half* dw = down_w + (size_t)m * k_dim;
        float acc = 0.0f;
        for (int k = 0; k < k_dim; ++k) acc = std::fma(norm_s[k], f16_to_f32(dw[k]), acc);
        t[m] = silu_host(acc * inv_hc);
    }

    if (inject_w && post_out) {
        for (int h = 0; h < hc_mult; ++h) {
            const half* iw = inject_w + (size_t)h * k_dim;
            float acc = 0.0f;
            for (int k = 0; k < k_dim; ++k) acc = std::fma(norm_s[k], f16_to_f32(iw[k]), acc);
            post_out[h] = 2.0f * sigmoid_host(acc * inv_hc);
        }
    }

    for (int d = 0; d < hidden_dim; ++d) mixed_out[d] = 0.0f;
    for (int h = 0; h < hc_mult; ++h) {
        for (int d = 0; d < hidden_dim; ++d) {
            int row_u = h * hidden_dim + d;
            const half* uw = up_w + (size_t)row_u * lowrank;
            float g = 0.0f;
            for (int m = 0; m < lowrank; ++m) g = std::fma(t[m], f16_to_f32(uw[m]), g);
            mixed_out[d] += sigmoid_host(g) * norm_s[row_u];
        }
    }
    for (int d = 0; d < hidden_dim; ++d) mixed_out[d] *= inv_hc;
}

void run_gr_int8_decode(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x6108u);
    const int32_t rows = 1;
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const int32_t k_groups = (k_dim + 127) / 128;
    const float eps = 1e-6f;

    std::vector<float> h_streams((size_t)rows * k_dim);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams, rng, -0.5f, 0.5f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.15f, 0.15f);
    fill_rand_f16(h_up, rng, -0.15f, 0.15f);
    fill_rand_f16(h_inj, rng, -0.15f, 0.15f);

    std::vector<float> ref_post((size_t)hc_mult), ref_mix((size_t)hidden_dim);
    ref_gr_mix_row_f32(h_streams.data(), h_nw.data(), h_down.data(), h_up.data(), h_inj.data(),
                       eps, hidden_dim, hc_mult, lowrank, ref_post.data(), ref_mix.data());

    float *d_streams = nullptr, *d_post = nullptr, *d_dots = nullptr;
    half *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr, *d_mix = nullptr;
    int8_t *d_down_i8 = nullptr, *d_up_i8 = nullptr, *d_inj_i8 = nullptr;
    half *d_down_sc = nullptr, *d_up_sc = nullptr, *d_inj_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down_i8, h_down.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_up_i8, h_up.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_inj_i8, h_inj.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_down_sc, (size_t)lowrank * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up_sc, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj_sc, (size_t)hc_mult * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_post, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots, (size_t)(lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_quant_hc_int8_g128(d_down, d_down_i8, d_down_sc, lowrank, k_dim, nullptr));
    ES_CHECK(es_quant_hc_int8_g128(d_inj, d_inj_i8, d_inj_sc, hc_mult, k_dim, nullptr));
    ES_CHECK(es_quantize_gr_up_repack_i8(d_up, d_up_i8, d_up_sc, hc_mult, hidden_dim, lowrank, nullptr));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gr_mix_int8_f32(
            d_streams, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post, d_mix, d_dots, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_mix((size_t)hidden_dim);
    std::vector<float> h_post((size_t)hc_mult);
    CUDA_CHECK(cudaMemcpy(h_mix.data(), d_mix, h_mix.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

    ErrStats e_mix = compute_err_f16(h_mix.data(), ref_mix.data(), (size_t)hidden_dim);
    ErrStats e_post = compute_err_f32(h_post.data(), ref_post.data(), (size_t)hc_mult);
    float mx = std::max(e_mix.max_abs, e_post.max_abs);
    double bytes = (double)(h_down.size() + h_up.size() + h_inj.size()) + (double)h_streams.size() * 4.0;
    bool pass = (e_mix.rel_l2 < 3.5e-2f && mx < 0.15f);
    report_case("gr_mix_int8_decode_r1_h1024_m4_lr256", pass, mx, e_mix.rel_l2, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));    CUDA_CHECK(cudaFree(d_up));    CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_down_i8)); CUDA_CHECK(cudaFree(d_up_i8)); CUDA_CHECK(cudaFree(d_inj_i8));
    CUDA_CHECK(cudaFree(d_down_sc)); CUDA_CHECK(cudaFree(d_up_sc)); CUDA_CHECK(cudaFree(d_inj_sc));
    CUDA_CHECK(cudaFree(d_post));    CUDA_CHECK(cudaFree(d_mix));   CUDA_CHECK(cudaFree(d_dots));
}

void run_gr_apply_down_up_int8_case(
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x6108u ^ (uint32_t)(hidden_dim * 31 + lowrank));
    const int32_t rows = 1;
    const int32_t k_dim = hc_mult * hidden_dim;
    const int32_t k_groups = (k_dim + 127) / 128;
    const float eps = 1e-6f;

    std::vector<float> h_streams_init((size_t)k_dim);
    std::vector<half> h_sub((size_t)hidden_dim);
    std::vector<float> h_prev_post((size_t)hc_mult);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams_init, rng, -0.5f, 0.5f);
    fill_rand_f16(h_sub, rng, -0.25f, 0.25f);
    fill_rand_f32(h_prev_post, rng, 0.2f, 1.5f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.15f, 0.15f);
    fill_rand_f16(h_up, rng, -0.15f, 0.15f);
    fill_rand_f16(h_inj, rng, -0.15f, 0.15f);

    float *d_streams_ref = nullptr, *d_streams_got = nullptr, *d_prev_post = nullptr;
    float *d_post_ref = nullptr, *d_post_got = nullptr;
    float *d_dots_ref = nullptr, *d_dots_got = nullptr;
    half *d_sub = nullptr, *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    half *d_mix_ref = nullptr, *d_mix_got = nullptr;
    int8_t *d_down_i8 = nullptr, *d_up_i8 = nullptr, *d_inj_i8 = nullptr;
    half *d_down_sc = nullptr, *d_up_sc = nullptr, *d_inj_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_streams_ref, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_streams_got, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_prev_post, h_prev_post.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down_i8, h_down.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_up_i8, h_up.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_inj_i8, h_inj.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_down_sc, (size_t)lowrank * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up_sc, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj_sc, (size_t)hc_mult * k_groups * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_post_ref, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post_got, (size_t)hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix_ref, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mix_got, (size_t)hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots_ref, (size_t)(lowrank + hc_mult) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots_got, (size_t)(lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_post, h_prev_post.data(), h_prev_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_quant_hc_int8_g128(d_down, d_down_i8, d_down_sc, lowrank, k_dim, nullptr));
    ES_CHECK(es_quant_hc_int8_g128(d_inj, d_inj_i8, d_inj_sc, hc_mult, k_dim, nullptr));
    ES_CHECK(es_quantize_gr_up_repack_i8(d_up, d_up_i8, d_up_sc, hc_mult, hidden_dim, lowrank, nullptr));

    // Reference: 3-launch sequence (es_gr_apply_and_norm_quant_int8_f32 + es_gr_mix_int8_prenorm_f32)
    CUDA_CHECK(cudaMemcpy(d_streams_ref, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_and_norm_quant_int8_f32(
        d_streams_ref, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
    ES_CHECK(es_gr_mix_int8_prenorm_f32(
        d_streams_ref, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_ref, d_mix_ref, d_dots_ref, rows, hidden_dim, hc_mult, lowrank, nullptr));

    // Fused: es_gr_apply_down_up_int8_f32
    CUDA_CHECK(cudaMemcpy(d_streams_got, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_down_up_int8_f32(
        d_streams_got, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ref_streams((size_t)k_dim), got_streams((size_t)k_dim);
    std::vector<half> ref_mix_h((size_t)hidden_dim), got_mix_h((size_t)hidden_dim);
    std::vector<float> ref_mix_f((size_t)hidden_dim);
    std::vector<float> ref_post((size_t)hc_mult), got_post((size_t)hc_mult);
    std::vector<float> ref_dots((size_t)lowrank), got_dots((size_t)lowrank);
    CUDA_CHECK(cudaMemcpy(ref_streams.data(), d_streams_ref, ref_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams_got, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_mix_h.data(), d_mix_ref, ref_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_mix_h.data(), d_mix_got, got_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_post.data(), d_post_ref, ref_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_post.data(), d_post_got, got_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_dots.data(), d_dots_ref, ref_dots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_dots.data(), d_dots_got, got_dots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < hidden_dim; ++i) ref_mix_f[i] = f16_to_f32(ref_mix_h[i]);

    ErrStats e_str = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
    ErrStats e_mix = compute_err_f16(got_mix_h.data(), ref_mix_f.data(), (size_t)hidden_dim);
    ErrStats e_post = compute_err_f32(got_post.data(), ref_post.data(), (size_t)hc_mult);
    ErrStats e_dots = compute_err_f32(got_dots.data(), ref_dots.data(), (size_t)lowrank);

    // CUDA Graph capture + multi-replay safety test
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&cap_stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    ES_CHECK(es_gr_apply_down_up_int8_f32(
        d_streams_got, d_sub, d_prev_post, d_nw,
        d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
        eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, cap_stream));
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    for (int rep = 0; rep < 4; ++rep) {
        CUDA_CHECK(cudaMemcpyAsync(d_streams_got, h_streams_init.data(), h_streams_init.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, cap_stream));
        CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    CUDA_CHECK(cudaMemcpy(got_mix_h.data(), d_mix_got, got_mix_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats e_graph = compute_err_f16(got_mix_h.data(), ref_mix_f.data(), (size_t)hidden_dim);
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));

    const int wu = std::max(args.warmup, 20);
    const int it = std::max(args.iters, 200);
    CudaTimer timer;
    float us_apply = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_and_norm_quant_int8_f32(
            d_streams_ref, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
    }, wu, it);
    float us_prenorm = timer.measure_us([&]() {
        ES_CHECK(es_gr_mix_int8_prenorm_f32(
            d_streams_ref, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_ref, d_mix_ref, d_dots_ref, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, wu, it);
    float us_3launch = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_and_norm_quant_int8_f32(
            d_streams_ref, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
        ES_CHECK(es_gr_mix_int8_prenorm_f32(
            d_streams_ref, d_nw, d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_ref, d_mix_ref, d_dots_ref, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, wu, it);
    float us_fused = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_down_up_int8_f32(
            d_streams_got, d_sub, d_prev_post, d_nw,
            d_down_i8, d_down_sc, d_up_i8, d_up_sc, d_inj_i8, d_inj_sc,
            eps, d_post_got, d_mix_got, d_dots_got, rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, wu, it);

    float mx = std::max(std::max(e_str.max_abs, e_mix.max_abs),
                        std::max(std::max(e_post.max_abs, e_dots.max_abs), e_graph.max_abs));
    float rl2 = std::max(std::max(e_str.rel_l2, e_mix.rel_l2),
                         std::max(std::max(e_post.rel_l2, e_dots.rel_l2), e_graph.rel_l2));
    double bytes = (double)(h_down.size() + h_up.size() + h_inj.size()) + (double)h_streams_init.size() * 8.0;
    bool pass = (mx < 1.0e-2f && rl2 < 1.0e-2f);
    char label[64];
    std::snprintf(label, sizeof(label), "gr_apply_down_up_i8_h%d_m%d_lr%d", hidden_dim, hc_mult, lowrank);
    report_case(label, pass, mx, rl2, us_fused, bytes, 0.0, fails);
    std::printf("  [h=%d m=%d lr=%d] 3-launch=%.2f us (apply=%.2f + prenorm=%.2f) vs fused=%.2f us (%.2fx, delta=%+.2f us) | errs: str=%.2e mix=%.2e post=%.2e dots=%.2e graph=%.2e\n",
                hidden_dim, hc_mult, lowrank, us_3launch, us_apply, us_prenorm, us_fused,
                us_3launch / us_fused, us_fused - us_3launch,
                e_str.max_abs, e_mix.max_abs, e_post.max_abs, e_dots.max_abs, e_graph.max_abs);

    CUDA_CHECK(cudaFree(d_streams_ref)); CUDA_CHECK(cudaFree(d_streams_got));
    CUDA_CHECK(cudaFree(d_sub));         CUDA_CHECK(cudaFree(d_prev_post));
    CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));        CUDA_CHECK(cudaFree(d_up));        CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_down_i8));     CUDA_CHECK(cudaFree(d_up_i8));     CUDA_CHECK(cudaFree(d_inj_i8));
    CUDA_CHECK(cudaFree(d_down_sc));     CUDA_CHECK(cudaFree(d_up_sc));     CUDA_CHECK(cudaFree(d_inj_sc));
    CUDA_CHECK(cudaFree(d_post_ref));    CUDA_CHECK(cudaFree(d_post_got));
    CUDA_CHECK(cudaFree(d_mix_ref));     CUDA_CHECK(cudaFree(d_mix_got));
    CUDA_CHECK(cudaFree(d_dots_ref));    CUDA_CHECK(cudaFree(d_dots_got));
}

void run_gr_prefill_fused(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x6256u);
    const int32_t rows = args.bench ? 512 : 256;
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const float eps = 1e-6f;

    std::vector<float> h_streams_init((size_t)rows * k_dim);
    std::vector<half> h_sub((size_t)rows * hidden_dim);
    std::vector<float> h_prev_post((size_t)rows * hc_mult);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f32(h_streams_init, rng, -0.4f, 0.4f);
    fill_rand_f16(h_sub, rng, -0.25f, 0.25f);
    fill_rand_f32(h_prev_post, rng, 0.2f, 1.5f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.12f, 0.12f);
    fill_rand_f16(h_up, rng, -0.12f, 0.12f);
    fill_rand_f16(h_inj, rng, -0.12f, 0.12f);

    float *d_streams = nullptr, *d_prev_post = nullptr, *d_post = nullptr, *d_dots = nullptr;
    half *d_sub = nullptr, *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr, *d_mix = nullptr;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams_init.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_prev_post, h_prev_post.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_post, (size_t)rows * hc_mult * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mix, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dots, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_post, h_prev_post.data(), h_prev_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Accuracy run from clean initial streams.
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams_init.data(), h_streams_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gr_apply_and_norm_prefill_f32(d_streams, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
    ES_CHECK(es_gr_mix_prenorm_f32(d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
                                   rows, hidden_dim, hc_mult, lowrank, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_mix((size_t)rows * hidden_dim);
    std::vector<float> h_post((size_t)rows * hc_mult);
    CUDA_CHECK(cudaMemcpy(h_mix.data(), d_mix, h_mix.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify 8 sampled rows against host FP32 reference.
    std::vector<float> ref_mix_all, ref_post_all;
    std::vector<half> got_mix_all;
    std::vector<float> got_post_all;
    const int step = std::max<int>(1, rows / 8);
    std::vector<float> s_upd((size_t)k_dim);
    for (int r = 0; r < rows; r += step) {
        for (int h = 0; h < hc_mult; ++h) {
            float pw = h_prev_post[(size_t)r * hc_mult + h];
            for (int d = 0; d < hidden_dim; ++d) {
                s_upd[(size_t)h * hidden_dim + d] =
                    h_streams_init[(size_t)r * k_dim + (size_t)h * hidden_dim + d] +
                    pw * f16_to_f32(h_sub[(size_t)r * hidden_dim + d]);
            }
        }
        std::vector<float> rp((size_t)hc_mult), rm((size_t)hidden_dim);
        ref_gr_mix_row_f32(s_upd.data(), h_nw.data(), h_down.data(), h_up.data(), h_inj.data(),
                           eps, hidden_dim, hc_mult, lowrank, rp.data(), rm.data());
        ref_mix_all.insert(ref_mix_all.end(), rm.begin(), rm.end());
        ref_post_all.insert(ref_post_all.end(), rp.begin(), rp.end());
        got_mix_all.insert(got_mix_all.end(), h_mix.begin() + (size_t)r * hidden_dim,
                           h_mix.begin() + (size_t)(r + 1) * hidden_dim);
        got_post_all.insert(got_post_all.end(), h_post.begin() + (size_t)r * hc_mult,
                            h_post.begin() + (size_t)(r + 1) * hc_mult);
    }

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gr_apply_and_norm_prefill_f32(d_streams, d_sub, d_prev_post, d_nw, eps, rows, hidden_dim, hc_mult, nullptr));
        ES_CHECK(es_gr_mix_prenorm_f32(d_streams, d_nw, d_down, d_up, d_inj, eps, d_post, d_mix, d_dots,
                                       rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    ErrStats e_mix = compute_err_f16(got_mix_all.data(), ref_mix_all.data(), ref_mix_all.size());
    ErrStats e_post = compute_err_f32(got_post_all.data(), ref_post_all.data(), ref_post_all.size());
    float mx = std::max(e_mix.max_abs, e_post.max_abs);
    double flops = 2.0 * (double)rows * (double)k_dim * (double)(2 * lowrank + hc_mult);
    char label[64];
    std::snprintf(label, sizeof(label), "gr_apply_norm_prenorm_r%d_h1024", rows);
    bool pass = (e_mix.rel_l2 < 1.5e-2f && mx < 0.08f);
    report_case(label, pass, mx, e_mix.rel_l2, us, 0.0, flops, fails);

    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_sub)); CUDA_CHECK(cudaFree(d_prev_post));
    CUDA_CHECK(cudaFree(d_nw));      CUDA_CHECK(cudaFree(d_down)); CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));     CUDA_CHECK(cudaFree(d_post)); CUDA_CHECK(cudaFree(d_mix));
    CUDA_CHECK(cudaFree(d_dots));
}

void run_hc_collapse(int32_t rows, const TestArgs& args, int& fails) {
    Xorshift32 rng(0xC011u + (uint32_t)rows);
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const float eps = 1e-6f;

    std::vector<float> h_streams((size_t)rows * k_dim);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.12f, 0.12f);
    fill_rand_f16(h_up, rng, -0.12f, 0.12f);

    float* d_streams = nullptr;
    half *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_hc_collapse_f16(d_streams, d_nw, d_down, d_up, eps, d_out,
                                    rows, hidden_dim, hc_mult, lowrank, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_out((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

    const int step = std::max<int>(1, rows / 8);
    std::vector<float> ref_all;
    std::vector<half> got_all;
    for (int r = 0; r < rows; r += step) {
        std::vector<float> rm((size_t)hidden_dim);
        ref_gr_mix_row_f32(h_streams.data() + (size_t)r * k_dim,
                           h_nw.data(), h_down.data(), h_up.data(), nullptr,
                           eps, hidden_dim, hc_mult, lowrank, nullptr, rm.data());
        ref_all.insert(ref_all.end(), rm.begin(), rm.end());
        got_all.insert(got_all.end(), h_out.begin() + (size_t)r * hidden_dim,
                       h_out.begin() + (size_t)(r + 1) * hidden_dim);
    }

    ErrStats err = compute_err_f16(got_all.data(), ref_all.data(), ref_all.size());
    double bytes = (rows == 1) ? (double)(h_down.size() + h_up.size()) * 2.0 + (double)h_streams.size() * 4.0 : 0.0;
    double flops = (rows > 1) ? 4.0 * (double)rows * (double)k_dim * (double)lowrank : 0.0;
    char label[64];
    std::snprintf(label, sizeof(label), "hc_collapse_r%d_h1024_m4_lr256", rows);
    bool pass = (err.rel_l2 < 1.5e-2f && err.max_abs < 0.08f);
    report_case(label, pass, err.max_abs, err.rel_l2, us, bytes, flops, fails);

    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_out));
}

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

    CUDA_CHECK(cudaFree(d_qkv));  CUDA_CHECK(cudaFree(d_cw));    CUDA_CHECK(cudaFree(d_cb));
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

    CUDA_CHECK(cudaFree(d_qkv));  CUDA_CHECK(cudaFree(d_cw));    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_sconv));
    CUDA_CHECK(cudaFree(d_bssm)); CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_a));    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));  CUDA_CHECK(cudaFree(d_slots));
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

    CUDA_CHECK(cudaFree(d_qkv));  CUDA_CHECK(cudaFree(d_cw));    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a));    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_cring));
    CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_dl_k)); CUDA_CHECK(cudaFree(d_dl_d)); CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out));  CUDA_CHECK(cudaFree(d_log_len)); CUDA_CHECK(cudaFree(d_slots));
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
    CUDA_CHECK(cudaFree(d_dl_k));  CUDA_CHECK(cudaFree(d_dl_d)); CUDA_CHECK(cudaFree(d_dl_g));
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

    CUDA_CHECK(cudaFree(d_qkv_pre));  CUDA_CHECK(cudaFree(d_a_pre));  CUDA_CHECK(cudaFree(d_b_pre));
    CUDA_CHECK(cudaFree(d_qkv_tree)); CUDA_CHECK(cudaFree(d_a_tree)); CUDA_CHECK(cudaFree(d_b_tree));
    CUDA_CHECK(cudaFree(d_cw));       CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_Alog));     CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv));    CUDA_CHECK(cudaFree(d_cring));
    CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_dl_k));     CUDA_CHECK(cudaFree(d_dl_d));   CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out_pre));  CUDA_CHECK(cudaFree(d_out_tree));
    CUDA_CHECK(cudaFree(d_log_len));  CUDA_CHECK(cudaFree(d_slots));  CUDA_CHECK(cudaFree(d_parent));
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

    CUDA_CHECK(cudaFree(d_qkv1)); CUDA_CHECK(cudaFree(d_a1)); CUDA_CHECK(cudaFree(d_b1));
    CUDA_CHECK(cudaFree(d_qkv2)); CUDA_CHECK(cudaFree(d_a2)); CUDA_CHECK(cudaFree(d_b2));
    CUDA_CHECK(cudaFree(d_cw));   CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_cring)); CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_dl_k)); CUDA_CHECK(cudaFree(d_dl_d)); CUDA_CHECK(cudaFree(d_dl_g));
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

    CUDA_CHECK(cudaFree(d_qkv));   CUDA_CHECK(cudaFree(d_cw));    CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_a));     CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));  CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_bssm));
    CUDA_CHECK(cudaFree(d_sconv)); CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_cring)); CUDA_CHECK(cudaFree(d_dl_k));
    CUDA_CHECK(cudaFree(d_dl_d));  CUDA_CHECK(cudaFree(d_dl_g));
    CUDA_CHECK(cudaFree(d_out));   CUDA_CHECK(cudaFree(d_log_len)); CUDA_CHECK(cudaFree(d_slots));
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

    CUDA_CHECK(cudaFree(d_qkv));   CUDA_CHECK(cudaFree(d_cw));    CUDA_CHECK(cudaFree(d_cb));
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

    CUDA_CHECK(cudaFree(d_qkv));      CUDA_CHECK(cudaFree(d_cw));       CUDA_CHECK(cudaFree(d_cb));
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

    CUDA_CHECK(cudaFree(d_qkv));      CUDA_CHECK(cudaFree(d_cw));       CUDA_CHECK(cudaFree(d_cb));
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

    CUDA_CHECK(cudaFree(d_qkv));      CUDA_CHECK(cudaFree(d_cw));       CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv));    CUDA_CHECK(cudaFree(d_bssm_f16));
    CUDA_CHECK(cudaFree(d_bssm_i8));  CUDA_CHECK(cudaFree(d_bscales));  CUDA_CHECK(cudaFree(d_bssm_err));
    CUDA_CHECK(cudaFree(d_a));        CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_Alog));     CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out));      CUDA_CHECK(cudaFree(d_slots));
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

void run_gdn_int8_state_tests(const TestArgs& args, int& fails) {
    run_gdn_int8_state_exact(32, 16, 128, fails);
    run_gdn_int8_state_exact(48, 16, 128, fails);
    run_gdn_int8_state_bench(32, 16, 128, 1, args, fails);
    run_gdn_int8_state_bench(48, 16, 128, 1, args, fails);
    run_gdn_int8_state_bench(48, 16, 128, 8, args, fails);
    run_gdn_int8_ef_exact(48, 16, 128, fails);
    run_gdn_int8_ef_bench(48, 16, 128, 1, args, fails);
    run_gdn_int8_ef_bench(48, 16, 128, 8, args, fails);
    run_gdn_suffix_replay_tests(args, fails);
    run_gdn_unwrite_tests(args, fails);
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

void run_gr_mix_prefill_f16_fast_r191_r2048(const TestArgs& args, int& fails) {
    const int32_t hidden_dim = 1024;
    const int32_t hc_mult = 4;
    const int32_t lowrank = 256;
    const int32_t k_dim = hc_mult * hidden_dim;
    const float eps = 1e-6f;
    const int32_t row_list[2] = {191, 2048};

    Xorshift32 rng(0x62F1u);
    std::vector<half> h_nw((size_t)k_dim);
    std::vector<half> h_down((size_t)lowrank * k_dim);
    std::vector<half> h_up((size_t)k_dim * lowrank);
    std::vector<half> h_inj((size_t)hc_mult * k_dim);
    fill_rand_f16(h_nw, rng, -0.1f, 0.1f);
    fill_rand_f16(h_down, rng, -0.12f, 0.12f);
    fill_rand_f16(h_up, rng, -0.12f, 0.12f);
    fill_rand_f16(h_inj, rng, -0.12f, 0.12f);

    half *d_nw = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_2048 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<float> h_streams((size_t)rows * k_dim);
        fill_rand_f32(h_streams, rng, -0.4f, 0.4f);

        float *d_streams = nullptr, *d_post = nullptr, *d_dots = nullptr;
        half* d_mix = nullptr;
        CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_post, (size_t)rows * hc_mult * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mix, (size_t)rows * hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dots, (size_t)rows * (lowrank + hc_mult) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gr_mix_f32(d_streams, d_nw, d_down, d_up, d_inj, eps,
                                   d_post, d_mix, d_dots, rows, hidden_dim, hc_mult, lowrank, nullptr));
        }, args.warmup, args.iters);
        if (rows == 2048) us_2048 = us;

        std::vector<half> h_mix((size_t)rows * hidden_dim);
        std::vector<float> h_post((size_t)rows * hc_mult);
        CUDA_CHECK(cudaMemcpy(h_mix.data(), d_mix, h_mix.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_post.data(), d_post, h_post.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> ref_mix_all, ref_post_all, got_post_all;
        std::vector<half> got_mix_all;
        const int step = std::max<int>(1, rows / 8);
        for (int r = 0; r < rows; r += step) {
            std::vector<float> rp((size_t)hc_mult), rm((size_t)hidden_dim);
            ref_gr_mix_row_f32(h_streams.data() + (size_t)r * k_dim,
                               h_nw.data(), h_down.data(), h_up.data(), h_inj.data(),
                               eps, hidden_dim, hc_mult, lowrank, rp.data(), rm.data());
            ref_mix_all.insert(ref_mix_all.end(), rm.begin(), rm.end());
            ref_post_all.insert(ref_post_all.end(), rp.begin(), rp.end());
            got_mix_all.insert(got_mix_all.end(),
                               h_mix.begin() + (size_t)r * hidden_dim,
                               h_mix.begin() + (size_t)(r + 1) * hidden_dim);
            got_post_all.insert(got_post_all.end(),
                                h_post.begin() + (size_t)r * hc_mult,
                                h_post.begin() + (size_t)(r + 1) * hc_mult);
        }

        ErrStats e_mix = compute_err_f16(got_mix_all.data(), ref_mix_all.data(), ref_mix_all.size());
        ErrStats e_post = compute_err_f32(got_post_all.data(), ref_post_all.data(), ref_post_all.size());
        float mx = std::max(e_mix.max_abs, e_post.max_abs);
        worst_abs = std::max(worst_abs, mx);
        worst_rel = std::max(worst_rel, e_mix.rel_l2);
        if (!(e_mix.rel_l2 < 2.0e-2f && mx < 0.12f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_streams));
        CUDA_CHECK(cudaFree(d_post));
        CUDA_CHECK(cudaFree(d_mix));
        CUDA_CHECK(cudaFree(d_dots));
    }

    double flops = 2.0 * 2048.0 * (double)k_dim * (double)(2 * lowrank + hc_mult);
    report_case("gr_mix_prefill_f16_fast_r191_r2048", all_ok, worst_abs, worst_rel, us_2048, 0.0, flops, fails);
    if (args.bench) {
        std::printf("BENCH gr_mix_prefill_r2048_us %.2f\n", (double)us_2048);
    }

    CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_down));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_inj));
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

    CUDA_CHECK(cudaFree(d_i8)); CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_ssm_f16));
    CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_cw)); CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_sconv)); CUDA_CHECK(cudaFree(d_sssm));
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_Alog));
    CUDA_CHECK(cudaFree(d_dt)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_slots));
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

    CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_cw)); CUDA_CHECK(cudaFree(d_cb));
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
                ref_out32 = cur_out; ref_conv32 = cur_conv; ref_ssm32 = cur_ssm32;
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
                ref_out16 = cur_out; ref_conv16 = cur_conv; ref_ssm16 = cur_ssm16;
            } else if (std::memcmp(cur_out.data(), ref_out16.data(), cur_out.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_conv.data(), ref_conv16.data(), cur_conv.size() * sizeof(half)) != 0 ||
                       std::memcmp(cur_ssm16.data(), ref_ssm16.data(), cur_ssm16.size() * sizeof(half)) != 0) {
                ok = false;
            }
        }

        CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_cw)); CUDA_CHECK(cudaFree(d_cb));
        CUDA_CHECK(cudaFree(d_bconv)); CUDA_CHECK(cudaFree(d_sconv));
        CUDA_CHECK(cudaFree(d_bssm32)); CUDA_CHECK(cudaFree(d_sssm32));
        CUDA_CHECK(cudaFree(d_bssm16)); CUDA_CHECK(cudaFree(d_sssm16));
        CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_slots));
    }

    report_case("gdn_gr_mix_determinism_and_nan_poison", ok, max_xerr, 0.0f, 0.0f, 0.0, 0.0, fails);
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

void run_ple_inject_and_verify_tests(int& fails) {
    Xorshift32 rng(0x91E01u);
    const int32_t hidden_dim = 128;
    const int32_t hc_mult = 4;
    const int32_t hc_hidden = hc_mult * hidden_dim;
    const int32_t conv_k = 4;
    const int32_t dilation = 2;
    const int32_t win = (conv_k - 1) * dilation;  // 6
    const int32_t max_slots = 2;
    const float eps = 1e-6f;

    std::vector<half> h_nk((size_t)hc_hidden), h_nq((size_t)hc_hidden), h_nc((size_t)hc_hidden);
    std::vector<half> h_cw((size_t)hc_hidden * conv_k);
    std::vector<float> h_cstate0((size_t)max_slots * win * hc_hidden);
    fill_rand_f16(h_nk, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nq, rng, -0.2f, 0.2f);
    fill_rand_f16(h_nc, rng, -0.2f, 0.2f);
    fill_rand_f16(h_cw, rng, -0.25f, 0.25f);
    fill_rand_f32(h_cstate0, rng, -0.3f, 0.3f);

    half *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr, *d_cw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nk, h_nk.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nq, h_nq.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nc, h_nc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));

    // 1. es_ple_inject_f32: test both rows=4 (serial path) and rows=8 (parallel path) vs CPU reference
    {
        float worst_abs = 0.0f, worst_rel = 0.0f;
        bool all_ok = true;
        const int32_t row_list[2] = {4, 8};
        for (int ci = 0; ci < 2; ++ci) {
            const int32_t rows = row_list[ci];
            std::vector<float> h_streams((size_t)rows * hc_hidden);
            std::vector<half> h_key((size_t)rows * hc_hidden), h_val((size_t)rows * hidden_dim);
            fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
            fill_rand_f16(h_key, rng, -0.4f, 0.4f);
            fill_rand_f16(h_val, rng, -0.4f, 0.4f);
            std::vector<int32_t> h_slots((size_t)rows, 1);

            std::vector<float> ref_streams = h_streams;
            std::vector<float> ref_cstate = h_cstate0;
            ref_ple_inject_seq(ref_streams, h_key, h_val, h_nk, h_nq, h_nc, h_cw,
                               ref_cstate, h_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);

            float *d_streams = nullptr, *d_cstate = nullptr;
            half *d_key = nullptr, *d_val = nullptr;
            int32_t* d_slots = nullptr;
            CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_cstate, h_cstate0.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate0.data(), h_cstate0.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            ES_CHECK(es_ple_inject_f32(d_streams, d_key, d_val, d_nk, d_nq, d_nc, d_cw,
                                       d_cstate, d_slots, rows, hidden_dim, hc_mult,
                                       conv_k, dilation, max_slots, eps, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got_streams(h_streams.size()), got_cstate(h_cstate0.size());
            CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_cstate.data(), d_cstate, got_cstate.size() * sizeof(float), cudaMemcpyDeviceToHost));

            ErrStats es = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
            ErrStats ec = compute_err_f32(got_cstate.data(), ref_cstate.data(), ref_cstate.size());
            worst_abs = std::max(worst_abs, std::max(es.max_abs, ec.max_abs));
            worst_rel = std::max(worst_rel, std::max(es.rel_l2, ec.rel_l2));
            if (!(es.max_abs < 2.0e-4f && ec.max_abs < 2.0e-4f)) all_ok = false;

            CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_cstate));
            CUDA_CHECK(cudaFree(d_key));     CUDA_CHECK(cudaFree(d_val));
            CUDA_CHECK(cudaFree(d_slots));
        }
        report_case("ple_inject_f32_gpu_vs_cpu", all_ok, worst_abs, worst_rel, 0.0f, 0.0, 0.0, fails);
    }

    // 2. es_ple_inject_verify_f32 + es_ple_commit_verify_f32 vs CPU reference
    {
        const int32_t rows = 4;
        const int32_t keep_n = 2;
        std::vector<float> h_streams((size_t)rows * hc_hidden);
        std::vector<half> h_key((size_t)rows * hc_hidden), h_val((size_t)rows * hidden_dim);
        fill_rand_f32(h_streams, rng, -0.4f, 0.4f);
        fill_rand_f16(h_key, rng, -0.4f, 0.4f);
        fill_rand_f16(h_val, rng, -0.4f, 0.4f);
        std::vector<int32_t> h_slots((size_t)rows, 0);

        // Reference streams after all 4 verify rows
        std::vector<float> ref_streams = h_streams;
        std::vector<float> ref_cstate_all = h_cstate0;
        ref_ple_inject_seq(ref_streams, h_key, h_val, h_nk, h_nq, h_nc, h_cw,
                           ref_cstate_all, h_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);
        // Reference committed conv_state after keep_n = 2 accepted tokens
        std::vector<float> ref_streams_keep = h_streams;
        std::vector<float> ref_cstate_keep = h_cstate0;
        ref_ple_inject_seq(ref_streams_keep, h_key, h_val, h_nk, h_nq, h_nc, h_cw,
                           ref_cstate_keep, h_slots, keep_n, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps);

        float *d_streams = nullptr, *d_cstate = nullptr, *d_stage_cstate = nullptr;
        half *d_key = nullptr, *d_val = nullptr;
        int32_t* d_slots = nullptr;
        const size_t slot_cstate_elems = (size_t)win * hc_hidden;
        CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cstate, h_cstate0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stage_cstate, slot_cstate_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate0.data(), h_cstate0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_stage_cstate, h_cstate0.data(), slot_cstate_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_ple_prealloc_verify(rows, hc_hidden, nullptr));
        ES_CHECK(es_ple_inject_verify_f32(d_streams, d_key, d_val, d_nk, d_nq, d_nc, d_cw,
                                          d_cstate, d_slots, rows, hidden_dim, hc_mult,
                                          conv_k, dilation, max_slots, eps, nullptr));
        ES_CHECK(es_ple_commit_verify_f32(d_cstate, d_stage_cstate, keep_n, win, hc_hidden, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_streams(h_streams.size()), got_cstate(slot_cstate_elems);
        CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cstate.data(), d_cstate, slot_cstate_elems * sizeof(float), cudaMemcpyDeviceToHost));

        ErrStats es = compute_err_f32(got_streams.data(), ref_streams.data(), ref_streams.size());
        ErrStats ec = compute_err_f32(got_cstate.data(), ref_cstate_keep.data(), slot_cstate_elems);
        bool pass = (es.max_abs < 2.0e-4f && ec.max_abs < 2.0e-4f);
        report_case("ple_verify_commit_f32_gpu_vs_cpu", pass,
                    std::max(es.max_abs, ec.max_abs), std::max(es.rel_l2, ec.rel_l2),
                    0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_cstate)); CUDA_CHECK(cudaFree(d_stage_cstate));
        CUDA_CHECK(cudaFree(d_key));     CUDA_CHECK(cudaFree(d_val));    CUDA_CHECK(cudaFree(d_slots));
    }

    CUDA_CHECK(cudaFree(d_nk)); CUDA_CHECK(cudaFree(d_nq));
    CUDA_CHECK(cudaFree(d_nc)); CUDA_CHECK(cudaFree(d_cw));
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_gr_mix_gdn (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_gdn_gr_mix_determinism_and_nan_poison(fails);
    run_ple_inject_and_verify_tests(fails);
    run_gr_int8_decode(args, fails);
    run_gr_apply_down_up_int8_case(2560, 4, 256, args, fails);
    run_gr_apply_down_up_int8_case(2048, 4, 256, args, fails);
    run_gr_prefill_fused(args, fails);
    run_gr_mix_prefill_f16_fast_r191_r2048(args, fails);
    run_hc_collapse(1, args, fails);
    run_hc_collapse(2048, args, fails);
    run_gdn_v2_tests(args, fails);
    run_gdn_v2_ws_verify_case(8, args, fails);
    run_gdn_v2_ws_verify_case(15, args, fails);
    run_gdn_v2_decode_pdl_f16_i8_dequant(args, fails);
    run_gdn_staged_verify_commit(args, fails);
    run_gdn_int8_state_tests(args, fails);
    run_deltalog_tests(args, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
