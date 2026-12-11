#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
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

inline void poison_i32_dev(int32_t* d_ptr, size_t n) {
    std::vector<int32_t> h(n, static_cast<int32_t>(0x7FC00000u));
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
}

inline void poison_u8_dev(void* d_ptr, size_t n) {
    CUDA_CHECK(cudaMemset(d_ptr, 0xFF, n));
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

inline float e2m1_lut_host(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline float fp8_e4m3_to_f32_host(__nv_fp8_e4m3 x) {
    return static_cast<float>(x);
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

inline void ref_paged_attn_row_f32(
    const half* q_row,
    const std::vector<uint8_t>& k_nvfp4,
    const std::vector<__nv_fp8_e4m3>& k_scales,
    const std::vector<half>& k_mean,
    const std::vector<uint8_t>& v_nvfp4,
    const std::vector<__nv_fp8_e4m3>& v_scales,
    const std::vector<half>& sealkv_fp16,
    const std::vector<int32_t>& page_fp16_slot,
    const int32_t* block_table,
    int32_t kv_limit,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    float* out_row_f32)
{
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;
    const int g_ratio = num_q_heads / num_kv_heads;
    const int blocks_per_head = head_dim / 16;

    std::vector<float> k_vec(static_cast<size_t>(head_dim));
    std::vector<float> v_vec(static_cast<size_t>(head_dim));
    std::vector<double> scores(static_cast<size_t>(kv_limit));

    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kvh = qh / g_ratio;
        const half* qp = q_row + static_cast<size_t>(qh) * head_dim;
        double max_s = -1e30;

        for (int pos = 0; pos < kv_limit; ++pos) {
            int p_idx = pos / page_size;
            int t = pos % page_size;
            int phys = block_table[p_idx];
            int slot = page_fp16_slot.empty() ? -1 : page_fp16_slot[phys];

            double dot = 0.0;
            if (slot >= 0) {
                int64_t base = static_cast<int64_t>(slot) * 2 * slot_plane +
                               (static_cast<int64_t>(t) * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(f16_to_f32(qp[d])) *
                           static_cast<double>(f16_to_f32(sealkv_fp16[static_cast<size_t>(base + d)]));
                }
            } else {
                int64_t pk_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * (head_dim / 2)) +
                                  static_cast<int64_t>(kvh) * (head_dim / 2);
                int64_t sc_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * blocks_per_head) +
                                  static_cast<int64_t>(kvh) * blocks_per_head;
                int64_t km_base = (static_cast<int64_t>(phys) * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    uint8_t kb = k_nvfp4[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t nib = (d & 1) ? (kb >> 4) : (kb & 0xFu);
                    float ks = fp8_e4m3_to_f32_host(k_scales[static_cast<size_t>(sc_base + (d >> 4))]);
                    float km = k_mean.empty() ? 0.0f : f16_to_f32(k_mean[static_cast<size_t>(km_base + d)]);
                    float kv = e2m1_lut_host(nib) * ks + km;
                    dot += static_cast<double>(f16_to_f32(qp[d])) * static_cast<double>(kv);
                }
            }
            double sc = dot * static_cast<double>(sm_scale);
            scores[static_cast<size_t>(pos)] = sc;
            if (sc > max_s) max_s = sc;
        }

        std::vector<double> acc(static_cast<size_t>(head_dim), 0.0);
        double denom = 0.0;
        for (int pos = 0; pos < kv_limit; ++pos) {
            double w = std::exp(scores[static_cast<size_t>(pos)] - max_s);
            denom += w;
            int p_idx = pos / page_size;
            int t = pos % page_size;
            int phys = block_table[p_idx];
            int slot = page_fp16_slot.empty() ? -1 : page_fp16_slot[phys];

            if (slot >= 0) {
                int64_t base = (static_cast<int64_t>(slot) * 2 + 1) * slot_plane +
                               (static_cast<int64_t>(t) * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    acc[static_cast<size_t>(d)] += w * static_cast<double>(f16_to_f32(sealkv_fp16[static_cast<size_t>(base + d)]));
                }
            } else {
                int64_t pk_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * (head_dim / 2)) +
                                  static_cast<int64_t>(kvh) * (head_dim / 2);
                int64_t sc_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * blocks_per_head) +
                                  static_cast<int64_t>(kvh) * blocks_per_head;
                for (int d = 0; d < head_dim; ++d) {
                    uint8_t vb = v_nvfp4[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t nib = (d & 1) ? (vb >> 4) : (vb & 0xFu);
                    float vs = fp8_e4m3_to_f32_host(v_scales[static_cast<size_t>(sc_base + (d >> 4))]);
                    acc[static_cast<size_t>(d)] += w * static_cast<double>(e2m1_lut_host(nib) * vs);
                }
            }
        }
        float* op = out_row_f32 + static_cast<size_t>(qh) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            op[d] = (denom > 0.0) ? static_cast<float>(acc[static_cast<size_t>(d)] / denom) : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. es_gdn_step_v2_f16state_fused_norm_had
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 2. es_gdn_gated_rmsnorm_f16
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 3 & 4. es_gdn_gated_rmsnorm_suh_had_f16 & es_gdn_gated_rmsnorm_suh_had_v2_f16
// ---------------------------------------------------------------------------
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

    // 4. es_gdn_gated_rmsnorm_suh_had_v2_f16 (both SiLU and Sigmoid)
    {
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
    }

    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_out));
}

// ---------------------------------------------------------------------------
// 5. es_gdn_commit_step_all (FP32 SSM)
// ---------------------------------------------------------------------------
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

    // CPU reference: only target_slot updated from step_idx; other slots untouched.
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

// ---------------------------------------------------------------------------
// 6. es_gdn_commit_step_f16state
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 7. es_gdn_step_staged (modes 0, 1, 2, 3)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 8 & 9. es_gdn_state_pack_bf16 & es_gdn_state_unpack_bf16
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 10. es_nvfp4_paged_attn_decode_gated_suh_had
// ---------------------------------------------------------------------------
void test_nvfp4_paged_attn_decode_gated_suh_had(const TestArgs& args, int& fails) {
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t num_pages = 3;
    const int32_t kv_len = 40;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2010u);
    const size_t q_n = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t fp16_n = static_cast<size_t>(num_pages) * 2 * static_cast<size_t>(slot_plane);
    const size_t nv_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_n = static_cast<size_t>(num_pages) * num_kv_heads * head_dim;

    std::vector<half> h_q(q_n), h_gate(q_n), h_suh(q_n), h_fp16(fp16_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_gate, rng, -0.8f, 0.8f);
    fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);
    for (size_t i = 0; i < q_n; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);

    std::vector<int32_t> h_seal_slots = {0, 1, 2};
    std::vector<int32_t> h_seal_ids = {0, 1, 2};
    std::vector<int32_t> h_live_slots = {-1, -1, 2};  // pages 0,1 sealed NVFP4; page 2 open-tail FP16
    std::vector<int32_t> h_bt = {0, 1, 2};
    int32_t h_seqlen = kv_len, h_rid = 0;

    half *d_q = nullptr, *d_gate = nullptr, *d_suh = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_seq = nullptr, *d_rid = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, fp16_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_pslot, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rid, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), fp16_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &h_seqlen, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rid, &h_rid, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    std::vector<half> h_kmean(km_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_n * sizeof(half), cudaMemcpyDeviceToHost));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = 0;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rid;

    poison_f16_dev(d_out, q_n);
    ES_CHECK(es_nvfp4_paged_attn_decode_gated_suh_had(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc,
        d_gate, d_suh, d_out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
        nullptr, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got(q_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_n * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref_attn(q_n, 0.0f);
    ref_paged_attn_row_f32(h_q.data(), h_knv, h_ksc, h_kmean, h_vnv, h_vsc,
                           h_fp16, h_live_slots, h_bt.data(), kv_len,
                           num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, ref_attn.data());

    std::vector<float> ref_had(q_n, 0.0f);
    for (int qh = 0; qh < num_q_heads; ++qh) {
        float buf[128];
        for (int d = 0; d < 128; ++d) {
            size_t idx = static_cast<size_t>(qh) * 128 + d;
            buf[d] = ref_attn[idx] * sigmoid_ref(f16_to_f32(h_gate[idx])) * f16_to_f32(h_suh[idx]);
        }
        fwht128_inplace(buf);
        for (int d = 0; d < 128; ++d) ref_had[static_cast<size_t>(qh) * 128 + d] = buf[d];
    }

    ErrStats e = compute_err_f16(got.data(), ref_had.data(), q_n);
    bool ok = !has_nonfinite_f16(got) && e.max_abs < 5e-3f && e.rel_l2 < 3e-3f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_decode_gated_suh_had(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc,
            d_gate, d_suh, d_out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            nullptr, 0, nullptr));
    }, args.warmup, args.iters);

    report_case("es_nvfp4_paged_attn_decode_gated_suh_had", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rid));
}

// ---------------------------------------------------------------------------
// 11. es_nvfp4_paged_attn_decode_mr
// ---------------------------------------------------------------------------
void test_nvfp4_paged_attn_decode_mr(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t total_kv = 64;
    const int32_t base_kv = total_kv - rows;
    const int32_t num_pages = total_kv / page_size;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2011u);
    const size_t q_n = static_cast<size_t>(rows) * num_q_heads * head_dim;
    const size_t fp16_n = static_cast<size_t>(num_pages) * 2 * static_cast<size_t>(slot_plane);
    const size_t nv_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_n = static_cast<size_t>(num_pages) * num_kv_heads * head_dim;

    std::vector<half> h_q(q_n), h_fp16(fp16_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_seal_slots(num_pages), h_seal_ids(num_pages), h_live_slots(num_pages, -1), h_bt(num_pages);
    for (int p = 0; p < num_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; h_bt[p] = p; }
    h_live_slots[num_pages - 1] = num_pages - 1;
    int32_t h_rid = 0;

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_seq = nullptr, *d_rid = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, fp16_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_pslot, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rid, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), fp16_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rid, &h_rid, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    std::vector<half> h_kmean(km_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_n * sizeof(half), cudaMemcpyDeviceToHost));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = rows;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rid;

    poison_f16_dev(d_out, q_n);
    ES_CHECK(es_nvfp4_paged_attn_decode_mr(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got(q_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_n * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref(q_n, 0.0f);
    for (int r = 0; r < rows; ++r) {
        ref_paged_attn_row_f32(
            h_q.data() + static_cast<size_t>(r) * num_q_heads * head_dim,
            h_knv, h_ksc, h_kmean, h_vnv, h_vsc, h_fp16, h_live_slots, h_bt.data(),
            base_kv + r + 1, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            ref.data() + static_cast<size_t>(r) * num_q_heads * head_dim);
    }

    ErrStats e = compute_err_f16(got.data(), ref.data(), q_n);
    bool ok = !has_nonfinite_f16(got) && e.max_abs < 5e-3f && e.rel_l2 < 3e-3f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_decode_mr(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, nullptr));
    }, args.warmup, args.iters);

    report_case("es_nvfp4_paged_attn_decode_mr", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rid));
}

// ---------------------------------------------------------------------------
// 12. es_nvfp4_paged_attn_prefill
// ---------------------------------------------------------------------------
void test_nvfp4_paged_attn_prefill(const TestArgs& args, int& fails) {
    const int32_t active_rows = 2;
    const int32_t extra_tokens = 20;
    const int32_t total_tokens = active_rows * extra_tokens;
    const int32_t prefix_lens[2] = {12, 8};
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t max_seq_pages = 3;
    const int32_t phys_pages = active_rows * max_seq_pages;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2012u);
    const size_t q_n = static_cast<size_t>(total_tokens) * num_q_heads * head_dim;
    const size_t fp16_n = static_cast<size_t>(phys_pages) * 2 * static_cast<size_t>(slot_plane);
    const size_t nv_n = static_cast<size_t>(phys_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(phys_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_n = static_cast<size_t>(phys_pages) * num_kv_heads * head_dim;

    std::vector<half> h_q(q_n), h_fp16(fp16_n);
    fill_rand_f16(h_q, rng, -0.45f, 0.45f);
    fill_rand_f16(h_fp16, rng, -0.45f, 0.45f);

    std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages), h_live_slots(phys_pages, -1);
    for (int p = 0; p < phys_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; }
    // Last page of each sequence stays in FP16 open-tail; earlier pages use NVFP4.
    h_live_slots[2] = 2;
    h_live_slots[5] = 5;
    std::vector<int32_t> h_bt = {0, 1, 2, 3, 4, 5};
    std::vector<int32_t> h_seq = {prefix_lens[0], prefix_lens[1]};
    std::vector<int32_t> h_rids = {0, 1};

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_seq = nullptr, *d_rids = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, fp16_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_pslot, phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, h_seq.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, h_rids.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), fp16_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, h_seq.data(), h_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, h_rids.data(), h_rids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    std::vector<half> h_kmean(km_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_n * sizeof(half), cudaMemcpyDeviceToHost));

    EsGraphDesc desc = {};
    desc.active_rows = active_rows;
    desc.bucket_rows = active_rows;
    desc.max_seq_pages = max_seq_pages;
    desc.extra_tokens = extra_tokens;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rids;

    poison_f16_dev(d_out, q_n);
    ES_CHECK(es_nvfp4_paged_attn_prefill(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
        total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got(q_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_n * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref(q_n, 0.0f);
    for (int r = 0; r < active_rows; ++r) {
        for (int t = 0; t < extra_tokens; ++t) {
            int tok_g = r * extra_tokens + t;
            ref_paged_attn_row_f32(
                h_q.data() + static_cast<size_t>(tok_g) * num_q_heads * head_dim,
                h_knv, h_ksc, h_kmean, h_vnv, h_vsc, h_fp16, h_live_slots,
                h_bt.data() + static_cast<size_t>(r) * max_seq_pages,
                prefix_lens[r] + t + 1, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                ref.data() + static_cast<size_t>(tok_g) * num_q_heads * head_dim);
        }
    }

    ErrStats e = compute_err_f16(got.data(), ref.data(), q_n);
    bool ok = !has_nonfinite_f16(got) && e.max_abs < 5e-3f && e.rel_l2 < 3e-3f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_prefill(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr));
    }, args.warmup, args.iters);

    report_case("es_nvfp4_paged_attn_prefill", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rids));
}

// ---------------------------------------------------------------------------
// 13. es_kv_append_fp16
// ---------------------------------------------------------------------------
void test_kv_append_fp16(const TestArgs& args, int& fails) {
    const int32_t active_rows = 2;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t max_seq_pages = 3;
    const int32_t num_slots = 4;
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;
    const size_t sealkv_n = static_cast<size_t>(num_slots) * 2 * static_cast<size_t>(slot_plane);

    Xorshift32 rng(0x2013u);
    std::vector<int32_t> h_bt = {1, 2, 0,  3, 0, 1};
    std::vector<int32_t> h_pslot = {2, 0, 3, 1};
    std::vector<int32_t> h_rids = {0, 1};

    half* d_sealkv = nullptr;
    int32_t *d_bt = nullptr, *d_pslot = nullptr, *d_seq = nullptr, *d_rids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sealkv, sealkv_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pslot, h_pslot.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, active_rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, active_rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_pslot.data(), h_pslot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, h_rids.data(), active_rows * sizeof(int32_t), cudaMemcpyHostToDevice));

    bool all_ok = true;
    float worst_err = 0.0f;

    // Exercise both decode (extra_tokens=1) and prefill (extra_tokens=6) paths.
    const int32_t extras[2] = {1, 6};
    const int32_t base_pos[2][2] = {{3, 14}, {13, 15}};
    half *d_k_bench = nullptr, *d_v_bench = nullptr;

    for (int pass = 0; pass < 2; ++pass) {
        int32_t extra = extras[pass];
        size_t kv_n = static_cast<size_t>(active_rows) * extra * num_kv_heads * head_dim;
        std::vector<half> h_k(kv_n), h_v(kv_n);
        fill_rand_f16(h_k, rng, -1.0f, 1.0f);
        fill_rand_f16(h_v, rng, -1.0f, 1.0f);

        half *d_k = nullptr, *d_v = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seq, base_pos[pass], active_rows * sizeof(int32_t), cudaMemcpyHostToDevice));

        poison_f16_dev(d_sealkv, sealkv_n);
        EsGraphDesc desc = {};
        desc.active_rows = active_rows;
        desc.bucket_rows = active_rows;
        desc.max_seq_pages = max_seq_pages;
        desc.extra_tokens = extra;
        desc.d_cache_seqlens = d_seq;
        desc.d_block_table = d_bt;
        desc.d_row_ids = d_rids;

        ES_CHECK(es_kv_append_fp16(d_k, d_v, d_sealkv, d_pslot, &desc, num_kv_heads, head_dim, page_size, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got(sealkv_n);
        CUDA_CHECK(cudaMemcpy(got.data(), d_sealkv, sealkv_n * sizeof(half), cudaMemcpyDeviceToHost));

        for (int r = 0; r < active_rows; ++r) {
            for (int t_off = 0; t_off < extra; ++t_off) {
                int pos = base_pos[pass][r] + t_off;
                int p_idx = pos / page_size;
                int t = pos % page_size;
                int phys = h_bt[static_cast<size_t>(r) * max_seq_pages + p_idx];
                int slot = h_pslot[phys];
                for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                    for (int d = 0; d < head_dim; ++d) {
                        size_t src_off = ((static_cast<size_t>(r) * extra + t_off) * num_kv_heads + kvh) * head_dim + d;
                        size_t tok_off = (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim + d;
                        float gk = f16_to_f32(got[(static_cast<size_t>(slot) * 2 + 0) * slot_plane + tok_off]);
                        float gv = f16_to_f32(got[(static_cast<size_t>(slot) * 2 + 1) * slot_plane + tok_off]);
                        float rk = f16_to_f32(h_k[src_off]);
                        float rv = f16_to_f32(h_v[src_off]);
                        if (std::isnan(gk) || std::isnan(gv)) all_ok = false;
                        worst_err = std::max(worst_err, std::max(std::fabs(gk - rk), std::fabs(gv - rv)));
                    }
                }
            }
        }
        if (pass == 1) {
            d_k_bench = d_k;
            d_v_bench = d_v;
        } else {
            CUDA_CHECK(cudaFree(d_k));
            CUDA_CHECK(cudaFree(d_v));
        }
    }

    EsGraphDesc desc_b = {};
    desc_b.active_rows = active_rows;
    desc_b.bucket_rows = active_rows;
    desc_b.max_seq_pages = max_seq_pages;
    desc_b.extra_tokens = extras[1];
    desc_b.d_cache_seqlens = d_seq;
    desc_b.d_block_table = d_bt;
    desc_b.d_row_ids = d_rids;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_kv_append_fp16(d_k_bench, d_v_bench, d_sealkv, d_pslot, &desc_b, num_kv_heads, head_dim, page_size, nullptr));
    }, args.warmup, args.iters);

    report_case("es_kv_append_fp16", all_ok && worst_err == 0.0f, worst_err, 0.0f, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_k_bench));
    CUDA_CHECK(cudaFree(d_v_bench));
    CUDA_CHECK(cudaFree(d_sealkv));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rids));
}

// ---------------------------------------------------------------------------
// 14 & 15. es_kv_append_nvfp4 & es_nvfp4_dequant_kv_layer_f16
// ---------------------------------------------------------------------------
void test_kv_append_nvfp4_and_dequant(const TestArgs& args, int& fails) {
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t kv_len = 36;  // 2 full NVFP4 pages (32 toks) + 4 toks on page 2 (FP16 open-tail)
    const int32_t num_pages = 3;
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2014u);
    const size_t flat_n = static_cast<size_t>(kv_len) * num_kv_heads * head_dim;
    const size_t nv_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t sealkv_n = static_cast<size_t>(num_pages) * 2 * static_cast<size_t>(slot_plane);

    std::vector<half> h_k(flat_n), h_v(flat_n);
    fill_rand_f16(h_k, rng, -1.5f, 1.5f);
    fill_rand_f16(h_v, rng, -1.5f, 1.5f);

    std::vector<int32_t> h_bt = {2, 0, 1};
    std::vector<int32_t> h_pslot = {-1, 0, -1};  // phys page 1 (logical page 2) uses FP16 slot 0
    int32_t h_seq0 = 0, h_rid0 = 0;

    half *d_k = nullptr, *d_v = nullptr, *d_sealkv = nullptr, *d_k_flat = nullptr, *d_v_flat = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_bt = nullptr, *d_pslot = nullptr, *d_seq = nullptr, *d_rid = nullptr;

    CUDA_CHECK(cudaMalloc(&d_k, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sealkv, sealkv_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_flat, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_flat, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pslot, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rid, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), flat_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), flat_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_pslot.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &h_seq0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rid, &h_rid0, sizeof(int32_t), cudaMemcpyHostToDevice));

    poison_u8_dev(d_knv, nv_n);
    poison_u8_dev(d_vnv, nv_n);
    poison_u8_dev(d_ksc, sc_n);
    poison_u8_dev(d_vsc, sc_n);
    poison_f16_dev(d_sealkv, sealkv_n);

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = kv_len;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rid;

    // 14. es_kv_append_nvfp4 (prefill path extra_tokens=36) + also populate FP16 open-tail for page 2
    ES_CHECK(es_kv_append_nvfp4(d_k, d_v, d_knv, d_ksc, nullptr, d_vnv, d_vsc, &desc, num_kv_heads, head_dim, page_size, nullptr));
    ES_CHECK(es_kv_append_fp16(d_k, d_v, d_sealkv, d_pslot, &desc, num_kv_heads, head_dim, page_size, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    // CPU dequant of GPU-written NVFP4 buffers to verify es_kv_append_nvfp4 roundtrip accuracy
    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));

    std::vector<float> cpu_k_deq(flat_n), cpu_v_deq(flat_n), h_k_f32(flat_n), h_v_f32(flat_n);
    const int blocks_per_head = head_dim / 16;
    for (int tok = 0; tok < kv_len; ++tok) {
        int p_idx = tok / page_size;
        int t = tok % page_size;
        int phys = h_bt[p_idx];
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            int64_t pk_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2);
            int64_t sc_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * blocks_per_head) + kvh * blocks_per_head;
            for (int d = 0; d < head_dim; ++d) {
                size_t idx = (static_cast<size_t>(tok) * num_kv_heads + kvh) * head_dim + d;
                h_k_f32[idx] = f16_to_f32(h_k[idx]);
                h_v_f32[idx] = f16_to_f32(h_v[idx]);
                if (h_pslot[phys] >= 0) {
                    cpu_k_deq[idx] = h_k_f32[idx];
                    cpu_v_deq[idx] = h_v_f32[idx];
                } else {
                    uint8_t kb = h_knv[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t vb = h_vnv[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
                    uint8_t vn = (d & 1) ? (vb >> 4) : (vb & 0xFu);
                    float ks = fp8_e4m3_to_f32_host(h_ksc[static_cast<size_t>(sc_base + (d >> 4))]);
                    float vs = fp8_e4m3_to_f32_host(h_vsc[static_cast<size_t>(sc_base + (d >> 4))]);
                    cpu_k_deq[idx] = e2m1_lut_host(kn) * ks;
                    cpu_v_deq[idx] = e2m1_lut_host(vn) * vs;
                }
            }
        }
    }
    ErrStats ert_k = compute_err_f32(cpu_k_deq.data(), h_k_f32.data(), flat_n);
    ErrStats ert_v = compute_err_f32(cpu_v_deq.data(), h_v_f32.data(), flat_n);
    bool app_ok = !has_nonfinite_f32(cpu_k_deq) && !has_nonfinite_f32(cpu_v_deq) &&
                  std::max(ert_k.rel_l2, ert_v.rel_l2) < 0.12f;

    CudaTimer timer;
    float us_app = timer.measure_us([&]() {
        ES_CHECK(es_kv_append_nvfp4(d_k, d_v, d_knv, d_ksc, nullptr, d_vnv, d_vsc, &desc, num_kv_heads, head_dim, page_size, nullptr));
    }, args.warmup, args.iters);
    report_case("es_kv_append_nvfp4", app_ok, std::max(ert_k.max_abs, ert_v.max_abs),
                std::max(ert_k.rel_l2, ert_v.rel_l2), us_app, 0.0, 0.0, fails);

    // 15. es_nvfp4_dequant_kv_layer_f16_kvarn (must match CPU dequant bit-tightly)
    poison_f16_dev(d_k_flat, flat_n);
    poison_f16_dev(d_v_flat, flat_n);
    ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
        d_knv, d_ksc, nullptr, nullptr, d_vnv, d_vsc, d_sealkv, nullptr, d_bt, d_pslot,
        d_k_flat, d_v_flat, kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_kf(flat_n), got_vf(flat_n);
    CUDA_CHECK(cudaMemcpy(got_kf.data(), d_k_flat, flat_n * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_vf.data(), d_v_flat, flat_n * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats edk = compute_err_f16(got_kf.data(), cpu_k_deq.data(), flat_n);
    ErrStats edv = compute_err_f16(got_vf.data(), cpu_v_deq.data(), flat_n);
    bool deq_ok = !has_nonfinite_f16(got_kf) && !has_nonfinite_f16(got_vf) &&
                  std::max(edk.max_abs, edv.max_abs) < 2e-3f && std::max(edk.rel_l2, edv.rel_l2) < 1e-3f;

    float us_deq = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
            d_knv, d_ksc, nullptr, nullptr, d_vnv, d_vsc, d_sealkv, nullptr, d_bt, d_pslot,
            d_k_flat, d_v_flat, kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    }, args.warmup, args.iters);
    report_case("es_nvfp4_dequant_kv_layer_f16_kvarn", deq_ok, std::max(edk.max_abs, edv.max_abs),
                std::max(edk.rel_l2, edv.rel_l2), us_deq, static_cast<double>(flat_n * 4), 0.0, fails);

    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_sealkv));
    CUDA_CHECK(cudaFree(d_k_flat));
    CUDA_CHECK(cudaFree(d_v_flat));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rid));
}

// ---------------------------------------------------------------------------
// 16. es_qk_norm_rope_kv_append
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 17. es_qsa_stage_and_pool
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 18. es_qsa_topk
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 19. es_qsa_topk_v2
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 20. es_photon_compress_streams_f32
// ---------------------------------------------------------------------------
void test_photon_compress_streams_f32(const TestArgs& args, int& fails) {
    const int32_t rows_in = 19;
    const int32_t tail_keep = 5;
    const int32_t stride = 4;
    const int32_t hidden_dim = 128;
    const int32_t hc_mult = 4;
    const int32_t prefix_rows = rows_in - tail_keep;  // 14
    const int32_t comp_prefix = (prefix_rows + stride - 1) / stride;  // 4
    const int32_t rows_out = comp_prefix + tail_keep;  // 9
    const size_t row_stride = static_cast<size_t>(hc_mult) * hidden_dim;
    const size_t in_n = static_cast<size_t>(rows_in) * row_stride;
    const size_t out_n = static_cast<size_t>(rows_out) * row_stride;

    Xorshift32 rng(0x2020u);
    std::vector<float> h_in(in_n);
    fill_rand_f32(h_in, rng, -1.0f, 1.0f);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, in_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, out_n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));

    poison_f32_dev(d_out, out_n);
    ES_CHECK(es_photon_compress_streams_f32(d_in, d_out, rows_in, tail_keep, stride, hidden_dim, hc_mult, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(out_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref(out_n, 0.0f);
    for (int out_r = 0; out_r < rows_out; ++out_r) {
        for (int h = 0; h < hc_mult; ++h) {
            size_t out_off = static_cast<size_t>(out_r) * row_stride + static_cast<size_t>(h) * hidden_dim;
            if (out_r >= comp_prefix) {
                int in_r = prefix_rows + (out_r - comp_prefix);
                size_t in_off = static_cast<size_t>(in_r) * row_stride + static_cast<size_t>(h) * hidden_dim;
                for (int d = 0; d < hidden_dim; ++d) ref[out_off + d] = h_in[in_off + d];
                continue;
            }
            int t0 = out_r * stride;
            int t1 = std::min(t0 + stride, prefix_rows);
            int clen = t1 - t0;
            double w_sum = 0.0, e_sq = 0.0;
            std::vector<double> acc(static_cast<size_t>(hidden_dim), 0.0);
            for (int t = t0; t < t1; ++t) {
                size_t in_off = static_cast<size_t>(t) * row_stride + static_cast<size_t>(h) * hidden_dim;
                double sq = 0.0;
                for (int d = 0; d < hidden_dim; ++d) {
                    double v = h_in[in_off + d];
                    sq += v * v;
                }
                double wt = std::sqrt(sq) + 1e-6;
                w_sum += wt;
                e_sq += sq;
                for (int d = 0; d < hidden_dim; ++d) acc[static_cast<size_t>(d)] += wt * h_in[in_off + d];
            }
            double inv_w = (w_sum > 0.0) ? (1.0 / w_sum) : 0.0;
            double y_sq = 0.0;
            for (int d = 0; d < hidden_dim; ++d) {
                double y = acc[static_cast<size_t>(d)] * inv_w;
                y_sq += y * y;
            }
            double y_norm = std::sqrt(y_sq);
            double target = std::sqrt(e_sq / static_cast<double>(clen));
            double gain = (y_norm > 1e-6) ? std::min(target / y_norm, std::sqrt(static_cast<double>(clen))) : 1.0;
            double fscale = inv_w * gain;
            for (int d = 0; d < hidden_dim; ++d) ref[out_off + d] = static_cast<float>(acc[static_cast<size_t>(d)] * fscale);
        }
    }

    ErrStats e = compute_err_f32(got.data(), ref.data(), out_n);
    bool ok = !has_nonfinite_f32(got) && e.max_abs < 1e-4f && e.rel_l2 < 1e-5f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_photon_compress_streams_f32(d_in, d_out, rows_in, tail_keep, stride, hidden_dim, hc_mult, nullptr));
    }, args.warmup, args.iters);

    report_case("es_photon_compress_streams_f32", ok, e.max_abs, e.rel_l2,
                us, static_cast<double>((in_n + out_n) * sizeof(float)), 0.0, fails);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// ---------------------------------------------------------------------------
// 21. es_compute_srh_head_scores_f32
// ---------------------------------------------------------------------------
void test_compute_srh_head_scores_f32(const TestArgs& args, int& fails) {
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t group_size = num_q_heads / num_kv_heads;

    Xorshift32 rng(0x2021u);
    std::vector<half> h_q(static_cast<size_t>(num_q_heads) * head_dim);
    std::vector<half> h_k(static_cast<size_t>(num_kv_heads) * head_dim);
    fill_rand_f16(h_q, rng, -1.0f, 1.0f);
    fill_rand_f16(h_k, rng, -1.0f, 1.0f);
    // Zero out last Q head to exercise the denom <= 1e-6f -> 0.0f guard.
    for (int d = 0; d < head_dim; ++d) h_q[static_cast<size_t>(num_q_heads - 1) * head_dim + d] = f32_to_f16(0.0f);

    half *d_q = nullptr, *d_k = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(num_q_heads) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));

    poison_f32_dev(d_scores, static_cast<size_t>(num_q_heads));
    ES_CHECK(es_compute_srh_head_scores_f32(d_q, d_k, d_scores, num_q_heads, num_kv_heads, head_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(static_cast<size_t>(num_q_heads));
    CUDA_CHECK(cudaMemcpy(got.data(), d_scores, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref(static_cast<size_t>(num_q_heads), 0.0f);
    for (int qh = 0; qh < num_q_heads; ++qh) {
        int kvh = qh / group_size;
        double dot = 0.0, qsq = 0.0, ksq = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            double qv = f16_to_f32(h_q[static_cast<size_t>(qh) * head_dim + d]);
            double kv = f16_to_f32(h_k[static_cast<size_t>(kvh) * head_dim + d]);
            dot += qv * kv;
            qsq += qv * qv;
            ksq += kv * kv;
        }
        double denom = std::sqrt(qsq) * std::sqrt(ksq);
        ref[static_cast<size_t>(qh)] = (denom > 1e-6) ? static_cast<float>(dot / denom) : 0.0f;
    }

    ErrStats e = compute_err_f32(got.data(), ref.data(), static_cast<size_t>(num_q_heads));
    bool ok = !has_nonfinite_f32(got) && e.max_abs < 1e-5f && e.rel_l2 < 1e-5f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_compute_srh_head_scores_f32(d_q, d_k, d_scores, num_q_heads, num_kv_heads, head_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("es_compute_srh_head_scores_f32", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_scores));
}

void test_gdn_kv_decode_graph_cross_phase(const TestArgs& /*args*/, int& fails) {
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

    // Run GDN WY prefill (seqlen=128 >= GDN_WY_CHUNK=64) between capture and replay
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

    report_case("gdn_kv_decode_graph_cross_phase", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_cw)); CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_conv_init)); CUDA_CHECK(cudaFree(d_conv)); CUDA_CHECK(cudaFree(d_ssm_init)); CUDA_CHECK(cudaFree(d_ssm));
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out_dec)); CUDA_CHECK(cudaFree(d_out_pre)); CUDA_CHECK(cudaFree(d_norm_w));
    CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_norm_out)); CUDA_CHECK(cudaFree(d_slot_dec)); CUDA_CHECK(cudaFree(d_slot_pre));
}

void test_hotpath_gdn_kv_det10(const TestArgs& /*args*/, int& fails) {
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
    report_case("hotpath_gdn_wy_f16state_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_cw)); CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_conv)); CUDA_CHECK(cudaFree(d_ssm)); CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_Alog)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_slot));
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_hotpath_gdn_kv_coverage (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    // GDN
    test_gdn_step_v2_f16state_fused_norm_had(args, fails);
    test_gdn_gated_rmsnorm_f16(args, fails);
    test_gdn_gated_rmsnorm_suh_had(args, fails);
    test_gdn_commit_step_all(args, fails);
    test_gdn_state_pack_unpack_bf16(args, fails);

    // KV / Attention / QSA / PHOTON
    test_nvfp4_paged_attn_decode_gated_suh_had(args, fails);
    test_nvfp4_paged_attn_decode_mr(args, fails);
    test_nvfp4_paged_attn_prefill(args, fails);
    test_kv_append_fp16(args, fails);
    test_kv_append_nvfp4_and_dequant(args, fails);
    test_photon_compress_streams_f32(args, fails);
    test_compute_srh_head_scores_f32(args, fails);
    test_gdn_kv_decode_graph_cross_phase(args, fails);
    test_hotpath_gdn_kv_det10(args, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
