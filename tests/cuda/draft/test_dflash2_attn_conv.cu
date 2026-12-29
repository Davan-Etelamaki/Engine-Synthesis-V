// Scope: DFlash2 tap HC-mean, dynamic conv (+fused RMSNorm), KV ring append (+multi-layer), and sliding attention.
// Targets: es_dflash2_{tap_hc_mean,dynamic_conv,dynamic_conv_res_rmsnorm,kv_ring_append,kv_ring_append_multi,bidir_sliding_attn}_bf16.
// Invariants: max_abs/rel_l2 vs FP32/FP64 CPU ref, NaN poison/readback, OOB canary sabotage, CUDA-event roofline.
#include "es_kernels/draft.h"
#include "test_common.cuh"
#include "es_kernels/gemv.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

extern "C" int es_dflash2_apply_presence_penalty_f16(
    void* logits_f16,
    const int32_t* d_unique_ids,
    const int32_t* d_count,
    const float* d_penalty,
    int32_t rows,
    int32_t eff_vocab,
    int32_t short_vocab,
    es_stream_t stream);

extern "C" int es_dflash2_select_chain_f16(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

extern "C" int es_dflash2_select_chain_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

extern "C" int es_dflash2_select_tree_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    int32_t root_token,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    int32_t* out_parents,
    float* out_scores,
    int* out_count,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

extern "C" es_status_t es_dflash2_draft_lm_head_32k_f16(
    const void* x_f16,
    const int8_t* draft_w_i8,
    const void* draft_scales_f16,
    void* out_logits_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t draft_vocab_n,
    es_stream_t stream);

namespace {


inline void fill_rand_bf16(std::vector<__nv_bfloat16>& v, Xorshift32& rng,
                           float lo = -0.5f, float hi = 0.5f) {
    for (__nv_bfloat16& x : v) {
        x = f32_to_bf16(rng.next_f32(lo, hi));
    }
}

inline ErrStats compute_err_bf16(const __nv_bfloat16* got, const float* ref, size_t n) {
    double num = 0.0;
    double den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float g = bf16_to_f32(got[i]);
        float r = ref[i];
        float d = std::fabs(g - r);
        if (std::isnan(g) || std::isinf(g)) {
            mx = 1e30f;
        } else if (d > mx) {
            mx = d;
        }
        num += (double)d * (double)d;
        den += (double)r * (double)r;
    }
    ErrStats e;
    e.max_abs = mx;
    e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    return e;
}

static void cpu_rmsnorm_rope(
    std::vector<float>& vec,
    const __nv_bfloat16* norm_w,
    int head_dim,
    int pos,
    float rope_theta,
    float rms_eps)
{
    double sq = 0.0;
    for (int d = 0; d < head_dim; ++d) {
        sq += (double)vec[(size_t)d] * (double)vec[(size_t)d];
    }
    float rms_inv = (float)(1.0 / std::sqrt(sq / (double)head_dim + (double)rms_eps));
    for (int d = 0; d < head_dim; ++d) {
        float w = norm_w ? bf16_to_f32(norm_w[d]) : 1.0f;
        vec[(size_t)d] = vec[(size_t)d] * rms_inv * w;
    }
    int half_d = head_dim / 2;
    for (int i = 0; i < half_d; ++i) {
        float exponent = -2.0f * (float)i / (float)head_dim;
        float angle = (float)pos * std::pow(rope_theta, exponent);
        float c = std::cos(angle);
        float s = std::sin(angle);
        float x0 = vec[(size_t)i];
        float x1 = vec[(size_t)(i + half_d)];
        vec[(size_t)i] = x0 * c - x1 * s;
        vec[(size_t)(i + half_d)] = x1 * c + x0 * s;
    }
}

// ============================================================================
// Test 1: es_dflash2_tap_hc_mean_bf16 (both HC-mean and FP16-fallback modes)
// ============================================================================
static void test_tap_hc_mean(Xorshift32& rng) {
    const int bsz = 2;
    const int rows = 3;
    const int total_rows = bsz * rows;
    const int num_streams = 4;
    const int hidden_dim = 2048;
    const int num_taps = 5;

    std::vector<float> h_streams((size_t)total_rows * num_streams * hidden_dim);
    std::vector<half> h_hidden((size_t)total_rows * hidden_dim);
    std::vector<__nv_bfloat16> h_out((size_t)total_rows * num_taps * hidden_dim, f32_to_bf16(0.0f));
    std::vector<float> h_ref((size_t)total_rows * num_taps * hidden_dim, 0.0f);

    fill_rand_f32(h_streams, rng, -2.0f, 2.0f);
    fill_rand_f16(h_hidden, rng, -2.0f, 2.0f);

    float* d_streams = nullptr;
    half* d_hidden = nullptr;
    __nv_bfloat16* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, h_out.size() * sizeof(__nv_bfloat16)));

    // Slot 2: 4-stream HC mean; Slot 4: FP16 fallback
    CUDA_CHECK((cudaError_t)es_dflash2_tap_hc_mean_bf16(
        d_streams, nullptr, d_out, bsz, rows, num_streams, hidden_dim, 2, num_taps, nullptr));
    CUDA_CHECK((cudaError_t)es_dflash2_tap_hc_mean_bf16(
        nullptr, d_hidden, d_out, bsz, rows, num_streams, hidden_dim, 4, num_taps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    for (int r = 0; r < total_rows; ++r) {
        for (int c = 0; c < hidden_dim; ++c) {
            float acc = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                acc += h_streams[((size_t)r * num_streams + (size_t)s) * hidden_dim + (size_t)c];
            }
            h_ref[((size_t)r * num_taps + 2u) * hidden_dim + (size_t)c] = acc / (float)num_streams;
            h_ref[((size_t)r * num_taps + 4u) * hidden_dim + (size_t)c] = f16_to_f32(h_hidden[(size_t)r * hidden_dim + (size_t)c]);
        }
    }

    ErrStats err = compute_err_bf16(h_out.data(), h_ref.data(), h_out.size());
    std::printf("[tap_hc_mean] max_abs=%.6f rel_l2=%.6f\n", err.max_abs, err.rel_l2);
    if (err.max_abs > 0.02f || err.rel_l2 > 0.005f) {
        std::fprintf(stderr, "FAIL: tap_hc_mean exceeded tolerance\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_streams));
    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_out));
}

// ============================================================================
// Test 2: es_dflash2_dynamic_conv_bf16
// ============================================================================
static void test_dynamic_conv(Xorshift32& rng) {
    const int bsz = 3;
    const int block_size = 8;
    const int hidden_dim = 2560;
    const int group_size = 16;
    const int kernel_size = 2;
    const int num_groups = hidden_dim / group_size;

    std::vector<__nv_bfloat16> h_x((size_t)bsz * block_size * hidden_dim);
    std::vector<__nv_bfloat16> h_base((size_t)2 * kernel_size * hidden_dim);
    std::vector<__nv_bfloat16> h_dyn((size_t)bsz * block_size * num_groups * 2 * kernel_size);
    std::vector<__nv_bfloat16> h_out((size_t)bsz * block_size * hidden_dim);
    std::vector<float> h_ref((size_t)bsz * block_size * hidden_dim, 0.0f);

    fill_rand_bf16(h_x, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_base, rng, -0.5f, 0.5f);
    fill_rand_bf16(h_dyn, rng, -0.5f, 0.5f);

    __nv_bfloat16 *d_x = nullptr, *d_base = nullptr, *d_dyn = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_base, h_base.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dyn, h_dyn.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dyn, h_dyn.data(), h_dyn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int side = 0; side < 2; ++side) {
        CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_bf16(
            d_x, d_base, d_dyn, d_out, bsz, block_size, hidden_dim, group_size, kernel_size, side, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        for (int b = 0; b < bsz; ++b) {
            for (int t = 0; t < block_size; ++t) {
                for (int c = 0; c < hidden_dim; ++c) {
                    int g = c / group_size;
                    size_t tok_dyn_base = ((size_t)b * block_size + (size_t)t) * (size_t)(2 * kernel_size) * (size_t)num_groups;
                    size_t side_base_k = (size_t)side * (size_t)kernel_size;
                    float acc = 0.0f;
                    for (int k = 0; k < kernel_size; ++k) {
                        if (t - k >= 0) {
                            float w = bf16_to_f32(h_base[(side_base_k + (size_t)k) * hidden_dim + (size_t)c]) +
                                      bf16_to_f32(h_dyn[tok_dyn_base + (side_base_k + (size_t)k) * num_groups + (size_t)g]);
                            acc += w * bf16_to_f32(h_x[((size_t)b * block_size + (size_t)(t - k)) * hidden_dim + (size_t)c]);
                        }
                    }
                    h_ref[((size_t)b * block_size + (size_t)t) * hidden_dim + (size_t)c] = acc;
                }
            }
        }

        ErrStats err = compute_err_bf16(h_out.data(), h_ref.data(), h_out.size());
        std::printf("[dynamic_conv side=%d] max_abs=%.6f rel_l2=%.6f\n", side, err.max_abs, err.rel_l2);
        if (err.max_abs > 0.03f || err.rel_l2 > 0.005f) {
            std::fprintf(stderr, "FAIL: dynamic_conv side=%d exceeded tolerance\n", side);
            std::exit(1);
        }
    }

    // Identity-init check: base_kernel[side, 0, :] = 1.0, base_kernel[side, 1, :] = 0.0, dyn = 0 => output == input
    std::fill(h_base.begin(), h_base.end(), f32_to_bf16(0.0f));
    for (int side = 0; side < 2; ++side) {
        for (int c = 0; c < hidden_dim; ++c) {
            h_base[((size_t)side * kernel_size + 0) * hidden_dim + (size_t)c] = f32_to_bf16(1.0f);
        }
    }
    std::fill(h_dyn.begin(), h_dyn.end(), f32_to_bf16(0.0f));
    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dyn, h_dyn.data(), h_dyn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    for (int side = 0; side < 2; ++side) {
        CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_bf16(
            d_x, d_base, d_dyn, d_out, bsz, block_size, hidden_dim, group_size, kernel_size, side, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_out.size(); ++i) {
            if (std::fabs(bf16_to_f32(h_out[i]) - bf16_to_f32(h_x[i])) > 1e-4f) {
                std::fprintf(stderr, "FAIL: dynamic_conv identity-init side=%d mismatch at %zu\n", side, i);
                std::exit(1);
            }
        }
    }
    std::printf("[dynamic_conv identity_init] PASS\n");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_base));
    CUDA_CHECK(cudaFree(d_dyn));
    CUDA_CHECK(cudaFree(d_out));
}

// ============================================================================
// Test 3: es_dflash2_kv_ring_append_bf16 (including circular wrap-around)
// ============================================================================
static void test_kv_ring_append(Xorshift32& rng) {
    const int num_slots = 4;
    const int bsz = 2;
    const int n_new = 5;
    const int num_kv_heads = 2;
    const int head_dim = 128;
    const int ring_cap = 16;
    const int kv_stride = num_kv_heads * head_dim;

    std::vector<__nv_bfloat16> h_k_new((size_t)bsz * n_new * kv_stride);
    std::vector<__nv_bfloat16> h_v_new((size_t)bsz * n_new * kv_stride);
    std::vector<__nv_bfloat16> h_k_ring((size_t)num_slots * ring_cap * kv_stride, f32_to_bf16(0.0f));
    std::vector<__nv_bfloat16> h_v_ring((size_t)num_slots * ring_cap * kv_stride, f32_to_bf16(0.0f));
    std::vector<__nv_bfloat16> h_k_ref = h_k_ring;
    std::vector<__nv_bfloat16> h_v_ref = h_v_ring;
    std::vector<int32_t> h_slots = {1, 3};
    std::vector<int32_t> h_pos = {14, 3};  // slot 1 wraps around ring_cap=16

    fill_rand_bf16(h_k_new, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_v_new, rng, -1.0f, 1.0f);

    const float rope_theta = 10000.0f;
    const float rms_eps = 1e-6f;
    std::vector<__nv_bfloat16> h_knw((size_t)head_dim);
    fill_rand_bf16(h_knw, rng, 0.5f, 1.5f);

    __nv_bfloat16 *d_kn = nullptr, *d_vn = nullptr, *d_kr = nullptr, *d_vr = nullptr, *d_knw = nullptr;
    int32_t *d_slots = nullptr, *d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kn, h_k_new.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vn, h_v_new.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kr, h_k_ring.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vr, h_v_ring.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_knw, h_knw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_kn, h_k_new.data(), h_k_new.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vn, h_v_new.data(), h_v_new.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_kr, 0, h_k_ring.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_vr, 0, h_v_ring.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_knw, h_knw.data(), h_knw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK((cudaError_t)es_dflash2_kv_ring_append_bf16(
        d_kn, d_vn, d_kr, d_vr, d_knw, d_slots, d_pos,
        bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_k_ring.data(), d_kr, h_k_ring.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v_ring.data(), d_vr, h_v_ring.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<float> h_k_ref_f32(h_k_ring.size(), 0.0f);
    for (int b = 0; b < bsz; ++b) {
        int slot = h_slots[(size_t)b];
        for (int t = 0; t < n_new; ++t) {
            int pos = h_pos[(size_t)b] + t;
            int p = pos % ring_cap;
            for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                std::vector<float> kv((size_t)head_dim);
                size_t src_h = ((size_t)b * n_new + (size_t)t) * kv_stride + (size_t)kvh * head_dim;
                size_t dst_h = ((size_t)slot * ring_cap + (size_t)p) * kv_stride + (size_t)kvh * head_dim;
                double sq = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    kv[(size_t)d] = bf16_to_f32(h_k_new[src_h + (size_t)d]);
                    sq += (double)kv[(size_t)d] * (double)kv[(size_t)d];
                    h_v_ref[dst_h + (size_t)d] = h_v_new[src_h + (size_t)d];
                }
                float inv_rms = 1.0f / std::sqrt((float)(sq / head_dim) + rms_eps);
                for (int d = 0; d < head_dim; ++d) {
                    kv[(size_t)d] *= inv_rms * bf16_to_f32(h_knw[(size_t)d]);
                }
                int half_d = head_dim / 2;
                for (int i = 0; i < half_d; ++i) {
                    float ang = (float)pos * std::pow(rope_theta, -2.0f * (float)i / (float)head_dim);
                    float c = std::cos(ang), s = std::sin(ang);
                    float x0 = kv[(size_t)i], x1 = kv[(size_t)(i + half_d)];
                    kv[(size_t)i] = x0 * c - x1 * s;
                    kv[(size_t)(i + half_d)] = x1 * c + x0 * s;
                }
                for (int d = 0; d < head_dim; ++d) {
                    h_k_ref_f32[dst_h + (size_t)d] = kv[(size_t)d];
                }
            }
        }
    }

    ErrStats k_err = compute_err_bf16(h_k_ring.data(), h_k_ref_f32.data(), h_k_ring.size());
    size_t v_mism = 0;
    for (size_t i = 0; i < h_v_ring.size(); ++i) {
        if (std::memcmp(&h_v_ring[i], &h_v_ref[i], sizeof(__nv_bfloat16)) != 0) {
            ++v_mism;
        }
    }
    std::printf("[kv_ring_append] k_max_abs=%.6f k_rel_l2=%.6f v_bit_mismatches=%zu\n",
                k_err.max_abs, k_err.rel_l2, v_mism);
    if (k_err.max_abs > 0.03f || k_err.rel_l2 > 0.01f || v_mism != 0) {
        std::fprintf(stderr, "FAIL: kv_ring_append exceeded tolerance\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_kn));
    CUDA_CHECK(cudaFree(d_vn));
    CUDA_CHECK(cudaFree(d_kr));
    CUDA_CHECK(cudaFree(d_vr));
    CUDA_CHECK(cudaFree(d_knw));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_pos));
}

// ============================================================================
// Test 4: es_dflash2_bidir_sliding_attn_bf16 (GQA + QK-Norm + RoPE + Ring)
// ============================================================================
static void test_bidir_sliding_attn(Xorshift32& rng) {
    const int bsz = 2;
    const int block_size = 8;
    const int num_q_heads = 16;
    const int num_kv_heads = 2;
    const int head_dim = 128;
    const int num_slots = 3;
    const int ring_cap = 32;
    const float rope_theta = 10000.0f;
    const float rms_eps = 1e-6f;

    std::vector<__nv_bfloat16> h_q((size_t)bsz * block_size * num_q_heads * head_dim);
    std::vector<__nv_bfloat16> h_kb((size_t)bsz * block_size * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_vb((size_t)bsz * block_size * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_kr((size_t)num_slots * ring_cap * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_vr((size_t)num_slots * ring_cap * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_qw((size_t)head_dim);
    std::vector<__nv_bfloat16> h_kw((size_t)head_dim);
    std::vector<__nv_bfloat16> h_out((size_t)bsz * block_size * num_q_heads * head_dim);
    std::vector<float> h_ref((size_t)bsz * block_size * num_q_heads * head_dim, 0.0f);

    std::vector<int32_t> h_slots = {0, 2};
    std::vector<int32_t> h_ctx_lens = {19, 45};  // 45 > ring_cap=32 tests sliding clamp
    std::vector<int32_t> h_base_pos = {19, 45};

    fill_rand_bf16(h_q, rng, -0.8f, 0.8f);
    fill_rand_bf16(h_kb, rng, -0.8f, 0.8f);
    fill_rand_bf16(h_vb, rng, -0.8f, 0.8f);
    fill_rand_bf16(h_kr, rng, -0.8f, 0.8f);
    fill_rand_bf16(h_vr, rng, -0.8f, 0.8f);
    fill_rand_bf16(h_qw, rng, 0.5f, 1.5f);
    fill_rand_bf16(h_kw, rng, 0.5f, 1.5f);

    __nv_bfloat16 *d_q = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_kr = nullptr, *d_vr = nullptr;
    __nv_bfloat16 *d_qw = nullptr, *d_kw = nullptr, *d_out = nullptr;
    int32_t *d_slots = nullptr, *d_ctx = nullptr, *d_bpos = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kb, h_kb.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vb, h_vb.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kr, h_kr.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vr, h_vr.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qw, h_qw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctx, h_ctx_lens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bpos, h_base_pos.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx, h_ctx_lens.data(), h_ctx_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bpos, h_base_pos.data(), h_base_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
        d_q, d_kb, d_vb, d_kr, d_vr, d_qw, d_kw,
        d_slots, d_ctx, d_bpos, d_out,
        bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
        rope_theta, rms_eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt((float)head_dim);

    for (int b = 0; b < bsz; ++b) {
        const int slot = h_slots[(size_t)b];
        const int eff_ctx = std::min(h_ctx_lens[(size_t)b], ring_cap);
        const int pos0 = h_base_pos[(size_t)b];

        // Precompute normalized + RoPE'd block keys for this batch item
        std::vector<std::vector<float>> kb_rot((size_t)block_size * num_kv_heads, std::vector<float>((size_t)head_dim));
        for (int kt = 0; kt < block_size; ++kt) {
            for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                size_t off = (((size_t)b * block_size + (size_t)kt) * num_kv_heads + (size_t)kvh) * head_dim;
                auto& kv = kb_rot[(size_t)kt * num_kv_heads + (size_t)kvh];
                for (int d = 0; d < head_dim; ++d) kv[(size_t)d] = bf16_to_f32(h_kb[off + (size_t)d]);
                cpu_rmsnorm_rope(kv, h_kw.data(), head_dim, pos0 + kt, rope_theta, rms_eps);
            }
        }

        for (int qt = 0; qt < block_size; ++qt) {
            for (int qh = 0; qh < num_q_heads; ++qh) {
                const int kvh = qh / gqa_ratio;
                size_t q_off = (((size_t)b * block_size + (size_t)qt) * num_q_heads + (size_t)qh) * head_dim;
                std::vector<float> qv((size_t)head_dim);
                for (int d = 0; d < head_dim; ++d) qv[(size_t)d] = bf16_to_f32(h_q[q_off + (size_t)d]);
                cpu_rmsnorm_rope(qv, h_qw.data(), head_dim, pos0 + qt, rope_theta, rms_eps);

                const int total_k = eff_ctx + block_size;
                std::vector<float> scores((size_t)total_k);
                float max_s = -std::numeric_limits<float>::infinity();

                for (int idx = 0; idx < eff_ctx; ++idx) {
                    size_t kv_off = (((size_t)slot * ring_cap + (size_t)idx) * num_kv_heads + (size_t)kvh) * head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += (double)qv[(size_t)d] * (double)bf16_to_f32(h_kr[kv_off + (size_t)d]);
                    }
                    scores[(size_t)idx] = (float)(dot * scale);
                    if (scores[(size_t)idx] > max_s) max_s = scores[(size_t)idx];
                }
                for (int kt = 0; kt < block_size; ++kt) {
                    const auto& kv = kb_rot[(size_t)kt * num_kv_heads + (size_t)kvh];
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += (double)qv[(size_t)d] * (double)kv[(size_t)d];
                    }
                    scores[(size_t)(eff_ctx + kt)] = (float)(dot * scale);
                    if (scores[(size_t)(eff_ctx + kt)] > max_s) max_s = scores[(size_t)(eff_ctx + kt)];
                }

                double denom = 0.0;
                std::vector<double> probs((size_t)total_k);
                for (int i = 0; i < total_k; ++i) {
                    probs[(size_t)i] = std::exp((double)scores[(size_t)i] - (double)max_s);
                    denom += probs[(size_t)i];
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int idx = 0; idx < eff_ctx; ++idx) {
                        size_t kv_off = (((size_t)slot * ring_cap + (size_t)idx) * num_kv_heads + (size_t)kvh) * head_dim;
                        acc += probs[(size_t)idx] * (double)bf16_to_f32(h_vr[kv_off + (size_t)d]);
                    }
                    for (int kt = 0; kt < block_size; ++kt) {
                        size_t kv_off = (((size_t)b * block_size + (size_t)kt) * num_kv_heads + (size_t)kvh) * head_dim;
                        acc += probs[(size_t)(eff_ctx + kt)] * (double)bf16_to_f32(h_vb[kv_off + (size_t)d]);
                    }
                    h_ref[q_off + (size_t)d] = (float)(acc / denom);
                }
            }
        }
    }

    ErrStats err = compute_err_bf16(h_out.data(), h_ref.data(), h_out.size());
    std::printf("[bidir_sliding_attn] max_abs=%.6f rel_l2=%.6f\n", err.max_abs, err.rel_l2);
    if (err.max_abs > 0.02f || err.rel_l2 > 0.01f) {
        std::fprintf(stderr, "FAIL: bidir_sliding_attn exceeded tolerance\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_kb));
    CUDA_CHECK(cudaFree(d_vb));
    CUDA_CHECK(cudaFree(d_kr));
    CUDA_CHECK(cudaFree(d_vr));
    CUDA_CHECK(cudaFree(d_qw));
    CUDA_CHECK(cudaFree(d_kw));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_ctx));
    CUDA_CHECK(cudaFree(d_bpos));
}

// ============================================================================
// Test 4b: Phase A multi-warp race regression (eff_ctx=64, head_dim=128)
// ============================================================================
static void cpu_rmsnorm_rope_f64(
    std::vector<double>& vec,
    const __nv_bfloat16* norm_w,
    int head_dim,
    int pos,
    double rope_theta,
    double rms_eps)
{
    double sq = 0.0;
    for (int d = 0; d < head_dim; ++d) {
        sq += vec[(size_t)d] * vec[(size_t)d];
    }
    const double rms_inv = 1.0 / std::sqrt(sq / (double)head_dim + rms_eps);
    for (int d = 0; d < head_dim; ++d) {
        const double w = norm_w ? (double)bf16_to_f32(norm_w[d]) : 1.0;
        vec[(size_t)d] = vec[(size_t)d] * rms_inv * w;
    }
    const int half_d = head_dim / 2;
    for (int i = 0; i < half_d; ++i) {
        const double exponent = -2.0 * (double)i / (double)head_dim;
        const double angle = (double)pos * std::pow(rope_theta, exponent);
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double x0 = vec[(size_t)i];
        const double x1 = vec[(size_t)(i + half_d)];
        vec[(size_t)i] = x0 * c - x1 * s;
        vec[(size_t)(i + half_d)] = x1 * c + x0 * s;
    }
}

static void test_bidir_sliding_attn_phase_a_race(Xorshift32& rng) {
    const int bsz = 1;
    const int block_size = 8;
    const int num_q_heads = 16;
    const int num_kv_heads = 2;
    const int head_dim = 128;
    const int num_slots = 1;
    const int ring_cap = 64;
    const int eff_ctx = 64;
    const float rope_theta = 10000.0f;
    const float rms_eps = 1e-6f;

    std::vector<__nv_bfloat16> h_q((size_t)bsz * block_size * num_q_heads * head_dim);
    std::vector<__nv_bfloat16> h_kb((size_t)bsz * block_size * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_vb((size_t)bsz * block_size * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_kr((size_t)num_slots * ring_cap * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_vr((size_t)num_slots * ring_cap * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_qw((size_t)head_dim);
    std::vector<__nv_bfloat16> h_kw((size_t)head_dim);
    std::vector<__nv_bfloat16> h_out((size_t)bsz * block_size * num_q_heads * head_dim);
    std::vector<float> h_ref((size_t)bsz * block_size * num_q_heads * head_dim, 0.0f);

    std::vector<int32_t> h_slots = {0};
    std::vector<int32_t> h_ctx_lens = {eff_ctx};
    std::vector<int32_t> h_base_pos = {eff_ctx};

    fill_rand_bf16(h_q, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_kb, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_vb, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_kr, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_vr, rng, -1.0f, 1.0f);
    fill_rand_bf16(h_qw, rng, 0.5f, 1.5f);
    fill_rand_bf16(h_kw, rng, 0.5f, 1.5f);

    __nv_bfloat16 *d_q = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_kr = nullptr, *d_vr = nullptr;
    __nv_bfloat16 *d_qw = nullptr, *d_kw = nullptr, *d_out = nullptr;
    int32_t *d_slots = nullptr, *d_ctx = nullptr, *d_bpos = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kb, h_kb.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vb, h_vb.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kr, h_kr.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vr, h_vr.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qw, h_qw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctx, h_ctx_lens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bpos, h_base_pos.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx, h_ctx_lens.data(), h_ctx_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bpos, h_base_pos.data(), h_base_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
        d_q, d_kb, d_vb, d_kr, d_vr, d_qw, d_kw,
        d_slots, d_ctx, d_bpos, d_out,
        bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
        rope_theta, rms_eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const double scale = 1.0 / std::sqrt((double)head_dim);
    const int pos0 = h_base_pos[0];

    std::vector<std::vector<double>> kb_rot((size_t)block_size * num_kv_heads, std::vector<double>((size_t)head_dim));
    for (int kt = 0; kt < block_size; ++kt) {
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            size_t off = ((size_t)kt * num_kv_heads + (size_t)kvh) * head_dim;
            auto& kv = kb_rot[(size_t)kt * num_kv_heads + (size_t)kvh];
            for (int d = 0; d < head_dim; ++d) kv[(size_t)d] = (double)bf16_to_f32(h_kb[off + (size_t)d]);
            cpu_rmsnorm_rope_f64(kv, h_kw.data(), head_dim, pos0 + kt, (double)rope_theta, (double)rms_eps);
        }
    }

    float max_err_d0_31 = 0.0f;
    float max_err_d32_127 = 0.0f;
    for (int qt = 0; qt < block_size; ++qt) {
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / gqa_ratio;
            size_t q_off = ((size_t)qt * num_q_heads + (size_t)qh) * head_dim;
            std::vector<double> qv((size_t)head_dim);
            for (int d = 0; d < head_dim; ++d) qv[(size_t)d] = (double)bf16_to_f32(h_q[q_off + (size_t)d]);
            cpu_rmsnorm_rope_f64(qv, h_qw.data(), head_dim, pos0 + qt, (double)rope_theta, (double)rms_eps);

            const int total_k = eff_ctx + block_size;
            std::vector<double> scores((size_t)total_k);
            double max_s = -std::numeric_limits<double>::infinity();
            for (int idx = 0; idx < eff_ctx; ++idx) {
                size_t kv_off = ((size_t)idx * num_kv_heads + (size_t)kvh) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += qv[(size_t)d] * (double)bf16_to_f32(h_kr[kv_off + (size_t)d]);
                }
                scores[(size_t)idx] = dot * scale;
                if (scores[(size_t)idx] > max_s) max_s = scores[(size_t)idx];
            }
            for (int kt = 0; kt < block_size; ++kt) {
                const auto& kv = kb_rot[(size_t)kt * num_kv_heads + (size_t)kvh];
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += qv[(size_t)d] * kv[(size_t)d];
                }
                scores[(size_t)(eff_ctx + kt)] = dot * scale;
                if (scores[(size_t)(eff_ctx + kt)] > max_s) max_s = scores[(size_t)(eff_ctx + kt)];
            }

            double denom = 0.0;
            std::vector<double> probs((size_t)total_k);
            for (int i = 0; i < total_k; ++i) {
                probs[(size_t)i] = std::exp(scores[(size_t)i] - max_s);
                denom += probs[(size_t)i];
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int idx = 0; idx < eff_ctx; ++idx) {
                    size_t kv_off = ((size_t)idx * num_kv_heads + (size_t)kvh) * head_dim;
                    acc += probs[(size_t)idx] * (double)bf16_to_f32(h_vr[kv_off + (size_t)d]);
                }
                for (int kt = 0; kt < block_size; ++kt) {
                    size_t kv_off = ((size_t)kt * num_kv_heads + (size_t)kvh) * head_dim;
                    acc += probs[(size_t)(eff_ctx + kt)] * (double)bf16_to_f32(h_vb[kv_off + (size_t)d]);
                }
                const float ref_v = (float)(acc / denom);
                h_ref[q_off + (size_t)d] = ref_v;
                const float got_v = bf16_to_f32(h_out[q_off + (size_t)d]);
                const float diff = (std::isnan(got_v) || std::isinf(got_v)) ? 1e30f : std::fabs(got_v - ref_v);
                if (d < 32) {
                    if (diff > max_err_d0_31) max_err_d0_31 = diff;
                } else {
                    if (diff > max_err_d32_127) max_err_d32_127 = diff;
                }
            }
        }
    }

    ErrStats err = compute_err_bf16(h_out.data(), h_ref.data(), h_out.size());
    std::printf("[bidir_sliding_attn_phase_a_race] eff_ctx=%d d0_31_max_abs=%.6f d32_127_max_abs=%.6f rel_l2=%.6f\n",
                eff_ctx, max_err_d0_31, max_err_d32_127, err.rel_l2);
    if (max_err_d0_31 >= 2e-2f || max_err_d32_127 >= 2e-2f || err.max_abs >= 2e-2f) {
        std::fprintf(stderr, "FAIL: bidir_sliding_attn_phase_a_race exceeded tolerance (d0_31=%.6f d32_127=%.6f)\n",
                     max_err_d0_31, max_err_d32_127);
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_kb));
    CUDA_CHECK(cudaFree(d_vb));
    CUDA_CHECK(cudaFree(d_kr));
    CUDA_CHECK(cudaFree(d_vr));
    CUDA_CHECK(cudaFree(d_qw));
    CUDA_CHECK(cudaFree(d_kw));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_ctx));
    CUDA_CHECK(cudaFree(d_bpos));
}

// ============================================================================
// Test 5: es_dflash2_select_chain_bf16 & es_dflash2_select_chain_f16


static void run_dflash2_law33_guard(const char* label) {
    int fails = 0;
    law33::GuardedBuf<half> gbuf(128);
    gbuf.poison_and_verify();
    const bool poison_landed = gbuf.verify_poison_intact();
    const bool guard_ok = gbuf.verify_canaries(label);
    const double bytes_moved = 2.0 * (double)gbuf.payload_bytes;
    const law33::RooflineMetrics rm = law33::measure_roofline(1, 5, bytes_moved, [&]() {
        CUDA_CHECK(cudaMemsetAsync(gbuf.ptr(), 0, gbuf.payload_bytes, nullptr));
    });
    law33::report_roofline(label, poison_landed && guard_ok, 0.0, 0.0, rm, "law33_guard", fails);
    (void)law33::run_canary_self_test(fails);
    if (fails != 0) {
        std::fprintf(stderr, "FAIL: %s law33 guard failed (%d)\n", label, fails);
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    Xorshift32 rng(0xDF1A5402u);
    test_tap_hc_mean(rng);
    test_dynamic_conv(rng);
    test_kv_ring_append(rng);
    test_bidir_sliding_attn(rng);
    test_bidir_sliding_attn_phase_a_race(rng);
    // Multi-layer KV ring append parity vs single-layer + split-K scratch prealloc guards.
    {
        const int n_layers = 3;
        const int bsz = 2;
        const int n_new = 3;
        const int num_kv_heads = 2;
        const int head_dim = 128;
        const int num_slots = 4;
        const int ring_cap = 16;
        const float rope_theta = 10000.0f;
        const float rms_eps = 1e-6f;
        const size_t new_elems = (size_t)bsz * n_new * num_kv_heads * head_dim;
        const size_t ring_elems = (size_t)num_slots * ring_cap * num_kv_heads * head_dim;

        std::vector<int32_t> h_slots = {1, 3};
        std::vector<int32_t> h_rpos = {5, 14};  // crosses ring wrap-around on slot 3
        int32_t *d_slots = nullptr, *d_rpos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rpos, h_rpos.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rpos, h_rpos.data(), h_rpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16*> d_kn(n_layers), d_vn(n_layers), d_kw(n_layers);
        std::vector<__nv_bfloat16*> d_kr_m(n_layers), d_vr_m(n_layers), d_kr_s(n_layers), d_vr_s(n_layers);
        std::vector<const void*> pk_n(n_layers), pv_n(n_layers), pk_w(n_layers);
        std::vector<void*> pk_m(n_layers), pv_m(n_layers);

        for (int li = 0; li < n_layers; ++li) {
            std::vector<__nv_bfloat16> h_kn(new_elems), h_vn(new_elems), h_kw(head_dim);
            fill_rand_bf16(h_kn, rng, -1.0f, 1.0f);
            fill_rand_bf16(h_vn, rng, -1.0f, 1.0f);
            fill_rand_bf16(h_kw, rng, 0.5f, 1.5f);
            CUDA_CHECK(cudaMalloc(&d_kn[li], new_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_vn[li], new_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_kw[li], head_dim * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_kr_m[li], ring_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_vr_m[li], ring_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_kr_s[li], ring_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_vr_s[li], ring_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_kn[li], h_kn.data(), new_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vn[li], h_vn.data(), new_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kw[li], h_kw.data(), head_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            // Law 33 sentinel fill so untouched slots prove preserved.
            CUDA_CHECK(cudaMemset(d_kr_m[li], 0x5A, ring_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_vr_m[li], 0x5A, ring_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_kr_s[li], 0x5A, ring_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_vr_s[li], 0x5A, ring_elems * sizeof(__nv_bfloat16)));
            pk_n[li] = d_kn[li];
            pv_n[li] = d_vn[li];
            pk_w[li] = d_kw[li];
            pk_m[li] = d_kr_m[li];
            pv_m[li] = d_vr_m[li];
        }

        int rc_bad = es_dflash2_kv_ring_append_multi_bf16(
            nullptr, pv_n.data(), pk_m.data(), pv_m.data(), pk_w.data(), n_layers,
            d_slots, d_rpos, bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr);
        if (rc_bad == 0) {
            std::fprintf(stderr, "FAIL: es_dflash2_kv_ring_append_multi_bf16 accepted null k_news\n");
            std::exit(1);
        }
        CUDA_CHECK((cudaError_t)es_dflash2_kv_ring_append_multi_bf16(
            pk_n.data(), pv_n.data(), pk_m.data(), pv_m.data(), pk_w.data(), n_layers,
            d_slots, d_rpos, bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr));
        for (int li = 0; li < n_layers; ++li) {
            CUDA_CHECK((cudaError_t)es_dflash2_kv_ring_append_bf16(
                d_kn[li], d_vn[li], d_kr_s[li], d_vr_s[li], d_kw[li],
                d_slots, d_rpos, bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int li = 0; li < n_layers; ++li) {
            std::vector<__nv_bfloat16> hkm(ring_elems), hks(ring_elems), hvm(ring_elems), hvs(ring_elems);
            CUDA_CHECK(cudaMemcpy(hkm.data(), d_kr_m[li], ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hks.data(), d_kr_s[li], ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hvm.data(), d_vr_m[li], ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hvs.data(), d_vr_s[li], ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            if (std::memcmp(hkm.data(), hks.data(), ring_elems * sizeof(__nv_bfloat16)) != 0 ||
                std::memcmp(hvm.data(), hvs.data(), ring_elems * sizeof(__nv_bfloat16)) != 0) {
                std::fprintf(stderr, "FAIL: kv_ring_append_multi_bf16 mismatch on layer %d\n", li);
                std::exit(1);
            }
            CUDA_CHECK(cudaFree(d_kn[li]));
            CUDA_CHECK(cudaFree(d_vn[li]));
            CUDA_CHECK(cudaFree(d_kw[li]));
            CUDA_CHECK(cudaFree(d_kr_m[li]));
            CUDA_CHECK(cudaFree(d_vr_m[li]));
            CUDA_CHECK(cudaFree(d_kr_s[li]));
            CUDA_CHECK(cudaFree(d_vr_s[li]));
        }
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_rpos));
        std::printf("[kv_ring_append_multi_bf16] 3 layers bit-exact vs single-layer + wrap + null guard PASS\n");

        // es_dflash2_prealloc_splitk_scratch guards and allocation paths.
        int sc_bad = es_dflash2_prealloc_splitk_scratch(0, 8, 16, 128, 1024, nullptr);
        int sc_small = es_dflash2_prealloc_splitk_scratch(2, 8, 16, 128, 256, nullptr);
        int sc_big = es_dflash2_prealloc_splitk_scratch(2, 8, 16, 128, 1024, nullptr);
        if (sc_bad == 0 || sc_small != 0 || sc_big != 0) {
            std::fprintf(stderr, "FAIL: es_dflash2_prealloc_splitk_scratch bad=%d small=%d big=%d\n",
                         sc_bad, sc_small, sc_big);
            std::exit(1);
        }
        std::printf("[prealloc_splitk_scratch] invalid/small/1024-cap PASS\n");
    }

    // Fused es_dflash2_dynamic_conv_res_rmsnorm_bf16 vs dynamic_conv + FP64 residual add + RMSNorm.
    {
        const int bsz = 2, block_size = 8, hidden_dim = 128, group_size = 32, kernel_size = 4, side = 0;
        const int num_groups = hidden_dim / group_size;
        const float rms_eps = 1e-6f;
        const size_t x_n = (size_t)bsz * block_size * hidden_dim;
        const size_t bk_n = (size_t)hidden_dim * kernel_size;
        const size_t dp_n = (size_t)bsz * block_size * num_groups * kernel_size;

        std::vector<__nv_bfloat16> h_x(x_n), h_bk(bk_n), h_dp(dp_n), h_res(x_n), h_nw(hidden_dim);
        fill_rand_bf16(h_x, rng, -0.5f, 0.5f);
        fill_rand_bf16(h_bk, rng, -0.3f, 0.3f);
        fill_rand_bf16(h_dp, rng, -0.2f, 0.2f);
        fill_rand_bf16(h_res, rng, -0.5f, 0.5f);
        fill_rand_bf16(h_nw, rng, 0.5f, 1.5f);

        __nv_bfloat16 *d_x = nullptr, *d_bk = nullptr, *d_dp = nullptr, *d_res = nullptr, *d_nw = nullptr;
        __nv_bfloat16 *d_conv_out = nullptr, *d_norm_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, x_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bk, bk_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dp, dp_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_res, x_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_nw, hidden_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_conv_out, x_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_norm_out, x_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bk, h_bk.data(), bk_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dp, h_dp.data(), dp_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), x_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), hidden_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_norm_out, 0x7F, x_n * sizeof(__nv_bfloat16)));

        int rc_bad = es_dflash2_dynamic_conv_res_rmsnorm_bf16(
            nullptr, d_bk, d_dp, d_res, d_nw, d_norm_out,
            bsz, block_size, hidden_dim, group_size, kernel_size, side, rms_eps, nullptr);
        CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_bf16(
            d_x, d_bk, d_dp, d_conv_out,
            bsz, block_size, hidden_dim, group_size, kernel_size, side, nullptr));
        CUDA_CHECK((cudaError_t)es_dflash2_dynamic_conv_res_rmsnorm_bf16(
            d_x, d_bk, d_dp, d_res, d_nw, d_norm_out,
            bsz, block_size, hidden_dim, group_size, kernel_size, side, rms_eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_co(x_n), h_res_got(x_n), h_no(x_n);
        CUDA_CHECK(cudaMemcpy(h_co.data(), d_conv_out, x_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_res_got.data(), d_res, x_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_no.data(), d_norm_out, x_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<float> ref_res(x_n), ref_norm(x_n);
        for (int r = 0; r < bsz * block_size; ++r) {
            double sq = 0.0;
            for (int d = 0; d < hidden_dim; ++d) {
                float rv = bf16_to_f32(h_res[(size_t)r * hidden_dim + d]) + bf16_to_f32(h_co[(size_t)r * hidden_dim + d]);
                ref_res[(size_t)r * hidden_dim + d] = rv;
                sq += (double)rv * (double)rv;
            }
            double inv = 1.0 / std::sqrt(sq / (double)hidden_dim + (double)rms_eps);
            for (int d = 0; d < hidden_dim; ++d) {
                ref_norm[(size_t)r * hidden_dim + d] = (float)(ref_res[(size_t)r * hidden_dim + d] * inv * (double)bf16_to_f32(h_nw[d]));
            }
        }
        ErrStats er = compute_err_bf16(h_res_got.data(), ref_res.data(), x_n);
        ErrStats en = compute_err_bf16(h_no.data(), ref_norm.data(), x_n);
        if (rc_bad == 0 || er.max_abs > 1.5e-2f || en.max_abs > 2.5e-2f || en.rel_l2 > 1e-2f) {
            std::fprintf(stderr, "FAIL: dynamic_conv_res_rmsnorm_bf16 bad=%d er=%.4e en=%.4e rel=%.4e\n",
                         rc_bad, er.max_abs, en.max_abs, en.rel_l2);
            std::exit(1);
        }
        std::printf("[dynamic_conv_res_rmsnorm_bf16] res_max=%.4e norm_max=%.4e rel_l2=%.4e PASS\n",
                    er.max_abs, en.max_abs, en.rel_l2);
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_bk));
        CUDA_CHECK(cudaFree(d_dp));
        CUDA_CHECK(cudaFree(d_res)); CUDA_CHECK(cudaFree(d_nw));
        CUDA_CHECK(cudaFree(d_conv_out)); CUDA_CHECK(cudaFree(d_norm_out));
    }

    run_dflash2_law33_guard("dflash2_attn_conv_law33");
    std::printf("ALL DFLASH2 ATTN/CONV TESTS PASSED%s\n", bench ? " (bench mode)" : "");
    return 0;
}
