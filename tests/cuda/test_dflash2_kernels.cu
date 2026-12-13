// Proof tests for DFlash2 block-diffusion speculative drafting CUDA kernels.
// Validates all 6 kernels against FP32 CPU reference implementations.

#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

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

inline bool cpu_is_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static void cpu_topk_and_tail(
    const float* row,
    int vocab_size,
    int eff_k,
    std::vector<float>& topk_val,
    std::vector<int32_t>& topk_idx,
    float& tail_lse,
    float& tail_m,
    float& tail_sum2)
{
    std::vector<int32_t> order((size_t)vocab_size);
    for (int i = 0; i < vocab_size; ++i) order[(size_t)i] = i;
    std::partial_sort(order.begin(), order.begin() + eff_k, order.end(),
                      [&](int32_t a, int32_t b) {
                          return cpu_is_better(row[a], a, row[b], b);
                      });
    topk_val.resize((size_t)eff_k);
    topk_idx.resize((size_t)eff_k);
    std::vector<uint8_t> in_topk((size_t)vocab_size, 0u);
    for (int i = 0; i < eff_k; ++i) {
        topk_idx[(size_t)i] = order[(size_t)i];
        topk_val[(size_t)i] = row[order[(size_t)i]];
        in_topk[(size_t)order[(size_t)i]] = 1u;
    }

    float m = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < vocab_size; ++v) {
        if (!in_topk[(size_t)v] && row[v] > m) {
            m = row[v];
        }
    }
    double sum1 = 0.0;
    double sum2 = 0.0;
    if (std::isfinite(m)) {
        for (int v = 0; v < vocab_size; ++v) {
            if (!in_topk[(size_t)v]) {
                double e = std::exp((double)row[v] - (double)m);
                sum1 += e;
                sum2 += e * e;
            }
        }
    }
    tail_m = m;
    tail_sum2 = (float)sum2;
    tail_lse = (sum1 > 0.0 && std::isfinite(m))
                   ? (float)((double)m + std::log(sum1))
                   : -std::numeric_limits<float>::infinity();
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
// ============================================================================
static void run_select_chain_case(Xorshift32& rng, int bsz, int vocab_size) {
    const int block_size = 8;
    const int selector_rank = 256;
    const int top_k = 16;
    const int n_draft = block_size - 1;

    std::vector<float> h_logits((size_t)bsz * block_size * vocab_size);
    std::vector<half> h_logits_f16_full((size_t)bsz * block_size * vocab_size);
    std::vector<half> h_logits_f16_compact((size_t)bsz * n_draft * vocab_size);
    std::vector<__nv_bfloat16> h_proj((size_t)bsz * block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)vocab_size * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)vocab_size * selector_rank);
    std::vector<int32_t> h_roots((size_t)bsz);
    for (int b = 0; b < bsz; ++b) {
        h_roots[(size_t)b] = (17 + b * 496) % vocab_size;
    }

    fill_rand_f32(h_logits, rng, -5.0f, 5.0f);
    fill_rand_bf16(h_proj, rng, -0.3f, 0.3f);
    fill_rand_bf16(h_pred, rng, -0.3f, 0.3f);
    fill_rand_bf16(h_succ, rng, -0.3f, 0.3f);

    // Inject distinct peaks so Top-K ordering is unambiguous (even after FP16 rounding)
    for (int b = 0; b < bsz; ++b) {
        for (int p = 1; p < block_size; ++p) {
            size_t base = ((size_t)b * block_size + (size_t)p) * vocab_size;
            for (int k = 0; k < top_k; ++k) {
                int tok = (b * 97 + p * 31 + k * 13) % vocab_size;
                h_logits[base + (size_t)tok] = 9.0f - 0.15f * (float)k;
            }
        }
    }

    // Quantize to FP16 and build both full (has_root_row=1) and compact (has_root_row=0) layouts
    std::vector<float> h_logits_from_f16((size_t)bsz * block_size * vocab_size);
    for (size_t i = 0; i < h_logits.size(); ++i) {
        h_logits_f16_full[i] = f32_to_f16(h_logits[i]);
        h_logits_from_f16[i] = f16_to_f32(h_logits_f16_full[i]);
    }
    for (int b = 0; b < bsz; ++b) {
        for (int p = 1; p < block_size; ++p) {
            const half* src = h_logits_f16_full.data() + ((size_t)b * block_size + (size_t)p) * vocab_size;
            half* dst = h_logits_f16_compact.data() + ((size_t)b * n_draft + (size_t)(p - 1)) * vocab_size;
            std::memcpy(dst, src, (size_t)vocab_size * sizeof(half));
        }
    }

    auto compute_cpu_ref = [&](const std::vector<float>& logits_ref,
                               std::vector<int32_t>& ref_tok,
                               std::vector<float>& ref_prob,
                               std::vector<float>& ref_ssq) {
        ref_tok.resize((size_t)bsz * n_draft);
        ref_prob.resize((size_t)bsz * n_draft);
        ref_ssq.resize((size_t)bsz * n_draft);
        for (int b = 0; b < bsz; ++b) {
            int32_t prev = h_roots[(size_t)b];
            for (int p = 1; p < block_size; ++p) {
                const float* row = logits_ref.data() + ((size_t)b * block_size + (size_t)p) * vocab_size;
                std::vector<float> tk_val;
                std::vector<int32_t> tk_idx;
                float tail_lse = 0.0f, tail_m = 0.0f, tail_sum2 = 0.0f;
                cpu_topk_and_tail(row, vocab_size, top_k, tk_val, tk_idx, tail_lse, tail_m, tail_sum2);

                std::vector<float> adj((size_t)top_k);
                const __nv_bfloat16* h_row = h_proj.data() + ((size_t)b * block_size + (size_t)p) * selector_rank;
                const __nv_bfloat16* p_row = h_pred.data() + (size_t)prev * selector_rank;
                float m_adj = tail_lse;
                int best_i = 0;
                for (int i = 0; i < top_k; ++i) {
                    const __nv_bfloat16* s_row = h_succ.data() + (size_t)tk_idx[(size_t)i] * selector_rank;
                    float delta = 0.0f;
                    for (int r = 0; r < selector_rank; ++r) {
                        delta += bf16_to_f32(h_row[r]) * bf16_to_f32(p_row[r]) * bf16_to_f32(s_row[r]);
                    }
                    adj[(size_t)i] = tk_val[(size_t)i] + delta;
                    if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
                    if (cpu_is_better(adj[(size_t)i], tk_idx[(size_t)i], adj[(size_t)best_i], tk_idx[(size_t)best_i])) {
                        best_i = i;
                    }
                }
                double z = std::isfinite(tail_lse) ? std::exp((double)tail_lse - (double)m_adj) : 0.0;
                for (int i = 0; i < top_k; ++i) z += std::exp((double)adj[(size_t)i] - (double)m_adj);
                double ssq = 0.0;
                float best_p = 0.0f;
                for (int i = 0; i < top_k; ++i) {
                    double pr = std::exp((double)adj[(size_t)i] - (double)m_adj) / z;
                    ssq += pr * pr;
                    if (i == best_i) best_p = (float)pr;
                }
                if (std::isfinite(tail_m) && tail_sum2 > 0.0f) {
                    double sc = std::exp((double)tail_m - (double)m_adj) / z;
                    ssq += (double)tail_sum2 * sc * sc;
                }
                size_t out_off = (size_t)b * n_draft + (size_t)(p - 1);
                ref_tok[out_off] = tk_idx[(size_t)best_i];
                ref_prob[out_off] = best_p;
                ref_ssq[out_off] = (float)ssq;
                prev = tk_idx[(size_t)best_i];
            }
        }
    };

    std::vector<int32_t> ref_tok_f32, ref_tok_f16;
    std::vector<float> ref_prob_f32, ref_ssq_f32, ref_prob_f16, ref_ssq_f16;
    compute_cpu_ref(h_logits, ref_tok_f32, ref_prob_f32, ref_ssq_f32);
    compute_cpu_ref(h_logits_from_f16, ref_tok_f16, ref_prob_f16, ref_ssq_f16);

    std::vector<int32_t> h_tok((size_t)bsz * n_draft);
    std::vector<float> h_prob((size_t)bsz * n_draft);
    std::vector<float> h_ssq((size_t)bsz * n_draft);

    float *d_logits = nullptr, *d_prob = nullptr, *d_ssq = nullptr;
    half *d_logits_f16_full = nullptr, *d_logits_f16_compact = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_roots = nullptr, *d_tok = nullptr;
    void* d_scratch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16_full, h_logits_f16_full.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16_compact, h_logits_f16_compact.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_roots, h_roots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, h_tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prob, h_prob.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssq, h_ssq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)bsz * (size_t)n_draft * 32u * 288u));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits_f16_full, h_logits_f16_full.data(), h_logits_f16_full.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits_f16_compact, h_logits_f16_compact.data(), h_logits_f16_compact.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, h_roots.data(), h_roots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto verify_result = [&](const char* label, float latency_us,
                             const std::vector<int32_t>& ref_tok,
                             const std::vector<float>& ref_prob,
                             const std::vector<float>& ref_ssq) {
        CUDA_CHECK(cudaMemcpy(h_tok.data(), d_tok, h_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_prob.data(), d_prob, h_prob.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ssq.data(), d_ssq, h_ssq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int tok_mism = 0;
        for (size_t i = 0; i < h_tok.size(); ++i) {
            if (h_tok[i] != ref_tok[i]) ++tok_mism;
        }
        ErrStats err_p = compute_err_f32(h_prob.data(), ref_prob.data(), h_prob.size());
        ErrStats err_s = compute_err_f32(h_ssq.data(), ref_ssq.data(), h_ssq.size());
        std::printf("[%s bsz=%d V=%d] tok_mism=%d prob_max_abs=%.6e ssq_max_abs=%.6e latency=%.1f us\n",
                    label, bsz, vocab_size, tok_mism, err_p.max_abs, err_s.max_abs, latency_us);
        if (tok_mism != 0 || err_p.max_abs > 2e-3f || err_s.max_abs > 2e-3f) {
            std::fprintf(stderr, "FAIL: %s (bsz=%d V=%d) mismatch\n", label, bsz, vocab_size);
            std::exit(1);
        }
    };

    // 1. es_dflash2_select_chain_bf16 (FP32 logits, static scratch)
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
        d_logits, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
        d_logits, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, nullptr));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_f32 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f32, ev0, ev1));
    verify_result("select_chain_bf16", ms_f32 * 1000.0f, ref_tok_f32, ref_prob_f32, ref_ssq_f32);

    // 2. es_dflash2_select_chain_f16 (has_root_row=1, explicit scratch)
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_full, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 1, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_full, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 1, d_scratch, nullptr));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_f16_r1 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f16_r1, ev0, ev1));
    verify_result("select_chain_f16_r1", ms_f16_r1 * 1000.0f, ref_tok_f16, ref_prob_f16, ref_ssq_f16);

    // 3. es_dflash2_select_chain_f16 (has_root_row=0, explicit scratch)
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_compact, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16(
        d_logits_f16_compact, d_proj, d_pred, d_succ, d_roots,
        d_tok, d_prob, d_ssq,
        bsz, block_size, vocab_size, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_f16_r0 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f16_r0, ev0, ev1));
    verify_result("select_chain_f16_r0", ms_f16_r0 * 1000.0f, ref_tok_f16, ref_prob_f16, ref_ssq_f16);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_logits_f16_full));
    CUDA_CHECK(cudaFree(d_logits_f16_compact));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_prob));
    CUDA_CHECK(cudaFree(d_ssq));
    CUDA_CHECK(cudaFree(d_scratch));
}

static void test_select_chain(Xorshift32& rng) {
    run_select_chain_case(rng, 3, 4096);
    run_select_chain_case(rng, 1, 248320);
}

// ============================================================================
// Test 6: es_dflash2_select_tree_bf16 & es_dflash2_select_tree_f16_mapped
// (2-stage parallel + deep-spine guarantee + high-prob siblings at depths 1..4)
// ============================================================================
struct CpuTreeNode {
    int32_t tok;
    int32_t par;
    int32_t dep;
    float   scr;
};

static std::vector<CpuTreeNode> cpu_build_deep_spine_tree(
    const std::vector<std::vector<float>>& pos_val,
    const std::vector<std::vector<int32_t>>& pos_idx,
    const std::vector<float>& pos_tail_lse,
    const __nv_bfloat16* h_proj,
    const __nv_bfloat16* h_pred,
    const __nv_bfloat16* h_succ,
    int32_t root_token,
    int block_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor)
{
    constexpr float kMinSibProb = 0.15f;
    constexpr int   kMaxSibDep  = 4;
    const int eff_b = std::min(branch_factor, top_k);
    const int target_nodes = std::min(max_nodes, 15);
    const int spine_nodes = std::min(block_size, target_nodes);

    std::vector<CpuTreeNode> tree;
    std::vector<CpuTreeNode> frontier;
    tree.push_back({root_token, -1, 0, 1.0f});

    auto eval_node = [&](int u, int next_pos, std::vector<float>& adj, std::vector<float>& probs) {
        adj.resize((size_t)top_k);
        probs.resize((size_t)top_k);
        const int32_t prev = tree[(size_t)u].tok;
        const bool use_cb = (h_proj != nullptr && h_pred != nullptr && h_succ != nullptr &&
                             selector_rank > 0 && prev >= 0 && prev < full_vocab_size);
        const __nv_bfloat16* h_row = use_cb ? (h_proj + (size_t)next_pos * selector_rank) : nullptr;
        const __nv_bfloat16* p_row = use_cb ? (h_pred + (size_t)prev * selector_rank) : nullptr;
        float m_adj = pos_tail_lse[(size_t)next_pos];
        for (int i = 0; i < top_k; ++i) {
            const int32_t cand = pos_idx[(size_t)next_pos][(size_t)i];
            float delta = 0.0f;
            if (use_cb && cand >= 0 && cand < full_vocab_size) {
                const __nv_bfloat16* s_row = h_succ + (size_t)cand * selector_rank;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += bf16_to_f32(h_row[r]) * bf16_to_f32(p_row[r]) * bf16_to_f32(s_row[r]);
                }
            }
            adj[(size_t)i] = (cand >= 0 && cand < full_vocab_size)
                                 ? (pos_val[(size_t)next_pos][(size_t)i] + delta)
                                 : -std::numeric_limits<float>::infinity();
            if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
        }
        double z = std::isfinite(pos_tail_lse[(size_t)next_pos])
                       ? std::exp((double)pos_tail_lse[(size_t)next_pos] - (double)m_adj)
                       : 0.0;
        for (int i = 0; i < top_k; ++i) z += std::exp((double)adj[(size_t)i] - (double)m_adj);
        for (int i = 0; i < top_k; ++i) {
            probs[(size_t)i] = (z > 0.0) ? (float)(std::exp((double)adj[(size_t)i] - (double)m_adj) / z) : 0.0f;
        }
    };

    // Phase A: guaranteed greedy depth-(block_size-1) spine
    for (int pos = 1; pos < spine_nodes; ++pos) {
        const int u = pos - 1;
        std::vector<float> adj, probs;
        eval_node(u, pos, adj, probs);
        int best_i = 0;
        for (int i = 1; i < top_k; ++i) {
            if (cpu_is_better(adj[(size_t)i], pos_idx[(size_t)pos][(size_t)i],
                              adj[(size_t)best_i], pos_idx[(size_t)pos][(size_t)best_i])) {
                best_i = i;
            }
        }
        const int32_t raw_tok = pos_idx[(size_t)pos][(size_t)best_i];
        const bool tok_ok = (raw_tok >= 0 && raw_tok < full_vocab_size);
        tree.push_back({tok_ok ? raw_tok : 0, u, pos,
                        tree[(size_t)u].scr * (tok_ok ? probs[(size_t)best_i] : 0.0f)});

        if (pos <= kMaxSibDep && target_nodes > spine_nodes && eff_b > 1) {
            std::vector<uint8_t> used((size_t)top_k, 0u);
            used[(size_t)best_i] = 1u;
            for (int bi = 1; bi < eff_b; ++bi) {
                int sib_i = -1;
                for (int i = 0; i < top_k; ++i) {
                    if (used[(size_t)i] || probs[(size_t)i] < kMinSibProb) continue;
                    const int32_t cand = pos_idx[(size_t)pos][(size_t)i];
                    if (cand < 0 || cand >= full_vocab_size) continue;
                    if (sib_i < 0 || cpu_is_better(probs[(size_t)i], cand,
                                                   probs[(size_t)sib_i], pos_idx[(size_t)pos][(size_t)sib_i])) {
                        sib_i = i;
                    }
                }
                if (sib_i < 0) break;
                used[(size_t)sib_i] = 1u;
                frontier.push_back({pos_idx[(size_t)pos][(size_t)sib_i], u, pos,
                                    tree[(size_t)u].scr * probs[(size_t)sib_i]});
            }
        }
    }

    // Phase B: best-first sibling expansion at depths 1..4
    while ((int)tree.size() < target_nodes && !frontier.empty()) {
        int best_f = 0;
        for (int f = 1; f < (int)frontier.size(); ++f) {
            const auto& a = frontier[(size_t)f];
            const auto& b = frontier[(size_t)best_f];
            bool better = (a.scr > b.scr) ||
                          (a.scr == b.scr && a.par < b.par) ||
                          (a.scr == b.scr && a.par == b.par && a.tok < b.tok);
            if (better) best_f = f;
        }
        CpuTreeNode picked = frontier[(size_t)best_f];
        frontier[(size_t)best_f] = frontier.back();
        frontier.pop_back();
        const int new_id = (int)tree.size();
        tree.push_back(picked);

        const int next_pos = picked.dep + 1;
        if ((int)tree.size() < target_nodes && next_pos <= kMaxSibDep && next_pos < block_size) {
            std::vector<float> adj, probs;
            eval_node(new_id, next_pos, adj, probs);
            std::vector<uint8_t> used((size_t)top_k, 0u);
            for (int bi = 0; bi < eff_b; ++bi) {
                int best_i = -1;
                for (int i = 0; i < top_k; ++i) {
                    if (used[(size_t)i] || probs[(size_t)i] < kMinSibProb) continue;
                    const int32_t cand = pos_idx[(size_t)next_pos][(size_t)i];
                    if (cand < 0 || cand >= full_vocab_size) continue;
                    if (best_i < 0 || cpu_is_better(probs[(size_t)i], cand,
                                                    probs[(size_t)best_i], pos_idx[(size_t)next_pos][(size_t)best_i])) {
                        best_i = i;
                    }
                }
                if (best_i < 0) break;
                used[(size_t)best_i] = 1u;
                frontier.push_back({pos_idx[(size_t)next_pos][(size_t)best_i], new_id, next_pos,
                                    tree[(size_t)new_id].scr * probs[(size_t)best_i]});
            }
        }
    }
    return tree;
}

static void test_select_tree(Xorshift32& rng) {
    const int block_size = 8;
    const int vocab_size = 4096;
    const int selector_rank = 256;
    const int top_k = 16;
    const int branch_factor = 4;
    const int32_t root_token = 42;

    std::vector<float> h_logits((size_t)block_size * vocab_size);
    std::vector<__nv_bfloat16> h_proj((size_t)block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)vocab_size * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)vocab_size * selector_rank);

    fill_rand_f32(h_logits, rng, -5.0f, 1.0f);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);

    // Inject two strong competing candidates at depths 1..4 so p >= 0.15 siblings form
    for (int p = 1; p < block_size; ++p) {
        size_t base = (size_t)p * vocab_size;
        for (int k = 0; k < top_k; ++k) {
            int tok = (p * 113 + k * 29 + 7) % vocab_size;
            h_logits[base + (size_t)tok] = (k < 2) ? (10.0f - 0.35f * (float)k) : (7.0f - 0.25f * (float)k);
        }
    }

    float *d_logits = nullptr, *d_scores = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_tok = nullptr, *d_par = nullptr, *d_chain_tok = nullptr, *d_roots = nullptr;
    int *d_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tok, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_par, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, 15 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_chain_tok, (size_t)(block_size - 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_roots, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, &root_token, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Verify spine matches es_dflash2_select_chain_bf16 bit-for-bit
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_bf16(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_chain_tok, nullptr, nullptr,
        1, block_size, vocab_size, selector_rank, top_k, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> chain_tok((size_t)(block_size - 1));
    CUDA_CHECK(cudaMemcpy(chain_tok.data(), d_chain_tok, chain_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<std::vector<float>> pos_val((size_t)block_size);
    std::vector<std::vector<int32_t>> pos_idx((size_t)block_size);
    std::vector<float> pos_tail_lse((size_t)block_size, -std::numeric_limits<float>::infinity());
    for (int p = 1; p < block_size; ++p) {
        float tm = 0.0f, ts2 = 0.0f;
        cpu_topk_and_tail(h_logits.data() + (size_t)p * vocab_size, vocab_size, top_k,
                          pos_val[(size_t)p], pos_idx[(size_t)p], pos_tail_lse[(size_t)p], tm, ts2);
    }

    const int budgets[] = {3, 5, 7, 11, 15};
    for (int max_nodes : budgets) {
        CUDA_CHECK((cudaError_t)es_dflash2_select_tree_bf16(
            d_logits, d_proj, d_pred, d_succ, root_token,
            d_tok, d_par, d_scores, d_cnt,
            block_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        int got_cnt = 0;
        std::vector<int32_t> got_tok(15), got_par(15);
        std::vector<float> got_scr(15);
        CUDA_CHECK(cudaMemcpy(&got_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_par.data(), d_par, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_scr.data(), d_scores, 15 * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<CpuTreeNode> ref_tree = cpu_build_deep_spine_tree(
            pos_val, pos_idx, pos_tail_lse, h_proj.data(), h_pred.data(), h_succ.data(),
            root_token, block_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor);

        const int ref_cnt = (int)ref_tree.size();
        int mism = (got_cnt != ref_cnt) ? 1 : 0;
        float max_scr_err = 0.0f;
        for (int i = 0; i < std::min(got_cnt, ref_cnt); ++i) {
            if (got_tok[(size_t)i] != ref_tree[(size_t)i].tok || got_par[(size_t)i] != ref_tree[(size_t)i].par) {
                ++mism;
            }
            float d = std::fabs(got_scr[(size_t)i] - ref_tree[(size_t)i].scr);
            if (d > max_scr_err) max_scr_err = d;
        }
        // Deep-spine guarantee: nodes 1..min(block_size-1, max_nodes-1) match chain_tok
        const int spine_draft = std::min(block_size - 1, max_nodes - 1);
        for (int i = 0; i < spine_draft; ++i) {
            if (got_tok[(size_t)(i + 1)] != chain_tok[(size_t)i] || got_par[(size_t)(i + 1)] != i) {
                ++mism;
            }
        }
        std::printf("[select_tree_bf16 max=%d] count=%d (ref=%d) mism=%d scr_max_abs=%.6e\n",
                    max_nodes, got_cnt, ref_cnt, mism, max_scr_err);
        if (mism != 0 || max_scr_err > 1e-4f) {
            std::fprintf(stderr, "FAIL: select_tree_bf16 mismatch for max_nodes=%d\n", max_nodes);
            std::exit(1);
        }
    }

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_chain_tok));
    CUDA_CHECK(cudaFree(d_roots));
}

static void test_select_tree_f16_mapped(Xorshift32& rng) {
    const int block_size = 8;
    const int n_draft = block_size - 1;
    const int short_vocab = 32768;
    const int full_vocab = 65536;
    const int selector_rank = 256;
    const int top_k = 16;
    const int max_nodes = 15;
    const int branch_factor = 4;
    const int32_t root_token = 12345;

    std::vector<int32_t> h_vmap((size_t)short_vocab);
    std::vector<int32_t> h_vmap_bad((size_t)short_vocab);
    for (int c = 0; c < short_vocab; ++c) {
        h_vmap[(size_t)c] = (c * 2 + 1009) % full_vocab;
        h_vmap_bad[(size_t)c] = (h_vmap[(size_t)c] + 1) % full_vocab;
    }

    std::vector<float> h_logits_f32((size_t)n_draft * short_vocab);
    fill_rand_f32(h_logits_f32, rng, -5.0f, 1.0f);
    for (int p = 0; p < n_draft; ++p) {
        size_t base = (size_t)p * short_vocab;
        for (int k = 0; k < top_k; ++k) {
            int c = (p * 173 + k * 41 + 19) % short_vocab;
            h_logits_f32[base + (size_t)c] = (k < 2) ? (10.0f - 0.35f * (float)k) : (6.5f - 0.25f * (float)k);
        }
    }

    // Plant an explicit tie across distinct chunks to verify smaller-token-ID tie-breaking.
    h_logits_f32[17] = 10.0f;
    h_logits_f32[(short_vocab / 2) + 17] = 10.0f;

    std::vector<half> h_logits_f16(h_logits_f32.size());
    std::vector<float> h_logits_q(h_logits_f32.size());
    for (size_t i = 0; i < h_logits_f32.size(); ++i) {
        h_logits_f16[i] = __float2half_rn(h_logits_f32[i]);
        h_logits_q[i] = __half2float(h_logits_f16[i]);
    }

    std::vector<__nv_bfloat16> h_proj((size_t)block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)full_vocab * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)full_vocab * selector_rank);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);

    std::vector<std::vector<float>> pos_val((size_t)block_size);
    std::vector<std::vector<int32_t>> pos_idx((size_t)block_size);
    std::vector<float> pos_tail_lse((size_t)block_size, -std::numeric_limits<float>::infinity());
    for (int p = 1; p < block_size; ++p) {
        float tm = 0.0f, ts2 = 0.0f;
        cpu_topk_and_tail(h_logits_q.data() + (size_t)(p - 1) * short_vocab, short_vocab, top_k,
                          pos_val[(size_t)p], pos_idx[(size_t)p], pos_tail_lse[(size_t)p], tm, ts2);
        for (int i = 0; i < top_k; ++i) {
            pos_idx[(size_t)p][(size_t)i] = h_vmap[(size_t)pos_idx[(size_t)p][(size_t)i]];
        }
    }

    std::vector<CpuTreeNode> ref_tree = cpu_build_deep_spine_tree(
        pos_val, pos_idx, pos_tail_lse, h_proj.data(), h_pred.data(), h_succ.data(),
        root_token, block_size, full_vocab, selector_rank, top_k, max_nodes, branch_factor);

    half* d_logits = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_vmap = nullptr, *d_tok = nullptr, *d_par = nullptr, *d_chain_tok = nullptr, *d_roots = nullptr;
    float* d_scores = nullptr;
    int* d_cnt = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t)n_draft * 32u * 288u;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits_f16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_vmap, h_vmap.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_par, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, 15 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_chain_tok, (size_t)n_draft * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_roots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits_f16.data(), h_logits_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap.data(), h_vmap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, &root_token, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Reference chain output with vocab_map + bigram codebook
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
        d_chain_tok, nullptr, nullptr,
        1, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> chain_tok((size_t)n_draft);
    CUDA_CHECK(cudaMemcpy(chain_tok.data(), d_chain_tok, chain_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Warmup + timed run of es_dflash2_select_tree_f16_mapped
    CUDA_CHECK((cudaError_t)es_dflash2_select_tree_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, root_token, d_vmap,
        d_tok, d_par, d_scores, d_cnt,
        block_size, short_vocab, full_vocab, selector_rank, top_k, max_nodes, branch_factor, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    const int iters = 100;
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK((cudaError_t)es_dflash2_select_tree_f16_mapped(
            d_logits, d_proj, d_pred, d_succ, root_token, d_vmap,
            d_tok, d_par, d_scores, d_cnt,
            block_size, short_vocab, full_vocab, selector_rank, top_k, max_nodes, branch_factor, 0, d_scratch, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    int got_cnt = 0;
    std::vector<int32_t> got_tok(15), got_par(15);
    std::vector<float> got_scr(15);
    CUDA_CHECK(cudaMemcpy(&got_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_par.data(), d_par, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_scr.data(), d_scores, 15 * sizeof(float), cudaMemcpyDeviceToHost));

    const int ref_cnt = (int)ref_tree.size();
    int mism = (got_cnt != ref_cnt) ? 1 : 0;
    float max_scr_err = 0.0f;
    for (int i = 0; i < std::min(got_cnt, ref_cnt); ++i) {
        if (got_tok[(size_t)i] != ref_tree[(size_t)i].tok || got_par[(size_t)i] != ref_tree[(size_t)i].par) {
            ++mism;
        }
        float d = std::fabs(got_scr[(size_t)i] - ref_tree[(size_t)i].scr);
        if (d > max_scr_err) max_scr_err = d;
    }
    for (int i = 0; i < n_draft; ++i) {
        if (got_tok[(size_t)(i + 1)] != chain_tok[(size_t)i] || got_par[(size_t)(i + 1)] != i) {
            ++mism;
        }
    }
    std::printf("[select_tree_f16_mapped V=%d->%d] count=%d (ref=%d) mism=%d scr_max_abs=%.6e latency=%.1f us\n",
                short_vocab, full_vocab, got_cnt, ref_cnt, mism, max_scr_err, (ms * 1000.0f) / iters);
    if (mism != 0 || max_scr_err > 1e-4f || got_cnt <= block_size) {
        std::fprintf(stderr, "FAIL: select_tree_f16_mapped mismatch or missing siblings\n");
        std::exit(1);
    }

    // Sabotage arm: corrupt vocab_map and verify full-vocab output tokens change
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap_bad.data(), h_vmap_bad.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK((cudaError_t)es_dflash2_select_tree_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, root_token, d_vmap,
        d_tok, d_par, d_scores, d_cnt,
        block_size, short_vocab, full_vocab, selector_rank, top_k, max_nodes, branch_factor, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> bad_tok(15);
    CUDA_CHECK(cudaMemcpy(bad_tok.data(), d_tok, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int sab_changed = 0;
    for (int i = 1; i < got_cnt; ++i) {
        if (bad_tok[(size_t)i] != got_tok[(size_t)i]) ++sab_changed;
    }
    std::printf("[select_tree_f16_mapped sabotage] changed_toks=%d/%d\n", sab_changed, got_cnt - 1);
    if (sab_changed == 0) {
        std::fprintf(stderr, "FAIL: select_tree_f16_mapped sabotage did not change output\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_vmap));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_chain_tok));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_scratch));
}

static void test_select_chain_f16_mapped(Xorshift32& rng) {
    const int bsz = 2;
    const int block_size = 8;
    const int n_draft = block_size - 1;
    const int short_vocab = 4096;
    const int full_vocab = 16384;
    const int selector_rank = 256;
    const int top_k = 16;

    std::vector<int32_t> h_vmap((size_t)short_vocab);
    std::vector<int32_t> h_vmap_bad((size_t)short_vocab);
    for (int c = 0; c < short_vocab; ++c) {
        h_vmap[(size_t)c] = (c * 3 + 1009) % full_vocab;
        h_vmap_bad[(size_t)c] = (h_vmap[(size_t)c] + 1) % full_vocab;
    }

    std::vector<float> h_logits_f32((size_t)bsz * n_draft * short_vocab);
    fill_rand_f32(h_logits_f32, rng, -5.0f, 5.0f);
    for (int b = 0; b < bsz; ++b) {
        for (int p = 0; p < n_draft; ++p) {
            size_t base = ((size_t)b * n_draft + (size_t)p) * short_vocab;
            for (int k = 0; k < top_k; ++k) {
                int c = (b * 131 + p * 73 + k * 29 + 11) % short_vocab;
                h_logits_f32[base + (size_t)c] = 8.0f - 0.15f * (float)k;
            }
        }
    }

    // Plant an explicit tie across distinct chunks to verify smaller-token-ID tie-breaking.
    for (int b = 0; b < bsz; ++b) {
        size_t base = ((size_t)b * n_draft) * short_vocab;
        h_logits_f32[base + 17] = 8.0f;
        h_logits_f32[base + (short_vocab / 2) + 17] = 8.0f;
    }

    std::vector<half> h_logits_f16(h_logits_f32.size());
    std::vector<float> h_logits_q(h_logits_f32.size());
    for (size_t i = 0; i < h_logits_f32.size(); ++i) {
        h_logits_f16[i] = __float2half_rn(h_logits_f32[i]);
        h_logits_q[i] = __half2float(h_logits_f16[i]);
    }

    std::vector<__nv_bfloat16> h_proj((size_t)bsz * block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)full_vocab * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)full_vocab * selector_rank);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);

    std::vector<int32_t> h_roots = {12345, 9876};

    // CPU FP64 reference with vocab_map remap
    std::vector<int32_t> ref_tok((size_t)bsz * n_draft);
    std::vector<float> ref_prob((size_t)bsz * n_draft);
    std::vector<float> ref_ssq((size_t)bsz * n_draft);
    for (int b = 0; b < bsz; ++b) {
        int32_t prev = h_roots[(size_t)b];
        for (int p = 1; p < block_size; ++p) {
            const float* row = h_logits_q.data() + ((size_t)b * n_draft + (size_t)(p - 1)) * short_vocab;
            std::vector<float> tk_v;
            std::vector<int32_t> tk_i;
            float tail_lse = -std::numeric_limits<float>::infinity();
            float tail_m = -std::numeric_limits<float>::infinity();
            float tail_sum2 = 0.0f;
            cpu_topk_and_tail(row, short_vocab, top_k, tk_v, tk_i, tail_lse, tail_m, tail_sum2);

            const __nv_bfloat16* h_row = h_proj.data() + ((size_t)b * block_size + (size_t)p) * selector_rank;
            const __nv_bfloat16* p_row = h_pred.data() + (size_t)prev * selector_rank;
            std::vector<double> adj((size_t)top_k);
            std::vector<int32_t> full_i((size_t)top_k);
            double m_adj = (double)tail_lse;
            int best_i = 0;
            for (int i = 0; i < top_k; ++i) {
                full_i[(size_t)i] = h_vmap[(size_t)tk_i[(size_t)i]];
                const __nv_bfloat16* s_row = h_succ.data() + (size_t)full_i[(size_t)i] * selector_rank;
                double delta = 0.0;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += (double)bf16_to_f32(h_row[r]) * (double)bf16_to_f32(p_row[r]) * (double)bf16_to_f32(s_row[r]);
                }
                adj[(size_t)i] = (double)tk_v[(size_t)i] + delta;
                if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
                if (cpu_is_better((float)adj[(size_t)i], full_i[(size_t)i], (float)adj[(size_t)best_i], full_i[(size_t)best_i])) {
                    best_i = i;
                }
            }
            double z = std::isfinite(tail_lse) ? std::exp((double)tail_lse - m_adj) : 0.0;
            for (int i = 0; i < top_k; ++i) z += std::exp(adj[(size_t)i] - m_adj);
            double sum_sq = 0.0;
            double best_p = 0.0;
            for (int i = 0; i < top_k; ++i) {
                double pr = std::exp(adj[(size_t)i] - m_adj) / z;
                sum_sq += pr * pr;
                if (i == best_i) best_p = pr;
            }
            if (std::isfinite(tail_m) && tail_sum2 > 0.0f) {
                double sc = std::exp((double)tail_m - m_adj) / z;
                sum_sq += (double)tail_sum2 * sc * sc;
            }
            size_t out_off = (size_t)b * n_draft + (size_t)(p - 1);
            ref_tok[out_off] = full_i[(size_t)best_i];
            ref_prob[out_off] = (float)best_p;
            ref_ssq[out_off] = (float)sum_sq;
            prev = full_i[(size_t)best_i];
        }
    }

    half* d_logits = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_roots = nullptr, *d_vmap = nullptr, *d_tok = nullptr;
    float *d_prob = nullptr, *d_ssq = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t)bsz * n_draft * 64 * 144;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits_f16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_roots, h_roots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_vmap, h_vmap.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, ref_tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prob, ref_prob.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssq, ref_ssq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits_f16.data(), h_logits_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, h_roots.data(), h_roots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap.data(), h_vmap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
        d_tok, d_prob, d_ssq,
        bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_tok(ref_tok.size());
    std::vector<float> got_prob(ref_prob.size()), got_ssq(ref_ssq.size());
    CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_prob.data(), d_prob, got_prob.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ssq.data(), d_ssq, got_ssq.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int tok_mism = 0;
    for (size_t i = 0; i < ref_tok.size(); ++i) {
        if (got_tok[i] != ref_tok[i]) ++tok_mism;
    }
    ErrStats err_p = compute_err_f32(got_prob.data(), ref_prob.data(), ref_prob.size());
    ErrStats err_s = compute_err_f32(got_ssq.data(), ref_ssq.data(), ref_ssq.size());
    std::printf("[select_chain_f16_mapped V=%d->%d] tok_mism=%d prob_max_abs=%.6e ssq_max_abs=%.6e\n",
                short_vocab, full_vocab, tok_mism, err_p.max_abs, err_s.max_abs);
    if (tok_mism != 0 || err_p.max_abs >= 1e-6f || err_s.max_abs >= 1e-6f) {
        std::fprintf(stderr, "FAIL: select_chain_f16_mapped mismatch\n");
        std::exit(1);
    }

    // Sabotage arm: corrupt vocab_map and verify output tokens change
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap_bad.data(), h_vmap_bad.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
        d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
        d_tok, d_prob, d_ssq,
        bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> bad_tok(ref_tok.size());
    CUDA_CHECK(cudaMemcpy(bad_tok.data(), d_tok, bad_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int sab_mism = 0;
    for (size_t i = 0; i < ref_tok.size(); ++i) {
        if (bad_tok[i] != ref_tok[i]) ++sab_mism;
    }
    std::printf("[select_chain_f16_mapped sabotage] changed_toks=%d/%zu\n", sab_mism, ref_tok.size());
    if (sab_mism == 0) {
        std::fprintf(stderr, "FAIL: select_chain_f16_mapped sabotage did not change output\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_vmap));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_prob));
    CUDA_CHECK(cudaFree(d_ssq));
    CUDA_CHECK(cudaFree(d_scratch));
}

static void test_select_chain_f16_mapped_bench(Xorshift32& rng) {
    const int bsz = 1;
    const int block_size = 8;
    const int n_draft = block_size - 1;
    const int short_vocab = 32768;
    const int full_vocab = 65536;
    const int selector_rank = 256;
    const int top_ks[2] = {16, 32};

    std::vector<int32_t> h_vmap((size_t)short_vocab);
    for (int c = 0; c < short_vocab; ++c) {
        h_vmap[(size_t)c] = (c * 2 + 1009) % full_vocab;
    }

    std::vector<float> h_logits_f32((size_t)n_draft * short_vocab);
    fill_rand_f32(h_logits_f32, rng, -5.0f, 1.0f);
    for (int p = 0; p < n_draft; ++p) {
        size_t base = (size_t)p * short_vocab;
        for (int k = 0; k < 32; ++k) {
            int c = (p * 173 + k * 41 + 19) % short_vocab;
            h_logits_f32[base + (size_t)c] = 9.0f - 0.125f * (float)k;
        }
        // Tie across distant chunks to exercise exact tie-breaking under full 32K vocab
        h_logits_f32[base + 23] = 9.0f;
        h_logits_f32[base + 20023] = 9.0f;
    }
    std::vector<half> h_logits_f16(h_logits_f32.size());
    std::vector<float> h_logits_q(h_logits_f32.size());
    for (size_t i = 0; i < h_logits_f32.size(); ++i) {
        h_logits_f16[i] = __float2half_rn(h_logits_f32[i]);
        h_logits_q[i] = __half2float(h_logits_f16[i]);
    }

    std::vector<__nv_bfloat16> h_proj((size_t)block_size * selector_rank);
    std::vector<__nv_bfloat16> h_pred((size_t)full_vocab * selector_rank);
    std::vector<__nv_bfloat16> h_succ((size_t)full_vocab * selector_rank);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);
    const int32_t root_tok = 12345;

    half* d_logits = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_roots = nullptr, *d_vmap = nullptr, *d_tok = nullptr;
    float *d_prob = nullptr, *d_ssq = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t)n_draft * 32u * 288u;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits_f16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_roots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_vmap, h_vmap.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)n_draft * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prob, (size_t)n_draft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssq, (size_t)n_draft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits_f16.data(), h_logits_f16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_roots, &root_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vmap, h_vmap.data(), h_vmap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int ki = 0; ki < 2; ++ki) {
        const int top_k = top_ks[ki];
        std::vector<int32_t> ref_tok((size_t)n_draft);
        std::vector<float> ref_prob((size_t)n_draft), ref_ssq((size_t)n_draft);
        int32_t prev = root_tok;
        for (int p = 1; p < block_size; ++p) {
            const float* row = h_logits_q.data() + (size_t)(p - 1) * short_vocab;
            std::vector<float> tk_v;
            std::vector<int32_t> tk_i;
            float tail_lse = -std::numeric_limits<float>::infinity();
            float tail_m = -std::numeric_limits<float>::infinity();
            float tail_sum2 = 0.0f;
            cpu_topk_and_tail(row, short_vocab, top_k, tk_v, tk_i, tail_lse, tail_m, tail_sum2);

            const __nv_bfloat16* h_row = h_proj.data() + (size_t)p * selector_rank;
            const __nv_bfloat16* p_row = h_pred.data() + (size_t)prev * selector_rank;
            std::vector<double> adj((size_t)top_k);
            std::vector<int32_t> full_i((size_t)top_k);
            double m_adj = (double)tail_lse;
            int best_i = 0;
            for (int i = 0; i < top_k; ++i) {
                full_i[(size_t)i] = h_vmap[(size_t)tk_i[(size_t)i]];
                const __nv_bfloat16* s_row = h_succ.data() + (size_t)full_i[(size_t)i] * selector_rank;
                double delta = 0.0;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += (double)bf16_to_f32(h_row[r]) * (double)bf16_to_f32(p_row[r]) * (double)bf16_to_f32(s_row[r]);
                }
                adj[(size_t)i] = (double)tk_v[(size_t)i] + delta;
                if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
                if (cpu_is_better((float)adj[(size_t)i], full_i[(size_t)i], (float)adj[(size_t)best_i], full_i[(size_t)best_i])) {
                    best_i = i;
                }
            }
            double z = std::isfinite(tail_lse) ? std::exp((double)tail_lse - m_adj) : 0.0;
            for (int i = 0; i < top_k; ++i) z += std::exp(adj[(size_t)i] - m_adj);
            double sum_sq = 0.0, best_p = 0.0;
            for (int i = 0; i < top_k; ++i) {
                double pr = std::exp(adj[(size_t)i] - m_adj) / z;
                sum_sq += pr * pr;
                if (i == best_i) best_p = pr;
            }
            if (std::isfinite(tail_m) && tail_sum2 > 0.0f) {
                double sc = std::exp((double)tail_m - m_adj) / z;
                sum_sq += (double)tail_sum2 * sc * sc;
            }
            ref_tok[(size_t)(p - 1)] = full_i[(size_t)best_i];
            ref_prob[(size_t)(p - 1)] = (float)best_p;
            ref_ssq[(size_t)(p - 1)] = (float)sum_sq;
            prev = full_i[(size_t)best_i];
        }

        // Warmup + timed micro-bench
        CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
            d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
            d_tok, d_prob, d_ssq,
            bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const int iters = 100;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK((cudaError_t)es_dflash2_select_chain_f16_mapped(
                d_logits, d_proj, d_pred, d_succ, d_roots, d_vmap,
                d_tok, d_prob, d_ssq,
                bsz, block_size, short_vocab, full_vocab, selector_rank, top_k, 0, d_scratch, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

        std::vector<int32_t> got_tok((size_t)n_draft);
        std::vector<float> got_prob((size_t)n_draft), got_ssq((size_t)n_draft);
        CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_prob.data(), d_prob, got_prob.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ssq.data(), d_ssq, got_ssq.size() * sizeof(float), cudaMemcpyDeviceToHost));

        int tok_mism = 0;
        for (int i = 0; i < n_draft; ++i) {
            if (got_tok[(size_t)i] != ref_tok[(size_t)i]) ++tok_mism;
        }
        ErrStats err_p = compute_err_f32(got_prob.data(), ref_prob.data(), (size_t)n_draft);
        ErrStats err_s = compute_err_f32(got_ssq.data(), ref_ssq.data(), (size_t)n_draft);
        std::printf("[select_chain_f16_mapped bench V=%d->%d K=%d] tok_mism=%d prob_max_abs=%.6e ssq_max_abs=%.6e latency=%.1f us\n",
                    short_vocab, full_vocab, top_k, tok_mism, err_p.max_abs, err_s.max_abs, (ms * 1000.0f) / iters);
        if (tok_mism != 0 || err_p.max_abs >= 1e-5f || err_s.max_abs >= 1e-5f) {
            std::fprintf(stderr, "FAIL: select_chain_f16_mapped bench K=%d mismatch\n", top_k);
            std::exit(1);
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_succ));
    CUDA_CHECK(cudaFree(d_roots));
    CUDA_CHECK(cudaFree(d_vmap));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_prob));
    CUDA_CHECK(cudaFree(d_ssq));
    CUDA_CHECK(cudaFree(d_scratch));
}

static void test_draft_lm_head_32k_f16(Xorshift32& rng) {
    const int32_t rows = 7;
    const int32_t k_dim = 512;
    const int32_t draft_vocab_n = 1024;
    const int32_t num_groups = k_dim / 128;

    std::vector<half> h_x((size_t)rows * k_dim);
    std::vector<int8_t> h_w((size_t)draft_vocab_n * k_dim);
    std::vector<half> h_sc((size_t)draft_vocab_n * num_groups);
    for (half& v : h_x) v = __float2half_rn(rng.next_f32(-1.0f, 1.0f));
    for (int8_t& w : h_w) w = (int8_t)((int)(rng.next_u32() % 255u) - 127);
    for (half& s : h_sc) s = __float2half_rn(rng.next_f32(0.01f, 0.05f));

    // CPU reference matching per-128-elem x quantization + DP4A
    std::vector<float> ref_out((size_t)rows * draft_vocab_n, 0.0f);
    std::vector<int8_t> xq((size_t)rows * k_dim);
    std::vector<float> xs((size_t)rows * num_groups);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < num_groups; ++g) {
            float mx = 0.0f;
            for (int j = 0; j < 128; ++j) {
                float v = __half2float(h_x[(size_t)r * k_dim + g * 128 + j]);
                mx = std::max(mx, std::fabs(v));
            }
            float sc = mx / 127.0f;
            float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            xs[(size_t)r * num_groups + g] = sc;
            for (int j = 0; j < 128; ++j) {
                float v = __half2float(h_x[(size_t)r * k_dim + g * 128 + j]);
                int q = (int)std::nearbyintf(v * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                xq[(size_t)r * k_dim + g * 128 + j] = (int8_t)q;
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        for (int d = 0; d < draft_vocab_n; ++d) {
            float acc = 0.0f;
            for (int g = 0; g < num_groups; ++g) {
                int32_t dp = 0;
                for (int j = 0; j < 128; ++j) {
                    dp += (int32_t)h_w[(size_t)d * k_dim + g * 128 + j] *
                          (int32_t)xq[(size_t)r * k_dim + g * 128 + j];
                }
                acc += (float)dp * __half2float(h_sc[(size_t)d * num_groups + g]) * xs[(size_t)r * num_groups + g];
            }
            ref_out[(size_t)r * draft_vocab_n + d] = __half2float(__float2half_rn(acc));
        }
    }

    half *d_x = nullptr, *d_sc = nullptr, *d_out = nullptr;
    int8_t* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, ref_out.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(half), cudaMemcpyHostToDevice));

    es_status_t st = es_dflash2_draft_lm_head_32k_f16(d_x, d_w, d_sc, d_out, rows, k_dim, draft_vocab_n, nullptr);
    if (st != ES_OK) {
        std::fprintf(stderr, "FAIL: es_dflash2_draft_lm_head_32k_f16 rc=%d\n", (int)st);
        std::exit(1);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_h(ref_out.size());
    std::vector<float> got_f(ref_out.size());
    CUDA_CHECK(cudaMemcpy(got_h.data(), d_out, got_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got_h.size(); ++i) got_f[i] = __half2float(got_h[i]);
    ErrStats err = compute_err_f32(got_f.data(), ref_out.data(), ref_out.size());
    std::printf("[draft_lm_head_32k_f16 R=%d K=%d V=%d] max_abs=%.6e rel=%.6e\n",
                rows, k_dim, draft_vocab_n, err.max_abs, err.rel_l2);
    if (err.max_abs > 2e-2f || err.rel_l2 > 1e-3f) {
        std::fprintf(stderr, "FAIL: draft_lm_head_32k_f16 mismatch\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_out));
}

static void test_draft_lm_head_32k_workstation_bench(Xorshift32& rng) {
    const int32_t rows = 7;
    const int32_t k_dim = 2560;
    const int32_t draft_vocab_n = 32768;
    const int32_t num_groups = k_dim / 128;

    std::vector<half> h_x((size_t)rows * k_dim);
    std::vector<int8_t> h_w((size_t)draft_vocab_n * k_dim);
    std::vector<half> h_sc((size_t)draft_vocab_n * num_groups);
    for (half& v : h_x) v = __float2half_rn(rng.next_f32(-0.5f, 0.5f));
    for (int8_t& w : h_w) w = (int8_t)((int)(rng.next_u32() % 255u) - 127);
    for (half& s : h_sc) s = __float2half_rn(rng.next_f32(0.005f, 0.02f));

    half *d_x = nullptr, *d_sc = nullptr, *d_out = nullptr;
    int8_t* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * draft_vocab_n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(half), cudaMemcpyHostToDevice));

    for (int i = 0; i < 5; ++i) {
        ES_CHECK(es_dflash2_draft_lm_head_32k_f16(d_x, d_w, d_sc, d_out, rows, k_dim, draft_vocab_n, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_h((size_t)rows * draft_vocab_n);
    CUDA_CHECK(cudaMemcpy(got_h.data(), d_out, got_h.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Quantize h_x on CPU and verify strided + boundary vocab columns across all 7 rows
    std::vector<int8_t> xq((size_t)rows * k_dim);
    std::vector<float> xs((size_t)rows * num_groups);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < num_groups; ++g) {
            float mx = 0.0f;
            for (int j = 0; j < 128; ++j) {
                mx = std::max(mx, std::fabs(__half2float(h_x[(size_t)r * k_dim + g * 128 + j])));
            }
            xs[(size_t)r * num_groups + g] = mx / 127.0f;
            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            for (int j = 0; j < 128; ++j) {
                int q = (int)std::nearbyintf(__half2float(h_x[(size_t)r * k_dim + g * 128 + j]) * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                xq[(size_t)r * k_dim + g * 128 + j] = (int8_t)q;
            }
        }
    }
    std::vector<int32_t> check_cols;
    for (int32_t d = 0; d < 16; ++d) check_cols.push_back(d);
    for (int32_t d = 128; d < draft_vocab_n - 16; d += 128) check_cols.push_back(d);
    for (int32_t d = draft_vocab_n - 16; d < draft_vocab_n; ++d) check_cols.push_back(d);

    std::vector<float> got_sub, ref_sub;
    got_sub.reserve((size_t)rows * check_cols.size());
    ref_sub.reserve((size_t)rows * check_cols.size());
    for (int r = 0; r < rows; ++r) {
        for (int32_t d : check_cols) {
            float acc = 0.0f;
            for (int g = 0; g < num_groups; ++g) {
                int32_t dp = 0;
                for (int j = 0; j < 128; ++j) {
                    dp += (int32_t)h_w[(size_t)d * k_dim + g * 128 + j] *
                          (int32_t)xq[(size_t)r * k_dim + g * 128 + j];
                }
                acc += (float)dp * __half2float(h_sc[(size_t)d * num_groups + g]) * xs[(size_t)r * num_groups + g];
            }
            got_sub.push_back(__half2float(got_h[(size_t)r * draft_vocab_n + d]));
            ref_sub.push_back(__half2float(__float2half_rn(acc)));
        }
    }
    ErrStats err = compute_err_f32(got_sub.data(), ref_sub.data(), ref_sub.size());

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = 50;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        ES_CHECK(es_dflash2_draft_lm_head_32k_f16(d_x, d_w, d_sc, d_out, rows, k_dim, draft_vocab_n, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    const float us = (ms * 1000.0f) / iters;
    const double bytes = (double)draft_vocab_n * (double)k_dim +
                         (double)draft_vocab_n * (double)num_groups * 2.0 +
                         (double)rows * (double)k_dim * 2.0 +
                         (double)rows * (double)draft_vocab_n * 2.0;
    const double gbps = (bytes / 1e9) / (us / 1e6);
    std::printf("[draft_lm_head_32k_ws R=%d K=%d V=%d] max_abs=%.6e rel=%.6e latency=%.1f us (%.1f GB/s)\n",
                rows, k_dim, draft_vocab_n, err.max_abs, err.rel_l2, us, gbps);
    if (err.max_abs > 1e-2f || err.rel_l2 > 1e-3f) {
        std::fprintf(stderr, "FAIL: draft_lm_head_32k_ws parity mismatch\n");
        std::exit(1);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_out));
}

static void run_gemv_dense_bf16_case(
    Xorshift32& rng, int32_t rows, int32_t k_dim, int32_t n_dim, bool run_bench)
{
    std::vector<__nv_bfloat16> h_x((size_t)rows * k_dim);
    std::vector<__nv_bfloat16> h_w((size_t)n_dim * k_dim);
    fill_rand_bf16(h_x, rng, -0.12f, 0.12f);
    fill_rand_bf16(h_w, rng, -0.12f, 0.12f);

    __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int i = 0; i < 5; ++i) {
        ES_CHECK(es_gemv_dense(d_x, d_w, d_y, rows, k_dim, n_dim, 1, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_y((size_t)rows * n_dim);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // CPU FP32 reference across all rows and strided + boundary output columns
    std::vector<int32_t> check_cols;
    if (n_dim <= 512) {
        for (int32_t c = 0; c < n_dim; ++c) check_cols.push_back(c);
    } else {
        for (int32_t c = 0; c < 32; ++c) check_cols.push_back(c);
        for (int32_t c = 32; c < n_dim - 32; c += 17) check_cols.push_back(c);
        for (int32_t c = n_dim - 32; c < n_dim; ++c) check_cols.push_back(c);
    }

    std::vector<float> got_f, ref_f32, ref_bf16;
    got_f.reserve((size_t)rows * check_cols.size());
    ref_f32.reserve((size_t)rows * check_cols.size());
    ref_bf16.reserve((size_t)rows * check_cols.size());
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c : check_cols) {
            float acc = 0.0f;
            const __nv_bfloat16* xr = h_x.data() + (size_t)r * k_dim;
            const __nv_bfloat16* wr = h_w.data() + (size_t)c * k_dim;
            for (int32_t k = 0; k < k_dim; ++k) {
                acc += bf16_to_f32(xr[k]) * bf16_to_f32(wr[k]);
            }
            got_f.push_back(bf16_to_f32(h_y[(size_t)r * n_dim + c]));
            ref_f32.push_back(acc);
            ref_bf16.push_back(bf16_to_f32(f32_to_bf16(acc)));
        }
    }
    ErrStats err_bf16 = compute_err_f32(got_f.data(), ref_bf16.data(), ref_bf16.size());
    ErrStats err_f32 = compute_err_f32(got_f.data(), ref_f32.data(), ref_f32.size());

    float us = 0.0f;
    double gbps = 0.0;
    if (run_bench) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        const int iters = 50;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ES_CHECK(es_gemv_dense(d_x, d_w, d_y, rows, k_dim, n_dim, 1, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        us = (ms * 1000.0f) / iters;
        const double bytes = ((double)n_dim * (double)k_dim +
                              (double)rows * (double)k_dim +
                              (double)rows * (double)n_dim) * 2.0;
        gbps = (bytes / 1e9) / (us / 1e6);
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    if (run_bench) {
        std::printf("[gemv_dense_bf16_mr R=%d K=%d N=%d] max_abs=%.6e rel_bf16=%.6e rel_f32=%.6e latency=%.1f us (%.1f GB/s)\n",
                    rows, k_dim, n_dim, err_f32.max_abs, err_bf16.rel_l2, err_f32.rel_l2, us, gbps);
    } else {
        std::printf("[gemv_dense_bf16_mr R=%d K=%d N=%d] max_abs=%.6e rel_bf16=%.6e rel_f32=%.6e\n",
                    rows, k_dim, n_dim, err_f32.max_abs, err_bf16.rel_l2, err_f32.rel_l2);
    }
    if (err_f32.max_abs >= 2e-2f || err_bf16.rel_l2 >= 1e-3f) {
        std::fprintf(stderr, "FAIL: gemv_dense_bf16_mr R=%d K=%d N=%d exceeded tolerance\n",
                     rows, k_dim, n_dim);
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_y));
}

static void test_gemv_dense_bf16_mr_workstation(Xorshift32& rng) {
    run_gemv_dense_bf16_case(rng, 8, 2560, 2560, true);
    run_gemv_dense_bf16_case(rng, 8, 2560, 6912, true);
    run_gemv_dense_bf16_case(rng, 13, 2560, 512, false);
    run_gemv_dense_bf16_case(rng, 5, 80, 64, false);
}

static void run_gemv_dense_bf16_qkv_case(
    Xorshift32& rng, int32_t rows, int32_t k_dim, int32_t q_dim, int32_t kv_dim, bool run_bench)
{
    std::vector<__nv_bfloat16> h_x((size_t)rows * k_dim);
    std::vector<__nv_bfloat16> h_wq((size_t)q_dim * k_dim);
    std::vector<__nv_bfloat16> h_wk((size_t)kv_dim * k_dim);
    std::vector<__nv_bfloat16> h_wv((size_t)kv_dim * k_dim);
    fill_rand_bf16(h_x, rng, -0.12f, 0.12f);
    fill_rand_bf16(h_wq, rng, -0.12f, 0.12f);
    fill_rand_bf16(h_wk, rng, -0.12f, 0.12f);
    fill_rand_bf16(h_wv, rng, -0.12f, 0.12f);

    __nv_bfloat16 *d_x = nullptr, *d_wq = nullptr, *d_wk = nullptr, *d_wv = nullptr;
    __nv_bfloat16 *d_oq = nullptr, *d_ok = nullptr, *d_ov = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wq, h_wq.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wk, h_wk.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wv, h_wv.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_oq, (size_t)rows * q_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ok, (size_t)rows * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ov, (size_t)rows * kv_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wq, h_wq.data(), h_wq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wk, h_wk.data(), h_wk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wv, h_wv.data(), h_wv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int i = 0; i < 5; ++i) {
        ES_CHECK(es_gemv_dense_bf16_qkv(d_x, d_wq, d_wk, d_wv, d_oq, d_ok, d_ov, rows, k_dim, q_dim, kv_dim, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_oq((size_t)rows * q_dim);
    std::vector<__nv_bfloat16> h_ok((size_t)rows * kv_dim);
    std::vector<__nv_bfloat16> h_ov((size_t)rows * kv_dim);
    CUDA_CHECK(cudaMemcpy(h_oq.data(), d_oq, h_oq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, h_ok.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ov.data(), d_ov, h_ov.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    auto check_proj = [&](const std::vector<__nv_bfloat16>& h_w,
                          const std::vector<__nv_bfloat16>& h_y,
                          int32_t n_dim, const char* tag) {
        std::vector<int32_t> check_cols;
        if (n_dim <= 512) {
            for (int32_t c = 0; c < n_dim; ++c) check_cols.push_back(c);
        } else {
            for (int32_t c = 0; c < 32; ++c) check_cols.push_back(c);
            for (int32_t c = 32; c < n_dim - 32; c += 17) check_cols.push_back(c);
            for (int32_t c = n_dim - 32; c < n_dim; ++c) check_cols.push_back(c);
        }
        std::vector<float> got_f, ref_f32, ref_bf16;
        got_f.reserve((size_t)rows * check_cols.size());
        ref_f32.reserve((size_t)rows * check_cols.size());
        ref_bf16.reserve((size_t)rows * check_cols.size());
        for (int32_t r = 0; r < rows; ++r) {
            const __nv_bfloat16* xr = h_x.data() + (size_t)r * k_dim;
            for (int32_t c : check_cols) {
                float acc = 0.0f;
                const __nv_bfloat16* wr = h_w.data() + (size_t)c * k_dim;
                for (int32_t k = 0; k < k_dim; ++k) {
                    acc += bf16_to_f32(xr[k]) * bf16_to_f32(wr[k]);
                }
                got_f.push_back(bf16_to_f32(h_y[(size_t)r * n_dim + c]));
                ref_f32.push_back(acc);
                ref_bf16.push_back(bf16_to_f32(f32_to_bf16(acc)));
            }
        }
        ErrStats err_bf16 = compute_err_f32(got_f.data(), ref_bf16.data(), ref_bf16.size());
        ErrStats err_f32 = compute_err_f32(got_f.data(), ref_f32.data(), ref_f32.size());
        if (err_f32.max_abs >= 2e-2f || err_bf16.rel_l2 >= 1e-3f) {
            std::fprintf(stderr, "FAIL: gemv_dense_bf16_qkv[%s] R=%d K=%d Q=%d KV=%d max_abs=%.6e rel_bf16=%.6e\n",
                         tag, rows, k_dim, q_dim, kv_dim, err_f32.max_abs, err_bf16.rel_l2);
            std::exit(1);
        }
        return err_f32;
    };

    ErrStats eq = check_proj(h_wq, h_oq, q_dim, "Q");
    ErrStats ek = check_proj(h_wk, h_ok, kv_dim, "K");
    ErrStats ev = check_proj(h_wv, h_ov, kv_dim, "V");

    if (run_bench) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        const int iters = 50;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ES_CHECK(es_gemv_dense_bf16_qkv(d_x, d_wq, d_wk, d_wv, d_oq, d_ok, d_ov, rows, k_dim, q_dim, kv_dim, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const float us = (ms * 1000.0f) / iters;
        const int32_t total_n = q_dim + 2 * kv_dim;
        const double bytes = ((double)total_n * (double)k_dim +
                              (double)rows * (double)k_dim +
                              (double)rows * (double)total_n) * 2.0;
        const double gbps = (bytes / 1e9) / (us / 1e6);
        std::printf("[gemv_dense_bf16_qkv R=%d K=%d Q=%d KV=%d] max_abs=(%.3e,%.3e,%.3e) latency=%.1f us (%.1f GB/s)\n",
                    rows, k_dim, q_dim, kv_dim, eq.max_abs, ek.max_abs, ev.max_abs, us, gbps);
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    } else {
        std::printf("[gemv_dense_bf16_qkv R=%d K=%d Q=%d KV=%d] max_abs=(%.3e,%.3e,%.3e) PASS\n",
                    rows, k_dim, q_dim, kv_dim, eq.max_abs, ek.max_abs, ev.max_abs);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_wq));
    CUDA_CHECK(cudaFree(d_wk));
    CUDA_CHECK(cudaFree(d_wv));
    CUDA_CHECK(cudaFree(d_oq));
    CUDA_CHECK(cudaFree(d_ok));
    CUDA_CHECK(cudaFree(d_ov));
}

static void run_gemv_dense_bf16_gate_up_swiglu_case(
    Xorshift32& rng, int32_t rows, int32_t k_dim, int32_t inter_dim, bool run_bench)
{
    std::vector<__nv_bfloat16> h_x((size_t)rows * k_dim);
    std::vector<__nv_bfloat16> h_wg((size_t)inter_dim * k_dim);
    std::vector<__nv_bfloat16> h_wu((size_t)inter_dim * k_dim);
    fill_rand_bf16(h_x, rng, -0.12f, 0.12f);
    fill_rand_bf16(h_wg, rng, -0.12f, 0.12f);
    fill_rand_bf16(h_wu, rng, -0.12f, 0.12f);

    __nv_bfloat16 *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * inter_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int i = 0; i < 5; ++i) {
        ES_CHECK(es_gemv_dense_bf16_gate_up_swiglu(d_x, d_wg, d_wu, d_out, rows, k_dim, inter_dim, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out((size_t)rows * inter_dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<int32_t> check_cols;
    if (inter_dim <= 512) {
        for (int32_t c = 0; c < inter_dim; ++c) check_cols.push_back(c);
    } else {
        for (int32_t c = 0; c < 32; ++c) check_cols.push_back(c);
        for (int32_t c = 32; c < inter_dim - 32; c += 23) check_cols.push_back(c);
        for (int32_t c = inter_dim - 32; c < inter_dim; ++c) check_cols.push_back(c);
    }
    std::vector<float> got_f, ref_f32, ref_bf16;
    got_f.reserve((size_t)rows * check_cols.size());
    ref_f32.reserve((size_t)rows * check_cols.size());
    ref_bf16.reserve((size_t)rows * check_cols.size());
    for (int32_t r = 0; r < rows; ++r) {
        const __nv_bfloat16* xr = h_x.data() + (size_t)r * k_dim;
        for (int32_t c : check_cols) {
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            const __nv_bfloat16* wgr = h_wg.data() + (size_t)c * k_dim;
            const __nv_bfloat16* wur = h_wu.data() + (size_t)c * k_dim;
            for (int32_t k = 0; k < k_dim; ++k) {
                const float xv = bf16_to_f32(xr[k]);
                acc_g += xv * bf16_to_f32(wgr[k]);
                acc_u += xv * bf16_to_f32(wur[k]);
            }
            const float y = (acc_g / (1.0f + std::exp(-acc_g))) * acc_u;
            got_f.push_back(bf16_to_f32(h_out[(size_t)r * inter_dim + c]));
            ref_f32.push_back(y);
            ref_bf16.push_back(bf16_to_f32(f32_to_bf16(y)));
        }
    }
    ErrStats err_bf16 = compute_err_f32(got_f.data(), ref_bf16.data(), ref_bf16.size());
    ErrStats err_f32 = compute_err_f32(got_f.data(), ref_f32.data(), ref_f32.size());

    if (run_bench) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        const int iters = 50;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ES_CHECK(es_gemv_dense_bf16_gate_up_swiglu(d_x, d_wg, d_wu, d_out, rows, k_dim, inter_dim, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const float us = (ms * 1000.0f) / iters;
        const double bytes = (2.0 * (double)inter_dim * (double)k_dim +
                              (double)rows * (double)k_dim +
                              (double)rows * (double)inter_dim) * 2.0;
        const double gbps = (bytes / 1e9) / (us / 1e6);
        std::printf("[gemv_dense_bf16_gate_up_swiglu R=%d K=%d I=%d] max_abs=%.6e rel_bf16=%.6e latency=%.1f us (%.1f GB/s)\n",
                    rows, k_dim, inter_dim, err_f32.max_abs, err_bf16.rel_l2, us, gbps);
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    } else {
        std::printf("[gemv_dense_bf16_gate_up_swiglu R=%d K=%d I=%d] max_abs=%.6e rel_bf16=%.6e PASS\n",
                    rows, k_dim, inter_dim, err_f32.max_abs, err_bf16.rel_l2);
    }

    if (err_f32.max_abs >= 2e-2f || err_bf16.rel_l2 >= 2e-3f) {
        std::fprintf(stderr, "FAIL: gemv_dense_bf16_gate_up_swiglu R=%d K=%d I=%d exceeded tolerance\n",
                     rows, k_dim, inter_dim);
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_wg));
    CUDA_CHECK(cudaFree(d_wu));
    CUDA_CHECK(cudaFree(d_out));
}

static void test_gemv_dense_bf16_fused_workstation(Xorshift32& rng) {
    run_gemv_dense_bf16_qkv_case(rng, 8, 2560, 2560, 512, true);
    run_gemv_dense_bf16_qkv_case(rng, 1, 2560, 2560, 512, false);
    run_gemv_dense_bf16_qkv_case(rng, 13, 2560, 2560, 512, false);
    run_gemv_dense_bf16_gate_up_swiglu_case(rng, 8, 2560, 6912, true);
    run_gemv_dense_bf16_gate_up_swiglu_case(rng, 1, 2560, 6912, false);
    run_gemv_dense_bf16_gate_up_swiglu_case(rng, 13, 2560, 6912, false);
}

void test_bidir_sliding_attn_long_ctx_and_prefix_poison(Xorshift32& rng) {
    // 1) Prefix-hit partial ring with all 2008 non-active slots poisoned with NaN
    const int bsz = 1, block_size = 8, num_q_heads = 20, num_kv_heads = 4, head_dim = 128, ring_cap = 2048;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const float rope_theta = 10000.0f, rms_eps = 1e-6f;
    const double scale = 1.0 / std::sqrt((double)head_dim);

    std::vector<__nv_bfloat16> h_q((size_t)block_size * num_q_heads * head_dim);
    std::vector<__nv_bfloat16> h_kb((size_t)block_size * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_vb((size_t)block_size * num_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_kr((size_t)ring_cap * num_kv_heads * head_dim, __float2bfloat16(NAN));
    std::vector<__nv_bfloat16> h_vr((size_t)ring_cap * num_kv_heads * head_dim, __float2bfloat16(NAN));
    std::vector<__nv_bfloat16> h_qw(head_dim), h_kw(head_dim);
    fill_rand_bf16(h_q, rng, -0.6f, 0.6f);
    fill_rand_bf16(h_kb, rng, -0.6f, 0.6f);
    fill_rand_bf16(h_vb, rng, -0.6f, 0.6f);
    fill_rand_bf16(h_qw, rng, 0.7f, 1.3f);
    fill_rand_bf16(h_kw, rng, 0.7f, 1.3f);

    const int pos0 = 5040, eff_ctx_p = 40;
    for (int idx = 0; idx < eff_ctx_p; ++idx) {
        int p = (int)(((int64_t)pos0 - eff_ctx_p + idx) % ring_cap);
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            for (int d = 0; d < head_dim; ++d) {
                size_t off = ((size_t)p * num_kv_heads + kvh) * head_dim + d;
                h_kr[off] = __float2bfloat16(rng.next_f32(-0.5f, 0.5f));
                h_vr[off] = __float2bfloat16(rng.next_f32(-0.5f, 0.5f));
            }
        }
    }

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
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctx, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bpos, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    int32_t h_s = 0, h_c = eff_ctx_p, h_p = pos0;
    CUDA_CHECK(cudaMemcpy(d_slots, &h_s, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx, &h_c, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bpos, &h_p, sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
        d_q, d_kb, d_vb, d_kr, d_vr, d_qw, d_kw, d_slots, d_ctx, d_bpos, d_out,
        bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    float max_abs_p = 0.0f;
    int nonfinite = 0;
    for (int qt = 0; qt < block_size; ++qt) {
        for (int qh = 0; qh < num_q_heads; ++qh) {
            int kvh = qh / gqa_ratio;
            std::vector<float> qv(head_dim);
            size_t q_off = ((size_t)qt * num_q_heads + qh) * head_dim;
            for (int d = 0; d < head_dim; ++d) qv[d] = __bfloat162float(h_q[q_off + d]);
            cpu_rmsnorm_rope(qv, h_qw.data(), head_dim, pos0 + qt, rope_theta, rms_eps);
            std::vector<double> scores(eff_ctx_p + block_size);
            double smax = -1e30;
            for (int idx = 0; idx < eff_ctx_p; ++idx) {
                int p = (int)(((int64_t)pos0 - eff_ctx_p + idx) % ring_cap);
                size_t kv_off = ((size_t)p * num_kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += (double)qv[d] * (double)__bfloat162float(h_kr[kv_off + d]);
                scores[idx] = dot * scale;
                smax = std::max(smax, scores[idx]);
            }
            for (int kt = 0; kt < block_size; ++kt) {
                std::vector<float> kv(head_dim);
                size_t kv_off = ((size_t)kt * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) kv[d] = __bfloat162float(h_kb[kv_off + d]);
                cpu_rmsnorm_rope(kv, h_kw.data(), head_dim, pos0 + kt, rope_theta, rms_eps);
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += (double)qv[d] * (double)kv[d];
                scores[eff_ctx_p + kt] = dot * scale;
                smax = std::max(smax, scores[eff_ctx_p + kt]);
            }
            double denom = 0.0;
            std::vector<double> acc(head_dim, 0.0);
            for (int idx = 0; idx < eff_ctx_p; ++idx) {
                double w = std::exp(scores[idx] - smax);
                denom += w;
                int p = (int)(((int64_t)pos0 - eff_ctx_p + idx) % ring_cap);
                size_t kv_off = ((size_t)p * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) acc[d] += w * (double)__bfloat162float(h_vr[kv_off + d]);
            }
            for (int kt = 0; kt < block_size; ++kt) {
                double w = std::exp(scores[eff_ctx_p + kt] - smax);
                denom += w;
                size_t kv_off = ((size_t)kt * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) acc[d] += w * (double)__bfloat162float(h_vb[kv_off + d]);
            }
            for (int d = 0; d < head_dim; ++d) {
                float gv = __bfloat162float(h_out[q_off + d]);
                if (!std::isfinite(gv)) ++nonfinite;
                max_abs_p = std::max(max_abs_p, std::fabs(gv - (float)(acc[d] / denom)));
            }
        }
    }
    std::printf("[bidir_sliding_attn_prefix_nan_poison] pos0=%d eff_ctx=%d nonfinite=%d max_abs=%.6f\n",
                pos0, eff_ctx_p, nonfinite, max_abs_p);
    if (nonfinite != 0 || max_abs_p > 2e-2f) {
        std::fprintf(stderr, "FAIL: prefix NaN-poison safety failed\n");
        std::exit(1);
    }

    // 2) Full long-context eff_ctx=2048 latency benchmark (Workstation shape: 20Q/4KV/HD=128/BS=8)
    fill_rand_bf16(h_kr, rng, -0.5f, 0.5f);
    fill_rand_bf16(h_vr, rng, -0.5f, 0.5f);
    CUDA_CHECK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    h_c = ring_cap;
    h_p = 3000;
    CUDA_CHECK(cudaMemcpy(d_ctx, &h_c, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bpos, &h_p, sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int i = 0; i < 5; ++i) {
        CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
            d_q, d_kb, d_vb, d_kr, d_vr, d_qw, d_kw, d_slots, d_ctx, d_bpos, d_out,
            bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    const int iters = 50;
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
            d_q, d_kb, d_vb, d_kr, d_vr, d_qw, d_kw, d_slots, d_ctx, d_bpos, d_out,
            bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    std::printf("[bidir_sliding_attn_ctx2048_bench] 20Q/4KV/HD=128/BS=8 ctx=2048 latency=%.1f us/layer (5 layers=%.1f us)\n",
                (ms * 1000.0f) / iters, (ms * 5000.0f) / iters);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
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
    test_bidir_sliding_attn_long_ctx_and_prefix_poison(rng);
    test_select_chain(rng);
    test_select_chain_f16_mapped(rng);
    test_select_chain_f16_mapped_bench(rng);
    test_draft_lm_head_32k_f16(rng);
    test_draft_lm_head_32k_workstation_bench(rng);
    test_gemv_dense_bf16_mr_workstation(rng);
    test_gemv_dense_bf16_fused_workstation(rng);
    test_select_tree(rng);
    test_select_tree_f16_mapped(rng);

    std::printf("ALL DFLASH2 KERNEL TESTS PASSED%s\n", bench ? " (bench mode)" : "");
    return 0;
}
