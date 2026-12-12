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

inline int cpu_bucket_nodes(int n) {
    if (n >= 15) return 15;
    if (n >= 11) return 11;
    if (n >= 7)  return 7;
    if (n >= 5)  return 5;
    if (n >= 3)  return 3;
    return n > 0 ? n : 1;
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
// Test 6: es_dflash2_select_tree_bf16 (best-first B=4, bucketed {3,5,7,11,15})
// ============================================================================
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

    fill_rand_f32(h_logits, rng, -5.0f, 5.0f);
    fill_rand_bf16(h_proj, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_pred, rng, -0.25f, 0.25f);
    fill_rand_bf16(h_succ, rng, -0.25f, 0.25f);

    for (int p = 1; p < block_size; ++p) {
        size_t base = (size_t)p * vocab_size;
        for (int k = 0; k < top_k; ++k) {
            int tok = (p * 113 + k * 29 + 7) % vocab_size;
            h_logits[base + (size_t)tok] = 8.0f - 0.2f * (float)k;
        }
    }

    float *d_logits = nullptr, *d_scores = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_tok = nullptr, *d_par = nullptr;
    int *d_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tok, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_par, 15 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, 15 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Precompute CPU Top-K + tail_lse per position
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

        // CPU best-first reference
        struct FrNode { int32_t tok; int32_t par; int32_t dep; float scr; };
        std::vector<FrNode> tree;
        std::vector<FrNode> frontier;
        const int target_nodes = cpu_bucket_nodes(max_nodes);
        tree.push_back({root_token, -1, 0, 1.0f});

        auto expand_node = [&](int u) {
            int next_pos = tree[(size_t)u].dep + 1;
            int32_t prev = tree[(size_t)u].tok;
            const __nv_bfloat16* h_row = h_proj.data() + (size_t)next_pos * selector_rank;
            const __nv_bfloat16* p_row = h_pred.data() + (size_t)prev * selector_rank;
            std::vector<float> adj((size_t)top_k);
            float m_adj = pos_tail_lse[(size_t)next_pos];
            for (int i = 0; i < top_k; ++i) {
                const __nv_bfloat16* s_row = h_succ.data() + (size_t)pos_idx[(size_t)next_pos][(size_t)i] * selector_rank;
                float delta = 0.0f;
                for (int r = 0; r < selector_rank; ++r) {
                    delta += bf16_to_f32(h_row[r]) * bf16_to_f32(p_row[r]) * bf16_to_f32(s_row[r]);
                }
                adj[(size_t)i] = pos_val[(size_t)next_pos][(size_t)i] + delta;
                if (adj[(size_t)i] > m_adj) m_adj = adj[(size_t)i];
            }
            double z = std::isfinite(pos_tail_lse[(size_t)next_pos])
                           ? std::exp((double)pos_tail_lse[(size_t)next_pos] - (double)m_adj)
                           : 0.0;
            for (int i = 0; i < top_k; ++i) z += std::exp((double)adj[(size_t)i] - (double)m_adj);
            std::vector<float> probs((size_t)top_k);
            for (int i = 0; i < top_k; ++i) {
                probs[(size_t)i] = (float)(std::exp((double)adj[(size_t)i] - (double)m_adj) / z);
            }
            std::vector<uint8_t> used((size_t)top_k, 0u);
            for (int bi = 0; bi < branch_factor && bi < top_k; ++bi) {
                int best_i = -1;
                for (int i = 0; i < top_k; ++i) {
                    if (used[(size_t)i]) continue;
                    if (best_i < 0 || cpu_is_better(probs[(size_t)i], pos_idx[(size_t)next_pos][(size_t)i],
                                                    probs[(size_t)best_i], pos_idx[(size_t)next_pos][(size_t)best_i])) {
                        best_i = i;
                    }
                }
                if (best_i < 0) break;
                used[(size_t)best_i] = 1u;
                frontier.push_back({pos_idx[(size_t)next_pos][(size_t)best_i], u, next_pos,
                                    tree[(size_t)u].scr * probs[(size_t)best_i]});
            }
        };

        if (block_size > 1 && target_nodes > 1) {
            expand_node(0);
        }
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
            FrNode picked = frontier[(size_t)best_f];
            frontier[(size_t)best_f] = frontier.back();
            frontier.pop_back();
            int new_id = (int)tree.size();
            tree.push_back(picked);
            if ((int)tree.size() < target_nodes && picked.dep + 1 < block_size) {
                expand_node(new_id);
            }
        }

        const int ref_cnt = cpu_bucket_nodes((int)tree.size());
        int mism = (got_cnt != ref_cnt) ? 1 : 0;
        float max_scr_err = 0.0f;
        for (int i = 0; i < std::min(got_cnt, ref_cnt); ++i) {
            if (got_tok[(size_t)i] != tree[(size_t)i].tok || got_par[(size_t)i] != tree[(size_t)i].par) {
                ++mism;
            }
            float d = std::fabs(got_scr[(size_t)i] - tree[(size_t)i].scr);
            if (d > max_scr_err) max_scr_err = d;
        }
        std::printf("[select_tree max=%d] count=%d (ref=%d) mism=%d scr_max_abs=%.6e\n",
                    max_nodes, got_cnt, ref_cnt, mism, max_scr_err);
        if (mism != 0 || max_scr_err > 1e-4f) {
            std::fprintf(stderr, "FAIL: select_tree mismatch for max_nodes=%d\n", max_nodes);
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
    test_select_chain(rng);
    test_select_tree(rng);

    std::printf("ALL DFLASH2 KERNEL TESTS PASSED%s\n", bench ? " (bench mode)" : "");
    return 0;
}
