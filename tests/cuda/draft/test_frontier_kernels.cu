// Scope: Speculative bucketing, cluster attention/GR norm, MoE fusion, and FP8 GEMM tests.
// Targets: es_green_ctx_*_pair, es_attn_cluster_decode_f16, es_gr_cluster_norm_down_f16,
//   es_moe_{expdec_smem,reduce_gated_shared,share_redirect_ids}, es_gemm_fp8_rowscaled_f16,
//   es_spec_select_bucket_dev, es_gdn_fold_bg_copy.
// Invariants: max_abs/rel_l2 vs CPU ref, determinism toggle checks, and boundary/sabotage cases.
#include "test_common.cuh"
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

extern "C" {
int es_green_ctx_create_pair(
    int decode_sms, int prefill_sms,
    void** out_decode_stream, void** out_prefill_stream, int* out_active);
int es_green_ctx_destroy_pair(void* decode_stream, void* prefill_stream);

int es_attn_cluster_decode_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    const void* gate_f16, int seq_len, int num_q_heads, int num_kv_heads,
    int head_dim, float scale, void* stream);

int es_gr_cluster_norm_down_f16(
    void* out_f16, const void* streams_f16, const void* norm_w_f16,
    const void* down_w_f16, int rows, int n_streams, int dim, float eps, void* stream);

int es_moe_expdec_smem_f16(
    void* out_f16, const void* x_f16, const void* w_f16,
    int rows, int in_dim, int out_dim, void* stream);

int es_moe_share_redirect_ids(
    int* expert_ids, float* expert_weights,
    int batch_size, int top_k, int num_experts, float min_ratio, void* stream);

int es_gemm_fp8_rowscaled_f16(
    void* out_f16, const void* x_f16, const void* w_fp8_e4m3,
    const float* row_scales, int rows, int in_dim, int out_dim, void* stream);

int es_spec_select_bucket_dev(
    int* out_bucket, const float* draft_conf, int max_draft, float thresh, void* stream);

int es_gdn_fold_bg_copy(
    void* dst_state, const void* src_state, unsigned long long bytes,
    int max_ctas, void* aux_stream);

int es_set_deterministic_mode(int enabled);
int es_get_deterministic_mode(void);
}

namespace {

static double host_decode_fp8_e4m3fn(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7);
    uint32_t exp = (uint32_t)((b >> 3) & 0x0Fu);
    uint32_t mant = (uint32_t)(b & 0x07u);
    if (exp == 0u) {
        double v = (double)mant / 512.0;
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0;
    }
    double v = (1.0 + (double)mant / 8.0) * std::ldexp(1.0, (int)exp - 7);
    return sign ? -v : v;
}

void test_green_ctx(int& fail_count) {
    void* s_dec = nullptr;
    void* s_pre = nullptr;
    int active = -1;
    int rc = es_green_ctx_create_pair(0, 0, &s_dec, &s_pre, &active);
    if (rc != ES_OK || !s_dec || !s_pre || (active != 0 && active != 1)) {
        std::printf("[FAIL] es_green_ctx_create_pair rc=%d active=%d dec=%p pre=%p\n",
                    rc, active, s_dec, s_pre);
        ++fail_count;
        return;
    }

    // Exercise both streams with async device ops and synchronize.
    uint8_t* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, 4096));
    CUDA_CHECK(cudaMemsetAsync(d_buf, 0x5A, 2048, reinterpret_cast<cudaStream_t>(s_dec)));
    CUDA_CHECK(cudaMemsetAsync(d_buf + 2048, 0xA5, 2048, reinterpret_cast<cudaStream_t>(s_pre)));
    CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s_dec)));
    CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s_pre)));

    std::vector<uint8_t> h_buf(4096, 0);
    CUDA_CHECK(cudaMemcpy(h_buf.data(), d_buf, 4096, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < 2048; ++i) {
        if (h_buf[i] != 0x5A || h_buf[2048 + i] != 0xA5) {
            ok = false;
            break;
        }
    }
    CUDA_CHECK(cudaFree(d_buf));

    int drc = es_green_ctx_destroy_pair(s_dec, s_pre);
    if (!ok || drc != ES_OK) {
        std::printf("[FAIL] green_ctx_pair exec/destroy ok=%d drc=%d\n", (int)ok, drc);
        ++fail_count;
    } else {
        std::printf("[PASS] es_green_ctx_create_pair/destroy active=%d\n", active);
    }
}

void test_attn_cluster_decode(int seq_len, int num_q_heads, int num_kv_heads,
                              int head_dim, bool use_gate, const char* name, int& fail_count) {
    Xorshift32 rng(0x2001u + (uint32_t)seq_len + (use_gate ? 17u : 0u));
    std::vector<half> h_q((size_t)num_q_heads * (size_t)head_dim);
    std::vector<half> h_k((size_t)seq_len * (size_t)num_kv_heads * (size_t)head_dim);
    std::vector<half> h_v((size_t)seq_len * (size_t)num_kv_heads * (size_t)head_dim);
    std::vector<half> h_gate((size_t)num_q_heads * (size_t)head_dim);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v, rng, -0.5f, 0.5f);
    fill_rand_f16(h_gate, rng, -1.5f, 1.5f);

    float scale = 1.0f / std::sqrt((float)head_dim);

    // FP64 reference
    std::vector<float> ref((size_t)num_q_heads * (size_t)head_dim, 0.0f);
    int group = num_q_heads / num_kv_heads;
    for (int qh = 0; qh < num_q_heads; ++qh) {
        int kvh = qh / group;
        std::vector<double> scores((size_t)seq_len, 0.0);
        double max_s = -1e300;
        for (int t = 0; t < seq_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double qv = (double)f16_to_f32(h_q[(size_t)qh * (size_t)head_dim + (size_t)d]);
                double kv = (double)f16_to_f32(
                    h_k[((size_t)t * (size_t)num_kv_heads + (size_t)kvh) * (size_t)head_dim + (size_t)d]);
                dot += qv * kv;
            }
            scores[(size_t)t] = dot * (double)scale;
            if (scores[(size_t)t] > max_s) max_s = scores[(size_t)t];
        }
        double denom = 0.0;
        std::vector<double> probs((size_t)seq_len, 0.0);
        for (int t = 0; t < seq_len; ++t) {
            probs[(size_t)t] = std::exp(scores[(size_t)t] - max_s);
            denom += probs[(size_t)t];
        }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < seq_len; ++t) {
                double vv = (double)f16_to_f32(
                    h_v[((size_t)t * (size_t)num_kv_heads + (size_t)kvh) * (size_t)head_dim + (size_t)d]);
                acc += (probs[(size_t)t] / denom) * vv;
            }
            if (use_gate) {
                double gv = (double)f16_to_f32(h_gate[(size_t)qh * (size_t)head_dim + (size_t)d]);
                acc *= 1.0 / (1.0 + std::exp(-gv));
            }
            ref[(size_t)qh * (size_t)head_dim + (size_t)d] = (float)acc;
        }
    }

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    if (use_gate) {
        CUDA_CHECK(cudaMalloc(&d_g, h_gate.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_g, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    }

    int rc = es_attn_cluster_decode_f16(
        d_out, d_q, d_k, d_v, d_g, seq_len, num_q_heads, num_kv_heads, head_dim, scale, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(ref.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_out.data(), ref.data(), ref.size());

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));
    if (d_g) CUDA_CHECK(cudaFree(d_g));

    if (rc != ES_OK || err.max_abs > 5e-3f || err.rel_l2 > 5e-3f) {
        std::printf("[FAIL] %s rc=%d max_abs=%.6f rel_l2=%.6f\n", name, rc, err.max_abs, err.rel_l2);
        ++fail_count;
    } else {
        std::printf("[PASS] %s max_abs=%.6f rel_l2=%.6f\n", name, err.max_abs, err.rel_l2);
    }
}

void test_gr_cluster_norm_down(int rows, int n_streams, int dim, const char* name, int& fail_count) {
    Xorshift32 rng(0x3001u + (uint32_t)(rows * 13 + n_streams * 7));
    std::vector<half> h_s((size_t)rows * (size_t)n_streams * (size_t)dim);
    std::vector<half> h_nw((size_t)n_streams * (size_t)dim);
    std::vector<half> h_dw((size_t)n_streams);
    fill_rand_f16(h_s, rng, -0.8f, 0.8f);
    fill_rand_f16(h_nw, rng, 0.5f, 1.5f);
    fill_rand_f16(h_dw, rng, -0.6f, 0.6f);
    const float eps = 1e-6f;

    std::vector<float> ref((size_t)rows * (size_t)dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        std::vector<double> acc((size_t)dim, 0.0);
        for (int s = 0; s < n_streams; ++s) {
            double sq = 0.0;
            for (int d = 0; d < dim; ++d) {
                double v = (double)f16_to_f32(
                    h_s[((size_t)r * (size_t)n_streams + (size_t)s) * (size_t)dim + (size_t)d]);
                sq += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(sq / (double)dim + (double)eps);
            double dw = (double)f16_to_f32(h_dw[(size_t)s]);
            for (int d = 0; d < dim; ++d) {
                double v = (double)f16_to_f32(
                    h_s[((size_t)r * (size_t)n_streams + (size_t)s) * (size_t)dim + (size_t)d]);
                double nw = (double)f16_to_f32(h_nw[(size_t)s * (size_t)dim + (size_t)d]);
                acc[(size_t)d] += v * inv_rms * nw * dw;
            }
        }
        for (int d = 0; d < dim; ++d) {
            ref[(size_t)r * (size_t)dim + (size_t)d] = (float)acc[(size_t)d];
        }
    }

    half *d_s = nullptr, *d_nw = nullptr, *d_dw = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dw, h_dw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dw, h_dw.data(), h_dw.size() * sizeof(half), cudaMemcpyHostToDevice));

    int rc = es_gr_cluster_norm_down_f16(d_out, d_s, d_nw, d_dw, rows, n_streams, dim, eps, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(ref.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_out.data(), ref.data(), ref.size());

    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_dw));
    CUDA_CHECK(cudaFree(d_out));

    if (rc != ES_OK || err.max_abs > 1e-2f || err.rel_l2 > 5e-3f) {
        std::printf("[FAIL] %s rc=%d max_abs=%.6f rel_l2=%.6f\n", name, rc, err.max_abs, err.rel_l2);
        ++fail_count;
    } else {
        std::printf("[PASS] %s max_abs=%.6f rel_l2=%.6f\n", name, err.max_abs, err.rel_l2);
    }
}

void test_moe_expdec_smem(int rows, int in_dim, int out_dim, const char* name, int& fail_count) {
    Xorshift32 rng(0x4001u + (uint32_t)(rows * 19 + in_dim));
    std::vector<half> h_x((size_t)rows * (size_t)in_dim);
    std::vector<half> h_w((size_t)out_dim * (size_t)in_dim);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);
    fill_rand_f16(h_w, rng, -0.4f, 0.4f);

    std::vector<float> ref((size_t)rows * (size_t)out_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int k = 0; k < in_dim; ++k) {
                acc += (double)f16_to_f32(h_x[(size_t)r * (size_t)in_dim + (size_t)k]) *
                       (double)f16_to_f32(h_w[(size_t)o * (size_t)in_dim + (size_t)k]);
            }
            ref[(size_t)r * (size_t)out_dim + (size_t)o] = (float)acc;
        }
    }

    half *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    int rc = es_moe_expdec_smem_f16(d_out, d_x, d_w, rows, in_dim, out_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(ref.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_out.data(), ref.data(), ref.size());

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_out));

    if (rc != ES_OK || err.max_abs > 1e-2f || err.rel_l2 > 5e-3f) {
        std::printf("[FAIL] %s rc=%d max_abs=%.6f rel_l2=%.6f\n", name, rc, err.max_abs, err.rel_l2);
        ++fail_count;
    } else {
        std::printf("[PASS] %s max_abs=%.6f rel_l2=%.6f\n", name, err.max_abs, err.rel_l2);
    }
}

void test_moe_share_redirect(int& fail_count) {
    const int batch_size = 24;
    const int top_k = 4;
    const int num_experts = 64;
    const float min_ratio = 0.9f;

    std::vector<int> h_ids((size_t)batch_size * (size_t)top_k, 0);
    std::vector<float> h_w((size_t)batch_size * (size_t)top_k, 0.0f);

    // Construct deterministic routing: experts 0..7 are shared across all tokens;
    // tokens 0..11 also contain singleton experts 32..43 with weights close to slot 0.
    for (int b = 0; b < batch_size; ++b) {
        h_ids[(size_t)b * top_k + 0] = b % 8;
        h_w[(size_t)b * top_k + 0] = 0.30f;
        h_ids[(size_t)b * top_k + 1] = (b + 1) % 8;
        h_w[(size_t)b * top_k + 1] = 0.25f;
        h_ids[(size_t)b * top_k + 2] = (b + 2) % 8;
        h_w[(size_t)b * top_k + 2] = 0.20f;
        if (b < 12) {
            h_ids[(size_t)b * top_k + 3] = 32 + b;  // singleton
            // Even b: weight 0.31 -> 0.9 * 0.31 = 0.279 <= 0.30 -> redirects to slot 0
            // Odd b:  weight 0.40 -> 0.9 * 0.40 = 0.36  >  0.30 -> stays singleton
            h_w[(size_t)b * top_k + 3] = (b % 2 == 0) ? 0.31f : 0.40f;
        } else {
            h_ids[(size_t)b * top_k + 3] = (b + 3) % 8;
            h_w[(size_t)b * top_k + 3] = 0.15f;
        }
    }

    // CPU reference
    std::vector<int> counts((size_t)num_experts, 0);
    for (int id : h_ids) counts[(size_t)id]++;
    std::set<int> uniq_before(h_ids.begin(), h_ids.end());

    std::vector<int> ref_ids = h_ids;
    for (int b = 0; b < batch_size; ++b) {
        for (int k = 0; k < top_k; ++k) {
            int orig = h_ids[(size_t)b * top_k + k];
            if (counts[(size_t)orig] != 1) continue;
            float thresh = min_ratio * h_w[(size_t)b * top_k + k];
            int best_id = -1;
            float best_w = -1.0f;
            for (int j = 0; j < top_k; ++j) {
                if (j == k) continue;
                int cid = h_ids[(size_t)b * top_k + j];
                if (counts[(size_t)cid] < 2) continue;
                float cw = h_w[(size_t)b * top_k + j];
                if (cw >= thresh) {
                    if (best_id < 0 || cw > best_w || (cw == best_w && cid < best_id)) {
                        best_id = cid;
                        best_w = cw;
                    }
                }
            }
            if (best_id >= 0) ref_ids[(size_t)b * top_k + k] = best_id;
        }
    }

    int* d_ids = nullptr;
    float* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Batch < 17 must be a no-op.
    int rc_small = es_moe_share_redirect_ids(d_ids, d_w, 16, top_k, num_experts, min_ratio, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> after_small(h_ids.size());
    CUDA_CHECK(cudaMemcpy(after_small.data(), d_ids, h_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
    bool small_noop = (after_small == h_ids);

    int rc_big = es_moe_share_redirect_ids(d_ids, d_w, batch_size, top_k, num_experts, min_ratio, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> after_big(h_ids.size());
    CUDA_CHECK(cudaMemcpy(after_big.data(), d_ids, h_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));

    std::set<int> uniq_after(after_big.begin(), after_big.end());
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_w));

    if (rc_small != ES_OK || rc_big != ES_OK || !small_noop || after_big != ref_ids ||
        uniq_after.size() >= uniq_before.size()) {
        std::printf("[FAIL] es_moe_share_redirect_ids rc=%d/%d noop=%d match=%d uniq=%zu->%zu\n",
                    rc_small, rc_big, (int)small_noop, (int)(after_big == ref_ids),
                    uniq_before.size(), uniq_after.size());
        ++fail_count;
    } else {
        std::printf("[PASS] es_moe_share_redirect_ids uniq_experts=%zu->%zu\n",
                    uniq_before.size(), uniq_after.size());
    }
}

void test_gemm_fp8_rowscaled(int rows, int in_dim, int out_dim, int& fail_count) {
    Xorshift32 rng(0x6001u);
    std::vector<half> h_x((size_t)rows * (size_t)in_dim);
    std::vector<uint8_t> h_w((size_t)out_dim * (size_t)in_dim);
    std::vector<float> h_scales((size_t)out_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);
    fill_rand_f32(h_scales, rng, 0.1f, 0.5f);

    for (size_t i = 0; i < h_w.size(); ++i) {
        // Generate valid E4M3FN bytes spanning subnormals and normals (exp in [0..10]).
        uint32_t r = rng.next_u32();
        uint8_t sign = (uint8_t)((r & 1u) << 7);
        uint8_t exp = (uint8_t)(((r >> 1) % 11u) << 3);
        uint8_t mant = (uint8_t)((r >> 5) & 0x07u);
        h_w[i] = (uint8_t)(sign | exp | mant);
    }

    std::vector<float> ref((size_t)rows * (size_t)out_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int k = 0; k < in_dim; ++k) {
                double xv = (double)f16_to_f32(h_x[(size_t)r * (size_t)in_dim + (size_t)k]);
                double wv = host_decode_fp8_e4m3fn(h_w[(size_t)o * (size_t)in_dim + (size_t)k]);
                acc += xv * wv;
            }
            ref[(size_t)r * (size_t)out_dim + (size_t)o] = (float)(acc * (double)h_scales[(size_t)o]);
        }
    }

    half *d_x = nullptr, *d_out = nullptr;
    uint8_t* d_w = nullptr;
    float* d_scales = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_scales, h_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));

    int rc = es_gemm_fp8_rowscaled_f16(d_out, d_x, d_w, d_scales, rows, in_dim, out_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(ref.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_out.data(), ref.data(), ref.size());

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_out));

    if (rc != ES_OK || err.max_abs > 5e-2f || err.rel_l2 > 5e-3f) {
        std::printf("[FAIL] es_gemm_fp8_rowscaled_f16 rc=%d max_abs=%.6f rel_l2=%.6f\n",
                    rc, err.max_abs, err.rel_l2);
        ++fail_count;
    } else {
        std::printf("[PASS] es_gemm_fp8_rowscaled_f16 max_abs=%.6f rel_l2=%.6f\n",
                    err.max_abs, err.rel_l2);
    }
}

void test_spec_select_bucket_and_gdn_bg_copy(int& fail_count) {
    float* d_conf = nullptr;
    int* d_bucket = nullptr;
    CUDA_CHECK(cudaMalloc(&d_conf, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bucket, sizeof(int)));

    struct Case {
        float conf[8];
        int expected;
    };
    const Case cases[3] = {
        {{0.9f, 0.8f, 0.3f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 2},
        {{0.9f, 0.8f, 0.75f, 0.7f, 0.4f, 0.9f, 0.9f, 0.9f}, 4},
        {{0.9f, 0.85f, 0.8f, 0.75f, 0.72f, 0.71f, 0.70f, 0.95f}, 8},
    };

    bool bucket_ok = true;
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaMemcpy(d_conf, cases[i].conf, 8 * sizeof(float), cudaMemcpyHostToDevice));
        int rc = es_spec_select_bucket_dev(d_bucket, d_conf, 8, 0.7f, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int got = -1;
        CUDA_CHECK(cudaMemcpy(&got, d_bucket, sizeof(int), cudaMemcpyDeviceToHost));
        if (rc != ES_OK || got != cases[i].expected) {
            std::printf("[FAIL] es_spec_select_bucket_dev case=%d rc=%d got=%d expected=%d\n",
                        i, rc, got, cases[i].expected);
            bucket_ok = false;
            ++fail_count;
        }
    }
    CUDA_CHECK(cudaFree(d_conf));
    CUDA_CHECK(cudaFree(d_bucket));
    if (bucket_ok) {
        std::printf("[PASS] es_spec_select_bucket_dev {2,4,8}\n");
    }

    // Background SM-capped gdn_fold copy (aligned + non-16B tail)
    const size_t nbytes = 65543;
    std::vector<uint8_t> h_src(nbytes);
    for (size_t i = 0; i < nbytes; ++i) h_src[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);

    uint8_t *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, nbytes));
    CUDA_CHECK(cudaMalloc(&d_dst, nbytes));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dst, 0, nbytes));

    cudaStream_t aux = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking));
    int rc_cp = es_gdn_fold_bg_copy(d_dst, d_src, (unsigned long long)nbytes, 32, aux);
    CUDA_CHECK(cudaStreamSynchronize(aux));
    CUDA_CHECK(cudaStreamDestroy(aux));

    std::vector<uint8_t> h_dst(nbytes, 0);
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, nbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));

    if (rc_cp != ES_OK || h_dst != h_src) {
        std::printf("[FAIL] es_gdn_fold_bg_copy rc=%d match=%d\n", rc_cp, (int)(h_dst == h_src));
        ++fail_count;
    } else {
        std::printf("[PASS] es_gdn_fold_bg_copy bytes=%zu max_ctas=32\n", nbytes);
    }

    // Deterministic mode toggle (save and restore prior setting)
    int orig_det = es_get_deterministic_mode();
    es_set_deterministic_mode(1);
    int d1 = es_get_deterministic_mode();
    es_set_deterministic_mode(0);
    int d0 = es_get_deterministic_mode();
    es_set_deterministic_mode(orig_det);
    if (d1 != 1 || d0 != 0) {
        std::printf("[FAIL] es_set/get_deterministic_mode d1=%d d0=%d\n", d1, d0);
        ++fail_count;
    } else {
        std::printf("[PASS] es_set/get_deterministic_mode\n");
    }
}

// ============================================================================
// Boundary & Sabotage Proofs for Frontier Kernels:
//   - es_attn_cluster_decode_f16: seq_len=1 gate=0 exact 0.5*V identity and
//     V-shift (+4.0) sabotage divergence.
//   - es_gemm_fp8_rowscaled_f16: rows=1 odd out_dim=19 FP64 parity under
//     E4M3 weights and 8x row-scale sabotage divergence.
//   - es_spec_select_bucket_dev: max_draft=4 thresh=0.5 high- vs low-confidence
//     bucket ordering sabotage.
//   - es_gdn_fold_bg_copy: small odd-byte (137B) max_ctas=2 exact copy parity.
// ============================================================================
void test_frontier_boundaries_and_sabotage(int& fail_count) {
    Xorshift32 rng(0xA0080001u);

    // 1. es_attn_cluster_decode_f16: seq_len=1 exact 0.5*V + V sabotage
    {
        const int nh = 4, nkvh = 2, hd = 64, seq = 1;
        std::vector<half> h_q(nh * hd), h_k(seq * nkvh * hd), h_v(seq * nkvh * hd), h_g(nh * hd, f32_to_f16(0.0f));
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_k, rng, -0.5f, 0.5f);
        fill_rand_f16(h_v, rng, -0.5f, 0.5f);
        half *d_q, *d_k, *d_v, *d_g, *d_o;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(half), cudaMemcpyHostToDevice));
        float sc = 1.0f / std::sqrt((float)hd);
        bool ok_ac = (es_attn_cluster_decode_f16(d_o, d_q, d_k, d_v, d_g, seq, nh, nkvh, hd, sc, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> o0(h_q.size()), o1(h_q.size());
        CUDA_CHECK(cudaMemcpy(o0.data(), d_o, o0.size() * sizeof(half), cudaMemcpyDeviceToHost));
        double ac_err = 0.0;
        for (int h = 0; h < nh; ++h) {
            int kh = h / (nh / nkvh);
            for (int d = 0; d < hd; ++d)
                ac_err = std::max(ac_err, std::fabs((double)f16_to_f32(o0[h * hd + d]) - 0.5 * (double)f16_to_f32(h_v[kh * hd + d])));
        }
        for (auto& x : h_v) x = f32_to_f16(f16_to_f32(x) + 4.0f);
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
        ok_ac &= (es_attn_cluster_decode_f16(d_o, d_q, d_k, d_v, d_g, seq, nh, nkvh, hd, sc, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(o1.data(), d_o, o1.size() * sizeof(half), cudaMemcpyDeviceToHost));
        float ac_sab = 0.0f;
        for (size_t i = 0; i < o0.size(); ++i) ac_sab = std::max(ac_sab, std::fabs(f16_to_f32(o0[i]) - f16_to_f32(o1[i])));
        ok_ac &= (ac_err < 2e-3 && ac_sab > 1.5f);
        std::printf("[%s] es_attn_cluster_decode_f16 seq=1 exact_0.5*V + sab_V (err=%.2e sab=%.2f)\n",
                    ok_ac ? "PASS" : "FAIL", ac_err, ac_sab);
        if (!ok_ac) ++fail_count;
        cudaFree(d_q);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_g);
        cudaFree(d_o);
    }

    // 2. es_gemm_fp8_rowscaled_f16: rows=1 odd out_dim=19 FP64 + 8x row_scale sabotage
    {
        const int in_d = 32, out_d = 19;
        std::vector<half> h_fx(in_d);
        fill_rand_f16(h_fx, rng, -0.5f, 0.5f);
        std::vector<uint8_t> h_fw(out_d * in_d);
        for (auto& u : h_fw) u = __nv_fp8_e4m3(rng.next_f32(-1.0f, 1.0f)).__x;
        std::vector<float> h_rsc(out_d, 0.5f);
        std::vector<double> ref_fp8(out_d, 0.0);
        for (int o = 0; o < out_d; ++o) {
            double acc = 0.0;
            for (int k = 0; k < in_d; ++k) acc += (double)f16_to_f32(h_fx[k]) * host_decode_fp8_e4m3fn(h_fw[o * in_d + k]);
            ref_fp8[o] = acc * (double)h_rsc[o];
        }
        auto err_vs_f64 = [](const half* got, const double* ref, size_t n) -> ErrStats {
            double num = 0.0, den = 0.0;
            float mx = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                double g = (double)f16_to_f32(got[i]);
                double d = std::fabs(g - ref[i]);
                if (std::isnan(g) || std::isinf(g)) mx = 1e30f;
                else if ((float)d > mx) mx = (float)d;
                num += d * d;
                den += ref[i] * ref[i];
            }
            ErrStats e;
            e.max_abs = mx;
            e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
            return e;
        };
        half* d_fx;
        half* d_fo;
        uint8_t* d_fw;
        float* d_rsc;
        CUDA_CHECK(cudaMalloc(&d_fx, in_d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_fo, out_d * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_fw, h_fw.size()));
        CUDA_CHECK(cudaMalloc(&d_rsc, out_d * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_fx, h_fx.data(), in_d * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fw, h_fw.data(), h_fw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rsc, h_rsc.data(), out_d * sizeof(float), cudaMemcpyHostToDevice));
        bool ok_f8 = (es_gemm_fp8_rowscaled_f16(d_fo, d_fx, d_fw, d_rsc, 1, in_d, out_d, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> got_f8(out_d), sab_f8(out_d);
        CUDA_CHECK(cudaMemcpy(got_f8.data(), d_fo, out_d * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats ef8 = err_vs_f64(got_f8.data(), ref_fp8.data(), out_d);
        std::fill(h_rsc.begin(), h_rsc.end(), 4.0f);
        CUDA_CHECK(cudaMemcpy(d_rsc, h_rsc.data(), out_d * sizeof(float), cudaMemcpyHostToDevice));
        ok_f8 &= (es_gemm_fp8_rowscaled_f16(d_fo, d_fx, d_fw, d_rsc, 1, in_d, out_d, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(sab_f8.data(), d_fo, out_d * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats ef8_sab = err_vs_f64(sab_f8.data(), ref_fp8.data(), out_d);
        ok_f8 &= (ef8.rel_l2 < 2e-3f && ef8_sab.max_abs > 1.0f);
        std::printf("[%s] es_gemm_fp8_rowscaled_f16 rows=1 oddN=19 sab_scale (rel=%.2e sab=%.2f)\n",
                    ok_f8 ? "PASS" : "FAIL", ef8.rel_l2, ef8_sab.max_abs);
        if (!ok_f8) ++fail_count;
        cudaFree(d_fx);
        cudaFree(d_fo);
        cudaFree(d_fw);
        cudaFree(d_rsc);
    }

    // 4. es_spec_select_bucket_dev: max_draft=4 high- vs low-confidence sabotage
    {
        int32_t* d_bkt; float* d_conf;
        CUDA_CHECK(cudaMalloc(&d_bkt, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_conf, 4 * sizeof(float)));
        float c_hi[4] = {0.9f, 0.9f, 0.9f, 0.9f};
        float c_lo[4] = {0.1f, 0.1f, 0.1f, 0.1f};
        CUDA_CHECK(cudaMemcpy(d_conf, c_hi, sizeof(c_hi), cudaMemcpyHostToDevice));
        bool ok_sb = (es_spec_select_bucket_dev(d_bkt, d_conf, 4, 0.5f, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t b_hi = -1, b_lo = -1;
        CUDA_CHECK(cudaMemcpy(&b_hi, d_bkt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(d_conf, c_lo, sizeof(c_lo), cudaMemcpyHostToDevice));
        ok_sb &= (es_spec_select_bucket_dev(d_bkt, d_conf, 4, 0.5f, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&b_lo, d_bkt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        ok_sb &= (b_hi > b_lo);
        std::printf("[%s] es_spec_select_bucket_dev max_draft=4 hi=%d>lo=%d\n",
                    ok_sb ? "PASS" : "FAIL", b_hi, b_lo);
        if (!ok_sb) ++fail_count;
        cudaFree(d_bkt); cudaFree(d_conf);
    }

    // 5. es_gdn_fold_bg_copy: odd small byte count 137, max_ctas=2 exact parity
    {
        std::vector<uint8_t> h_src(137), h_dst(137, 0);
        for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (uint8_t)((i * 37 + 13) & 0xFFu);
        uint8_t *d_src, *d_dst;
        CUDA_CHECK(cudaMalloc(&d_src, 137));
        CUDA_CHECK(cudaMalloc(&d_dst, 137));
        CUDA_CHECK(cudaMemset(d_dst, 0, 137));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), 137, cudaMemcpyHostToDevice));
        bool ok_bg = (es_gdn_fold_bg_copy(d_dst, d_src, 137, 2, nullptr) == 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, 137, cudaMemcpyDeviceToHost));
        ok_bg &= (h_dst == h_src);
        std::printf("[%s] es_gdn_fold_bg_copy bytes=137 max_ctas=2\n", ok_bg ? "PASS" : "FAIL");
        if (!ok_bg) ++fail_count;
        cudaFree(d_src); cudaFree(d_dst);
    }
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    int fail_count = 0;
    test_green_ctx(fail_count);
    test_attn_cluster_decode(137, 8, 2, 128, false, "es_attn_cluster_decode_f16 (no-gate)", fail_count);
    test_attn_cluster_decode(137, 8, 2, 128, true, "es_attn_cluster_decode_f16 (gated)", fail_count);
    test_gr_cluster_norm_down(5, 4, 512, "es_gr_cluster_norm_down_f16 (4-stream cluster)", fail_count);
    test_gr_cluster_norm_down(4, 3, 256, "es_gr_cluster_norm_down_f16 (3-stream fallback)", fail_count);
    test_moe_expdec_smem(8, 256, 192, "es_moe_expdec_smem_f16 (rows=8)", fail_count);
    test_moe_expdec_smem(16, 192, 160, "es_moe_expdec_smem_f16 (rows=16)", fail_count);
    test_moe_share_redirect(fail_count);
    test_gemm_fp8_rowscaled(4, 256, 192, fail_count);
    test_spec_select_bucket_and_gdn_bg_copy(fail_count);
    test_frontier_boundaries_and_sabotage(fail_count);

    std::printf("test_frontier_kernels: fail_count=%d\n", fail_count);
    return (fail_count == 0) ? 0 : 1;
}
