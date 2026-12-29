// Scope: DFlash2 32K draft LM-head, dense BF16 GEMV (MR/QKV/SwiGLU), long-ctx prefix poison, and banded EXL3 select.
// Targets: es_dflash2_draft_lm_head_32k_f16, es_gemv_dense_bf16*, es_dflash2_bidir_sliding_attn_bf16, es_dflash2_apply_presence_penalty_f16.
// Invariants: max_abs/rel_l2 vs CPU ref, prefix NaN poison safety, OOB canary sabotage, CUDA-event roofline.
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

    // CPU reference matching per-128-elem x quantization + DP4A (FP64 accumulation)
    std::vector<double> ref_f64((size_t)rows * draft_vocab_n, 0.0);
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
            double acc = 0.0;
            for (int g = 0; g < num_groups; ++g) {
                int32_t dp = 0;
                for (int j = 0; j < 128; ++j) {
                    dp += (int32_t)h_w[(size_t)d * k_dim + g * 128 + j] *
                          (int32_t)xq[(size_t)r * k_dim + g * 128 + j];
                }
                acc += (double)dp * (double)__half2float(h_sc[(size_t)d * num_groups + g]) * (double)xs[(size_t)r * num_groups + g];
            }
            ref_f64[(size_t)r * draft_vocab_n + d] = acc;
            ref_out[(size_t)r * draft_vocab_n + d] = __half2float(__float2half_rn((float)acc));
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
    // Strict element-wise check: exact FP16 match, within 1e-4 of FP64 sum (handles subnormals),
    // or at most 1 FP16 ULP only when the exact FP64 value lies within 1e-4 of the rounding midpoint.
    size_t bad_cnt = 0;
    for (size_t i = 0; i < got_h.size(); ++i) {
        const uint16_t gb = __half_as_ushort(got_h[i]);
        const uint16_t rb = __half_as_ushort(__float2half_rn((float)ref_f64[i]));
        const float gf = got_f[i];
        const float rf = ref_out[i];
        if (gb == rb || std::fabs((double)gf - ref_f64[i]) <= 1e-4) continue;
        const int ulp_diff = std::abs((int)gb - (int)rb);
        const double mid = 0.5 * ((double)gf + (double)rf);
        if (ulp_diff > 1 || std::fabs(ref_f64[i] - mid) > 1e-4) {
            ++bad_cnt;
        }
    }
    if (bad_cnt != 0 || err.rel_l2 > 1e-3f) {
        std::fprintf(stderr, "FAIL: draft_lm_head_32k_f16 mismatch (bad=%zu max_abs=%.6e rel=%.6e)\n",
                     bad_cnt, err.max_abs, err.rel_l2);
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

static void test_w27_dflash2_short_ctx_fused_attn(Xorshift32& rng) {
    const int hd_cases[2] = {64, 128};
    const int bsz = 2;
    const int block_size = 8;
    const int num_q_heads = 16;
    const int num_kv_heads = 2;
    const int num_slots = 3;
    const int ring_cap = 256;  // <= 512 exercises single-launch fused MMA path
    const float rope_theta = 10000.0f;
    const float rms_eps = 1e-6f;

    for (int hi = 0; hi < 2; ++hi) {
        const int head_dim = hd_cases[hi];
        std::vector<__nv_bfloat16> h_q((size_t)bsz * block_size * num_q_heads * head_dim);
        std::vector<__nv_bfloat16> h_kb((size_t)bsz * block_size * num_kv_heads * head_dim);
        std::vector<__nv_bfloat16> h_vb((size_t)bsz * block_size * num_kv_heads * head_dim);
        std::vector<__nv_bfloat16> h_kr((size_t)num_slots * ring_cap * num_kv_heads * head_dim);
        std::vector<__nv_bfloat16> h_vr((size_t)num_slots * ring_cap * num_kv_heads * head_dim);
        std::vector<__nv_bfloat16> h_qw((size_t)head_dim);
        std::vector<__nv_bfloat16> h_kw((size_t)head_dim);
        std::vector<__nv_bfloat16> h_out_eager((size_t)bsz * block_size * num_q_heads * head_dim);
        std::vector<__nv_bfloat16> h_out_graph((size_t)bsz * block_size * num_q_heads * head_dim);
        std::vector<float> h_ref((size_t)bsz * block_size * num_q_heads * head_dim, 0.0f);

        std::vector<int32_t> h_slots = {0, 2};
        std::vector<int32_t> h_ctx_lens = {64, 300};  // 300 > ring_cap=256 tests sliding clamp
        std::vector<int32_t> h_base_pos = {64, 300};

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
        CUDA_CHECK(cudaMalloc(&d_out, h_out_eager.size() * sizeof(__nv_bfloat16)));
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

        // Eager run
        CUDA_CHECK(cudaMemset(d_out, 0, h_out_eager.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
            d_q, d_kb, d_vb, d_kr, d_vr, d_qw, d_kw,
            d_slots, d_ctx, d_bpos, d_out,
            bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
            rope_theta, rms_eps, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out_eager.data(), d_out, h_out_eager.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        // CUDA Graph capture & 5x replay
        CUDA_CHECK(cudaMemset(d_out, 0, h_out_graph.size() * sizeof(__nv_bfloat16)));
        cudaStream_t gstream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK((cudaError_t)es_dflash2_bidir_sliding_attn_bf16(
            d_q, d_kb, d_vb, d_kr, d_vr, d_qw, d_kw,
            d_slots, d_ctx, d_bpos, d_out,
            bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
            rope_theta, rms_eps, reinterpret_cast<es_stream_t>(gstream)));
        CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 5; ++rep) {
            CUDA_CHECK(cudaGraphLaunch(exec, gstream));
        }
        CUDA_CHECK(cudaStreamSynchronize(gstream));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(gstream));
        CUDA_CHECK(cudaMemcpy(h_out_graph.data(), d_out, h_out_graph.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        // CPU reference
        const int gqa_ratio = num_q_heads / num_kv_heads;
        const float scale = 1.0f / std::sqrt((float)head_dim);
        for (int b = 0; b < bsz; ++b) {
            const int slot = h_slots[(size_t)b];
            const int eff_ctx = std::min(h_ctx_lens[(size_t)b], ring_cap);
            const int pos0 = h_base_pos[(size_t)b];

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

        ErrStats err_e = compute_err_bf16(h_out_eager.data(), h_ref.data(), h_out_eager.size());
        ErrStats err_g = compute_err_bf16(h_out_graph.data(), h_ref.data(), h_out_graph.size());
        std::printf("[w27_dflash2_short_ctx_fused_attn] HD=%d eager(max_abs=%.6f rel_l2=%.6f) graph5x(max_abs=%.6f rel_l2=%.6f)\n",
                    head_dim, err_e.max_abs, err_e.rel_l2, err_g.max_abs, err_g.rel_l2);
        if (err_e.max_abs > 0.02f || err_e.rel_l2 > 0.01f ||
            err_g.max_abs > 0.02f || err_g.rel_l2 > 0.01f) {
            std::fprintf(stderr, "FAIL: w27_dflash2_short_ctx_fused_attn HD=%d exceeded tolerance\n", head_dim);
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
}

void test_w29_banded_exl3_and_select(Xorshift32& rng) {
    // 1. es_gemv_exl3_had_banded parity vs full es_gemv_exl3_had (eager + graph5x)
    {
        const int32_t rows = 16;
        const int32_t k_dim = 256;
        const int32_t full_n_dim = 1024;
        const int32_t band0_end = 256;
        const int32_t band1_start = 640;
        const int32_t band1_end = 896;
        const int32_t out_n_dim = band0_end + (band1_end - band1_start);
        const int32_t bits = 4;
        const int32_t cb = 0;

        const size_t trellis_u32 = (size_t)(k_dim / 16) * (size_t)(full_n_dim / 16) * (size_t)(8 * bits);
        std::vector<half> h_x((size_t)rows * k_dim);
        std::vector<half> h_suh(k_dim);
        std::vector<half> h_svh(full_n_dim);
        std::vector<uint32_t> h_trellis(trellis_u32);
        for (auto& v : h_x) v = __float2half_rn((float)(rng.next_u32() & 0xFFFFu) / 65535.0f - 0.5f);
        for (auto& v : h_suh) v = __float2half_rn((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (auto& v : h_svh) v = __float2half_rn((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (auto& w : h_trellis) w = rng.next_u32();

        half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_work = nullptr;
        half *d_y_full = nullptr, *d_y_band_e = nullptr, *d_y_band_g = nullptr;
        uint32_t* d_trellis = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_work, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_y_full, (size_t)rows * full_n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_band_e, (size_t)rows * out_n_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y_band_g, (size_t)rows * out_n_dim * sizeof(half)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));

        if (es_gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y_full,
                             rows, k_dim, full_n_dim, bits, cb, reinterpret_cast<es_stream_t>(stream)) != ES_OK) {
            std::fprintf(stderr, "FAIL: es_gemv_exl3_had failed\n");
            std::exit(1);
        }
        if (es_gemv_exl3_had_banded(d_x, d_trellis, d_suh, d_svh, d_work, d_y_band_e,
                                    rows, k_dim, full_n_dim, band0_end, band1_start, band1_end,
                                    bits, cb, 0, reinterpret_cast<es_stream_t>(stream)) != ES_OK) {
            std::fprintf(stderr, "FAIL: es_gemv_exl3_had_banded eager failed\n");
            std::exit(1);
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (es_gemv_exl3_had_banded(d_x, d_trellis, d_suh, d_svh, d_work, d_y_band_g,
                                    rows, k_dim, full_n_dim, band0_end, band1_start, band1_end,
                                    bits, cb, 0, reinterpret_cast<es_stream_t>(stream)) != ES_OK) {
            std::fprintf(stderr, "FAIL: es_gemv_exl3_had_banded graph capture failed\n");
            std::exit(1);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 5; ++rep) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        std::vector<half> h_full((size_t)rows * full_n_dim);
        std::vector<half> h_band_e((size_t)rows * out_n_dim);
        std::vector<half> h_band_g((size_t)rows * out_n_dim);
        CUDA_CHECK(cudaMemcpy(h_full.data(), d_y_full, h_full.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_band_e.data(), d_y_band_e, h_band_e.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_band_g.data(), d_y_band_g, h_band_g.size() * sizeof(half), cudaMemcpyDeviceToHost));

        float max_diff_e = 0.0f;
        float max_diff_g = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < out_n_dim; ++c) {
                const int src_c = (c < band0_end) ? c : (band1_start + (c - band0_end));
                const float ref_v = __half2float(h_full[(size_t)r * full_n_dim + src_c]);
                const float e_v = __half2float(h_band_e[(size_t)r * out_n_dim + c]);
                const float g_v = __half2float(h_band_g[(size_t)r * out_n_dim + c]);
                max_diff_e = std::max(max_diff_e, std::fabs(ref_v - e_v));
                max_diff_g = std::max(max_diff_g, std::fabs(ref_v - g_v));
            }
        }
        std::printf("[w29_banded_exl3] eager_max_diff=%.6f graph5x_max_diff=%.6f\n", max_diff_e, max_diff_g);
        if (max_diff_e > 1e-3f || max_diff_g > 1e-3f) {
            std::fprintf(stderr, "FAIL: w29_banded_exl3 exceeded tolerance\n");
            std::exit(1);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_svh));
        CUDA_CHECK(cudaFree(d_work));
        CUDA_CHECK(cudaFree(d_trellis));
        CUDA_CHECK(cudaFree(d_y_full));
        CUDA_CHECK(cudaFree(d_y_band_e));
        CUDA_CHECK(cudaFree(d_y_band_g));
    }

    // 2. Banded presence-penalty + chain select remapping (short_vocab == 98688)
    {
        const int32_t short_vocab = 98688;
        const int32_t full_vocab = 248320;
        const int32_t block_size = 2;  // 1 draft row (has_root_row=0 -> n_draft = block_size - 1 = 1)
        const int32_t n_draft = 1;
        const int32_t target_col = 98304 + 12;          // remaps to 247936 + 12 = 247948
        const int32_t expected_tok = 247936 + 12;
        const int32_t low_col = 42;

        std::vector<half> h_logits((size_t)n_draft * short_vocab, __float2half_rn(-5.0f));
        h_logits[target_col] = __float2half_rn(10.0f);
        h_logits[low_col] = __float2half_rn(6.0f);

        half* d_logits = nullptr;
        int32_t *d_unique = nullptr, *d_count = nullptr, *d_root = nullptr, *d_out_tok = nullptr;
        float *d_pen = nullptr, *d_out_prob = nullptr, *d_out_sum_sq = nullptr;
        void* d_scratch = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_unique, 3 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_count, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pen, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_root, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_tok, (size_t)block_size * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_prob, (size_t)n_draft * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_sum_sq, (size_t)n_draft * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, 2 * 1024 * 1024));

        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(half), cudaMemcpyHostToDevice));
        int32_t h_root = 7;
        CUDA_CHECK(cudaMemcpy(d_root, &h_root, sizeof(int32_t), cudaMemcpyHostToDevice));

        // First: select without penalty -> must pick target_col and remap to expected_tok (247948)
        if (es_dflash2_select_chain_f16_mapped(
                d_logits, nullptr, nullptr, nullptr, d_root, nullptr,
                d_out_tok, d_out_prob, d_out_sum_sq,
                1, block_size, short_vocab, full_vocab, 0, 16, 0, d_scratch, nullptr) != 0) {
            std::fprintf(stderr, "FAIL: w29 banded chain select failed\n");
            std::exit(1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t h_out_tok[2] = {0, 0};
        CUDA_CHECK(cudaMemcpy(h_out_tok, d_out_tok, sizeof(h_out_tok), cudaMemcpyDeviceToHost));
        if (h_out_tok[0] != expected_tok) {
            std::fprintf(stderr, "FAIL: w29 banded remap got %d expected %d\n", h_out_tok[0], expected_tok);
            std::exit(1);
        }

        // Second: apply presence penalty to expected_tok (247948) and out-of-band token (150000)
        // Penalty 8.0 drops target_col from 10.0 -> 2.0, so low_col (42, logit 6.0) must now win.
        int32_t h_unique[3] = {expected_tok, 150000, -1};
        int32_t h_cnt = 3;
        float h_pen = 8.0f;
        CUDA_CHECK(cudaMemcpy(d_unique, h_unique, sizeof(h_unique), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_count, &h_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pen, &h_pen, sizeof(float), cudaMemcpyHostToDevice));
        if (es_dflash2_apply_presence_penalty_f16(
                d_logits, d_unique, d_count, d_pen, n_draft, short_vocab, short_vocab, nullptr) != 0) {
            std::fprintf(stderr, "FAIL: w29 banded presence penalty failed\n");
            std::exit(1);
        }
        if (es_dflash2_select_chain_f16_mapped(
                d_logits, nullptr, nullptr, nullptr, d_root, nullptr,
                d_out_tok, d_out_prob, d_out_sum_sq,
                1, block_size, short_vocab, full_vocab, 0, 16, 0, d_scratch, nullptr) != 0) {
            std::fprintf(stderr, "FAIL: w29 banded chain select post-penalty failed\n");
            std::exit(1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out_tok, d_out_tok, sizeof(h_out_tok), cudaMemcpyDeviceToHost));
        if (h_out_tok[0] != low_col) {
            std::fprintf(stderr, "FAIL: w29 banded post-penalty got %d expected %d\n", h_out_tok[0], low_col);
            std::exit(1);
        }
        std::printf("[w29_banded_select] remap=%d post_penalty=%d PASS\n", expected_tok, h_out_tok[0]);

        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_unique));
        CUDA_CHECK(cudaFree(d_count));
        CUDA_CHECK(cudaFree(d_pen));
        CUDA_CHECK(cudaFree(d_root));
        CUDA_CHECK(cudaFree(d_out_tok));
        CUDA_CHECK(cudaFree(d_out_prob));
        CUDA_CHECK(cudaFree(d_out_sum_sq));
        CUDA_CHECK(cudaFree(d_scratch));
    }
}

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
    Xorshift32 rng(0xDF1A5404u);
    test_bidir_sliding_attn_long_ctx_and_prefix_poison(rng);
    test_draft_lm_head_32k_f16(rng);
    test_draft_lm_head_32k_workstation_bench(rng);
    test_gemv_dense_bf16_mr_workstation(rng);
    test_gemv_dense_bf16_fused_workstation(rng);
    {
        Xorshift32 rng_w27(0xDF270029u);
        test_w27_dflash2_short_ctx_fused_attn(rng_w27);
        test_w29_banded_exl3_and_select(rng_w27);
    }
    run_dflash2_law33_guard("dflash2_lmhead_gemv_law33");
    std::printf("ALL DFLASH2 LMHEAD/GEMV TESTS PASSED%s\n", bench ? " (bench mode)" : "");
    return 0;
}
