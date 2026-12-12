// Tensor Core ViT bidirectional SDPA proof test (hd=80, hd=128, plus hd=72 fallback).
// Validates tiled mma.sync.aligned.m16n8k16 online-softmax attention against CPU FP32 reference.

#include "test_common.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

extern "C" int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, void* stream);

static void cpu_vision_sdpa_ref(
    std::vector<float>& out,
    const std::vector<half>& q,
    const std::vector<half>& k,
    const std::vector<half>& v,
    int seq_len,
    int num_heads,
    int head_dim)
{
    const float scale = 1.0f / std::sqrt((float)head_dim);
    const int64_t stride_s = (int64_t)num_heads * head_dim;
    out.assign((size_t)seq_len * (size_t)stride_s, 0.0f);
    std::vector<float> scores((size_t)seq_len);

    for (int h = 0; h < num_heads; ++h) {
        const int64_t h_off = (int64_t)h * head_dim;
        for (int qi = 0; qi < seq_len; ++qi) {
            const int64_t q_base = (int64_t)qi * stride_s + h_off;
            float max_s = -1e30f;
            for (int ki = 0; ki < seq_len; ++ki) {
                const int64_t k_base = (int64_t)ki * stride_s + h_off;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += (double)f16_to_f32(q[(size_t)(q_base + d)]) *
                           (double)f16_to_f32(k[(size_t)(k_base + d)]);
                }
                float s = (float)dot * scale;
                scores[(size_t)ki] = s;
                if (s > max_s) {
                    max_s = s;
                }
            }
            double l_sum = 0.0;
            for (int ki = 0; ki < seq_len; ++ki) {
                float p = std::exp(scores[(size_t)ki] - max_s);
                scores[(size_t)ki] = p;
                l_sum += (double)p;
            }
            const double inv_l = (l_sum > 0.0) ? (1.0 / l_sum) : 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < seq_len; ++ki) {
                    const int64_t v_base = (int64_t)ki * stride_s + h_off;
                    acc += (double)scores[(size_t)ki] * (double)f16_to_f32(v[(size_t)(v_base + d)]);
                }
                out[(size_t)(q_base + d)] = (float)(acc * inv_l);
            }
        }
    }
}

static bool run_case(int seq_len, int num_heads, int head_dim, uint32_t seed, float max_tol) {
    const size_t total = (size_t)seq_len * (size_t)num_heads * (size_t)head_dim;
    std::vector<half> h_q(total), h_k(total), h_v(total), h_out(total);
    Xorshift32 rng(seed);
    fill_rand_f16(h_q, rng, -0.75f, 0.75f);
    fill_rand_f16(h_k, rng, -0.75f, 0.75f);
    fill_rand_f16(h_v, rng, -0.75f, 0.75f);

    std::vector<float> h_ref;
    cpu_vision_sdpa_ref(h_ref, h_q, h_k, h_v, seq_len, num_heads, head_dim);

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    const size_t bytes = total * sizeof(half);
    CUDA_CHECK(cudaMalloc(&d_q, bytes));
    CUDA_CHECK(cudaMalloc(&d_k, bytes));
    CUDA_CHECK(cudaMalloc(&d_v, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));

    int rc = es_vision_sdpa_f16(d_out, d_q, d_k, d_v, seq_len, num_heads, head_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));

    ErrStats st = compute_err_f16(h_out.data(), h_ref.data(), total);
    bool ok = (rc == 0) && (st.max_abs < max_tol);
    std::printf("[%s] vision_tc_sdpa seq=%d heads=%d hd=%d rc=%d max_abs=%.6f rel_l2=%.6f (tol=%.4f)\n",
                ok ? "PASS" : "FAIL", seq_len, num_heads, head_dim, rc, st.max_abs, st.rel_l2, max_tol);
    return ok;
}

int main() {
    const float tol = 2e-3f;
    bool all_ok = true;
    // Tensor Core hd=80: non-tile-aligned and multi-tile ViT sequence lengths.
    all_ok &= run_case(19, 4, 80, 0x1001u, tol);
    all_ok &= run_case(77, 8, 80, 0x1002u, tol);
    all_ok &= run_case(196, 16, 80, 0x1003u, tol);

    // Tensor Core hd=128: non-tile-aligned and multi-tile ViT sequence lengths.
    all_ok &= run_case(17, 4, 128, 0x2001u, tol);
    all_ok &= run_case(64, 8, 128, 0x2002u, tol);
    all_ok &= run_case(196, 16, 128, 0x2003u, tol);

    // Scalar fallback hd=72: verify arbitrary head_dim compatibility.
    all_ok &= run_case(45, 4, 72, 0x3001u, tol);

    if (!all_ok) {
        std::fprintf(stderr, "test_vision_tc_sdpa FAILED\n");
        return 1;
    }
    std::printf("test_vision_tc_sdpa PASSED (all cases max_abs_err < %.4f)\n", tol);
    return 0;
}
