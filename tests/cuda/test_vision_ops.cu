#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
int es_vision_layernorm_f16(
    void* dst_f16, const void* src_f16, const void* w_f16, const void* b_f16,
    int rows, int dim, float eps, void* stream);
int es_vision_add_bias_f16(
    void* dst_f16, const void* bias_f16, int rows, int dim, void* stream);
int es_vision_add_residual_f16(
    void* dst_f16, const void* add_f16, int n, void* stream);
int es_vision_gelu_tanh_f16(
    void* dst_f16, const void* src_f16, int n, void* stream);
int es_vision_rope_2d_f16(
    void* q_f16, void* k_f16, const void* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, void* stream);
int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, void* stream);
int es_vision_bf16_to_f16(
    void* dst_f16, const void* src_bf16, int n, void* stream);
int es_vision_split_qkv_f16(
    void* q_f16, void* k_f16, void* v_f16, const void* qkv_f16,
    int seq_len, int hidden_size, void* stream);
int es_rope_mrope_3d_yarn_f16(
    void* q_f16, void* k_f16,
    const int* pos_t, const int* pos_h, const int* pos_w,
    int n_toks, int n_q_heads, int n_kv_heads, int head_dim, int rot_dim,
    int sec_t, int sec_h, int sec_w, float rope_theta, float yarn_factor,
    float yarn_attn_factor, float beta_fast, float beta_slow, int orig_max_pos,
    void* stream);
int es_rope_yarn_f16(
    void* q, void* k, const int32_t* d_positions,
    int32_t rows, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float base_theta,
    float yarn_scale, float yarn_attn_factor, float beta_fast,
    float beta_slow, int32_t orig_max_pos, void* stream);
int es_vision_resize_norm_patchify_f16(
    void* dst_patches_f16, const unsigned char* src_rgb_u8,
    int src_h, int src_w, int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2,
    void* stream);
}

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(_err));                 \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        float u = (float)(next_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

struct Err {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

static Err compare_f16_vs_f64(const std::vector<half>& got, const std::vector<double>& ref) {
    double num = 0.0;
    double den = 0.0;
    double mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double g = (double)__half2float(got[i]);
        double r = ref[i];
        double d = std::fabs(g - r);
        if (std::isnan(g) || std::isinf(g)) {
            mx = 1e30;
        } else if (d > mx) {
            mx = d;
        }
        num += d * d;
        den += r * r;
    }
    Err e;
    e.max_abs = mx;
    e.rel_l2 = std::sqrt(num / (den + 1e-24));
    return e;
}

static int g_failures = 0;

static void check_err(const char* name, Err e, double max_abs_tol, double rel_l2_tol) {
    bool ok = (e.max_abs <= max_abs_tol) && (e.rel_l2 <= rel_l2_tol);
    std::printf("[%s] %-28s max_abs=%.6g (tol=%.4g) rel_l2=%.6g (tol=%.4g)\n",
                ok ? "PASS" : "FAIL", name, e.max_abs, max_abs_tol, e.rel_l2, rel_l2_tol);
    if (!ok) {
        ++g_failures;
    }
}

static void test_layernorm() {
    Rng rng(101);
    const int rows = 32;
    const int dim = 1152;
    const float eps = 1e-6f;

    std::vector<half> h_src(rows * dim), h_w(dim), h_b(dim), h_dst(rows * dim);
    for (auto& x : h_src) x = __float2half_rn(rng.uniform(-2.0f, 2.0f));
    for (auto& x : h_w) x = __float2half_rn(rng.uniform(0.5f, 1.5f));
    for (auto& x : h_b) x = __float2half_rn(rng.uniform(-0.5f, 0.5f));

    std::vector<double> ref(rows * dim), ref_nobias(rows * dim);
    for (int r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (int d = 0; d < dim; ++d) mean += (double)__half2float(h_src[r * dim + d]);
        mean /= (double)dim;
        double var = 0.0;
        for (int d = 0; d < dim; ++d) {
            double diff = (double)__half2float(h_src[r * dim + d]) - mean;
            var += diff * diff;
        }
        var /= (double)dim;
        double inv_std = 1.0 / std::sqrt(var + (double)eps);
        for (int d = 0; d < dim; ++d) {
            double x = (double)__half2float(h_src[r * dim + d]);
            double w = (double)__half2float(h_w[d]);
            double b = (double)__half2float(h_b[d]);
            double norm = (x - mean) * inv_std;
            ref[r * dim + d] = norm * w + b;
            ref_nobias[r * dim + d] = norm * w;
        }
    }

    half *d_src = nullptr, *d_w = nullptr, *d_b = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, rows * dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dst, rows * dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), rows * dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), dim * sizeof(half), cudaMemcpyHostToDevice));

    int rc = es_vision_layernorm_f16(d_dst, d_src, d_w, d_b, rows, dim, eps, nullptr);
    if (rc != 0) { std::fprintf(stderr, "layernorm rc=%d\n", rc); ++g_failures; }
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, rows * dim * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("layernorm_f16(bias)", compare_f16_vs_f64(h_dst, ref), 5e-3, 1e-3);

    rc = es_vision_layernorm_f16(d_dst, d_src, d_w, nullptr, rows, dim, eps, nullptr);
    if (rc != 0) { std::fprintf(stderr, "layernorm(nobias) rc=%d\n", rc); ++g_failures; }
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, rows * dim * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("layernorm_f16(nobias)", compare_f16_vs_f64(h_dst, ref_nobias), 5e-3, 1e-3);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_dst));
}

static void test_add_bias_and_residual() {
    Rng rng(202);
    const int rows = 48;
    const int dim = 1152;
    const int n = rows * dim;

    std::vector<half> h_dst(n), h_bias(dim), h_add(n), h_out(n);
    for (auto& x : h_dst) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_bias) x = __float2half_rn(rng.uniform(-0.5f, 0.5f));
    for (auto& x : h_add) x = __float2half_rn(rng.uniform(-1.0f, 1.0f));

    std::vector<double> ref_bias(n), ref_res(n);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < dim; ++c) {
            int idx = r * dim + c;
            double v = (double)__half2float(h_dst[idx]) + (double)__half2float(h_bias[c]);
            ref_bias[idx] = v;
            ref_res[idx] = (double)__half2float(__float2half_rn((float)v)) + (double)__half2float(h_add[idx]);
        }
    }

    half *d_dst = nullptr, *d_bias = nullptr, *d_add = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dst, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bias, dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_add, n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_dst, h_dst.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_add, h_add.data(), n * sizeof(half), cudaMemcpyHostToDevice));

    if (es_vision_add_bias_f16(d_dst, d_bias, rows, dim, nullptr) != 0) ++g_failures;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst, n * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("add_bias_f16", compare_f16_vs_f64(h_out, ref_bias), 2e-3, 1e-3);

    if (es_vision_add_residual_f16(d_dst, d_add, n, nullptr) != 0) ++g_failures;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst, n * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("add_residual_f16", compare_f16_vs_f64(h_out, ref_res), 2e-3, 1e-3);

    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_add));
}

static void test_gelu_tanh() {
    Rng rng(303);
    const int n = 16 * 4304;
    std::vector<half> h_src(n), h_dst(n);
    std::vector<double> ref(n);
    for (int i = 0; i < n; ++i) {
        h_src[i] = __float2half_rn(rng.uniform(-4.0f, 4.0f));
        double x = (double)__half2float(h_src[i]);
        double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        ref[i] = 0.5 * x * (1.0 + std::tanh(inner));
    }

    half *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dst, n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), n * sizeof(half), cudaMemcpyHostToDevice));

    if (es_vision_gelu_tanh_f16(d_dst, d_src, n, nullptr) != 0) ++g_failures;
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, n * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("gelu_tanh_f16", compare_f16_vs_f64(h_dst, ref), 3e-3, 1e-3);

    // In-place test
    if (es_vision_gelu_tanh_f16(d_src, d_src, n, nullptr) != 0) ++g_failures;
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_src, n * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("gelu_tanh_f16(inplace)", compare_f16_vs_f64(h_dst, ref), 3e-3, 1e-3);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
}

static void test_rope_2d() {
    Rng rng(404);
    const int seq_len = 64;
    const int num_heads = 16;
    const int head_dim = 72;
    const int half_d = head_dim / 2;
    const int total = seq_len * num_heads * head_dim;

    std::vector<half> h_q(total), h_k(total), h_q_out(total), h_k_out(total);
    std::vector<float> h_inv_freq(seq_len * half_d);
    for (auto& x : h_q) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_k) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_inv_freq) x = rng.uniform(-6.0f, 6.0f);

    std::vector<double> ref_q(total), ref_k(total);
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            int base = (s * num_heads + h) * head_dim;
            for (int j = 0; j < half_d; ++j) {
                double th = (double)h_inv_freq[s * half_d + j];
                double c = std::cos(th);
                double sn = std::sin(th);
                double q0 = (double)__half2float(h_q[base + j]);
                double q1 = (double)__half2float(h_q[base + j + half_d]);
                ref_q[base + j] = q0 * c - q1 * sn;
                ref_q[base + j + half_d] = q1 * c + q0 * sn;
                double k0 = (double)__half2float(h_k[base + j]);
                double k1 = (double)__half2float(h_k[base + j + half_d]);
                ref_k[base + j] = k0 * c - k1 * sn;
                ref_k[base + j + half_d] = k1 * c + k0 * sn;
            }
        }
    }

    half *d_q = nullptr, *d_k = nullptr;
    float* d_freq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_freq, h_inv_freq.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_freq, h_inv_freq.data(), h_inv_freq.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (es_vision_rope_2d_f16(d_q, d_k, d_freq, seq_len, num_heads, head_dim, nullptr) != 0) ++g_failures;
    CUDA_CHECK(cudaMemcpy(h_q_out.data(), d_q, total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_out.data(), d_k, total * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("rope_2d_f16(Q)", compare_f16_vs_f64(h_q_out, ref_q), 3e-3, 1e-3);
    check_err("rope_2d_f16(K)", compare_f16_vs_f64(h_k_out, ref_k), 3e-3, 1e-3);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_freq));
}

static void test_sdpa() {
    Rng rng(505);
    const int seq_len = 96;  // > SDPA_BK=32, tests multi-tile online softmax
    const int num_heads = 16;
    const int head_dim = 72;
    const int total = seq_len * num_heads * head_dim;

    std::vector<half> h_q(total), h_k(total), h_v(total), h_out(total);
    for (auto& x : h_q) x = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    for (auto& x : h_k) x = __float2half_rn(rng.uniform(-0.8f, 0.8f));
    for (auto& x : h_v) x = __float2half_rn(rng.uniform(-0.8f, 0.8f));

    std::vector<double> ref(total, 0.0);
    const double scale = 1.0 / std::sqrt((double)head_dim);
    std::vector<double> scores(seq_len);
    for (int h = 0; h < num_heads; ++h) {
        for (int qi = 0; qi < seq_len; ++qi) {
            double mx = -1e300;
            for (int kj = 0; kj < seq_len; ++kj) {
                double dot = 0.0;
                int q_off = (qi * num_heads + h) * head_dim;
                int k_off = (kj * num_heads + h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    dot += (double)__half2float(h_q[q_off + d]) * (double)__half2float(h_k[k_off + d]);
                }
                double sc = dot * scale;
                scores[kj] = sc;
                if (sc > mx) mx = sc;
            }
            double sum_exp = 0.0;
            for (int kj = 0; kj < seq_len; ++kj) {
                scores[kj] = std::exp(scores[kj] - mx);
                sum_exp += scores[kj];
            }
            int o_off = (qi * num_heads + h) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int kj = 0; kj < seq_len; ++kj) {
                    int v_off = (kj * num_heads + h) * head_dim;
                    acc += scores[kj] * (double)__half2float(h_v[v_off + d]);
                }
                ref[o_off + d] = acc / sum_exp;
            }
        }
    }

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), total * sizeof(half), cudaMemcpyHostToDevice));

    if (es_vision_sdpa_f16(d_out, d_q, d_k, d_v, seq_len, num_heads, head_dim, nullptr) != 0) ++g_failures;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("sdpa_f16(96x16x72)", compare_f16_vs_f64(h_out, ref), 3e-3, 2e-3);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));
}

static void test_bf16_to_f16() {
    Rng rng(606);
    const int n = 4096;
    std::vector<__nv_bfloat16> h_src(n);
    std::vector<half> h_dst(n);
    std::vector<double> ref(n);
    for (int i = 0; i < n; ++i) {
        float v = rng.uniform(-10.0f, 10.0f);
        h_src[i] = __float2bfloat16_rn(v);
        ref[i] = (double)__bfloat162float(h_src[i]);
    }

    __nv_bfloat16* d_src = nullptr;
    half* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dst, n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    if (es_vision_bf16_to_f16(d_dst, d_src, n, nullptr) != 0) ++g_failures;
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, n * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("bf16_to_f16", compare_f16_vs_f64(h_dst, ref), 1e-2, 1e-3);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
}

static void test_split_qkv() {
    Rng rng(707);
    const int seq_len = 40;
    const int hidden = 1152;
    const int total = seq_len * hidden;
    std::vector<half> h_qkv(seq_len * 3 * hidden);
    for (auto& x : h_qkv) x = __float2half_rn(rng.uniform(-2.0f, 2.0f));

    std::vector<double> ref_q(total), ref_k(total), ref_v(total);
    for (int s = 0; s < seq_len; ++s) {
        for (int d = 0; d < hidden; ++d) {
            ref_q[s * hidden + d] = (double)__half2float(h_qkv[s * 3 * hidden + d]);
            ref_k[s * hidden + d] = (double)__half2float(h_qkv[s * 3 * hidden + hidden + d]);
            ref_v[s * hidden + d] = (double)__half2float(h_qkv[s * 3 * hidden + 2 * hidden + d]);
        }
    }

    half *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, total * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));

    if (es_vision_split_qkv_f16(d_q, d_k, d_v, d_qkv, seq_len, hidden, nullptr) != 0) ++g_failures;
    std::vector<half> h_q(total), h_k(total), h_v(total);
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k.data(), d_k, total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v.data(), d_v, total * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("split_qkv_f16(Q)", compare_f16_vs_f64(h_q, ref_q), 0.0, 0.0);
    check_err("split_qkv_f16(K)", compare_f16_vs_f64(h_k, ref_k), 0.0, 0.0);
    check_err("split_qkv_f16(V)", compare_f16_vs_f64(h_v, ref_v), 0.0, 0.0);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
}

static void test_rope_mrope_3d() {
    Rng rng(808);
    const int n_toks = 32;
    const int n_q_heads = 16;
    const int n_kv_heads = 4;
    const int head_dim = 128;
    const int rot_dim = 64;
    const int half_rot = rot_dim / 2;
    const int sec_t = 11;
    const int sec_h = 11;
    const int sec_w = 10;
    const float rope_theta = 1000000.0f;
    const float yarn_factor = 1.5f;
    const int q_total = n_toks * n_q_heads * head_dim;
    const int k_total = n_toks * n_kv_heads * head_dim;

    std::vector<half> h_q(q_total), h_k(k_total);
    for (auto& x : h_q) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_k) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));

    // Case 1: Distinct 3D (t, h, w) positions
    std::vector<int> pos_t(n_toks), pos_h(n_toks), pos_w(n_toks);
    for (int i = 0; i < n_toks; ++i) {
        pos_t[i] = 10 + i / 8;
        pos_h[i] = 10 + (i % 8) / 2;
        pos_w[i] = 10 + (i % 2) * 3 + (i % 5);
    }

    auto compute_ref = [&](const std::vector<int>& pt, const std::vector<int>& ph,
                           const std::vector<int>& pw, float yf,
                           std::vector<double>& ref_q, std::vector<double>& ref_k) {
        ref_q.resize(q_total);
        ref_k.resize(k_total);
        for (int i = 0; i < q_total; ++i) ref_q[i] = (double)__half2float(h_q[i]);
        for (int i = 0; i < k_total; ++i) ref_k[i] = (double)__half2float(h_k[i]);
        double scale = (yf > 1.0f) ? (double)yf : 1.0;
        const double pi = 3.14159265358979323846;
        double log_base = std::log((double)rope_theta);
        double orig_f = 262144.0;
        double low_dim = std::floor(((double)rot_dim * std::log(orig_f / (32.0 * 2.0 * pi))) / (2.0 * log_base));
        double high_dim = std::ceil(((double)rot_dim * std::log(orig_f / (1.0 * 2.0 * pi))) / (2.0 * log_base));
        double max_pair = (double)(half_rot - 1);
        if (low_dim < 0.0) low_dim = 0.0;
        if (low_dim > max_pair) low_dim = max_pair;
        if (high_dim < 0.0) high_dim = 0.0;
        if (high_dim > max_pair) high_dim = max_pair;
        for (int t = 0; t < n_toks; ++t) {
            for (int d = 0; d < half_rot; ++d) {
                int p = pt[t];
                if ((d % 3) == 1 && d < 3 * sec_h) p = ph[t];
                else if ((d % 3) == 2 && d < 3 * sec_w) p = pw[t];
                double inv_freq = 1.0 / std::pow((double)rope_theta, (2.0 * d) / (double)rot_dim);
                if (scale > 1.0) {
                    double ramp = (high_dim > low_dim) ? (((double)d - low_dim) / (high_dim - low_dim)) : 1.0;
                    if (ramp < 0.0) ramp = 0.0;
                    if (ramp > 1.0) ramp = 1.0;
                    double interp = inv_freq / scale;
                    inv_freq = inv_freq * (1.0 - ramp) + interp * ramp;
                }
                double angle = (double)p * inv_freq;
                double c = std::cos(angle);
                double s = std::sin(angle);
                for (int h = 0; h < n_q_heads; ++h) {
                    int base = (t * n_q_heads + h) * head_dim;
                    double x0 = ref_q[base + d];
                    double x1 = ref_q[base + d + half_rot];
                    ref_q[base + d] = x0 * c - x1 * s;
                    ref_q[base + d + half_rot] = x1 * c + x0 * s;
                }
                for (int h = 0; h < n_kv_heads; ++h) {
                    int base = (t * n_kv_heads + h) * head_dim;
                    double x0 = ref_k[base + d];
                    double x1 = ref_k[base + d + half_rot];
                    ref_k[base + d] = x0 * c - x1 * s;
                    ref_k[base + d + half_rot] = x1 * c + x0 * s;
                }
            }
        }
    };

    std::vector<double> ref_q3d, ref_k3d;
    compute_ref(pos_t, pos_h, pos_w, yarn_factor, ref_q3d, ref_k3d);

    half *d_q = nullptr, *d_k = nullptr;
    int *d_pt = nullptr, *d_ph = nullptr, *d_pw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, k_total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pt, n_toks * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ph, n_toks * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pw, n_toks * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), k_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt, pos_t.data(), n_toks * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ph, pos_h.data(), n_toks * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, pos_w.data(), n_toks * sizeof(int), cudaMemcpyHostToDevice));

    if (es_rope_mrope_3d_yarn_f16(d_q, d_k, d_pt, d_ph, d_pw, n_toks, n_q_heads, n_kv_heads,
                                  head_dim, rot_dim, sec_t, sec_h, sec_w, rope_theta, yarn_factor,
                                  1.0f, 32.0f, 1.0f, 262144, nullptr) != 0) {
        ++g_failures;
    }
    std::vector<half> got_q(q_total), got_k(k_total);
    CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, q_total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_k.data(), d_k, k_total * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("rope_mrope_3d_f16(3D Q)", compare_f16_vs_f64(got_q, ref_q3d), 3e-3, 1e-3);
    check_err("rope_mrope_3d_f16(3D K)", compare_f16_vs_f64(got_k, ref_k3d), 3e-3, 1e-3);

    // Case 2: 1D degenerate equivalence (pos_t == pos_h == pos_w)
    std::vector<int> pos_1d(n_toks);
    for (int i = 0; i < n_toks; ++i) pos_1d[i] = i * 7 + 3;
    std::vector<double> ref_q1d(q_total), ref_k1d(k_total);
    for (int i = 0; i < q_total; ++i) ref_q1d[i] = (double)__half2float(h_q[i]);
    for (int i = 0; i < k_total; ++i) ref_k1d[i] = (double)__half2float(h_k[i]);
    for (int t = 0; t < n_toks; ++t) {
        for (int d = 0; d < half_rot; ++d) {
            double inv_freq = 1.0 / std::pow((double)rope_theta, (2.0 * d) / (double)rot_dim);
            double angle = (double)pos_1d[t] * inv_freq;
            double c = std::cos(angle);
            double s = std::sin(angle);
            for (int h = 0; h < n_q_heads; ++h) {
                int base = (t * n_q_heads + h) * head_dim;
                double x0 = ref_q1d[base + d];
                double x1 = ref_q1d[base + d + half_rot];
                ref_q1d[base + d] = x0 * c - x1 * s;
                ref_q1d[base + d + half_rot] = x1 * c + x0 * s;
            }
            for (int h = 0; h < n_kv_heads; ++h) {
                int base = (t * n_kv_heads + h) * head_dim;
                double x0 = ref_k1d[base + d];
                double x1 = ref_k1d[base + d + half_rot];
                ref_k1d[base + d] = x0 * c - x1 * s;
                ref_k1d[base + d + half_rot] = x1 * c + x0 * s;
            }
        }
    }

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), k_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt, pos_1d.data(), n_toks * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ph, pos_1d.data(), n_toks * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, pos_1d.data(), n_toks * sizeof(int), cudaMemcpyHostToDevice));

    if (es_rope_mrope_3d_yarn_f16(d_q, d_k, d_pt, d_ph, d_pw, n_toks, n_q_heads, n_kv_heads,
                                  head_dim, rot_dim, sec_t, sec_h, sec_w, rope_theta, 1.0f,
                                  1.0f, 32.0f, 1.0f, 262144, nullptr) != 0) {
        ++g_failures;
    }
    CUDA_CHECK(cudaMemcpy(got_q.data(), d_q, q_total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_k.data(), d_k, k_total * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("rope_mrope_3d_f16(1D Q)", compare_f16_vs_f64(got_q, ref_q1d), 3e-3, 1e-3);
    check_err("rope_mrope_3d_f16(1D K)", compare_f16_vs_f64(got_k, ref_k1d), 3e-3, 1e-3);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_pt));
    CUDA_CHECK(cudaFree(d_ph));
    CUDA_CHECK(cudaFree(d_pw));

    // Case 3: Qwen4-VL exact [11, 11, 10] section partition (rot_dim=64, head_dim=256)
    // with multi-frame grid_t=4 on a cudaStreamNonBlocking stream!
    {
        const int q4_toks = 48; // 4 frames x 3 x 4
        const int q4_q_heads = 8;
        const int q4_kv_heads = 2;
        const int q4_hd = 256;
        const int q4_rot = 64;
        const int q4_half = q4_rot / 2;
        const int q4_st = 11, q4_sh = 11, q4_sw = 10;
        const float q4_theta = 10000000.0f;
        const int q4_qt = q4_toks * q4_q_heads * q4_hd;
        const int q4_kt = q4_toks * q4_kv_heads * q4_hd;

        std::vector<half> q4_hq(q4_qt), q4_hk(q4_kt), q4_gq(q4_qt), q4_gk(q4_kt);
        for (auto& x : q4_hq) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));
        for (auto& x : q4_hk) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));
        std::vector<int> q4_pt(q4_toks), q4_ph(q4_toks), q4_pw(q4_toks);
        for (int i = 0; i < q4_toks; ++i) {
            q4_pt[i] = 10 + (i / 12);
            q4_ph[i] = 10 + ((i % 12) / 4);
            q4_pw[i] = 10 + (i % 4);
        }
        std::vector<double> r_q(q4_qt), r_k(q4_kt);
        for (int i = 0; i < q4_qt; ++i) r_q[i] = (double)__half2float(q4_hq[i]);
        for (int i = 0; i < q4_kt; ++i) r_k[i] = (double)__half2float(q4_hk[i]);
        for (int t = 0; t < q4_toks; ++t) {
            for (int d = 0; d < q4_half; ++d) {
                int pos = q4_pt[t];
                if ((d % 3) == 1 && d < 3 * q4_sh) pos = q4_ph[t];
                else if ((d % 3) == 2 && d < 3 * q4_sw) pos = q4_pw[t];
                double inv_freq = 1.0 / std::pow((double)q4_theta, (2.0 * d) / (double)q4_rot);
                double angle = (double)pos * inv_freq;
                double c = std::cos(angle);
                double s = std::sin(angle);
                for (int h = 0; h < q4_q_heads; ++h) {
                    int base = (t * q4_q_heads + h) * q4_hd;
                    double x0 = r_q[base + d], x1 = r_q[base + d + q4_half];
                    r_q[base + d] = x0 * c - x1 * s;
                    r_q[base + d + q4_half] = x1 * c + x0 * s;
                }
                for (int h = 0; h < q4_kv_heads; ++h) {
                    int base = (t * q4_kv_heads + h) * q4_hd;
                    double x0 = r_k[base + d], x1 = r_k[base + d + q4_half];
                    r_k[base + d] = x0 * c - x1 * s;
                    r_k[base + d + q4_half] = x1 * c + x0 * s;
                }
            }
        }
        cudaStream_t nb_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking));
        half *dq = nullptr, *dk = nullptr;
        int *dpt = nullptr, *dph = nullptr, *dpw = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, q4_qt * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dk, q4_kt * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dpt, q4_toks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dph, q4_toks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dpw, q4_toks * sizeof(int)));
        CUDA_CHECK(cudaMemcpyAsync(dq, q4_hq.data(), q4_qt * sizeof(half), cudaMemcpyHostToDevice, nb_stream));
        CUDA_CHECK(cudaMemcpyAsync(dk, q4_hk.data(), q4_kt * sizeof(half), cudaMemcpyHostToDevice, nb_stream));
        CUDA_CHECK(cudaMemcpyAsync(dpt, q4_pt.data(), q4_toks * sizeof(int), cudaMemcpyHostToDevice, nb_stream));
        CUDA_CHECK(cudaMemcpyAsync(dph, q4_ph.data(), q4_toks * sizeof(int), cudaMemcpyHostToDevice, nb_stream));
        CUDA_CHECK(cudaMemcpyAsync(dpw, q4_pw.data(), q4_toks * sizeof(int), cudaMemcpyHostToDevice, nb_stream));
        if (es_rope_mrope_3d_yarn_f16(dq, dk, dpt, dph, dpw, q4_toks, q4_q_heads, q4_kv_heads,
                                      q4_hd, q4_rot, q4_st, q4_sh, q4_sw, q4_theta, 1.0f,
                                      1.0f, 32.0f, 1.0f, 262144, nb_stream) != 0) {
            ++g_failures;
        }
        CUDA_CHECK(cudaMemcpyAsync(q4_gq.data(), dq, q4_qt * sizeof(half), cudaMemcpyDeviceToHost, nb_stream));
        CUDA_CHECK(cudaMemcpyAsync(q4_gk.data(), dk, q4_kt * sizeof(half), cudaMemcpyDeviceToHost, nb_stream));
        CUDA_CHECK(cudaStreamSynchronize(nb_stream));
        check_err("rope_mrope_3d_qwen4_11_11_10_Q", compare_f16_vs_f64(q4_gq, r_q), 3e-3, 1e-3);
        check_err("rope_mrope_3d_qwen4_11_11_10_K", compare_f16_vs_f64(q4_gk, r_k), 3e-3, 1e-3);
        CUDA_CHECK(cudaFree(dq));
        CUDA_CHECK(cudaFree(dk));
        CUDA_CHECK(cudaFree(dpt));
        CUDA_CHECK(cudaFree(dph));
        CUDA_CHECK(cudaFree(dpw));
        CUDA_CHECK(cudaStreamDestroy(nb_stream));
    }
}

static double cpu_bicubic_weight(double x) {
    double ax = std::fabs(x);
    if (ax <= 1.0) {
        return (1.5 * ax - 2.5) * ax * ax + 1.0;
    }
    if (ax < 2.0) {
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    }
    return 0.0;
}

static void cpu_resize_norm_patchify_bicubic_ref(
    const std::vector<unsigned char>& h_rgb,
    int src_h, int src_w, int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    const float mean[3], const float inv_std[3],
    std::vector<double>& ref)
{
    const int num_patches = (dst_h / patch_size) * (dst_w / patch_size);
    const int patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    ref.assign((size_t)num_patches * patch_dim, 0.0);

    const int gw_m = (dst_w / patch_size) / merge_size;
    const int ps_sq = patch_size * patch_size;
    const double scale_y = (double)src_h / (double)dst_h;
    const double scale_x = (double)src_w / (double)dst_w;
    const double filter_scale_y = (scale_y > 1.0) ? scale_y : 1.0;
    const double filter_scale_x = (scale_x > 1.0) ? scale_x : 1.0;
    const double inv_fs_y = 1.0 / filter_scale_y;
    const double inv_fs_x = 1.0 / filter_scale_x;
    int radius_y = (int)std::ceil(2.0 * filter_scale_y);
    if (radius_y > 24) radius_y = 24;
    int radius_x = (int)std::ceil(2.0 * filter_scale_x);
    if (radius_x > 24) radius_x = 24;

    for (int iy = 0; iy < dst_h; ++iy) {
        double cy = ((double)iy + 0.5) * scale_y - 0.5;
        int yc = (int)std::floor(cy);
        int y_start = (yc - radius_y > 0) ? (yc - radius_y) : 0;
        int y_end = (yc + radius_y < src_h - 1) ? (yc + radius_y) : (src_h - 1);

        for (int ix = 0; ix < dst_w; ++ix) {
            double rgb_v[3] = {0.0, 0.0, 0.0};
            if (dst_h == src_h && dst_w == src_w) {
                size_t p = ((size_t)iy * src_w + ix) * 3;
                rgb_v[0] = (double)h_rgb[p];
                rgb_v[1] = (double)h_rgb[p + 1];
                rgb_v[2] = (double)h_rgb[p + 2];
            } else {
                double cx = ((double)ix + 0.5) * scale_x - 0.5;
                int xc = (int)std::floor(cx);
                int x_start = (xc - radius_x > 0) ? (xc - radius_x) : 0;
                int x_end = (xc + radius_x < src_w - 1) ? (xc + radius_x) : (src_w - 1);

                double w_sum_x = 0.0;
                for (int sx = x_start; sx <= x_end; ++sx) {
                    w_sum_x += cpu_bicubic_weight(((double)sx - cx) * inv_fs_x);
                }
                double acc[3] = {0.0, 0.0, 0.0};
                double w_sum_y = 0.0;
                for (int sy = y_start; sy <= y_end; ++sy) {
                    double wy = cpu_bicubic_weight(((double)sy - cy) * inv_fs_y);
                    w_sum_y += wy;
                    double row[3] = {0.0, 0.0, 0.0};
                    for (int sx = x_start; sx <= x_end; ++sx) {
                        double wx = cpu_bicubic_weight(((double)sx - cx) * inv_fs_x);
                        size_t p = ((size_t)sy * src_w + sx) * 3;
                        row[0] += wx * (double)h_rgb[p];
                        row[1] += wx * (double)h_rgb[p + 1];
                        row[2] += wx * (double)h_rgb[p + 2];
                    }
                    acc[0] += wy * row[0];
                    acc[1] += wy * row[1];
                    acc[2] += wy * row[2];
                }
                double w_tot = w_sum_y * w_sum_x;
                for (int c = 0; c < 3; ++c) {
                    double v = (w_tot != 0.0) ? (acc[c] / w_tot) : 0.0;
                    if (v < 0.0) v = 0.0;
                    if (v > 255.0) v = 255.0;
                    rgb_v[c] = v;
                }
            }

            int gy = iy / patch_size;
            int py = iy - gy * patch_size;
            int gx = ix / patch_size;
            int px = ix - gx * patch_size;
            int bh = gy / merge_size;
            int mh = gy - bh * merge_size;
            int bw = gx / merge_size;
            int mw = gx - bw * merge_size;
            int row_idx = ((bh * gw_m + bw) * merge_size + mh) * merge_size + mw;
            int row_base = row_idx * patch_dim;
            int pix_in_patch = py * patch_size + px;

            for (int c = 0; c < 3; ++c) {
                double norm_v = (rgb_v[c] / 255.0 - (double)mean[c]) * (double)inv_std[c];
                int c_base = row_base + c * temporal_patch_size * ps_sq + pix_in_patch;
                for (int t = 0; t < temporal_patch_size; ++t) {
                    ref[c_base + t * ps_sq] = norm_v;
                }
            }
        }
    }
}

static void test_rope_mrope_3d_yarn_parity_and_sabotage() {
    Rng rng(1201);
    const int n_toks = 16;
    const int n_q_heads = 16;
    const int n_kv_heads = 4;
    const int head_dim = 128;
    const int rot_dim = 64;
    const int half_rot = rot_dim / 2;
    const int sec_t = 11, sec_h = 11, sec_w = 10;
    const float rope_theta = 10000000.0f;
    const float yarn_factor = 1.5f;
    const float yarn_attn_factor = 1.0f;
    const float beta_fast = 32.0f;
    const float beta_slow = 1.0f;
    const int orig_max_pos = 262144;
    const int q_total = n_toks * n_q_heads * head_dim;
    const int k_total = n_toks * n_kv_heads * head_dim;

    std::vector<half> h_q(q_total), h_k(k_total);
    for (auto& x : h_q) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));
    for (auto& x : h_k) x = __float2half_rn(rng.uniform(-1.5f, 1.5f));

    // Identical 1D positions across t/h/w spanning short and long context
    std::vector<int32_t> pos(n_toks);
    for (int i = 0; i < n_toks; ++i) {
        pos[i] = 17 + i * 16384;
    }

    half *d_q_m = nullptr, *d_k_m = nullptr;
    half *d_q_y = nullptr, *d_k_y = nullptr;
    int32_t *d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_m, q_total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_m, k_total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_y, q_total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_y, k_total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pos, n_toks * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q_m, h_q.data(), q_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_m, h_k.data(), k_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_y, h_q.data(), q_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_y, h_k.data(), k_total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), n_toks * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (es_rope_mrope_3d_yarn_f16(
            d_q_m, d_k_m, d_pos, d_pos, d_pos,
            n_toks, n_q_heads, n_kv_heads, head_dim, rot_dim,
            sec_t, sec_h, sec_w, rope_theta, yarn_factor,
            yarn_attn_factor, beta_fast, beta_slow, orig_max_pos, nullptr) != 0) {
        ++g_failures;
    }
    if (es_rope_yarn_f16(
            d_q_y, d_k_y, d_pos,
            n_toks, n_q_heads, n_kv_heads, head_dim, rot_dim,
            rope_theta, yarn_factor, yarn_attn_factor,
            beta_fast, beta_slow, orig_max_pos, nullptr) != 0) {
        ++g_failures;
    }

    std::vector<half> got_qm(q_total), got_km(k_total), got_qy(q_total), got_ky(k_total);
    CUDA_CHECK(cudaMemcpy(got_qm.data(), d_q_m, q_total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_km.data(), d_k_m, k_total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_qy.data(), d_q_y, q_total * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ky.data(), d_k_y, k_total * sizeof(half), cudaMemcpyDeviceToHost));

    double max_diff_q = 0.0;
    for (int i = 0; i < q_total; ++i) {
        double d = std::fabs((double)__half2float(got_qm[i]) - (double)__half2float(got_qy[i]));
        if (d > max_diff_q) max_diff_q = d;
    }
    double max_diff_k = 0.0;
    for (int i = 0; i < k_total; ++i) {
        double d = std::fabs((double)__half2float(got_km[i]) - (double)__half2float(got_ky[i]));
        if (d > max_diff_k) max_diff_k = d;
    }
    bool parity_ok = (max_diff_q <= 1e-4) && (max_diff_k <= 1e-4);
    std::printf("[%s] %-28s max_diff_q=%.6g max_diff_k=%.6g (tol=1e-4)\n",
                parity_ok ? "PASS" : "FAIL", "mrope_3d_yarn_vs_rope_yarn", max_diff_q, max_diff_k);
    if (!parity_ok) ++g_failures;

    // Explicit sabotage check: naive linear 1/1.5 frequency scaling MUST diverge by > 0.5
    double max_sabotage_diff = 0.0;
    for (int t = 0; t < n_toks; ++t) {
        for (int d = 0; d < half_rot; ++d) {
            double inv_freq = 1.0 / std::pow((double)rope_theta, (2.0 * d) / (double)rot_dim);
            double naive_angle = ((double)pos[t] / (double)yarn_factor) * inv_freq;
            double c = std::cos(naive_angle);
            double s = std::sin(naive_angle);
            for (int h = 0; h < n_q_heads; ++h) {
                int base = (t * n_q_heads + h) * head_dim;
                double x0 = (double)__half2float(h_q[base + d]);
                double x1 = (double)__half2float(h_q[base + d + half_rot]);
                double n0 = x0 * c - x1 * s;
                double n1 = x1 * c + x0 * s;
                double d0 = std::fabs((double)__half2float(got_qm[base + d]) - n0);
                double d1 = std::fabs((double)__half2float(got_qm[base + d + half_rot]) - n1);
                if (d0 > max_sabotage_diff) max_sabotage_diff = d0;
                if (d1 > max_sabotage_diff) max_sabotage_diff = d1;
            }
        }
    }
    bool sabotage_ok = (max_sabotage_diff > 0.5);
    std::printf("[%s] %-28s naive_linear_div=%.6g (req > 0.5)\n",
                sabotage_ok ? "PASS" : "FAIL", "mrope_3d_yarn_sabotage", max_sabotage_diff);
    if (!sabotage_ok) ++g_failures;

    CUDA_CHECK(cudaFree(d_q_m));
    CUDA_CHECK(cudaFree(d_k_m));
    CUDA_CHECK(cudaFree(d_q_y));
    CUDA_CHECK(cudaFree(d_k_y));
    CUDA_CHECK(cudaFree(d_pos));
}

static void test_resize_norm_patchify() {
    Rng rng(909);
    const int src_h = 45;
    const int src_w = 53;
    const int dst_h = 64;
    const int dst_w = 64;
    const int patch_size = 16;
    const int merge_size = 2;
    const int temporal_patch_size = 2;
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float inv_std[3] = {2.0f, 2.0f, 2.0f};

    std::vector<unsigned char> h_rgb(src_h * src_w * 3);
    for (auto& b : h_rgb) b = (unsigned char)(rng.next_u32() & 0xFFu);

    std::vector<double> ref;
    cpu_resize_norm_patchify_bicubic_ref(
        h_rgb, src_h, src_w, dst_h, dst_w,
        patch_size, merge_size, temporal_patch_size,
        mean, inv_std, ref);
    const int total = (int)ref.size();

    unsigned char* d_rgb = nullptr;
    half* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rgb, h_rgb.size()));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size(), cudaMemcpyHostToDevice));

    if (es_vision_resize_norm_patchify_f16(
            d_out, d_rgb, src_h, src_w, dst_h, dst_w,
            patch_size, merge_size, temporal_patch_size,
            mean[0], mean[1], mean[2], inv_std[0], inv_std[1], inv_std[2], nullptr) != 0) {
        ++g_failures;
    }
    std::vector<half> h_out(total);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(half), cudaMemcpyDeviceToHost));
    check_err("resize_norm_patchify(up)", compare_f16_vs_f64(h_out, ref), 1e-2, 2e-3);

    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_out));

    // Identity fast-path (64x64 -> 64x64)
    {
        std::vector<unsigned char> id_rgb(64 * 64 * 3);
        for (auto& b : id_rgb) b = (unsigned char)(rng.next_u32() & 0xFFu);
        std::vector<double> id_ref;
        cpu_resize_norm_patchify_bicubic_ref(
            id_rgb, 64, 64, 64, 64, patch_size, merge_size, temporal_patch_size,
            mean, inv_std, id_ref);
        const int id_tot = (int)id_ref.size();
        unsigned char* d_id_rgb = nullptr;
        half* d_id_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_id_rgb, id_rgb.size()));
        CUDA_CHECK(cudaMalloc(&d_id_out, id_tot * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_id_rgb, id_rgb.data(), id_rgb.size(), cudaMemcpyHostToDevice));
        if (es_vision_resize_norm_patchify_f16(
                d_id_out, d_id_rgb, 64, 64, 64, 64,
                patch_size, merge_size, temporal_patch_size,
                mean[0], mean[1], mean[2], inv_std[0], inv_std[1], inv_std[2], nullptr) != 0) {
            ++g_failures;
        }
        std::vector<half> id_got(id_tot);
        CUDA_CHECK(cudaMemcpy(id_got.data(), d_id_out, id_tot * sizeof(half), cudaMemcpyDeviceToHost));
        check_err("resize_norm_patchify(id)", compare_f16_vs_f64(id_got, id_ref), 3e-3, 1e-3);
        CUDA_CHECK(cudaFree(d_id_rgb));
        CUDA_CHECK(cudaFree(d_id_out));
    }

    // Proof 2: 1px thin white grid lines on 128x128 black background, downsampled 2x (64x64) & 4x (32x32)
    {
        const int g_src = 128;
        const int v_lines[4] = {17, 51, 89, 113};
        const int h_lines[4] = {19, 53, 91, 115};
        std::vector<unsigned char> grid_rgb(g_src * g_src * 3, 0);
        for (int li = 0; li < 4; ++li) {
            int vx = v_lines[li];
            int hy = h_lines[li];
            for (int y = 0; y < g_src; ++y) {
                size_t p = ((size_t)y * g_src + vx) * 3;
                grid_rgb[p] = 255;
                grid_rgb[p + 1] = 255;
                grid_rgb[p + 2] = 255;
            }
            for (int x = 0; x < g_src; ++x) {
                size_t p = ((size_t)hy * g_src + x) * 3;
                grid_rgb[p] = 255;
                grid_rgb[p + 1] = 255;
                grid_rgb[p + 2] = 255;
            }
        }
        const float zero_mean[3] = {0.0f, 0.0f, 0.0f};
        const float unit_istd[3] = {1.0f, 1.0f, 1.0f};

        unsigned char* d_grid = nullptr;
        CUDA_CHECK(cudaMalloc(&d_grid, grid_rgb.size()));
        CUDA_CHECK(cudaMemcpy(d_grid, grid_rgb.data(), grid_rgb.size(), cudaMemcpyHostToDevice));

        const int scales[2] = {2, 4};
        for (int si = 0; si < 2; ++si) {
            int sc = scales[si];
            int g_dst = g_src / sc;
            std::vector<double> g_ref;
            cpu_resize_norm_patchify_bicubic_ref(
                grid_rgb, g_src, g_src, g_dst, g_dst,
                patch_size, merge_size, temporal_patch_size,
                zero_mean, unit_istd, g_ref);
            const int g_tot = (int)g_ref.size();

            half* d_g_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_g_out, g_tot * sizeof(half)));
            if (es_vision_resize_norm_patchify_f16(
                    d_g_out, d_grid, g_src, g_src, g_dst, g_dst,
                    patch_size, merge_size, temporal_patch_size,
                    zero_mean[0], zero_mean[1], zero_mean[2],
                    unit_istd[0], unit_istd[1], unit_istd[2], nullptr) != 0) {
                ++g_failures;
            }
            std::vector<half> g_got(g_tot);
            CUDA_CHECK(cudaMemcpy(g_got.data(), d_g_out, g_tot * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_g_out));

            char label[64];
            std::snprintf(label, sizeof(label), "bicubic_1px_grid(%dx_ref)", sc);
            check_err(label, compare_f16_vs_f64(g_got, g_ref), 1e-2, 5e-3);

            // Verify every expected patch intersecting each 1px line carries strictly positive energy
            const int gw_m = (g_dst / patch_size) / merge_size;
            const int patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
            bool energy_ok = true;
            double min_line_peak = 1e9;
            for (int li = 0; li < 4; ++li) {
                int dx = v_lines[li] / sc;
                int gx = dx / patch_size;
                int px = dx - gx * patch_size;
                int bw = gx / merge_size;
                int mw = gx - bw * merge_size;
                double v_peak = 0.0;
                for (int iy = 0; iy < g_dst; ++iy) {
                    int gy = iy / patch_size;
                    int py = iy - gy * patch_size;
                    int bh = gy / merge_size;
                    int mh = gy - bh * merge_size;
                    int row_idx = ((bh * gw_m + bw) * merge_size + mh) * merge_size + mw;
                    double val = (double)__half2float(g_got[row_idx * patch_dim + py * patch_size + px]);
                    if (val > v_peak) v_peak = val;
                }
                if (v_peak < min_line_peak) min_line_peak = v_peak;
                if (v_peak <= 0.05) energy_ok = false;

                int dy = h_lines[li] / sc;
                int gy = dy / patch_size;
                int py = dy - gy * patch_size;
                int bh = gy / merge_size;
                int mh = gy - bh * merge_size;
                double h_peak = 0.0;
                for (int ix = 0; ix < g_dst; ++ix) {
                    int gx2 = ix / patch_size;
                    int px2 = ix - gx2 * patch_size;
                    int bw2 = gx2 / merge_size;
                    int mw2 = gx2 - bw2 * merge_size;
                    int row_idx = ((bh * gw_m + bw2) * merge_size + mh) * merge_size + mw2;
                    double val = (double)__half2float(g_got[row_idx * patch_dim + py * patch_size + px2]);
                    if (val > h_peak) h_peak = val;
                }
                if (h_peak < min_line_peak) min_line_peak = h_peak;
                if (h_peak <= 0.05) energy_ok = false;
            }
            std::snprintf(label, sizeof(label), "bicubic_1px_energy(%dx)", sc);
            std::printf("[%s] %-28s min_line_peak=%.6g (req > 0.05)\n",
                        energy_ok ? "PASS" : "FAIL", label, min_line_peak);
            if (!energy_ok) ++g_failures;
        }
        CUDA_CHECK(cudaFree(d_grid));
    }
}

int main() {
    test_layernorm();
    test_add_bias_and_residual();
    test_gelu_tanh();
    test_rope_2d();
    test_sdpa();
    test_bf16_to_f16();
    test_split_qkv();
    test_rope_mrope_3d();
    test_rope_mrope_3d_yarn_parity_and_sabotage();
    test_resize_norm_patchify();
    if (g_failures == 0) {
        std::printf("ALL VISION CUDA OPS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "VISION CUDA OPS FAILED (%d failures)\n", g_failures);
    return 1;
}
