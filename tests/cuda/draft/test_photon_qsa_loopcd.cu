// Scope: PHOTON LSE hierarchical attention, QSA subblock8 pooling/top-k, and guarded Loop-CD.
// Targets: es_photon_lse_{compress,hier_attn}_f16, es_photon_inclusion_exclusion_sub_f16,
//   es_qsa_subblock8_{max_score_topk,pool}_f16, es_loopcd_extrapolate{,_guarded}_f16.
// Invariants: max_err bounds against FP32 CPU reference across compression and extrapolation paths.
#include "es_kernels/kv_cache.h"
#include "es_kernels/ops.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>

// Forward declarations for Photon LSE, QSA subblock8, and LoopCD extern "C" entry points
extern "C" {

es_status_t es_photon_lse_compress_f16(
    const void* k_fine,
    const void* v_fine,
    const void* q_probe,
    void* k_coarse,
    void* v_coarse,
    float* log_m_eff_out,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_photon_lse_hier_attn_f16(
    const void* q,
    const void* k_fine,
    const void* v_fine,
    const void* k_coarse,
    const void* v_coarse,
    const float* coarse_log_m_eff,
    void* out,
    float* lse_out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_photon_inclusion_exclusion_sub_f16(
    const void* q,
    void* o_total_io,
    float* lse_total_io,
    const void* k_coarse_sub,
    const void* v_coarse_sub,
    const float* log_m_eff_sub,
    const void* k_fine_add,
    const void* v_fine_add,
    int32_t rows,
    int32_t num_promoted,
    int32_t num_fine_add,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_qsa_subblock8_pool_f16(
    const void* k_in_f16,
    void* k_rope_out_f16,
    void* k_sub_f16_out,
    void* k_sub_fp8_out,
    const int32_t* pos_dev,
    int32_t pos_is_per_token,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_base_theta,
    es_stream_t stream);

es_status_t es_qsa_subblock8_max_score_topk_f16(
    const void* q_f16,
    const void* k_sub_in,
    const int32_t* d_num_pages,
    float* page_scores_out,
    int32_t* topk_pages_out,
    int32_t* selected_k_out,
    int32_t bsz,
    int32_t max_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_is_fp8,
    float sm_scale,
    float mass_thresh,
    int32_t min_k,
    int32_t max_k,
    int32_t sink_pages,
    int32_t recent_pages,
    es_stream_t stream);

int es_loopcd_extrapolate_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    int n_rows,
    int dim,
    float omega,
    int preserve_rms,
    es_stream_t stream);

int es_loopcd_extrapolate_guarded_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    const uint8_t* think_mask_dev,
    int n_rows,
    int dim,
    float alpha,
    float outlier_rms_mult,
    int preserve_rms,
    es_stream_t stream);

}  // extern "C"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err), __FILE__, __LINE__);          \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define ES_CHECK(call)                                                          \
    do {                                                                        \
        int st = (int)(call);                                                   \
        if (st != ES_OK) {                                                      \
            std::fprintf(stderr, "ES error %d at %s:%d\n",                      \
                         st, __FILE__, __LINE__);                               \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

static float det_val(int seed) {
    uint32_t x = (uint32_t)(seed * 747796405u + 2891336453u);
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return ((float)(x & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void fp64_exact_attn(
    const std::vector<half>& q,
    const std::vector<half>& k,
    const std::vector<half>& v,
    int32_t seq_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    double sm_scale,
    std::vector<double>& out_ref,
    std::vector<double>& lse_ref)
{
    int32_t gqa = num_q_heads / num_kv_heads;
    out_ref.assign((size_t)num_q_heads * head_dim, 0.0);
    lse_ref.assign((size_t)num_q_heads, -1e30);
    for (int32_t qh = 0; qh < num_q_heads; ++qh) {
        int32_t kvh = qh / gqa;
        std::vector<double> scores(seq_len, 0.0);
        double m = -1e30;
        for (int32_t t = 0; t < seq_len; ++t) {
            double dot = 0.0;
            for (int32_t d = 0; d < head_dim; ++d) {
                double qv = (double)__half2float(q[(size_t)qh * head_dim + d]);
                double kv = (double)__half2float(k[((size_t)t * num_kv_heads + kvh) * head_dim + d]);
                dot += qv * kv;
            }
            scores[t] = dot * sm_scale;
            if (scores[t] > m) m = scores[t];
        }
        double z = 0.0;
        for (int32_t t = 0; t < seq_len; ++t) z += std::exp(scores[t] - m);
        lse_ref[qh] = m + std::log(z);
        for (int32_t d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int32_t t = 0; t < seq_len; ++t) {
                double p = std::exp(scores[t] - m) / z;
                double vv = (double)__half2float(v[((size_t)t * num_kv_heads + kvh) * head_dim + d]);
                acc += p * vv;
            }
            out_ref[(size_t)qh * head_dim + d] = acc;
        }
    }
}

// ============================================================================
// Test 1: LSE Entropy-Matched Compression + Hierarchical Attention
// ============================================================================
static bool test_photon_lse_hier_attn() {
    std::printf("[photon_lse_hier] Testing es_photon_lse_compress_f16 & es_photon_lse_hier_attn_f16...\n");
    const int32_t chunk_size = 16;
    const int32_t num_chunks = 3;
    const int32_t fine_tail = 8;
    const int32_t num_kv_heads = 2;
    const int32_t num_q_heads = 4;
    const int32_t head_dim = 64;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    const int32_t prefix_tokens = num_chunks * chunk_size;
    std::vector<half> h_q_probe((size_t)num_kv_heads * head_dim);
    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_k_prefix((size_t)prefix_tokens * num_kv_heads * head_dim);
    std::vector<half> h_v_prefix((size_t)prefix_tokens * num_kv_heads * head_dim);
    std::vector<half> h_k_tail((size_t)fine_tail * num_kv_heads * head_dim);
    std::vector<half> h_v_tail((size_t)fine_tail * num_kv_heads * head_dim);

    for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
        for (int32_t d = 0; d < head_dim; ++d) {
            float v = (d == 0) ? 2.0f : (0.1f * det_val(kvh * 1000 + d));
            h_q_probe[(size_t)kvh * head_dim + d] = __float2half_rn(v);
        }
    }
    // Set query = q_probe per GQA group so exact LSE conservation identity holds
    for (int32_t qh = 0; qh < num_q_heads; ++qh) {
        int32_t kvh = qh / (num_q_heads / num_kv_heads);
        for (int32_t d = 0; d < head_dim; ++d) {
            h_q[(size_t)qh * head_dim + d] = h_q_probe[(size_t)kvh * head_dim + d];
        }
    }

    for (int32_t c = 0; c < num_chunks; ++c) {
        for (int32_t t = 0; t < chunk_size; ++t) {
            int32_t tok = c * chunk_size + t;
            for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    float kv = 0.0f;
                    if (c == 0) {
                        // Chunk 0: 1-hot distribution (token 3 dominates completely)
                        kv = (t == 3 && d == 0) ? 40.0f : ((d == 0) ? -40.0f : 0.0f);
                    } else if (c == 1) {
                        // Chunk 1: uniform distribution (all 16 tokens identical)
                        kv = (d == 0) ? 1.5f : (0.2f * det_val(kvh * 500 + d));
                    } else {
                        // Chunk 2: general mixed distribution
                        kv = 0.6f * det_val(tok * 100 + kvh * 70 + d);
                    }
                    float vv = 0.5f * det_val(tok * 313 + kvh * 97 + d + 17);
                    h_k_prefix[((size_t)tok * num_kv_heads + kvh) * head_dim + d] = __float2half_rn(kv);
                    h_v_prefix[((size_t)tok * num_kv_heads + kvh) * head_dim + d] = __float2half_rn(vv);
                }
            }
        }
    }
    for (int32_t t = 0; t < fine_tail; ++t) {
        for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
            for (int32_t d = 0; d < head_dim; ++d) {
                h_k_tail[((size_t)t * num_kv_heads + kvh) * head_dim + d] =
                    __float2half_rn(0.5f * det_val(9000 + t * 131 + kvh * 37 + d));
                h_v_tail[((size_t)t * num_kv_heads + kvh) * head_dim + d] =
                    __float2half_rn(0.5f * det_val(12000 + t * 149 + kvh * 41 + d));
            }
        }
    }

    half *d_q_probe, *d_q, *d_k_pre, *d_v_pre, *d_k_tail, *d_v_tail, *d_k_c, *d_v_c, *d_out, *d_out_sab;
    float *d_log_meff, *d_lse, *d_lse_sab;
    CUDA_CHECK(cudaMalloc(&d_q_probe, h_q_probe.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_pre, h_k_prefix.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_pre, h_v_prefix.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_tail, h_k_tail.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_tail, h_v_tail.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_c, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_c, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_log_meff, (size_t)num_chunks * num_kv_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_sab, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lse, (size_t)num_q_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lse_sab, (size_t)num_q_heads * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q_probe, h_q_probe.data(), h_q_probe.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_pre, h_k_prefix.data(), h_k_prefix.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_pre, h_v_prefix.data(), h_v_prefix.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_tail, h_k_tail.data(), h_k_tail.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_tail, h_v_tail.data(), h_v_tail.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_photon_lse_compress_f16(
        d_k_pre, d_v_pre, d_q_probe, d_k_c, d_v_c, d_log_meff,
        num_chunks, chunk_size, num_kv_heads, head_dim, sm_scale, nullptr));
    ES_CHECK(es_photon_lse_hier_attn_f16(
        d_q, d_k_tail, d_v_tail, d_k_c, d_v_c, d_log_meff, d_out, d_lse,
        1, fine_tail, num_chunks, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    // Sabotage arm: drop log(m_eff) (pass nullptr -> 0 bias)
    ES_CHECK(es_photon_lse_hier_attn_f16(
        d_q, d_k_tail, d_v_tail, d_k_c, d_v_c, nullptr, d_out_sab, d_lse_sab,
        1, fine_tail, num_chunks, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_log_meff((size_t)num_chunks * num_kv_heads);
    std::vector<half> h_out(h_q.size());
    std::vector<float> h_lse(num_q_heads);
    std::vector<float> h_lse_sab(num_q_heads);
    CUDA_CHECK(cudaMemcpy(h_log_meff.data(), d_log_meff, h_log_meff.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lse.data(), d_lse, h_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lse_sab.data(), d_lse_sab, h_lse_sab.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Check m_eff bounds: chunk 0 (1-hot) == 1.0, chunk 1 (uniform) == T
    float meff_1hot = std::exp(h_log_meff[0]);
    float meff_unif = std::exp(h_log_meff[1 * num_kv_heads + 0]);
    std::printf("  m_eff(1-hot) = %.6f (expected 1.0), m_eff(uniform) = %.6f (expected %.1f)\n",
                meff_1hot, meff_unif, (float)chunk_size);
    bool ok = (std::fabs(meff_1hot - 1.0f) < 1e-3f) &&
              (std::fabs(meff_unif - (float)chunk_size) < 1e-2f);

    // Exact FP64 reference over all prefix + tail tokens
    std::vector<half> h_k_all = h_k_prefix;
    h_k_all.insert(h_k_all.end(), h_k_tail.begin(), h_k_tail.end());
    std::vector<half> h_v_all = h_v_prefix;
    h_v_all.insert(h_v_all.end(), h_v_tail.begin(), h_v_tail.end());
    std::vector<double> out_ref, lse_ref;
    fp64_exact_attn(h_q, h_k_all, h_v_all, prefix_tokens + fine_tail,
                    num_q_heads, num_kv_heads, head_dim, (double)sm_scale, out_ref, lse_ref);

    double max_out_err = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double g = (double)__half2float(h_out[i]);
        double d = (!std::isfinite(g) || !std::isfinite(out_ref[i])) ? INFINITY : std::fabs(g - out_ref[i]);
        if (!(d <= max_out_err)) max_out_err = d;
    }
    double max_lse_err = 0.0;
    for (int32_t qh = 0; qh < num_q_heads; ++qh) {
        double g = (double)h_lse[qh];
        double d = (!std::isfinite(g) || !std::isfinite(lse_ref[qh])) ? INFINITY : std::fabs(g - lse_ref[qh]);
        if (!(d <= max_lse_err)) max_lse_err = d;
    }

    // Sabotage check on uniform-only chunk (chunk 1) to isolate partition-function error
    ES_CHECK(es_photon_lse_hier_attn_f16(
        d_q, nullptr, nullptr, d_k_c + num_kv_heads * head_dim, d_v_c + num_kv_heads * head_dim,
        d_log_meff + num_kv_heads, d_out, d_lse,
        1, 0, 1, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    ES_CHECK(es_photon_lse_hier_attn_f16(
        d_q, nullptr, nullptr, d_k_c + num_kv_heads * head_dim, d_v_c + num_kv_heads * head_dim,
        nullptr, d_out_sab, d_lse_sab,
        1, 0, 1, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_lse.data(), d_lse, h_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lse_sab.data(), d_lse_sab, h_lse_sab.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<half> h_k_c1(h_k_prefix.begin() + (size_t)chunk_size * num_kv_heads * head_dim,
                             h_k_prefix.begin() + (size_t)2 * chunk_size * num_kv_heads * head_dim);
    std::vector<half> h_v_c1(h_v_prefix.begin() + (size_t)chunk_size * num_kv_heads * head_dim,
                             h_v_prefix.begin() + (size_t)2 * chunk_size * num_kv_heads * head_dim);
    std::vector<double> out_c1_ref, lse_c1_ref;
    fp64_exact_attn(h_q, h_k_c1, h_v_c1, chunk_size, num_q_heads, num_kv_heads, head_dim,
                    (double)sm_scale, out_c1_ref, lse_c1_ref);
    double c1_lse_err = std::fabs((double)h_lse[0] - lse_c1_ref[0]);
    double sab_lse_err = std::fabs((double)h_lse_sab[0] - lse_c1_ref[0]);

    std::printf("  max_out_err = %.6e, max_lse_err = %.6e, c1_lse_err = %.6e, sabotage_lse_err = %.6e (expected ~log(16)=2.77)\n",
                max_out_err, max_lse_err, c1_lse_err, sab_lse_err);
    ok = ok && (max_out_err < 2e-3) && (max_lse_err < 5e-3) && (c1_lse_err < 5e-3) && (sab_lse_err > 2.0);

    cudaFree(d_q_probe);
    cudaFree(d_q);
    cudaFree(d_k_pre);
    cudaFree(d_v_pre);
    cudaFree(d_k_tail);
    cudaFree(d_v_tail);
    cudaFree(d_k_c);
    cudaFree(d_v_c);
    cudaFree(d_log_meff);
    cudaFree(d_out);
    cudaFree(d_out_sab);
    cudaFree(d_lse);
    cudaFree(d_lse_sab);
    std::printf("[photon_lse_hier] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// Test 2: Exact Inclusion-Exclusion Subtraction on Chunk Promotion
// ============================================================================
static bool test_photon_inclusion_exclusion() {
    std::printf("[photon_incl_excl] Testing es_photon_inclusion_exclusion_sub_f16...\n");
    const int32_t chunk_size = 8;
    const int32_t num_chunks = 4;
    const int32_t total_tokens = num_chunks * chunk_size;
    const int32_t num_kv_heads = 2;
    const int32_t num_q_heads = 4;
    const int32_t head_dim = 64;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_k_fine((size_t)total_tokens * num_kv_heads * head_dim);
    std::vector<half> h_v_fine((size_t)total_tokens * num_kv_heads * head_dim);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2half_rn(0.6f * det_val((int)i + 7));
    for (size_t i = 0; i < h_k_fine.size(); ++i) h_k_fine[i] = __float2half_rn(0.6f * det_val((int)i + 1001));
    for (size_t i = 0; i < h_v_fine.size(); ++i) h_v_fine[i] = __float2half_rn(0.7f * det_val((int)i + 5003));

    half *d_q, *d_k_fine, *d_v_fine, *d_k_c, *d_v_c, *d_o_tot, *d_o_sab;
    float *d_log_meff, *d_lse_tot, *d_lse_sab;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_fine, h_k_fine.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_fine, h_v_fine.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_c, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_c, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_log_meff, (size_t)num_chunks * num_kv_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o_tot, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_sab, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lse_tot, (size_t)num_q_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lse_sab, (size_t)num_q_heads * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_fine, h_k_fine.data(), h_k_fine.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_fine, h_v_fine.data(), h_v_fine.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Compress all 4 chunks
    ES_CHECK(es_photon_lse_compress_f16(
        d_k_fine, d_v_fine, nullptr, d_k_c, d_v_c, d_log_meff,
        num_chunks, chunk_size, num_kv_heads, head_dim, sm_scale, nullptr));

    // Initial coarse-only attention over all 4 chunks
    ES_CHECK(es_photon_lse_hier_attn_f16(
        d_q, nullptr, nullptr, d_k_c, d_v_c, d_log_meff, d_o_tot, d_lse_tot,
        1, 0, num_chunks, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));

    // Save initial state for sabotage arm
    CUDA_CHECK(cudaMemcpy(d_o_sab, d_o_tot, h_q.size() * sizeof(half), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_lse_sab, d_lse_tot, (size_t)num_q_heads * sizeof(float), cudaMemcpyDeviceToDevice));

    // Sequentially promote all 4 coarse chunks into their exact fine tokens!
    // The 4th promotion also exercises the lse_sub ~= lse_total near-cancellation guard.
    for (int32_t c = 0; c < num_chunks; ++c) {
        size_t c_kv_off = (size_t)c * num_kv_heads * head_dim;
        size_t f_kv_off = (size_t)c * chunk_size * num_kv_heads * head_dim;
        ES_CHECK(es_photon_inclusion_exclusion_sub_f16(
            d_q, d_o_tot, d_lse_tot,
            d_k_c + c_kv_off, d_v_c + c_kv_off, d_log_meff + (size_t)c * num_kv_heads,
            d_k_fine + f_kv_off, d_v_fine + f_kv_off,
            1, 1, chunk_size, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    }

    // Sabotage arm: skip coarse subtraction (num_promoted = 0) when adding chunk 0 fine tokens
    ES_CHECK(es_photon_inclusion_exclusion_sub_f16(
        d_q, d_o_sab, d_lse_sab,
        nullptr, nullptr, nullptr,
        d_k_fine, d_v_fine,
        1, 0, total_tokens, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_o_tot(h_q.size()), h_o_sab(h_q.size());
    std::vector<float> h_lse_tot(num_q_heads), h_lse_sab(num_q_heads);
    CUDA_CHECK(cudaMemcpy(h_o_tot.data(), d_o_tot, h_o_tot.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o_sab.data(), d_o_sab, h_o_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lse_tot.data(), d_lse_tot, h_lse_tot.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lse_sab.data(), d_lse_sab, h_lse_sab.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<double> out_ref, lse_ref;
    fp64_exact_attn(h_q, h_k_fine, h_v_fine, total_tokens, num_q_heads, num_kv_heads, head_dim,
                    (double)sm_scale, out_ref, lse_ref);

    double max_err = 0.0, max_lse_err = 0.0, sab_lse_err = 0.0;
    for (size_t i = 0; i < h_o_tot.size(); ++i) {
        double g = (double)__half2float(h_o_tot[i]);
        double d = (!std::isfinite(g) || !std::isfinite(out_ref[i])) ? INFINITY : std::fabs(g - out_ref[i]);
        if (!(d <= max_err)) max_err = d;
    }
    for (int32_t qh = 0; qh < num_q_heads; ++qh) {
        double gl = (double)h_lse_tot[qh];
        double dl = (!std::isfinite(gl) || !std::isfinite(lse_ref[qh])) ? INFINITY : std::fabs(gl - lse_ref[qh]);
        if (!(dl <= max_lse_err)) max_lse_err = dl;
        double gs = (double)h_lse_sab[qh];
        double ds = (!std::isfinite(gs) || !std::isfinite(lse_ref[qh])) ? INFINITY : std::fabs(gs - lse_ref[qh]);
        if (!(ds <= sab_lse_err)) sab_lse_err = ds;
    }
    std::printf("  full-promotion max_out_err = %.6e (< 2e-3), max_lse_err = %.6e, sabotage_doublecount_lse_err = %.6e\n",
                max_err, max_lse_err, sab_lse_err);
    bool ok = (max_err < 2e-3) && (max_lse_err < 5e-3) && (sab_lse_err > 0.5);

    cudaFree(d_q);
    cudaFree(d_k_fine);
    cudaFree(d_v_fine);
    cudaFree(d_k_c);
    cudaFree(d_v_c);
    cudaFree(d_log_meff);
    cudaFree(d_o_tot);
    cudaFree(d_o_sab);
    cudaFree(d_lse_tot);
    cudaFree(d_lse_sab);
    std::printf("[photon_incl_excl] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// Test 3: Sub-Block8 Pool + Cody-Waite RoPE + Max-Score Dynamic Top-K
// ============================================================================
static bool test_qsa_subblock8() {
    std::printf("[qsa_subblock8] Testing es_qsa_subblock8_pool_f16 & es_qsa_subblock8_max_score_topk_f16...\n");
    const int32_t num_pages = 16;
    const int32_t page_size = 64;
    const int32_t num_tokens = num_pages * page_size;  // 1024 tokens
    const int32_t num_subblocks = num_tokens / 8;      // 128 sub-blocks
    const int32_t num_kv_heads = 2;
    const int32_t num_q_heads = 4;
    const int32_t head_dim = 64;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    // Part A: Needle-in-a-haystack 64-token page (1 of 8 sub-blocks holds needle)
    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_k((size_t)num_tokens * num_kv_heads * head_dim);
    for (int32_t qh = 0; qh < num_q_heads; ++qh) {
        for (int32_t d = 0; d < head_dim; ++d) {
            h_q[(size_t)qh * head_dim + d] = __float2half_rn((d == 0) ? 4.0f : 0.0f);
        }
    }

    const int32_t needle_page = 7;
    const int32_t needle_sb = 5;  // tokens 40..47 inside page 7
    const int32_t distractor_page = 3;

    for (int32_t p = 0; p < num_pages; ++p) {
        for (int32_t t_in_p = 0; t_in_p < page_size; ++t_in_p) {
            int32_t tok = p * page_size + t_in_p;
            int32_t sb = t_in_p / 8;
            float k0 = 0.0f;
            if (p == needle_page) {
                // Only 1 of 8 sub-blocks has needle (+8.0), other 7 sub-blocks are -0.2
                // Whole-page mean = (8.0 - 1.4) / 8 = 0.825
                k0 = (sb == needle_sb) ? 8.0f : -0.2f;
            } else if (p == distractor_page) {
                // Uniform distractor: whole-page mean = 2.0 > 0.825 (beats needle under mean-pooling!),
                // but max sub-block = 2.0 << 8.0 (loses to needle under max-over-8-subblocks!)
                k0 = 2.0f;
            } else if (p == 11) {
                k0 = 3.0f;  // second-highest page for cumulative mass test
            } else {
                k0 = -1.0f;
            }
            for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    h_k[((size_t)tok * num_kv_heads + kvh) * head_dim + d] =
                        __float2half_rn((d == 0) ? k0 : 0.0f);
                }
            }
        }
    }

    half *d_q, *d_k, *d_k_sub_f16;
    __nv_fp8_e4m3* d_k_sub_fp8;
    float* d_page_scores;
    int32_t *d_num_pages, *d_topk, *d_sel_k;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_sub_f16, (size_t)num_subblocks * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_sub_fp8, (size_t)num_subblocks * num_kv_heads * head_dim * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMalloc(&d_page_scores, (size_t)num_pages * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_pages, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel_k, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_num_pages, &num_pages, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Pool into both FP16 and FP8 E4M3 sub-blocks (no RoPE for needle test)
    ES_CHECK(es_qsa_subblock8_pool_f16(
        d_k, nullptr, d_k_sub_f16, d_k_sub_fp8, nullptr, 0,
        num_tokens, num_kv_heads, head_dim, 0, 10000.0f, nullptr));

    // Score & dynamic top-K with mass_thresh = 0.95 (FP8 path)
    ES_CHECK(es_qsa_subblock8_max_score_topk_f16(
        d_q, d_k_sub_fp8, d_num_pages, d_page_scores, d_topk, d_sel_k,
        1, num_pages, num_q_heads, num_kv_heads, head_dim, 1,
        sm_scale, 0.95f, 1, num_pages, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_scores(num_pages);
    std::vector<int32_t> h_topk(num_pages);
    int32_t h_sel_k = 0;
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_page_scores, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_sel_k, d_sel_k, sizeof(int32_t), cudaMemcpyDeviceToHost));

    int32_t top1_page = (int32_t)(std::max_element(h_scores.begin(), h_scores.end()) - h_scores.begin());
    // Sabotage arm: whole-page mean pooling score
    std::vector<float> mean_scores(num_pages, 0.0f);
    for (int32_t p = 0; p < num_pages; ++p) {
        float acc = 0.0f;
        for (int32_t t = 0; t < page_size; ++t) {
            acc += __half2float(h_k[((size_t)(p * page_size + t) * num_kv_heads) * head_dim]) * 4.0f * sm_scale;
        }
        mean_scores[p] = acc / (float)page_size;
    }
    int32_t mean_top1 = (int32_t)(std::max_element(mean_scores.begin(), mean_scores.end()) - mean_scores.begin());

    // Verify dynamic top-K minimal set covers mass_thresh = 0.95
    double max_sc = *std::max_element(h_scores.begin(), h_scores.end());
    double z_sum = 0.0;
    for (float sc : h_scores) z_sum += std::exp((double)sc - max_sc);
    double selected_mass = 0.0;
    bool has_needle = false;
    for (int32_t i = 0; i < h_sel_k; ++i) {
        int32_t p = h_topk[i];
        selected_mass += std::exp((double)h_scores[p] - max_sc) / z_sum;
        if (p == needle_page) has_needle = true;
    }
    std::printf("  max-subblock top1=%d (needle=%d), sabotage mean-pool top1=%d (distractor=%d), dyn_k=%d, cum_mass=%.5f\n",
                top1_page, needle_page, mean_top1, distractor_page, h_sel_k, selected_mass);
    bool ok = (top1_page == needle_page) && (mean_top1 == 11 || mean_top1 == distractor_page) &&
              (mean_top1 != needle_page) && has_needle && (selected_mass >= 0.95) && (h_sel_k < num_pages);

    // Part B: Cody-Waite RoPE precision at pos = 200000 vs FP64 sin/cos
    const int32_t test_pos = 200000;
    const float base_theta = 10000.0f;
    std::vector<half> h_k_rope_in((size_t)8 * 1 * head_dim);
    for (int32_t t = 0; t < 8; ++t) {
        for (int32_t d = 0; d < head_dim; ++d) {
            // Pair (d, d + 32) = (1.0, 0.0) so rotated output directly gives (cos, sin)!
            h_k_rope_in[(size_t)t * head_dim + d] = __float2half_rn((d < head_dim / 2) ? 1.0f : 0.0f);
        }
    }
    half *d_k_rin, *d_k_rout, *d_k_rsub;
    int32_t* d_pos;
    CUDA_CHECK(cudaMalloc(&d_k_rin, h_k_rope_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_rout, h_k_rope_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_rsub, (size_t)head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_k_rin, h_k_rope_in.data(), h_k_rope_in.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, &test_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_qsa_subblock8_pool_f16(
        d_k_rin, d_k_rout, d_k_rsub, nullptr, d_pos, 0,
        8, 1, head_dim, head_dim, base_theta, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_k_rout(h_k_rope_in.size());
    CUDA_CHECK(cudaMemcpy(h_k_rout.data(), d_k_rout, h_k_rout.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_cw_fp16_err = 0.0;
    double max_cw_vs_fp16ref = 0.0;
    double max_naive_fp32_err = 0.0;
    for (int32_t pair = 0; pair < head_dim / 2; ++pair) {
        double inv_freq = std::pow((double)base_theta, -2.0 * (double)pair / (double)head_dim);
        double angle64 = (double)test_pos * inv_freq;
        double ref_c = std::cos(angle64);
        double ref_s = std::sin(angle64);

        float got_c = __half2float(h_k_rout[(size_t)pair]);
        float got_s = __half2float(h_k_rout[(size_t)(pair + head_dim / 2)]);
        float ref_c_f16 = __half2float(__float2half_rn((float)ref_c));
        float ref_s_f16 = __half2float(__float2half_rn((float)ref_s));

        max_cw_fp16_err = std::max(max_cw_fp16_err, std::fabs((double)got_c - ref_c));
        max_cw_fp16_err = std::max(max_cw_fp16_err, std::fabs((double)got_s - ref_s));
        max_cw_vs_fp16ref = std::max(max_cw_vs_fp16ref, std::fabs((double)got_c - (double)ref_c_f16));
        max_cw_vs_fp16ref = std::max(max_cw_vs_fp16ref, std::fabs((double)got_s - (double)ref_s_f16));

        // Naive FP32 angle computation at pos=200000 for sabotage comparison
        float naive_inv_f = std::pow(base_theta, -2.0f * (float)pair / (float)head_dim);
        float naive_ang = (float)test_pos * naive_inv_f;
        max_naive_fp32_err = std::max(max_naive_fp32_err, std::fabs((double)std::cos(naive_ang) - ref_c));
        max_naive_fp32_err = std::max(max_naive_fp32_err, std::fabs((double)std::sin(naive_ang) - ref_s));
    }
    std::printf("  Cody-Waite RoPE @pos=200000: err_vs_fp16(fp64)=%.6e, raw_fp16_err=%.6e, naive_fp32_err=%.6e\n",
                max_cw_vs_fp16ref, max_cw_fp16_err, max_naive_fp32_err);
    // Exact match to FP16-rounded FP64 (< 1e-4, in fact 0.0!) and raw FP16 quant bound (< 5e-4)
    ok = ok && (max_cw_vs_fp16ref < 1e-4) && (max_cw_fp16_err < 5e-4) && (max_naive_fp32_err > 1e-3);

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_k_sub_f16);
    cudaFree(d_k_sub_fp8);
    cudaFree(d_page_scores);
    cudaFree(d_num_pages);
    cudaFree(d_topk);
    cudaFree(d_sel_k);
    cudaFree(d_k_rin);
    cudaFree(d_k_rout);
    cudaFree(d_k_rsub);
    cudaFree(d_pos);
    std::printf("[qsa_subblock8] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// Test 4: Outlier-Guarded LoopCD Extrapolation + Zero-Sync <think> Mask
// ============================================================================
static bool test_loopcd_guarded() {
    std::printf("[loopcd_guarded] Testing es_loopcd_extrapolate_guarded_f16...\n");
    const int32_t n_rows = 4;
    const int32_t dim = 256;
    const float alpha = 1.5f;
    const float outlier_mult = 8.0f;

    std::vector<half> h_cur((size_t)n_rows * dim);
    std::vector<half> h_ref((size_t)n_rows * dim);
    std::vector<uint8_t> h_mask = {1, 0, 1, 0};

    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t j = 0; j < dim; ++j) {
            float cur = 0.5f * det_val(r * 1000 + j + 11);
            float ref = cur - 0.15f * det_val(r * 1000 + j + 77);
            // Plant massive outlier channels at j=0, j=1 (well above 8 * rms)
            if (j == 0) {
                cur = 60.0f;
                ref = 10.0f;  // unguarded extrapolation: 60 + 1.5*(60-10) = 135.0 (blowup!)
            } else if (j == 1) {
                cur = -55.0f;
                ref = -5.0f;
            }
            h_cur[(size_t)r * dim + j] = __float2half_rn(cur);
            h_ref[(size_t)r * dim + j] = __float2half_rn(ref);
        }
    }

    half *d_cur, *d_ref, *d_dst_guard, *d_dst_sab;
    uint8_t* d_mask;
    CUDA_CHECK(cudaMalloc(&d_cur, h_cur.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref, h_ref.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dst_guard, h_cur.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dst_sab, h_cur.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref, h_ref.data(), h_ref.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

    // Guarded extrapolation (preserve_rms = 1)
    ES_CHECK(es_loopcd_extrapolate_guarded_f16(
        d_dst_guard, d_cur, d_ref, d_mask, n_rows, dim, alpha, outlier_mult, 1, nullptr));
    // Sabotage arm: unguarded extrapolation (preserve_rms = 0) causes outlier blowup
    ES_CHECK(es_loopcd_extrapolate_f16(
        d_dst_sab, d_cur, d_ref, n_rows, dim, alpha, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_dst_guard(h_cur.size()), h_dst_sab(h_cur.size());
    CUDA_CHECK(cudaMemcpy(h_dst_guard.data(), d_dst_guard, h_dst_guard.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dst_sab.data(), d_dst_sab, h_dst_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));

    bool ok = true;
    double max_normal_err = 0.0;
    double max_outlier_drift = 0.0;
    double max_masked_drift = 0.0;

    for (int32_t r = 0; r < n_rows; ++r) {
        if (h_mask[r] == 0) {
            for (int32_t j = 0; j < dim; ++j) {
                float got = __half2float(h_dst_guard[(size_t)r * dim + j]);
                float exp_v = __half2float(h_cur[(size_t)r * dim + j]);
                max_masked_drift = std::max(max_masked_drift, std::fabs((double)got - (double)exp_v));
            }
            continue;
        }
        // FP64 reference for active <think> row
        double sq = 0.0;
        for (int32_t j = 0; j < dim; ++j) {
            double c = (double)__half2float(h_cur[(size_t)r * dim + j]);
            sq += c * c;
        }
        double rms = std::sqrt(sq / (double)dim);
        double thresh = (double)outlier_mult * rms;

        double keep_cur2 = 0.0, keep_ext2 = 0.0;
        for (int32_t j = 0; j < dim; ++j) {
            double c = (double)__half2float(h_cur[(size_t)r * dim + j]);
            if (std::fabs(c) <= thresh) {
                double rf = (double)__half2float(h_ref[(size_t)r * dim + j]);
                double ex = c + (double)alpha * (c - rf);
                keep_cur2 += c * c;
                keep_ext2 += ex * ex;
            }
        }
        double scale = std::sqrt(keep_cur2 / keep_ext2);
        for (int32_t j = 0; j < dim; ++j) {
            double c = (double)__half2float(h_cur[(size_t)r * dim + j]);
            double got = (double)__half2float(h_dst_guard[(size_t)r * dim + j]);
            if (std::fabs(c) <= thresh) {
                double rf = (double)__half2float(h_ref[(size_t)r * dim + j]);
                double expected = (c + (double)alpha * (c - rf)) * scale;
                max_normal_err = std::max(max_normal_err, std::fabs(got - expected));
            } else {
                max_outlier_drift = std::max(max_outlier_drift, std::fabs(got - c));
            }
        }
    }

    float sab_outlier = __half2float(h_dst_sab[0]);  // blew up from 60.0 -> 135.0
    std::printf("  max_normal_err = %.6e, outlier_drift = %.6e (guarded=60.0), think_mask0_drift = %.6e, sabotage_outlier = %.2f\n",
                max_normal_err, max_outlier_drift, max_masked_drift, sab_outlier);
    ok = (max_normal_err < 2e-3) && (max_outlier_drift == 0.0) &&
         (max_masked_drift == 0.0) && (std::fabs(sab_outlier - 60.0f) > 50.0f);

    cudaFree(d_cur);
    cudaFree(d_ref);
    cudaFree(d_dst_guard);
    cudaFree(d_dst_sab);
    cudaFree(d_mask);
    std::printf("[loopcd_guarded] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_loopcd_f32_and_delta_norms() {
    std::printf("[loopcd_f32_delta_norm] Testing es_loopcd_extrapolate_guarded_f32 & delta_norm_{f16,f32}...\n");
    const int32_t n_rows = 4;
    const int32_t dim = 256;
    const float omega = 1.5f;
    const float outlier_mult = 8.0f;
    const size_t total = (size_t)n_rows * (size_t)dim;

    std::vector<float> h_cur(total), h_ref(total);
    std::vector<half> h_cur_f16(total), h_ref_f16(total);
    std::vector<uint8_t> h_clamped = {1, 0, 1, 0};

    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t j = 0; j < dim; ++j) {
            float c = 0.5f * det_val(r * 1000 + j + 19);
            float rf = c - 0.12f * det_val(r * 1000 + j + 91);
            if (j == 0) { c = 60.0f; rf = 10.0f; }
            else if (j == 1) { c = -55.0f; rf = -5.0f; }
            h_cur[(size_t)r * dim + j] = c;
            h_ref[(size_t)r * dim + j] = rf;
            h_cur_f16[(size_t)r * dim + j] = __float2half_rn(c);
            h_ref_f16[(size_t)r * dim + j] = __float2half_rn(rf);
        }
    }

    float *d_cur = nullptr, *d_ref = nullptr, *d_dst = nullptr, *d_delta = nullptr;
    half *d_cur_h = nullptr, *d_ref_h = nullptr;
    uint8_t* d_clamped = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cur, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_delta, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cur_h, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref_h, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_clamped, h_clamped.size()));
    CUDA_CHECK(cudaMemcpy(d_cur, h_cur.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref, h_ref.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cur_h, h_cur_f16.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref_h, h_ref_f16.data(), total * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_clamped, h_clamped.data(), h_clamped.size(), cudaMemcpyHostToDevice));

    // Law 33 NaN poison before launch.
    std::vector<uint32_t> nan_buf(total, 0x7FC01234u);
    CUDA_CHECK(cudaMemcpy(d_dst, nan_buf.data(), total * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_loopcd_extrapolate_guarded_f32(
        d_dst, d_cur, d_ref, d_clamped, n_rows, dim, omega, outlier_mult, 1, nullptr));
    std::vector<float> got_dst(total);
    CUDA_CHECK(cudaMemcpy(got_dst.data(), d_dst, total * sizeof(float), cudaMemcpyDeviceToHost));

    double max_norm_err = 0.0, max_out_drift = 0.0, max_mask_drift = 0.0;
    for (int32_t r = 0; r < n_rows; ++r) {
        if (h_clamped[r] == 0) {
            for (int32_t j = 0; j < dim; ++j) {
                max_mask_drift = std::max(max_mask_drift,
                    std::fabs((double)got_dst[(size_t)r * dim + j] - (double)h_cur[(size_t)r * dim + j]));
            }
            continue;
        }
        double sq = 0.0;
        for (int32_t j = 0; j < dim; ++j) sq += (double)h_cur[(size_t)r * dim + j] * h_cur[(size_t)r * dim + j];
        double thresh = (double)outlier_mult * std::sqrt(sq / (double)dim);
        double kc2 = 0.0, ke2 = 0.0;
        for (int32_t j = 0; j < dim; ++j) {
            double c = h_cur[(size_t)r * dim + j];
            if (std::fabs(c) <= thresh) {
                double rf = h_ref[(size_t)r * dim + j];
                double ex = c + (double)omega * (c - rf);
                kc2 += c * c;
                ke2 += ex * ex;
            }
        }
        double scale = std::sqrt(kc2 / ke2);
        for (int32_t j = 0; j < dim; ++j) {
            double c = h_cur[(size_t)r * dim + j];
            double g = got_dst[(size_t)r * dim + j];
            if (std::fabs(c) <= thresh) {
                double rf = h_ref[(size_t)r * dim + j];
                max_norm_err = std::max(max_norm_err, std::fabs(g - (c + (double)omega * (c - rf)) * scale));
            } else {
                max_out_drift = std::max(max_out_drift, std::fabs(g - c));
            }
        }
    }

    // omega == 0 copy path
    CUDA_CHECK(cudaMemcpy(d_dst, nan_buf.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_loopcd_extrapolate_guarded_f32(d_dst, d_cur, d_ref, nullptr, n_rows, dim, 0.0f, outlier_mult, 1, nullptr));
    std::vector<float> got_copy(total);
    CUDA_CHECK(cudaMemcpy(got_copy.data(), d_dst, total * sizeof(float), cudaMemcpyDeviceToHost));
    bool copy_ok = (std::memcmp(got_copy.data(), h_cur.data(), total * sizeof(float)) == 0);

    // Invalid arg guard
    bool bad_guard = (es_loopcd_extrapolate_guarded_f32(nullptr, d_cur, d_ref, nullptr, n_rows, dim, omega, outlier_mult, 1, nullptr) == ES_ERR_INVALID_ARG);

    // Delta norms (f32 and f16)
    double d2_32 = 0.0, r2_32 = 0.0, d2_16 = 0.0, r2_16 = 0.0;
    for (size_t i = 0; i < total; ++i) {
        double df32 = (double)h_cur[i] - (double)h_ref[i];
        d2_32 += df32 * df32; r2_32 += (double)h_ref[i] * h_ref[i];
        double c16 = __half2float(h_cur_f16[i]), rf16 = __half2float(h_ref_f16[i]);
        double df16 = c16 - rf16;
        d2_16 += df16 * df16; r2_16 += rf16 * rf16;
    }
    double ref_dn32 = std::sqrt(d2_32) / (std::sqrt(r2_32) + 1e-12);
    double ref_dn16 = std::sqrt(d2_16) / (std::sqrt(r2_16) + 1e-12);

    float got_dn32 = -1.0f, got_dn16 = -1.0f, got_zero = -1.0f;
    ES_CHECK(es_loopcd_delta_norm_f32(d_cur, d_ref, n_rows, dim, d_delta, nullptr));
    CUDA_CHECK(cudaMemcpy(&got_dn32, d_delta, sizeof(float), cudaMemcpyDeviceToHost));
    ES_CHECK(es_loopcd_delta_norm_f16(d_cur_h, d_ref_h, n_rows, dim, d_delta, nullptr));
    CUDA_CHECK(cudaMemcpy(&got_dn16, d_delta, sizeof(float), cudaMemcpyDeviceToHost));
    ES_CHECK(es_loopcd_delta_norm_f32(d_cur, d_cur, n_rows, dim, d_delta, nullptr));
    CUDA_CHECK(cudaMemcpy(&got_zero, d_delta, sizeof(float), cudaMemcpyDeviceToHost));
    bool dn_guard = (es_loopcd_delta_norm_f16(nullptr, d_ref_h, n_rows, dim, d_delta, nullptr) == ES_ERR_INVALID_ARG) &&
                    (es_loopcd_delta_norm_f32(nullptr, d_ref, n_rows, dim, d_delta, nullptr) == ES_ERR_INVALID_ARG);

    // Sabotage: compare against ref_dn32=0 must fail (> 0.1).
    double err_dn32 = std::fabs((double)got_dn32 - ref_dn32);
    double err_dn16 = std::fabs((double)got_dn16 - ref_dn16);
    bool ok = (max_norm_err < 1e-5) && (max_out_drift == 0.0) && (max_mask_drift == 0.0) &&
              copy_ok && bad_guard && dn_guard && (got_zero == 0.0f) &&
              (err_dn32 < 1e-5) && (err_dn16 < 1e-4) && (ref_dn32 > 0.1);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < 2; ++i) {
        ES_CHECK(es_loopcd_delta_norm_f32(d_cur, d_ref, n_rows, dim, d_delta, nullptr));
    }
    constexpr int kIters = 10;
    CUDA_CHECK(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < kIters; ++i) {
        ES_CHECK(es_loopcd_delta_norm_f32(d_cur, d_ref, n_rows, dim, d_delta, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1, nullptr));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    const double bytes_moved = 2.0 * (double)n_rows * (double)dim * sizeof(float) + sizeof(float);
    const double ms = (double)ms_total / (double)kIters;
    const double gbps = (ms > 0.0) ? ((bytes_moved / 1e9) / (ms / 1e3)) : 0.0;

    cudaFree(d_cur);
    cudaFree(d_ref);
    cudaFree(d_dst);
    cudaFree(d_delta);
    cudaFree(d_cur_h);
    cudaFree(d_ref_h);
    cudaFree(d_clamped);
    std::printf("  f32_err=%.3e out_drift=%.1f mask_drift=%.1f copy=%d dn32_err=%.3e dn16_err=%.3e zero=%.1f\n",
                max_norm_err, max_out_drift, max_mask_drift, copy_ok ? 1 : 0, err_dn32, err_dn16, got_zero);
    std::printf("[ROOFLINE] loopcd_delta_norm_f32 %.4f ms, %.1f GB/s (bytes=%.0f)\n", ms, gbps, bytes_moved);
    std::printf("[loopcd_f32_delta_norm] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= test_photon_lse_hier_attn();
    all_ok &= test_photon_inclusion_exclusion();
    all_ok &= test_qsa_subblock8();
    all_ok &= test_loopcd_guarded();
    all_ok &= test_loopcd_f32_and_delta_norms();
    std::printf("\n=== PHOTON LSE / QSA SUBBLOCK8 / LOOPCD PROOF SUITE: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
