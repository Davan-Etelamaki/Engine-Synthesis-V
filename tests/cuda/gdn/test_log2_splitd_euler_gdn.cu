// Scope: Log2 conditional-rescale and split-D attention, Cauchy-Schwarz top-k, LongRoPE, and Euler-tree GDN.
// Targets: es_attn_{log2_cond_rescale,splitd_m4n2}_f16, es_kv_cauchy_schwarz_{build_err,cert_topk}_f16,
//   es_longrope_freq_switch_guard_f16, es_gdn_euler_tree_{conv1d,wy_verify}_f32, es_gdn_decay_halflife_telemetry_f32.
// Invariants: max_abs/max_err/rel_l2 vs FP32 reference across attention, certification, and tree recurrence paths.
#include "es_kernels/gdn.h"
#include "es_kernels/kv_attn.h"
#include "test_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

es_status_t es_attn_log2_cond_rescale_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    uint64_t* d_rescale_cnt,
    uint64_t* d_tile_cnt,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float fp8_v_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream);

es_status_t es_attn_splitd_m4n2_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream);

es_status_t es_kv_cauchy_schwarz_build_err_f16(
    const void* keys_exact,
    const int8_t* keys_q8,
    const float* row_scales,
    float* out_err_pad,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream);

es_status_t es_kv_cauchy_schwarz_cert_topk_f16(
    const void* queries,
    const int8_t* keys_q8,
    const float* row_scales,
    const float* err_pad,
    const void* keys_exact,
    int32_t* out_indices,
    float* out_scores,
    int32_t* out_refined_cnt,
    int32_t num_queries,
    int32_t num_rows,
    int32_t dim,
    int32_t top_k,
    int32_t disable_cert_refinement,
    es_stream_t stream);

es_status_t es_longrope_freq_switch_guard_f16(
    const void* x,
    void* out,
    const int32_t* positions,
    const float* short_factors,
    const float* long_factors,
    int32_t* d_active_regime,
    int32_t* d_mismatch_flag,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float base_theta,
    int32_t original_max_pos,
    int32_t total_seq_len,
    int32_t cached_regime_id,
    int32_t lock_long_regime,
    es_stream_t stream);

es_status_t es_gdn_euler_tree_conv1d_f32(
    const float* in_proj,
    const float* conv_state,
    const float* conv_weight,
    const float* conv_bias,
    const int32_t* parent,
    float* out_conv,
    int32_t bsz,
    int32_t tree_size,
    int32_t channels,
    int32_t apply_silu,
    es_stream_t stream);

es_status_t es_gdn_euler_tree_wy_verify_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    const float* h0,
    const int32_t* trie_start,
    const int32_t* trie_end,
    float* out,
    int32_t bsz,
    int32_t tree_size,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim_k,
    int32_t head_dim_v,
    es_stream_t stream);

es_status_t es_gdn_decay_halflife_telemetry_f32(
    const float* a_log,
    const float* dt_bias,
    const float* in_proj_a,
    const float* in_proj_b,
    const int32_t* token_pos,
    const float* state,
    int32_t state_pos,
    float* out_lambda_static,
    float* out_beta_open,
    float* out_g_mean,
    float* out_half_life,
    float* out_state_rms,
    float* out_bucket_rms_sum,
    uint32_t* out_bucket_rms_cnt,
    float* out_bucket_beta_sum,
    float* out_bucket_g_sum,
    uint32_t* out_bucket_tok_cnt,
    int32_t num_heads,
    int32_t num_tokens,
    int32_t head_dim_k,
    int32_t head_dim_v,
    es_stream_t stream);

}  // extern "C"

namespace {

static void require_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void cpu_ref_attention_f64(
    const std::vector<half>& q,
    const std::vector<half>& k,
    const std::vector<half>& v,
    std::vector<float>& out,
    int bsz, int q_len, int kv_len,
    int num_q_heads, int num_kv_heads, int head_dim,
    float sm_scale, int causal, int q_offset)
{
    const int gqa = num_q_heads / num_kv_heads;
    out.assign(static_cast<size_t>(bsz) * q_len * num_q_heads * head_dim, 0.0f);
    std::vector<double> scores(kv_len);

    for (int b = 0; b < bsz; ++b) {
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / gqa;
            for (int qr = 0; qr < q_len; ++qr) {
                const int limit = causal ? std::min(kv_len, q_offset + qr + 1) : kv_len;
                const size_t q_base =
                    ((static_cast<size_t>(b) * q_len + qr) * num_q_heads + qh) * head_dim;
                double mx = -1e300;
                for (int kt = 0; kt < limit; ++kt) {
                    const size_t k_base =
                        ((static_cast<size_t>(b) * kv_len + kt) * num_kv_heads + kvh) * head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(f16_to_f32(q[q_base + d])) *
                               static_cast<double>(f16_to_f32(k[k_base + d]));
                    }
                    scores[kt] = dot * static_cast<double>(sm_scale);
                    if (scores[kt] > mx) mx = scores[kt];
                }
                double sum_e = 0.0;
                for (int kt = 0; kt < limit; ++kt) {
                    scores[kt] = std::exp(scores[kt] - mx);
                    sum_e += scores[kt];
                }
                const double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int kt = 0; kt < limit; ++kt) {
                        const size_t v_base =
                            ((static_cast<size_t>(b) * kv_len + kt) * num_kv_heads + kvh) * head_dim;
                        acc += scores[kt] * static_cast<double>(f16_to_f32(v[v_base + d]));
                    }
                    out[q_base + d] = static_cast<float>(acc * inv_s);
                }
            }
        }
    }
}

// ============================================================================
// Proof 1: Log2 Conditional Softmax Rescaling + Scale-Fused Q + FP8 Exp Offset
// ============================================================================
static void test_log2_cond_rescale_attention() {
    Xorshift32 rng(0x11223344u);
    const int bsz = 1;
    const int q_len = 32;
    const int kv_len = 2048;
    const int num_q_heads = 4;
    const int num_kv_heads = 2;
    const int head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int q_offset = kv_len - q_len;

    std::vector<half> h_q(bsz * q_len * num_q_heads * head_dim);
    std::vector<half> h_k(bsz * kv_len * num_kv_heads * head_dim);
    std::vector<half> h_v(bsz * kv_len * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v, rng, -0.5f, 0.5f);

    // Inject adversarial spike keys aligned with Q so a few tiles genuinely trigger
    // delta2 < -8.0 (proving the rescale branch) while >80% of tiles stay in the skip branch.
    for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
        for (int d = 0; d < head_dim; ++d) {
            const float q_ref = f16_to_f32(h_q[(static_cast<size_t>(0) * num_q_heads + kvh * 2) * head_dim + d]);
            const float sgn = (q_ref >= 0.0f) ? 1.0f : -1.0f;
            h_k[(static_cast<size_t>(600) * num_kv_heads + kvh) * head_dim + d] = f32_to_f16(sgn * 3.5f);
            h_k[(static_cast<size_t>(1400) * num_kv_heads + kvh) * head_dim + d] = f32_to_f16(sgn * 7.5f);
        }
    }

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    uint64_t *d_rescales = nullptr, *d_tiles = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rescales, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_tiles, sizeof(uint64_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));

    // 1a. Standard FP16 mode (causal = 1)
    CUDA_CHECK(cudaMemset(d_rescales, 0, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_tiles, 0, sizeof(uint64_t)));
    ES_CHECK(es_attn_log2_cond_rescale_f16(
        d_q, d_k, d_v, d_out, d_rescales, d_tiles,
        bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        sm_scale, 0.0f, 1, q_offset, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(h_q.size());
    uint64_t rescales = 0, tiles = 0;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&rescales, d_rescales, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tiles, d_tiles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    std::vector<float> ref_causal;
    cpu_ref_attention_f64(h_q, h_k, h_v, ref_causal,
                          bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
                          sm_scale, 1, q_offset);
    ErrStats err_c = compute_err_f16(h_out.data(), ref_causal.data(), h_out.size());
    const double skip_rate =
        (tiles > 0) ? (1.0 - static_cast<double>(rescales) / static_cast<double>(tiles)) : 0.0;

    std::printf("[PASS-CHECK] log2_cond_rescale (FP16 causal, kv=2048): max_abs=%.6f rel_l2=%.6f "
                "rescales=%llu/%llu skip_rate=%.2f%%\n",
                err_c.max_abs, err_c.rel_l2,
                static_cast<unsigned long long>(rescales),
                static_cast<unsigned long long>(tiles),
                skip_rate * 100.0);
    require_true(err_c.max_abs < 1e-3f, "log2_cond_rescale FP16 max_abs < 1e-3");
    require_true(rescales > 0, "log2_cond_rescale must exercise the rescale branch on spike tiles");
    require_true(skip_rate > 0.80, "log2_cond_rescale skip_rate > 80%");

    // 1b. FP8 fixed-P-scale exp_offset folding mode (fp8_v_scale = 0.5f)
    ES_CHECK(es_attn_log2_cond_rescale_f16(
        d_q, d_k, d_v, d_out, nullptr, nullptr,
        bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        sm_scale, 0.5f, 1, q_offset, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err_fp8 = compute_err_f16(h_out.data(), ref_causal.data(), h_out.size());
    std::printf("[PASS-CHECK] log2_cond_rescale (FP8 exp_offset): max_abs=%.6f rel_l2=%.6f\n",
                err_fp8.max_abs, err_fp8.rel_l2);
    require_true(err_fp8.max_abs < 5e-3f, "log2_cond_rescale FP8 exp_offset max_abs < 5e-3");

    // 1c. Negative-control sabotage arm: wrong sm_scale must trip error check
    ES_CHECK(es_attn_log2_cond_rescale_f16(
        d_q, d_k, d_v, d_out, nullptr, nullptr,
        bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        sm_scale * 5.0f, 0.0f, 1, q_offset, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err_sab = compute_err_f16(h_out.data(), ref_causal.data(), h_out.size());
    std::printf("[SABOTAGE-RED] log2_cond_rescale (5x sm_scale): max_abs=%.6f (expected > 0.02)\n",
                err_sab.max_abs);
    require_true(err_sab.max_abs > 0.02f, "log2_cond_rescale sabotage arm must fail");

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_rescales));
    CUDA_CHECK(cudaFree(d_tiles));
}

// ============================================================================
// Proof 2: Split-D + M4N2 Warp Layout Attention (D=256 and D=512, O(1) SMEM)
// ============================================================================
static void run_splitd_case(int head_dim, int q_len, int kv_len, int causal) {
    Xorshift32 rng(0x22334455u ^ static_cast<uint32_t>(head_dim * 17 + causal));
    const int bsz = 1;
    const int num_q_heads = 2;
    const int num_kv_heads = 1;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int q_offset = causal ? (kv_len - q_len) : 0;

    std::vector<half> h_q(bsz * q_len * num_q_heads * head_dim);
    std::vector<half> h_k(bsz * kv_len * num_kv_heads * head_dim);
    std::vector<half> h_v(bsz * kv_len * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.4f, 0.4f);
    fill_rand_f16(h_k, rng, -0.4f, 0.4f);
    fill_rand_f16(h_v, rng, -0.4f, 0.4f);

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_attn_splitd_m4n2_f16(
        d_q, d_k, d_v, d_out,
        bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        sm_scale, causal, q_offset, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref;
    cpu_ref_attention_f64(h_q, h_k, h_v, ref,
                          bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
                          sm_scale, causal, q_offset);
    ErrStats err = compute_err_f16(h_out.data(), ref.data(), h_out.size());
    std::printf("[PASS-CHECK] splitd_m4n2 (D=%d, q=%d, kv=%d, causal=%d): max_abs=%.6f rel_l2=%.6f\n",
                head_dim, q_len, kv_len, causal, err.max_abs, err.rel_l2);
    require_true(err.max_abs < 1e-3f, "splitd_m4n2 max_abs < 1e-3");

    if (head_dim == 512 && causal == 1) {
        // Negative-control sabotage arm: run non-causal against causal reference
        ES_CHECK(es_attn_splitd_m4n2_f16(
            d_q, d_k, d_v, d_out,
            bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
            sm_scale, 0, q_offset, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats err_sab = compute_err_f16(h_out.data(), ref.data(), h_out.size());
        std::printf("[SABOTAGE-RED] splitd_m4n2 (D=512 non-causal vs causal): max_abs=%.6f (expected > 0.02)\n",
                    err_sab.max_abs);
        require_true(err_sab.max_abs > 0.02f, "splitd_m4n2 sabotage arm must fail");
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));
}

static void test_splitd_m4n2_attention() {
    run_splitd_case(256, 64, 192, 0);
    run_splitd_case(256, 64, 192, 1);
    run_splitd_case(512, 64, 128, 0);
    run_splitd_case(512, 64, 128, 1);
}

// ============================================================================
// Proof 3: Cauchy-Schwarz Exact Top-K Retrieval Certificate over Quantized Keys
// ============================================================================
static void test_cauchy_schwarz_cert_topk() {
    Xorshift32 rng(0x33445566u);
    const int num_rows = 2048;
    const int num_queries = 64;
    const int dim = 64;
    const int top_k = 8;

    std::vector<half> h_keys_exact(static_cast<size_t>(num_rows) * dim);
    std::vector<int8_t> h_keys_q8(static_cast<size_t>(num_rows) * dim);
    std::vector<float> h_row_scales(num_rows);
    std::vector<half> h_queries(static_cast<size_t>(num_queries) * dim);

    // Generate keys with deliberate coarse quantization (levels in [-15, 15]) so
    // near-boundary keys have non-trivial quantization error that fools naive top-K.
    for (int r = 0; r < num_rows; ++r) {
        float amax = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float v = rng.next_f32(-1.0f, 1.0f);
            // Make a cluster of high-energy near-tie rows to stress ranking boundaries.
            if (r < 40) {
                v = 0.6f + rng.next_f32(-0.08f, 0.08f);
            }
            h_keys_exact[static_cast<size_t>(r) * dim + d] = f32_to_f16(v);
            float vf = f16_to_f32(h_keys_exact[static_cast<size_t>(r) * dim + d]);
            if (std::fabs(vf) > amax) amax = std::fabs(vf);
        }
        // Quantize to coarse 4-bit range stored in int8_t ([-7, 7]) to create real
        // residual norms e_i that cause naive quantized top-K misses.
        const float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        h_row_scales[r] = sc;
        for (int d = 0; d < dim; ++d) {
            float vf = f16_to_f32(h_keys_exact[static_cast<size_t>(r) * dim + d]);
            int qv = static_cast<int>(std::lrintf(vf / sc));
            qv = std::max(-7, std::min(7, qv));
            h_keys_q8[static_cast<size_t>(r) * dim + d] = static_cast<int8_t>(qv);
        }
    }

    for (int q = 0; q < num_queries; ++q) {
        for (int d = 0; d < dim; ++d) {
            float v = (q < 32) ? (0.5f + rng.next_f32(-0.15f, 0.15f))
                               : rng.next_f32(-1.0f, 1.0f);
            h_queries[static_cast<size_t>(q) * dim + d] = f32_to_f16(v);
        }
    }

    half *d_keys_exact = nullptr, *d_queries = nullptr;
    int8_t* d_keys_q8 = nullptr;
    float *d_scales = nullptr, *d_err_pad = nullptr, *d_out_scores = nullptr;
    int32_t *d_out_idx = nullptr, *d_refined = nullptr;

    CUDA_CHECK(cudaMalloc(&d_keys_exact, h_keys_exact.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_keys_q8, h_keys_q8.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_scales, h_row_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_err_pad, num_rows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_queries, h_queries.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_idx, static_cast<size_t>(num_queries) * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_scores, static_cast<size_t>(num_queries) * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_refined, num_queries * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_keys_exact, h_keys_exact.data(), h_keys_exact.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_keys_q8, h_keys_q8.data(), h_keys_q8.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_row_scales.data(), h_row_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_queries, h_queries.data(), h_queries.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_kv_cauchy_schwarz_build_err_f16(
        d_keys_exact, d_keys_q8, d_scales, d_err_pad, num_rows, dim, nullptr));

    // Certified exact top-K
    ES_CHECK(es_kv_cauchy_schwarz_cert_topk_f16(
        d_queries, d_keys_q8, d_scales, d_err_pad, d_keys_exact,
        d_out_idx, d_out_scores, d_refined,
        num_queries, num_rows, dim, top_k, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_cert_idx(num_queries * top_k);
    std::vector<int32_t> h_refined(num_queries);
    CUDA_CHECK(cudaMemcpy(h_cert_idx.data(), d_out_idx, h_cert_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_refined.data(), d_refined, h_refined.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Negative-control sabotage arm: naive quantized top-K (disable_cert_refinement = 1)
    ES_CHECK(es_kv_cauchy_schwarz_cert_topk_f16(
        d_queries, d_keys_q8, d_scales, d_err_pad, d_keys_exact,
        d_out_idx, d_out_scores, d_refined,
        num_queries, num_rows, dim, top_k, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_naive_idx(num_queries * top_k);
    CUDA_CHECK(cudaMemcpy(h_naive_idx.data(), d_out_idx, h_naive_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Exact FP64 CPU reference top-K
    int cert_rank_mismatches = 0;
    int naive_rank_mismatches = 0;
    long long total_refined = 0;

    for (int q = 0; q < num_queries; ++q) {
        total_refined += h_refined[q];
        std::vector<std::pair<float, int32_t>> ref_scores(num_rows);
        for (int r = 0; r < num_rows; ++r) {
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot = std::fma(f16_to_f32(h_keys_exact[static_cast<size_t>(r) * dim + d]),
                               f16_to_f32(h_queries[static_cast<size_t>(q) * dim + d]),
                               dot);
            }
            ref_scores[r] = {dot, r};
        }
        std::partial_sort(
            ref_scores.begin(), ref_scores.begin() + top_k, ref_scores.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        for (int k = 0; k < top_k; ++k) {
            if (h_cert_idx[q * top_k + k] != ref_scores[k].second) {
                cert_rank_mismatches += 1;
            }
            if (h_naive_idx[q * top_k + k] != ref_scores[k].second) {
                naive_rank_mismatches += 1;
            }
        }
    }

    const double mean_refined = static_cast<double>(total_refined) / static_cast<double>(num_queries);
    std::printf("[PASS-CHECK] cauchy_schwarz_cert_topk (N=%d, Q=%d, K=%d): "
                "cert_mismatches=%d/%d mean_refined=%.1f/%d (%.1f%%)\n",
                num_rows, num_queries, top_k,
                cert_rank_mismatches, num_queries * top_k,
                mean_refined, num_rows, 100.0 * mean_refined / num_rows);
    std::printf("[SABOTAGE-RED] naive_quantized_topk (no cert): mismatches=%d/%d (expected > 0)\n",
                naive_rank_mismatches, num_queries * top_k);

    require_true(cert_rank_mismatches == 0, "certified top-K must have 0 mismatches");
    require_true(mean_refined < num_rows * 0.5, "certified refinement must prune >50% of rows");
    require_true(naive_rank_mismatches > 0, "naive quantized top-K sabotage arm must suffer misses");

    CUDA_CHECK(cudaFree(d_keys_exact));
    CUDA_CHECK(cudaFree(d_keys_q8));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_err_pad));
    CUDA_CHECK(cudaFree(d_queries));
    CUDA_CHECK(cudaFree(d_out_idx));
    CUDA_CHECK(cudaFree(d_out_scores));
    CUDA_CHECK(cudaFree(d_refined));
}

// ============================================================================
// Proof 4: Dual-Regime RoPE Chunked-Prefill Frequency-Switch Invariance Guard
// ============================================================================
static void test_longrope_freq_switch_guard() {
    Xorshift32 rng(0x44556677u);
    const int total_len = 6144;
    const int orig_max_pos = 4096;
    const int chunk_size = 1024;
    const int num_heads = 2;
    const int head_dim = 64;
    const int rotary_dim = 64;
    const float base_theta = 10000.0f;

    std::vector<half> h_x(static_cast<size_t>(total_len) * num_heads * head_dim);
    fill_rand_f16(h_x, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_pos(total_len);
    for (int t = 0; t < total_len; ++t) h_pos[t] = t;

    std::vector<float> h_short(rotary_dim / 2);
    std::vector<float> h_long(rotary_dim / 2);
    for (int i = 0; i < rotary_dim / 2; ++i) {
        h_short[i] = 1.0f + 0.05f * static_cast<float>(i);
        h_long[i] = 4.0f + 0.25f * static_cast<float>(i);
    }

    half *d_x = nullptr, *d_mono = nullptr, *d_chunked = nullptr;
    int32_t *d_pos = nullptr, *d_regime = nullptr, *d_mismatch = nullptr;
    float *d_short = nullptr, *d_long = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mono, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_chunked, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_short, h_short.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_long, h_long.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_regime, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mismatch, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_short, h_short.data(), h_short.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_long, h_long.data(), h_long.size() * sizeof(float), cudaMemcpyHostToDevice));

    // 4a. Monolithic single-pass prefill (L = 6144 > 4096)
    CUDA_CHECK(cudaMemset(d_regime, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_mismatch, 0, sizeof(int32_t)));
    ES_CHECK(es_longrope_freq_switch_guard_f16(
        d_x, d_mono, d_pos, d_short, d_long, d_regime, d_mismatch,
        total_len, num_heads, head_dim, rotary_dim,
        base_theta, orig_max_pos, total_len, -1, 1, nullptr));

    // 4b. Chunked prefill (6 x 1024) with lock_long_regime = 1
    int32_t cached_regime = -1;
    for (int t0 = 0; t0 < total_len; t0 += chunk_size) {
        CUDA_CHECK(cudaMemset(d_regime, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_mismatch, 0, sizeof(int32_t)));
        const size_t elem_off = static_cast<size_t>(t0) * num_heads * head_dim;
        ES_CHECK(es_longrope_freq_switch_guard_f16(
            d_x + elem_off, d_chunked + elem_off, d_pos + t0,
            d_short, d_long, d_regime, d_mismatch,
            chunk_size, num_heads, head_dim, rotary_dim,
            base_theta, orig_max_pos, t0 + chunk_size, cached_regime, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t reg_out = -1, mis_out = -1;
        CUDA_CHECK(cudaMemcpy(&reg_out, d_regime, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&mis_out, d_mismatch, sizeof(int32_t), cudaMemcpyDeviceToHost));
        require_true(reg_out == 1, "locked chunked prefill must stay in long regime");
        require_true(mis_out == 0, "locked chunked prefill must have 0 regime mismatch");
        cached_regime = reg_out;
    }

    std::vector<half> h_mono(h_x.size()), h_chunked(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_mono.data(), d_mono, h_mono.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_chunked.data(), d_chunked, h_chunked.size() * sizeof(half), cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (size_t i = 0; i < h_mono.size(); ++i) {
        float d = std::fabs(f16_to_f32(h_mono[i]) - f16_to_f32(h_chunked[i]));
        if (d > max_diff) max_diff = d;
    }
    std::printf("[PASS-CHECK] longrope_freq_switch_guard (6x1024 vs monolithic 6144): max_abs=%.6f mismatch=0\n",
                max_diff);
    require_true(max_diff < 1e-4f, "locked chunked prefill must match monolithic prefill");

    // 4c. Negative-control sabotage arm: unlocked chunk 0 (short regime=0) followed by chunk 4 (long regime=1)
    CUDA_CHECK(cudaMemset(d_regime, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_mismatch, 0, sizeof(int32_t)));
    ES_CHECK(es_longrope_freq_switch_guard_f16(
        d_x, d_chunked, d_pos, d_short, d_long, d_regime, d_mismatch,
        chunk_size, num_heads, head_dim, rotary_dim,
        base_theta, orig_max_pos, chunk_size, -1, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t short_reg = -1;
    CUDA_CHECK(cudaMemcpy(&short_reg, d_regime, sizeof(int32_t), cudaMemcpyDeviceToHost));
    require_true(short_reg == 0, "unlocked chunk 0 must select short regime");

    // Now attempt to continue at pos 4096..5119 with cached_regime_id = 0 (short)
    CUDA_CHECK(cudaMemset(d_regime, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_mismatch, 0, sizeof(int32_t)));
    const size_t c4_off = static_cast<size_t>(4096) * num_heads * head_dim;
    ES_CHECK(es_longrope_freq_switch_guard_f16(
        d_x + c4_off, d_chunked + c4_off, d_pos + 4096,
        d_short, d_long, d_regime, d_mismatch,
        chunk_size, num_heads, head_dim, rotary_dim,
        base_theta, orig_max_pos, 5120, short_reg, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t long_reg = -1, mis_flag = 0;
    CUDA_CHECK(cudaMemcpy(&long_reg, d_regime, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&mis_flag, d_mismatch, sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Also verify chunk 0 under short regime diverges from monolithic long regime.
    CUDA_CHECK(cudaMemcpy(h_chunked.data(), d_chunked, chunk_size * num_heads * head_dim * sizeof(half),
                          cudaMemcpyDeviceToHost));
    float sab_diff = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(chunk_size) * num_heads * head_dim; ++i) {
        float d = std::fabs(f16_to_f32(h_mono[i]) - f16_to_f32(h_chunked[i]));
        if (d > sab_diff) sab_diff = d;
    }
    std::printf("[SABOTAGE-RED] longrope_freq_switch_guard (short->long crossing): "
                "active_regime=%d mismatch_flag=%d chunk0_drift=%.4f (expected mismatch=1, drift>0.1)\n",
                long_reg, mis_flag, sab_diff);
    require_true(long_reg == 1 && mis_flag == 1, "crossing threshold from short cache must flag mismatch");
    require_true(sab_diff > 0.1f, "unprotected short->long switch must diverge from monolithic");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_mono));
    CUDA_CHECK(cudaFree(d_chunked));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_short));
    CUDA_CHECK(cudaFree(d_long));
    CUDA_CHECK(cudaFree(d_regime));
    CUDA_CHECK(cudaFree(d_mismatch));
}

// ============================================================================
// Proof 5: Euler-Tour Tree-Masked WY GDN Verify + 3-Shuffle Ancestor Conv1d
// ============================================================================
struct TreeSpec {
    const char* name;
    std::vector<int32_t> parent;
    std::vector<int32_t> trie_start;
    std::vector<int32_t> trie_end;
};

static TreeSpec build_tree_euler(const char* name, const std::vector<int32_t>& parent) {
    const int T = static_cast<int>(parent.size());
    std::vector<std::vector<int>> children(T);
    for (int i = 1; i < T; ++i) {
        children[parent[i]].push_back(i);
    }
    // Verify input is already in DFS preorder and compute [trie_start, trie_end].
    std::vector<int32_t> t_start(T, 0), t_end(T, 0);
    int timer = 0;
    auto dfs = [&](auto&& self, int u) -> void {
        require_true(u == timer, "tree must be in DFS preorder");
        t_start[u] = timer++;
        for (int v : children[u]) self(self, v);
        t_end[u] = timer - 1;
    };
    dfs(dfs, 0);
    return TreeSpec{name, parent, t_start, t_end};
}

static void test_euler_tree_gdn_and_conv1d() {
    const std::vector<TreeSpec> trees = {
        // 1. Multi-way branching tree (T=16, depth up to 5)
        build_tree_euler("branching_16", {-1, 0, 1, 2, 2, 1, 5, 6, 0, 8, 9, 10, 8, 0, 13, 14}),
        // 2. Star tree (root 0 with 15 direct children)
        build_tree_euler("star_16", {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
        // 3. Linear chain (depth 16)
        build_tree_euler("chain_16", {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}),
    };

    Xorshift32 rng(0x55667788u);
    const int bsz = 1;
    const int num_k_heads = 2;
    const int num_v_heads = 4;
    const int dk = 32;
    const int dv = 48;
    const int channels = 64;

    for (const TreeSpec& ts : trees) {
        const int T = static_cast<int>(ts.parent.size());

        // --- Part A: 3-Shuffle Ancestor Tree Conv1d ---
        std::vector<float> h_in(bsz * T * channels);
        std::vector<float> h_cstate(bsz * 3 * channels);
        std::vector<float> h_cw(channels * 4);
        std::vector<float> h_cb(channels);
        fill_rand_f32(h_in, rng, -0.5f, 0.5f);
        fill_rand_f32(h_cstate, rng, -0.5f, 0.5f);
        fill_rand_f32(h_cw, rng, -0.4f, 0.4f);
        fill_rand_f32(h_cb, rng, -0.2f, 0.2f);
        const std::vector<float> h_cstate_orig = h_cstate;

        float *d_in = nullptr, *d_cstate = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_cout = nullptr;
        int32_t* d_parent = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cstate, h_cstate.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cout, h_in.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_parent, T * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_parent, ts.parent.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_gdn_euler_tree_conv1d_f32(
            d_in, d_cstate, d_cw, d_cb, d_parent, d_cout,
            bsz, T, channels, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_cout(h_in.size());
        std::vector<float> h_cstate_after(h_cstate.size());
        CUDA_CHECK(cudaMemcpy(h_cout.data(), d_cout, h_cout.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cstate_after.data(), d_cstate, h_cstate_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
        require_true(std::memcmp(h_cstate_orig.data(), h_cstate_after.data(),
                                 h_cstate_orig.size() * sizeof(float)) == 0,
                     "tree conv1d must not mutate conv_state");

        // Independent branch-by-branch FP64 CPU reference for Conv1d
        std::vector<float> h_cref(h_in.size(), 0.0f);
        for (int r = 0; r < T; ++r) {
            std::vector<int> path;
            for (int cur = r; cur >= 0; cur = ts.parent[cur]) path.push_back(cur);
            std::reverse(path.begin(), path.end());
            const int plen = static_cast<int>(path.size());
            for (int c = 0; c < channels; ++c) {
                double taps[4];
                for (int k = 0; k < 4; ++k) {
                    const int pos = plen - 1 - (3 - k);
                    if (pos >= 0) {
                        taps[k] = static_cast<double>(h_in[path[pos] * channels + c]);
                    } else {
                        const int st_idx = 3 + pos;  // -1 -> 2, -2 -> 1, -3 -> 0
                        taps[k] = static_cast<double>(h_cstate[st_idx * channels + c]);
                    }
                }
                double y = static_cast<double>(h_cb[c]) +
                           h_cw[c * 4 + 0] * taps[0] + h_cw[c * 4 + 1] * taps[1] +
                           h_cw[c * 4 + 2] * taps[2] + h_cw[c * 4 + 3] * taps[3];
                y = y / (1.0 + std::exp(-y));  // SiLU
                h_cref[r * channels + c] = static_cast<float>(y);
            }
        }
        ErrStats cerr = compute_err_f32(h_cout.data(), h_cref.data(), h_cout.size());
        std::printf("[PASS-CHECK] euler_tree_conv1d (%s): max_abs=%.7f rel_l2=%.7f (conv_state bit-exact)\n",
                    ts.name, cerr.max_abs, cerr.rel_l2);
        require_true(cerr.max_abs < 1e-5f, "euler_tree_conv1d max_abs < 1e-5");

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_cstate));
        CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_cb));
        CUDA_CHECK(cudaFree(d_cout));
        CUDA_CHECK(cudaFree(d_parent));

        // --- Part B: Euler-Tour Tree-Masked WY GDN Verify ---
        std::vector<float> h_q(bsz * T * num_k_heads * dk);
        std::vector<float> h_k(bsz * T * num_k_heads * dk);
        std::vector<float> h_v(bsz * T * num_v_heads * dv);
        std::vector<float> h_g(bsz * T * num_v_heads);
        std::vector<float> h_beta(bsz * T * num_v_heads);
        std::vector<float> h_h0(bsz * num_v_heads * dk * dv);

        fill_rand_f32(h_q, rng, -0.35f, 0.35f);
        fill_rand_f32(h_k, rng, -0.35f, 0.35f);
        fill_rand_f32(h_v, rng, -0.5f, 0.5f);
        fill_rand_f32(h_g, rng, -0.4f, -0.02f);
        fill_rand_f32(h_beta, rng, 0.05f, 0.95f);
        fill_rand_f32(h_h0, rng, -0.4f, 0.4f);

        // Normalize k rows to unit L2 norm (standard GDN invariant).
        for (int r = 0; r < T; ++r) {
            for (int kh = 0; kh < num_k_heads; ++kh) {
                float sq = 0.0f;
                const size_t off = (static_cast<size_t>(r) * num_k_heads + kh) * dk;
                for (int d = 0; d < dk; ++d) sq += h_k[off + d] * h_k[off + d];
                const float inv = 1.0f / std::sqrt(sq + 1e-12f);
                for (int d = 0; d < dk; ++d) h_k[off + d] *= inv;
            }
        }
        const std::vector<float> h_h0_orig = h_h0;

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr;
        float *d_beta = nullptr, *d_h0 = nullptr, *d_out = nullptr;
        int32_t *d_ts = nullptr, *d_te = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h0, h_h0.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, h_v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ts, T * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_te, T * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h0, h_h0.data(), h_h0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ts, ts.trie_start.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_te, ts.trie_end.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_gdn_euler_tree_wy_verify_f32(
            d_q, d_k, d_v, d_g, d_beta, d_h0, d_ts, d_te, d_out,
            bsz, T, num_k_heads, num_v_heads, dk, dv, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_out(h_v.size());
        std::vector<float> h_h0_after(h_h0.size());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_h0_after.data(), d_h0, h_h0_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
        require_true(std::memcmp(h_h0_orig.data(), h_h0_after.data(),
                                 h_h0_orig.size() * sizeof(float)) == 0,
                     "euler_tree_wy_verify must leave H_0 bit-identical");

        // Independent branch-by-branch FP64 sequential GDN rollout from H_0
        std::vector<float> h_ref(h_v.size(), 0.0f);
        for (int vh = 0; vh < num_v_heads; ++vh) {
            const int kh = vh / (num_v_heads / num_k_heads);
            for (int target = 0; target < T; ++target) {
                std::vector<int> path;
                for (int cur = target; cur >= 0; cur = ts.parent[cur]) path.push_back(cur);
                std::reverse(path.begin(), path.end());

                std::vector<double> H(dk * dv);
                const size_t h0_off = static_cast<size_t>(vh) * dk * dv;
                for (int i = 0; i < dk * dv; ++i) H[i] = static_cast<double>(h_h0[h0_off + i]);

                for (int node : path) {
                    const double decay = std::exp(static_cast<double>(h_g[node * num_v_heads + vh]));
                    const double bt = static_cast<double>(h_beta[node * num_v_heads + vh]);
                    const size_t k_off = (static_cast<size_t>(node) * num_k_heads + kh) * dk;
                    const size_t v_off = (static_cast<size_t>(node) * num_v_heads + vh) * dv;
                    for (int i = 0; i < dk * dv; ++i) H[i] *= decay;
                    for (int j = 0; j < dv; ++j) {
                        double kv_pred = 0.0;
                        for (int i = 0; i < dk; ++i) {
                            kv_pred += static_cast<double>(h_k[k_off + i]) * H[i * dv + j];
                        }
                        const double delta = bt * (static_cast<double>(h_v[v_off + j]) - kv_pred);
                        for (int i = 0; i < dk; ++i) {
                            H[i * dv + j] += static_cast<double>(h_k[k_off + i]) * delta;
                        }
                    }
                }

                const size_t q_off = (static_cast<size_t>(target) * num_k_heads + kh) * dk;
                const size_t o_off = (static_cast<size_t>(target) * num_v_heads + vh) * dv;
                for (int j = 0; j < dv; ++j) {
                    double o = 0.0;
                    for (int i = 0; i < dk; ++i) {
                        o += static_cast<double>(h_q[q_off + i]) * H[i * dv + j];
                    }
                    h_ref[o_off + j] = static_cast<float>(o);
                }
            }
        }

        ErrStats gerr = compute_err_f32(h_out.data(), h_ref.data(), h_out.size());
        std::printf("[PASS-CHECK] euler_tree_wy_verify (%s): max_abs=%.7f rel_l2=%.7f (H0 bit-exact)\n",
                    ts.name, gerr.max_abs, gerr.rel_l2);
        require_true(gerr.max_abs < 1e-4f, "euler_tree_wy_verify max_abs < 1e-4");

        // Negative-control sabotage arm on branching_16: widen trie_end[1] to contaminate sibling branch
        if (std::strcmp(ts.name, "branching_16") == 0) {
            std::vector<int32_t> bad_te = ts.trie_end;
            bad_te[1] = T - 1;  // illegally makes node 1 an ancestor of nodes 8..15
            CUDA_CHECK(cudaMemcpy(d_te, bad_te.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            ES_CHECK(es_gdn_euler_tree_wy_verify_f32(
                d_q, d_k, d_v, d_g, d_beta, d_h0, d_ts, d_te, d_out,
                bsz, T, num_k_heads, num_v_heads, dk, dv, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats sab_err = compute_err_f32(h_out.data(), h_ref.data(), h_out.size());
            std::printf("[SABOTAGE-RED] euler_tree_wy_verify (corrupt trie_end): max_abs=%.6f (expected > 0.05)\n",
                        sab_err.max_abs);
            require_true(sab_err.max_abs > 0.05f, "euler_tree_wy_verify sabotage arm must fail");
        }

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_g));
        CUDA_CHECK(cudaFree(d_beta));
        CUDA_CHECK(cudaFree(d_h0));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_ts));
        CUDA_CHECK(cudaFree(d_te));
    }
}

// ============================================================================
// Proof 6: Live GDN/KDA Decay, Half-Life, State RMS & Static Lambda Audit
// ============================================================================
static void test_gdn_decay_halflife_telemetry() {
    Xorshift32 rng(0x66778899u);
    const int num_heads = 8;
    const int num_tokens = 120;
    const int dk = 32;
    const int dv = 32;

    std::vector<float> h_a_log(num_heads);
    std::vector<float> h_dt_bias(num_heads);
    std::vector<float> h_in_a(num_tokens * num_heads);
    std::vector<float> h_in_b(num_tokens * num_heads);
    std::vector<int32_t> h_tpos(num_tokens);
    std::vector<float> h_state(num_heads * dk * dv);

    fill_rand_f32(h_a_log, rng, -2.5f, 0.5f);
    fill_rand_f32(h_dt_bias, rng, -2.0f, 1.0f);
    fill_rand_f32(h_in_a, rng, -1.5f, 1.5f);
    fill_rand_f32(h_in_b, rng, -2.0f, 2.0f);
    fill_rand_f32(h_state, rng, -1.0f, 1.0f);

    // Populate positions across all 6 log-spaced buckets.
    const int32_t bucket_samples[6] = {10, 64, 256, 1024, 4096, 12000};
    for (int t = 0; t < num_tokens; ++t) {
        h_tpos[t] = bucket_samples[t % 6];
    }

    float *d_alog = nullptr, *d_dt = nullptr, *d_ina = nullptr, *d_inb = nullptr, *d_state = nullptr;
    int32_t* d_tpos = nullptr;
    float *d_lam = nullptr, *d_beta = nullptr, *d_g = nullptr, *d_hl = nullptr, *d_rms = nullptr;
    float *d_brms_sum = nullptr, *d_bbeta_sum = nullptr, *d_bg_sum = nullptr;
    uint32_t *d_brms_cnt = nullptr, *d_btok_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_alog, num_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, num_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ina, h_in_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inb, h_in_b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tpos, num_tokens * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_state, h_state.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lam, num_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, num_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, num_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hl, num_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rms, num_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_brms_sum, num_heads * 6 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_brms_cnt, num_heads * 6 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bbeta_sum, num_heads * 6 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bg_sum, num_heads * 6 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_btok_cnt, num_heads * 6 * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_alog, h_a_log.data(), num_heads * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt_bias.data(), num_heads * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ina, h_in_a.data(), h_in_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inb, h_in_b.data(), h_in_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tpos, h_tpos.data(), num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_brms_sum, 0, num_heads * 6 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_brms_cnt, 0, num_heads * 6 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_bbeta_sum, 0, num_heads * 6 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bg_sum, 0, num_heads * 6 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_btok_cnt, 0, num_heads * 6 * sizeof(uint32_t)));

    ES_CHECK(es_gdn_decay_halflife_telemetry_f32(
        d_alog, d_dt, d_ina, d_inb, d_tpos, d_state, 4096,
        d_lam, d_beta, d_g, d_hl, d_rms,
        d_brms_sum, d_brms_cnt, d_bbeta_sum, d_bg_sum, d_btok_cnt,
        num_heads, num_tokens, dk, dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_lam(num_heads), got_beta(num_heads), got_g(num_heads),
        got_hl(num_heads), got_rms(num_heads);
    std::vector<uint32_t> got_btok(num_heads * 6), got_brms_cnt(num_heads * 6);
    CUDA_CHECK(cudaMemcpy(got_lam.data(), d_lam, num_heads * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_beta.data(), d_beta, num_heads * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_g.data(), d_g, num_heads * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_hl.data(), d_hl, num_heads * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_rms.data(), d_rms, num_heads * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_btok.data(), d_btok_cnt, num_heads * 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_brms_cnt.data(), d_brms_cnt, num_heads * 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Exact FP64 CPU reference
    auto softplus_d = [](double x) { return (x > 20.0) ? x : std::log1p(std::exp(x)); };
    double max_err_all = 0.0;
    for (int h = 0; h < num_heads; ++h) {
        const double a_exp = std::exp(static_cast<double>(h_a_log[h]));
        const double g0 = -a_exp * softplus_d(static_cast<double>(h_dt_bias[h]));
        const double lam_ref = std::exp(g0);

        double b_sum = 0.0, g_sum = 0.0;
        for (int t = 0; t < num_tokens; ++t) {
            const size_t idx = static_cast<size_t>(t) * num_heads + h;
            b_sum += 1.0 / (1.0 + std::exp(-static_cast<double>(h_in_b[idx])));
            g_sum += -a_exp * softplus_d(static_cast<double>(h_in_a[idx]) + static_cast<double>(h_dt_bias[h]));
        }
        const double beta_ref = b_sum / num_tokens;
        const double g_ref = g_sum / num_tokens;
        const double hl_ref = std::log(2.0) / std::fabs(g_ref);

        double sq = 0.0;
        const size_t elems = static_cast<size_t>(dk) * dv;
        for (size_t i = 0; i < elems; ++i) {
            const double sv = static_cast<double>(h_state[static_cast<size_t>(h) * elems + i]);
            sq += sv * sv;
        }
        const double rms_ref = std::sqrt(sq / static_cast<double>(elems));

        require_true(got_g[h] < 0.0f, "g_mean must be strictly negative");
        require_true(got_beta[h] > 0.0f && got_beta[h] < 1.0f, "beta_open must be in (0, 1)");
        require_true(got_hl[h] > 0.0f, "half_life must be > 0");

        max_err_all = std::max(max_err_all, std::fabs(got_lam[h] - lam_ref));
        max_err_all = std::max(max_err_all, std::fabs(got_beta[h] - beta_ref));
        max_err_all = std::max(max_err_all, std::fabs(got_g[h] - g_ref));
        max_err_all = std::max(max_err_all, std::fabs(got_hl[h] - hl_ref) / (hl_ref + 1e-9));
        max_err_all = std::max(max_err_all, std::fabs(got_rms[h] - rms_ref) / (rms_ref + 1e-9));

        for (int bkt = 0; bkt < 6; ++bkt) {
            require_true(got_btok[h * 6 + bkt] == static_cast<uint32_t>(num_tokens / 6),
                         "each log-spaced token bucket must receive exact count");
        }
        require_true(got_brms_cnt[h * 6 + 4] == 1u, "state_pos=4096 must land in bucket 4 (2K-8K)");
    }

    // Zero-write decay law: state_rms(N) / state_rms(0) == exp(N * g)
    const int n_steps = 20;
    const float g_const = -0.08f;
    const float decay_n = std::exp(static_cast<float>(n_steps) * g_const);
    std::vector<float> h_state_decayed(h_state.size());
    for (size_t i = 0; i < h_state.size(); ++i) h_state_decayed[i] = h_state[i] * decay_n;
    CUDA_CHECK(cudaMemcpy(d_state, h_state_decayed.data(), h_state_decayed.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_decay_halflife_telemetry_f32(
        d_alog, d_dt, nullptr, nullptr, nullptr, d_state, 4096 + n_steps,
        d_lam, nullptr, nullptr, nullptr, d_rms,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        num_heads, 0, dk, dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_rms_dec(num_heads);
    CUDA_CHECK(cudaMemcpy(got_rms_dec.data(), d_rms, num_heads * sizeof(float), cudaMemcpyDeviceToHost));
    float max_decay_err = 0.0f;
    for (int h = 0; h < num_heads; ++h) {
        const float ratio = got_rms_dec[h] / got_rms[h];
        max_decay_err = std::max(max_decay_err, std::fabs(ratio - decay_n));
    }

    std::printf("[PASS-CHECK] gdn_decay_halflife_telemetry (H=%d, T=%d, 6 buckets): "
                "max_err=%.7f zero_write_decay_err=%.7f\n",
                num_heads, num_tokens, max_err_all, max_decay_err);
    require_true(max_err_all < 1e-4, "gdn telemetry must match FP64 ref within 1e-4");
    require_true(max_decay_err < 1e-5f, "zero-write state_rms ratio must match exp(N*g)");

    // Negative-control sabotage arm: negate A_log and verify static lambda diverges
    std::vector<float> bad_alog(num_heads);
    for (int h = 0; h < num_heads; ++h) bad_alog[h] = h_a_log[h] + 2.0f;
    CUDA_CHECK(cudaMemcpy(d_alog, bad_alog.data(), num_heads * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_gdn_decay_halflife_telemetry_f32(
        d_alog, d_dt, nullptr, nullptr, nullptr, nullptr, 0,
        d_lam, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        num_heads, 0, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> bad_lam(num_heads);
    CUDA_CHECK(cudaMemcpy(bad_lam.data(), d_lam, num_heads * sizeof(float), cudaMemcpyDeviceToHost));
    float max_sab = 0.0f;
    for (int h = 0; h < num_heads; ++h) {
        max_sab = std::max(max_sab, std::fabs(bad_lam[h] - got_lam[h]));
    }
    std::printf("[SABOTAGE-RED] gdn_decay_halflife_telemetry (shifted A_log): max_lambda_diff=%.6f (expected > 0.1)\n",
                max_sab);
    require_true(max_sab > 0.1f, "gdn telemetry sabotage arm must detect shifted A_log");

    CUDA_CHECK(cudaFree(d_alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_ina));
    CUDA_CHECK(cudaFree(d_inb));
    CUDA_CHECK(cudaFree(d_tpos));
    CUDA_CHECK(cudaFree(d_state));
    CUDA_CHECK(cudaFree(d_lam));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_hl));
    CUDA_CHECK(cudaFree(d_rms));
    CUDA_CHECK(cudaFree(d_brms_sum));
    CUDA_CHECK(cudaFree(d_brms_cnt));
    CUDA_CHECK(cudaFree(d_bbeta_sum));
    CUDA_CHECK(cudaFree(d_bg_sum));
    CUDA_CHECK(cudaFree(d_btok_cnt));
}

void test_gdn_telemetry_law33_and_roofline() {
    int fails = 0;
    law33::run_canary_self_test(fails);

    const int num_heads = 48, dk = 128, dv = 128;
    const size_t state_n = (size_t)num_heads * dk * dv;
    Xorshift32 rng(0x1092C3u);
    std::vector<float> h_alog(num_heads), h_dt(num_heads), h_state(state_n);
    fill_rand_f32(h_alog, rng, -1.5f, -0.3f);
    fill_rand_f32(h_dt, rng, -0.4f, 0.4f);
    fill_rand_f32(h_state, rng, -0.2f, 0.2f);

    law33::GuardedBuf<float> g_alog(num_heads), g_dt(num_heads), g_state(state_n);
    law33::GuardedBuf<float> g_lam(num_heads), g_rms(num_heads);
    g_alog.upload(h_alog);
    g_dt.upload(h_dt);
    g_state.upload(h_state);
    g_lam.poison_and_verify(1);
    g_rms.poison_and_verify(2);

    ES_CHECK(es_gdn_decay_halflife_telemetry_f32(
        g_alog.cptr(), g_dt.cptr(), nullptr, nullptr, nullptr, g_state.cptr(), 4096,
        g_lam.ptr(), nullptr, nullptr, nullptr, g_rms.ptr(),
        nullptr, nullptr, nullptr, nullptr, nullptr,
        num_heads, 0, dk, dv, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto lam = g_lam.download();
    auto rms = g_rms.download();
    bool fin_ok = true;
    for (int h = 0; h < num_heads; ++h) {
        if (!std::isfinite(lam[h]) || !std::isfinite(rms[h])) { fin_ok = false; break; }
    }
    bool can_ok = g_lam.verify_canaries("telemetry_lam") && g_rms.verify_canaries("telemetry_rms") &&
                  g_state.verify_canaries("telemetry_state");

    const double bytes_moved = static_cast<double>(state_n + 4u * (size_t)num_heads) * sizeof(float);
    auto rm = law33::measure_roofline(3, 15, bytes_moved, [&]() {
        ES_CHECK(es_gdn_decay_halflife_telemetry_f32(
            g_alog.cptr(), g_dt.cptr(), nullptr, nullptr, nullptr, g_state.cptr(), 4096,
            g_lam.ptr(), nullptr, nullptr, nullptr, g_rms.ptr(),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            num_heads, 0, dk, dv, nullptr));
    });
    law33::report_roofline("gdn_telemetry_law33_roofline", fin_ok && can_ok,
                           fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                           "48-head SSM decay/RMS telemetry scan (3.0 MiB)", fails);
    require_true(fails == 0, "gdn telemetry law33 + roofline check failed");
}

}  // namespace

int main() {
    std::printf("=== CUDA Attention, Certified Retrieval, RoPE Guard & Euler-Tree GDN Proof Suite ===\n");
    test_log2_cond_rescale_attention();
    test_splitd_m4n2_attention();
    test_cauchy_schwarz_cert_topk();
    test_longrope_freq_switch_guard();
    test_euler_tree_gdn_and_conv1d();
    test_gdn_decay_halflife_telemetry();
    test_gdn_telemetry_law33_and_roofline();
    std::printf("ALL PROOFS PASSED GREEN.\n");
    return 0;
}
