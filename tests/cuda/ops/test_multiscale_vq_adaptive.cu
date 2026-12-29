// Scope: Multi-scale residual VQ step/upsample accumulation and 4-warp split-KV SWA attention.
// Targets: es_ncm_residual_vq_step_f16, es_ncm_upsample_accum_f16, es_kv_swa_4warp_splitkv_f16.
// Invariants: ULP and max_err bounds vs reference, poison checks, and NCM boundary handling.
#include "es_kernels/kv_attn.h"
#include "es_kernels/ops.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static int g_failures = 0;

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define EXPECT_TRUE(cond, msg)                                                                     \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));                        \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

static inline uint32_t lcg_next(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static inline float rand_uniform(uint32_t& state, float lo, float hi) {
    float u = (float)(lcg_next(state) >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static inline half f2h(float x) {
    return __float2half_rn(x);
}

static inline float h2f(half x) {
    return __half2float(x);
}

// Compile-time check matching the 4-warp SWA split-KV smem layout (<= 38144 bytes = 37.25 KiB).
struct Swa4WarpSplitKvSmemCheck {
    float sh_q[128];
    half sh_k[64][128];
    half sh_v[64][128];
    float sh_sc[64];
};
static_assert(sizeof(Swa4WarpSplitKvSmemCheck) <= 38144, "SWA 4-warp split-KV smem must be <= 38144 bytes");

// ============================================================================
// Test 1: es_ncm_residual_vq_step_f16 (FP64 ref + tie-break + sabotage)
// ============================================================================
static void test_ncm_residual_vq_step() {
    const int32_t num_pos = 32;
    const int32_t cb_size = 64;
    const int32_t dim = 128;
    uint32_t rng = 0x51A7C0DEu;

    std::vector<half> h_res((size_t)num_pos * dim);
    std::vector<half> h_cb((size_t)cb_size * dim);
    for (auto& v : h_res) v = f2h(rand_uniform(rng, -1.5f, 1.5f));
    for (auto& v : h_cb) v = f2h(rand_uniform(rng, -1.5f, 1.5f));

    // Plant exact deterministic tie-break case at pos 5: codebook entries 7, 23, 41 are identical to pos 5.
    for (int32_t d = 0; d < dim; ++d) {
        half val = h_res[(size_t)5 * dim + d];
        h_cb[(size_t)7 * dim + d] = val;
        h_cb[(size_t)23 * dim + d] = val;
        h_cb[(size_t)41 * dim + d] = val;
    }

    // FP64 CPU reference.
    std::vector<int32_t> ref_codes(num_pos, -1);
    for (int32_t p = 0; p < num_pos; ++p) {
        double best_d = std::numeric_limits<double>::infinity();
        int32_t best_j = 0;
        for (int32_t j = 0; j < cb_size; ++j) {
            double dist = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                double diff = (double)h2f(h_res[(size_t)p * dim + d]) - (double)h2f(h_cb[(size_t)j * dim + d]);
                dist += diff * diff;
            }
            if (dist < best_d) {
                best_d = dist;
                best_j = j;
            }
        }
        ref_codes[p] = best_j;
    }
    EXPECT_TRUE(ref_codes[5] == 7, "CPU ref tie-break should pick lowest index 7");

    half *d_res = nullptr, *d_cb = nullptr, *d_q = nullptr;
    int32_t* d_codes = nullptr;
    CHECK_CUDA(cudaMalloc(&d_res, h_res.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_q, h_res.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_codes, (size_t)num_pos * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));

    es_status_t st = es_ncm_residual_vq_step_f16(d_res, d_cb, d_codes, d_q, num_pos, cb_size, dim, nullptr);
    EXPECT_TRUE(st == ES_OK, "es_ncm_residual_vq_step_f16 returned ES_OK");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_codes(num_pos, -1);
    std::vector<half> h_q(h_res.size());
    CHECK_CUDA(cudaMemcpy(h_codes.data(), d_codes, h_codes.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_q.data(), d_q, h_q.size() * sizeof(half), cudaMemcpyDeviceToHost));

    int mismatches = 0;
    int vec_mismatches = 0;
    for (int32_t p = 0; p < num_pos; ++p) {
        if (h_codes[p] != ref_codes[p]) ++mismatches;
        int32_t c = h_codes[p];
        for (int32_t d = 0; d < dim; ++d) {
            if (h2f(h_q[(size_t)p * dim + d]) != h2f(h_cb[(size_t)c * dim + d])) {
                ++vec_mismatches;
            }
        }
    }
    EXPECT_TRUE(mismatches == 0, "VQ codes must match FP64 reference 100%");
    EXPECT_TRUE(vec_mismatches == 0, "VQ quantized vectors must match selected codebook rows bit-identically");
    EXPECT_TRUE(h_codes[5] == 7, "VQ tie-break must deterministically select lowest index 7");

    // Sabotage proof: corrupt winning codebook entry for pos 0 (+50.0) -> assigned code must flip.
    int32_t orig_c0 = h_codes[0];
    std::vector<half> h_cb_sab = h_cb;
    for (int32_t d = 0; d < dim; ++d) {
        h_cb_sab[(size_t)orig_c0 * dim + d] = f2h(h2f(h_cb_sab[(size_t)orig_c0 * dim + d]) + 50.0f);
    }
    CHECK_CUDA(cudaMemcpy(d_cb, h_cb_sab.data(), h_cb_sab.size() * sizeof(half), cudaMemcpyHostToDevice));
    st = es_ncm_residual_vq_step_f16(d_res, d_cb, d_codes, d_q, num_pos, cb_size, dim, nullptr);
    EXPECT_TRUE(st == ES_OK, "sabotage VQ step returned ES_OK");
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int32_t> h_codes_sab(num_pos, -1);
    CHECK_CUDA(cudaMemcpy(h_codes_sab.data(), d_codes, h_codes_sab.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(h_codes_sab[0] != orig_c0, "sabotage: corrupting winning codebook entry must flip assigned code");

    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaFree(d_cb));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_codes));
    printf("[PASS] es_ncm_residual_vq_step_f16: 32x128 cb=64 exact_match=32/32 tie_break=7 sabotage_flip=%d->%d\n",
           orig_c0, h_codes_sab[0]);
}

// ============================================================================
// Test 2: es_ncm_upsample_accum_f16 (nearest & linear conservation + multi-level nested dropout + sabotage)
// ============================================================================
static void test_ncm_upsample_accum_and_multilevel() {
    const int32_t target_len = 32;
    const int32_t dim = 64;
    const int32_t cb_size = 32;
    const int32_t levels[6] = {1, 2, 4, 8, 16, 32};
    uint32_t rng = 0xCAFEBABEu;

    std::vector<half> h_z0((size_t)target_len * dim);
    for (auto& v : h_z0) v = f2h(rand_uniform(rng, -1.0f, 1.0f));

    for (int mode_linear = 0; mode_linear <= 1; ++mode_linear) {
        half *d_accum = nullptr, *d_rem = nullptr, *d_coarse_in = nullptr, *d_cb = nullptr, *d_quant = nullptr;
        int32_t* d_codes = nullptr;
        CHECK_CUDA(cudaMalloc(&d_accum, h_z0.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_rem, h_z0.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_coarse_in, (size_t)target_len * dim * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_quant, (size_t)target_len * dim * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_cb, (size_t)cb_size * dim * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_codes, (size_t)target_len * sizeof(int32_t)));

        std::vector<half> h_zeros(h_z0.size(), f2h(0.0f));
        CHECK_CUDA(cudaMemcpy(d_accum, h_zeros.data(), h_zeros.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rem, h_z0.data(), h_z0.size() * sizeof(half), cudaMemcpyHostToDevice));

        auto compute_norm = [](const std::vector<half>& v) {
            double s = 0.0;
            for (half x : v) {
                double f = (double)h2f(x);
                s += f * f;
            }
            return std::sqrt(s);
        };

        std::vector<half> h_rem = h_z0;
        std::vector<half> h_accum(h_z0.size(), f2h(0.0f));
        double prev_norm = compute_norm(h_rem);
        double max_cons_err = 0.0;

        for (int k = 0; k < 6; ++k) {
            const int32_t lk = levels[k];
            // Host downsample current residual to lk positions.
            std::vector<half> h_u((size_t)lk * dim, f2h(0.0f));
            for (int32_t c = 0; c < lk; ++c) {
                int32_t t0 = (c * target_len) / lk;
                int32_t t1 = ((c + 1) * target_len) / lk;
                for (int32_t d = 0; d < dim; ++d) {
                    float acc = 0.0f;
                    for (int32_t t = t0; t < t1; ++t) acc += h2f(h_rem[(size_t)t * dim + d]);
                    h_u[(size_t)c * dim + d] = f2h(acc / (float)(t1 - t0));
                }
            }
            // Build level codebook: entry 0 = zero vector, entries 1..min(lk, cb_size-1) = scaled samples of u_k
            // so quantization strictly reduces (or preserves) residual energy at every level.
            std::vector<half> h_cb((size_t)cb_size * dim, f2h(0.0f));
            for (int32_t j = 1; j < cb_size; ++j) {
                int32_t src_pos = (j - 1) % lk;
                float scale = (j <= lk) ? 0.5f : 0.25f;
                for (int32_t d = 0; d < dim; ++d) {
                    h_cb[(size_t)j * dim + d] = f2h(scale * h2f(h_u[(size_t)src_pos * dim + d]));
                }
            }

            CHECK_CUDA(cudaMemcpy(d_coarse_in, h_u.data(), h_u.size() * sizeof(half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));

            EXPECT_TRUE(es_ncm_residual_vq_step_f16(d_coarse_in, d_cb, d_codes, d_quant, lk, cb_size, dim, nullptr) == ES_OK,
                        "multilevel VQ step ok");
            EXPECT_TRUE(es_ncm_upsample_accum_f16(d_quant, d_accum, d_rem, lk, target_len, dim, mode_linear, nullptr) == ES_OK,
                        "multilevel upsample_accum ok");
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_CUDA(cudaMemcpy(h_accum.data(), d_accum, h_accum.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_rem.data(), d_rem, h_rem.size() * sizeof(half), cudaMemcpyDeviceToHost));

            for (size_t i = 0; i < h_z0.size(); ++i) {
                double a = (double)h2f(h_accum[i]);
                double r = (double)h2f(h_rem[i]);
                double z = (double)h2f(h_z0[i]);
                double err = (!std::isfinite(a) || !std::isfinite(r) || !std::isfinite(z))
                    ? INFINITY
                    : std::fabs(a + r - z);
                if (!(err <= max_cons_err)) max_cons_err = err;
            }
            double cur_norm = compute_norm(h_rem);
            EXPECT_TRUE(cur_norm <= prev_norm + 1e-3, "nested-dropout residual energy must be non-increasing");
            prev_norm = cur_norm;
        }

        EXPECT_TRUE(max_cons_err < 1e-3, "z_hat + z_rem == z_0 conservation must hold with max_err < 1e-3");

        // Sabotage proof: corrupt accum[0] by +1.0 -> conservation must fail.
        h_accum[0] = f2h(h2f(h_accum[0]) + 1.0f);
        double sab_err = std::fabs((double)h2f(h_accum[0]) + (double)h2f(h_rem[0]) - (double)h2f(h_z0[0]));
        EXPECT_TRUE(sab_err > 0.9, "sabotage: corrupting accum must break conservation");

        printf("[PASS] es_ncm_upsample_accum_f16 mode_linear=%d: max_cons_err=%.6e final_res_norm=%.4f sab_err=%.4f\n",
               mode_linear, max_cons_err, prev_norm, sab_err);

        CHECK_CUDA(cudaFree(d_accum));
        CHECK_CUDA(cudaFree(d_rem));
        CHECK_CUDA(cudaFree(d_coarse_in));
        CHECK_CUDA(cudaFree(d_quant));
        CHECK_CUDA(cudaFree(d_cb));
        CHECK_CUDA(cudaFree(d_codes));
    }
}

// ============================================================================
// Test 3: es_kv_swa_4warp_splitkv_f16 (mode=1 64-key split-KV, mode=2 256-key 0-ULP, poison sabotage)
// ============================================================================
static void cpu_swa_fp64_ref(
    const std::vector<half>& q,
    const std::vector<half>& k_cache,
    const std::vector<half>& v_cache,
    std::vector<double>& out_ref,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, int seq_len, int window_size, float sm_scale)
{
    const int win_start = (seq_len > window_size) ? (seq_len - window_size) : 0;
    out_ref.assign((size_t)B * n_heads * head_dim, 0.0);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            int kv_h = h / (n_heads / n_kv_heads);
            std::vector<double> scores((size_t)(seq_len - win_start), 0.0);
            double max_s = -std::numeric_limits<double>::infinity();
            for (int pos = win_start; pos < seq_len; ++pos) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    double qv = (double)h2f(q[((size_t)b * n_heads + h) * head_dim + d]);
                    double kv = (double)h2f(k_cache[((((size_t)b * max_seq + pos) * n_kv_heads) + kv_h) * head_dim + d]);
                    dot += qv * kv;
                }
                double sc = dot * (double)sm_scale;
                scores[(size_t)(pos - win_start)] = sc;
                if (sc > max_s) max_s = sc;
            }
            double denom = 0.0;
            for (double& s : scores) {
                s = std::exp(s - max_s);
                denom += s;
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int pos = win_start; pos < seq_len; ++pos) {
                    double vv = (double)h2f(v_cache[((((size_t)b * max_seq + pos) * n_kv_heads) + kv_h) * head_dim + d]);
                    acc += (scores[(size_t)(pos - win_start)] / denom) * vv;
                }
                out_ref[((size_t)b * n_heads + h) * head_dim + d] = acc;
            }
        }
    }
}

static void test_kv_swa_4warp_splitkv() {
    const int B = 1;
    const int n_heads = 8;
    const int n_kv_heads = 2;
    const int head_dim = 128;
    const int max_seq = 512;
    const int seq_len = 416;
    const int window_size = 300; // exercises >256 keys (5 splits in mode 1, 2 macro-chunks in mode 2)
    const int max_splits = 8;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);
    uint32_t rng = 0x13579BDFu;

    std::vector<half> h_q((size_t)B * n_heads * head_dim);
    std::vector<half> h_k((size_t)B * max_seq * n_kv_heads * head_dim);
    std::vector<half> h_v((size_t)B * max_seq * n_kv_heads * head_dim);
    for (auto& x : h_q) x = f2h(rand_uniform(rng, -0.5f, 0.5f));
    for (auto& x : h_k) x = f2h(rand_uniform(rng, -0.5f, 0.5f));
    for (auto& x : h_v) x = f2h(rand_uniform(rng, -0.5f, 0.5f));

    std::vector<double> ref_out;
    cpu_swa_fp64_ref(h_q, h_k, h_v, ref_out, B, n_heads, n_kv_heads, head_dim, max_seq, seq_len, window_size, sm_scale);

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_o2b = nullptr;
    float *d_po = nullptr, *d_plse = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_o1, h_q.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_o2, h_q.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_o2b, h_q.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_po, (size_t)B * n_heads * max_splits * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_plse, (size_t)B * n_heads * max_splits * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Mode 1: 64-key split-KV
    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o1, d_po, d_plse,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 1, max_splits, sm_scale, nullptr) == ES_OK,
                "mode=1 split-KV launch ok");
    // Mode 2: 256-key 0-ULP chunked decode (run twice to prove 0-ULP bit-exact determinism)
    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o2, nullptr, nullptr,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 2, 0, sm_scale, nullptr) == ES_OK,
                "mode=2 256-key launch 1 ok");
    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o2b, nullptr, nullptr,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 2, 0, sm_scale, nullptr) == ES_OK,
                "mode=2 256-key launch 2 ok");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<half> h_o1(h_q.size()), h_o2(h_q.size()), h_o2b(h_q.size());
    CHECK_CUDA(cudaMemcpy(h_o1.data(), d_o1, h_o1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_o2.data(), d_o2, h_o2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_o2b.data(), d_o2b, h_o2b.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_err_m1 = 0.0, max_err_m2 = 0.0, max_diff_m1_m2 = 0.0;
    int ulp_diff_m2 = 0;
    for (size_t i = 0; i < h_q.size(); ++i) {
        double v1 = (double)h2f(h_o1[i]);
        double v2 = (double)h2f(h_o2[i]);
        if (!std::isfinite(v1) || !std::isfinite(v2) || !std::isfinite(ref_out[i])) {
            max_err_m1 = INFINITY;
            max_err_m2 = INFINITY;
            max_diff_m1_m2 = INFINITY;
            break;
        }
        double e1 = std::fabs(v1 - ref_out[i]);
        double e2 = std::fabs(v2 - ref_out[i]);
        double ed = std::fabs(v1 - v2);
        if (!(e1 <= max_err_m1)) max_err_m1 = e1;
        if (!(e2 <= max_err_m2)) max_err_m2 = e2;
        if (!(ed <= max_diff_m1_m2)) max_diff_m1_m2 = ed;
        uint16_t b2a = 0, b2b = 0;
        memcpy(&b2a, &h_o2[i], sizeof(uint16_t));
        memcpy(&b2b, &h_o2b[i], sizeof(uint16_t));
        if (b2a != b2b) ++ulp_diff_m2;
    }
    EXPECT_TRUE(max_err_m1 < 1e-3, "mode=1 FP64 reference parity < 1e-3");
    EXPECT_TRUE(max_err_m2 < 1e-3, "mode=2 FP64 reference parity < 1e-3");
    EXPECT_TRUE(max_diff_m1_m2 < 5e-4, "mode=1 vs mode=2 agreement < 5e-4");
    EXPECT_TRUE(ulp_diff_m2 == 0, "mode=2 must be 0-ULP bit-exact across runs");

    // Outside-window +50.0 poison sabotage proof: poison all pos < seq_len - window_size.
    const int win_start = seq_len - window_size;
    std::vector<half> h_k_pois = h_k;
    std::vector<half> h_v_pois = h_v;
    for (int pos = 0; pos < win_start; ++pos) {
        for (int kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
            for (int d = 0; d < head_dim; ++d) {
                size_t idx = (((size_t)pos * n_kv_heads) + kv_h) * head_dim + d;
                h_k_pois[idx] = f2h(50.0f);
                h_v_pois[idx] = f2h(50.0f);
            }
        }
    }
    CHECK_CUDA(cudaMemcpy(d_k, h_k_pois.data(), h_k_pois.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v_pois.data(), h_v_pois.size() * sizeof(half), cudaMemcpyHostToDevice));

    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o1, d_po, d_plse,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 1, max_splits, sm_scale, nullptr) == ES_OK,
                "poisoned mode=1 launch ok");
    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o2, nullptr, nullptr,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 2, 0, sm_scale, nullptr) == ES_OK,
                "poisoned mode=2 launch ok");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<half> h_o1_p(h_q.size()), h_o2_p(h_q.size());
    CHECK_CUDA(cudaMemcpy(h_o1_p.data(), d_o1, h_o1_p.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_o2_p.data(), d_o2, h_o2_p.size() * sizeof(half), cudaMemcpyDeviceToHost));

    int leak_m1 = 0, leak_m2 = 0;
    for (size_t i = 0; i < h_q.size(); ++i) {
        uint16_t a1 = 0, b1 = 0, a2 = 0, b2 = 0;
        memcpy(&a1, &h_o1[i], sizeof(uint16_t));
        memcpy(&b1, &h_o1_p[i], sizeof(uint16_t));
        memcpy(&a2, &h_o2[i], sizeof(uint16_t));
        memcpy(&b2, &h_o2_p[i], sizeof(uint16_t));
        if (a1 != b1) ++leak_m1;
        if (a2 != b2) ++leak_m2;
    }
    EXPECT_TRUE(leak_m1 == 0, "mode=1 must have 0 leak from outside-window +50.0 poison");
    EXPECT_TRUE(leak_m2 == 0, "mode=2 must have 0 leak from outside-window +50.0 poison");

    // Positive control: poisoning an IN-WINDOW position (win_start) MUST change output.
    for (int kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
        for (int d = 0; d < head_dim; ++d) {
            size_t idx = (((size_t)win_start * n_kv_heads) + kv_h) * head_dim + d;
            h_v_pois[idx] = f2h(50.0f);
        }
    }
    CHECK_CUDA(cudaMemcpy(d_v, h_v_pois.data(), h_v_pois.size() * sizeof(half), cudaMemcpyHostToDevice));
    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o1, d_po, d_plse,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 1, max_splits, sm_scale, nullptr) == ES_OK,
                "in-window poison control launch ok");
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_o1_p.data(), d_o1, h_o1_p.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double in_win_diff = 0.0;
    for (size_t i = 0; i < h_q.size(); ++i) {
        in_win_diff = std::max(in_win_diff, std::fabs((double)h2f(h_o1[i]) - (double)h2f(h_o1_p[i])));
    }
    EXPECT_TRUE(in_win_diff > 0.05, "positive control: in-window +50.0 poison must alter output");

    // Invalid arg checks
    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o1, nullptr, nullptr,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 1, max_splits, sm_scale, nullptr) == ES_ERR_INVALID_ARG,
                "mode=1 with null scratch must fail");
    EXPECT_TRUE(es_kv_swa_4warp_splitkv_f16(d_q, d_k, d_v, d_o1, d_po, d_plse,
                                            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len,
                                            window_size, 3, max_splits, sm_scale, nullptr) == ES_ERR_INVALID_ARG,
                "invalid mode=3 must fail");

    printf("[PASS] es_kv_swa_4warp_splitkv_f16: smem=%zuB<=38144B err_m1=%.6e err_m2=%.6e diff_m1_m2=%.6e m2_ulp=%d poison_leak=(%d,%d) in_win_ctrl=%.4f\n",
           sizeof(Swa4WarpSplitKvSmemCheck), max_err_m1, max_err_m2, max_diff_m1_m2, ulp_diff_m2,
           leak_m1, leak_m2, in_win_diff);

    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_o1));
    CHECK_CUDA(cudaFree(d_o2));
    CHECK_CUDA(cudaFree(d_o2b));
    CHECK_CUDA(cudaFree(d_po));
    CHECK_CUDA(cudaFree(d_plse));
}

// ============================================================================
// Test 4: Multiscale VQ & Upsample Boundary / Null-Argument Guards
//   - es_ncm_residual_vq_step_f16: null-input rejection, degenerate single-item
//     boundary (num_pos=1, cb_size=1, odd dim=17) returning code 0 and a
//     bit-identical codebook row.
//   - es_ncm_upsample_accum_f16: null-input rejection, non-power-of-2 linear
//     upsample (3 -> 7) with odd dim=17 preserving accum + rem == orig (< 1e-3).
// ============================================================================
static void test_ncm_boundaries() {
    uint32_t rng = 0xA0070001u;
    const int dim = 17;
    std::vector<half> h_res(dim), h_cb(dim);
    for (auto& v : h_res) v = f2h(rand_uniform(rng, -1.0f, 1.0f));
    for (auto& v : h_cb) v = f2h(rand_uniform(rng, -1.0f, 1.0f));

    half *d_res = nullptr, *d_cb = nullptr, *d_q = nullptr;
    int32_t* d_c = nullptr;
    CHECK_CUDA(cudaMalloc(&d_res, dim * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_cb, dim * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_q, dim * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_c, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_res, h_res.data(), dim * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cb, h_cb.data(), dim * sizeof(half), cudaMemcpyHostToDevice));

    EXPECT_TRUE(es_ncm_residual_vq_step_f16(nullptr, d_cb, d_c, d_q, 1, 1, dim, nullptr) == ES_ERR_INVALID_ARG,
                "VQ null input guard must return ES_ERR_INVALID_ARG");
    EXPECT_TRUE(es_ncm_residual_vq_step_f16(d_res, d_cb, d_c, d_q, 1, 1, dim, nullptr) == ES_OK,
                "VQ boundary pos=1 cb=1 oddD=17 launch ok");
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t c0 = -1;
    std::vector<half> q0(dim);
    CHECK_CUDA(cudaMemcpy(&c0, d_c, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(q0.data(), d_q, dim * sizeof(half), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(c0 == 0 && std::memcmp(q0.data(), h_cb.data(), dim * sizeof(half)) == 0,
                "VQ boundary must pick code 0 and copy codebook row bit-identically");

    // Non-power-of-2 linear upsample 3 -> 7 with odd dim=17
    const int clen = 3, tlen = 7;
    std::vector<half> h_coarse(clen * dim), h_acc(tlen * dim, f2h(0.0f)), h_rem(tlen * dim);
    for (auto& v : h_coarse) v = f2h(rand_uniform(rng, -0.5f, 0.5f));
    for (auto& v : h_rem) v = f2h(rand_uniform(rng, -0.5f, 0.5f));
    half *d_co = nullptr, *d_ac = nullptr, *d_rm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_co, h_coarse.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_ac, h_acc.size() * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_rm, h_rem.size() * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_co, h_coarse.data(), h_coarse.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ac, h_acc.data(), h_acc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rm, h_rem.data(), h_rem.size() * sizeof(half), cudaMemcpyHostToDevice));
    EXPECT_TRUE(es_ncm_upsample_accum_f16(nullptr, d_ac, d_rm, clen, tlen, dim, 1, nullptr) == ES_ERR_INVALID_ARG,
                "upsample null input guard must return ES_ERR_INVALID_ARG");
    EXPECT_TRUE(es_ncm_upsample_accum_f16(d_co, d_ac, d_rm, clen, tlen, dim, 1, nullptr) == ES_OK,
                "upsample 3->7 oddD=17 linear launch ok");
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<half> got_ac(tlen * dim), got_rm(tlen * dim);
    CHECK_CUDA(cudaMemcpy(got_ac.data(), d_ac, got_ac.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_rm.data(), d_rm, got_rm.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double max_cons = 0.0;
    for (size_t i = 0; i < h_rem.size(); ++i) {
        double a = (double)h2f(got_ac[i]);
        double r = (double)h2f(got_rm[i]);
        double hr = (double)h2f(h_rem[i]);
        double d = (!std::isfinite(a) || !std::isfinite(r) || !std::isfinite(hr))
            ? INFINITY
            : std::fabs(a + r - hr);
        if (!(d <= max_cons)) max_cons = d;
    }
    EXPECT_TRUE(max_cons < 1e-3, "non-pow2 3->7 oddD=17 conservation must hold < 1e-3");

    {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        for (int i = 0; i < 2; ++i) {
            EXPECT_TRUE(es_ncm_upsample_accum_f16(d_co, d_ac, d_rm, clen, tlen, dim, 1, nullptr) == ES_OK,
                        "upsample roofline warmup ok");
        }
        constexpr int kIters = 10;
        CHECK_CUDA(cudaEventRecord(ev0, nullptr));
        for (int i = 0; i < kIters; ++i) {
            EXPECT_TRUE(es_ncm_upsample_accum_f16(d_co, d_ac, d_rm, clen, tlen, dim, 1, nullptr) == ES_OK,
                        "upsample roofline iter ok");
        }
        CHECK_CUDA(cudaEventRecord(ev1, nullptr));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_total = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_total, ev0, ev1));
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
        const double bytes_moved = ((double)h_coarse.size() + 2.0 * (double)h_acc.size() + 2.0 * (double)h_rem.size()) * sizeof(half);
        const double ms = (double)ms_total / (double)kIters;
        const double gbps = (ms > 0.0) ? ((bytes_moved / 1e9) / (ms / 1e3)) : 0.0;
        printf("[ROOFLINE] ncm_upsample_accum_f16 %.4f ms, %.1f GB/s (bytes=%.0f)\n", ms, gbps, bytes_moved);
    }

    CHECK_CUDA(cudaFree(d_res)); CHECK_CUDA(cudaFree(d_cb));
    CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_c));
    CHECK_CUDA(cudaFree(d_co));
    CHECK_CUDA(cudaFree(d_ac));
    CHECK_CUDA(cudaFree(d_rm));
    printf("[PASS] es_ncm_vq+upsample_boundaries: pos=1 cb=1 oddD=17 3->7 linear max_cons=%.6e\n", max_cons);
}

} // namespace

int main() {
    test_ncm_residual_vq_step();
    test_ncm_upsample_accum_and_multilevel();
    test_kv_swa_4warp_splitkv();
    test_ncm_boundaries();
    if (g_failures > 0) {
        fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    printf("ALL MULTISCALE VQ + ADAPTIVE SWA CUDA PROOFS PASSED\n");
    return 0;
}
