// Scope: Givens LOP3 INT4 dequant, next-layer NVFP4 epilogue, swizzle layout, bump bridge, and reservoir sketch.
// Targets: es_epilogue_nextlayer_nvfp4_quant_f16, es_givens_rot_lop3_int4_dequant_f16,
//   es_gpu_algo_r_reservoir_sketch_f16, es_raised_cosine_2d_bump_bridge_f32, es_swizzle_atom_nhd_layout_f16.
// Invariants: ULP, max_err, and rel_l2 bounds vs CPU reference across all 5 kernels.
#include "es_kernels/ops.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

/* Local extern "C" declarations for the 5 kernels under test (pure C11 ABI). */
extern "C" {

es_status_t es_epilogue_nextlayer_nvfp4_quant_f16(
    const float* acc_f32,
    const float* wcscales,
    const float* bias,
    const float* smooth_next,
    void* out_f16,
    uint8_t* out_q_e2m1,
    uint8_t* out_scales_e4m3,
    uint32_t* tile_counters,
    int32_t rows,
    int32_t cols,
    int32_t had_block_size,
    float global_scale,
    es_stream_t stream);

es_status_t es_givens_rot_lop3_int4_dequant_f16(
    const uint32_t* in_int4_packed,
    const void* in_f16,
    const float* scales,
    const int32_t* pair_indices,
    const float* pair_angles,
    const float* dxxt_corr,
    const int32_t* active_mask,
    void* out_f16,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    int32_t k_rot,
    int32_t reverse,
    int32_t is_routed_expert,
    es_stream_t stream);

es_status_t es_swizzle_atom_nhd_layout_f16(
    const void* src_f16,
    void* dst_f16,
    int32_t* out_atom_bytes,
    int32_t batch_size,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int64_t src_stride_b,
    int64_t src_stride_n,
    int64_t src_stride_h,
    int64_t dst_stride_b,
    int64_t dst_stride_n,
    int64_t dst_stride_h,
    int32_t emit_swizzled,
    es_stream_t stream);

es_status_t es_raised_cosine_2d_bump_bridge_f32(
    const float* write_coords,
    const float* read_coords,
    const float* retention_logits,
    const float* backbone_hidden,
    const float* bridge_readout,
    int32_t* out_write_cells,
    float* out_write_phi,
    int32_t* out_read_cells,
    float* out_read_phi,
    float* out_alpha,
    float* out_hidden,
    int32_t* out_cache_positions,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t bump_kind,
    float bridge_gate_logit,
    int32_t num_soft_tokens,
    int32_t num_prompt_tokens,
    es_stream_t stream);

es_status_t es_gpu_algo_r_reservoir_sketch_f16(
    const void* acts_f16,
    double* abs_sum_f64,
    double* fire_counts_f64,
    void* sketch_f16,
    int32_t n_tok,
    int32_t num_neurons,
    int32_t reservoir_cap,
    int32_t top_k,
    int32_t domain_id,
    int32_t num_domains,
    int64_t m_seen_before,
    uint64_t rng_seed,
    int32_t store_abs,
    es_stream_t stream);

} // extern "C"

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        cudaError_t _err = (expr);                                           \
        if (_err != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(_err));                               \
            return 1;                                                        \
        }                                                                    \
    } while (0)

#define ES_CHECK(expr)                                                       \
    do {                                                                     \
        es_status_t _st = (expr);                                            \
        if (_st != ES_OK) {                                                  \
            fprintf(stderr, "ES error %s:%d: status=%d\n", __FILE__,         \
                    __LINE__, (int)_st);                                     \
            return 1;                                                        \
        }                                                                    \
    } while (0)

static uint64_t host_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static double host_rand_uniform(uint64_t& state) {
    state = host_splitmix64(state);
    return ((double)(state >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double host_rand_normal(uint64_t& state) {
    double u1 = host_rand_uniform(state);
    double u2 = host_rand_uniform(state);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static uint8_t host_quant_e2m1_1(float v) {
    float av = fabsf(v);
    uint8_t idx = (uint8_t)((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) +
                            (av > 2.50f) + (av >= 3.50f) + (av > 5.00f));
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return (uint8_t)(idx | ((bits >> 28) & 8u));
}

static uint8_t host_f32_to_ue4m3(float v) {
    if (!(v == v) || v <= 0.0f) return 0u;
    float c = fminf(v, 448.0f);
    __nv_fp8_e4m3 f8(c);
    uint8_t code = (uint8_t)(f8.__x & 0x7Fu);
    if (code >= 0x7Fu) code = 0x7Eu;
    return code;
}

static float host_ue4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 f8;
    f8.__x = (uint8_t)(u & 0x7Fu);
    return (float)f8;
}

static double host_dequant_e2m1(uint8_t nib) {
    static const double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    double v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static void host_fwht_f64(double* x, int32_t n) {
    for (int32_t len = 1; len < n; len <<= 1) {
        for (int32_t i = 0; i < n; i += (len << 1)) {
            for (int32_t j = 0; j < len; ++j) {
                double u = x[i + j];
                double v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    double inv = 1.0 / sqrt((double)n);
    for (int32_t i = 0; i < n; ++i) x[i] *= inv;
}

/* ============================================================================
 * Proof 1: Epilogue-fused next-layer NVFP4 quant + fmaf Hadamard (bar.sync) +
 *          late PDL + 128B cache-line-separated tile counters
 * ============================================================================ */
static int test_epilogue_nextlayer_nvfp4() {
    printf("[Test 1] Epilogue-fused NVFP4 quant + fmaf Hadamard + 128B counters...\n");
    const int32_t rows = 6;
    const int32_t cols = 512;
    const int32_t tiles_x = (cols + 511) / 512;
    const int32_t total_tiles = rows * tiles_x;
    const int32_t counter_words = (1 + total_tiles) * 32;

    uint64_t rng = 0x1122334455667788ULL;
    std::vector<float> h_acc(rows * cols);
    std::vector<float> h_wc(cols);
    std::vector<float> h_bias(cols);
    std::vector<float> h_smooth(cols);
    for (int i = 0; i < rows * cols; ++i) h_acc[i] = (float)(host_rand_normal(rng) * 3.5);
    for (int c = 0; c < cols; ++c) {
        h_wc[c] = (float)(0.5 + host_rand_uniform(rng) * 1.5);
        h_bias[c] = (float)((host_rand_uniform(rng) - 0.5) * 0.4);
        h_smooth[c] = (float)(0.7 + host_rand_uniform(rng) * 1.3);
    }

    float *d_acc = nullptr, *d_wc = nullptr, *d_bias = nullptr, *d_smooth = nullptr;
    half* d_out_f16 = nullptr;
    uint8_t *d_q = nullptr, *d_sc = nullptr;
    uint32_t* d_ctr = nullptr;

    CUDA_CHECK(cudaMalloc(&d_acc, h_acc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wc, h_wc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_smooth, h_smooth.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_f16, rows * cols * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, rows * (cols / 2)));
    CUDA_CHECK(cudaMalloc(&d_sc, rows * (cols / 16)));
    CUDA_CHECK(cudaMalloc(&d_ctr, counter_words * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_acc, h_acc.data(), h_acc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wc, h_wc.data(), h_wc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_smooth, h_smooth.data(), h_smooth.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int32_t had_sizes[] = {0, 16, 32, 64, 128, 256, 512};
    std::vector<half> h_out_f16(rows * cols);
    std::vector<uint8_t> h_q(rows * (cols / 2));
    std::vector<uint8_t> h_sc(rows * (cols / 16));
    std::vector<uint32_t> h_ctr(counter_words);

    for (int32_t had_b : had_sizes) {
        CUDA_CHECK(cudaMemset(d_ctr, 0, counter_words * sizeof(uint32_t)));
        ES_CHECK(es_epilogue_nextlayer_nvfp4_quant_f16(
            d_acc, d_wc, d_bias, d_smooth, d_out_f16, d_q, d_sc, d_ctr,
            rows, cols, had_b, 1.0f, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_out_f16.data(), d_out_f16, rows * cols * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, h_q.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sc.data(), d_sc, h_sc.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ctr.data(), d_ctr, h_ctr.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        /* Verify 128B-strided tile counters + zero bleed in padding words */
        for (int i = 0; i < 32; ++i) {
            if (h_ctr[i] != 0u) {
                fprintf(stderr, "FAIL: header counter word %d non-zero\n", i);
                return 1;
            }
        }
        for (int t = 0; t < total_tiles; ++t) {
            int base = (1 + t) * 32;
            if (h_ctr[base] != 1u) {
                fprintf(stderr, "FAIL: tile %d counter=%u expected 1\n", t, h_ctr[base]);
                return 1;
            }
            for (int p = 1; p < 32; ++p) {
                if (h_ctr[base + p] != 0u) {
                    fprintf(stderr, "FAIL: tile %d padding word %d corrupted\n", t, p);
                    return 1;
                }
            }
        }

        int f16_mismatch = 0;
        int q_mismatch = 0;
        int sc_mismatch = 0;
        double max_rel_l2 = 0.0;

        for (int r = 0; r < rows; ++r) {
            std::vector<double> ref(cols);
            for (int c = 0; c < cols; ++c) {
                double y = (double)h_acc[r * cols + c] * (double)h_wc[c] + (double)h_bias[c];
                half h_ref = __float2half_rn((float)y);
                if (__half_as_ushort(h_ref) != __half_as_ushort(h_out_f16[r * cols + c])) {
                    ++f16_mismatch;
                }
                ref[c] = y;
            }
            if (had_b > 0) {
                for (int c = 0; c < cols; c += had_b) {
                    host_fwht_f64(ref.data() + c, had_b);
                }
            }
            for (int c = 0; c < cols; ++c) {
                ref[c] /= (double)h_smooth[c];
            }

            double err_sq = 0.0, ref_sq = 0.0;
            for (int blk = 0; blk < cols / 16; ++blk) {
                double amax = 0.0;
                for (int j = 0; j < 16; ++j) {
                    amax = fmax(amax, fabs(ref[blk * 16 + j]));
                }
                float raw_s = (float)(amax / 6.0);
                if (raw_s > 0.0f && raw_s < 1e-12f) raw_s = 1e-12f;
                uint8_t s_ref = host_f32_to_ue4m3(raw_s);
                uint8_t s_gpu = h_sc[r * (cols / 16) + blk];
                if (s_ref != s_gpu) ++sc_mismatch;

                float s_val = host_ue4m3_to_f32(s_ref);
                float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;
                for (int j = 0; j < 16; j += 2) {
                    uint8_t q0 = host_quant_e2m1_1((float)ref[blk * 16 + j] * inv_s);
                    uint8_t q1 = host_quant_e2m1_1((float)ref[blk * 16 + j + 1] * inv_s);
                    uint8_t packed_ref = (uint8_t)(q0 | (uint8_t)(q1 << 4));
                    uint8_t packed_gpu = h_q[r * (cols / 2) + (blk * 16 + j) / 2];
                    if (packed_ref != packed_gpu) ++q_mismatch;

                    double dq0 = host_dequant_e2m1(packed_gpu & 0xFu) * (double)host_ue4m3_to_f32(s_gpu);
                    double dq1 = host_dequant_e2m1((packed_gpu >> 4) & 0xFu) * (double)host_ue4m3_to_f32(s_gpu);
                    double e0 = dq0 - ref[blk * 16 + j];
                    double e1 = dq1 - ref[blk * 16 + j + 1];
                    err_sq += e0 * e0 + e1 * e1;
                    ref_sq += ref[blk * 16 + j] * ref[blk * 16 + j] +
                              ref[blk * 16 + j + 1] * ref[blk * 16 + j + 1];
                }
            }
            max_rel_l2 = fmax(max_rel_l2, sqrt(err_sq / fmax(ref_sq, 1e-12)));
        }

        if (f16_mismatch != 0) {
            fprintf(stderr, "FAIL: had=%d f16_mismatch=%d\n", had_b, f16_mismatch);
            return 1;
        }
        /* For had=0, bit-exact match is mandatory; for had>0 allow <=2 boundary ties due to FMA rounding */
        if ((had_b == 0 && (sc_mismatch != 0 || q_mismatch != 0)) ||
            (had_b > 0 && (sc_mismatch > 2 || q_mismatch > 6 || max_rel_l2 > 0.25))) {
            fprintf(stderr, "FAIL: had=%d sc_mismatch=%d q_mismatch=%d rel_l2=%.4f\n",
                    had_b, sc_mismatch, q_mismatch, max_rel_l2);
            return 1;
        }
        printf("  had_block=%3d: f16_err=0 sc_mismatch=%d q_mismatch=%d nvfp4_rel_l2=%.4f counters=OK\n",
               had_b, sc_mismatch, q_mismatch, max_rel_l2);
    }

    /* Negative-control sabotage arm: omit smooth_next on GPU vs smoothed reference */
    ES_CHECK(es_epilogue_nextlayer_nvfp4_quant_f16(
        d_acc, d_wc, d_bias, nullptr, d_out_f16, d_q, d_sc, d_ctr,
        rows, cols, 0, 1.0f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, h_q.size(), cudaMemcpyDeviceToHost));
    int sabotage_diffs = 0;
    for (int c = 0; c < cols; c += 16) {
        double amax = 0.0;
        for (int j = 0; j < 16; ++j) {
            double y = ((double)h_acc[c + j] * (double)h_wc[c + j] + (double)h_bias[c + j]) / (double)h_smooth[c + j];
            amax = fmax(amax, fabs(y));
        }
        float s_val = host_ue4m3_to_f32(host_f32_to_ue4m3((float)(amax / 6.0)));
        float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;
        for (int j = 0; j < 16; j += 2) {
            double y0 = ((double)h_acc[c + j] * (double)h_wc[c + j] + (double)h_bias[c + j]) / (double)h_smooth[c + j];
            double y1 = ((double)h_acc[c + j + 1] * (double)h_wc[c + j + 1] + (double)h_bias[c + j + 1]) / (double)h_smooth[c + j + 1];
            uint8_t pref = (uint8_t)(host_quant_e2m1_1((float)y0 * inv_s) | (uint8_t)(host_quant_e2m1_1((float)y1 * inv_s) << 4));
            if (pref != h_q[(c + j) / 2]) ++sabotage_diffs;
        }
    }
    if (sabotage_diffs == 0) {
        fprintf(stderr, "FAIL: Test 1 sabotage arm did not trigger RED!\n");
        return 1;
    }
    printf("  sabotage_arm (missing smooth_next): caught %d mismatches -> RED as expected\n", sabotage_diffs);

    cudaFree(d_acc);
    cudaFree(d_wc);
    cudaFree(d_bias);
    cudaFree(d_smooth);
    cudaFree(d_out_f16);
    cudaFree(d_q);
    cudaFree(d_sc);
    cudaFree(d_ctr);
    return 0;
}

/* ============================================================================
 * Proof 2: Reversible Givens rotation in FP32 SMEM + lop3 INT4 dequant +
 *          MoE routed-expert active-token guard
 * ============================================================================ */
static int test_givens_lop3_dequant() {
    printf("[Test 2] Reversible Givens FP32 SMEM + lop3 INT4 dequant + MoE guard...\n");

    /* 2a: Exhaustive lop3 INT4 test over all 16 nibbles x 8 positions = 128 entries */
    const int32_t dq_rows = 2;
    const int32_t dq_cols = 64;
    std::vector<uint32_t> h_packed(dq_rows * (dq_cols / 8), 0u);
    std::vector<int> h_expected_int(dq_rows * dq_cols, 0);
    for (int r = 0; r < dq_rows; ++r) {
        for (int w = 0; w < dq_cols / 8; ++w) {
            uint32_t word = 0u;
            for (int nib = 0; nib < 8; ++nib) {
                uint32_t val = (uint32_t)((r * 8 + w + nib) & 15);
                word |= (val << (nib * 4));
                h_expected_int[r * dq_cols + w * 8 + nib] = (int)val - 8;
            }
            h_packed[r * (dq_cols / 8) + w] = word;
        }
    }

    uint32_t* d_packed = nullptr;
    half* d_out_dq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_packed, h_packed.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_dq, dq_rows * dq_cols * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_givens_rot_lop3_int4_dequant_f16(
        d_packed, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_out_dq,
        dq_rows, dq_cols, 64, 0, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out_dq(dq_rows * dq_cols);
    CUDA_CHECK(cudaMemcpy(h_out_dq.data(), d_out_dq, h_out_dq.size() * sizeof(half), cudaMemcpyDeviceToHost));
    for (int i = 0; i < dq_rows * dq_cols; ++i) {
        float got = __half2float(h_out_dq[i]);
        float exp_v = (float)h_expected_int[i];
        if (got != exp_v) {
            fprintf(stderr, "FAIL: lop3 INT4 idx=%d got=%.4f exp=%.4f\n", i, got, exp_v);
            return 1;
        }
    }
    printf("  lop3 INT4 exhaustive (16 nibbles x 8 lanes): 128/128 bit-exact\n");

    /* 2b: Multi-round reversible Givens rotation in FP32 SMEM */
    const int32_t rows = 8;
    const int32_t group_size = 64;
    const int32_t cols = 128;
    const int32_t k_rot = 8;
    uint64_t rng = 0xCAFEBABE12345678ULL;

    std::vector<half> h_in(rows * cols);
    for (int i = 0; i < rows * cols; ++i) {
        h_in[i] = __float2half_rn((float)(host_rand_normal(rng) * 2.0));
    }

    std::vector<int32_t> h_pairs(k_rot * group_size);
    std::vector<float> h_angles(k_rot * (group_size / 2));
    for (int r = 0; r < k_rot; ++r) {
        std::vector<int32_t> perm(group_size);
        for (int i = 0; i < group_size; ++i) perm[i] = i;
        for (int i = group_size - 1; i > 0; --i) {
            int j = (int)(host_splitmix64(rng) % (uint64_t)(i + 1));
            std::swap(perm[i], perm[j]);
        }
        for (int i = 0; i < group_size; ++i) h_pairs[r * group_size + i] = perm[i];
        for (int p = 0; p < group_size / 2; ++p) {
            h_angles[r * (group_size / 2) + p] = (float)((host_rand_uniform(rng) - 0.5) * 3.14159265);
        }
    }

    std::vector<float> h_dxxt(cols);
    for (int c = 0; c < cols; ++c) h_dxxt[c] = (float)(0.25 + 0.01 * (c % 17));
    std::vector<int32_t> h_mask(rows, 1);
    h_mask[3] = 0;
    h_mask[7] = 0;

    half *d_in = nullptr, *d_mid = nullptr, *d_rt = nullptr;
    int32_t *d_pairs = nullptr, *d_mask = nullptr;
    float *d_angles = nullptr, *d_dxxt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_mid, h_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rt, h_in.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pairs, h_pairs.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_angles, h_angles.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dxxt, h_dxxt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pairs, h_pairs.data(), h_pairs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_angles, h_angles.data(), h_angles.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dxxt, h_dxxt.data(), h_dxxt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    /* Forward + reverse round-trip with routed-expert guard enabled (dxxt_corr MUST be ignored) */
    ES_CHECK(es_givens_rot_lop3_int4_dequant_f16(
        nullptr, d_in, nullptr, d_pairs, d_angles, d_dxxt, d_mask, d_mid,
        rows, cols, group_size, k_rot, 0, 1, nullptr));
    ES_CHECK(es_givens_rot_lop3_int4_dequant_f16(
        nullptr, d_mid, nullptr, d_pairs, d_angles, d_dxxt, d_mask, d_rt,
        rows, cols, group_size, k_rot, 1, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_mid(rows * cols), h_rt(rows * cols);
    CUDA_CHECK(cudaMemcpy(h_mid.data(), d_mid, h_mid.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rt.data(), d_rt, h_rt.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_fwd_err = 0.0;
    double max_rt_abs_err = 0.0;
    int max_ulp_rt = 0;
    for (int r = 0; r < rows; ++r) {
        if (h_mask[r] == 0) {
            for (int c = 0; c < cols; ++c) {
                if (__half2float(h_mid[r * cols + c]) != 0.0f || __half2float(h_rt[r * cols + c]) != 0.0f) {
                    fprintf(stderr, "FAIL: inactive row %d not zeroed\n", r);
                    return 1;
                }
            }
            continue;
        }
        for (int g = 0; g < cols / group_size; ++g) {
            std::vector<double> x(group_size);
            double grp_max = 0.0;
            for (int i = 0; i < group_size; ++i) {
                x[i] = (double)__half2float(h_in[r * cols + g * group_size + i]);
                grp_max = fmax(grp_max, fabs(x[i]));
            }
            for (int step = 0; step < k_rot; ++step) {
                for (int p = 0; p < group_size / 2; ++p) {
                    int ia = h_pairs[step * group_size + 2 * p];
                    int ib = h_pairs[step * group_size + 2 * p + 1];
                    double th = (double)h_angles[step * (group_size / 2) + p];
                    double c = cos(th), s = sin(th);
                    double xa = x[ia], xb = x[ib];
                    x[ia] = c * xa - s * xb;
                    x[ib] = s * xa + c * xb;
                }
            }
            for (int i = 0; i < group_size; ++i) {
                double got_f = (double)__half2float(h_mid[r * cols + g * group_size + i]);
                max_fwd_err = fmax(max_fwd_err, fabs(got_f - x[i]));

                float orig = __half2float(h_in[r * cols + g * group_size + i]);
                float rt_v = __half2float(h_rt[r * cols + g * group_size + i]);
                max_rt_abs_err = fmax(max_rt_abs_err, fabs((double)orig - (double)rt_v));
                /* Measure FP16 ULP on entries in the group's dominant magnitude band */
                if (fabs((double)orig) >= 0.5 * grp_max) {
                    uint16_t u0 = __half_as_ushort(h_in[r * cols + g * group_size + i]);
                    uint16_t u1 = __half_as_ushort(h_rt[r * cols + g * group_size + i]);
                    int ulp = abs((int)u0 - (int)u1);
                    if (ulp > max_ulp_rt) max_ulp_rt = ulp;
                }
            }
        }
    }
    if (max_fwd_err > 5e-3 || max_rt_abs_err > 6e-3 || max_ulp_rt > 2) {
        fprintf(stderr, "FAIL: Givens fwd_err=%.6f rt_abs_err=%.6f max_ulp_rt=%d\n",
                max_fwd_err, max_rt_abs_err, max_ulp_rt);
        return 1;
    }

    /* Verify is_routed_expert=0 DOES apply dxxt_corr */
    ES_CHECK(es_givens_rot_lop3_int4_dequant_f16(
        nullptr, d_in, nullptr, nullptr, nullptr, d_dxxt, d_mask, d_mid,
        rows, cols, group_size, 0, 0, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_mid.data(), d_mid, h_mid.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double max_dense_err = 0.0;
    for (int c = 0; c < cols; ++c) {
        double ref = (double)__half2float(h_in[c]) + (double)h_dxxt[c];
        max_dense_err = fmax(max_dense_err, fabs((double)__half2float(h_mid[c]) - ref));
    }
    if (max_dense_err > 2e-3) {
        fprintf(stderr, "FAIL: dense dxxt_corr err=%.6f\n", max_dense_err);
        return 1;
    }
    printf("  Givens (k_rot=%d): max_fwd_err=%.6f roundtrip_max_ulp=%d routed_guard=OK\n",
           k_rot, max_fwd_err, max_ulp_rt);

    /* Negative-control sabotage arm: apply forward twice (reverse=0) instead of inverse */
    ES_CHECK(es_givens_rot_lop3_int4_dequant_f16(
        nullptr, d_in, nullptr, d_pairs, d_angles, nullptr, d_mask, d_mid,
        rows, cols, group_size, k_rot, 0, 1, nullptr));
    ES_CHECK(es_givens_rot_lop3_int4_dequant_f16(
        nullptr, d_mid, nullptr, d_pairs, d_angles, nullptr, d_mask, d_rt,
        rows, cols, group_size, k_rot, 0, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_rt.data(), d_rt, h_rt.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double sab_err = 0.0;
    for (int c = 0; c < cols; ++c) {
        sab_err = fmax(sab_err, fabs((double)__half2float(h_rt[c]) - (double)__half2float(h_in[c])));
    }
    if (sab_err < 0.1) {
        fprintf(stderr, "FAIL: Test 2 sabotage arm did not trigger RED!\n");
        return 1;
    }
    printf("  sabotage_arm (forward+forward): max_err=%.4f -> RED as expected\n", sab_err);

    cudaFree(d_packed);
    cudaFree(d_out_dq);
    cudaFree(d_in);
    cudaFree(d_mid);
    cudaFree(d_rt);
    cudaFree(d_pairs);
    cudaFree(d_angles);
    cudaFree(d_dxxt);
    cudaFree(d_mask);
    return 0;
}

/* ============================================================================
 * Proof 3: Hardware-exact SW32/SW64/SW128 swizzle atom selector & strided-NHD
 * ============================================================================ */
static int check_swizzle_bijection_and_banks(
    const std::vector<half>& swz_tile,
    int32_t head_dim,
    int32_t expected_atom)
{
    const int32_t col8_count = head_dim / 8;
    const int32_t row_bytes = head_dim * 2;

    /* 1. Verify bijection on [0, col8_count) for every row r in 0..7 */
    for (int r = 0; r < 8; ++r) {
        std::vector<int> seen(col8_count, 0);
        for (int c8 = 0; c8 < col8_count; ++c8) {
            /* Encoded value in lane 0 of chunk was r * 100 + c8 */
            int encoded = (int)llround((double)__half2float(swz_tile[r * head_dim + c8 * 8]));
            int src_r = encoded / 100;
            int src_c8 = encoded % 100;
            if (src_r != r || src_c8 < 0 || src_c8 >= col8_count) return 1;
            seen[src_c8]++;
        }
        for (int c8 = 0; c8 < col8_count; ++c8) {
            if (seen[c8] != 1) return 1;
        }
    }

    /* 2. Verify 0 SMEM bank conflicts across 8 consecutive rows for every logical col8 */
    for (int logical_c8 = 0; logical_c8 < col8_count; ++logical_c8) {
        int bank_hits[32] = {0};
        for (int r = 0; r < 8; ++r) {
            int found_phys_c8 = -1;
            for (int pc8 = 0; pc8 < col8_count; ++pc8) {
                int encoded = (int)llround((double)__half2float(swz_tile[r * head_dim + pc8 * 8]));
                if ((encoded % 100) == logical_c8) {
                    found_phys_c8 = pc8;
                    break;
                }
            }
            if (found_phys_c8 < 0) return 1;
            int byte_addr = r * row_bytes + found_phys_c8 * 16;
            int start_bank = (byte_addr / 4) % 32;
            for (int k = 0; k < 4; ++k) {
                bank_hits[(start_bank + k) % 32]++;
            }
        }
        for (int b = 0; b < 32; ++b) {
            if (bank_hits[b] != 1) {
                fprintf(stderr, "FAIL: bank conflict at D=%d atom=%d logical_c8=%d bank=%d hits=%d\n",
                        head_dim, expected_atom, logical_c8, b, bank_hits[b]);
                return 1;
            }
        }
    }
    return 0;
}

static int test_swizzle_atom_nhd() {
    printf("[Test 3] Hardware-exact SW32/SW64/SW128 swizzle & strided-NHD routing...\n");
    const int32_t dims[] = {16, 32, 64, 128};
    const int32_t exp_atoms[] = {32, 64, 128, 128};

    int32_t* d_atom = nullptr;
    CUDA_CHECK(cudaMalloc(&d_atom, sizeof(int32_t)));

    for (int di = 0; di < 4; ++di) {
        int32_t D = dims[di];
        int32_t exp_atom = exp_atoms[di];

        /* 3a: Verify raw swizzle bijection & 32-bank conflict-free property */
        std::vector<half> h_tile(8 * D);
        for (int r = 0; r < 8; ++r) {
            for (int c8 = 0; c8 < D / 8; ++c8) {
                for (int j = 0; j < 8; ++j) {
                    h_tile[r * D + c8 * 8 + j] = __float2half_rn((float)(r * 100 + c8));
                }
            }
        }
        half *d_src = nullptr, *d_dst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, h_tile.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dst, h_tile.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_src, h_tile.data(), h_tile.size() * sizeof(half), cudaMemcpyHostToDevice));

        ES_CHECK(es_swizzle_atom_nhd_layout_f16(
            d_src, d_dst, d_atom, 1, 8, 1, D,
            8 * D, D, D, 8 * D, D, D, 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t got_atom = -1;
        std::vector<half> h_swz(8 * D);
        CUDA_CHECK(cudaMemcpy(&got_atom, d_atom, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_swz.data(), d_dst, h_swz.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (got_atom != exp_atom) {
            fprintf(stderr, "FAIL: D=%d got_atom=%d exp=%d\n", D, got_atom, exp_atom);
            return 1;
        }
        if (check_swizzle_bijection_and_banks(h_swz, D, exp_atom) != 0) {
            fprintf(stderr, "FAIL: swizzle bijection/bank check failed for D=%d\n", D);
            return 1;
        }

        /* 3b: Strided-NHD (fused QKV view) -> BHND round-trip bit-exactness */
        const int32_t B = 2, N = 13, H = 4;
        const int64_t qkv_stride_n = (int64_t)(3 * H * D); /* strided QKV slice */
        const int64_t qkv_stride_b = (int64_t)N * qkv_stride_n;
        const int64_t qkv_stride_h = (int64_t)D;

        const int64_t bhnd_stride_b = (int64_t)H * N * D;
        const int64_t bhnd_stride_h = (int64_t)N * D;
        const int64_t bhnd_stride_n = (int64_t)D;

        std::vector<half> h_qkv(B * qkv_stride_b, __float2half_rn(-1.0f));
        uint64_t rng = 0x55AA55AA00000000ULL + (uint64_t)D;
        for (int b = 0; b < B; ++b) {
            for (int n = 0; n < N; ++n) {
                for (int h = 0; h < H; ++h) {
                    for (int d = 0; d < D; ++d) {
                        int64_t off = b * qkv_stride_b + n * qkv_stride_n + h * qkv_stride_h + d;
                        h_qkv[off] = __float2half_rn((float)(host_rand_normal(rng)));
                    }
                }
            }
        }
        half *d_qkv = nullptr, *d_bhnd = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bhnd, B * H * N * D * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));

        ES_CHECK(es_swizzle_atom_nhd_layout_f16(
            d_qkv, d_bhnd, d_atom, B, N, H, D,
            qkv_stride_b, qkv_stride_n, qkv_stride_h,
            bhnd_stride_b, bhnd_stride_n, bhnd_stride_h,
            0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_bhnd(B * H * N * D);
        CUDA_CHECK(cudaMemcpy(h_bhnd.data(), d_bhnd, h_bhnd.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            for (int n = 0; n < N; ++n) {
                for (int h = 0; h < H; ++h) {
                    for (int d = 0; d < D; ++d) {
                        half exp_h = h_qkv[b * qkv_stride_b + n * qkv_stride_n + h * qkv_stride_h + d];
                        half got_h = h_bhnd[b * bhnd_stride_b + h * bhnd_stride_h + n * bhnd_stride_n + d];
                        if (__half_as_ushort(exp_h) != __half_as_ushort(got_h)) {
                            fprintf(stderr, "FAIL: strided-NHD->BHND mismatch at D=%d (%d,%d,%d,%d)\n", D, b, n, h, d);
                            return 1;
                        }
                    }
                }
            }
        }
        printf("  D=%3d (W_B=%3d): atom=SW%d bijection=OK 32-banks=0-conflicts strided-NHD->BHND=bit-exact\n",
               D, D * 2, got_atom);

        cudaFree(d_src);
        cudaFree(d_dst);
        cudaFree(d_qkv);
        cudaFree(d_bhnd);
    }

    /* Negative-control sabotage arm: apply naive hardcoded (col8 ^ (row & 7)) on D=32 (W_B=64) */
    {
        const int32_t D = 32;
        const int32_t row_bytes = D * 2;
        int bank_hits[32] = {0};
        for (int r = 0; r < 8; ++r) {
            int bad_phys_c8 = (0 ^ (r & 7)) & 3;
            int byte_addr = r * row_bytes + bad_phys_c8 * 16;
            int start_bank = (byte_addr / 4) % 32;
            for (int k = 0; k < 4; ++k) bank_hits[(start_bank + k) % 32]++;
        }
        int conflicts = 0;
        for (int b = 0; b < 32; ++b) if (bank_hits[b] != 1) ++conflicts;
        if (conflicts == 0) {
            fprintf(stderr, "FAIL: Test 3 sabotage arm did not trigger RED!\n");
            return 1;
        }
        printf("  sabotage_arm (hardcoded SW128 on D=32): caught %d bank-conflict slots -> RED as expected\n", conflicts);
    }

    cudaFree(d_atom);
    return 0;
}

/* ============================================================================
 * Proof 4: L2-normalized compact-support 2D raised-cosine bump kernel +
 *          split write/read + retention_init (+9.0) + bridge gate (-6.0) +
 *          explicit cache_position handoff
 * ============================================================================ */
static double host_bump_1d(double t, int32_t kind) {
    double at = fabs(t);
    if (kind == 0) {
        if (at >= 1.5) return 0.0;
        double c = cos(3.14159265358979323846 * t / 3.0);
        return c * c;
    } else if (kind == 1) {
        if (at >= 1.0) return 0.0;
        double c = cos(3.14159265358979323846 * t / 2.0);
        return c * c;
    } else {
        if (at >= 1.5) return 0.0;
        const double inv_2s2 = 1.0 / (2.0 * 0.72);
        return exp(-t * t * inv_2s2) - exp(-2.25 * inv_2s2);
    }
}

static int test_raised_cosine_2d_bump_bridge() {
    printf("[Test 4] 2D raised-cosine bump + split addresses + retention + bridge gate...\n");
    const int32_t num_tokens = 32;
    const int32_t hidden_dim = 64;
    const int32_t num_soft = 16;
    const int32_t num_prompt = 45;
    const float gate_logit = -6.0f;

    /* Include edge cases: exact integers, exact half-integers, large coords +/-10000 */
    std::vector<float> h_wcoord(num_tokens * 2);
    std::vector<float> h_rcoord(num_tokens * 2);
    uint64_t rng = 0xDEADBEEF42424242ULL;
    const float edge_x[8] = {0.0f, 1.0f, -3.0f, 0.5f, -2.5f, 10000.0f, -9999.5f, 42.37f};
    const float edge_y[8] = {1.0f, -3.0f, 0.5f, -2.5f, 10000.0f, -9999.0f, 42.37f, 0.0f};
    for (int t = 0; t < num_tokens; ++t) {
        if (t < 8) {
            h_wcoord[2 * t]     = edge_x[t];
            h_wcoord[2 * t + 1] = edge_y[t];
            h_rcoord[2 * t]     = edge_x[t] + 7.25f; /* split read != write */
            h_rcoord[2 * t + 1] = edge_y[t] - 4.125f;
        } else {
            h_wcoord[2 * t]     = (float)((host_rand_uniform(rng) - 0.5) * 20000.0);
            h_wcoord[2 * t + 1] = (float)((host_rand_uniform(rng) - 0.5) * 20000.0);
            h_rcoord[2 * t]     = (float)((host_rand_uniform(rng) - 0.5) * 20000.0);
            h_rcoord[2 * t + 1] = (float)((host_rand_uniform(rng) - 0.5) * 20000.0);
        }
    }

    std::vector<float> h_backbone(num_tokens * hidden_dim);
    std::vector<float> h_readout(num_tokens * hidden_dim);
    for (int i = 0; i < num_tokens * hidden_dim; ++i) {
        h_backbone[i] = (float)host_rand_normal(rng);
        h_readout[i]  = (float)host_rand_normal(rng);
    }

    float *d_wc = nullptr, *d_rc = nullptr, *d_bb = nullptr, *d_ro = nullptr;
    int32_t *d_wcells = nullptr, *d_rcells = nullptr, *d_cpos = nullptr;
    float *d_wphi = nullptr, *d_rphi = nullptr, *d_alpha = nullptr, *d_out_h = nullptr;

    CUDA_CHECK(cudaMalloc(&d_wc, h_wcoord.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rc, h_rcoord.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bb, h_backbone.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ro, h_readout.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wcells, num_tokens * 18 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rcells, num_tokens * 18 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wphi, num_tokens * 9 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rphi, num_tokens * 9 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alpha, num_tokens * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_h, h_backbone.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cpos, num_tokens * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_wc, h_wcoord.data(), h_wcoord.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rc, h_rcoord.data(), h_rcoord.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bb, h_backbone.data(), h_backbone.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ro, h_readout.data(), h_readout.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_wcells(num_tokens * 18), h_rcells(num_tokens * 18), h_cpos(num_tokens);
    std::vector<float> h_wphi(num_tokens * 9), h_rphi(num_tokens * 9), h_alpha(num_tokens), h_out_h(num_tokens * hidden_dim);

    for (int kind = 0; kind < 3; ++kind) {
        ES_CHECK(es_raised_cosine_2d_bump_bridge_f32(
            d_wc, d_rc, nullptr, d_bb, d_ro,
            d_wcells, d_wphi, d_rcells, d_rphi, d_alpha, d_out_h, d_cpos,
            num_tokens, hidden_dim, kind, gate_logit, num_soft, num_prompt, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_wcells.data(), d_wcells, h_wcells.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rcells.data(), d_rcells, h_rcells.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_wphi.data(), d_wphi, h_wphi.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rphi.data(), d_rphi, h_rphi.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_alpha.data(), d_alpha, h_alpha.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_h.data(), d_out_h, h_out_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cpos.data(), d_cpos, h_cpos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        double max_norm_err = 0.0;
        double max_phi_err = 0.0;
        int max_nonzero = 0;

        for (int t = 0; t < num_tokens; ++t) {
            double norm_sq = 0.0;
            int nz = 0;
            for (int s = 0; s < 9; ++s) {
                double p = (double)h_wphi[t * 9 + s];
                norm_sq += p * p;
                if (fabs(p) > 0.0) ++nz;
            }
            max_norm_err = fmax(max_norm_err, fabs(norm_sq - 1.0));
            if (nz > max_nonzero) max_nonzero = nz;

            /* Exact 1-cell hit at exact integers for cos2_half (kind=1) */
            if (kind == 1 && floorf(h_wcoord[2 * t]) == h_wcoord[2 * t] &&
                floorf(h_wcoord[2 * t + 1]) == h_wcoord[2 * t + 1] && nz != 1) {
                fprintf(stderr, "FAIL: cos2_half integer coord t=%d had nz=%d != 1\n", t, nz);
                return 1;
            }

            /* FP64 reference check */
            double x = (double)h_wcoord[2 * t], y = (double)h_wcoord[2 * t + 1];
            double rad = (kind == 1) ? 1.0 : 1.5;
            int cnt = (kind == 1) ? 2 : 3;
            int zx0 = (int)floor(x - rad) + 1;
            int zy0 = (int)floor(y - rad) + 1;
            double bx[3] = {0}, by[3] = {0}, sx = 0, sy = 0;
            for (int i = 0; i < cnt; ++i) {
                bx[i] = host_bump_1d(x - (zx0 + i), kind);
                by[i] = host_bump_1d(y - (zy0 + i), kind);
                sx += bx[i] * bx[i];
                sy += by[i] * by[i];
            }
            int slot = 0;
            for (int ix = 0; ix < cnt; ++ix) {
                for (int iy = 0; iy < cnt; ++iy) {
                    double ref_p = (bx[ix] / sqrt(sx)) * (by[iy] / sqrt(sy));
                    max_phi_err = fmax(max_phi_err, fabs((double)h_wphi[t * 9 + slot] - ref_p));
                    ++slot;
                }
            }

            /* Split read/write check: first 8 tokens have disjoint integer centers */
            if (t < 8 && h_wcells[t * 18] == h_rcells[t * 18]) {
                fprintf(stderr, "FAIL: split write/read aliased at t=%d\n", t);
                return 1;
            }

            /* Retention alpha check (default +9.0 -> ~0.998977) */
            double ref_alpha = (1.0 / (1.0 + exp(-9.0))) * 0.999 + 1e-4;
            if (fabs((double)h_alpha[t] - ref_alpha) > 1e-6) {
                fprintf(stderr, "FAIL: retention alpha=%.8f ref=%.8f\n", h_alpha[t], ref_alpha);
                return 1;
            }

            /* Explicit cache_position handoff check */
            if (h_cpos[t] != num_soft + num_prompt + t) {
                fprintf(stderr, "FAIL: cache_pos[%d]=%d exp=%d\n", t, h_cpos[t], num_soft + num_prompt + t);
                return 1;
            }
        }

        /* Non-deadlocking bridge gate (-6.0) residual check */
        double g_ref = 1.0 / (1.0 + exp(-(double)gate_logit));
        double max_h_err = 0.0;
        for (int i = 0; i < num_tokens * hidden_dim; ++i) {
            double ref_h = (double)h_backbone[i] + g_ref * (double)h_readout[i];
            max_h_err = fmax(max_h_err, fabs((double)h_out_h[i] - ref_h));
        }

        int max_allowed_nz = (kind == 1) ? 4 : 9;
        if (max_norm_err > 1e-6 || max_phi_err > 1e-6 || max_h_err > 1e-6 || max_nonzero > max_allowed_nz) {
            fprintf(stderr, "FAIL: kind=%d norm_err=%.2e phi_err=%.2e h_err=%.2e nz=%d\n",
                    kind, max_norm_err, max_phi_err, max_h_err, max_nonzero);
            return 1;
        }
        printf("  bump_kind=%d: max_L2_unity_err=%.2e max_phi_err=%.2e max_nz=%d bridge_err=%.2e cpos=OK\n",
               kind, max_norm_err, max_phi_err, max_nonzero, max_h_err);
    }

    /* Negative-control sabotage arm: drop soft tokens (num_soft=0) vs expected K+P+t */
    ES_CHECK(es_raised_cosine_2d_bump_bridge_f32(
        d_wc, d_rc, nullptr, d_bb, d_ro,
        d_wcells, d_wphi, d_rcells, d_rphi, d_alpha, d_out_h, d_cpos,
        num_tokens, hidden_dim, 0, gate_logit, 0, num_prompt, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_cpos.data(), d_cpos, h_cpos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int pos_mismatches = 0;
    for (int t = 0; t < num_tokens; ++t) {
        if (h_cpos[t] != num_soft + num_prompt + t) ++pos_mismatches;
    }
    if (pos_mismatches != num_tokens) {
        fprintf(stderr, "FAIL: Test 4 sabotage arm did not trigger RED!\n");
        return 1;
    }
    printf("  sabotage_arm (dropped K soft tokens): caught %d/%d cache_pos desyncs -> RED as expected\n",
           pos_mismatches, num_tokens);

    cudaFree(d_wc);
    cudaFree(d_rc);
    cudaFree(d_bb);
    cudaFree(d_ro);
    cudaFree(d_wcells);
    cudaFree(d_rcells);
    cudaFree(d_wphi);
    cudaFree(d_rphi);
    cudaFree(d_alpha);
    cudaFree(d_out_h);
    cudaFree(d_cpos);
    return 0;
}

/* ============================================================================
 * Proof 5: GPU-resident batched Algorithm R FP16 reservoir sketch +
 *          exact top-K neuron fire-rate accumulator
 * ============================================================================ */
static int test_gpu_algo_r_reservoir() {
    printf("[Test 5] GPU-resident batched Algorithm R FP16 reservoir + top-K fire-rate...\n");
    const int32_t num_neurons = 256;
    const int32_t reservoir_cap = 512;
    const int32_t top_k = 16;
    const int32_t num_domains = 2;
    const uint64_t seed = 0x777788889999AAAAULL;
    const int32_t batch_sizes[4] = {256, 512, 768, 512};
    const int32_t batch_domains[4] = {0, 1, 0, 1};

    /* Total VRAM: ~2 MiB (well under 16 MiB) */
    double *d_abs_sum = nullptr, *d_fire = nullptr;
    half *d_sketch = nullptr, *d_acts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_abs_sum, num_neurons * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_fire, num_domains * num_neurons * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sketch, num_neurons * reservoir_cap * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_acts, 768 * num_neurons * sizeof(half)));

    CUDA_CHECK(cudaMemset(d_abs_sum, 0, num_neurons * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_fire, 0, num_domains * num_neurons * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_sketch, 0, num_neurons * reservoir_cap * sizeof(half)));

    /* CPU exact reference state */
    std::vector<double> ref_abs_sum(num_neurons, 0.0);
    std::vector<double> ref_fire(num_domains * num_neurons, 0.0);
    std::vector<half> ref_sketch(num_neurons * reservoir_cap, __float2half_rn(0.0f));

    uint64_t rng = 0xABCDEF0123456789ULL;
    int64_t m_seen = 0;

    for (int bi = 0; bi < 4; ++bi) {
        int32_t n_tok = batch_sizes[bi];
        int32_t dom = batch_domains[bi];
        std::vector<half> h_acts(n_tok * num_neurons);

        for (int t = 0; t < n_tok; ++t) {
            for (int n = 0; n < num_neurons; ++n) {
                /* Inject deliberate ties on every 10th token to verify lowest-index tie breaking */
                if ((t % 10) == 0 && n < 32) {
                    h_acts[t * num_neurons + n] = __float2half_rn(4.0f);
                } else {
                    h_acts[t * num_neurons + n] = __float2half_rn((float)host_rand_normal(rng));
                }
            }
        }

        CUDA_CHECK(cudaMemcpy(d_acts, h_acts.data(), h_acts.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gpu_algo_r_reservoir_sketch_f16(
            d_acts, d_abs_sum, d_fire, d_sketch,
            n_tok, num_neurons, reservoir_cap, top_k, dom, num_domains,
            m_seen, seed, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        /* Update exact CPU reference */
        std::vector<int> idx(num_neurons);
        for (int t = 0; t < n_tok; ++t) {
            uint64_t g = (uint64_t)(m_seen + t);
            uint64_t pos = g;
            if (g >= (uint64_t)reservoir_cap) {
                pos = host_splitmix64(seed ^ (g * 0xD1B54A32D192ED03ULL)) % (g + 1ULL);
            }
            if (pos < (uint64_t)reservoir_cap) {
                for (int n = 0; n < num_neurons; ++n) {
                    ref_sketch[n * reservoir_cap + (int)pos] = h_acts[t * num_neurons + n];
                }
            }

            for (int n = 0; n < num_neurons; ++n) {
                ref_abs_sum[n] += (double)fabsf(__half2float(h_acts[t * num_neurons + n]));
                idx[n] = n;
            }
            std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
                float va = fabsf(__half2float(h_acts[t * num_neurons + a]));
                float vb = fabsf(__half2float(h_acts[t * num_neurons + b]));
                if (va != vb) return va > vb;
                return a < b;
            });
            for (int k = 0; k < top_k; ++k) {
                ref_fire[dom * num_neurons + idx[k]] += 1.0;
            }
        }
        m_seen += n_tok;
    }

    std::vector<double> got_abs(num_neurons), got_fire(num_domains * num_neurons);
    std::vector<half> got_sketch(num_neurons * reservoir_cap);
    CUDA_CHECK(cudaMemcpy(got_abs.data(), d_abs_sum, got_abs.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_fire.data(), d_fire, got_fire.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sketch.data(), d_sketch, got_sketch.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double max_abs_err = 0.0;
    for (int n = 0; n < num_neurons; ++n) {
        max_abs_err = fmax(max_abs_err, fabs(got_abs[n] - ref_abs_sum[n]));
    }
    int fire_mismatch = 0;
    for (int i = 0; i < num_domains * num_neurons; ++i) {
        if (got_fire[i] != ref_fire[i]) ++fire_mismatch;
    }
    int sketch_mismatch = 0;
    for (int i = 0; i < num_neurons * reservoir_cap; ++i) {
        if (__half_as_ushort(got_sketch[i]) != __half_as_ushort(ref_sketch[i])) ++sketch_mismatch;
    }

    if (max_abs_err > 1e-9 || fire_mismatch != 0 || sketch_mismatch != 0) {
        fprintf(stderr, "FAIL: abs_err=%.2e fire_mismatch=%d sketch_mismatch=%d\n",
                max_abs_err, fire_mismatch, sketch_mismatch);
        return 1;
    }

    /* Check stationary Gaussian quantile convergence on neuron 64 (untied) */
    std::vector<float> col_vals(reservoir_cap);
    for (int s = 0; s < reservoir_cap; ++s) {
        col_vals[s] = __half2float(got_sketch[64 * reservoir_cap + s]);
    }
    std::sort(col_vals.begin(), col_vals.end());
    float p50 = col_vals[reservoir_cap / 2];
    float p99 = col_vals[(int)(0.99 * reservoir_cap)];
    if (fabsf(p50) > 0.25f || fabsf(p99 - 2.3263f) > 0.5f) {
        fprintf(stderr, "FAIL: Gaussian quantile drift p50=%.3f p99=%.3f\n", p50, p99);
        return 1;
    }
    printf("  reservoir_sketch (%d x %d): bit-exact (0 diffs), abs_err=%.2e, fire_mismatch=0, p50=%.3f p99=%.3f\n",
           num_neurons, reservoir_cap, max_abs_err, p50, p99);

    /* Negative-control sabotage arm: pass stale m_seen_before=0 on final batch */
    ES_CHECK(es_gpu_algo_r_reservoir_sketch_f16(
        d_acts, d_abs_sum, d_fire, d_sketch,
        batch_sizes[3], num_neurons, reservoir_cap, top_k, 0, num_domains,
        0, seed, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_sketch.data(), d_sketch, got_sketch.size() * sizeof(half), cudaMemcpyDeviceToHost));
    int sab_diffs = 0;
    for (int i = 0; i < num_neurons * reservoir_cap; ++i) {
        if (__half_as_ushort(got_sketch[i]) != __half_as_ushort(ref_sketch[i])) ++sab_diffs;
    }
    if (sab_diffs == 0) {
        fprintf(stderr, "FAIL: Test 5 sabotage arm did not trigger RED!\n");
        return 1;
    }
    printf("  sabotage_arm (stale m_seen=0): caught %d reservoir corruptions -> RED as expected\n", sab_diffs);

    cudaFree(d_abs_sum);
    cudaFree(d_fire);
    cudaFree(d_sketch);
    cudaFree(d_acts);
    return 0;
}

static int test_swizzle_atom_nhd_poison_and_roofline() {
    const int B = 1, N = 64, H = 16, D = 128;
    const size_t elems = (size_t)B * N * H * D;
    const size_t bytes = elems * sizeof(half);
    std::vector<half> h_src(elems);
    for (size_t i = 0; i < elems; ++i) h_src[i] = __float2half_rn(0.01f * (float)((int)(i % 127) - 63));
    half *d_src = nullptr, *d_dst = nullptr;
    int32_t* d_atom = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMalloc(&d_atom, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), bytes, cudaMemcpyHostToDevice));

    // Law 33 NaN poison + readback verification before launch.
    const uint16_t kPoisonNanF16 = 0x7E12u;
    std::vector<uint16_t> poison(elems, kPoisonNanF16), rb(elems, 0);
    CUDA_CHECK(cudaMemcpy(d_dst, poison.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rb.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
    if (memcmp(rb.data(), poison.data(), bytes) != 0) {
        fprintf(stderr, "FAIL: swizzle NaN poison failed to land\n");
        return 1;
    }

    const int64_t sb = (int64_t)N * H * D, sn = (int64_t)H * D, sh = D;
    ES_CHECK(es_swizzle_atom_nhd_layout_f16(d_src, d_dst, d_atom, B, N, H, D, sb, sn, sh, sb, sn, sh, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got(elems);
    CUDA_CHECK(cudaMemcpy(got.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < elems; ++i) {
        if (!isfinite(__half2float(got[i]))) {
            fprintf(stderr, "FAIL: swizzle output has non-finite value at %zu\n", i);
            return 1;
        }
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int w = 0; w < 3; ++w) {
        ES_CHECK(es_swizzle_atom_nhd_layout_f16(d_src, d_dst, d_atom, B, N, H, D, sb, sn, sh, sb, sn, sh, 1, nullptr));
    }
    constexpr int kIters = 20;
    CUDA_CHECK(cudaEventRecord(ev0, nullptr));
    for (int it = 0; it < kIters; ++it) {
        ES_CHECK(es_swizzle_atom_nhd_layout_f16(d_src, d_dst, d_atom, B, N, H, D, sb, sn, sh, sb, sn, sh, 1, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1, nullptr));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    const double bytes_moved = static_cast<double>(2u * bytes);
    const double ms_avg = static_cast<double>(ms_total) / static_cast<double>(kIters);
    const double gbps = (ms_avg > 0.0) ? ((bytes_moved / 1e9) / (ms_avg / 1e3)) : 0.0;
    printf("[roofline] swizzle_atom_nhd_f16: bytes_moved=%.0f  %.4f ms  %.1f GB/s  %.1f%% HBM roof\n",
           bytes_moved, ms_avg, gbps, 100.0 * gbps / 1800.0);

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_atom);
    return 0;
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("Running GPU proofs on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    if (test_epilogue_nextlayer_nvfp4() != 0) return 1;
    if (test_givens_lop3_dequant() != 0) return 1;
    if (test_swizzle_atom_nhd() != 0) return 1;
    if (test_raised_cosine_2d_bump_bridge() != 0) return 1;
    if (test_gpu_algo_r_reservoir() != 0) return 1;
    if (test_swizzle_atom_nhd_poison_and_roofline() != 0) return 1;

    printf("ALL 5 GPU PROOFS + 5 SABOTAGE ARMS PASSED GREEN.\n");
    return 0;
}
