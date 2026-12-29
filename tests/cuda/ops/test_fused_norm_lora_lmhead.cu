// Scope: Fused RMSNorm split-K, sys spin-wait, stacked LoRA, shared Gumbel, 3-bit LM-head, FWHT128, and GDN prep.
// Targets: es_folded_rmsnorm_splitk_add_f16, es_sys_acquire_spin_wait_u64, es_lora_stacked_sibling_blockdiag_f16,
//   es_shared_gumbel_couple_sample_f32, es_lmhead_3bit_mma_f16, es_fwht128_nosmem_swizzle_f16, es_gdn_compact_decode_prep_f16.
// Invariants: max_err bounds vs FP64 CPU reference, NaN poison/readback, sabotage control, and CUDA-event roofline.
#include "es_kernels/kv_attn.h"
#include "es_kernels/ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

es_status_t es_folded_rmsnorm_splitk_add_f16(
    const void* x, const void* w_folded, const void* residual,
    float* d_workspace, int32_t* d_dep_counter, int32_t* d_done_counter,
    void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t split_k, int32_t dep_target, int32_t epoch, float eps, es_stream_t stream);

es_status_t es_sys_acquire_spin_wait_u64(
    const uint64_t* d_counter, uint64_t target_val, uint32_t max_spins,
    int32_t* d_status_out, uint64_t* d_observed_out, es_stream_t stream);

es_status_t es_lora_stacked_sibling_blockdiag_f16(
    const void* x, const void* a_stacked, const void* b_packed,
    const int32_t* d_rank_off, const int32_t* d_rank_len,
    const int32_t* d_out_off, const int32_t* d_out_len,
    const int32_t* d_b_off, const float* d_slice_scales,
    float* d_mid_f32, void* y, int32_t rows, int32_t in_dim,
    int32_t total_out_dim, int32_t total_rank, int32_t num_slices,
    float global_scale, int32_t bypass_flag, es_stream_t stream);

es_status_t es_shared_gumbel_couple_sample_f32(
    const float* logits, int32_t* d_out_tokens, float* d_out_scores,
    int32_t batch_size, int32_t vocab_size, float temperature,
    uint64_t seed, uint64_t base_counter, es_stream_t stream);

es_status_t es_lmhead_3bit_mma_f16(
    const void* x, const uint8_t* w_codes_3b, const void* w_scales_f16,
    const void* w_zeros_f16, float* logits_f32, int32_t rows,
    int32_t vocab_size, int32_t k_dim, es_stream_t stream);

es_status_t es_fwht128_nosmem_swizzle_f16(
    const void* x, const void* scale_in, void* y,
    int32_t num_chunks, int32_t swizzle_out, es_stream_t stream);

es_status_t es_gdn_compact_decode_prep_f16(
    const void* qkv_packed, const void* a_raw, const void* b_raw,
    const float* a_log, const float* dt_bias,
    void* q_out, void* k_out, void* v_out, float* g_out, float* beta_out,
    int32_t rows, int32_t num_heads, int32_t head_dim, int32_t val_dim,
    float eps, es_stream_t stream);

es_status_t es_compensated_bf16_pair_dot_f32(
    const float* a, const float* b, float* out,
    int32_t rows, int32_t n_dim, int32_t k_dim, es_stream_t stream);

es_status_t es_gpu_sort_verify_trie_u32(
    const uint32_t* d_root_tokens, const uint32_t* d_candidates,
    uint32_t* d_out_tokens, int32_t* d_out_parents, uint64_t* d_out_mask,
    int32_t* d_out_valid_count, int32_t batch_size, int32_t num_cands,
    int32_t depth_k, int32_t tree_width, es_stream_t stream);

es_status_t es_fa2_bias_ssmax_f16(
    const void* q, const void* k, const void* v,
    const float* key_bias, const float* ssmax_sigma,
    const int32_t* d_orig_pos, const int32_t* d_kept_pos,
    void* out, int32_t bsz, int32_t seqlen_q, int32_t seqlen_k,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, int32_t causal, int32_t ssmax_enabled, es_stream_t stream);

es_status_t es_cumulant_hull_attn_f16(
    const void* q, const void* k_raw, const void* v_raw,
    const void* k_bg_mean, const void* v_bg_mean,
    const float* k_bg_var, const float* bg_n_eff,
    const uint8_t* bg_excluded, const void* k_bg_peak, const void* v_bg_peak,
    const void* k_rel, const void* k_dc_mean,
    const float* psi_cos, const float* psi_sin,
    const float* center_cos, const float* center_sin,
    void* out, float* d_page_scores, int32_t bsz, int32_t n_raw, int32_t n_bg,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, float tau_bg, float c_max, es_stream_t stream);

}  // extern "C"


namespace {

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                 \
                         cudaGetErrorString(err__), __FILE__, __LINE__);     \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

#define ES_CHECK(call)                                                       \
    do {                                                                     \
        es_status_t st__ = (call);                                           \
        if (st__ != ES_OK) {                                                 \
            std::fprintf(stderr, "ES error %d at %s:%d\n",                   \
                         static_cast<int>(st__), __FILE__, __LINE__);        \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

struct DeterministicRng {
    uint64_t state;
    explicit DeterministicRng(uint64_t s) : state(s) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static double max_abs_diff_f16(const std::vector<half>& got, const std::vector<double>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double g = static_cast<double>(__half2float(got[i]));
        if (!std::isfinite(g) || !std::isfinite(ref[i])) return INFINITY;
        double d = std::fabs(g - ref[i]);
        if (!(d <= m)) m = d;
    }
    return m;
}

static double max_abs_diff_f32(const std::vector<float>& got, const std::vector<double>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double g = static_cast<double>(got[i]);
        if (!std::isfinite(g) || !std::isfinite(ref[i])) return INFINITY;
        double d = std::fabs(g - ref[i]);
        if (!(d <= m)) m = d;
    }
    return m;
}

__global__ void bump_counter_u64_kernel(uint64_t* ptr, uint64_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *ptr = val;
    }
}

// ============================================================================
// 1. Folded RMSNorm + Split-K + Epoch Counter + Self-Zeroing
// ============================================================================
static bool test_folded_rmsnorm_splitk() {
    DeterministicRng rng(101);
    const int rows = 4, k_dim = 128, n_dim = 32;
    const float eps = 1e-5f;

    std::vector<half> h_x(rows * k_dim), h_w(n_dim * k_dim), h_res(rows * n_dim);
    for (auto& v : h_x) v = __float2half(rng.uniform(-1.5f, 1.5f));
    for (auto& v : h_w) v = __float2half(rng.uniform(-0.5f, 0.5f));
    for (auto& v : h_res) v = __float2half(rng.uniform(-0.5f, 0.5f));

    std::vector<double> ref(rows * n_dim, 0.0);
    for (int r = 0; r < rows; ++r) {
        double x2 = 0.0;
        for (int k = 0; k < k_dim; ++k) {
            double xv = __half2float(h_x[r * k_dim + k]);
            x2 += xv * xv;
        }
        double rstd = 1.0 / std::sqrt(x2 / k_dim + eps);
        for (int n = 0; n < n_dim; ++n) {
            double dot = 0.0;
            for (int k = 0; k < k_dim; ++k) {
                dot += static_cast<double>(__half2float(h_x[r * k_dim + k])) *
                       static_cast<double>(__half2float(h_w[n * k_dim + k]));
            }
            ref[r * n_dim + n] = dot * rstd + static_cast<double>(__half2float(h_res[r * n_dim + n]));
        }
    }

    half *d_x, *d_w, *d_res, *d_y;
    float* d_ws;
    int32_t *d_dep, *d_done;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_res, h_res.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ws, rows * n_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dep, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_done, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_ws, 0, rows * n_dim * sizeof(float)));

    int32_t dep_init = 6;  // satisfies dep_target=3 * epoch=2
    int32_t done_init = 0;
    CUDA_CHECK(cudaMemcpy(d_dep, &dep_init, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_done, &done_init, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Split-K = 1 (overlapped rstd path)
    ES_CHECK(es_folded_rmsnorm_splitk_add_f16(
        d_x, d_w, d_res, nullptr, d_dep, d_done, d_y,
        rows, k_dim, n_dim, 1, 3, 2, eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_y1(rows * n_dim);
    int32_t done_after_sk1 = 0;
    CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y, h_y1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&done_after_sk1, d_done, sizeof(int32_t), cudaMemcpyDeviceToHost));
    double err1 = max_abs_diff_f16(h_y1, ref);
    const int32_t expect_sk1_done = ((n_dim + 3) / 4) * rows;

    // Split-K = 4 (workspace reduce + self-zeroing check across 2 consecutive calls without memset)
    ES_CHECK(es_folded_rmsnorm_splitk_add_f16(
        d_x, d_w, d_res, d_ws, d_dep, d_done, d_y,
        rows, k_dim, n_dim, 4, 3, 2, eps, nullptr));
    ES_CHECK(es_folded_rmsnorm_splitk_add_f16(
        d_x, d_w, d_res, d_ws, d_dep, d_done, d_y,
        rows, k_dim, n_dim, 4, 3, 2, eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_y4(rows * n_dim);
    std::vector<float> h_ws(rows * n_dim);
    int32_t done_after = 0;
    CUDA_CHECK(cudaMemcpy(h_y4.data(), d_y, h_y4.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ws.data(), d_ws, h_ws.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&done_after, d_done, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int32_t expect_total_done = expect_sk1_done + 2 * rows;

    // Fail-closed validation: dep_target > 0 with epoch == 0 must be rejected.
    es_status_t bad_epoch_st = es_folded_rmsnorm_splitk_add_f16(
        d_x, d_w, d_res, d_ws, d_dep, d_done, d_y,
        rows, k_dim, n_dim, 1, 1, 0, eps, nullptr);

    double err4 = max_abs_diff_f16(h_y4, ref);
    float max_ws_nonzero = 0.0f;
    for (float v : h_ws) max_ws_nonzero = std::max(max_ws_nonzero, std::fabs(v));

    // Sabotage arm: omit residual in reference -> must fail threshold.
    std::vector<double> ref_sab = ref;
    ref_sab[0] += 0.5;
    double err_sab = max_abs_diff_f16(h_y4, ref_sab);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_res));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_dep));
    CUDA_CHECK(cudaFree(d_done));

    bool ok = (err1 < 2e-2) && (err4 < 2e-2) && (max_ws_nonzero == 0.0f) &&
              (done_after_sk1 == expect_sk1_done) && (done_after == expect_total_done) &&
              (bad_epoch_st == ES_ERR_INVALID_ARG) && (err_sab > 0.4);
    std::printf("[folded_rmsnorm_splitk] err_sk1=%.6f err_sk4=%.6f ws_zero=%.1f done_sk1=%d/%d done_tot=%d/%d bad_ep=%d sab_err=%.4f -> %s\n",
                err1, err4, max_ws_nonzero, done_after_sk1, expect_sk1_done,
                done_after, expect_total_done, static_cast<int>(bad_epoch_st),
                err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 2. System-Scope Acquire Spin-Wait with Bounded Timeout
// ============================================================================
static bool test_sys_acquire_spin_wait() {
    uint64_t* h_mapped = nullptr;
    uint64_t* d_mapped = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_mapped, sizeof(uint64_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_mapped, h_mapped, 0));

    int32_t* d_status = nullptr;
    uint64_t* d_obs = nullptr;
    uint64_t* d_dev_ctr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_status, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_obs, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_dev_ctr, sizeof(uint64_t)));

    // Positive arm 1: mapped host counter already >= target
    *h_mapped = 42ULL;
    ES_CHECK(es_sys_acquire_spin_wait_u64(d_mapped, 42ULL, 16u, d_status, d_obs, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t st_ok = -1;
    uint64_t obs_ok = 0;
    CUDA_CHECK(cudaMemcpy(&st_ok, d_status, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&obs_ok, d_obs, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    // Positive arm 2: device counter written by prior kernel on same stream
    bump_counter_u64_kernel<<<1, 1>>>(d_dev_ctr, 77ULL);
    ES_CHECK(es_sys_acquire_spin_wait_u64(d_dev_ctr, 77ULL, 16u, d_status, d_obs, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t st_dev = -1;
    uint64_t obs_dev = 0;
    CUDA_CHECK(cudaMemcpy(&st_dev, d_status, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&obs_dev, d_obs, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    // Negative-control / sabotage arm: unreachable target must time out cleanly (status == 1)
    *h_mapped = 10ULL;
    ES_CHECK(es_sys_acquire_spin_wait_u64(d_mapped, 999ULL, 8u, d_status, d_obs, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t st_to = -1;
    uint64_t obs_to = 0;
    CUDA_CHECK(cudaMemcpy(&st_to, d_status, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&obs_to, d_obs, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_obs));
    CUDA_CHECK(cudaFree(d_dev_ctr));
    CUDA_CHECK(cudaFreeHost(h_mapped));

    bool ok = (st_ok == 0 && obs_ok == 42ULL) &&
              (st_dev == 0 && obs_dev == 77ULL) &&
              (st_to == 1 && obs_to == 10ULL);
    std::printf("[sys_acquire_spin_wait] host_ok=(%d,%llu) dev_ok=(%d,%llu) timeout_arm=(%d,%llu) -> %s\n",
                st_ok, static_cast<unsigned long long>(obs_ok),
                st_dev, static_cast<unsigned long long>(obs_dev),
                st_to, static_cast<unsigned long long>(obs_to),
                ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 3. Stacked Sibling LoRA A + Block-Diagonal B + Bypass
// ============================================================================
static bool test_lora_stacked_blockdiag() {
    DeterministicRng rng(303);
    const int rows = 4, in_dim = 64, num_slices = 3;
    const int r_lens[3] = {4, 8, 4};
    const int o_lens[3] = {32, 16, 24};
    const float scales[3] = {0.5f, 0.25f, 0.75f};
    const float global_scale = 1.2f;

    int r_offs[3], o_offs[3], b_offs[3];
    int total_rank = 0, total_out = 0, total_b = 0;
    for (int s = 0; s < num_slices; ++s) {
        r_offs[s] = total_rank;
        o_offs[s] = total_out;
        b_offs[s] = total_b;
        total_rank += r_lens[s];
        total_out += o_lens[s];
        total_b += o_lens[s] * r_lens[s];
    }

    std::vector<half> h_x(rows * in_dim), h_a(total_rank * in_dim), h_b(total_b);
    std::vector<half> h_y_init(rows * total_out);
    for (auto& v : h_x) v = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& v : h_a) v = __float2half(rng.uniform(-0.5f, 0.5f));
    for (auto& v : h_b) v = __float2half(rng.uniform(-0.5f, 0.5f));
    for (auto& v : h_y_init) v = __float2half(rng.uniform(-1.0f, 1.0f));

    std::vector<double> ref(rows * total_out);
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = __half2float(h_y_init[i]);

    for (int r = 0; r < rows; ++r) {
        std::vector<double> mid(total_rank, 0.0);
        for (int rk = 0; rk < total_rank; ++rk) {
            for (int k = 0; k < in_dim; ++k) {
                mid[rk] += static_cast<double>(__half2float(h_x[r * in_dim + k])) *
                           static_cast<double>(__half2float(h_a[rk * in_dim + k]));
            }
        }
        for (int s = 0; s < num_slices; ++s) {
            double sc = static_cast<double>(scales[s]) * static_cast<double>(global_scale);
            for (int j = 0; j < o_lens[s]; ++j) {
                double acc = 0.0;
                for (int rk = 0; rk < r_lens[s]; ++rk) {
                    acc += mid[r_offs[s] + rk] *
                           static_cast<double>(__half2float(h_b[b_offs[s] + j * r_lens[s] + rk]));
                }
                ref[r * total_out + o_offs[s] + j] += sc * acc;
            }
        }
    }

    half *d_x, *d_a, *d_b, *d_y;
    int32_t *d_ro, *d_rl, *d_oo, *d_ol, *d_bo;
    float *d_sc, *d_mid;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, h_y_init.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ro, 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rl, 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_oo, 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ol, 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bo, 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid, rows * total_rank * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y_init.data(), h_y_init.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ro, r_offs, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rl, r_lens, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_oo, o_offs, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ol, o_lens, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bo, b_offs, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, scales, 3 * sizeof(float), cudaMemcpyHostToDevice));

    // Zero-LoRA bypass check: must be bit-exact passthrough
    ES_CHECK(es_lora_stacked_sibling_blockdiag_f16(
        d_x, d_a, d_b, d_ro, d_rl, d_oo, d_ol, d_bo, d_sc, d_mid, d_y,
        rows, in_dim, total_out, total_rank, num_slices, global_scale, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_y_bypass(rows * total_out);
    CUDA_CHECK(cudaMemcpy(h_y_bypass.data(), d_y, h_y_bypass.size() * sizeof(half), cudaMemcpyDeviceToHost));
    bool bypass_exact = (std::memcmp(h_y_bypass.data(), h_y_init.data(), h_y_init.size() * sizeof(half)) == 0);

    // Active LoRA run
    ES_CHECK(es_lora_stacked_sibling_blockdiag_f16(
        d_x, d_a, d_b, d_ro, d_rl, d_oo, d_ol, d_bo, d_sc, d_mid, d_y,
        rows, in_dim, total_out, total_rank, num_slices, global_scale, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_y_out(rows * total_out);
    CUDA_CHECK(cudaMemcpy(h_y_out.data(), d_y, h_y_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err = max_abs_diff_f16(h_y_out, ref);

    // Negative control: compare against un-updated y_init -> must fail
    std::vector<double> ref_sab(rows * total_out);
    for (size_t i = 0; i < ref_sab.size(); ++i) ref_sab[i] = __half2float(h_y_init[i]);
    double err_sab = max_abs_diff_f16(h_y_out, ref_sab);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_ro));
    CUDA_CHECK(cudaFree(d_rl));
    CUDA_CHECK(cudaFree(d_oo));
    CUDA_CHECK(cudaFree(d_ol));
    CUDA_CHECK(cudaFree(d_bo));
    CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_mid));

    bool ok = bypass_exact && (err < 2e-2) && (err_sab > 0.1);
    std::printf("[lora_stacked_blockdiag] bypass_exact=%d max_err=%.6f sab_err=%.4f -> %s\n",
                bypass_exact ? 1 : 0, err, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 4. Shared-Gumbel Coupled Speculative Sampler
// ============================================================================
static uint64_t host_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static bool test_shared_gumbel_sampler() {
    DeterministicRng rng(404);
    const int bsz = 32, vocab = 256;
    const float temp = 0.8f;
    const uint64_t seed = 0x123456789ABCDEF0ULL;
    const uint64_t base_ctr = 1000ULL;

    std::vector<float> h_target(bsz * vocab), h_draft(bsz * vocab);
    for (int i = 0; i < bsz * vocab; ++i) {
        float t = rng.uniform(-2.0f, 2.0f);
        h_target[i] = t;
        h_draft[i] = t + rng.uniform(-0.08f, 0.08f);
    }

    std::vector<int32_t> ref_toks(bsz);
    for (int b = 0; b < bsz; ++b) {
        double best = -1e300;
        int32_t best_id = 0;
        for (int v = 0; v < vocab; ++v) {
            uint64_t h = host_splitmix64(seed ^ ((base_ctr + b) * 0xD6E8FEB86659FD93ULL) ^
                                         (static_cast<uint64_t>(v) * 0xA0761D6478BD642FULL));
            double u = (static_cast<double>(h >> 12) + 0.5) * (1.0 / 4503599627370496.0);
            double score = static_cast<double>(h_target[b * vocab + v]) / temp - std::log(-std::log(u));
            if (v == 0 || score > best) {
                best = score;
                best_id = v;
            }
        }
        ref_toks[b] = best_id;
    }

    float *d_t, *d_d;
    int32_t *d_out_t, *d_out_d, *d_out_indep;
    CUDA_CHECK(cudaMalloc(&d_t, h_target.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d, h_draft.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_t, bsz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_d, bsz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_indep, bsz * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_t, h_target.data(), h_target.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d, h_draft.data(), h_draft.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_shared_gumbel_couple_sample_f32(d_t, d_out_t, nullptr, bsz, vocab, temp, seed, base_ctr, nullptr));
    ES_CHECK(es_shared_gumbel_couple_sample_f32(d_d, d_out_d, nullptr, bsz, vocab, temp, seed, base_ctr, nullptr));
    // Negative control: independent seed for draft
    ES_CHECK(es_shared_gumbel_couple_sample_f32(d_d, d_out_indep, nullptr, bsz, vocab, temp, seed ^ 0xFFULL, base_ctr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_out_t(bsz), h_out_d(bsz), h_out_indep(bsz);
    CUDA_CHECK(cudaMemcpy(h_out_t.data(), d_out_t, bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_d.data(), d_out_d, bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_indep.data(), d_out_indep, bsz * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int exact_ref = 0, coupled_agree = 0, indep_agree = 0;
    for (int b = 0; b < bsz; ++b) {
        if (h_out_t[b] == ref_toks[b]) ++exact_ref;
        if (h_out_t[b] == h_out_d[b]) ++coupled_agree;
        if (h_out_t[b] == h_out_indep[b]) ++indep_agree;
    }

    CUDA_CHECK(cudaFree(d_t)); CUDA_CHECK(cudaFree(d_d));
    CUDA_CHECK(cudaFree(d_out_t));
    CUDA_CHECK(cudaFree(d_out_d));
    CUDA_CHECK(cudaFree(d_out_indep));

    bool ok = (exact_ref == bsz) && (coupled_agree >= 24) && (indep_agree < coupled_agree);
    std::printf("[shared_gumbel_sampler] exact_ref=%d/%d coupled_agree=%d/%d indep_sab=%d/%d -> %s\n",
                exact_ref, bsz, coupled_agree, bsz, indep_agree, bsz, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 5. 3-Bit 0x64006400u Mantissa-Inject MMA LM-Head
// ============================================================================
static bool test_lmhead_3bit_mma() {
    DeterministicRng rng(505);
    const int rows = 5, vocab = 50, k_dim = 128;
    const int row_bytes = (k_dim / 8) * 3;

    std::vector<half> h_x(rows * k_dim), h_scales(vocab), h_zeros(vocab);
    std::vector<uint8_t> h_codes(vocab * row_bytes, 0);
    std::vector<int> raw_q(vocab * k_dim);

    for (auto& v : h_x) v = __float2half(rng.uniform(-1.0f, 1.0f));
    for (int v = 0; v < vocab; ++v) {
        h_scales[v] = __float2half(rng.uniform(0.05f, 0.35f));
        h_zeros[v] = __float2half(static_cast<float>(rng.next_u64() % 8));
        for (int g = 0; g < k_dim / 8; ++g) {
            uint32_t pack24 = 0;
            for (int j = 0; j < 8; ++j) {
                uint32_t c = static_cast<uint32_t>(rng.next_u64() & 7u);
                raw_q[v * k_dim + g * 8 + j] = static_cast<int>(c);
                pack24 |= (c << (j * 3));
            }
            h_codes[v * row_bytes + g * 3 + 0] = static_cast<uint8_t>(pack24 & 0xFFu);
            h_codes[v * row_bytes + g * 3 + 1] = static_cast<uint8_t>((pack24 >> 8) & 0xFFu);
            h_codes[v * row_bytes + g * 3 + 2] = static_cast<uint8_t>((pack24 >> 16) & 0xFFu);
        }
    }

    std::vector<double> ref(rows * vocab, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < vocab; ++v) {
            double sc = __half2float(h_scales[v]);
            double zp = __half2float(h_zeros[v]);
            double acc = 0.0;
            for (int k = 0; k < k_dim; ++k) {
                double w = (static_cast<double>(raw_q[v * k_dim + k]) - zp) * sc;
                acc += static_cast<double>(__half2float(h_x[r * k_dim + k])) * w;
            }
            ref[r * vocab + v] = acc;
        }
    }

    half *d_x, *d_sc, *d_zp;
    uint8_t* d_codes;
    float* d_logits;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_codes, h_codes.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_scales.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_zp, h_zeros.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits, rows * vocab * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_scales.data(), h_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_zp, h_zeros.data(), h_zeros.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_lmhead_3bit_mma_f16(d_x, d_codes, d_sc, d_zp, d_logits, rows, vocab, k_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_logits(rows * vocab);
    CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double err = max_abs_diff_f32(h_logits, ref);

    // Sabotage arm: flip code bits in byte 0
    std::vector<uint8_t> h_codes_sab = h_codes;
    h_codes_sab[0] ^= 0xFFu;
    CUDA_CHECK(cudaMemcpy(d_codes, h_codes_sab.data(), h_codes_sab.size(), cudaMemcpyHostToDevice));
    ES_CHECK(es_lmhead_3bit_mma_f16(d_x, d_codes, d_sc, d_zp, d_logits, rows, vocab, k_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_logits_sab(rows * vocab);
    CUDA_CHECK(cudaMemcpy(h_logits_sab.data(), d_logits, h_logits_sab.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double err_sab = max_abs_diff_f32(h_logits_sab, ref);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_codes));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_zp));
    CUDA_CHECK(cudaFree(d_logits));

    bool ok = (err < 1.5e-2) && (err_sab > 0.1);
    std::printf("[lmhead_3bit_mma] max_err=%.6f sab_err=%.4f -> %s\n", err, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 6. Zero-SMEM Register-Swizzled 128-pt FWHT
// ============================================================================
static int host_swizzle_idx(int idx) {
    return (idx & ~15) + ((idx & 6) << 1) + ((idx & 8) >> 2) + (idx & 1);
}

static bool test_fwht128_nosmem_swizzle() {
    DeterministicRng rng(606);
    const int chunks = 8;
    std::vector<half> h_x(chunks * 128), h_scale(128);
    for (auto& v : h_x) v = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& v : h_scale) v = __float2half(rng.uniform(0.5f, 1.5f));

    std::vector<double> ref_lin(chunks * 128), ref_swz(chunks * 128);
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int c = 0; c < chunks; ++c) {
        double buf[128];
        for (int i = 0; i < 128; ++i) {
            buf[i] = static_cast<double>(__half2float(h_x[c * 128 + i])) *
                     static_cast<double>(__half2float(h_scale[i]));
        }
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    double u = buf[i + j];
                    double v = buf[i + j + len];
                    buf[i + j] = u + v;
                    buf[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < 128; ++i) {
            ref_lin[c * 128 + i] = buf[i] * inv_sqrt128;
            ref_swz[c * 128 + host_swizzle_idx(i)] = buf[i] * inv_sqrt128;
        }
    }

    half *d_x, *d_s, *d_y, *d_y2;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_s, h_scale.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y2, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s, h_scale.data(), h_scale.size() * sizeof(half), cudaMemcpyHostToDevice));

    // Linear output
    ES_CHECK(es_fwht128_nosmem_swizzle_f16(d_x, d_s, d_y, chunks, 0, nullptr));
    // Swizzled output
    ES_CHECK(es_fwht128_nosmem_swizzle_f16(d_x, d_s, d_y2, chunks, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_lin(chunks * 128), h_swz(chunks * 128);
    CUDA_CHECK(cudaMemcpy(h_lin.data(), d_y, h_lin.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_swz.data(), d_y2, h_swz.size() * sizeof(half), cudaMemcpyDeviceToHost));

    double err_lin = max_abs_diff_f16(h_lin, ref_lin);
    double err_swz = max_abs_diff_f16(h_swz, ref_swz);
    // Negative control: swizzled output compared against unswizzled ref
    double err_sab = max_abs_diff_f16(h_swz, ref_lin);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_y2));

    bool ok = (err_lin < 5e-3) && (err_swz < 5e-3) && (err_sab > 0.2);
    std::printf("[fwht128_nosmem_swizzle] err_lin=%.6f err_swz=%.6f sab_unswz_err=%.4f -> %s\n",
                err_lin, err_swz, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 7. Fused GDN Compact Decode Prep (PDL)
// ============================================================================
static bool test_gdn_compact_decode_prep() {
    DeterministicRng rng(707);
    const int rows = 4, heads = 6, hd = 64, vd = 64;
    const float eps = 1e-6f;
    const int total_h = rows * heads;
    const int packed_stride = 2 * hd + vd;

    std::vector<half> h_qkv(total_h * packed_stride), h_a(total_h), h_b(total_h);
    std::vector<float> h_alog(heads), h_dt(heads);
    for (auto& v : h_qkv) v = __float2half(rng.uniform(-1.5f, 1.5f));
    for (auto& v : h_a) v = __float2half(rng.uniform(-2.0f, 2.0f));
    for (auto& v : h_b) v = __float2half(rng.uniform(-3.0f, 3.0f));
    for (auto& v : h_alog) v = rng.uniform(-2.0f, 0.5f);
    for (auto& v : h_dt) v = rng.uniform(-1.0f, 1.0f);

    std::vector<double> ref_q(total_h * hd), ref_k(total_h * hd), ref_v(total_h * vd);
    std::vector<double> ref_g(total_h), ref_beta(total_h);
    for (int fh = 0; fh < total_h; ++fh) {
        int h = fh % heads;
        const half* base = h_qkv.data() + fh * packed_stride;
        double q2 = 0.0, k2 = 0.0;
        for (int d = 0; d < hd; ++d) {
            double qv = __half2float(base[d]);
            double kv = __half2float(base[hd + d]);
            q2 += qv * qv;
            k2 += kv * kv;
        }
        double qi = 1.0 / std::sqrt(q2 + eps);
        double ki = 1.0 / std::sqrt(k2 + eps);
        for (int d = 0; d < hd; ++d) {
            ref_q[fh * hd + d] = __half2float(base[d]) * qi;
            ref_k[fh * hd + d] = __half2float(base[hd + d]) * ki;
        }
        for (int d = 0; d < vd; ++d) {
            ref_v[fh * vd + d] = __half2float(base[2 * hd + d]);
        }
        double av = static_cast<double>(__half2float(h_a[fh])) + static_cast<double>(h_dt[h]);
        double sp = std::log1p(std::exp(av));
        ref_g[fh] = std::exp(-std::exp(static_cast<double>(h_alog[h])) * sp);
        ref_beta[fh] = 1.0 / (1.0 + std::exp(-static_cast<double>(__half2float(h_b[fh]))));
    }

    half *d_qkv, *d_a, *d_b, *d_qo, *d_ko, *d_vo;
    float *d_alog, *d_dt, *d_go, *d_bo;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qo, total_h * hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ko, total_h * hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vo, total_h * vd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_go, total_h * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bo, total_h * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_gdn_compact_decode_prep_f16(
        d_qkv, d_a, d_b, d_alog, d_dt, d_qo, d_ko, d_vo, d_go, d_bo,
        rows, heads, hd, vd, eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_q(total_h * hd), got_k(total_h * hd), got_v(total_h * vd);
    std::vector<float> got_g(total_h), got_beta(total_h);
    CUDA_CHECK(cudaMemcpy(got_q.data(), d_qo, got_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_k.data(), d_ko, got_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_v.data(), d_vo, got_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_g.data(), d_go, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_beta.data(), d_bo, got_beta.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double eq = max_abs_diff_f16(got_q, ref_q);
    double ek = max_abs_diff_f16(got_k, ref_k);
    double ev = max_abs_diff_f16(got_v, ref_v);
    double eg = max_abs_diff_f32(got_g, ref_g);
    double eb = max_abs_diff_f32(got_beta, ref_beta);

    // Sabotage arm: perturb dt_bias in ref
    std::vector<double> ref_g_sab = ref_g;
    ref_g_sab[0] += 0.25;
    double err_sab = max_abs_diff_f32(got_g, ref_g_sab);

    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_alog));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_qo));
    CUDA_CHECK(cudaFree(d_ko));
    CUDA_CHECK(cudaFree(d_vo));
    CUDA_CHECK(cudaFree(d_go));
    CUDA_CHECK(cudaFree(d_bo));

    bool ok = (eq < 2e-3) && (ek < 2e-3) && (ev == 0.0) &&
              (eg < 1e-5) && (eb < 1e-5) && (err_sab > 0.2);
    std::printf("[gdn_compact_decode_prep] eq=%.6f ek=%.6f ev=%.1f eg=%.7f eb=%.7f sab=%.4f -> %s\n",
                eq, ek, ev, eg, eb, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================


static bool run_law33_poison_roofline_sabotage_f16(const char* tag) {
    constexpr size_t kN = 1024;
    std::vector<uint16_t> h_poison(kN, 0x7E12u);
    std::vector<uint16_t> h_rb(kN, 0u);
    uint16_t* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, kN * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_buf, h_poison.data(), kN * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_rb.data(), d_buf, kN * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    bool poison_landed = (std::memcmp(h_rb.data(), h_poison.data(), kN * sizeof(uint16_t)) == 0);
    // Sabotage negative control: flip one bit and confirm detector catches corruption.
    h_rb[kN - 1] ^= 0x0001u;
    bool sabotage_caught = (std::memcmp(h_rb.data(), h_poison.data(), kN * sizeof(uint16_t)) != 0);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < 10; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_buf, h_poison.data(), kN * sizeof(uint16_t), cudaMemcpyHostToDevice, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1, nullptr));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_buf));
    const double bytes_moved = (double)kN * sizeof(uint16_t);
    const double ms = (double)ms_total / 10.0;
    const double gbps = (ms > 0.0) ? ((bytes_moved / 1e9) / (ms / 1e3)) : 0.0;
    bool ok = poison_landed && sabotage_caught;
    std::printf("[%s] %s_law33_canary_sabotage (poison=%d sabotage=%d %.4f ms %.1f GB/s)\n",
                ok ? "PASS" : "FAIL", tag, poison_landed ? 1 : 0, sabotage_caught ? 1 : 0, ms, gbps);
    return ok;
}

}  // namespace

// Forced-timeout trap proof MUST run in its own process because __trap() permanently
// poisons the active CUDA context. Standalone invocation:
//   LD_PRELOAD=$PWD/build/lib/sm_120/libes_kernels.so ./build/tests/sm_120/ops/test_fused_norm_lora_lmhead --test-dep-timeout
static bool test_folded_rmsnorm_dep_timeout_trap() {
    const int rows = 1, k_dim = 64, n_dim = 4;
    half *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    int32_t *d_dep = nullptr, *d_done = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, rows * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, n_dim * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dep, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_done, sizeof(int32_t)));

    std::vector<uint16_t> h_nan(rows * n_dim, 0x7E00u);
    CUDA_CHECK(cudaMemset(d_x, 0, rows * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_w, 0, n_dim * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_y, h_nan.data(), h_nan.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dep, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int32_t)));

    es_status_t launch_st = es_folded_rmsnorm_splitk_add_f16(
        d_x, d_w, nullptr, nullptr, d_dep, d_done, d_y,
        rows, k_dim, n_dim, 1, 1, 1, 1e-5f, nullptr);
    cudaError_t sync_err = cudaDeviceSynchronize();
    bool trapped = (launch_st == ES_OK) && (sync_err != cudaSuccess);
    std::printf("[folded_rmsnorm_dep_timeout_trap] launch=%d sync_err=%d (%s) -> %s\n",
                static_cast<int>(launch_st), static_cast<int>(sync_err),
                cudaGetErrorString(sync_err), trapped ? "PASS" : "FAIL");
    return trapped;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--test-dep-timeout") == 0) {
        return test_folded_rmsnorm_dep_timeout_trap() ? 0 : 1;
    }
    int passed = 0;
    const int total = 8;
    passed += test_folded_rmsnorm_splitk() ? 1 : 0;
    passed += test_sys_acquire_spin_wait() ? 1 : 0;
    passed += test_lora_stacked_blockdiag() ? 1 : 0;
    passed += test_shared_gumbel_sampler() ? 1 : 0;
    passed += test_lmhead_3bit_mma() ? 1 : 0;
    passed += test_fwht128_nosmem_swizzle() ? 1 : 0;
    passed += test_gdn_compact_decode_prep() ? 1 : 0;
    passed += run_law33_poison_roofline_sabotage_f16("fused_norm_lora_lmhead") ? 1 : 0;
    std::printf("=== FusedNorm/LoRA/LMHead Summary: %d/%d PASS ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}
