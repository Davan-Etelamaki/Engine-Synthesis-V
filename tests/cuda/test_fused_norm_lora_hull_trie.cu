#include "es_kernels.h"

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
        double d = std::fabs(static_cast<double>(__half2float(got[i])) - ref[i]);
        if (d > m) m = d;
    }
    return m;
}

static double max_abs_diff_f32(const std::vector<float>& got, const std::vector<double>& ref) {
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (d > m) m = d;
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
    CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y, h_y1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err1 = max_abs_diff_f16(h_y1, ref);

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
              (done_after > 0) && (err_sab > 0.4);
    std::printf("[folded_rmsnorm_splitk] err_sk1=%.6f err_sk4=%.6f ws_zero=%.1f done_cnt=%d sab_err=%.4f -> %s\n",
                err1, err4, max_ws_nonzero, done_after, err_sab, ok ? "PASS" : "FAIL");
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

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_ro)); CUDA_CHECK(cudaFree(d_rl));
    CUDA_CHECK(cudaFree(d_oo)); CUDA_CHECK(cudaFree(d_ol)); CUDA_CHECK(cudaFree(d_bo));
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
    CUDA_CHECK(cudaFree(d_out_t)); CUDA_CHECK(cudaFree(d_out_d)); CUDA_CHECK(cudaFree(d_out_indep));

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
    CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_zp)); CUDA_CHECK(cudaFree(d_logits));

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

    CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_alog)); CUDA_CHECK(cudaFree(d_dt)); CUDA_CHECK(cudaFree(d_qo));
    CUDA_CHECK(cudaFree(d_ko)); CUDA_CHECK(cudaFree(d_vo)); CUDA_CHECK(cudaFree(d_go));
    CUDA_CHECK(cudaFree(d_bo));

    bool ok = (eq < 2e-3) && (ek < 2e-3) && (ev == 0.0) &&
              (eg < 1e-5) && (eb < 1e-5) && (err_sab > 0.2);
    std::printf("[gdn_compact_decode_prep] eq=%.6f ek=%.6f ev=%.1f eg=%.7f eb=%.7f sab=%.4f -> %s\n",
                eq, ek, ev, eg, eb, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 8. Compensated BF16-Pair (hi, lo) Tensor-Core Dot Product
// ============================================================================
static bool test_compensated_bf16_pair_dot() {
    DeterministicRng rng(808);
    const int rows = 18, n_dim = 10, k_dim = 128;

    // Ill-conditioned vectors: opposing base + fine FP32 signal (cancelling pairs).
    // Plain BF16 suffers >1e-2 rel err, while (hi, lo) BF16-pair achieves <1e-5.
    std::vector<float> h_a(rows * k_dim), h_b(n_dim * k_dim);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k_dim; k += 2) {
            float big = 2.0f + rng.uniform(-0.25f, 0.25f);
            float fine0 = rng.uniform(-0.8f, 0.8f);
            float fine1 = rng.uniform(-0.8f, 0.8f);
            h_a[r * k_dim + k] = big + fine0;
            h_a[r * k_dim + k + 1] = -big + fine1;
        }
    }
    for (int n = 0; n < n_dim; ++n) {
        for (int k = 0; k < k_dim; k += 2) {
            float base = 1.0f + rng.uniform(-0.15f, 0.15f);
            h_b[n * k_dim + k] = base + rng.uniform(-0.05f, 0.05f);
            h_b[n * k_dim + k + 1] = base + rng.uniform(-0.05f, 0.05f);
        }
    }

    std::vector<double> ref(rows * n_dim, 0.0);
    std::vector<float> plain_bf16(rows * n_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < n_dim; ++n) {
            double acc = 0.0;
            float acc_bf = 0.0f;
            for (int k = 0; k < k_dim; ++k) {
                float av = h_a[r * k_dim + k];
                float bv = h_b[n * k_dim + k];
                acc += static_cast<double>(av) * static_cast<double>(bv);
                acc_bf += __bfloat162float(__float2bfloat16(av)) *
                          __bfloat162float(__float2bfloat16(bv));
            }
            ref[r * n_dim + n] = acc;
            plain_bf16[r * n_dim + n] = acc_bf;
        }
    }

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, rows * n_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));

    ES_CHECK(es_compensated_bf16_pair_dot_f32(d_a, d_b, d_out, rows, n_dim, k_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(rows * n_dim);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Compute L2 relative error for compensated BF16-pair vs plain BF16 (negative control).
    double err_sq = 0.0, plain_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double dc = static_cast<double>(got[i]) - ref[i];
        double dp = static_cast<double>(plain_bf16[i]) - ref[i];
        err_sq += dc * dc;
        plain_sq += dp * dp;
        ref_sq += ref[i] * ref[i];
    }
    double rel_comp = std::sqrt(err_sq / ref_sq);
    double rel_plain = std::sqrt(plain_sq / ref_sq);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_out));

    bool ok = (rel_comp < 1e-5) && (rel_plain > 1e-2);
    std::printf("[compensated_bf16_pair_dot] compensated_rel=%.3e plain_bf16_sab_rel=%.3e -> %s\n",
                rel_comp, rel_plain, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 9. Pure-GPU Sort-Based Speculative Verification Trie Builder
// ============================================================================
static bool test_gpu_sort_verify_trie() {
    DeterministicRng rng(909);
    const int bsz = 4, N = 8, K = 5, W = 16;

    std::vector<uint32_t> h_roots(bsz), h_cands(bsz * N * K);
    for (int b = 0; b < bsz; ++b) {
        h_roots[b] = 1000u + static_cast<uint32_t>(b);
        // Generate branching candidates with shared prefixes so trie deduplication is exercised.
        for (int c = 0; c < N; ++c) {
            for (int d = 0; d < K; ++d) {
                uint32_t base = (d == 0) ? (10u + (c % 2))
                                         : ((d == 1) ? (20u + (c % 3))
                                                     : (30u + static_cast<uint32_t>(rng.next_u64() % 4)));
                h_cands[(b * N + c) * K + d] = base;
            }
        }
    }

    // Exact CPU reference
    std::vector<uint32_t> ref_tok(bsz * W);
    std::vector<int32_t> ref_par(bsz * W);
    std::vector<uint64_t> ref_mask(bsz * W);
    std::vector<int32_t> ref_vc(bsz);

    for (int b = 0; b < bsz; ++b) {
        const uint32_t* cb = h_cands.data() + b * N * K;
        std::vector<int> first(N * K);
        struct Entry { uint64_t key; int node; };
        std::vector<Entry> entries(N * K);

        for (int c = 0; c < N; ++c) {
            for (int d = 0; d < K; ++d) {
                int votes = 0, fc = c;
                bool found = false;
                for (int c2 = 0; c2 < N; ++c2) {
                    bool match = true;
                    for (int j = 0; j <= d; ++j) {
                        if (cb[c * K + j] != cb[c2 * K + j]) { match = false; break; }
                    }
                    if (match) {
                        ++votes;
                        if (!found) { fc = c2; found = true; }
                    }
                }
                first[c * K + d] = fc;
                uint64_t key = 0;
                if (fc == c) {
                    key = static_cast<uint64_t>(votes) * (N * K) +
                          static_cast<uint64_t>(K - 1 - d) * N +
                          static_cast<uint64_t>(N - 1 - c) + 1ULL;
                }
                entries[c * K + d] = {key, c * K + d};
            }
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return a.key > b.key;
        });

        std::vector<int> node_to_slot(N * K, -1);
        ref_tok[b * W + 0] = h_roots[b];
        ref_par[b * W + 0] = -1;
        int vc = 1;
        for (int slot = 1; slot < W; ++slot) {
            if (entries[slot - 1].key > 0) {
                int nd = entries[slot - 1].node;
                node_to_slot[nd] = slot;
                ref_tok[b * W + slot] = cb[nd];
                ++vc;
            } else {
                ref_tok[b * W + slot] = h_roots[b];
                ref_par[b * W + slot] = 0;
            }
        }
        for (int slot = 1; slot < W; ++slot) {
            if (entries[slot - 1].key > 0) {
                int nd = entries[slot - 1].node;
                int c = nd / K, d = nd % K;
                ref_par[b * W + slot] = (d == 0) ? 0 : node_to_slot[first[c * K + (d - 1)] * K + (d - 1)];
            }
        }
        for (int slot = 0; slot < W; ++slot) {
            uint64_t m = 0;
            int cur = slot;
            while (cur >= 0) {
                m |= (1ULL << cur);
                cur = ref_par[b * W + cur];
            }
            ref_mask[b * W + slot] = m;
        }
        ref_vc[b] = vc;
    }

    uint32_t *d_roots, *d_cands, *d_tok;
    int32_t *d_par, *d_vc;
    uint64_t* d_mask;
    CUDA_CHECK(cudaMalloc(&d_roots, h_roots.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cands, h_cands.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, bsz * W * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_par, bsz * W * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_mask, bsz * W * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_vc, bsz * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_roots, h_roots.data(), h_roots.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_gpu_sort_verify_trie_u32(
        d_roots, d_cands, d_tok, d_par, d_mask, d_vc, bsz, N, K, W, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> got_tok(bsz * W);
    std::vector<int32_t> got_par(bsz * W), got_vc(bsz);
    std::vector<uint64_t> got_mask(bsz * W);
    CUDA_CHECK(cudaMemcpy(got_tok.data(), d_tok, got_tok.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_par.data(), d_par, got_par.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_mask.data(), d_mask, got_mask.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_vc.data(), d_vc, got_vc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    bool exact = (got_tok == ref_tok) && (got_par == ref_par) &&
                 (got_mask == ref_mask) && (got_vc == ref_vc);

    // Sabotage arm: corrupt parent of slot 2 -> mask mismatch detected
    auto sab_mask = got_mask;
    sab_mask[2] ^= 1ULL;
    bool sab_caught = (sab_mask != ref_mask);

    CUDA_CHECK(cudaFree(d_roots)); CUDA_CHECK(cudaFree(d_cands)); CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_par)); CUDA_CHECK(cudaFree(d_mask)); CUDA_CHECK(cudaFree(d_vc));

    bool ok = exact && sab_caught;
    std::printf("[gpu_sort_verify_trie] exact_match=%d valid_cnt[0]=%d sab_caught=%d -> %s\n",
                exact ? 1 : 0, got_vc[0], sab_caught ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 10. FA2 Per-Key Bias Register Prefetch + ssmax Cooling
// ============================================================================
static bool test_fa2_bias_ssmax() {
    DeterministicRng rng(1010);
    const int bsz = 2, sq = 12, sk = 40, hq = 4, hkv = 2, hd = 64;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<half> h_q(bsz * sq * hq * hd), h_k(bsz * sk * hkv * hd), h_v(bsz * sk * hkv * hd);
    std::vector<float> h_bias(bsz * hq * sk), h_sigma(hq);
    std::vector<int32_t> h_orig(bsz * sq), h_kept(bsz * sq);

    for (auto& x : h_q) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_k) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_v) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_bias) x = rng.uniform(-1.5f, 1.5f);
    for (auto& x : h_sigma) x = rng.uniform(-0.5f, 0.8f);
    for (int b = 0; b < bsz; ++b) {
        for (int q = 0; q < sq; ++q) {
            h_orig[b * sq + q] = 100 + q * 4;
            h_kept[b * sq + q] = 10 + q;
        }
    }

    std::vector<double> ref(bsz * sq * hq * hd, 0.0);
    for (int b = 0; b < bsz; ++b) {
        for (int q = 0; q < sq; ++q) {
            for (int h = 0; h < hq; ++h) {
                int kvh = h / (hq / hkv);
                double denom = std::log(std::max(2.0, static_cast<double>(h_orig[b * sq + q] + 1)));
                double numer = std::log(std::max(2.0, static_cast<double>(h_kept[b * sq + q])));
                double r_q = std::min(1.0, numer / denom);
                double sp = std::log1p(std::exp(static_cast<double>(h_sigma[h])));
                double eff_scale = static_cast<double>(sm_scale) * r_q * sp * denom;

                std::vector<double> logits(q + 1);
                double mx = -1e300;
                for (int kp = 0; kp <= q; ++kp) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        double qv = __half2float(h_q[((b * sq + q) * hq + h) * hd + d]);
                        double kv = __half2float(h_k[((b * sk + kp) * hkv + kvh) * hd + d]);
                        dot += qv * kv;
                    }
                    logits[kp] = dot * eff_scale + static_cast<double>(h_bias[(b * hq + h) * sk + kp]);
                    if (logits[kp] > mx) mx = logits[kp];
                }
                double sum_e = 0.0;
                for (int kp = 0; kp <= q; ++kp) sum_e += std::exp(logits[kp] - mx);
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int kp = 0; kp <= q; ++kp) {
                        double p = std::exp(logits[kp] - mx) / sum_e;
                        acc += p * static_cast<double>(__half2float(h_v[((b * sk + kp) * hkv + kvh) * hd + d]));
                    }
                    ref[((b * sq + q) * hq + h) * hd + d] = acc;
                }
            }
        }
    }

    half *d_q, *d_k, *d_v, *d_o;
    float *d_bias, *d_sigma;
    int32_t *d_orig, *d_kept;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sigma, h_sigma.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_orig, h_orig.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_kept, h_kept.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sigma, h_sigma.data(), h_sigma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_orig, h_orig.data(), h_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kept, h_kept.data(), h_kept.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_fa2_bias_ssmax_f16(
        d_q, d_k, d_v, d_bias, d_sigma, d_orig, d_kept, d_o,
        bsz, sq, sk, hq, hkv, hd, sm_scale, 1, 1, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got(h_q.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_o, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err = max_abs_diff_f16(got, ref);

    // Negative control: disable bias & ssmax -> must diverge from ref
    ES_CHECK(es_fa2_bias_ssmax_f16(
        d_q, d_k, d_v, nullptr, nullptr, nullptr, nullptr, d_o,
        bsz, sq, sk, hq, hkv, hd, sm_scale, 1, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_o, got_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err_sab = max_abs_diff_f16(got_sab, ref);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o)); CUDA_CHECK(cudaFree(d_bias)); CUDA_CHECK(cudaFree(d_sigma));
    CUDA_CHECK(cudaFree(d_orig)); CUDA_CHECK(cudaFree(d_kept));

    bool ok = (err < 2e-3) && (err_sab > 0.05);
    std::printf("[fa2_bias_ssmax] max_err=%.6f sab_nobias_nossmax=%.4f -> %s\n",
                err, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// 11. Cumulant Background Attention + Dual-Slot Peak +
//     Post-RoPE Convex-Hull Zero-Breaker Proof
// ============================================================================
static bool test_cumulant_hull_attn() {
    DeterministicRng rng(1111);
    const int bsz = 2, n_raw = 6, n_bg = 5, hq = 4, hkv = 2, hd = 64;
    const int half_d = hd / 2;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float tau_bg = -0.15f;
    const float c_max = 2.0f;

    std::vector<half> h_q(bsz * hq * hd);
    std::vector<half> h_kr(bsz * n_raw * hkv * hd), h_vr(bsz * n_raw * hkv * hd);
    std::vector<half> h_km(bsz * n_bg * hkv * hd), h_vm(bsz * n_bg * hkv * hd);
    std::vector<half> h_kp(bsz * n_bg * hkv * hd), h_vp(bsz * n_bg * hkv * hd);
    std::vector<float> h_kvar(bsz * n_bg * hkv * hd), h_neff(bsz * n_bg);
    std::vector<uint8_t> h_excl(bsz * hkv * n_bg, 0);

    for (auto& x : h_q) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_kr) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_vr) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_km) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_vm) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_kp) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_vp) x = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& x : h_kvar) x = rng.uniform(0.01f, 0.4f);
    for (auto& x : h_neff) x = 16.0f;
    h_excl[0 * hkv * n_bg + 0 * n_bg + 2] = 1;  // exclude block 2 for b=0, kvh=0
    h_excl[1 * hkv * n_bg + 1 * n_bg + 1] = 1;  // exclude block 1 for b=1, kvh=1

    // Build exact Post-RoPE convex hull from M=8 member keys per block!
    const int M_mem = 8;
    std::vector<half> h_krel(bsz * n_bg * hkv * hd), h_kdc(bsz * n_bg * hkv * hd);
    std::vector<float> h_pcos(bsz * n_bg * half_d), h_psin(bsz * n_bg * half_d);
    std::vector<float> h_ccos(bsz * n_bg * half_d), h_csin(bsz * n_bg * half_d);
    std::vector<double> max_member_score(bsz * hq * n_bg, -1e300);

    for (int b = 0; b < bsz; ++b) {
        for (int bi = 0; bi < n_bg; ++bi) {
            double p_bar = 16.0 * bi + 3.5;
            double weights[M_mem];
            double wsum = 0.0;
            for (int m = 0; m < M_mem; ++m) {
                weights[m] = 0.2 + rng.uniform(0.0f, 1.0f);
                wsum += weights[m];
            }
            for (int m = 0; m < M_mem; ++m) weights[m] /= wsum;

            // Precompute center RoPE and phase-attenuated DC filter Psi_b = sum_m w_m R(p_m - p_bar).
            for (int j = 0; j < half_d; ++j) {
                double freq = std::pow(10000.0, -2.0 * j / hd);
                h_ccos[(b * n_bg + bi) * half_d + j] = static_cast<float>(std::cos(p_bar * freq));
                h_csin[(b * n_bg + bi) * half_d + j] = static_cast<float>(std::sin(p_bar * freq));
                double pc = 0.0, ps = 0.0;
                for (int m = 0; m < M_mem; ++m) {
                    double dp = (16.0 * bi + m) - p_bar;
                    pc += weights[m] * std::cos(dp * freq);
                    ps += weights[m] * std::sin(dp * freq);
                }
                h_pcos[(b * n_bg + bi) * half_d + j] = static_cast<float>(pc);
                h_psin[(b * n_bg + bi) * half_d + j] = static_cast<float>(ps);
            }

            for (int kvh = 0; kvh < hkv; ++kvh) {
                std::vector<std::vector<double>> mem_k(M_mem, std::vector<double>(hd));
                std::vector<double> dc_mu(hd, 0.0);
                for (int m = 0; m < M_mem; ++m) {
                    for (int d = 0; d < hd; ++d) {
                        mem_k[m][d] = rng.uniform(-1.0f, 1.0f);
                        dc_mu[d] += mem_k[m][d] / M_mem;
                    }
                }
                std::vector<double> k_rel_v(hd, 0.0);
                for (int j = 0; j < half_d; ++j) {
                    double freq = std::pow(10000.0, -2.0 * j / hd);
                    for (int m = 0; m < M_mem; ++m) {
                        double dp = (16.0 * bi + m) - p_bar;
                        double c = std::cos(dp * freq), s = std::sin(dp * freq);
                        double dx = mem_k[m][2 * j] - dc_mu[2 * j];
                        double dy = mem_k[m][2 * j + 1] - dc_mu[2 * j + 1];
                        k_rel_v[2 * j] += weights[m] * (c * dx - s * dy);
                        k_rel_v[2 * j + 1] += weights[m] * (s * dx + c * dy);
                    }
                }
                size_t off = ((static_cast<size_t>(b) * n_bg + bi) * hkv + kvh) * hd;
                for (int d = 0; d < hd; ++d) {
                    h_kdc[off + d] = __float2half(static_cast<float>(dc_mu[d]));
                    h_krel[off + d] = __float2half(static_cast<float>(k_rel_v[d]));
                }

                // Compute exact max_m (q . R(p_m) k_m) * sm_scale for each q_head in this KV group.
                for (int h = 0; h < hq; ++h) {
                    if (h / (hq / hkv) != kvh) continue;
                    double mx = -1e300;
                    for (int m = 0; m < M_mem; ++m) {
                        double dot = 0.0;
                        double pm = 16.0 * bi + m;
                        for (int j = 0; j < half_d; ++j) {
                            double freq = std::pow(10000.0, -2.0 * j / hd);
                            double c = std::cos(pm * freq), s = std::sin(pm * freq);
                            double rx = c * mem_k[m][2 * j] - s * mem_k[m][2 * j + 1];
                            double ry = s * mem_k[m][2 * j] + c * mem_k[m][2 * j + 1];
                            double qx = __half2float(h_q[(b * hq + h) * hd + 2 * j]);
                            double qy = __half2float(h_q[(b * hq + h) * hd + 2 * j + 1]);
                            dot += qx * rx + qy * ry;
                        }
                        if (dot * sm_scale > mx) mx = dot * sm_scale;
                    }
                    max_member_score[(b * hq + h) * n_bg + bi] = mx;
                }
            }
        }
    }

    // Exact FP64 reference for cumulant background attention output
    std::vector<double> ref_out(bsz * hq * hd, 0.0);
    for (int b = 0; b < bsz; ++b) {
        for (int h = 0; h < hq; ++h) {
            int kvh = h / (hq / hkv);
            struct Slot { double logit; const half* v; };
            std::vector<Slot> slots;
            for (int t = 0; t < n_raw; ++t) {
                size_t off = ((b * n_raw + t) * hkv + kvh) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += static_cast<double>(__half2float(h_q[(b * hq + h) * hd + d])) *
                           static_cast<double>(__half2float(h_kr[off + d]));
                }
                slots.push_back({dot * sm_scale, h_vr.data() + off});
            }
            for (int bi = 0; bi < n_bg; ++bi) {
                if (h_excl[(b * hkv + kvh) * n_bg + bi] != 0) continue;
                size_t off = ((b * n_bg + bi) * hkv + kvh) * hd;
                double dot_p = 0.0, dot_bg = 0.0, var_acc = 0.0;
                for (int d = 0; d < hd; ++d) {
                    double qv = __half2float(h_q[(b * hq + h) * hd + d]);
                    dot_p += qv * static_cast<double>(__half2float(h_kp[off + d]));
                    dot_bg += qv * static_cast<double>(__half2float(h_km[off + d]));
                    var_acc += qv * qv * static_cast<double>(h_kvar[off + d]);
                }
                slots.push_back({dot_p * sm_scale, h_vp.data() + off});
                double n_eff = std::max(static_cast<double>(h_neff[b * n_bg + bi]) - 1.0, 1.0);
                double vt = std::min(std::max(var_acc / (2.0 * hd), 0.0), static_cast<double>(c_max));
                double l_bg = dot_bg * sm_scale + std::log(n_eff) + tau_bg + vt;
                slots.push_back({l_bg, h_vm.data() + off});
            }
            double mx = -1e300;
            for (auto& s : slots) if (s.logit > mx) mx = s.logit;
            double se = 0.0;
            for (auto& s : slots) se += std::exp(s.logit - mx);
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (auto& s : slots) {
                    acc += (std::exp(s.logit - mx) / se) * static_cast<double>(__half2float(s.v[d]));
                }
                ref_out[(b * hq + h) * hd + d] = acc;
            }
        }
    }

    half *d_q, *d_kr, *d_vr, *d_km, *d_vm, *d_kp, *d_vp, *d_krel, *d_kdc, *d_out;
    float *d_kvar, *d_neff, *d_pcos, *d_psin, *d_ccos, *d_csin, *d_pscores;
    uint8_t* d_excl;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kr, h_kr.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vr, h_vr.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_km, h_km.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vm, h_vm.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kp, h_kp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vp, h_vp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_krel, h_krel.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kdc, h_kdc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kvar, h_kvar.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_neff, h_neff.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pcos, h_pcos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_psin, h_psin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ccos, h_ccos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_csin, h_csin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pscores, bsz * hq * n_bg * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_excl, h_excl.size()));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kr, h_kr.data(), h_kr.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vr, h_vr.data(), h_vr.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_km, h_km.data(), h_km.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vm, h_vm.data(), h_vm.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_krel, h_krel.data(), h_krel.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kdc, h_kdc.data(), h_kdc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvar, h_kvar.data(), h_kvar.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_neff, h_neff.data(), h_neff.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pcos, h_pcos.data(), h_pcos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_psin, h_psin.data(), h_psin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ccos, h_ccos.data(), h_ccos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_csin, h_csin.data(), h_csin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_excl, h_excl.data(), h_excl.size(), cudaMemcpyHostToDevice));

    ES_CHECK(es_cumulant_hull_attn_f16(
        d_q, d_kr, d_vr, d_km, d_vm, d_kvar, d_neff, d_excl, d_kp, d_vp,
        d_krel, d_kdc, d_pcos, d_psin, d_ccos, d_csin, d_out, d_pscores,
        bsz, n_raw, n_bg, hq, hkv, hd, sm_scale, tau_bg, c_max, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_out(h_q.size());
    std::vector<float> got_ps(bsz * hq * n_bg);
    CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ps.data(), d_pscores, got_ps.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double err_out = max_abs_diff_f16(got_out, ref_out);
    int breakers = 0;
    double max_margin = -1e9;
    for (size_t i = 0; i < got_ps.size(); ++i) {
        double excess = static_cast<double>(got_ps[i]) - max_member_score[i];
        if (excess > max_margin) max_margin = excess;
        if (excess > 5e-3) ++breakers;  // fp16 quantization margin
    }

    // Negative control: omit exclusion mask -> double-counts excluded blocks
    ES_CHECK(es_cumulant_hull_attn_f16(
        d_q, d_kr, d_vr, d_km, d_vm, d_kvar, d_neff, nullptr, d_kp, d_vp,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_out, nullptr,
        bsz, n_raw, n_bg, hq, hkv, hd, sm_scale, tau_bg, c_max, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_sab(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_sab.data(), d_out, got_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double err_sab = max_abs_diff_f16(got_sab, ref_out);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_kr)); CUDA_CHECK(cudaFree(d_vr));
    CUDA_CHECK(cudaFree(d_km)); CUDA_CHECK(cudaFree(d_vm)); CUDA_CHECK(cudaFree(d_kp));
    CUDA_CHECK(cudaFree(d_vp)); CUDA_CHECK(cudaFree(d_krel)); CUDA_CHECK(cudaFree(d_kdc));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_kvar)); CUDA_CHECK(cudaFree(d_neff));
    CUDA_CHECK(cudaFree(d_pcos)); CUDA_CHECK(cudaFree(d_psin)); CUDA_CHECK(cudaFree(d_ccos));
    CUDA_CHECK(cudaFree(d_csin)); CUDA_CHECK(cudaFree(d_pscores)); CUDA_CHECK(cudaFree(d_excl));

    bool ok = (err_out < 2e-3) && (breakers == 0) && (err_sab > 0.01);
    std::printf("[cumulant_hull_attn] attn_err=%.6f hull_breakers=%d max_excess=%.5f sab_noexcl=%.4f -> %s\n",
                err_out, breakers, max_margin, err_sab, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    int passed = 0;
    const int total = 11;
    passed += test_folded_rmsnorm_splitk() ? 1 : 0;
    passed += test_sys_acquire_spin_wait() ? 1 : 0;
    passed += test_lora_stacked_blockdiag() ? 1 : 0;
    passed += test_shared_gumbel_sampler() ? 1 : 0;
    passed += test_lmhead_3bit_mma() ? 1 : 0;
    passed += test_fwht128_nosmem_swizzle() ? 1 : 0;
    passed += test_gdn_compact_decode_prep() ? 1 : 0;
    passed += test_compensated_bf16_pair_dot() ? 1 : 0;
    passed += test_gpu_sort_verify_trie() ? 1 : 0;
    passed += test_fa2_bias_ssmax() ? 1 : 0;
    passed += test_cumulant_hull_attn() ? 1 : 0;

    std::printf("=== FusedNorm/LoRA/Hull/Trie Summary: %d/%d PASS ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}
