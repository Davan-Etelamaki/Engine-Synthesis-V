// Scope: Real-dim CUDA proofs for subspace projection, SwiGLU z-needle shaving, residual steering, and histogram/radix top-k.
// Targets: es_subspace_project_f32, es_swiglu_zshave_f32, es_residual_steer_add_f32, es_hist_topk_f32.
// Invariants: FP64 CPU oracle parity, NaN poison + 256B OOB canaries, f(0)==0 zero-DC, tangential/cap bounds, exact top-k.
#include "test_common.cuh"
#include "es_kernels/es_gdn_ops_synth.h"

namespace {

static uint32_t host_float_to_ordered_u32(float x) {
    if (std::isnan(x)) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static void make_orthonormal_basis(std::vector<float>& q, int32_t rank, int32_t dim, Xorshift32& rng) {
    q.assign(static_cast<size_t>(rank) * dim, 0.0f);
    for (int32_t r = 0; r < rank; ++r) {
        std::vector<double> v(dim);
        for (int32_t d = 0; d < dim; ++d) v[d] = static_cast<double>(rng.next_f32(-1.0f, 1.0f));
        // Modified Gram-Schmidt in FP64
        for (int32_t prev = 0; prev < r; ++prev) {
            double dot = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                dot += v[d] * static_cast<double>(q[static_cast<size_t>(prev) * dim + d]);
            }
            for (int32_t d = 0; d < dim; ++d) {
                v[d] -= dot * static_cast<double>(q[static_cast<size_t>(prev) * dim + d]);
            }
        }
        double norm2 = 0.0;
        for (int32_t d = 0; d < dim; ++d) norm2 += v[d] * v[d];
        const double inv = 1.0 / std::sqrt(norm2 + 1e-24);
        for (int32_t d = 0; d < dim; ++d) {
            q[static_cast<size_t>(r) * dim + d] = static_cast<float>(v[d] * inv);
        }
    }
}

static bool test_subspace_project_case(
    const char* name,
    int32_t rows,
    int32_t dim,
    int32_t rank,
    float beta,
    int32_t tangential,
    float cap_ratio,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0x50B50001u ^ static_cast<uint32_t>(dim * 13 + rank * 7 + tangential));
    std::vector<float> h_x(static_cast<size_t>(rows) * dim);
    std::vector<float> h_q;
    std::vector<float> h_ref(static_cast<size_t>(rows) * dim);
    fill_rand_f32(h_x, rng, -2.0f, 2.0f);
    make_orthonormal_basis(h_q, rank, dim, rng);
    fill_rand_f32(h_ref, rng, -1.0f, 1.0f);

    // FP64 CPU reference
    std::vector<float> out_ref(h_x.size(), 0.0f);
    for (int32_t row = 0; row < rows; ++row) {
        std::vector<double> y(dim);
        for (int32_t d = 0; d < dim; ++d) y[d] = static_cast<double>(h_x[static_cast<size_t>(row) * dim + d]);
        for (int32_t r = 0; r < rank; ++r) {
            double dot = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                dot += static_cast<double>(h_x[static_cast<size_t>(row) * dim + d]) *
                       static_cast<double>(h_q[static_cast<size_t>(r) * dim + d]);
            }
            const double c = static_cast<double>(beta) * dot;
            for (int32_t d = 0; d < dim; ++d) {
                y[d] -= c * static_cast<double>(h_q[static_cast<size_t>(r) * dim + d]);
            }
        }
        double norm2_ref = 0.0;
        for (int32_t d = 0; d < dim; ++d) {
            const double rv = static_cast<double>(h_ref[static_cast<size_t>(row) * dim + d]);
            norm2_ref += rv * rv;
        }
        if (tangential != 0 && norm2_ref > 1e-12) {
            double dot_yr = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                dot_yr += y[d] * static_cast<double>(h_ref[static_cast<size_t>(row) * dim + d]);
            }
            const double alpha = dot_yr / norm2_ref;
            for (int32_t d = 0; d < dim; ++d) {
                y[d] -= alpha * static_cast<double>(h_ref[static_cast<size_t>(row) * dim + d]);
            }
        }
        if (cap_ratio > 0.0f) {
            double norm2_y = 0.0;
            for (int32_t d = 0; d < dim; ++d) norm2_y += y[d] * y[d];
            const double norm_y = std::sqrt(norm2_y);
            const double limit = static_cast<double>(cap_ratio) * std::sqrt(norm2_ref);
            double scale = 1.0;
            if (limit <= 0.0) {
                scale = 0.0;
            } else if (norm_y > 1e-12) {
                scale = (limit * std::tanh(norm_y / limit)) / norm_y;
            }
            for (int32_t d = 0; d < dim; ++d) y[d] *= scale;
        }
        for (int32_t d = 0; d < dim; ++d) {
            out_ref[static_cast<size_t>(row) * dim + d] = static_cast<float>(y[d]);
        }
    }

    law33::GuardedBuf<float> d_x(h_x.size()), d_q(h_q.size()), d_ref(h_ref.size()), d_out(h_x.size());
    d_x.upload(h_x);
    d_q.upload(h_q);
    d_ref.upload(h_ref);
    d_out.poison_and_verify();

    const bool pass_ref = (tangential != 0 || cap_ratio > 0.0f);
    es_status_t st = es_subspace_project_f32(
        d_x.ptr(), d_q.ptr(), pass_ref ? d_ref.ptr() : nullptr, d_out.ptr(),
        rows, dim, rank, beta, tangential, cap_ratio, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries(name) && d_q.verify_canaries(name);
    std::vector<float> h_out = d_out.download();
    const ErrStats err = compute_err_f32(h_out.data(), out_ref.data(), out_ref.size());

    // Geometric invariant assertions: orthogonality & soft magnitude cap
    bool geom_ok = true;
    for (int32_t row = 0; row < rows; ++row) {
        double dot_yr = 0.0, ny2 = 0.0, nr2 = 0.0;
        for (int32_t d = 0; d < dim; ++d) {
            const double yv = h_out[static_cast<size_t>(row) * dim + d];
            const double rv = h_ref[static_cast<size_t>(row) * dim + d];
            dot_yr += yv * rv;
            ny2 += yv * yv;
            nr2 += rv * rv;
        }
        if (tangential != 0) {
            const double cos_ang = std::fabs(dot_yr) / (std::sqrt(ny2 * nr2) + 1e-12);
            if (cos_ang > 1e-5) geom_ok = false;
        }
        if (cap_ratio > 0.0f) {
            const double limit = static_cast<double>(cap_ratio) * std::sqrt(nr2);
            if (std::sqrt(ny2) > limit * (1.0 + 1e-5)) geom_ok = false;
        }
    }

    const double bytes = static_cast<double>(h_x.size() * 2 + h_q.size() * rows) * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_subspace_project_f32(
            d_x.ptr(), d_q.ptr(), pass_ref ? d_ref.ptr() : nullptr, d_out.ptr(),
            rows, dim, rank, beta, tangential, cap_ratio, nullptr));
    });

    const bool ok = (st == ES_OK) && can_ok && geom_ok && (err.max_abs < 1e-4f) && (err.rel_l2 < 1e-5f);
    law33::report_roofline(name, ok, err.max_abs, err.rel_l2, rm, "subspace_project_f32", fails);
    return ok;
}

static bool test_swiglu_zshave_case(
    const char* name,
    int32_t rows,
    int32_t cols,
    bool use_row_scale,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0x25A7E001u ^ static_cast<uint32_t>(rows * 31 + cols));
    const size_t total = static_cast<size_t>(rows) * cols;
    std::vector<float> h_gate(total), h_up(total), h_scale(rows);
    fill_rand_f32(h_gate, rng, -8.0f, 25.0f); // Include strong positive z-needles
    fill_rand_f32(h_up, rng, -2.0f, 2.0f);
    fill_rand_f32(h_scale, rng, 0.75f, 2.5f);

    // Inject exact g == 0.0f to prove f(0) == 0 exact zero-DC
    for (int32_t r = 0; r < rows; ++r) {
        h_gate[static_cast<size_t>(r) * cols] = 0.0f;
        h_up[static_cast<size_t>(r) * cols] = 3.5f;
    }

    const float default_scale = 1.5f;
    const float shave_c = 4.0f;
    std::vector<float> ref(total, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        const double sg = use_row_scale ? static_cast<double>(h_scale[r]) : static_cast<double>(default_scale);
        const double cs = sg * static_cast<double>(shave_c);
        for (int32_t c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(r) * cols + c;
            const double g = static_cast<double>(h_gate[idx]);
            const double u = static_cast<double>(h_up[idx]);
            const double g_sm = (g > 0.0) ? (cs * std::tanh(g / cs)) : g;
            const double silu = (g_sm == 0.0) ? 0.0 : (g_sm / (1.0 + std::exp(-g_sm)));
            ref[idx] = static_cast<float>(silu * u);
        }
    }

    law33::GuardedBuf<float> d_gate(total), d_up(total), d_scale(rows), d_out(total);
    d_gate.upload(h_gate);
    d_up.upload(h_up);
    d_scale.upload(h_scale);
    d_out.poison_and_verify();

    es_status_t st = es_swiglu_zshave_f32(
        d_gate.ptr(), d_up.ptr(), use_row_scale ? d_scale.ptr() : nullptr,
        d_out.ptr(), rows, cols, default_scale, shave_c, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries(name);
    std::vector<float> h_out = d_out.download();
    const ErrStats err = compute_err_f32(h_out.data(), ref.data(), ref.size());

    // Exact f(0) == 0 zero-DC check
    bool zero_dc_ok = true;
    for (int32_t r = 0; r < rows; ++r) {
        if (h_out[static_cast<size_t>(r) * cols] != 0.0f) zero_dc_ok = false;
    }

    const double bytes = static_cast<double>(total * 3) * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_swiglu_zshave_f32(
            d_gate.ptr(), d_up.ptr(), use_row_scale ? d_scale.ptr() : nullptr,
            d_out.ptr(), rows, cols, default_scale, shave_c, nullptr));
    });

    const bool ok = (st == ES_OK) && can_ok && zero_dc_ok && (err.max_abs < 1e-4f) && (err.rel_l2 < 1e-5f);
    law33::report_roofline(name, ok, err.max_abs, err.rel_l2, rm, "swiglu_zshave_f32", fails);
    return ok;
}

static bool test_residual_steer_case(
    const char* name,
    int32_t rows,
    int32_t dim,
    int32_t layer_idx,
    int32_t band_start,
    int32_t band_end,
    float alpha,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0x57EE4001u ^ static_cast<uint32_t>(layer_idx * 19 + dim));
    const size_t total = static_cast<size_t>(rows) * dim;
    std::vector<float> h_res(total), h_vec(dim), h_gate(rows);
    fill_rand_f32(h_res, rng, -2.0f, 2.0f);
    fill_rand_f32(h_vec, rng, -0.5f, 0.5f);
    fill_rand_f32(h_gate, rng, 0.2f, 1.8f);

    const bool active = (layer_idx >= band_start) && (layer_idx <= band_end) && (alpha != 0.0f);
    std::vector<float> ref(total);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t d = 0; d < dim; ++d) {
            const size_t idx = static_cast<size_t>(r) * dim + d;
            ref[idx] = active ? (h_res[idx] + alpha * h_gate[r] * h_vec[d]) : h_res[idx];
        }
    }

    law33::GuardedBuf<float> d_res(total), d_vec(dim), d_gate(rows), d_out(total);
    d_res.upload(h_res);
    d_vec.upload(h_vec);
    d_gate.upload(h_gate);
    d_out.poison_and_verify();

    es_status_t st = es_residual_steer_add_f32(
        d_res.ptr(), d_vec.ptr(), d_gate.ptr(), d_out.ptr(),
        rows, dim, layer_idx, band_start, band_end, alpha, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries(name);
    std::vector<float> h_out = d_out.download();
    const ErrStats err = compute_err_f32(h_out.data(), ref.data(), ref.size());

    const double bytes = static_cast<double>(total * 2 + dim) * sizeof(float);
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_residual_steer_add_f32(
            d_res.ptr(), d_vec.ptr(), d_gate.ptr(), d_out.ptr(),
            rows, dim, layer_idx, band_start, band_end, alpha, nullptr));
    });

    const bool ok = (st == ES_OK) && can_ok && (err.max_abs < 1e-5f) && (err.rel_l2 < 1e-6f);
    law33::report_roofline(name, ok, err.max_abs, err.rel_l2, rm, "residual_steer_add", fails);
    return ok;
}

static bool test_hist_topk_case(
    const char* name,
    int32_t rows,
    int32_t n,
    int32_t k,
    bool adversarial_ties_and_nan,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0x709B0001u ^ static_cast<uint32_t>(n * 7 + k * 13 + rows));
    const size_t total = static_cast<size_t>(rows) * n;
    std::vector<float> h_scores(total);

    for (int32_t r = 0; r < rows; ++r) {
        float* row = h_scores.data() + static_cast<size_t>(r) * n;
        if (adversarial_ties_and_nan && (r % 2 == 1)) {
            // Adversarial all-equal + injected NaNs + tiny spike
            for (int32_t i = 0; i < n; ++i) row[i] = 3.25f;
            row[0] = NAN;
            row[n / 2] = NAN;
            row[n - 1] = 9.5f;
        } else {
            for (int32_t i = 0; i < n; ++i) {
                row[i] = rng.next_f32(-15.0f, 15.0f);
            }
            if (adversarial_ties_and_nan) {
                row[3 % n] = NAN;
                row[17 % n] = -0.0f;
                row[19 % n] = +0.0f;
                row[23 % n] = 20.0f;
                row[29 % n] = 20.0f;
            }
        }
    }

    // Independent CPU oracle: sort ordered keys descending per row
    std::vector<std::vector<uint32_t>> ref_keys(rows);
    for (int32_t r = 0; r < rows; ++r) {
        const float* row = h_scores.data() + static_cast<size_t>(r) * n;
        std::vector<uint32_t> keys(n);
        for (int32_t i = 0; i < n; ++i) keys[i] = host_float_to_ordered_u32(row[i]);
        std::partial_sort(keys.begin(), keys.begin() + k, keys.end(), std::greater<uint32_t>());
        ref_keys[r].assign(keys.begin(), keys.begin() + k);
    }

    const size_t scratch_bytes = es_hist_topk_scratch_bytes(rows, n, k);
    law33::GuardedBuf<float> d_scores(total);
    law33::GuardedBuf<float> d_vals(static_cast<size_t>(rows) * k);
    law33::GuardedBuf<int32_t> d_idx(static_cast<size_t>(rows) * k);
    law33::GuardedBuf<uint8_t> d_scratch(scratch_bytes > 0 ? scratch_bytes : 256u);

    d_scores.upload(h_scores);
    d_vals.poison_and_verify();
    d_idx.poison_and_verify();
    if (scratch_bytes > 0) d_scratch.poison_and_verify();

    es_status_t st = es_hist_topk_f32(
        d_scores.ptr(), d_vals.ptr(), d_idx.ptr(),
        scratch_bytes > 0 ? d_scratch.ptr() : nullptr, scratch_bytes,
        rows, n, k, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_vals.verify_canaries(name) && d_idx.verify_canaries(name) &&
                        d_scores.verify_canaries(name) &&
                        (scratch_bytes == 0 || d_scratch.verify_canaries(name));
    std::vector<float> h_vals = d_vals.download();
    std::vector<int32_t> h_idx = d_idx.download();

    int mism = 0;
    for (int32_t r = 0; r < rows; ++r) {
        const float* src = h_scores.data() + static_cast<size_t>(r) * n;
        std::vector<uint32_t> got_keys(k);
        std::vector<int32_t> seen;
        seen.reserve(k);
        for (int32_t j = 0; j < k; ++j) {
            const int32_t col = h_idx[static_cast<size_t>(r) * k + j];
            const float gv = h_vals[static_cast<size_t>(r) * k + j];
            if (col < 0 || col >= n) {
                ++mism;
                continue;
            }
            const uint32_t gk = host_float_to_ordered_u32(gv);
            const uint32_t sk = host_float_to_ordered_u32(src[col]);
            if (gk != sk) ++mism;
            got_keys[j] = gk;
            seen.push_back(col);
        }
        // Check duplicate indices
        std::sort(seen.begin(), seen.end());
        for (size_t j = 1; j < seen.size(); ++j) {
            if (seen[j] == seen[j - 1]) ++mism;
        }
        // For k <= 256, verify descending order directly; for k > 256 sort before comparing multiset
        if (k > 256) {
            std::sort(got_keys.begin(), got_keys.end(), std::greater<uint32_t>());
        }
        for (int32_t j = 0; j < k; ++j) {
            if (got_keys[j] != ref_keys[r][j]) ++mism;
        }
    }

    const double bytes = static_cast<double>(total * sizeof(float) + static_cast<size_t>(rows) * k * (sizeof(float) + sizeof(int32_t)));
    const law33::RooflineMetrics rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_hist_topk_f32(
            d_scores.ptr(), d_vals.ptr(), d_idx.ptr(),
            scratch_bytes > 0 ? d_scratch.ptr() : nullptr, scratch_bytes,
            rows, n, k, nullptr));
    });

    const bool ok = (st == ES_OK) && can_ok && (mism == 0);
    law33::report_roofline(name, ok, static_cast<double>(mism), 0.0, rm, "hist_radix_topk", fails);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_subspace_steer_topk_proof (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    // 3. Subspace projection + tangential + soft cap
    test_subspace_project_case("subspace_r4_d4096_rank16_plain", 4, 4096, 16, 0.85f, 0, 0.0f, args, fails);
    test_subspace_project_case("subspace_r4_d4096_rank16_tang_cap", 4, 4096, 16, 1.0f, 1, 0.5f, args, fails);

    // 4a. Pre-SiLU z-needle shaving + SwiGLU
    test_swiglu_zshave_case("swiglu_zshave_r8_c12288_rowscale", 8, 12288, true, args, fails);
    test_swiglu_zshave_case("swiglu_zshave_r4_c8192_defscale", 4, 8192, false, args, fails);

    // 4b. Middle-band residual steering add (in-band and out-of-band)
    test_residual_steer_case("residual_steer_inband_l16", 8, 4096, 16, 12, 24, 0.35f, args, fails);
    test_residual_steer_case("residual_steer_outband_l4", 8, 4096, 4, 12, 24, 0.35f, args, fails);

    // 5. Histogram top-k (N <= 6144) & Sampled-bound split-row radix top-k (N > 6144)
    test_hist_topk_case("hist_topk_r8_n4096_k64", 8, 4096, 64, true, args, fails);
    test_hist_topk_case("hist_topk_r4_n6144_k128", 4, 6144, 128, true, args, fails);
    test_hist_topk_case("split_radix_topk_r4_n65536_k64", 4, 65536, 64, false, args, fails);
    test_hist_topk_case("split_radix_topk_r4_n131072_k128_adv", 4, 131072, 128, true, args, fails);

    // 6. Invalid argument guards
    law33::GuardedBuf<float> d_f(16);
    law33::GuardedBuf<int32_t> d_i(16);
    d_f.poison_and_verify();
    d_i.poison_and_verify();
    const bool guards_ok =
        (es_subspace_project_f32(nullptr, d_f.ptr(), nullptr, d_f.ptr(), 1, 16, 1, 1.0f, 0, 0.0f, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_swiglu_zshave_f32(d_f.ptr(), d_f.ptr(), nullptr, d_f.ptr(), 1, 16, -1.0f, 4.0f, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_residual_steer_add_f32(nullptr, d_f.ptr(), nullptr, d_f.ptr(), 1, 16, 10, 8, 16, 0.5f, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_hist_topk_f32(d_f.ptr(), d_f.ptr(), d_i.ptr(), nullptr, 0, 1, 8192, 16, nullptr) == ES_ERR_INVALID_ARG) &&
        d_f.verify_canaries("ops_invalid_args_f") && d_i.verify_canaries("ops_invalid_args_i");
    report_case("ops_subspace_steer_topk_invalid_args", guards_ok, guards_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
