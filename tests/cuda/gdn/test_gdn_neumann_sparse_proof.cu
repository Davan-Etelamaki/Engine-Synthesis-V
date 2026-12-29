// Scope: Real-dim CUDA proofs for Block-Diagonal Neumann (I+A)^(-1) BT=64 and sparse GDN state snapshot.
// Targets: es_gdn_neumann_inv64_f32, es_gdn_sparse_state_snap_f32.
// Invariants: FP64 CPU sequential oracle parity, residual ||(I+A)T-I||, NaN poison + 256B OOB canaries, 2-stream iso.
#include "test_common.cuh"
#include "es_kernels/gdn.h"

namespace {

static double host_safe_exp_neg(double x) {
    if (!std::isfinite(x)) return 0.0;
    if (x < -80.0) x = -80.0;
    if (x > 0.0) x = 0.0;
    return std::exp(x);
}

// Independent FP64 sequential forward-substitution reference for T = (I + A)^(-1).
static void cpu_ref_inv64(
    const std::vector<float>& a_in,
    std::vector<float>& t_ref,
    int32_t num_mats,
    int32_t valid_len)
{
    constexpr int BT = 64;
    t_ref.assign(static_cast<size_t>(num_mats) * BT * BT, 0.0f);
    for (int32_t m = 0; m < num_mats; ++m) {
        const size_t base = static_cast<size_t>(m) * BT * BT;
        std::vector<double> T(BT * BT, 0.0);
        for (int i = 0; i < valid_len; ++i) {
            T[i * BT + i] = 1.0;
            for (int j = 0; j < i; ++j) {
                double acc = 0.0;
                for (int k = j; k < i; ++k) {
                    acc += static_cast<double>(a_in[base + i * BT + k]) * T[k * BT + j];
                }
                T[i * BT + j] = -acc;
            }
        }
        for (int i = 0; i < valid_len; ++i) {
            for (int j = 0; j <= i; ++j) {
                t_ref[base + i * BT + j] = static_cast<float>(T[i * BT + j]);
            }
        }
    }
}

static bool test_neumann_inv64_case(
    const char* name,
    int32_t num_mats,
    int32_t valid_len,
    bool in_place,
    const TestArgs& args,
    int& fails)
{
    constexpr int BT = 64;
    Xorshift32 rng(0x4E455501u ^ static_cast<uint32_t>(num_mats * 31 + valid_len * 13 + (in_place ? 7 : 0)));
    const size_t total = static_cast<size_t>(num_mats) * BT * BT;
    std::vector<float> h_a(total, 0.0f);

    // Well-conditioned strictly lower-triangular matrices matching normalized GDN A[i,j]
    for (int32_t m = 0; m < num_mats; ++m) {
        const size_t base = static_cast<size_t>(m) * BT * BT;
        for (int i = 0; i < BT; ++i) {
            for (int j = 0; j < BT; ++j) {
                if (i > j && i < valid_len) {
                    const float decay = std::exp(-0.08f * static_cast<float>(i - j));
                    h_a[base + i * BT + j] = rng.next_f32(-0.22f, 0.22f) * decay;
                } else {
                    // Put non-zero junk in upper triangle / out-of-valid region to prove masking
                    h_a[base + i * BT + j] = rng.next_f32(-3.0f, 3.0f);
                }
            }
        }
    }

    std::vector<float> t_ref;
    cpu_ref_inv64(h_a, t_ref, num_mats, valid_len);

    law33::GuardedBuf<float> d_a(total);
    law33::GuardedBuf<float> d_t(total);
    d_a.upload(h_a);
    d_t.poison_and_verify(1);

    float* out_ptr = in_place ? d_a.ptr() : d_t.ptr();
    ES_CHECK(es_gdn_neumann_inv64_f32(d_a.cptr(), out_ptr, num_mats, valid_len, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<float> h_got = in_place ? d_a.download() : d_t.download();
    const ErrStats err = compute_err_f32(h_got.data(), t_ref.data(), total);

    // Independent algebraic residual check: max |(I + A_strict) * T - I|
    double max_resid = 0.0;
    for (int32_t m = 0; m < std::min(num_mats, 8); ++m) {
        const size_t base = static_cast<size_t>(m) * BT * BT;
        for (int i = 0; i < valid_len; ++i) {
            for (int j = 0; j < valid_len; ++j) {
                double prod = (i >= j) ? static_cast<double>(h_got[base + i * BT + j]) : 0.0;
                for (int k = j; k < i; ++k) {
                    prod += static_cast<double>(h_a[base + i * BT + k]) *
                            static_cast<double>(h_got[base + k * BT + j]);
                }
                const double expect = (i == j) ? 1.0 : 0.0;
                const double r = std::fabs(prod - expect);
                if (r > max_resid) max_resid = r;
            }
        }
    }

    const bool c_ok = d_a.verify_canaries(name) && d_t.verify_canaries(name);
    const bool ok = c_ok && (err.max_abs <= 1e-4f) && (err.rel_l2 <= 1e-5f) && (max_resid <= 1e-4);

    if (in_place) {
        d_a.upload(h_a);
    }
    const double bytes = static_cast<double>(total) * sizeof(float) * 2.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_gdn_neumann_inv64_f32(d_a.cptr(), d_t.ptr(), num_mats, valid_len, nullptr));
    });
    law33::report_roofline(name, ok, err.max_abs, err.rel_l2, rm, "neumann_inv64", fails);
    return ok;
}

// End-to-end chunked GDN + sparse intra-chunk snapshot vs true sequential token-by-token recurrence.
static bool test_sparse_state_snap_case(
    const char* name,
    int32_t bsz,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    const std::vector<int32_t>& snap_positions,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0x5A170001u ^ static_cast<uint32_t>(seqlen * 19 + k_dim * 7 + v_dim));
    const int32_t bh_total = bsz * num_heads;
    const int32_t num_chunks = (seqlen + chunk_size - 1) / chunk_size;
    const int32_t num_marked = static_cast<int32_t>(snap_positions.size());
    const int32_t max_snaps = num_marked + 2; // Leave 2 trailing slots unused to verify untouched poison

    const size_t tok_total = static_cast<size_t>(bh_total) * seqlen;
    std::vector<float> h_s0(static_cast<size_t>(bh_total) * k_dim * v_dim);
    std::vector<float> h_k(tok_total * k_dim);
    std::vector<float> h_v(tok_total * v_dim);
    std::vector<float> h_beta(tok_total);
    std::vector<float> h_g(tok_total);
    std::vector<float> h_gcum(tok_total);

    const float k_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
    fill_rand_f32(h_s0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_k, rng, -k_scale, k_scale);
    fill_rand_f32(h_v, rng, -0.5f, 0.5f);
    for (float& x : h_beta) x = rng.next_f32(0.05f, 0.65f);
    for (float& x : h_g) x = rng.next_f32(-0.18f, -0.01f);

    // Build chunk-local cumulative log-decay g_cum
    for (int32_t bh = 0; bh < bh_total; ++bh) {
        for (int32_t t = 0; t < seqlen; ++t) {
            const size_t idx = static_cast<size_t>(bh) * seqlen + t;
            if ((t % chunk_size) == 0) {
                h_gcum[idx] = h_g[idx];
            } else {
                h_gcum[idx] = h_gcum[idx - 1] + h_g[idx];
            }
        }
    }

    std::vector<int32_t> h_out_rows(seqlen, 0);
    for (int32_t s = 0; s < num_marked; ++s) {
        h_out_rows[snap_positions[s]] = s + 1; // 1-based slot
    }

    // Step A: True sequential token-by-token FP64 CPU GDN recurrence oracle:
    //   S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T k_t)
    // Also records s_chunk_init[bh, c] and computes exact chunked V_new using Neumann GPU inverse!
    std::vector<float> h_s_chunk_init(static_cast<size_t>(bh_total) * num_chunks * k_dim * v_dim, 0.0f);
    std::vector<float> h_snap_ref(static_cast<size_t>(num_marked) * bh_total * k_dim * v_dim, 0.0f);
    std::vector<float> h_v_new(tok_total * v_dim, 0.0f);

    // Build A matrices for all (bh, chunk) and invert via es_gdn_neumann_inv64_f32
    constexpr int BT = 64;
    const int32_t total_mats = bh_total * num_chunks;
    std::vector<float> h_A_all(static_cast<size_t>(total_mats) * BT * BT, 0.0f);

    for (int32_t bh = 0; bh < bh_total; ++bh) {
        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t t0 = c * chunk_size;
            const int32_t len = std::min(chunk_size, seqlen - t0);
            const size_t m_base = static_cast<size_t>(bh * num_chunks + c) * BT * BT;
            for (int32_t i = 1; i < len; ++i) {
                const size_t ti = static_cast<size_t>(bh) * seqlen + t0 + i;
                for (int32_t j = 0; j < i; ++j) {
                    const size_t tj = static_cast<size_t>(bh) * seqlen + t0 + j;
                    double dot = 0.0;
                    for (int32_t dk = 0; dk < k_dim; ++dk) {
                        dot += static_cast<double>(h_k[ti * k_dim + dk]) *
                               static_cast<double>(h_k[tj * k_dim + dk]);
                    }
                    const double dec = host_safe_exp_neg(
                        static_cast<double>(h_gcum[ti]) - static_cast<double>(h_gcum[tj]));
                    h_A_all[m_base + i * BT + j] = static_cast<float>(static_cast<double>(h_beta[ti]) * dec * dot);
                }
            }
        }
    }

    law33::GuardedBuf<float> d_A_all(h_A_all.size());
    law33::GuardedBuf<float> d_T_all(h_A_all.size());
    d_A_all.upload(h_A_all);
    d_T_all.poison_and_verify(2);
    ES_CHECK(es_gdn_neumann_inv64_f32(d_A_all.cptr(), d_T_all.ptr(), total_mats, chunk_size, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> h_T_all = d_T_all.download();

    // Run true sequential recurrence on CPU to obtain ground-truth snapshots & s_chunk_init,
    // and compute WY V_new = U - W @ s_chunk_init using the GPU Neumann T_all!
    for (int32_t bh = 0; bh < bh_total; ++bh) {
        std::vector<double> S(static_cast<size_t>(k_dim) * v_dim);
        for (size_t i = 0; i < S.size(); ++i) {
            S[i] = static_cast<double>(h_s0[static_cast<size_t>(bh) * k_dim * v_dim + i]);
        }

        for (int32_t t = 0; t < seqlen; ++t) {
            if ((t % chunk_size) == 0) {
                const int32_t c = t / chunk_size;
                const size_t ci_off = (static_cast<size_t>(bh) * num_chunks + c) * k_dim * v_dim;
                for (size_t i = 0; i < S.size(); ++i) {
                    h_s_chunk_init[ci_off + i] = static_cast<float>(S[i]);
                }
            }

            const size_t tidx = static_cast<size_t>(bh) * seqlen + t;
            const double dec = host_safe_exp_neg(static_cast<double>(h_g[tidx]));
            const double beta = static_cast<double>(h_beta[tidx]);

            // S <- dec * S
            for (double& x : S) x *= dec;

            // pred[dv] = sum_dk k[dk] * S[dk, dv]
            std::vector<double> delta(v_dim, 0.0);
            for (int32_t dv = 0; dv < v_dim; ++dv) {
                double pred = 0.0;
                for (int32_t dk = 0; dk < k_dim; ++dk) {
                    pred += static_cast<double>(h_k[tidx * k_dim + dk]) * S[static_cast<size_t>(dk) * v_dim + dv];
                }
                delta[dv] = beta * (static_cast<double>(h_v[tidx * v_dim + dv]) - pred);
            }
            for (int32_t dk = 0; dk < k_dim; ++dk) {
                const double kv = static_cast<double>(h_k[tidx * k_dim + dk]);
                for (int32_t dv = 0; dv < v_dim; ++dv) {
                    S[static_cast<size_t>(dk) * v_dim + dv] += kv * delta[dv];
                }
            }

            if (h_out_rows[t] > 0) {
                const int32_t slot = h_out_rows[t] - 1;
                const size_t so_off = (static_cast<size_t>(slot) * bh_total + bh) * k_dim * v_dim;
                for (size_t i = 0; i < S.size(); ++i) {
                    h_snap_ref[so_off + i] = static_cast<float>(S[i]);
                }
            }
        }

        // Compute WY V_new per chunk using GPU Neumann T_all
        for (int32_t c = 0; c < num_chunks; ++c) {
            const int32_t t0 = c * chunk_size;
            const int32_t len = std::min(chunk_size, seqlen - t0);
            const size_t m_base = static_cast<size_t>(bh * num_chunks + c) * BT * BT;
            const size_t ci_off = (static_cast<size_t>(bh) * num_chunks + c) * k_dim * v_dim;

            std::vector<double> W(static_cast<size_t>(len) * k_dim, 0.0);
            std::vector<double> U(static_cast<size_t>(len) * v_dim, 0.0);
            for (int32_t i = 0; i < len; ++i) {
                for (int32_t j = 0; j <= i; ++j) {
                    const double tij = static_cast<double>(h_T_all[m_base + i * BT + j]);
                    const size_t tj = static_cast<size_t>(bh) * seqlen + t0 + j;
                    const double bj = static_cast<double>(h_beta[tj]);
                    const double egj = host_safe_exp_neg(static_cast<double>(h_gcum[tj]));
                    for (int32_t dk = 0; dk < k_dim; ++dk) {
                        W[i * k_dim + dk] += tij * (bj * egj * static_cast<double>(h_k[tj * k_dim + dk]));
                    }
                    for (int32_t dv = 0; dv < v_dim; ++dv) {
                        U[i * v_dim + dv] += tij * (bj * static_cast<double>(h_v[tj * v_dim + dv]));
                    }
                }
                const size_t ti = static_cast<size_t>(bh) * seqlen + t0 + i;
                for (int32_t dv = 0; dv < v_dim; ++dv) {
                    double ws = 0.0;
                    for (int32_t dk = 0; dk < k_dim; ++dk) {
                        ws += W[i * k_dim + dk] *
                              static_cast<double>(h_s_chunk_init[ci_off + static_cast<size_t>(dk) * v_dim + dv]);
                    }
                    h_v_new[ti * v_dim + dv] = static_cast<float>(U[i * v_dim + dv] - ws);
                }
            }
        }
    }

    // Launch GPU sparse state snapshot
    const size_t snap_slot_elems = static_cast<size_t>(bh_total) * k_dim * v_dim;
    law33::GuardedBuf<float> d_s_init(h_s_chunk_init.size());
    law33::GuardedBuf<float> d_k(h_k.size());
    law33::GuardedBuf<float> d_v_new(h_v_new.size());
    law33::GuardedBuf<float> d_gcum(h_gcum.size());
    law33::GuardedBuf<int32_t> d_out_rows(h_out_rows.size());
    law33::GuardedBuf<float> d_snap_out(static_cast<size_t>(max_snaps) * snap_slot_elems);

    d_s_init.upload(h_s_chunk_init);
    d_k.upload(h_k);
    d_v_new.upload(h_v_new);
    d_gcum.upload(h_gcum);
    d_out_rows.upload(h_out_rows);
    d_snap_out.poison_and_verify(3);

    ES_CHECK(es_gdn_sparse_state_snap_f32(
        d_s_init.cptr(), d_k.cptr(), d_v_new.cptr(), d_gcum.cptr(),
        d_out_rows.cptr(), d_snap_out.ptr(),
        bsz, num_heads, seqlen, k_dim, v_dim, chunk_size, max_snaps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<float> h_snap_got = d_snap_out.download();
    const ErrStats err = compute_err_f32(h_snap_got.data(), h_snap_ref.data(), h_snap_ref.size());

    // Verify unused trailing snapshot slots still hold exact Law 33 poison (proving unmarked rows were skipped)
    bool poison_untouched = true;
    const uint32_t expected_poison = law33::kPoisonNanF32 + 3u;
    for (size_t i = h_snap_ref.size(); i < h_snap_got.size(); ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &h_snap_got[i], 4);
        if (bits != expected_poison) {
            poison_untouched = false;
            break;
        }
    }

    const bool c_ok = d_A_all.verify_canaries(name) && d_T_all.verify_canaries(name) &&
                      d_s_init.verify_canaries(name) && d_k.verify_canaries(name) &&
                      d_v_new.verify_canaries(name) && d_gcum.verify_canaries(name) &&
                      d_out_rows.verify_canaries(name) && d_snap_out.verify_canaries(name);
    const bool ok = c_ok && poison_untouched && (err.max_abs <= 1e-4f) && (err.rel_l2 <= 1e-5f);

    const double bytes = static_cast<double>(num_marked) * snap_slot_elems * sizeof(float) * 2.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_gdn_sparse_state_snap_f32(
            d_s_init.cptr(), d_k.cptr(), d_v_new.cptr(), d_gcum.cptr(),
            d_out_rows.cptr(), d_snap_out.ptr(),
            bsz, num_heads, seqlen, k_dim, v_dim, chunk_size, max_snaps, nullptr));
    });
    law33::report_roofline(name, ok, err.max_abs, err.rel_l2, rm, "sparse_state_snap", fails);
    return ok;
}

static void test_two_stream_and_invalid_args(int& fails) {
    constexpr int BT = 64;
    const int32_t n_mats = 8;
    const size_t n = static_cast<size_t>(n_mats) * BT * BT;
    Xorshift32 rng1(0x11112222u);
    Xorshift32 rng2(0x33334444u);
    std::vector<float> a1(n, 0.0f), a2(n, 0.0f);
    for (int m = 0; m < n_mats; ++m) {
        for (int i = 1; i < BT; ++i) {
            for (int j = 0; j < i; ++j) {
                const float dec = std::exp(-0.1f * static_cast<float>(i - j));
                a1[static_cast<size_t>(m) * BT * BT + i * BT + j] = rng1.next_f32(-0.15f, 0.15f) * dec;
                a2[static_cast<size_t>(m) * BT * BT + i * BT + j] = rng2.next_f32(-0.15f, 0.15f) * dec;
            }
        }
    }
    std::vector<float> r1, r2;
    cpu_ref_inv64(a1, r1, n_mats, BT);
    cpu_ref_inv64(a2, r2, n_mats, BT);

    law33::GuardedBuf<float> da1(n), da2(n), dt1(n), dt2(n);
    da1.upload(a1);
    da2.upload(a2);
    dt1.poison_and_verify(4);
    dt2.poison_and_verify(5);

    cudaStream_t s1 = nullptr, s2 = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));
    ES_CHECK(es_gdn_neumann_inv64_f32(da1.cptr(), dt1.ptr(), n_mats, BT, reinterpret_cast<es_stream_t>(s1)));
    ES_CHECK(es_gdn_neumann_inv64_f32(da2.cptr(), dt2.ptr(), n_mats, BT, reinterpret_cast<es_stream_t>(s2)));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaStreamSynchronize(s2));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaStreamDestroy(s2));

    const auto g1 = dt1.download();
    const auto g2 = dt2.download();
    const ErrStats e1 = compute_err_f32(g1.data(), r1.data(), n);
    const ErrStats e2 = compute_err_f32(g2.data(), r2.data(), n);
    const bool iso_ok = (e1.max_abs <= 1e-4f) && (e2.max_abs <= 1e-4f) &&
                        dt1.verify_canaries("s1") && dt2.verify_canaries("s2");
    report_case("neumann_2stream_isolation", iso_ok, std::max(e1.max_abs, e2.max_abs),
                std::max(e1.rel_l2, e2.rel_l2), 0.0f, 0.0, 0.0, fails);

    // Invalid-arg fail-closed guards
    bool guard_ok = true;
    guard_ok &= (es_gdn_neumann_inv64_f32(nullptr, dt1.ptr(), 1, 64, nullptr) == ES_ERR_INVALID_ARG);
    guard_ok &= (es_gdn_neumann_inv64_f32(da1.cptr(), dt1.ptr(), 0, 64, nullptr) == ES_ERR_INVALID_ARG);
    guard_ok &= (es_gdn_neumann_inv64_f32(da1.cptr(), dt1.ptr(), 1, 0, nullptr) == ES_ERR_INVALID_ARG);
    guard_ok &= (es_gdn_neumann_inv64_f32(da1.cptr(), dt1.ptr(), 1, 65, nullptr) == ES_ERR_INVALID_ARG);
    guard_ok &= (es_gdn_sparse_state_snap_f32(
        nullptr, da1.cptr(), da1.cptr(), da1.cptr(), nullptr, dt1.ptr(),
        1, 1, 8, 16, 16, 64, 1, nullptr) == ES_ERR_INVALID_ARG);
    guard_ok &= (es_gdn_sparse_state_snap_f32(
        da1.cptr(), da1.cptr(), da1.cptr(), da1.cptr(),
        reinterpret_cast<const int32_t*>(da1.cptr()), dt1.ptr(),
        1, 1, 8, 16, 16, 65, 1, nullptr) == ES_ERR_INVALID_ARG);
    report_case("gdn_neumann_sparse_invalid_arg_guards", guard_ok, guard_ok ? 0.0f : 1.0f,
                0.0f, 0.0f, 0.0, 0.0, fails);
}

} // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int fails = 0;

    law33::run_canary_self_test(fails);

    test_neumann_inv64_case("neumann_inv64_realdim_64x64_b64", 64, 64, false, args, fails);
    test_neumann_inv64_case("neumann_inv64_partial_len37", 16, 37, false, args, fails);
    test_neumann_inv64_case("neumann_inv64_partial_len17_inplace", 16, 17, true, args, fails);
    test_neumann_inv64_case("neumann_inv64_edge_len1", 4, 1, false, args, fails);

    test_sparse_state_snap_case(
        "sparse_snap_b2_h4_s192_k64_v64",
        2, 4, 192, 64, 64, 64,
        {0, 5, 31, 63, 64, 79, 127, 130, 191},
        args, fails);

    test_sparse_state_snap_case(
        "sparse_snap_realdim_h4_s150_k128_v128",
        1, 4, 150, 128, 128, 64,
        {0, 19, 63, 64, 100, 127, 149},
        args, fails);

    test_two_stream_and_invalid_args(fails);

    std::printf("\n=== GDN NEUMANN + SPARSE SNAPSHOT PROOF: %s (fails=%d) ===\n",
                fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
