// Scope: Tensor Core ViT bidirectional SDPA proof suite (es_vision_sdpa_f16).
// Targets: Tensor Core mma.sync.m16n8k16 paths (hd=80, hd=128) and scalar fallback (hd=72).
// Invariants: FP64 spec with analytical bounds, Pixtral/Qwen3-VL seq=256/1024 dims,
//   Law 33 NaN poison + OOB canaries, causal/scale sabotage controls, HBM roofline.

#include "es_kernels/ops.h"
#include "nc_proof_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using nc_proof::Err;
using nc_proof::GuardedBuf;
using nc_proof::Rng;
using nc_proof::RooflineMetrics;
using nc_proof::compare_f16_vs_f64;
using nc_proof::f32_to_h;
using nc_proof::h_to_d;
using nc_proof::measure_roofline;
using nc_proof::print_suite_summary;
using nc_proof::print_vram_header;
using nc_proof::report;
using nc_proof::report_roofline;
using nc_proof::run_canary_self_test;

static void cpu_vision_sdpa_rows_f64(
    std::vector<double>& out_rows,
    const std::vector<half>& q,
    const std::vector<half>& k,
    const std::vector<half>& v,
    const std::vector<int>& q_rows,
    int seq_len,
    int num_heads,
    int head_dim,
    double scale,
    bool causal)
{
    const int64_t stride_s = static_cast<int64_t>(num_heads) * head_dim;
    out_rows.assign(q_rows.size() * static_cast<size_t>(stride_s), 0.0);

    auto do_row = [&](int32_t ri_i) {
        const size_t ri = static_cast<size_t>(ri_i);
        const int qi = q_rows[ri];
        const int64_t out_row_base = static_cast<int64_t>(ri) * stride_s;
        std::vector<double> scores(static_cast<size_t>(seq_len));
        for (int h = 0; h < num_heads; ++h) {
            const int64_t h_off = static_cast<int64_t>(h) * head_dim;
            const int64_t q_base = static_cast<int64_t>(qi) * stride_s + h_off;
            const int k_limit = causal ? (qi + 1) : seq_len;
            double max_s = -1e300;
            for (int ki = 0; ki < k_limit; ++ki) {
                const int64_t k_base = static_cast<int64_t>(ki) * stride_s + h_off;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += h_to_d(q[static_cast<size_t>(q_base + d)]) *
                           h_to_d(k[static_cast<size_t>(k_base + d)]);
                }
                const double s = dot * scale;
                scores[static_cast<size_t>(ki)] = s;
                if (s > max_s) max_s = s;
            }
            double l_sum = 0.0;
            for (int ki = 0; ki < k_limit; ++ki) {
                const double p = std::exp(scores[static_cast<size_t>(ki)] - max_s);
                scores[static_cast<size_t>(ki)] = p;
                l_sum += p;
            }
            const double inv_l = (l_sum > 0.0) ? (1.0 / l_sum) : 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < k_limit; ++ki) {
                    const int64_t v_base = static_cast<int64_t>(ki) * stride_s + h_off;
                    acc += scores[static_cast<size_t>(ki)] *
                           h_to_d(v[static_cast<size_t>(v_base + d)]);
                }
                out_rows[static_cast<size_t>(out_row_base + h_off + d)] = acc * inv_l;
            }
        }
    };
    if (nc_proof::g_quick_mode && q_rows.size() >= 8) {
        nc_proof::parallel_for(static_cast<int32_t>(q_rows.size()), do_row, 8);
    } else {
        for (int32_t ri = 0; ri < static_cast<int32_t>(q_rows.size()); ++ri) do_row(ri);
    }
}

static void check_invalid_and_zero_seq() {
    GuardedBuf<half> q(64), k(64), v(64), out(64);
    out.poison_and_verify(0x03u);

    const int rc_null_o = es_vision_sdpa_f16(nullptr, q.cptr(), k.cptr(), v.cptr(), 4, 2, 8, nullptr);
    const int rc_null_q = es_vision_sdpa_f16(out.ptr(), nullptr, k.cptr(), v.cptr(), 4, 2, 8, nullptr);
    const int rc_neg_s = es_vision_sdpa_f16(out.ptr(), q.cptr(), k.cptr(), v.cptr(), -1, 2, 8, nullptr);
    const int rc_zero_h = es_vision_sdpa_f16(out.ptr(), q.cptr(), k.cptr(), v.cptr(), 4, 0, 8, nullptr);
    const int rc_zero_d = es_vision_sdpa_f16(out.ptr(), q.cptr(), k.cptr(), v.cptr(), 4, 2, 0, nullptr);
    const int rc_big_d = es_vision_sdpa_f16(out.ptr(), q.cptr(), k.cptr(), v.cptr(), 4, 2, 129, nullptr);
    const int rc_zero_s = es_vision_sdpa_f16(out.ptr(), q.cptr(), k.cptr(), v.cptr(), 0, 2, 8, nullptr);
    const bool poison_intact = out.verify_poison_intact(0x03u);
    const bool can_ok = q.verify_canaries("sdpa_guard_q") &&
                        k.verify_canaries("sdpa_guard_k") &&
                        v.verify_canaries("sdpa_guard_v") &&
                        out.verify_canaries("sdpa_guard_out");

    const bool ok = (rc_null_o == 1) && (rc_null_q == 1) && (rc_neg_s == 1) &&
                    (rc_zero_h == 1) && (rc_zero_d == 1) && (rc_big_d == 1) &&
                    (rc_zero_s == 0) && poison_intact && can_ok;
    Err e;
    e.max_abs = ok ? 0.0 : 1.0;
    report("sdpa_guards_and_zero_seq_poison", ok, e, 0.0, 0.0,
           "[rc==1 on bad args, seq=0 preserves NaN poison]");
}

static void run_case(const char* label,
                     int seq_len,
                     int num_heads,
                     int head_dim,
                     uint32_t seed,
                     double max_abs_bound,
                     double rel_l2_bound,
                     bool sample_rows,
                     bool run_sabotage,
                     bool run_roofline,
                     const char* roof_cause)
{
    const size_t stride_s = static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
    const size_t total = static_cast<size_t>(seq_len) * stride_s;
    std::vector<half> h_q(total), h_k(total), h_v(total);
    Rng rng(seed);
    for (auto& x : h_q) x = f32_to_h(rng.uniform(-0.75f, 0.75f));
    for (auto& x : h_k) x = f32_to_h(rng.uniform(-0.75f, 0.75f));
    for (auto& x : h_v) x = f32_to_h(rng.uniform(-0.75f, 0.75f));

    std::vector<int> q_rows;
    if (sample_rows && seq_len > 16) {
        const int cand[] = {0, 1, 15, 31, 63, 64, 127, 255, 511, 767, seq_len - 2, seq_len - 1};
        for (int r : cand) {
            if (r >= 0 && r < seq_len &&
                std::find(q_rows.begin(), q_rows.end(), r) == q_rows.end()) {
                q_rows.push_back(r);
            }
        }
    } else {
        q_rows.resize(static_cast<size_t>(seq_len));
        for (int i = 0; i < seq_len; ++i) q_rows[static_cast<size_t>(i)] = i;
    }

    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> h_ref;
    cpu_vision_sdpa_rows_f64(h_ref, h_q, h_k, h_v, q_rows, seq_len, num_heads, head_dim, scale, false);

    GuardedBuf<half> d_q(total), d_k(total), d_v(total), d_out(total);
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_out.poison_and_verify(0x01u);

    const int rc = es_vision_sdpa_f16(
        d_out.ptr(), d_q.cptr(), d_k.cptr(), d_v.cptr(),
        seq_len, num_heads, head_dim, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<half> h_out_full = d_out.download();

    const bool can_ok = d_q.verify_canaries(label) &&
                        d_k.verify_canaries(label) &&
                        d_v.verify_canaries(label) &&
                        d_out.verify_canaries(label);

    std::vector<half> h_got(q_rows.size() * stride_s);
    for (size_t ri = 0; ri < q_rows.size(); ++ri) {
        const size_t src_off = static_cast<size_t>(q_rows[ri]) * stride_s;
        std::copy_n(h_out_full.begin() + static_cast<ptrdiff_t>(src_off),
                    stride_s,
                    h_got.begin() + static_cast<ptrdiff_t>(ri * stride_s));
    }
    const Err err = compare_f16_vs_f64(h_got, h_ref);
    const bool finite_all = std::all_of(h_out_full.begin(), h_out_full.end(),
                                        [](half h) { return std::isfinite(__half2float(h)); });
    const bool ok = (rc == 0) && can_ok && finite_all && !err.has_nan_inf &&
                    (err.max_abs <= max_abs_bound) && (err.rel_l2 <= rel_l2_bound);

    if (run_roofline) {
        const double bytes = static_cast<double>(4 * total) * sizeof(half);
        const double flops = 4.0 * static_cast<double>(num_heads) *
                             static_cast<double>(seq_len) *
                             static_cast<double>(seq_len) *
                             static_cast<double>(head_dim);
        const RooflineMetrics rm = measure_roofline(3, 15, bytes, [&]() {
            (void)es_vision_sdpa_f16(
                d_out.ptr(), d_q.cptr(), d_k.cptr(), d_v.cptr(),
                seq_len, num_heads, head_dim, nullptr);
        });
        const double tflops = (rm.ms > 0.0) ? ((flops / 1e12) / (rm.ms / 1e3)) : 0.0;
        char note[128];
        std::snprintf(note, sizeof(note), "%.2f TFLOPS, %s",
                      tflops, sample_rows ? "12-row sampled FP64 ref" : "full FP64 ref");
        report_roofline(label, ok, err, max_abs_bound, rel_l2_bound, rm, roof_cause, note);
    } else {
        report(label, ok, err, max_abs_bound, rel_l2_bound,
               sample_rows ? "[12-row sampled FP64 ref]" : nullptr);
    }

    if (run_sabotage) {
        std::vector<double> h_causal;
        cpu_vision_sdpa_rows_f64(h_causal, h_q, h_k, h_v, q_rows, seq_len, num_heads, head_dim, scale, true);
        const Err e_causal = compare_f16_vs_f64(h_got, h_causal);
        char sab_name[96];
        std::snprintf(sab_name, sizeof(sab_name), "%s_sab_causal", label);
        report(sab_name, e_causal.rel_l2 > 0.2, e_causal, 1e3, 1e3,
               "[req rel_l2 > 0.2: bidirectional != causal]");

        std::vector<double> h_bad_scale;
        cpu_vision_sdpa_rows_f64(h_bad_scale, h_q, h_k, h_v, q_rows, seq_len, num_heads, head_dim,
                                 1.0 / static_cast<double>(head_dim), false);
        const Err e_scale = compare_f16_vs_f64(h_got, h_bad_scale);
        std::snprintf(sab_name, sizeof(sab_name), "%s_sab_bad_scale", label);
        report(sab_name, e_scale.rel_l2 > 0.05, e_scale, 1e3, 1e3,
               "[req rel_l2 > 0.05: 1/sqrt(d) != 1/d]");
    }
}

int main(int argc, char** argv) {
    nc_proof::parse_quick_arg(argc, argv);
    print_vram_header("test_vision_tc_sdpa (es_vision_sdpa_f16)");
    run_canary_self_test();
    check_invalid_and_zero_seq();

    // Analytical bound (q,k,v in [-0.75, 0.75]):
    // mma.sync.m16n8k16 converts online softmax P in [0,1] to FP16 (0.5 ulp <= 4.9e-4)
    // and rounds final weighted average (|out| <= 0.75) to FP16 (0.5 ulp <= 4.9e-4).
    // Worst-case bound with multi-tile rescaling: max_abs <= 3e-3, rel_l2 <= 2e-3.
    const double max_tol = 3e-3;
    const double rel_tol = 2e-3;

    // Tensor Core hd=80 (Qwen3-VL ViT): non-tile-aligned, multi-tile, and real seq=256/1024.
    run_case("sdpa_tc_hd80_seq19_h4", 19, 4, 80, 0x1001u, max_tol, rel_tol, false, false, false, "");
    run_case("sdpa_tc_hd80_seq77_h8", 77, 8, 80, 0x1002u, max_tol, rel_tol, false, false, false, "");
    run_case("sdpa_tc_hd80_seq256_h16", 256, 16, 80, 0x1003u, max_tol, rel_tol, false, true, true,
             "compute/MMA + shmem-pack + expf online softmax");
    run_case("sdpa_tc_hd80_seq1024_h16", 1024, 16, 80, 0x1004u, max_tol, rel_tol, true, false, true,
             "compute/MMA-bound (O(S) AI), scalar expf/pack");

    // Tensor Core hd=128 (Pixtral ViT): non-tile-aligned, multi-tile, and real seq=256/1024.
    run_case("sdpa_tc_hd128_seq17_h4", 17, 4, 128, 0x2001u, max_tol, rel_tol, false, false, false, "");
    run_case("sdpa_tc_hd128_seq64_h8", 64, 8, 128, 0x2002u, max_tol, rel_tol, false, false, false, "");
    run_case("sdpa_tc_hd128_seq256_h16", 256, 16, 128, 0x2003u, max_tol, rel_tol, false, true, true,
             "compute/MMA + shmem-pack + expf online softmax");
    run_case("sdpa_tc_hd128_seq1024_h16", 1024, 16, 128, 0x2004u, max_tol, rel_tol, true, false, true,
             "compute/MMA-bound (O(S) AI), scalar expf/pack");

    // Scalar fallback hd=72 (Qwen2-VL legacy ViT): arbitrary head_dim compatibility.
    run_case("sdpa_scalar_hd72_seq45_h4", 45, 4, 72, 0x3001u, max_tol, rel_tol, false, true, true,
             "scalar warp-shfl fallback, serial K-tile loop");

    return print_suite_summary("test_vision_tc_sdpa");
}
