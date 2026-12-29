// Domain Proof Suite: NemoChonk Blackwell MXFP4 MoE — nc_moe_mxfp4.cu
//
// Mathematical spec:
//   - E2M1 nibble decode: +/- {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
//   - UE8M0 block scale (32 elements/group, OCP MX E8M0): 0x00 -> 2^-127, 0xFF -> NaN, else 2^(s - 127);
//     clamped_squared_relu guards non-positive/NaN inputs to exact 0.0
//   - W1 (decode, grouped_decode, WMMA m64): y[k, n] = clamped_squared_relu(dot(w1[e_k, n], x), clamp_scale)
//   - W2 (decode, grouped_decode, WMMA m64/N=128): out[n] = sum_{k=0}^{top_k-1} moe_weights[k] * dot(w2[e_k, n], y[k]).
//   - For rows >= 128, W1 emits expert-sorted contiguous out_act_f16 and W2 consumes it (ABI preserved for rows < 128).
//   - prewarm_scratch: reserves FP32 accum + group scratch ahead of CUDA graph capture.
//
// Analytical error-bound derivation:
//   - FP16 inputs/outputs (eps_f16 = 4.88e-4), exact E2M1 * FP16 products accumulated in FP32.
//   - W1 with clamp_scale = 7.0 has max derivative d/dz[(s*tanh(z/s))^2] <= 1.3 * s ~= 9.1;
//     bound max_abs <= 0.1, rel_l2 <= 5e-3 vs FP64 (WMMA m64 FP16 B tile: <= 0.15, 6e-3).
//   - W2 linear sum over experts with weights ~1/top_k; max_abs <= 5e-2, rel_l2 <= 3e-3.
//
// Adversarial invariants:
//   - Law 33 canary poison + 1-byte tail sabotage self-test & ref sabotage fire RED.
//   - half_warp = true path exercised by latent_dim = 768 (num_groups = 24 <= 32).
//   - UE8M0 scales 0x00 (2^-127) and 0xFF (NaN) produce exact 0.0 output after clamped_squared_relu (never NaN/Inf).
//   - NaN in latent_in produces exact 0.0 after clamped_squared_relu.
//   - prewarm_scratch invalid args (<=0) & rk64 overflow guard (> INT32_MAX) return ES_ERR_INVALID_ARG.
//
// Roofline formula (device-probed memory bandwidth roof):
//   - W1/W2 decode (rows=1, top_k=8, 3072<->1024): active expert weights + x/act/out.
//   - W1/W2 WMMA prefill (rows=512, top_k=2, 8 experts, 3072<->1024): unique expert weights + x/act/out.
//   - W1/W2 live-dim prefill (rows=1024/4096, top_k=10, 512 experts, 768<->4096): unique expert weights + x/act/out.

#include "es_kernels/nemochonk.h"
#include "nc_proof_common.cuh"
#include <cerrno>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using namespace nc_proof;

struct Mxfp4WeightSet {
    int32_t num_experts = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    int32_t num_groups = 0;
    std::vector<std::vector<uint8_t>> h_w;
    std::vector<std::vector<uint8_t>> h_sc;
    std::vector<uint8_t*> d_w;
    std::vector<uint8_t*> d_sc;
    void** d_w_ptrs = nullptr;
    void** d_sc_ptrs = nullptr;

    Mxfp4WeightSet(int32_t experts, int32_t in_d, int32_t out_d)
        : num_experts(experts), in_dim(in_d), out_dim(out_d), num_groups(in_d / 32),
          h_w(experts), h_sc(experts), d_w(experts, nullptr), d_sc(experts, nullptr) {}

    void alloc_and_upload() {
        std::vector<void*> hw_ptrs(num_experts), hsc_ptrs(num_experts);
        for (int32_t e = 0; e < num_experts; ++e) {
            const size_t wb = h_w[e].size();
            const size_t sb = h_sc[e].size();
            CUDA_CHECK(cudaMalloc(&d_w[e], wb));
            CUDA_CHECK(cudaMalloc(&d_sc[e], sb));
            CUDA_CHECK(cudaMemcpy(d_w[e], h_w[e].data(), wb, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sc[e], h_sc[e].data(), sb, cudaMemcpyHostToDevice));
            hw_ptrs[e] = d_w[e];
            hsc_ptrs[e] = d_sc[e];
        }
        CUDA_CHECK(cudaMalloc(&d_w_ptrs, num_experts * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_sc_ptrs, num_experts * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(d_w_ptrs, hw_ptrs.data(), num_experts * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc_ptrs, hsc_ptrs.data(), num_experts * sizeof(void*), cudaMemcpyHostToDevice));
    }

    ~Mxfp4WeightSet() {
        for (int32_t e = 0; e < num_experts; ++e) {
            if (d_w[e]) (void)cudaFree(d_w[e]);
            if (d_sc[e]) (void)cudaFree(d_sc[e]);
        }
        if (d_w_ptrs) (void)cudaFree(d_w_ptrs);
        if (d_sc_ptrs) (void)cudaFree(d_sc_ptrs);
    }

    double dot_row_f64_x(const double* x_f64, int32_t eid, int32_t n,
                         bool sabotage_drop_last_group = false) const {
        double acc = 0.0;
        const uint8_t* w_row = h_w[eid].data() + static_cast<size_t>(n) * (in_dim / 2);
        const uint8_t* s_row = h_sc[eid].data() + static_cast<size_t>(n) * num_groups;
        const int32_t limit = sabotage_drop_last_group ? (num_groups - 1) : num_groups;
        for (int32_t g = 0; g < limit; ++g) {
            const double sc = d_ue8m0(s_row[g]);
            double gsum = 0.0;
            const double* xg = x_f64 + g * 32;
            const uint8_t* wg = w_row + g * 16;
            for (int32_t j = 0; j < 16; ++j) {
                const uint8_t b = wg[j];
                gsum += d_e2m1(b & 0x0Fu) * xg[j * 2 + 0];
                gsum += d_e2m1((b >> 4) & 0x0Fu) * xg[j * 2 + 1];
            }
            acc += gsum * sc;
        }
        return acc;
    }

    double dot_row_f64(const half* x_row, int32_t eid, int32_t n,
                       bool sabotage_drop_last_group = false) const {
        double acc = 0.0;
        const uint8_t* w_row = h_w[eid].data() + static_cast<size_t>(n) * (in_dim / 2);
        const uint8_t* s_row = h_sc[eid].data() + static_cast<size_t>(n) * num_groups;
        const int32_t limit = sabotage_drop_last_group ? (num_groups - 1) : num_groups;
        for (int32_t g = 0; g < limit; ++g) {
            const double sc = d_ue8m0(s_row[g]);
            double gsum = 0.0;
            for (int32_t j = 0; j < 16; ++j) {
                const uint8_t b = w_row[g * 16 + j];
                gsum += d_e2m1(b & 0x0Fu) * h_to_d(x_row[g * 32 + j * 2 + 0]);
                gsum += d_e2m1((b >> 4) & 0x0Fu) * h_to_d(x_row[g * 32 + j * 2 + 1]);
            }
            acc += gsum * sc;
        }
        return acc;
    }
};

static void test_moe_mxfp4_halfwarp_and_guards() {
    Rng rng(2002);
    const int32_t num_experts = 4;
    const int32_t top_k = 2;
    const int32_t latent_dim = 768;  // num_groups = 24 <= 32 => half_warp = true
    const int32_t moe_inter = 4096;
    const int32_t num_groups = latent_dim / 32;
    const float clamp_scale = 7.0f;

    std::vector<half> h_x_single(latent_dim);
    for (auto& v : h_x_single) v = f32_to_h(rng.uniform(-0.5f, 0.5f));

    Mxfp4WeightSet w1(num_experts, latent_dim, moe_inter);
    for (int32_t e = 0; e < num_experts; ++e) {
        const size_t w_bytes = static_cast<size_t>(moe_inter) * (latent_dim / 2);
        const size_t s_bytes = static_cast<size_t>(moe_inter) * num_groups;
        w1.h_w[e].resize(w_bytes);
        w1.h_sc[e].resize(s_bytes);
        for (size_t i = 0; i < w_bytes; ++i) w1.h_w[e][i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (int32_t n = 0; n < moe_inter; ++n) {
            for (int32_t g = 0; g < num_groups; ++g) {
                uint8_t sc = static_cast<uint8_t>(122 + (rng.next_u32() % 5u));
                if (e == 2) sc = 0x00u;
                else if (e == 3) sc = 0xFFu;
                else if (g == 0 && (n % 17 == 0)) sc = 0x00u;
                else if (g == 1 && (n % 19 == 0)) sc = 0xFFu;
                w1.h_sc[e][static_cast<size_t>(n) * num_groups + g] = sc;
            }
        }
    }
    w1.alloc_and_upload();

    // (a) decode1 half_warp=true (768x4096, top_k=2)
    {
        std::vector<int32_t> h_ids = {0, 1};
        GuardedBuf<half> gx(latent_dim), gout(top_k * moe_inter);
        GuardedBuf<int32_t> gids(top_k);
        gx.upload(h_x_single);
        gids.upload(h_ids);
        gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gout.ptr(),
            1, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        std::vector<double> ref(top_k * moe_inter);
        std::vector<double> ref_sab(top_k * moe_inter);
        for (int32_t rk = 0; rk < top_k; ++rk) {
            for (int32_t n = 0; n < moe_inter; ++n) {
                ref[rk * moe_inter + n] = d_clamped_sq_relu(
                    w1.dot_row_f64(h_x_single.data(), h_ids[rk], n, false), clamp_scale);
                ref_sab[rk * moe_inter + n] = d_clamped_sq_relu(
                    w1.dot_row_f64(h_x_single.data(), h_ids[rk], n, true), clamp_scale);
            }
        }
        Err e = compare_f16_vs_f64(got, ref);
        Err esab = compare_f16_vs_f64(got, ref_sab);
        bool cok = gout.verify_canaries("moe_mxfp4_d1");

        const double min_bytes =
            static_cast<double>(top_k) * moe_inter * (latent_dim / 2.0 + num_groups) +
            latent_dim * 2.0 + static_cast<double>(top_k) * moe_inter * 2.0;
        RooflineMetrics rm = measure_roofline(5, 50, min_bytes, [&]() {
            ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
                gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gout.ptr(),
                1, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
        });
        char note[64];
        std::snprintf(note, sizeof(note), "sab_rel_l2=%.4g", esab.rel_l2);
        report_roofline("bug2_moe_mxfp4_decode1_halfwarp_768x4096",
                        cok && !e.has_nan_inf && e.max_abs <= 0.1 && e.rel_l2 <= 5e-3 && esab.rel_l2 > 0.05,
                        e, 0.1, 5e-3, rm, "3.3MB L2-hot/launch-bound", note);
    }

    // (b) ue8m0 0x00 (2^-127 underflow) and 0xFF (NaN guarded) must produce exact 0.0 output
    {
        std::vector<int32_t> h_ids = {2, 3};
        GuardedBuf<half> gx(latent_dim), gout(top_k * moe_inter);
        GuardedBuf<int32_t> gids(top_k);
        gx.upload(h_x_single);
        gids.upload(h_ids);
        gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gout.ptr(),
            1, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        std::vector<double> ref(top_k * moe_inter, 0.0);
        Err e = compare_f16_vs_f64(got, ref);
        bool cok = gout.verify_canaries("moe_mxfp4_ue8m0");
        report("bug7_moe_mxfp4_ue8m0_0x00_0xFF_zero", cok && !e.has_nan_inf && e.max_abs == 0.0,
               e, 0.0, 0.0);
    }

    // (c) grouped_decode (rows=4, half_warp=true)
    {
        const int32_t rows = 4;
        std::vector<half> hx(rows * latent_dim);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.5f, 0.5f));
        std::vector<int32_t> h_ids = {0, 1, 1, 2, 0, 3, 2, 0};
        GuardedBuf<half> gx(rows * latent_dim), gout(rows * top_k * moe_inter);
        GuardedBuf<int32_t> gids(rows * top_k);
        gx.upload(hx);
        gids.upload(h_ids);
        gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gout.ptr(),
            rows, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        std::vector<double> ref(rows * top_k * moe_inter);
        for (int32_t rk = 0; rk < rows * top_k; ++rk) {
            const int32_t r = rk / top_k;
            const int32_t eid = h_ids[rk];
            for (int32_t n = 0; n < moe_inter; ++n) {
                ref[rk * moe_inter + n] = d_clamped_sq_relu(
                    w1.dot_row_f64(hx.data() + r * latent_dim, eid, n), clamp_scale);
            }
        }
        Err e = compare_f16_vs_f64(got, ref);
        bool cok = gout.verify_canaries("moe_mxfp4_grouped");
        report("bug2_moe_mxfp4_grouped_decode_halfwarp",
               cok && !e.has_nan_inf && e.max_abs <= 0.1 && e.rel_l2 <= 5e-3, e, 0.1, 5e-3);
    }

    // (d) NaN input -> exact 0.0
    {
        std::vector<half> hx_nan(latent_dim, nan_h());
        std::vector<int32_t> h_ids = {0, 1};
        GuardedBuf<half> gx(latent_dim), gout(top_k * moe_inter);
        GuardedBuf<int32_t> gids(top_k);
        gx.upload(hx_nan);
        gids.upload(h_ids);
        gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gout.ptr(),
            1, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        std::vector<double> ref(top_k * moe_inter, 0.0);
        Err e = compare_f16_vs_f64(got, ref);
        report("bug17_moe_mxfp4_nan_relu_outputs_zero", !e.has_nan_inf && e.max_abs == 0.0,
               e, 0.0, 0.0);
    }
}

static void test_moe_mxfp4_8exp_3072_1024_3072() {
    Rng rng(2088);
    const int32_t num_experts = 8;
    const int32_t top_k = 8;
    const int32_t latent_dim = 3072;
    const int32_t moe_inter = 1024;
    const float clamp_scale = 7.0f;

    Mxfp4WeightSet w1(num_experts, latent_dim, moe_inter);
    Mxfp4WeightSet w2(num_experts, moe_inter, latent_dim);
    for (int32_t e = 0; e < num_experts; ++e) {
        w1.h_w[e].resize(static_cast<size_t>(moe_inter) * (latent_dim / 2));
        w1.h_sc[e].resize(static_cast<size_t>(moe_inter) * (latent_dim / 32));
        for (auto& b : w1.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w1.h_sc[e]) s = static_cast<uint8_t>(120 + (rng.next_u32() % 5u));

        w2.h_w[e].resize(static_cast<size_t>(latent_dim) * (moe_inter / 2));
        w2.h_sc[e].resize(static_cast<size_t>(latent_dim) * (moe_inter / 32));
        for (auto& b : w2.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w2.h_sc[e]) s = static_cast<uint8_t>(118 + (rng.next_u32() % 5u));
    }
    w1.alloc_and_upload();
    w2.alloc_and_upload();

    std::vector<half> hx(latent_dim);
    for (auto& v : hx) v = f32_to_h(rng.uniform(-0.25f, 0.25f));
    std::vector<int32_t> h_ids = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> h_wt(top_k);
    for (int32_t k = 0; k < top_k; ++k) h_wt[k] = 0.08f + 0.01f * static_cast<float>(k);

    GuardedBuf<half> gx(latent_dim), gact(top_k * moe_inter), gout(latent_dim);
    GuardedBuf<int32_t> gids(top_k);
    GuardedBuf<float> gwt(top_k);
    gx.upload(hx);
    gids.upload(h_ids);
    gwt.upload(h_wt);
    gact.poison_and_verify();
    gout.poison_and_verify();

    // W1: 3072 -> 1024 across all 8 active experts
    ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
        gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
        1, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_act = gact.download();
    bool cok_w1 = gact.verify_canaries("moe_mxfp4_8exp_w1");

    std::vector<double> ref_act(top_k * moe_inter);
    for (int32_t k = 0; k < top_k; ++k) {
        for (int32_t n = 0; n < moe_inter; ++n) {
            ref_act[static_cast<size_t>(k) * moe_inter + n] =
                d_clamped_sq_relu(w1.dot_row_f64(hx.data(), h_ids[k], n), clamp_scale);
        }
    }
    Err e_w1 = compare_f16_vs_f64(got_act, ref_act);

    const double w1_min_bytes =
        static_cast<double>(top_k) * moe_inter * (latent_dim / 2.0 + latent_dim / 32.0) +
        latent_dim * 2.0 + static_cast<double>(top_k) * moe_inter * 2.0;
    RooflineMetrics rm_w1 = measure_roofline(5, 50, w1_min_bytes, [&]() {
        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
            1, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
    });
    report_roofline("moe_mxfp4_8exp_3072x1024_w1_roofline",
                    cok_w1 && !e_w1.has_nan_inf && e_w1.max_abs <= 0.1 && e_w1.rel_l2 <= 5e-3,
                    e_w1, 0.1, 5e-3, rm_w1, "12.8MB weights L2-hot/per-expert ptr indirection");
    std::printf("BENCH nc_moe_mxfp4_w1_dec_gbs %.4f\n", rm_w1.gbs);

    // W2: 1024 -> 3072 accumulating across all 8 active experts (using got_act from W1)
    ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
        gact.cptr(), gids.cptr(), gwt.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout.ptr(),
        1, top_k, num_experts, moe_inter, latent_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_out = gout.download();
    bool cok_w2 = gout.verify_canaries("moe_mxfp4_8exp_w2");

    std::vector<double> ref_out(latent_dim, 0.0);
    for (int32_t n = 0; n < latent_dim; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < top_k; ++k) {
            acc += static_cast<double>(h_wt[k]) *
                   w2.dot_row_f64(got_act.data() + static_cast<size_t>(k) * moe_inter, h_ids[k], n);
        }
        ref_out[n] = acc;
    }
    Err e_w2 = compare_f16_vs_f64(got_out, ref_out);

    const double w2_min_bytes =
        static_cast<double>(top_k) * latent_dim * (moe_inter / 2.0 + moe_inter / 32.0) +
        static_cast<double>(top_k) * moe_inter * 2.0 + latent_dim * 2.0;
    RooflineMetrics rm_w2 = measure_roofline(5, 50, w2_min_bytes, [&]() {
        ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout.ptr(),
            1, top_k, num_experts, moe_inter, latent_dim, nullptr));
    });
    report_roofline("moe_mxfp4_8exp_1024x3072_w2_roofline",
                    cok_w2 && !e_w2.has_nan_inf && e_w2.max_abs <= 5e-2 && e_w2.rel_l2 <= 3e-3,
                    e_w2, 5e-2, 3e-3, rm_w2, "12.8MB weights L2-hot/per-expert ptr indirection");
    std::printf("BENCH nc_moe_mxfp4_w2_dec_gbs %.4f\n", rm_w2.gbs);
}

static void test_moe_mxfp4_wmma_prefill_512_and_prewarm() {
    // (a) es_nc_moe_mxfp4_prewarm_scratch: real dims + invalid args + rk64 overflow guard
    {
        es_status_t st_ok1 = es_nc_moe_mxfp4_prewarm_scratch(512, 3072, nullptr);
        es_status_t st_ok2 = es_nc_moe_mxfp4_prewarm_scratch(512, 3072, nullptr);
        es_status_t st_r0 = es_nc_moe_mxfp4_prewarm_scratch(0, 3072, nullptr);
        es_status_t st_rn = es_nc_moe_mxfp4_prewarm_scratch(-4, 3072, nullptr);
        es_status_t st_d0 = es_nc_moe_mxfp4_prewarm_scratch(512, 0, nullptr);
        es_status_t st_dn = es_nc_moe_mxfp4_prewarm_scratch(512, -16, nullptr);
        // rk64 = 0x10000000 * 16 = 0x100000000 > INT32_MAX must return ES_ERR_INVALID_ARG
        // without attempting a 26 TiB cudaMalloc!
        es_status_t st_ovf = es_nc_moe_mxfp4_prewarm_scratch(0x7fffffff, 3072, nullptr);
        bool ok = (st_ok1 == ES_OK) && (st_ok2 == ES_OK) &&
                  (st_r0 == ES_ERR_INVALID_ARG) && (st_rn == ES_ERR_INVALID_ARG) &&
                  (st_d0 == ES_ERR_INVALID_ARG) && (st_dn == ES_ERR_INVALID_ARG) &&
                  (st_ovf == ES_ERR_INVALID_ARG);
        Err e;
        e.max_abs = ok ? 0.0 : 1.0;
        char extra[128];
        std::snprintf(extra, sizeof(extra),
                      "[ok=%d/%d r0=%d d0=%d ovf=%d (exp %d)]",
                      static_cast<int>(st_ok1), static_cast<int>(st_ok2),
                      static_cast<int>(st_r0), static_cast<int>(st_d0),
                      static_cast<int>(st_ovf), static_cast<int>(ES_ERR_INVALID_ARG));
        report("nc_moe_mxfp4_prewarm_scratch_and_guards", ok, e, 0.0, 0.0, extra);
    }

    // (b) WMMA m64 prefill: rows=512, top_k=2, num_experts=8, latent_dim=3072, moe_inter=1024
    Rng rng(2512);
    const int32_t rows = 512;
    const int32_t top_k = 2;
    const int32_t num_experts = 8;
    const int32_t latent_dim = 3072;
    const int32_t moe_inter = 1024;
    const float clamp_scale = 7.0f;

    Mxfp4WeightSet w1(num_experts, latent_dim, moe_inter);
    Mxfp4WeightSet w2(num_experts, moe_inter, latent_dim);
    for (int32_t e = 0; e < num_experts; ++e) {
        w1.h_w[e].resize(static_cast<size_t>(moe_inter) * (latent_dim / 2));
        w1.h_sc[e].resize(static_cast<size_t>(moe_inter) * (latent_dim / 32));
        for (auto& b : w1.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w1.h_sc[e]) s = static_cast<uint8_t>(120 + (rng.next_u32() % 5u));

        w2.h_w[e].resize(static_cast<size_t>(latent_dim) * (moe_inter / 2));
        w2.h_sc[e].resize(static_cast<size_t>(latent_dim) * (moe_inter / 32));
        for (auto& b : w2.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w2.h_sc[e]) s = static_cast<uint8_t>(118 + (rng.next_u32() % 5u));
    }
    w1.alloc_and_upload();
    w2.alloc_and_upload();

    std::vector<half> hx(static_cast<size_t>(rows) * latent_dim);
    for (auto& v : hx) v = f32_to_h(rng.uniform(-0.25f, 0.25f));
    std::vector<int32_t> h_ids(static_cast<size_t>(rows) * top_k);
    std::vector<float> h_wt(static_cast<size_t>(rows) * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        h_ids[r * top_k + 0] = r % num_experts;
        h_ids[r * top_k + 1] = (r + 3) % num_experts;
        h_wt[r * top_k + 0] = 0.6f;
        h_wt[r * top_k + 1] = 0.4f;
    }

    GuardedBuf<half> gx(hx.size()), gact(static_cast<size_t>(rows) * top_k * moe_inter);
    GuardedBuf<half> gout(static_cast<size_t>(rows) * latent_dim);
    GuardedBuf<int32_t> gids(h_ids.size());
    GuardedBuf<float> gwt(h_wt.size());
    gx.upload(hx);
    gids.upload(h_ids);
    gwt.upload(h_wt);
    gact.poison_and_verify();
    gout.poison_and_verify();

    // W1 WMMA prefill (rows=512 >= 128 => expert-sorted contiguous out_act_f16)
    ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
        gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
        rows, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_act = gact.download();
    bool cok_w1 = gact.verify_canaries("moe_mxfp4_wmma_w1");

    // Verify all W1 sorted rows are finite, within [0, clamp_scale^2], and match per-expert FP64 total sum.
    std::vector<int32_t> exp_counts(num_experts, 0), exp_off(num_experts + 1, 0);
    for (int32_t eid : h_ids) exp_counts[eid]++;
    for (int32_t e = 0; e < num_experts; ++e) exp_off[e + 1] = exp_off[e] + exp_counts[e];
    std::vector<double> ref_w1_sum(num_experts, 0.0), got_w1_sum(num_experts, 0.0);
    std::vector<half> ref_w1_f16(static_cast<size_t>(rows) * top_k * moe_inter);
    bool w1_bounds_ok = true;
    const double max_clamp = static_cast<double>(clamp_scale) * clamp_scale + 0.05;
    if (g_quick_mode) {
        std::vector<double> row_sums(static_cast<size_t>(rows) * top_k, 0.0);
        parallel_for(rows, [&](int32_t r) {
            std::vector<double> x_f64(static_cast<size_t>(latent_dim));
            const half* xr = hx.data() + static_cast<size_t>(r) * latent_dim;
            for (int32_t d = 0; d < latent_dim; ++d) x_f64[d] = h_to_d(xr[d]);
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t rk = r * top_k + k;
                const int32_t eid = h_ids[rk];
                double rsum = 0.0;
                half* dst = ref_w1_f16.data() + static_cast<size_t>(rk) * moe_inter;
                for (int32_t n = 0; n < moe_inter; ++n) {
                    const double v = d_clamped_sq_relu(
                        w1.dot_row_f64_x(x_f64.data(), eid, n), clamp_scale);
                    dst[n] = f32_to_h(static_cast<float>(v));
                    rsum += v;
                }
                row_sums[rk] = rsum;
            }
        }, 16);
        for (int32_t rk = 0; rk < rows * top_k; ++rk) {
            ref_w1_sum[h_ids[rk]] += row_sums[rk];
        }
    } else {
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t rk = r * top_k + k;
                const int32_t eid = h_ids[rk];
                for (int32_t n = 0; n < moe_inter; ++n) {
                    const double v = d_clamped_sq_relu(
                        w1.dot_row_f64(hx.data() + static_cast<size_t>(r) * latent_dim, eid, n),
                        clamp_scale);
                    ref_w1_f16[static_cast<size_t>(rk) * moe_inter + n] = f32_to_h(static_cast<float>(v));
                    ref_w1_sum[eid] += v;
                }
            }
        }
    }
    for (int32_t e = 0; e < num_experts; ++e) {
        for (int32_t p = exp_off[e]; p < exp_off[e + 1]; ++p) {
            for (int32_t n = 0; n < moe_inter; ++n) {
                const double gv = h_to_d(got_act[static_cast<size_t>(p) * moe_inter + n]);
                if (!std::isfinite(gv) || gv < 0.0 || gv > max_clamp) w1_bounds_ok = false;
                got_w1_sum[e] += gv;
            }
        }
    }
    Err e_w1;
    for (int32_t e = 0; e < num_experts; ++e) {
        const double diff = std::fabs(got_w1_sum[e] - ref_w1_sum[e]);
        const double rel = diff / std::max(1.0, std::fabs(ref_w1_sum[e]));
        if (rel > e_w1.rel_l2) e_w1.rel_l2 = rel;
        if (diff / std::max(1, exp_counts[e] * moe_inter) > e_w1.max_abs) {
            e_w1.max_abs = diff / std::max(1, exp_counts[e] * moe_inter);
        }
    }

    const double w1_bytes = static_cast<double>(num_experts) * moe_inter * (latent_dim / 2.0 + latent_dim / 32.0) +
                            static_cast<double>(hx.size() + got_act.size()) * 2.0;
    RooflineMetrics rm_w1 = measure_roofline(5, 30, w1_bytes, [&]() {
        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
            rows, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
    });
    report_roofline("moe_mxfp4_wmma_prefill_512_w1_roofline",
                    cok_w1 && w1_bounds_ok && e_w1.max_abs <= 1e-3 && e_w1.rel_l2 <= 5e-3,
                    e_w1, 1e-3, 5e-3, rm_w1,
                    "sorted contiguous out_act_f16 + L2::evict_first weights",
                    "r=512,k=2,E=8,3072->1024");

    // W2 WMMA prefill (consumes W1's expert-sorted contiguous out_act_f16; checked directly vs FP64 ref_w1_f16)
    ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
        gact.cptr(), gids.cptr(), gwt.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout.ptr(),
        rows, top_k, num_experts, moe_inter, latent_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_out = gout.download();
    bool cok_w2 = gout.verify_canaries("moe_mxfp4_wmma_w2");

    const int32_t check_rows[] = {0, 1, 15, 16, 63, 64, 127, 128, 255, 256, 383, 511};
    constexpr size_t kNumCheck = sizeof(check_rows) / sizeof(check_rows[0]);
    std::vector<half> got_w2_sub;
    std::vector<double> ref_w2_sub;
    got_w2_sub.reserve(kNumCheck * latent_dim);
    ref_w2_sub.reserve(kNumCheck * latent_dim);
    for (int32_t r : check_rows) {
        for (int32_t n = 0; n < latent_dim; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t rk = r * top_k + k;
                acc += static_cast<double>(h_wt[rk]) *
                       w2.dot_row_f64(ref_w1_f16.data() + static_cast<size_t>(rk) * moe_inter, h_ids[rk], n);
            }
            got_w2_sub.push_back(got_out[static_cast<size_t>(r) * latent_dim + n]);
            ref_w2_sub.push_back(acc);
        }
    }
    Err e_w2 = compare_f16_vs_f64(got_w2_sub, ref_w2_sub);

    const double w2_bytes = static_cast<double>(num_experts) * latent_dim * (moe_inter / 2.0 + moe_inter / 32.0) +
                            static_cast<double>(got_act.size() + got_out.size()) * 2.0;
    RooflineMetrics rm_w2 = measure_roofline(5, 30, w2_bytes, [&]() {
        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
            rows, top_k, num_experts, latent_dim, moe_inter, clamp_scale, nullptr));
        ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout.ptr(),
            rows, top_k, num_experts, moe_inter, latent_dim, nullptr));
    });
    // Report W2 marginal cost from paired W1->W2 minus standalone W1 (both exercise sorted_act=true).
    rm_w2.ms = std::max(0.0, rm_w2.ms - rm_w1.ms);
    rm_w2.gbs = (rm_w2.ms > 0.0) ? (w2_bytes / (rm_w2.ms * 1e6)) : 0.0;
    rm_w2.pct_roof = (rm_w2.gbs / 1800.0) * 100.0;
    report_roofline("moe_mxfp4_wmma_prefill_512_w2_roofline",
                    cok_w2 && !e_w2.has_nan_inf && e_w2.max_abs <= 5e-2 && e_w2.rel_l2 <= 5e-3,
                    e_w2, 5e-2, 5e-3, rm_w2,
                    "sorted N=128 + red.add.v2.f32 (paired W1->W2 delta)",
                    "r=512,k=2,E=8,1024->3072");
}

static void test_moe_mxfp4_4k_prefill_preserves_decode_graph() {
    Rng rng(2099);
    constexpr int32_t kNumExperts = 16;
    constexpr int32_t kLatentDim = 768;
    constexpr int32_t kMoeInter = 256;
    constexpr int32_t kTopK = 10;
    constexpr int32_t kDecRows = 4;
    constexpr int32_t kPrefillRows = 4104;
    constexpr float kClampScale = 7.0f;

    Mxfp4WeightSet w1(kNumExperts, kLatentDim, kMoeInter);
    Mxfp4WeightSet w2(kNumExperts, kMoeInter, kLatentDim);
    for (int32_t e = 0; e < kNumExperts; ++e) {
        w1.h_w[e].resize(static_cast<size_t>(kMoeInter) * (kLatentDim / 2));
        w1.h_sc[e].resize(static_cast<size_t>(kMoeInter) * (kLatentDim / 32));
        for (auto& b : w1.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w1.h_sc[e]) s = static_cast<uint8_t>(120 + (rng.next_u32() % 5u));

        w2.h_w[e].resize(static_cast<size_t>(kLatentDim) * (kMoeInter / 2));
        w2.h_sc[e].resize(static_cast<size_t>(kLatentDim) * (kMoeInter / 32));
        for (auto& b : w2.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w2.h_sc[e]) s = static_cast<uint8_t>(120 + (rng.next_u32() % 5u));
    }
    w1.alloc_and_upload();
    w2.alloc_and_upload();

    std::vector<half> hx_pre(static_cast<size_t>(kPrefillRows) * kLatentDim);
    for (size_t i = 0; i < hx_pre.size(); ++i) {
        hx_pre[i] = f32_to_h(static_cast<float>(static_cast<int32_t>(i % 15) - 7) * 0.04f);
    }
    std::vector<int32_t> h_ids_pre(static_cast<size_t>(kPrefillRows) * kTopK);
    std::vector<float> h_wt_pre(static_cast<size_t>(kPrefillRows) * kTopK);
    for (int32_t r = 0; r < kPrefillRows; ++r) {
        for (int32_t k = 0; k < kTopK; ++k) {
            h_ids_pre[static_cast<size_t>(r) * kTopK + k] = (r + k) % kNumExperts;
            h_wt_pre[static_cast<size_t>(r) * kTopK + k] = 1.0f / static_cast<float>(kTopK);
        }
    }

    GuardedBuf<half> gx_dec(static_cast<size_t>(kDecRows) * kLatentDim);
    GuardedBuf<int32_t> gids_dec(static_cast<size_t>(kDecRows) * kTopK);
    GuardedBuf<float> gwt_dec(static_cast<size_t>(kDecRows) * kTopK);
    GuardedBuf<half> gact_ref(static_cast<size_t>(kDecRows) * kTopK * kMoeInter);
    GuardedBuf<half> gout_ref(static_cast<size_t>(kDecRows) * kLatentDim);
    GuardedBuf<half> gact_cap(static_cast<size_t>(kDecRows) * kTopK * kMoeInter);
    GuardedBuf<half> gout_cap(static_cast<size_t>(kDecRows) * kLatentDim);

    gx_dec.upload(std::vector<half>(hx_pre.begin(), hx_pre.begin() + static_cast<ptrdiff_t>(kDecRows) * kLatentDim));
    gids_dec.upload(std::vector<int32_t>(h_ids_pre.begin(), h_ids_pre.begin() + static_cast<ptrdiff_t>(kDecRows) * kTopK));
    gwt_dec.upload(std::vector<float>(h_wt_pre.begin(), h_wt_pre.begin() + static_cast<ptrdiff_t>(kDecRows) * kTopK));

    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

    int32_t bad_rc = 0;
    if (es_nc_moe_mxfp4_prewarm_scratch(kDecRows, kLatentDim, reinterpret_cast<es_stream_t>(cap_stream)) != ES_OK) ++bad_rc;
    gact_ref.poison_and_verify();
    gout_ref.poison_and_verify();
    if (es_nc_moe_mxfp4_w1_act_f16(
            gx_dec.cptr(), gids_dec.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact_ref.ptr(),
            kDecRows, kTopK, kNumExperts, kLatentDim, kMoeInter, kClampScale, reinterpret_cast<es_stream_t>(cap_stream)) != ES_OK) {
        ++bad_rc;
    }
    if (es_nc_moe_mxfp4_w2_accum_f16(
            gact_ref.cptr(), gids_dec.cptr(), gwt_dec.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout_ref.ptr(),
            kDecRows, kTopK, kNumExperts, kMoeInter, kLatentDim, reinterpret_cast<es_stream_t>(cap_stream)) != ES_OK) {
        ++bad_rc;
    }
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    auto h_act_ref = gact_ref.download();
    auto h_out_ref = gout_ref.download();
    bool ok = gact_ref.verify_canaries("moe_4k_graph_ref_w1") &&
              gout_ref.verify_canaries("moe_4k_graph_ref_w2");

    // Capture bsz=4 decode graph (W1 + W2).
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    gact_cap.poison_and_verify();
    gout_cap.poison_and_verify();
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    if (es_nc_moe_mxfp4_w1_act_f16(
            gx_dec.cptr(), gids_dec.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact_cap.ptr(),
            kDecRows, kTopK, kNumExperts, kLatentDim, kMoeInter, kClampScale, reinterpret_cast<es_stream_t>(cap_stream)) != ES_OK) {
        ++bad_rc;
    }
    if (es_nc_moe_mxfp4_w2_accum_f16(
            gact_cap.cptr(), gids_dec.cptr(), gwt_dec.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout_cap.ptr(),
            kDecRows, kTopK, kNumExperts, kMoeInter, kLatentDim, reinterpret_cast<es_stream_t>(cap_stream)) != ES_OK) {
        ++bad_rc;
    }
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Run eager rows=4104, latent=768, top_k=10 prefill (exercises eager pool growth past 32768 rk & 131072 floats).
    GuardedBuf<half> gx_pre(hx_pre.size());
    GuardedBuf<int32_t> gids_pre(h_ids_pre.size());
    GuardedBuf<float> gwt_pre(h_wt_pre.size());
    GuardedBuf<half> gact_pre(static_cast<size_t>(kPrefillRows) * kTopK * kMoeInter);
    GuardedBuf<half> gout_pre(static_cast<size_t>(kPrefillRows) * kLatentDim);
    gx_pre.upload(hx_pre);
    gids_pre.upload(h_ids_pre);
    gwt_pre.upload(h_wt_pre);
    gact_pre.poison_and_verify();
    gout_pre.poison_and_verify();
    if (es_nc_moe_mxfp4_w1_act_f16(
            gx_pre.cptr(), gids_pre.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact_pre.ptr(),
            kPrefillRows, kTopK, kNumExperts, kLatentDim, kMoeInter, kClampScale, nullptr) != ES_OK) {
        ++bad_rc;
    }
    if (es_nc_moe_mxfp4_w2_accum_f16(
            gact_pre.cptr(), gids_pre.cptr(), gwt_pre.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout_pre.ptr(),
            kPrefillRows, kTopK, kNumExperts, kMoeInter, kLatentDim, nullptr) != ES_OK) {
        ++bad_rc;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    ok = ok && gact_pre.verify_canaries("moe_4k_prefill_w1") &&
               gout_pre.verify_canaries("moe_4k_prefill_w2");

    // Also grow the decode pool itself via prewarm_scratch(4104, 768) to prove pinned retire-not-free.
    if (es_nc_moe_mxfp4_prewarm_scratch(kPrefillRows, kLatentDim, nullptr) != ES_OK) ++bad_rc;
    CUDA_CHECK(cudaDeviceSynchronize());

    // Replay captured bsz=4 decode graph and verify bit-exact parity + intact canaries.
    gact_cap.poison_and_verify();
    gout_cap.poison_and_verify();
    CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    if (cudaGetLastError() != cudaSuccess) ++bad_rc;
    auto h_act_got = gact_cap.download();
    auto h_out_got = gout_cap.download();
    ok = ok && gact_cap.verify_canaries("moe_4k_graph_replay_w1") &&
               gout_cap.verify_canaries("moe_4k_graph_replay_w2");

    Err e_w1 = compare_f16_bits(h_act_got, h_act_ref);
    Err e_w2 = compare_f16_bits(h_out_got, h_out_ref);
    Err e;
    e.max_abs = std::max(e_w1.max_abs, e_w2.max_abs);
    e.rel_l2 = std::max(e_w1.rel_l2, e_w2.rel_l2);
    e.has_nan_inf = e_w1.has_nan_inf || e_w2.has_nan_inf;

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));

    char extra[128];
    std::snprintf(extra, sizeof(extra), "[bad_rc=%d w1_max=%.6g w2_max=%.6g rows=%d k=%d]",
                  bad_rc, e_w1.max_abs, e_w2.max_abs, kPrefillRows, kTopK);
    // Both W1 and W2 (P0-6 deterministic partials) are 100% bit-exact across replay.
    report("moe_mxfp4_4k_prefill_preserves_decode_graph",
           ok && bad_rc == 0 && !e.has_nan_inf && e_w1.max_abs == 0.0 && e_w2.max_abs == 0.0,
           e, 0.0, 0.0, extra);
}

static void test_moe_mxfp4_m64_m128_and_partial_tiles() {
    Rng rng(3064);
    constexpr float kClamp = 7.0f;

    auto run_case = [&](const char* label, int32_t rows, int32_t top_k, int32_t num_experts,
                        int32_t latent_dim, int32_t moe_inter, bool partial_pattern) {
        Mxfp4WeightSet w1(num_experts, latent_dim, moe_inter);
        Mxfp4WeightSet w2(num_experts, moe_inter, latent_dim);
        for (int32_t e = 0; e < num_experts; ++e) {
            w1.h_w[e].resize(static_cast<size_t>(moe_inter) * (latent_dim / 2));
            w1.h_sc[e].resize(static_cast<size_t>(moe_inter) * (latent_dim / 32));
            for (auto& b : w1.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            for (auto& s : w1.h_sc[e]) s = static_cast<uint8_t>(120 + (rng.next_u32() % 5u));
            if (e == num_experts - 1) {
                std::fill(w1.h_sc[e].begin(), w1.h_sc[e].end(), 0x00u);  // zero-scale guard
            }

            w2.h_w[e].resize(static_cast<size_t>(latent_dim) * (moe_inter / 2));
            w2.h_sc[e].resize(static_cast<size_t>(latent_dim) * (moe_inter / 32));
            for (auto& b : w2.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            for (auto& s : w2.h_sc[e]) s = static_cast<uint8_t>(118 + (rng.next_u32() % 5u));
        }
        w1.alloc_and_upload();
        w2.alloc_and_upload();

        const size_t total_rk = static_cast<size_t>(rows) * top_k;
        std::vector<half> hx(static_cast<size_t>(rows) * latent_dim);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.35f, 0.35f));

        std::vector<int32_t> h_ids(total_rk, 0);
        std::vector<float> h_wt(total_rk, 0.0f);
        if (partial_pattern) {
            // Craft distinct per-expert counts hitting partial last-tile boundaries:
            // {1, 16, 17, 32, 33, 48, 49, 63, 64, ...} while keeping each row's top_k experts distinct.
            const int32_t targets[] = {1, 16, 17, 32, 33, 48, 49, 63, 64};
            std::vector<int32_t> cur(num_experts, 0);
            for (int32_t r = 0; r < rows; ++r) {
                for (int32_t k = 0; k < top_k; ++k) {
                    int32_t eid = (r + k) % num_experts;
                    if (k == 0) {
                        for (int32_t c = 0; c < num_experts; ++c) {
                            const int32_t tgt = targets[c % 9];
                            if (cur[c] < tgt) { eid = c; break; }
                        }
                    }
                    h_ids[static_cast<size_t>(r) * top_k + k] = eid;
                    h_wt[static_cast<size_t>(r) * top_k + k] = (k == 0) ? 0.35f : (0.65f / (top_k - 1));
                    cur[eid]++;
                }
            }
        } else {
            for (int32_t r = 0; r < rows; ++r) {
                for (int32_t k = 0; k < top_k; ++k) {
                    h_ids[static_cast<size_t>(r) * top_k + k] = (r * 3 + k) % num_experts;
                    h_wt[static_cast<size_t>(r) * top_k + k] = 0.05f + 0.1f * static_cast<float>(k + 1) / top_k;
                }
            }
        }

        GuardedBuf<half> gx(hx.size()), gact(total_rk * moe_inter), gout(static_cast<size_t>(rows) * latent_dim);
        GuardedBuf<int32_t> gids(total_rk);
        GuardedBuf<float> gwt(total_rk);
        gx.upload(hx);
        gids.upload(h_ids);
        gwt.upload(h_wt);
        gact.poison_and_verify();
        gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
            rows, top_k, num_experts, latent_dim, moe_inter, kClamp, nullptr));
        ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout.ptr(),
            rows, top_k, num_experts, moe_inter, latent_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        bool cok = gact.verify_canaries(label) && gout.verify_canaries(label);
        auto got_out = gout.download();

        // Check representative rows against exact FP64 reference + sabotage check.
        const int32_t sample_rows[] = {0, 1, rows / 4, rows / 2, (3 * rows) / 4, rows - 1};
        std::vector<half> got_sub, act_row(moe_inter);
        std::vector<double> ref_sub, sab_sub;
        for (int32_t r : sample_rows) {
            std::vector<double> acc(latent_dim, 0.0), sab(latent_dim, 0.0);
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t rk = r * top_k + k;
                const int32_t eid = h_ids[rk];
                for (int32_t n = 0; n < moe_inter; ++n) {
                    const double y = d_clamped_sq_relu(
                        w1.dot_row_f64(hx.data() + static_cast<size_t>(r) * latent_dim, eid, n, false),
                        kClamp);
                    act_row[n] = f32_to_h(static_cast<float>(y));
                }
                for (int32_t n = 0; n < latent_dim; ++n) {
                    acc[n] += static_cast<double>(h_wt[rk]) *
                              w2.dot_row_f64(act_row.data(), eid, n, false);
                    sab[n] += static_cast<double>(h_wt[rk]) *
                              w2.dot_row_f64(act_row.data(), eid, n, true);
                }
            }
            for (int32_t n = 0; n < latent_dim; ++n) {
                got_sub.push_back(got_out[static_cast<size_t>(r) * latent_dim + n]);
                ref_sub.push_back(acc[n]);
                sab_sub.push_back(sab[n]);
            }
        }
        Err e = compare_f16_vs_f64(got_sub, ref_sub);
        Err esab = compare_f16_vs_f64(got_sub, sab_sub);
        char extra[128];
        std::snprintf(extra, sizeof(extra), "[r=%d k=%d E=%d %dx%d sab=%.4g]",
                      rows, top_k, num_experts, latent_dim, moe_inter, esab.rel_l2);
        report(label,
               cok && !e.has_nan_inf && e.max_abs <= 5e-2 && e.rel_l2 <= 5e-3 && esab.rel_l2 > 0.02,
               e, 5e-2, 5e-3, extra);
    };

    static int fp4tc_cc_major = -1;
    if (fp4tc_cc_major < 0) {
        int dev = 0, major = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        fp4tc_cc_major = major;
    }
    const char* fp4tc_env = std::getenv("ES_NC_MOE_FP4TC");
    const bool is_fp4tc = !(fp4tc_env != nullptr && fp4tc_env[0] == '0' && fp4tc_env[1] == '\0') &&
                          fp4tc_cc_major >= 12;
    // M=64 regime (rows=64, k=8, E=8 -> total_rk=512 >= 384 and < 768) + partial tiles & tail dims
    run_case(is_fp4tc ? "moe_mxfp4_m64_fp4tc_partial_tiles" : "moe_mxfp4_m64_wmma_partial_tiles",
             64, 8, 8, 256, 384, true);
    // M=128 regime (rows=192, k=4, E=8 -> total_rk=768 >= 768, sorted_act=true)
    run_case(is_fp4tc ? "moe_mxfp4_m128_fp4tc_sorted_act" : "moe_mxfp4_m128_wmma_sorted_act",
             192, 4, 8, 256, 256, false);
    // M=128 with latent_dim=256 (exercises N_TILE=128 on fp4tc or N_TILE=64 on wmma) and tail inter
    run_case(is_fp4tc ? "moe_mxfp4_m128_fp4tc_n128_tail_inter" : "moe_mxfp4_m128_wmma_n64_tail_inter",
             256, 4, 8, 256, 192, false);
}

static void test_moe_mxfp4_deterministic_w2_bitwise() {
    Rng rng(4006);
    constexpr int32_t kNumExperts = 8;
    constexpr int32_t kLatent = 256;
    constexpr int32_t kInter = 256;
    constexpr float kClamp = 7.0f;

    Mxfp4WeightSet w1(kNumExperts, kLatent, kInter);
    Mxfp4WeightSet w2(kNumExperts, kInter, kLatent);
    for (int32_t e = 0; e < kNumExperts; ++e) {
        w1.h_w[e].resize(static_cast<size_t>(kInter) * (kLatent / 2));
        w1.h_sc[e].resize(static_cast<size_t>(kInter) * (kLatent / 32));
        for (auto& b : w1.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w1.h_sc[e]) s = static_cast<uint8_t>(120 + (rng.next_u32() % 5u));

        w2.h_w[e].resize(static_cast<size_t>(kLatent) * (kInter / 2));
        w2.h_sc[e].resize(static_cast<size_t>(kLatent) * (kInter / 32));
        for (auto& b : w2.h_w[e]) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : w2.h_sc[e]) s = static_cast<uint8_t>(118 + (rng.next_u32() % 5u));
    }
    w1.alloc_and_upload();
    w2.alloc_and_upload();

    struct DetCfg {
        const char* name;
        int32_t rows;
        int32_t top_k;
    };
    const DetCfg cfgs[] = {
        {"moe_mxfp4_det_w2_grouped_dec", 4, 8},
        {"moe_mxfp4_det_w2_m32", 32, 4},
        {"moe_mxfp4_det_w2_m64", 64, 8},
        {"moe_mxfp4_det_w2_m128", 192, 4},
    };
    for (const auto& cfg : cfgs) {
        const size_t total_rk = static_cast<size_t>(cfg.rows) * cfg.top_k;
        std::vector<half> hx(static_cast<size_t>(cfg.rows) * kLatent);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.4f, 0.4f));
        std::vector<int32_t> h_ids(total_rk);
        std::vector<float> h_wt(total_rk);
        for (size_t i = 0; i < total_rk; ++i) {
            // Include invalid expert id (-1) and exact 0.0 weight to prove zero uninit reads.
            if (i == 0) { h_ids[i] = -1; h_wt[i] = 0.5f; }
            else if (i == 1) { h_ids[i] = 0; h_wt[i] = 0.0f; }
            else {
                h_ids[i] = static_cast<int32_t>(rng.next_u32() % kNumExperts);
                h_wt[i] = 0.05f + 0.15f * static_cast<float>((i % 5) + 1) / 5.0f;
            }
        }

        GuardedBuf<half> gx(hx.size()), gact(total_rk * kInter);
        GuardedBuf<half> gout1(static_cast<size_t>(cfg.rows) * kLatent);
        GuardedBuf<half> gout2(static_cast<size_t>(cfg.rows) * kLatent);
        GuardedBuf<int32_t> gids(total_rk);
        GuardedBuf<float> gwt(total_rk);
        gx.upload(hx);
        gids.upload(h_ids);
        gwt.upload(h_wt);

        gact.poison_and_verify();
        gout1.poison_and_verify();
        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
            cfg.rows, cfg.top_k, kNumExperts, kLatent, kInter, kClamp, nullptr));
        ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout1.ptr(),
            cfg.rows, cfg.top_k, kNumExperts, kInter, kLatent, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        gact.poison_and_verify();
        gout2.poison_and_verify();
        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), w1.d_w_ptrs, w1.d_sc_ptrs, gact.ptr(),
            cfg.rows, cfg.top_k, kNumExperts, kLatent, kInter, kClamp, nullptr));
        ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), w2.d_w_ptrs, w2.d_sc_ptrs, gout2.ptr(),
            cfg.rows, cfg.top_k, kNumExperts, kInter, kLatent, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        bool cok = gact.verify_canaries(cfg.name) && gout1.verify_canaries(cfg.name) && gout2.verify_canaries(cfg.name);
        auto r1 = gout1.download();
        auto r2 = gout2.download();
        Err e = compare_f16_bits(r1, r2);
        // Sabotage check: flipping 1 LSB must fire RED.
        auto r2_sab = r2;
        __half_raw hraw = r2_sab[0];
        hraw.x ^= 1u;
        r2_sab[0] = hraw;
        Err esab = compare_f16_bits(r1, r2_sab);
        char extra[96];
        std::snprintf(extra, sizeof(extra), "[r=%d k=%d sab_max=%.6g]", cfg.rows, cfg.top_k, esab.max_abs);
        report(cfg.name,
               cok && !e.has_nan_inf && e.max_abs == 0.0 && esab.max_abs > 0.0,
               e, 0.0, 0.0, extra);
    }
}

static void test_moe_mxfp4_live_dim_prefill_roofline() {
    Rng rng(7077);
    constexpr int32_t kNumExperts = 512;
    constexpr int32_t kTopK = 10;
    constexpr int32_t kLatent = 768;
    constexpr int32_t kInter = 4096;
    constexpr float kClamp = 7.0f;

    const size_t w1_w_each = static_cast<size_t>(kInter) * (kLatent / 2);
    const size_t w1_s_each = static_cast<size_t>(kInter) * (kLatent / 32);
    const size_t w2_w_each = static_cast<size_t>(kLatent) * (kInter / 2);
    const size_t w2_s_each = static_cast<size_t>(kLatent) * (kInter / 32);

    const int32_t h_experts = g_quick_mode ? 16 : kNumExperts;
    std::vector<uint8_t> h_w1_w(static_cast<size_t>(h_experts) * w1_w_each);
    std::vector<uint8_t> h_w1_s(static_cast<size_t>(h_experts) * w1_s_each);
    std::vector<uint8_t> h_w2_w(static_cast<size_t>(h_experts) * w2_w_each);
    std::vector<uint8_t> h_w2_s(static_cast<size_t>(h_experts) * w2_s_each);
    if (g_quick_mode) {
        parallel_for(h_experts, [&](int32_t e) {
            Rng erng(7077u ^ (static_cast<uint32_t>(e + 1) * 0x9E3779B9u));
            uint32_t* w1p = reinterpret_cast<uint32_t*>(h_w1_w.data() + static_cast<size_t>(e) * w1_w_each);
            for (size_t i = 0; i < w1_w_each / 4; ++i) w1p[i] = erng.next_u32();
            uint8_t* s1p = h_w1_s.data() + static_cast<size_t>(e) * w1_s_each;
            for (size_t i = 0; i < w1_s_each; ++i) s1p[i] = static_cast<uint8_t>(120 + (erng.next_u32() % 5u));
            uint32_t* w2p = reinterpret_cast<uint32_t*>(h_w2_w.data() + static_cast<size_t>(e) * w2_w_each);
            for (size_t i = 0; i < w2_w_each / 4; ++i) w2p[i] = erng.next_u32();
            uint8_t* s2p = h_w2_s.data() + static_cast<size_t>(e) * w2_s_each;
            for (size_t i = 0; i < w2_s_each; ++i) s2p[i] = static_cast<uint8_t>(118 + (erng.next_u32() % 5u));
        }, 8);
    } else {
        for (auto& b : h_w1_w) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : h_w1_s) s = static_cast<uint8_t>(120 + (rng.next_u32() % 5u));
        for (auto& b : h_w2_w) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : h_w2_s) s = static_cast<uint8_t>(118 + (rng.next_u32() % 5u));
    }

    uint8_t *d_w1_w = nullptr, *d_w1_s = nullptr, *d_w2_w = nullptr, *d_w2_s = nullptr;
    const size_t full_w1_w = static_cast<size_t>(kNumExperts) * w1_w_each;
    const size_t full_w1_s = static_cast<size_t>(kNumExperts) * w1_s_each;
    const size_t full_w2_w = static_cast<size_t>(kNumExperts) * w2_w_each;
    const size_t full_w2_s = static_cast<size_t>(kNumExperts) * w2_s_each;
    CUDA_CHECK(cudaMalloc(&d_w1_w, full_w1_w));
    CUDA_CHECK(cudaMalloc(&d_w1_s, full_w1_s));
    CUDA_CHECK(cudaMalloc(&d_w2_w, full_w2_w));
    CUDA_CHECK(cudaMalloc(&d_w2_s, full_w2_s));
    CUDA_CHECK(cudaMemcpy(d_w1_w, h_w1_w.data(), h_w1_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1_s, h_w1_s.data(), h_w1_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_w, h_w2_w.data(), h_w2_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s, h_w2_s.data(), h_w2_s.size(), cudaMemcpyHostToDevice));
    if (h_experts < kNumExperts) {
        for (int32_t off = h_experts; off < kNumExperts; off += h_experts) {
            const int32_t cnt = std::min(h_experts, kNumExperts - off);
            CUDA_CHECK(cudaMemcpyAsync(d_w1_w + static_cast<size_t>(off) * w1_w_each, d_w1_w, static_cast<size_t>(cnt) * w1_w_each, cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(d_w1_s + static_cast<size_t>(off) * w1_s_each, d_w1_s, static_cast<size_t>(cnt) * w1_s_each, cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(d_w2_w + static_cast<size_t>(off) * w2_w_each, d_w2_w, static_cast<size_t>(cnt) * w2_w_each, cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(d_w2_s + static_cast<size_t>(off) * w2_s_each, d_w2_s, static_cast<size_t>(cnt) * w2_s_each, cudaMemcpyDeviceToDevice, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    std::vector<void*> hw1(kNumExperts), hs1(kNumExperts), hw2(kNumExperts), hs2(kNumExperts);
    for (int32_t e = 0; e < kNumExperts; ++e) {
        hw1[e] = d_w1_w + static_cast<size_t>(e) * w1_w_each;
        hs1[e] = d_w1_s + static_cast<size_t>(e) * w1_s_each;
        hw2[e] = d_w2_w + static_cast<size_t>(e) * w2_w_each;
        hs2[e] = d_w2_s + static_cast<size_t>(e) * w2_s_each;
    }
    void **pw1 = nullptr, **ps1 = nullptr, **pw2 = nullptr, **ps2 = nullptr;
    CUDA_CHECK(cudaMalloc(&pw1, kNumExperts * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&ps1, kNumExperts * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&pw2, kNumExperts * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&ps2, kNumExperts * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(pw1, hw1.data(), kNumExperts * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ps1, hs1.data(), kNumExperts * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pw2, hw2.data(), kNumExperts * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ps2, hs2.data(), kNumExperts * sizeof(void*), cudaMemcpyHostToDevice));

    auto dot_row = [](const uint8_t* w, const uint8_t* sc, const half* x, int32_t in_d, int32_t n) {
        const int32_t ng = in_d / 32;
        const uint8_t* wr = w + static_cast<size_t>(n) * (in_d / 2);
        const uint8_t* sr = sc + static_cast<size_t>(n) * ng;
        double acc = 0.0;
        for (int32_t g = 0; g < ng; ++g) {
            double gs = 0.0;
            for (int32_t j = 0; j < 16; ++j) {
                const uint8_t b = wr[g * 16 + j];
                gs += d_e2m1(b & 0x0Fu) * h_to_d(x[g * 32 + j * 2 + 0]);
                gs += d_e2m1((b >> 4) & 0x0Fu) * h_to_d(x[g * 32 + j * 2 + 1]);
            }
            acc += gs * d_ue8m0(sr[g]);
        }
        return acc;
    };

    for (int32_t rows : {1024, 4096}) {
        const size_t total_rk = static_cast<size_t>(rows) * kTopK;
        std::vector<half> hx(static_cast<size_t>(rows) * kLatent);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.25f, 0.25f));
        std::vector<int32_t> h_ids(total_rk);
        std::vector<float> h_wt(total_rk);
        for (size_t i = 0; i < total_rk; ++i) {
            h_ids[i] = static_cast<int32_t>(rng.next_u32() % kNumExperts);
            h_wt[i] = 1.0f / static_cast<float>(kTopK);
        }

        GuardedBuf<half> gx(hx.size()), gact(total_rk * kInter), gout(static_cast<size_t>(rows) * kLatent);
        GuardedBuf<int32_t> gids(total_rk);
        GuardedBuf<float> gwt(total_rk);
        gx.upload(hx);
        gids.upload(h_ids);
        gwt.upload(h_wt);
        gact.poison_and_verify(); gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mxfp4_prewarm_scratch(rows, kLatent, nullptr));
        ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
            gx.cptr(), gids.cptr(), pw1, ps1, gact.ptr(),
            rows, kTopK, kNumExperts, kLatent, kInter, kClamp, nullptr));
        ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), pw2, ps2, gout.ptr(),
            rows, kTopK, kNumExperts, kInter, kLatent, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        bool cok = gact.verify_canaries("moe_live_w1") && gout.verify_canaries("moe_live_w2");
        auto got_out = gout.download();

        const int32_t sample_rows[] = {0, rows / 2, rows - 1};
        constexpr int32_t kNumSample = 3;
        std::vector<half> got_sub(static_cast<size_t>(kNumSample) * kLatent);
        std::vector<double> ref_sub(static_cast<size_t>(kNumSample) * kLatent, 0.0);
        auto eval_sample_row = [&](int32_t si) {
            const int32_t r = sample_rows[si];
            std::vector<double> acc(kLatent, 0.0);
            std::vector<half> act_row(kInter);
            for (int32_t k = 0; k < kTopK; ++k) {
                const int32_t rk = r * kTopK + k;
                const int32_t eid = h_ids[rk] % h_experts;
                for (int32_t n = 0; n < kInter; ++n) {
                    const double y = d_clamped_sq_relu(
                        dot_row(h_w1_w.data() + static_cast<size_t>(eid) * w1_w_each,
                                h_w1_s.data() + static_cast<size_t>(eid) * w1_s_each,
                                hx.data() + static_cast<size_t>(r) * kLatent, kLatent, n),
                        kClamp);
                    act_row[n] = f32_to_h(static_cast<float>(y));
                }
                for (int32_t n = 0; n < kLatent; ++n) {
                    acc[n] += static_cast<double>(h_wt[rk]) *
                              dot_row(h_w2_w.data() + static_cast<size_t>(eid) * w2_w_each,
                                      h_w2_s.data() + static_cast<size_t>(eid) * w2_s_each,
                                      act_row.data(), kInter, n);
                }
            }
            for (int32_t n = 0; n < kLatent; ++n) {
                got_sub[static_cast<size_t>(si) * kLatent + n] = got_out[static_cast<size_t>(r) * kLatent + n];
                ref_sub[static_cast<size_t>(si) * kLatent + n] = acc[n];
            }
        };
        if (g_quick_mode) {
            parallel_for(kNumSample, eval_sample_row, kNumSample);
        } else {
            for (int32_t si = 0; si < kNumSample; ++si) eval_sample_row(si);
        }
        Err e = compare_f16_vs_f64(got_sub, ref_sub);

        const double total_bytes =
            static_cast<double>(full_w1_w + full_w1_s + full_w2_w + full_w2_s) +
            static_cast<double>(hx.size() + total_rk * kInter * 2 + static_cast<size_t>(rows) * kLatent) * 2.0;
        RooflineMetrics rm = measure_roofline(3, 15, total_bytes, [&]() {
            ES_CHECK(es_nc_moe_mxfp4_w1_act_f16(
                gx.cptr(), gids.cptr(), pw1, ps1, gact.ptr(),
                rows, kTopK, kNumExperts, kLatent, kInter, kClamp, nullptr));
            ES_CHECK(es_nc_moe_mxfp4_w2_accum_f16(
                gact.cptr(), gids.cptr(), gwt.cptr(), pw2, ps2, gout.ptr(),
                rows, kTopK, kNumExperts, kInter, kLatent, nullptr));
        });
        char name[96];
        std::snprintf(name, sizeof(name), "moe_mxfp4_live_r%d_w1w2_roofline", rows);
        report_roofline(name, cok && !e.has_nan_inf && e.max_abs <= 5e-2 && e.rel_l2 <= 5e-3,
                        e, 5e-2, 5e-3, rm, "sorted contiguous + L2::evict_first + W2 N=128",
                        "k=10,E=512,768<->4096");
        if (rows == 4096) std::printf("BENCH nc_moe_mxfp4_r4096_w1w2_ms %.4f\n", rm.ms);
    }

    CUDA_CHECK(cudaFree(d_w1_w)); CUDA_CHECK(cudaFree(d_w1_s));
    CUDA_CHECK(cudaFree(d_w2_w)); CUDA_CHECK(cudaFree(d_w2_s));
    CUDA_CHECK(cudaFree(pw1)); CUDA_CHECK(cudaFree(ps1));
    CUDA_CHECK(cudaFree(pw2)); CUDA_CHECK(cudaFree(ps2));
}

}  // namespace

static int run_fp4tc_opt_in_child() {
    // Fork before any CUDA runtime call so the opt-out path (ES_NC_MOE_FP4TC=0)
    // initializes the cached static dispatcher flag independently of the default-on
    // FP4-TC parent.
    const pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        setenv("ES_NC_MOE_FP4TC", "0", 1);
        test_moe_mxfp4_m64_m128_and_partial_tiles();
        const int rc = print_suite_summary("test_nc_proofs_moe_mxfp4_fp4tc_opt_in");
        _exit(rc);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    if (!WIFEXITED(status)) return -1;
    return WEXITSTATUS(status);
}

int main(int argc, char** argv) {
    nc_proof::parse_quick_arg(argc, argv);
    const char* env_fp4 = std::getenv("ES_NC_MOE_FP4TC");
    const bool parent_is_opt_out = (env_fp4 != nullptr && env_fp4[0] == '0' && env_fp4[1] == '\0');
    int fp4tc_rc = 0;
    if (!parent_is_opt_out) {
        fp4tc_rc = run_fp4tc_opt_in_child();
    }
    print_vram_header("test_nc_proofs_moe_mxfp4");
    run_canary_self_test();
    if (!parent_is_opt_out) {
        Err e;
        e.max_abs = (fp4tc_rc == 0) ? 0.0 : 1.0;
        report("moe_mxfp4_fp4tc_opt_in_env_child", fp4tc_rc == 0, e, 0.0, 0.0,
               "[ES_NC_MOE_FP4TC=0 opt-out child exit]");
    }
    test_moe_mxfp4_halfwarp_and_guards();
    test_moe_mxfp4_8exp_3072_1024_3072();
    test_moe_mxfp4_wmma_prefill_512_and_prewarm();
    test_moe_mxfp4_4k_prefill_preserves_decode_graph();
    test_moe_mxfp4_m64_m128_and_partial_tiles();
    test_moe_mxfp4_deterministic_w2_bitwise();
    test_moe_mxfp4_live_dim_prefill_roofline();
    return print_suite_summary("test_nc_proofs_moe_mxfp4");
}
