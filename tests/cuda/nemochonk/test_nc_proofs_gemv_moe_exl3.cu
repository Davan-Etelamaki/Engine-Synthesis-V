// Domain Proof Suite: NemoChonk EXL3 Mul24 GEMV & MoE — nc_gemv_mul24.cu & nc_moe.cu
//
// Mathematical spec (W1: bpw=3, W2: bpw=3.5 trellis coding, 128-wide FWHT):
//   xh = FWHT128(x * suh)
//   y_t = sum_{kt} sum_lane xh[kt, r] * decode_mul24(trellis[kt, nt])
//   out = FWHT128(y_t) * svh
//   MoE W1 applies clamped_squared_relu(out, clamp_scale) elementwise.
//   MoE W2 (28 words/tile, 3.5 bpw) accumulates moe_weights[r*k+j] * out across top_k & split_k in FP32.
//
// Analytical error-bound derivation:
//   - Inputs/outputs are FP16 (eps_f16 = 4.88e-4); decode_mul24 produces exact fixed-point
//     multiples of S_FIX = 4*887/131072.
//   - GEMV bound max_abs <= 5e-2, rel_l2 <= 5e-3;
//     MoE W1 (with clamped_squared_relu, scale = 7.0) max_abs <= 0.1, rel_l2 <= 5e-3;
//     MoE W2 decode (FP32 split_k atomic accum) max_abs <= 5e-2, rel_l2 <= 5e-3;
//     MoE W2 WMMA prefill (FP16 xh & w in mma_sync) max_abs <= 0.15, rel_l2 <= 1e-2.
//
// Adversarial invariants:
//   - Law 33 canary poison + 1-byte tail sabotage self-test & ref sabotage fire RED.
//   - 16x repeated runs with rotating NaN poison prove zero __syncwarp() WAR race
//     (bit-exact max_run_diff == 0.0, Bugs #3 & #4).
//   - NaN input to es_nc_moe_mul24_w1_act_f16 yields exact 0.0 (Bug #17).
//   - W2 skips eid < 0 / eid >= num_experts cleanly and rows=0 leaves poison intact.
//   - 4 concurrent non-blocking streams with split_k = 8 prove per-stream scratch isolation
//     (bit-exact vs serial default-stream reference, Bug #14).
//
// Roofline formula (device-probed memory bandwidth roof):
//   min_bytes = trellis_r (24 or 28 words/tile * 4) + (x + suh + svh + y) * 2.

#include "es_kernels/nemochonk.h"
#include "nc_proof_common.cuh"

namespace {

using namespace nc_proof;

static std::vector<double> ref_mul24_bpw3(
    const std::vector<half>& x_f16,
    const std::vector<uint32_t>& trellis,
    const std::vector<half>* suh_f16,
    const std::vector<half>* svh_f16,
    int32_t k_dim,
    int32_t n_dim,
    bool sabotage_drop_last_kblock = false) {
    const int32_t k_blocks = k_dim / 128;
    const int32_t n_blocks = n_dim / 128;
    const int32_t ntiles = n_dim / 16;
    std::vector<double> out(n_dim, 0.0);

    for (int32_t nb = 0; nb < n_blocks; ++nb) {
        double col_acc[128] = {};
        for (int32_t kb = 0; kb < k_blocks; ++kb) {
            if (sabotage_drop_last_kblock && kb == k_blocks - 1) {
                continue;
            }
            double xh[128];
            for (int32_t i = 0; i < 128; ++i) {
                double v = h_to_d(x_f16[kb * 128 + i]);
                if (suh_f16) v *= h_to_d((*suh_f16)[kb * 128 + i]);
                xh[i] = v;
            }
            d_fwht128(xh);
            for (int32_t kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int32_t kt = kb * 8 + kt_loc;
                for (int32_t warp_id = 0; warp_id < 4; ++warp_id) {
                    for (int32_t t = 0; t < 2; ++t) {
                        const int32_t nt = nb * 8 + warp_id * 2 + t;
                        const uint32_t* tp = trellis.data() + (static_cast<size_t>(kt) * ntiles + nt) * 24u;
                        double tile_acc[16] = {};
                        for (int32_t lane = 0; lane < 32; ++lane) {
                            const int32_t r_base = 8 * (lane >> 4);
                            double dot = 0.0;
                            for (int32_t j = 0; j < 8; ++j) {
                                const int32_t t_idx = (lane << 3) + j;
                                const int32_t b1 = (t_idx + 257) * 3;
                                const int32_t b0 = b1 - 16;
                                const int32_t i0 = b0 >> 5;
                                const int32_t i1 = (b1 - 1) >> 5;
                                const int32_t s0 = ((i1 + 1) << 5) - b1;
                                const uint32_t a = tp[i0 >= 24 ? i0 - 24 : i0];
                                const uint32_t b = tp[i1 >= 24 ? i1 - 24 : i1];
                                const uint64_t combined = (static_cast<uint64_t>(a) << 32) | b;
                                const uint32_t w = static_cast<uint32_t>((combined >> (s0 & 31)) & 0xffffu);
                                dot += xh[kt_loc * 16 + r_base + j] * d_decode_mul24(w);
                            }
                            tile_acc[lane & 15] += dot;
                        }
                        for (int32_t c = 0; c < 16; ++c) {
                            col_acc[warp_id * 32 + t * 16 + c] += tile_acc[c];
                        }
                    }
                }
            }
        }
        d_fwht128(col_acc);
        for (int32_t i = 0; i < 128; ++i) {
            double v = col_acc[i];
            if (svh_f16) v *= h_to_d((*svh_f16)[nb * 128 + i]);
            out[nb * 128 + i] = v;
        }
    }
    return out;
}

static void test_mul24_syncwarp_and_moe_nan() {
    Rng rng(3003);
    const int32_t k_dim = 3072;
    const int32_t n_dim = 512;
    const size_t t_words = static_cast<size_t>(k_dim / 16) * (n_dim / 16) * 24u;

    std::vector<half> hx(k_dim), hsuh(k_dim), hsvh(n_dim);
    std::vector<uint32_t> ht(t_words);
    for (auto& v : hx) v = f32_to_h(rng.uniform(-0.25f, 0.25f));
    for (auto& v : hsuh) v = f32_to_h((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (auto& v : hsvh) v = f32_to_h(rng.uniform(0.5f, 1.5f));
    for (auto& w : ht) w = rng.next_u32();

    auto ref = ref_mul24_bpw3(hx, ht, &hsuh, &hsvh, k_dim, n_dim);
    auto ref_sab = ref_mul24_bpw3(hx, ht, &hsuh, &hsvh, k_dim, n_dim, true);

    GuardedBuf<half> gx(k_dim), gsuh(k_dim), gsvh(n_dim), gy(n_dim);
    GuardedBuf<uint32_t> gt(t_words);
    gx.upload(hx);
    gsuh.upload(hsuh);
    gsvh.upload(hsvh);
    gt.upload(ht);

    std::vector<half> baseline;
    Err race_err;
    for (int iter = 0; iter < 16; ++iter) {
        gy.poison_and_verify(static_cast<uint8_t>(iter));
        ES_CHECK(es_nc_gemv_exl3_mul24_decode_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), k_dim, n_dim, 3, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gy.download();
        if (iter == 0) {
            baseline = got;
        } else {
            Err d = compare_f16_bits(got, baseline);
            if (d.max_abs > race_err.max_abs) race_err.max_abs = d.max_abs;
            if (d.has_nan_inf) race_err.has_nan_inf = true;
        }
    }
    Err e = compare_f16_vs_f64(baseline, ref);
    Err esab = compare_f16_vs_f64(baseline, ref_sab);
    bool cok = gy.verify_canaries("gemv_mul24_y");

    const double gemv_bytes = static_cast<double>(t_words) * 4.0 +
                              static_cast<double>(k_dim * 2 + n_dim * 2) * 2.0;
    RooflineMetrics rm_gemv = measure_roofline(5, 50, gemv_bytes, [&]() {
        ES_CHECK(es_nc_gemv_exl3_mul24_decode_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), k_dim, n_dim, 3, nullptr));
    });
    char note[96];
    std::snprintf(note, sizeof(note), "16x max_run_diff=%.4g sab_rel_l2=%.4g", race_err.max_abs, esab.rel_l2);
    report_roofline("bug3_gemv_mul24_syncwarp_k3072",
                    cok && !race_err.has_nan_inf && race_err.max_abs == 0.0 &&
                        !e.has_nan_inf && e.max_abs <= 5e-2 && e.rel_l2 <= 5e-3 && esab.rel_l2 > 0.05,
                    e, 5e-2, 5e-3, rm_gemv, "0.6MB trellis L2-hot/launch-bound", note);

    // Bug #4: nc_moe_mul24_w1_act_f16 repeat determinism + CPU ref (k=3072, inter=256)
    const int32_t moe_inter = 256;
    const size_t mt_words = static_cast<size_t>(k_dim / 16) * (moe_inter / 16) * 24u;
    std::vector<uint32_t> hmt(mt_words);
    std::vector<half> hmsvh(moe_inter);
    for (auto& w : hmt) w = rng.next_u32();
    for (auto& v : hmsvh) v = f32_to_h(rng.uniform(0.5f, 1.5f));
    const float clamp_scale = 7.0f;

    auto mref_raw = ref_mul24_bpw3(hx, hmt, &hsuh, &hmsvh, k_dim, moe_inter);
    std::vector<double> mref(moe_inter);
    for (int32_t i = 0; i < moe_inter; ++i) mref[i] = d_clamped_sq_relu(mref_raw[i], clamp_scale);

    GuardedBuf<uint32_t> gmt(mt_words);
    GuardedBuf<half> gmsvh(moe_inter), gmout(moe_inter);
    GuardedBuf<int32_t> gids(1);
    gmt.upload(hmt); gmsvh.upload(hmsvh);
    gids.upload(std::vector<int32_t>{0});

    void* hp_t = gmt.ptr();
    void* hp_suh = gsuh.ptr();
    void* hp_svh = gmsvh.ptr();
    void** dp_t = nullptr;
    void** dp_suh = nullptr;
    void** dp_svh = nullptr;
    CUDA_CHECK(cudaMalloc(&dp_t, sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dp_suh, sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dp_svh, sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(dp_t, &hp_t, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp_suh, &hp_suh, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp_svh, &hp_svh, sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<half> mbase;
    Err mrace;
    for (int iter = 0; iter < 16; ++iter) {
        gmout.poison_and_verify(static_cast<uint8_t>(iter));
        ES_CHECK(es_nc_moe_mul24_w1_act_f16(
            gx.cptr(), gids.cptr(), dp_t, dp_suh, dp_svh, gmout.ptr(),
            1, 1, 1, k_dim, moe_inter, clamp_scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gmout.download();
        if (iter == 0) mbase = got;
        else {
            Err d = compare_f16_bits(got, mbase);
            if (d.max_abs > mrace.max_abs) mrace.max_abs = d.max_abs;
            if (d.has_nan_inf) mrace.has_nan_inf = true;
        }
    }
    Err me = compare_f16_vs_f64(mbase, mref);
    bool mcok = gmout.verify_canaries("moe_mul24_w1");
    const double moe_bytes = static_cast<double>(mt_words) * 4.0 +
                             static_cast<double>(k_dim * 2 + moe_inter * 2) * 2.0;
    RooflineMetrics rm_moe = measure_roofline(5, 50, moe_bytes, [&]() {
        ES_CHECK(es_nc_moe_mul24_w1_act_f16(
            gx.cptr(), gids.cptr(), dp_t, dp_suh, dp_svh, gmout.ptr(),
            1, 1, 1, k_dim, moe_inter, clamp_scale, nullptr));
    });
    std::snprintf(note, sizeof(note), "16x max_run_diff=%.4g", mrace.max_abs);
    report_roofline("bug4_moe_mul24_syncwarp_k3072",
                    mcok && !mrace.has_nan_inf && mrace.max_abs == 0.0 &&
                        !me.has_nan_inf && me.max_abs <= 0.1 && me.rel_l2 <= 5e-3,
                    me, 0.1, 5e-3, rm_moe, "0.3MB trellis L2-hot/launch-bound", note);

    // Bug #17: NaN input -> exact 0.0
    {
        std::vector<half> hx_nan(k_dim, nan_h());
        gx.upload(hx_nan);
        gmout.poison_and_verify();
        ES_CHECK(es_nc_moe_mul24_w1_act_f16(
            gx.cptr(), gids.cptr(), dp_t, dp_suh, dp_svh, gmout.ptr(),
            1, 1, 1, k_dim, moe_inter, clamp_scale, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gmout.download();
        std::vector<double> zref(moe_inter, 0.0);
        Err ze = compare_f16_vs_f64(got, zref);
        report("bug17_moe_mul24_nan_relu_outputs_zero", !ze.has_nan_inf && ze.max_abs == 0.0,
               ze, 0.0, 0.0);
    }

    CUDA_CHECK(cudaFree(dp_t));
    CUDA_CHECK(cudaFree(dp_suh));
    CUDA_CHECK(cudaFree(dp_svh));
}

static void test_multistream_gemv_mul24_isolation() {
    Rng rng(8008);
    constexpr int kStreams = 4;
    cudaStream_t streams[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking));
    }

    const int32_t k_dim = 2048;
    const int32_t n_dim = 256;  // n_blocks=2 => split_k=8
    const size_t t_words = static_cast<size_t>(k_dim / 16) * (n_dim / 16) * 24u;
    std::vector<std::unique_ptr<GuardedBuf<half>>> gx, gy_ref, gy_par;
    std::vector<std::unique_ptr<GuardedBuf<uint32_t>>> gt;
    std::vector<std::vector<half>> base(kStreams);

    for (int s = 0; s < kStreams; ++s) {
        std::vector<half> hx(k_dim);
        std::vector<uint32_t> ht(t_words);
        for (auto& v : hx) v = f32_to_h(rng.uniform(-0.3f, 0.3f));
        for (auto& w : ht) w = rng.next_u32();
        gx.emplace_back(new GuardedBuf<half>(k_dim));
        gt.emplace_back(new GuardedBuf<uint32_t>(t_words));
        gy_ref.emplace_back(new GuardedBuf<half>(n_dim));
        gy_par.emplace_back(new GuardedBuf<half>(n_dim));
        gx[s]->upload(hx); gt[s]->upload(ht);
        gy_ref[s]->poison_and_verify();
        ES_CHECK(es_nc_gemv_exl3_mul24_decode_f16(
            gx[s]->cptr(), gt[s]->cptr(), nullptr, nullptr, gy_ref[s]->ptr(),
            k_dim, n_dim, 3, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        base[s] = gy_ref[s]->download();
    }

    Err e;
    bool cok = true;
    for (int iter = 0; iter < 8; ++iter) {
        for (int s = 0; s < kStreams; ++s) gy_par[s]->poison_and_verify(static_cast<uint8_t>(iter));
        for (int s = 0; s < kStreams; ++s) {
            ES_CHECK(es_nc_gemv_exl3_mul24_decode_f16(
                gx[s]->cptr(), gt[s]->cptr(), nullptr, nullptr, gy_par[s]->ptr(),
                k_dim, n_dim, 3, reinterpret_cast<es_stream_t>(streams[s])));
        }
        for (int s = 0; s < kStreams; ++s) CUDA_CHECK(cudaStreamSynchronize(streams[s]));
        for (int s = 0; s < kStreams; ++s) {
            auto got = gy_par[s]->download();
            Err d = compare_f16_bits(got, base[s]);
            if (d.max_abs > e.max_abs) e.max_abs = d.max_abs;
            if (d.has_nan_inf) e.has_nan_inf = true;
            cok = cok && gy_par[s]->verify_canaries("ms_mul24");
        }
    }
    report("bug14_multistream_gemv_mul24_isolation",
           cok && !e.has_nan_inf && e.max_abs == 0.0, e, 0.0, 0.0,
           "[4 non-blocking streams, 8x concurrent]");

    for (int s = 0; s < kStreams; ++s) CUDA_CHECK(cudaStreamDestroy(streams[s]));
}

static void d_dq8_half35_mul24(const uint32_t* ptr, int t_offset, double out[8]) {
    constexpr int KA = 3;
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    auto extract4 = [&](int e, uint32_t w[4]) {
        const int hi = (e - 1) >> 5;
        const int lo = (e - gspan) >> 5;
        const int s = (-e) & 31;
        const uint32_t a = ptr[lo >= words ? lo - words : lo];
        const uint32_t b = ptr[hi >= words ? hi - words : hi];
        // __funnelshift_r(b, a, s) == (((uint64_t)a << 32) | b) >> (s & 31)
        const uint64_t comb = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        const uint32_t t = static_cast<uint32_t>((comb >> (s & 31)) & 0xffffffffu);
        w[0] = t & 0xffffu;
        w[1] = (t >> (KA + 1)) & 0xffffu;
        w[2] = (t >> (2 * KA + 1)) & 0xffffu;
        w[3] = (t >> (3 * KA + 2)) & 0xffffu;
    };
    uint32_t hi4[4], lo4[4];
    extract4(e7, hi4);  // w7, w6, w5, w4
    extract4(e3, lo4);  // w3, w2, w1, w0
    out[0] = d_decode_mul24(lo4[3]);
    out[1] = d_decode_mul24(lo4[2]);
    out[2] = d_decode_mul24(lo4[1]);
    out[3] = d_decode_mul24(lo4[0]);
    out[4] = d_decode_mul24(hi4[3]);
    out[5] = d_decode_mul24(hi4[2]);
    out[6] = d_decode_mul24(hi4[1]);
    out[7] = d_decode_mul24(hi4[0]);
}

static std::vector<double> ref_mul24_bpw35(
    const half* x_f16,
    const std::vector<uint32_t>& trellis,
    const std::vector<half>* suh_f16,
    const std::vector<half>* svh_f16,
    int32_t k_dim,
    int32_t n_dim) {
    const int32_t k_blocks = k_dim / 128;
    const int32_t n_blocks = n_dim / 128;
    const int32_t ntiles = n_dim / 16;
    std::vector<double> out(n_dim, 0.0);

    for (int32_t nb = 0; nb < n_blocks; ++nb) {
        double col_acc[128] = {};
        for (int32_t kb = 0; kb < k_blocks; ++kb) {
            double xh[128];
            for (int32_t i = 0; i < 128; ++i) {
                double v = h_to_d(x_f16[kb * 128 + i]);
                if (suh_f16) v *= h_to_d((*suh_f16)[kb * 128 + i]);
                xh[i] = v;
            }
            d_fwht128(xh);
            for (int32_t kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int32_t kt = kb * 8 + kt_loc;
                for (int32_t warp_id = 0; warp_id < 4; ++warp_id) {
                    for (int32_t t = 0; t < 2; ++t) {
                        const int32_t nt = nb * 8 + warp_id * 2 + t;
                        const uint32_t* tp = trellis.data() + (static_cast<size_t>(kt) * ntiles + nt) * 28u;
                        double tile_acc[16] = {};
                        for (int32_t lane = 0; lane < 32; ++lane) {
                            const int32_t r_base = 8 * (lane >> 4);
                            double w8[8];
                            d_dq8_half35_mul24(tp, lane << 3, w8);
                            double dot = 0.0;
                            for (int32_t j = 0; j < 8; ++j) {
                                dot += xh[kt_loc * 16 + r_base + j] * w8[j];
                            }
                            tile_acc[lane & 15] += dot;
                        }
                        for (int32_t c = 0; c < 16; ++c) {
                            col_acc[warp_id * 32 + t * 16 + c] += tile_acc[c];
                        }
                    }
                }
            }
        }
        d_fwht128(col_acc);
        for (int32_t i = 0; i < 128; ++i) {
            double v = col_acc[i];
            if (svh_f16) v *= h_to_d((*svh_f16)[nb * 128 + i]);
            out[nb * 128 + i] = v;
        }
    }
    return out;
}

static void test_moe_mul24_w2_accum() {
    Rng rng(3404);
    const int32_t num_experts = 4;
    const int32_t moe_inter = 512;
    const int32_t latent_dim = 512;
    const size_t t_words = static_cast<size_t>(moe_inter / 16) * (latent_dim / 16) * 28u;

    std::vector<std::vector<uint32_t>> ht(num_experts, std::vector<uint32_t>(t_words));
    std::vector<std::vector<half>> hsuh(num_experts, std::vector<half>(moe_inter));
    std::vector<std::vector<half>> hsvh(num_experts, std::vector<half>(latent_dim));
    std::vector<std::unique_ptr<GuardedBuf<uint32_t>>> gt;
    std::vector<std::unique_ptr<GuardedBuf<half>>> gsuh, gsvh;
    std::vector<void*> hp_t(num_experts), hp_suh(num_experts), hp_svh(num_experts);

    for (int32_t e = 0; e < num_experts; ++e) {
        for (auto& w : ht[e]) w = rng.next_u32();
        for (auto& v : hsuh[e]) v = f32_to_h((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (auto& v : hsvh[e]) v = f32_to_h(rng.uniform(0.5f, 1.5f));
        gt.emplace_back(new GuardedBuf<uint32_t>(t_words));
        gsuh.emplace_back(new GuardedBuf<half>(moe_inter));
        gsvh.emplace_back(new GuardedBuf<half>(latent_dim));
        gt[e]->upload(ht[e]);
        gsuh[e]->upload(hsuh[e]);
        gsvh[e]->upload(hsvh[e]);
        hp_t[e] = gt[e]->ptr();
        hp_suh[e] = gsuh[e]->ptr();
        hp_svh[e] = gsvh[e]->ptr();
    }
    void** dp_t = nullptr;
    void** dp_suh = nullptr;
    void** dp_svh = nullptr;
    CUDA_CHECK(cudaMalloc(&dp_t, num_experts * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dp_suh, num_experts * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&dp_svh, num_experts * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(dp_t, hp_t.data(), num_experts * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp_suh, hp_suh.data(), num_experts * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp_svh, hp_svh.data(), num_experts * sizeof(void*), cudaMemcpyHostToDevice));

    // (a) Decode path: rows=1, top_k=4 (split_k=4 atomic FP32 accum)
    {
        const int32_t rows = 1, top_k = 4;
        std::vector<half> hact(top_k * moe_inter);
        for (auto& v : hact) v = f32_to_h(rng.uniform(-0.25f, 0.25f));
        std::vector<int32_t> hids = {3, 0, 2, 1};
        std::vector<float> hwt = {0.35f, 0.25f, 0.22f, 0.18f};

        std::vector<double> ref(latent_dim, 0.0);
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t eid = hids[k];
            auto r = ref_mul24_bpw35(hact.data() + k * moe_inter, ht[eid], &hsuh[eid], &hsvh[eid],
                                     moe_inter, latent_dim);
            for (int32_t n = 0; n < latent_dim; ++n) ref[n] += static_cast<double>(hwt[k]) * r[n];
        }

        GuardedBuf<half> gact(hact.size()), gout(latent_dim);
        GuardedBuf<int32_t> gids(top_k);
        GuardedBuf<float> gwt(top_k);
        gact.upload(hact);
        gids.upload(hids);
        gwt.upload(hwt);
        gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mul24_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), dp_t, dp_suh, dp_svh, gout.ptr(),
            rows, top_k, num_experts, moe_inter, latent_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e = compare_f16_vs_f64(gout.download(), ref);
        bool cok = gout.verify_canaries("moe_mul24_w2_d1");

        const double min_bytes = static_cast<double>(top_k) * (t_words * 4.0 + (moe_inter + latent_dim) * 2.0) +
                                 static_cast<double>(hact.size() + latent_dim) * 2.0;
        RooflineMetrics rm = measure_roofline(5, 50, min_bytes, [&]() {
            ES_CHECK(es_nc_moe_mul24_w2_accum_f16(
                gact.cptr(), gids.cptr(), gwt.cptr(), dp_t, dp_suh, dp_svh, gout.ptr(),
                rows, top_k, num_experts, moe_inter, latent_dim, nullptr));
        });
        report_roofline("nc_moe_mul24_w2_accum_decode_splitk4",
                        cok && !e.has_nan_inf && e.max_abs <= 5e-2 && e.rel_l2 <= 5e-3,
                        e, 5e-2, 5e-3, rm, "0.5MB bpw3.5 L2-hot/split_k=4 atomic accum");
    }

    // (b) Prefill WMMA path: rows=16, top_k=2 (wmma_split_k=4) + boundary/adversarial guards
    {
        const int32_t rows = 16, top_k = 2;
        std::vector<half> hact(static_cast<size_t>(rows) * top_k * moe_inter);
        for (auto& v : hact) v = f32_to_h(rng.uniform(-0.2f, 0.2f));
        std::vector<int32_t> hids(rows * top_k);
        std::vector<float> hwt(rows * top_k);
        for (int32_t r = 0; r < rows; ++r) {
            hids[r * top_k + 0] = r % num_experts;
            hids[r * top_k + 1] = (r + 1) % num_experts;
            hwt[r * top_k + 0] = 0.6f;
            hwt[r * top_k + 1] = 0.4f;
        }
        GuardedBuf<half> gact(hact.size()), gout(static_cast<size_t>(rows) * latent_dim);
        GuardedBuf<int32_t> gids(hids.size());
        GuardedBuf<float> gwt(hwt.size());
        gact.upload(hact);
        gids.upload(hids);
        gwt.upload(hwt);
        gout.poison_and_verify();

        ES_CHECK(es_nc_moe_mul24_w2_accum_f16(
            gact.cptr(), gids.cptr(), gwt.cptr(), dp_t, dp_suh, dp_svh, gout.ptr(),
            rows, top_k, num_experts, moe_inter, latent_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gout.download();
        bool cok = gout.verify_canaries("moe_mul24_w2_wmma");

        std::vector<double> ref(static_cast<size_t>(rows) * latent_dim, 0.0);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t rk = r * top_k + k;
                const int32_t eid = hids[rk];
                auto rr = ref_mul24_bpw35(hact.data() + rk * moe_inter, ht[eid], &hsuh[eid], &hsvh[eid],
                                          moe_inter, latent_dim);
                for (int32_t n = 0; n < latent_dim; ++n) {
                    ref[static_cast<size_t>(r) * latent_dim + n] += static_cast<double>(hwt[rk]) * rr[n];
                }
            }
        }
        Err e = compare_f16_vs_f64(got, ref);

        // Adversarial: out-of-range expert IDs {-1, num_experts} skipped -> exact 0.0
        std::vector<int32_t> bad_ids = {-1, num_experts};
        GuardedBuf<int32_t> gbad(2);
        GuardedBuf<half> gzout(latent_dim);
        gbad.upload(bad_ids);
        gzout.poison_and_verify();
        ES_CHECK(es_nc_moe_mul24_w2_accum_f16(
            gact.cptr(), gbad.cptr(), gwt.cptr(), dp_t, dp_suh, dp_svh, gzout.ptr(),
            1, 2, num_experts, moe_inter, latent_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err ez = compare_f16_vs_f64(gzout.download(), std::vector<double>(latent_dim, 0.0));
        bool cok_z = gzout.verify_canaries("moe_mul24_w2_bad_eid");

        // Invalid-arg & rows=0 guards
        gzout.poison_and_verify();
        es_status_t st_bad = es_nc_moe_mul24_w2_accum_f16(
            gact.cptr(), gbad.cptr(), gwt.cptr(), dp_t, dp_suh, dp_svh, gzout.ptr(),
            1, 2, num_experts, 100, latent_dim, nullptr);
        es_status_t st_r0 = es_nc_moe_mul24_w2_accum_f16(
            gact.cptr(), gbad.cptr(), gwt.cptr(), dp_t, dp_suh, dp_svh, gzout.ptr(),
            0, 2, num_experts, moe_inter, latent_dim, nullptr);
        bool ok_g = (st_bad == ES_ERR_INVALID_ARG) && (st_r0 == ES_OK) && gzout.verify_poison_intact();

        const double min_bytes = static_cast<double>(num_experts) * t_words * 4.0 +
                                 static_cast<double>(hact.size() + got.size()) * 2.0;
        RooflineMetrics rm = measure_roofline(5, 50, min_bytes, [&]() {
            ES_CHECK(es_nc_moe_mul24_w2_accum_f16(
                gact.cptr(), gids.cptr(), gwt.cptr(), dp_t, dp_suh, dp_svh, gout.ptr(),
                rows, top_k, num_experts, moe_inter, latent_dim, nullptr));
        });
        char note[80];
        std::snprintf(note, sizeof(note), "bad_eid_zero=%.3g guards=%d", ez.max_abs, ok_g ? 1 : 0);
        report_roofline("nc_moe_mul24_w2_accum_wmma_prefill_r16",
                        cok && cok_z && ok_g && !ez.has_nan_inf && ez.max_abs == 0.0 &&
                            !e.has_nan_inf && e.max_abs <= 0.15 && e.rel_l2 <= 1e-2,
                        e, 0.15, 1e-2, rm, "0.5MB bpw3.5 WMMA+sort launch-bound", note);
    }

    CUDA_CHECK(cudaFree(dp_t));
    CUDA_CHECK(cudaFree(dp_suh));
    CUDA_CHECK(cudaFree(dp_svh));
}

}  // namespace

int main() {
    print_vram_header("test_nc_proofs_gemv_moe_exl3");
    run_canary_self_test();
    test_mul24_syncwarp_and_moe_nan();
    test_multistream_gemv_mul24_isolation();
    test_moe_mul24_w2_accum();
    return print_suite_summary("test_nc_proofs_gemv_moe_exl3");
}
