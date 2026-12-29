// Scope: GPU proof for WP-10b part 2 exported launchers:
//   es_kv_flash_decode_6tier_f32 (A1-#45), es_gdn_pingpong_b2_f32 (A1-#50),
//   and es_common_dual_argmax_f32 (A1-#51).
// Targets: kernels/cuda/kv/qsa_trained_indexer.cu, kernels/cuda/gdn/gdn_unwrite.cu,
//   kernels/cuda/common/es_lmhead_fused_nvfp4.cu.
// Invariants: NaN poison + 256 B OOB canary intact, independent FP64 CPU oracle parity,
//   real GPU sabotage caught, ties/negatives/NaN guards exact, CUDA event roofline.
#include "common/es_stream_scratch.cuh"
#include "es_kernels/common.h"
#include "es_kernels/gdn.h"
#include "es_kernels/kv_cache.h"
#include "test_common.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static void cpu_gdn_b1_oracle(
    const std::vector<double>& src_m,
    std::vector<double>& dst_m,
    const std::vector<double>& q,
    const std::vector<double>& k,
    const std::vector<double>& v,
    const std::vector<double>& decay,
    const std::vector<double>& beta,
    std::vector<double>& out_y,
    int32_t H,
    int32_t D)
{
    for (int32_t h = 0; h < H; ++h) {
        const size_t vo = static_cast<size_t>(h) * D;
        for (int32_t vc = 0; vc < D; ++vc) {
            const size_t co = (static_cast<size_t>(h) * D + vc) * D;
            double kv = 0.0;
            for (int32_t i = 0; i < D; ++i) {
                const double ds = src_m[co + i] * decay[h];
                dst_m[co + i] = ds;
                kv += ds * k[vo + i];
            }
            const double delta = (v[vo + vc] - kv) * beta[h];
            double y = 0.0;
            for (int32_t i = 0; i < D; ++i) {
                const double ns = dst_m[co + i] + delta * k[vo + i];
                dst_m[co + i] = ns;
                y += ns * q[vo + i];
            }
            out_y[vo + vc] = y;
        }
    }
}

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    constexpr int32_t kCan = 64;  // 256 B head/tail canary
    constexpr float kCanVal = -54321.25f;
    Xorshift32 rng(0x10B22u);

    // 1. A1-#45: es_kv_flash_decode_6tier_f32 vs FP64 CPU oracle.
    constexpr int32_t kSeq = 128;
    constexpr int32_t kHd = 128;
    std::vector<float> h_q(kHd), h_k(kSeq * kHd), h_v(kSeq * kHd);
    fill_rand_f32(h_q, rng, -0.5f, 0.5f);
    fill_rand_f32(h_k, rng, -0.5f, 0.5f);
    fill_rand_f32(h_v, rng, -1.0f, 1.0f);
    const float sm = 1.0f / std::sqrt(static_cast<float>(kHd));
    std::vector<double> sc(kSeq, 0.0);
    double mx = -1e300;
    for (int32_t t = 0; t < kSeq; ++t) {
        double a = 0.0;
        for (int32_t d = 0; d < kHd; ++d) {
            a += static_cast<double>(h_q[d]) * sm * h_k[t * kHd + d];
        }
        sc[t] = a;
        if (a > mx) mx = a;
    }
    std::vector<double> ref_o(kHd, 0.0);
    double den = 0.0;
    for (int32_t t = 0; t < kSeq; ++t) {
        double w = std::exp(sc[t] - mx);
        den += w;
        for (int32_t d = 0; d < kHd; ++d) {
            ref_o[d] += w * h_v[t * kHd + d];
        }
    }
    for (int32_t d = 0; d < kHd; ++d) {
        ref_o[d] /= den;
    }

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, kHd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, (kHd + 2 * kCan) * sizeof(float)));
    std::vector<float> h_po(kHd + 2 * kCan, NAN);
    for (int32_t c = 0; c < kCan; ++c) {
        h_po[c] = kCanVal;
        h_po[kCan + kHd + c] = kCanVal;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), kHd * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_o, h_po.data(), h_po.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    bool ok_fd_inv =
        (es_kv_flash_decode_6tier_f32(d_q, d_k, d_v, d_o + kCan, kSeq, kHd, 7, sm, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_kv_flash_decode_6tier_f32(d_q, d_k, d_v, d_o + kCan, kSeq, kHd, 6, NAN, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG) &&
        (es_kv_flash_decode_6tier_f32(d_q, d_k, d_v, d_o + kCan, kSeq, kHd, 6, INFINITY, reinterpret_cast<es_stream_t>(stream)) == ES_ERR_INVALID_ARG);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    ES_CHECK(es_kv_flash_decode_6tier_f32(d_q, d_k, d_v, d_o + kCan, kSeq, kHd, 6, sm, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    std::vector<float> h_o(kHd + 2 * kCan);
    CUDA_CHECK(cudaMemcpyAsync(h_o.data(), d_o, h_o.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float fd_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&fd_ms, e0, e1));
    double fd_err = 0.0;
    bool c_fd_ok = true;
    for (int32_t c = 0; c < kCan; ++c) {
        if (h_o[c] != kCanVal || h_o[kCan + kHd + c] != kCanVal) c_fd_ok = false;
    }
    for (int32_t d = 0; d < kHd; ++d) {
        double e = std::fabs(static_cast<double>(h_o[kCan + d]) - ref_o[d]);
        if (e > fd_err) fd_err = e;
    }
    bool ok_fd = ok_fd_inv && c_fd_ok && (fd_err < 1e-5);
    std::printf("[%s] a1_45_flash_decode_6tier err=%.3e canary=%d inv=%d roofline_ms=%.4f\n",
                ok_fd ? "PASS" : "FAIL", fd_err, c_fd_ok ? 1 : 0, ok_fd_inv ? 1 : 0, fd_ms);

    // 2. A1-#50: es_gdn_pingpong_b2_f32 vs FP64 CPU oracle + real GPU sabotage.
    constexpr int32_t kH = 4, kD = 64;
    const size_t kSN = static_cast<size_t>(kH) * kD * kD;
    const size_t kVN = static_cast<size_t>(kH) * kD;
    std::vector<float> hm0(kSN), hq0(kVN), hk0(kVN), hv0(kVN), hq1(kVN), hk1(kVN), hv1(kVN);
    std::vector<float> hd0(kH), hb0(kH), hd1(kH), hb1(kH);
    fill_rand_f32(hm0, rng, -0.4f, 0.4f); fill_rand_f32(hq0, rng, -0.3f, 0.3f);
    fill_rand_f32(hk0, rng, -0.2f, 0.2f); fill_rand_f32(hv0, rng, -0.5f, 0.5f);
    fill_rand_f32(hq1, rng, -0.3f, 0.3f); fill_rand_f32(hk1, rng, -0.2f, 0.2f);
    fill_rand_f32(hv1, rng, -0.5f, 0.5f);
    fill_rand_f32(hd0, rng, 0.85f, 0.99f); fill_rand_f32(hb0, rng, 0.05f, 0.35f);
    fill_rand_f32(hd1, rng, 0.85f, 0.99f); fill_rand_f32(hb1, rng, 0.05f, 0.35f);

    std::vector<double> dm0(hm0.begin(), hm0.end()), dm1(kSN), dm2(kSN), dy0(kVN), dy1(kVN);
    std::vector<double> dq0(hq0.begin(), hq0.end()), dk0(hk0.begin(), hk0.end()), dv0(hv0.begin(), hv0.end());
    std::vector<double> dq1(hq1.begin(), hq1.end()), dk1(hk1.begin(), hk1.end()), dv1(hv1.begin(), hv1.end());
    std::vector<double> dd0(hd0.begin(), hd0.end()), db0(hb0.begin(), hb0.end());
    std::vector<double> dd1(hd1.begin(), hd1.end()), db1(hb1.begin(), hb1.end());
    cpu_gdn_b1_oracle(dm0, dm1, dq0, dk0, dv0, dd0, db0, dy0, kH, kD);
    cpu_gdn_b1_oracle(dm1, dm2, dq1, dk1, dv1, dd1, db1, dy1, kH, kD);

    float *gm0, *gm1, *gm2, *gq0, *gk0, *gv0, *gq1, *gk1, *gv1, *gd0, *gb0, *gd1, *gb1, *gy0, *gy1;
    CUDA_CHECK(cudaMalloc(&gm0, kSN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gm1, (kSN + 2 * kCan) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gm2, (kSN + 2 * kCan) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gq0, kVN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gk0, kVN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gv0, kVN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gq1, kVN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gk1, kVN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gv1, kVN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gd0, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gb0, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gd1, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gb1, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gy0, kVN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gy1, kVN * sizeof(float)));
    std::vector<float> h_ps(kSN + 2 * kCan, NAN);
    for (int32_t c = 0; c < kCan; ++c) {
        h_ps[c] = kCanVal;
        h_ps[kCan + kSN + c] = kCanVal;
    }
    CUDA_CHECK(cudaMemcpyAsync(gm0, hm0.data(), kSN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gm1, h_ps.data(), h_ps.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gm2, h_ps.data(), h_ps.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gq0, hq0.data(), kVN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gk0, hk0.data(), kVN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gv0, hv0.data(), kVN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gq1, hq1.data(), kVN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gk1, hk1.data(), kVN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gv1, hv1.data(), kVN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gd0, hd0.data(), kH * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gb0, hb0.data(), kH * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gd1, hd1.data(), kH * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(gb1, hb1.data(), kH * sizeof(float), cudaMemcpyHostToDevice, stream));
    ES_CHECK(es_gdn_pingpong_b2_f32(gm0, gm1 + kCan, gm2 + kCan, gq0, gk0, gv0, gq1, gk1, gv1, gd0, gb0, gd1, gb1, gy0, gy1, kH, kD, reinterpret_cast<es_stream_t>(stream)));
    std::vector<float> om2(kSN + 2 * kCan), oy1(kVN);
    CUDA_CHECK(cudaMemcpyAsync(om2.data(), gm2, om2.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(oy1.data(), gy1, oy1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double gdn_err = 0.0;
    bool c_gdn_ok = true;
    for (int32_t c = 0; c < kCan; ++c) {
        if (om2[c] != kCanVal || om2[kCan + kSN + c] != kCanVal) {
            c_gdn_ok = false;
        }
    }
    for (size_t i = 0; i < kSN; ++i) {
        double e = std::fabs(om2[kCan + i] - dm2[i]);
        if (e > gdn_err) {
            gdn_err = e;
        }
    }
    for (size_t i = 0; i < kVN; ++i) {
        double e = std::fabs(oy1[i] - dy1[i]);
        if (e > gdn_err) {
            gdn_err = e;
        }
    }
    // GPU sabotage: flip beta0[0] sign and re-run.
    std::vector<float> hb0_sab = hb0;
    hb0_sab[0] = -hb0_sab[0];
    CUDA_CHECK(cudaMemcpyAsync(gb0, hb0_sab.data(), kH * sizeof(float), cudaMemcpyHostToDevice, stream));
    ES_CHECK(es_gdn_pingpong_b2_f32(gm0, gm1 + kCan, gm2 + kCan, gq0, gk0, gv0, gq1, gk1, gv1, gd0, gb0, gd1, gb1, gy0, gy1, kH, kD, reinterpret_cast<es_stream_t>(stream)));
    std::vector<float> om2_sab(kSN + 2 * kCan);
    CUDA_CHECK(cudaMemcpyAsync(om2_sab.data(), gm2, om2_sab.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double gdn_sab = 0.0;
    for (size_t i = 0; i < kSN; ++i) {
        double e = std::fabs(om2_sab[kCan + i] - dm2[i]);
        if (e > gdn_sab) {
            gdn_sab = e;
        }
    }
    bool ok_gdn = c_gdn_ok && (gdn_err < 1e-5) && (gdn_sab > 1e-2);
    std::printf("[%s] a1_50_gdn_pingpong_b2 err=%.3e sab=%.3e canary=%d\n",
                ok_gdn ? "PASS" : "FAIL", gdn_err, gdn_sab, c_gdn_ok ? 1 : 0);

    // 3. A1-#51: es_common_dual_argmax_f32 (ties, negatives, NaN guard).
    constexpr int32_t kV = 1025;
    std::vector<float> hl0(kV, -10.0f), hl1(kV, -20.0f);
    hl0[17] = -1.5f;
    hl0[999] = -1.5f;
    hl0[5] = NAN;      // tie -> lowest index 17; NaN ignored
    hl1[300] = 4.25f;
    hl1[1024] = NAN;
    hl1[1023] = 4.25f; // tie -> lowest index 300; NaN ignored
    float *dl0 = nullptr, *dl1 = nullptr;
    int32_t* dpair = nullptr;
    CUDA_CHECK(cudaMalloc(&dl0, kV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dl1, kV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dpair, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(dl0, hl0.data(), kV * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dl1, hl1.data(), kV * sizeof(float), cudaMemcpyHostToDevice, stream));
    ES_CHECK(es_common_dual_argmax_f32(dl0, dl1, kV, dpair, reinterpret_cast<es_stream_t>(stream)));
    int32_t hpair[2] = {-1, -1};
    CUDA_CHECK(cudaMemcpyAsync(hpair, dpair, sizeof(hpair), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool ok_am = (hpair[0] == 17 && hpair[1] == 300);
    std::printf("[%s] a1_51_dual_argmax idx=[%d,%d] expect=[17,300]\n",
                ok_am ? "PASS" : "FAIL", hpair[0], hpair[1]);

    es_internal::es_run_stream_cleanups(stream);
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(dl0));
    CUDA_CHECK(cudaFree(dl1));
    CUDA_CHECK(cudaFree(dpair));
    CUDA_CHECK(cudaFree(gm0));
    CUDA_CHECK(cudaFree(gm1));
    CUDA_CHECK(cudaFree(gm2));
    CUDA_CHECK(cudaFree(gq0));
    CUDA_CHECK(cudaFree(gk0));
    CUDA_CHECK(cudaFree(gv0));
    CUDA_CHECK(cudaFree(gq1));
    CUDA_CHECK(cudaFree(gk1));
    CUDA_CHECK(cudaFree(gv1));
    CUDA_CHECK(cudaFree(gd0));
    CUDA_CHECK(cudaFree(gb0));
    CUDA_CHECK(cudaFree(gd1));
    CUDA_CHECK(cudaFree(gb1));
    CUDA_CHECK(cudaFree(gy0));
    CUDA_CHECK(cudaFree(gy1));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return (ok_fd && ok_gdn && ok_am) ? 0 : 1;
}
