// Scope: Standalone CUDA proof for per-KV-head selective sink+ring masking.
// Targets: es_attn_hybrid_sink_fp16_tail_q_masked_f16, es_attn_hybrid_sink_fp16_tail_q_f16.
// Invariants: Hkv=4 (2 streaming, 2 full-tail) exact FP64 CPU LSE/output parity for FP8 and
//   NVFP4 tails, 256B OOB canaries, NaN/0xFF poison, NULL backward-compat bit identity,
//   fail-closed bounds checks, edge windows, and inverted-mask sabotage RED (>1e-2).

#include "es_kernels/kv_attn.h"
#include "common/es_nvfp4_4over6.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(_e));                               \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

constexpr size_t kCanaryBytes = 256;
constexpr uint8_t kCanaryVal = 0xA9u;

static uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static float lcg_f(uint32_t& s, float amp) {
    return (static_cast<float>(lcg(s) >> 8) / static_cast<float>(1u << 23) - 1.0f) * amp;
}

static double decode_fp8_e4m3(uint8_t b, float scale) {
    __nv_fp8_e4m3 f8;
    f8.__x = b;
    return static_cast<double>(static_cast<float>(f8)) * static_cast<double>(scale);
}

static double decode_nvfp4_host(uint8_t byte_val, uint8_t sc_u8, int d) {
    static constexpr double kE2m1[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    const uint8_t nib = (d & 1) ? static_cast<uint8_t>(byte_val >> 4)
                                : static_cast<uint8_t>(byte_val & 0x0Fu);
    __nv_fp8_e4m3 f8;
    const uint8_t sc = sc_u8 & 0x7Fu;
    f8.__x = (sc >= 0x7Fu) ? 0x7Eu : sc;
    return kE2m1[nib] * static_cast<double>(static_cast<float>(f8));
}

static void cpu_ref_masked_attn(
    const std::vector<half>& q,
    const std::vector<half>& k_early,
    const std::vector<half>& v_early,
    const std::vector<uint8_t>& k_tail,
    const std::vector<uint8_t>& v_tail,
    const std::vector<float>& k_sc_f32,
    const std::vector<float>& v_sc_f32,
    const std::vector<uint8_t>& k_sc_u8,
    const std::vector<uint8_t>& v_sc_u8,
    const std::vector<uint8_t>& mask,
    int bsz, int q_len, int kv_len, int n_early,
    int hq, int hkv, int hd, float sm_scale,
    int causal, int q_offset, int tail_mode,
    int sink_len, int window_len,
    std::vector<double>& ref_out,
    std::vector<double>& ref_lse)
{
    ref_out.assign(static_cast<size_t>(bsz) * q_len * hq * hd, 0.0);
    ref_lse.assign(static_cast<size_t>(bsz) * q_len * hq, -std::numeric_limits<double>::infinity());
    const int gqa = hq / hkv;
    const int tail_total = kv_len - n_early;
    const int num_sb = hd >> 4;

    for (int b = 0; b < bsz; ++b) {
        for (int qi = 0; qi < q_len; ++qi) {
            const int attend_len = causal ? std::min(q_offset + qi + 1, kv_len) : kv_len;
            const int sink_end = std::min(sink_len, attend_len);
            const int win_start = (window_len >= attend_len) ? 0 : (attend_len - window_len);
            for (int qh = 0; qh < hq; ++qh) {
                const int kvh = qh / gqa;
                const bool streaming = !mask.empty() && (mask[kvh] != 0u);
                const size_t q_base = (static_cast<size_t>(b) * q_len + qi) * hq * hd + qh * hd;

                std::vector<double> scores;
                std::vector<std::vector<double>> vals;
                for (int t = 0; t < attend_len; ++t) {
                    if (streaming && t >= sink_end && t < win_start) continue;
                    double dot = 0.0;
                    std::vector<double> vrow(hd, 0.0);
                    if (t < n_early) {
                        const size_t off = (static_cast<size_t>(b) * n_early * hkv + static_cast<size_t>(t) * hkv + kvh) * hd;
                        for (int d = 0; d < hd; ++d) {
                            const double qv = static_cast<double>(__half2float(q[q_base + d])) * static_cast<double>(sm_scale);
                            dot += qv * static_cast<double>(__half2float(k_early[off + d]));
                            vrow[d] = static_cast<double>(__half2float(v_early[off + d]));
                        }
                    } else {
                        const int tt = t - n_early;
                        const size_t hidx = (static_cast<size_t>(b) * tail_total + tt) * hkv + kvh;
                        if (tail_mode == 0) {
                            const size_t off = hidx * hd;
                            for (int d = 0; d < hd; ++d) {
                                const double qv = static_cast<double>(__half2float(q[q_base + d])) * static_cast<double>(sm_scale);
                                dot += qv * decode_fp8_e4m3(k_tail[off + d], k_sc_f32[hidx]);
                                vrow[d] = decode_fp8_e4m3(v_tail[off + d], v_sc_f32[hidx]);
                            }
                        } else {
                            const size_t poff = hidx * (hd >> 1);
                            const size_t soff = hidx * num_sb;
                            for (int d = 0; d < hd; ++d) {
                                const double qv = static_cast<double>(__half2float(q[q_base + d])) * static_cast<double>(sm_scale);
                                dot += qv * decode_nvfp4_host(k_tail[poff + (d >> 1)], k_sc_u8[soff + (d >> 4)], d);
                                vrow[d] = decode_nvfp4_host(v_tail[poff + (d >> 1)], v_sc_u8[soff + (d >> 4)], d);
                            }
                        }
                    }
                    scores.push_back(dot);
                    vals.push_back(std::move(vrow));
                }

                const size_t lidx = (static_cast<size_t>(b) * q_len + qi) * hq + qh;
                if (scores.empty()) continue;
                double m = -std::numeric_limits<double>::infinity();
                for (double s : scores) m = std::fmax(m, s);
                double l = 0.0;
                for (size_t i = 0; i < scores.size(); ++i) {
                    const double p = std::exp(scores[i] - m);
                    l += p;
                    for (int d = 0; d < hd; ++d) ref_out[q_base + d] += p * vals[i][d];
                }
                for (int d = 0; d < hd; ++d) ref_out[q_base + d] /= l;
                ref_lse[lidx] = m + std::log(l);
            }
        }
    }
}

struct GpuBufs {
    half* d_q = nullptr;
    half* d_ke = nullptr;
    half* d_ve = nullptr;
    uint8_t* d_kt = nullptr;
    uint8_t* d_vt = nullptr;
    float* d_ks_f32 = nullptr;
    float* d_vs_f32 = nullptr;
    uint8_t* d_ks_u8 = nullptr;
    uint8_t* d_vs_u8 = nullptr;
    uint8_t* d_raw_o = nullptr;
    uint8_t* d_raw_lse = nullptr;
    half* d_o = nullptr;
    float* d_lse = nullptr;
    size_t o_bytes = 0;
    size_t lse_bytes = 0;
};

static void run_masked_gpu(
    const GpuBufs& g, int bsz, int q_len, int kv_len, int n_early,
    int hq, int hkv, int hd, float sm_scale, int causal, int q_offset,
    int tail_mode, const std::vector<uint8_t>& mask, int sink_len, int window_len,
    std::vector<half>& h_o, std::vector<float>& h_lse)
{
    uint8_t* d_mask = nullptr;
    if (!mask.empty()) {
        CUDA_CHECK(cudaMalloc(&d_mask, mask.size()));
        CUDA_CHECK(cudaMemcpy(d_mask, mask.data(), mask.size(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(g.d_raw_o, kCanaryVal, kCanaryBytes + g.o_bytes + kCanaryBytes));
    CUDA_CHECK(cudaMemset(g.d_raw_lse, kCanaryVal, kCanaryBytes + g.lse_bytes + kCanaryBytes));
    // Fill outputs with NaN/0xFF poison to prove writes land.
    CUDA_CHECK(cudaMemset(g.d_o, 0xFF, g.o_bytes));
    CUDA_CHECK(cudaMemset(g.d_lse, 0xFF, g.lse_bytes));

    const void* ksc = (tail_mode == 0) ? static_cast<const void*>(g.d_ks_f32) : static_cast<const void*>(g.d_ks_u8);
    const void* vsc = (tail_mode == 0) ? static_cast<const void*>(g.d_vs_f32) : static_cast<const void*>(g.d_vs_u8);
    es_status_t st = es_attn_hybrid_sink_fp16_tail_q_masked_f16(
        g.d_q, g.d_ke, g.d_ve, g.d_kt, g.d_vt, ksc, vsc, g.d_o, g.d_lse,
        bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset,
        tail_mode, d_mask, sink_len, window_len, nullptr);
    REQUIRE(st == ES_OK, "es_attn_hybrid_sink_fp16_tail_q_masked_f16 returned non-OK");
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> ho_head(kCanaryBytes), ho_tail(kCanaryBytes);
    std::vector<uint8_t> hl_head(kCanaryBytes), hl_tail(kCanaryBytes);
    h_o.resize(g.o_bytes / sizeof(half));
    h_lse.resize(g.lse_bytes / sizeof(float));
    CUDA_CHECK(cudaMemcpy(ho_head.data(), g.d_raw_o, kCanaryBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o.data(), g.d_o, g.o_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ho_tail.data(), g.d_raw_o + kCanaryBytes + g.o_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hl_head.data(), g.d_raw_lse, kCanaryBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lse.data(), g.d_lse, g.lse_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hl_tail.data(), g.d_raw_lse + kCanaryBytes + g.lse_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < kCanaryBytes; ++i) {
        REQUIRE(ho_head[i] == kCanaryVal && ho_tail[i] == kCanaryVal, "out 256B canary corrupted");
        REQUIRE(hl_head[i] == kCanaryVal && hl_tail[i] == kCanaryVal, "lse 256B canary corrupted");
    }
    if (d_mask) CUDA_CHECK(cudaFree(d_mask));
}

static void check_parity(
    const char* label,
    const std::vector<half>& got_o,
    const std::vector<float>& got_lse,
    const std::vector<double>& ref_o,
    const std::vector<double>& ref_lse,
    bool allow_empty_lse)
{
    double max_o = 0.0;
    double max_l = 0.0;
    bool any_nz = false;
    for (size_t i = 0; i < ref_o.size(); ++i) {
        const double v = static_cast<double>(__half2float(got_o[i]));
        REQUIRE(std::isfinite(v), "output NaN/Inf");
        if (std::fabs(v) > 1e-6) any_nz = true;
        max_o = std::fmax(max_o, std::fabs(v - ref_o[i]));
    }
    for (size_t i = 0; i < ref_lse.size(); ++i) {
        if (allow_empty_lse && std::isinf(ref_lse[i]) && ref_lse[i] < 0) {
            REQUIRE(std::isinf(got_lse[i]) && got_lse[i] < 0, "expected -inf LSE");
        } else {
            REQUIRE(std::isfinite(got_lse[i]), "LSE NaN/Inf");
            max_l = std::fmax(max_l, std::fabs(static_cast<double>(got_lse[i]) - ref_lse[i]));
        }
    }
    if (!allow_empty_lse) REQUIRE(any_nz, "all-zero output");
    if (max_o > 5e-3 || max_l > 5e-3) {
        std::fprintf(stderr, "MISMATCH %s: max_out_err=%.6f max_lse_err=%.6f\n", label, max_o, max_l);
    }
    REQUIRE(max_o <= 5e-3, "output parity exceeded 5e-3");
    REQUIRE(max_l <= 5e-3, "LSE parity exceeded 5e-3");
    std::printf("  PASS %s: max_out_err=%.6f max_lse_err=%.6f\n", label, max_o, max_l);
}

static void run_mode_suite(int tail_mode) {
    const int bsz = 1, q_len = 3, kv_len = 16, n_early = 3;
    const int hq = 8, hkv = 4, hd = 128;
    const int causal = 1, q_offset = 13;
    const int sink_len = 2, window_len = 4;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int tail_total = kv_len - n_early;
    const int num_sb = hd >> 4;
    uint32_t seed = (tail_mode == 0) ? 0x24681357u : 0x13572468u;

    std::vector<half> q(bsz * q_len * hq * hd);
    std::vector<half> ke(bsz * n_early * hkv * hd);
    std::vector<half> ve(bsz * n_early * hkv * hd);
    for (auto& v : q) v = __float2half_rn(lcg_f(seed, 0.8f));
    for (auto& v : ke) v = __float2half_rn(lcg_f(seed, 0.8f));
    for (auto& v : ve) v = __float2half_rn(lcg_f(seed, 0.8f));

    std::vector<uint8_t> kt, vt, ks_u8, vs_u8;
    std::vector<float> ks_f32, vs_f32;
    const uint8_t fp8_vals[6] = {0x34, 0x38, 0x3C, 0xB4, 0xB8, 0xBC};
    if (tail_mode == 0) {
        kt.resize(bsz * tail_total * hkv * hd);
        vt.resize(bsz * tail_total * hkv * hd);
        ks_f32.resize(bsz * tail_total * hkv, 0.125f);
        vs_f32.resize(bsz * tail_total * hkv, 0.25f);
        for (size_t i = 0; i < kt.size(); ++i) {
            kt[i] = fp8_vals[lcg(seed) % 6];
            vt[i] = fp8_vals[lcg(seed) % 6];
        }
        // Amplify middle-tail tokens [n_early..10) so streaming vs full-tail diverge strongly.
        for (int tt = 0; tt < 7; ++tt) {
            for (int kvh = 0; kvh < hkv; ++kvh) {
                ks_f32[tt * hkv + kvh] = 1.5f;
                vs_f32[tt * hkv + kvh] = 2.0f;
            }
        }
    } else {
        kt.resize(bsz * tail_total * hkv * (hd >> 1));
        vt.resize(bsz * tail_total * hkv * (hd >> 1));
        ks_u8.resize(bsz * tail_total * hkv * num_sb, 0x30u);
        vs_u8.resize(bsz * tail_total * hkv * num_sb, 0x38u);
        for (size_t i = 0; i < kt.size(); ++i) {
            kt[i] = static_cast<uint8_t>((lcg(seed) & 0xFFu));
            vt[i] = static_cast<uint8_t>((lcg(seed) & 0xFFu));
        }
        for (int tt = 0; tt < 7; ++tt) {
            for (int kvh = 0; kvh < hkv; ++kvh) {
                for (int sb = 0; sb < num_sb; ++sb) {
                    ks_u8[(tt * hkv + kvh) * num_sb + sb] = 0x3Eu;
                    vs_u8[(tt * hkv + kvh) * num_sb + sb] = 0x3Cu;
                }
            }
        }
    }

    GpuBufs g;
    g.o_bytes = q.size() * sizeof(half);
    g.lse_bytes = static_cast<size_t>(bsz) * q_len * hq * sizeof(float);
    CUDA_CHECK(cudaMalloc(&g.d_q, q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&g.d_ke, ke.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&g.d_ve, ve.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&g.d_kt, kt.size()));
    CUDA_CHECK(cudaMalloc(&g.d_vt, vt.size()));
    CUDA_CHECK(cudaMemcpy(g.d_q, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.d_ke, ke.data(), ke.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.d_ve, ve.data(), ve.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.d_kt, kt.data(), kt.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.d_vt, vt.data(), vt.size(), cudaMemcpyHostToDevice));
    if (tail_mode == 0) {
        CUDA_CHECK(cudaMalloc(&g.d_ks_f32, ks_f32.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g.d_vs_f32, vs_f32.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(g.d_ks_f32, ks_f32.data(), ks_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(g.d_vs_f32, vs_f32.data(), vs_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&g.d_ks_u8, ks_u8.size()));
        CUDA_CHECK(cudaMalloc(&g.d_vs_u8, vs_u8.size()));
        CUDA_CHECK(cudaMemcpy(g.d_ks_u8, ks_u8.data(), ks_u8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(g.d_vs_u8, vs_u8.data(), vs_u8.size(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&g.d_raw_o, kCanaryBytes + g.o_bytes + kCanaryBytes));
    CUDA_CHECK(cudaMalloc(&g.d_raw_lse, kCanaryBytes + g.lse_bytes + kCanaryBytes));
    g.d_o = reinterpret_cast<half*>(g.d_raw_o + kCanaryBytes);
    g.d_lse = reinterpret_cast<float*>(g.d_raw_lse + kCanaryBytes);

    // 1. Mixed mask: Hkv=4 (2 streaming heads, 2 full-tail heads).
    const std::vector<uint8_t> mask = {1u, 0u, 1u, 0u};
    std::vector<half> got_o;
    std::vector<float> got_lse;
    std::vector<double> ref_o, ref_lse;
    run_masked_gpu(g, bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset, tail_mode, mask, sink_len, window_len, got_o, got_lse);
    cpu_ref_masked_attn(q, ke, ve, kt, vt, ks_f32, vs_f32, ks_u8, vs_u8, mask, bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset, tail_mode, sink_len, window_len, ref_o, ref_lse);
    check_parity(tail_mode == 0 ? "fp8_mixed_hkv4" : "nvfp4_mixed_hkv4", got_o, got_lse, ref_o, ref_lse, false);

    // 2. Real GPU sabotage: invert mask -> must diverge > 1e-2 vs oracle.
    const std::vector<uint8_t> inv_mask = {0u, 1u, 0u, 1u};
    std::vector<half> sab_o;
    std::vector<float> sab_lse;
    run_masked_gpu(g, bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset, tail_mode, inv_mask, sink_len, window_len, sab_o, sab_lse);
    double max_sab = 0.0;
    for (size_t i = 0; i < ref_o.size(); ++i) {
        max_sab = std::fmax(max_sab, std::fabs(static_cast<double>(__half2float(sab_o[i])) - ref_o[i]));
    }
    REQUIRE(max_sab > 1e-2, "inverted mask sabotage must diverge > 1e-2");
    std::printf("  PASS %s: inverted-mask sabotage max_diff=%.4f > 0.01\n",
                tail_mode == 0 ? "fp8_sabotage" : "nvfp4_sabotage", max_sab);

    // 3. Backward compatibility: legacy entrypoint == masked entrypoint with NULL mask.
    std::vector<half> null_o;
    std::vector<float> null_lse;
    run_masked_gpu(g, bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset, tail_mode, {}, sink_len, window_len, null_o, null_lse);
    std::vector<half> leg_o(q.size());
    std::vector<float> leg_lse(bsz * q_len * hq);
    CUDA_CHECK(cudaMemset(g.d_o, 0xFF, g.o_bytes));
    CUDA_CHECK(cudaMemset(g.d_lse, 0xFF, g.lse_bytes));
    const void* ksc = (tail_mode == 0) ? static_cast<const void*>(g.d_ks_f32) : static_cast<const void*>(g.d_ks_u8);
    const void* vsc = (tail_mode == 0) ? static_cast<const void*>(g.d_vs_f32) : static_cast<const void*>(g.d_vs_u8);
    REQUIRE(es_attn_hybrid_sink_fp16_tail_q_f16(
                g.d_q, g.d_ke, g.d_ve, g.d_kt, g.d_vt, ksc, vsc, g.d_o, g.d_lse,
                bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset,
                tail_mode, nullptr) == ES_OK,
            "legacy entrypoint failed");
    CUDA_CHECK(cudaMemcpy(leg_o.data(), g.d_o, g.o_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(leg_lse.data(), g.d_lse, g.lse_bytes, cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(leg_o.data(), null_o.data(), g.o_bytes) == 0, "legacy out != NULL-mask out");
    REQUIRE(std::memcmp(leg_lse.data(), null_lse.data(), g.lse_bytes) == 0, "legacy lse != NULL-mask lse");

    // 4. Edge windows: sink-only, ring-only, overlap, and empty (0,0).
    for (auto sw : std::vector<std::pair<int, int>>{{2, 0}, {0, 4}, {10, 10}, {0, 0}}) {
        const std::vector<uint8_t> all_stream = {1u, 1u, 1u, 1u};
        run_masked_gpu(g, bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset, tail_mode, all_stream, sw.first, sw.second, got_o, got_lse);
        cpu_ref_masked_attn(q, ke, ve, kt, vt, ks_f32, vs_f32, ks_u8, vs_u8, all_stream, bsz, q_len, kv_len, n_early, hq, hkv, hd, sm_scale, causal, q_offset, tail_mode, sw.first, sw.second, ref_o, ref_lse);
        check_parity(tail_mode == 0 ? "fp8_edge_window" : "nvfp4_edge_window", got_o, got_lse, ref_o, ref_lse, sw.first == 0 && sw.second == 0);
    }

    CUDA_CHECK(cudaFree(g.d_raw_lse));
    CUDA_CHECK(cudaFree(g.d_raw_o));
    if (g.d_ks_f32) CUDA_CHECK(cudaFree(g.d_ks_f32));
    if (g.d_vs_f32) CUDA_CHECK(cudaFree(g.d_vs_f32));
    if (g.d_ks_u8) CUDA_CHECK(cudaFree(g.d_ks_u8));
    if (g.d_vs_u8) CUDA_CHECK(cudaFree(g.d_vs_u8));
    CUDA_CHECK(cudaFree(g.d_vt));
    CUDA_CHECK(cudaFree(g.d_kt));
    CUDA_CHECK(cudaFree(g.d_ve));
    CUDA_CHECK(cudaFree(g.d_ke));
    CUDA_CHECK(cudaFree(g.d_q));
}

}  // namespace

int main() {
    uint8_t dummy_b = 0;
    REQUIRE(es_attn_hybrid_sink_fp16_tail_q_masked_f16(&dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, nullptr, 1, 1, 4, 2, 4, 4, 128, 0.1f, 1, 3, 0, nullptr, -1, 2, nullptr) == ES_ERR_INVALID_ARG, "sink_len<0");
    REQUIRE(es_attn_hybrid_sink_fp16_tail_q_masked_f16(&dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, nullptr, 1, 1, 4, 2, 4, 4, 128, 0.1f, 1, 3, 0, nullptr, 2, -1, nullptr) == ES_ERR_INVALID_ARG, "window_len<0");
    REQUIRE(es_attn_hybrid_sink_fp16_tail_q_masked_f16(&dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, &dummy_b, nullptr, 1, 1, 4, 2, 4, 0, 128, 0.1f, 1, 3, 0, nullptr, 2, 2, nullptr) == ES_ERR_INVALID_ARG, "num_kv_heads<=0");
    run_mode_suite(0);
    run_mode_suite(1);
    std::printf("PASS test_kv_head_ring_mask: FP8 + NVFP4 Hkv=4 ring masking proofs passed\n");
    return 0;
}
