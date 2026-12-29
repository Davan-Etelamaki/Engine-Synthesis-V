// Scope: GPU proof for 132 B/key certified INT8 screening, 72 B/row NVFP4 keys,
//   76 B/row 2-level NVFP4_SCALED quiet-V rows, V_PAD=18 bank-free stride,
//   max_w <= 1e-7 V-load skip bound vs FP64 oracle, SPEC_QT=8 Split-K partition,
//   and stream-keyed scratch isolation.
// Targets: kernels/cuda/kv/kv_cert_screen_internal.cuh.
// Invariants: 0 certified bound violations, 0x7F/0xFF UE4M3 clamped to 0.0f,
//   quiet-V preserved, V-skip error < 2e-6, disjoint power-of-2 Split-K, OOB canary intact.
#include "kv/index_photon/kv_cert_screen_internal.cuh"
#include "test_common.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

__global__ void test_cert_encode_score_kernel(
    const half* k_f16,
    const float* q_f32,
    es_kv_cert::CertInt8Key128* recs,
    double* out_lo,
    double* out_hi,
    int32_t n_keys)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (idx >= n_keys) return;
    es_kv_cert::cert_int8_encode_128(k_f16 + static_cast<size_t>(idx) * es_kv_cert::kCertDim, recs + idx);
    es_kv_cert::cert_int8_score_bounds_128(q_f32, recs + idx, out_lo + idx, out_hi + idx);
}

__global__ void test_cert_score_only_kernel(
    const float* q_f32,
    const es_kv_cert::CertInt8Key128* rec,
    double* out_lo,
    double* out_hi)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    es_kv_cert::cert_int8_score_bounds_128(q_f32, rec, out_lo, out_hi);
}

__global__ void test_nvfp4_layouts_kernel(
    const float* src_key,
    const float* src_quiet_v,
    es_kv_cert::Nvfp4Key128* key_rec,
    es_kv_cert::Nvfp4ScaledRow128* v_rec,
    float* out_key,
    float* out_v,
    float* out_nan_guard)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    es_kv_cert::nvfp4_key_encode_128(src_key, key_rec);
    es_kv_cert::nvfp4_key_decode_128(key_rec, out_key);
    es_kv_cert::nvfp4_scaled_encode_128(src_quiet_v, v_rec);
    es_kv_cert::nvfp4_scaled_decode_128(v_rec, out_v);
    out_nan_guard[0] = es_kv_cert::nvfp4_ue4m3_safe_f32(0x7Fu);
    out_nan_guard[1] = es_kv_cert::nvfp4_ue4m3_safe_f32(0xFFu);
}

__global__ void test_spec_splitk_and_vskip_kernel(
    int32_t* out_owner_counts,
    int32_t* out_nonpow2_reject,
    float* out_v_full,
    float* out_v_skip,
    const float* logits,
    const float* vals,
    int32_t n_toks)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int32_t b = 0; b < 64; ++b) {
        int32_t owners = 0;
        for (int32_t s = 0; s < 4; ++s) {
            if (es_kv_cert::spec_splitk_owns_block(b, s, 4)) ++owners;
        }
        out_owner_counts[b] = owners;
    }
    *out_nonpow2_reject = es_kv_cert::spec_splitk_owns_block(0, 0, 3) ? 0 : 1;

    float m = -1e30f;
    for (int32_t i = 0; i < n_toks; ++i) m = fmaxf(m, logits[i]);
    double num_full = 0.0, den_full = 0.0, num_skip = 0.0, den_skip = 0.0;
    for (int32_t i = 0; i < n_toks; ++i) {
        const float diff = logits[i] - m;
        const double w = exp(static_cast<double>(diff));
        num_full += w * static_cast<double>(vals[i]);
        den_full += w;
        if (!es_kv_cert::should_skip_v_load(diff)) {
            num_skip += w * static_cast<double>(vals[i]);
            den_skip += w;
        }
    }
    *out_v_full = static_cast<float>(num_full / den_full);
    *out_v_skip = static_cast<float>(num_skip / den_skip);
}

}  // namespace

int main() {
    cudaStream_t s1 = nullptr, s2 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));

    // 1. 132 B/key certified INT8 bounds test (0 violations, NaN poison + 256 B OOB canary + roofline + sabotage).
    constexpr int32_t kN = 256;
    constexpr int32_t kCanaryElems = 32;  // 32 * 8 B = 256 B head and tail OOB canary
    constexpr double kCanaryD = -987654.25;
    Xorshift32 rng(0x42B128u);
    std::vector<half> h_k(kN * es_kv_cert::kCertDim);
    std::vector<float> h_q(es_kv_cert::kCertDim);
    fill_rand_f16(h_k, rng, -2.5f, 2.5f);
    fill_rand_f32(h_q, rng, -1.5f, 1.5f);

    half* d_k = nullptr;
    float* d_q = nullptr;
    es_kv_cert::CertInt8Key128* d_recs = nullptr;
    double *d_lo = nullptr, *d_hi = nullptr;
    const int32_t kBufElems = kN + 2 * kCanaryElems;
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_recs, kN * sizeof(es_kv_cert::CertInt8Key128)));
    CUDA_CHECK(cudaMalloc(&d_lo, kBufElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_hi, kBufElems * sizeof(double)));
    std::vector<double> h_poison_d(kBufElems, NAN);
    for (int32_t c = 0; c < kCanaryElems; ++c) {
        h_poison_d[c] = kCanaryD;
        h_poison_d[kCanaryElems + kN + c] = kCanaryD;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_lo, h_poison_d.data(), kBufElems * sizeof(double), cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaMemcpyAsync(d_hi, h_poison_d.data(), kBufElems * sizeof(double), cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s1));
    cudaEvent_t ev_cert_start = nullptr;
    cudaEvent_t ev_cert_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_cert_start));
    CUDA_CHECK(cudaEventCreate(&ev_cert_stop));
    CUDA_CHECK(cudaEventRecord(ev_cert_start, s1));
    test_cert_encode_score_kernel<<<(kN + 63) / 64, 64, 0, s1>>>(
        d_k, d_q, d_recs, d_lo + kCanaryElems, d_hi + kCanaryElems, kN);
    CUDA_CHECK(cudaEventRecord(ev_cert_stop, s1));
    std::vector<double> h_lo(kBufElems), h_hi(kBufElems);
    CUDA_CHECK(cudaMemcpyAsync(h_lo.data(), d_lo, kBufElems * sizeof(double), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaMemcpyAsync(h_hi.data(), d_hi, kBufElems * sizeof(double), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    float cert_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&cert_ms, ev_cert_start, ev_cert_stop));
    double cert_bytes = static_cast<double>(kN) * (
        static_cast<double>(es_kv_cert::kCertDim) * sizeof(half) +
        sizeof(es_kv_cert::CertInt8Key128) + 2.0 * sizeof(double));
    double cert_gbps = (cert_ms > 0.0f) ? (cert_bytes / (static_cast<double>(cert_ms) * 1.0e6)) : 0.0;
    CUDA_CHECK(cudaEventDestroy(ev_cert_start));
    CUDA_CHECK(cudaEventDestroy(ev_cert_stop));

    int violations = 0;
    int32_t best_i = 0;
    double best_abs = -1.0;
    double best_exact = 0.0;
    for (int32_t i = 0; i < kN; ++i) {
        double exact = 0.0;
        for (int32_t d = 0; d < es_kv_cert::kCertDim; ++d) {
            exact += static_cast<double>(h_q[d]) * static_cast<double>(f16_to_f32(h_k[i * es_kv_cert::kCertDim + d]));
        }
        if (std::fabs(exact) > best_abs) {
            best_abs = std::fabs(exact);
            best_i = i;
            best_exact = exact;
        }
        const double lo_v = h_lo[kCanaryElems + i];
        const double hi_v = h_hi[kCanaryElems + i];
        if (!std::isfinite(lo_v) || !std::isfinite(hi_v) || exact < lo_v || exact > hi_v) {
            ++violations;
        }
    }
    bool canary_ok = true;
    for (int32_t c = 0; c < kCanaryElems; ++c) {
        if (h_lo[c] != kCanaryD || h_lo[kCanaryElems + kN + c] != kCanaryD ||
            h_hi[c] != kCanaryD || h_hi[kCanaryElems + kN + c] != kCanaryD) {
            canary_ok = false;
        }
    }
    // Sabotage negative control: negate quantized key codes & zero residual norm on GPU.
    es_kv_cert::CertInt8Key128 h_rec_sab{};
    CUDA_CHECK(cudaMemcpy(&h_rec_sab, d_recs + best_i, sizeof(h_rec_sab), cudaMemcpyDeviceToHost));
    for (int32_t d = 0; d < es_kv_cert::kCertDim; ++d) {
        h_rec_sab.codes[d] = static_cast<int8_t>(-h_rec_sab.codes[d]);
    }
    h_rec_sab.rho_f16_bits = 0;
    CUDA_CHECK(cudaMemcpy(d_recs + best_i, &h_rec_sab, sizeof(h_rec_sab), cudaMemcpyHostToDevice));
    test_cert_score_only_kernel<<<1, 1, 0, s1>>>(d_q, d_recs + best_i, d_lo + 1, d_hi + 1);
    double sab_lo = 0.0;
    double sab_hi = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&sab_lo, d_lo + 1, sizeof(double), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaMemcpyAsync(&sab_hi, d_hi + 1, sizeof(double), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    bool sabotage_caught = (best_exact < sab_lo || best_exact > sab_hi);
    bool ok_cert = (sizeof(es_kv_cert::CertInt8Key128) == 132) &&
                   (violations == 0) && canary_ok && sabotage_caught;
    std::printf("[%s] cert_int8_132B violations=%d/%d sizeof=%zu canary=%d sabotage=%d roofline_ms=%.4f roofline_gbps=%.2f\n",
                ok_cert ? "PASS" : "FAIL", violations, kN, sizeof(es_kv_cert::CertInt8Key128),
                canary_ok ? 1 : 0, sabotage_caught ? 1 : 0, cert_ms, cert_gbps);

    // 2. 72 B/row NVFP4 key + 76 B/row NVFP4_SCALED quiet-V + 0x7F/0xFF NaN clamp test.
    std::vector<float> h_src_k(es_kv_cert::kCertDim), h_src_v(es_kv_cert::kCertDim);
    fill_rand_f32(h_src_k, rng, -2.0f, 2.0f);
    fill_rand_f32(h_src_v, rng, -1e-4f, 1e-4f);  // quiet V head range
    float *d_sk = nullptr, *d_sv = nullptr, *d_ok = nullptr, *d_ov = nullptr, *d_ng = nullptr;
    es_kv_cert::Nvfp4Key128* d_kr = nullptr;
    es_kv_cert::Nvfp4ScaledRow128* d_vr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sk, es_kv_cert::kCertDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sv, es_kv_cert::kCertDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ok, es_kv_cert::kCertDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ov, es_kv_cert::kCertDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ng, 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kr, sizeof(es_kv_cert::Nvfp4Key128)));
    CUDA_CHECK(cudaMalloc(&d_vr, sizeof(es_kv_cert::Nvfp4ScaledRow128)));
    CUDA_CHECK(cudaMemcpyAsync(d_sk, h_src_k.data(), h_src_k.size() * sizeof(float), cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaMemcpyAsync(d_sv, h_src_v.data(), h_src_v.size() * sizeof(float), cudaMemcpyHostToDevice, s1));
    test_nvfp4_layouts_kernel<<<1, 1, 0, s1>>>(d_sk, d_sv, d_kr, d_vr, d_ok, d_ov, d_ng);
    std::vector<float> h_ok(es_kv_cert::kCertDim), h_ov(es_kv_cert::kCertDim);
    float h_ng[2] = {-1.0f, -1.0f};
    CUDA_CHECK(cudaMemcpyAsync(h_ok.data(), d_ok, h_ok.size() * sizeof(float), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaMemcpyAsync(h_ov.data(), d_ov, h_ov.size() * sizeof(float), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaMemcpyAsync(h_ng, d_ng, sizeof(h_ng), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    double ek_num = 0.0, ek_den = 0.0, ev_num = 0.0, ev_den = 0.0;
    for (int32_t d = 0; d < es_kv_cert::kCertDim; ++d) {
        double dk = static_cast<double>(h_ok[d]) - static_cast<double>(h_src_k[d]);
        double dv = static_cast<double>(h_ov[d]) - static_cast<double>(h_src_v[d]);
        ek_num += dk * dk;
        ek_den += static_cast<double>(h_src_k[d]) * static_cast<double>(h_src_k[d]);
        ev_num += dv * dv;
        ev_den += static_cast<double>(h_src_v[d]) * static_cast<double>(h_src_v[d]);
    }
    double rel_k = std::sqrt(ek_num / (ek_den + 1e-24));
    double rel_v = std::sqrt(ev_num / (ev_den + 1e-24));
    bool ok_fp4 = (sizeof(es_kv_cert::Nvfp4Key128) == 72) &&
                  (sizeof(es_kv_cert::Nvfp4ScaledRow128) == 76) &&
                  (rel_k < 0.15) && (rel_v < 0.15) &&
                  (h_ng[0] == 0.0f) && (h_ng[1] == 0.0f);
    std::printf("[%s] nvfp4_72B_76B rel_k=%.4f rel_quiet_v=%.4f nan_guard=[%.1f,%.1f]\n",
                ok_fp4 ? "PASS" : "FAIL", rel_k, rel_v, h_ng[0], h_ng[1]);

    // 3. SPEC_QT=8 Split-K partition + V_PAD=18 + max_w<=1e-7 V-skip + stream scratch isolation.
    const int32_t n_toks = 16;
    std::vector<float> h_logits(n_toks, -20.0f), h_vals(n_toks, 1.0f);
    h_logits[0] = 0.0f;
    h_vals[0] = 2.0f;
    h_logits[1] = -1.0f;
    h_vals[1] = 3.0f;
    for (int32_t i = 2; i < n_toks; ++i) h_vals[i] = 10.0f;

    int32_t *d_own = nullptr, *d_np2 = nullptr;
    float *d_lg = nullptr, *d_vl = nullptr, *d_vf = nullptr, *d_vs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_own, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_np2, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_lg, n_toks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vl, n_toks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vf, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vs, sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_lg, h_logits.data(), n_toks * sizeof(float), cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaMemcpyAsync(d_vl, h_vals.data(), n_toks * sizeof(float), cudaMemcpyHostToDevice, s1));
    test_spec_splitk_and_vskip_kernel<<<1, 1, 0, s1>>>(d_own, d_np2, d_vf, d_vs, d_lg, d_vl, n_toks);
    int32_t h_own[64] = {}, h_np2 = 0;
    float h_vf = 0.0f, h_vs = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(h_own, d_own, sizeof(h_own), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaMemcpyAsync(&h_np2, d_np2, sizeof(h_np2), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaMemcpyAsync(&h_vf, d_vf, sizeof(h_vf), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaMemcpyAsync(&h_vs, d_vs, sizeof(h_vs), cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    bool disjoint = true;
    for (int32_t b = 0; b < 64; ++b) {
        if (h_own[b] != 1) disjoint = false;
    }
    float v_err = std::fabs(h_vf - h_vs);
    float* scr1 = es_kv_cert::acquire_spec_splitk_scratch(256, s1);
    float* scr2 = es_kv_cert::acquire_spec_splitk_scratch(256, s2);
    int32_t stride_128 = es_kv_cert::v_smem_stride_bf16(128);
    bool ok_spec = disjoint && (h_np2 == 1) && (v_err < 2e-6f) &&
                   (stride_128 == 146) && (scr1 != nullptr) && (scr2 != nullptr) && (scr1 != scr2);
    std::printf("[%s] spec_splitk_vskip_vpad disjoint=%d np2_rej=%d v_err=%.3e stride=%d scr_iso=%d\n",
                ok_spec ? "PASS" : "FAIL", disjoint ? 1 : 0, h_np2, v_err, stride_128,
                (scr1 != nullptr && scr2 != nullptr && scr1 != scr2) ? 1 : 0);

    es_internal::es_run_stream_cleanups(s1);
    es_internal::es_run_stream_cleanups(s2);
    CUDA_CHECK(cudaFree(d_own));
    CUDA_CHECK(cudaFree(d_np2));
    CUDA_CHECK(cudaFree(d_lg));
    CUDA_CHECK(cudaFree(d_vl));
    CUDA_CHECK(cudaFree(d_vf));
    CUDA_CHECK(cudaFree(d_vs));
    CUDA_CHECK(cudaFree(d_sk));
    CUDA_CHECK(cudaFree(d_sv));
    CUDA_CHECK(cudaFree(d_ok));
    CUDA_CHECK(cudaFree(d_ov));
    CUDA_CHECK(cudaFree(d_ng));
    CUDA_CHECK(cudaFree(d_kr));
    CUDA_CHECK(cudaFree(d_vr));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_recs));
    CUDA_CHECK(cudaFree(d_lo));
    CUDA_CHECK(cudaFree(d_hi));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaStreamDestroy(s2));
    return (ok_cert && ok_fp4 && ok_spec) ? 0 : 1;
}
