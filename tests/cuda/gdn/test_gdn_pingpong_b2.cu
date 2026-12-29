// Scope: GPU proof for 2x-SM split ping-pong GDN B=2 recurrent state step
//   vs two sequential B=1 oracle runs (same canonical scalar step helper).
// Targets: kernels/cuda/gdn/gdn_pingpong_b2_internal.cuh.
// Invariants: B=2 ping-pong matches sequential B=1 (y0, y1, M1, M2) to < 1e-6,
//   done_flags == 2 per head, NaN poison + OOB canary preserved, stream scratch isolated.
#include "gdn/core/gdn_pingpong_b2_internal.cuh"
#include "test_common.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

__global__ void test_gdn_b1_seq_kernel(
    const float* src_m,
    float* dst_m,
    const float* q,
    const float* k,
    const float* v,
    const float* decay,
    const float* beta,
    float* out_y,
    int32_t num_heads,
    int32_t dim)
{
    extern __shared__ float sh_s[];
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t v_col = static_cast<int32_t>(threadIdx.x);
    if (h >= num_heads || v_col >= dim) return;
    const size_t col_off = (static_cast<size_t>(h) * dim + v_col) * dim;
    const size_t vec_off = static_cast<size_t>(h) * dim;
    float* s_col = sh_s + static_cast<size_t>(v_col) * dim;
    for (int32_t i = 0; i < dim; ++i) s_col[i] = src_m[col_off + i];
    out_y[vec_off + v_col] = es_gdn_pp::gdn_pp_step_1tok(
        s_col, q + vec_off, k + vec_off, v[vec_off + v_col], decay[h], beta[h], dim);
    for (int32_t i = 0; i < dim; ++i) dst_m[col_off + i] = s_col[i];
}

__global__ void test_gdn_b2_pingpong_kernel(
    const float* src_m0,
    float* dst_m1,
    float* dst_m2,
    const float* q0,
    const float* k0,
    const float* v0,
    const float* q1,
    const float* k1,
    const float* v1,
    const float* decay0,
    const float* beta0,
    const float* decay1,
    const float* beta1,
    float* out_y0,
    float* out_y1,
    int32_t* done_flags,
    int32_t num_heads,
    int32_t dim)
{
    es_gdn_pp::gdn_pp_b2_cta_body(
        src_m0, dst_m1, dst_m2, q0, k0, v0, q1, k1, v1,
        decay0, beta0, decay1, beta1, out_y0, out_y1, done_flags,
        num_heads, dim,
        static_cast<int32_t>(blockIdx.x),
        static_cast<int32_t>(blockIdx.y),
        static_cast<int32_t>(threadIdx.x));
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, size_t off, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[off + i] - b[i]);
        if (!std::isfinite(d)) return INFINITY;
        if (d > m) m = d;
    }
    return m;
}

}  // namespace

int main() {
    constexpr int32_t kH = 4;
    constexpr int32_t kD = 64;
    constexpr size_t kStateN = static_cast<size_t>(kH) * kD * kD;
    constexpr size_t kVecN = static_cast<size_t>(kH) * kD;
    constexpr float kCanary = -123456.75f;

    Xorshift32 rng(0x43AB2u);
    std::vector<float> h_m0(kStateN), h_q0(kVecN), h_k0(kVecN), h_v0(kVecN);
    std::vector<float> h_q1(kVecN), h_k1(kVecN), h_v1(kVecN);
    std::vector<float> h_dec0(kH), h_beta0(kH), h_dec1(kH), h_beta1(kH);
    fill_rand_f32(h_m0, rng, -0.5f, 0.5f);
    fill_rand_f32(h_q0, rng, -0.3f, 0.3f);
    fill_rand_f32(h_k0, rng, -0.2f, 0.2f);
    fill_rand_f32(h_v0, rng, -0.5f, 0.5f);
    fill_rand_f32(h_q1, rng, -0.3f, 0.3f);
    fill_rand_f32(h_k1, rng, -0.2f, 0.2f);
    fill_rand_f32(h_v1, rng, -0.5f, 0.5f);
    fill_rand_f32(h_dec0, rng, 0.85f, 0.99f);
    fill_rand_f32(h_beta0, rng, 0.05f, 0.35f);
    fill_rand_f32(h_dec1, rng, 0.85f, 0.99f);
    fill_rand_f32(h_beta1, rng, 0.05f, 0.35f);

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int32_t* d_done = es_gdn_pp::acquire_pingpong_done_scratch(kH, s);
    CUDA_CHECK(cudaMemsetAsync(d_done, 0, kH * sizeof(int32_t), s));

    float *d_m0, *d_ref_m1, *d_ref_m2, *d_pp_m1, *d_pp_m2;
    float *d_q0, *d_k0, *d_v0, *d_q1, *d_k1, *d_v1;
    float *d_d0, *d_b0, *d_d1, *d_b1;
    float *d_ref_y0, *d_ref_y1, *d_pp_y0, *d_pp_y1;
    CUDA_CHECK(cudaMalloc(&d_m0, kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_m1, kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_m2, kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pp_m1, (kStateN + 2) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pp_m2, (kStateN + 2) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q0, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k0, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v0, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k1, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v1, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d0, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b0, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d1, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b1, kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_y0, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_y1, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pp_y0, kVecN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pp_y1, kVecN * sizeof(float)));

    std::vector<float> h_poison(kStateN + 2, NAN);
    h_poison[0] = kCanary;
    h_poison[kStateN + 1] = kCanary;
    CUDA_CHECK(cudaMemcpyAsync(d_m0, h_m0.data(), kStateN * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_pp_m1, h_poison.data(), (kStateN + 2) * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_pp_m2, h_poison.data(), (kStateN + 2) * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_q0, h_q0.data(), kVecN * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_k0, h_k0.data(), kVecN * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_v0, h_v0.data(), kVecN * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_q1, h_q1.data(), kVecN * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_k1, h_k1.data(), kVecN * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_v1, h_v1.data(), kVecN * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_d0, h_dec0.data(), kH * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_b0, h_beta0.data(), kH * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_d1, h_dec1.data(), kH * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_b1, h_beta1.data(), kH * sizeof(float), cudaMemcpyHostToDevice, s));

    // Reference: 2 sequential B=1 launches.
    const size_t smem_b1 = static_cast<size_t>(kD) * kD * sizeof(float);
    test_gdn_b1_seq_kernel<<<kH, kD, smem_b1, s>>>(d_m0, d_ref_m1, d_q0, d_k0, d_v0, d_d0, d_b0, d_ref_y0, kH, kD);
    test_gdn_b1_seq_kernel<<<kH, kD, smem_b1, s>>>(d_ref_m1, d_ref_m2, d_q1, d_k1, d_v1, d_d1, d_b1, d_ref_y1, kH, kD);

    // Ping-pong B=2: 2x-SM split along V (grid = (kH, 2), block = kD/2) + CUDA event roofline.
    const size_t smem_b2 = static_cast<size_t>(kD / 2) * kD * sizeof(float);
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start, s));
    test_gdn_b2_pingpong_kernel<<<dim3(kH, 2), kD / 2, smem_b2, s>>>(
        d_m0, d_pp_m1 + 1, d_pp_m2 + 1, d_q0, d_k0, d_v0, d_q1, d_k1, d_v1,
        d_d0, d_b0, d_d1, d_b1, d_pp_y0, d_pp_y1, d_done, kH, kD);
    CUDA_CHECK(cudaEventRecord(ev_stop, s));

    std::vector<float> ref_m1(kStateN), ref_m2(kStateN), pp_m1(kStateN + 2), pp_m2(kStateN + 2);
    std::vector<float> ref_y0(kVecN), ref_y1(kVecN), pp_y0(kVecN), pp_y1(kVecN);
    std::vector<int32_t> h_done(kH, 0);
    CUDA_CHECK(cudaMemcpyAsync(ref_m1.data(), d_ref_m1, kStateN * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(ref_m2.data(), d_ref_m2, kStateN * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(pp_m1.data(), d_pp_m1, (kStateN + 2) * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(pp_m2.data(), d_pp_m2, (kStateN + 2) * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(ref_y0.data(), d_ref_y0, kVecN * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(ref_y1.data(), d_ref_y1, kVecN * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(pp_y0.data(), d_pp_y0, kVecN * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(pp_y1.data(), d_pp_y1, kVecN * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_done.data(), d_done, kH * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    float pp_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&pp_ms, ev_start, ev_stop));
    double pp_bytes = static_cast<double>(3 * kStateN + 8 * kVecN) * sizeof(float);
    double pp_gbps = (pp_ms > 0.0f) ? (pp_bytes / (static_cast<double>(pp_ms) * 1.0e6)) : 0.0;
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    float err_m1 = max_abs_diff(pp_m1, ref_m1, 1, kStateN);
    float err_m2 = max_abs_diff(pp_m2, ref_m2, 1, kStateN);
    float err_y0 = max_abs_diff(pp_y0, ref_y0, 0, kVecN);
    float err_y1 = max_abs_diff(pp_y1, ref_y1, 0, kVecN);
    bool canary_ok = (pp_m1[0] == kCanary && pp_m1[kStateN + 1] == kCanary &&
                      pp_m2[0] == kCanary && pp_m2[kStateN + 1] == kCanary);
    bool done_ok = true;
    for (int32_t h = 0; h < kH; ++h) {
        if (h_done[h] != 2) done_ok = false;
    }
    bool ok = (err_m1 < 1e-6f) && (err_m2 < 1e-6f) && (err_y0 < 1e-6f) && (err_y1 < 1e-6f) &&
              canary_ok && done_ok;
    std::printf("[%s] gdn_pingpong_b2 err_m1=%.3e err_m2=%.3e err_y0=%.3e err_y1=%.3e canary=%d done_ok=%d roofline_ms=%.4f roofline_gbps=%.2f\n",
                ok ? "PASS" : "FAIL", err_m1, err_m2, err_y0, err_y1, canary_ok ? 1 : 0, done_ok ? 1 : 0, pp_ms, pp_gbps);

    es_internal::es_run_stream_cleanups(s);
    CUDA_CHECK(cudaFree(d_m0));
    CUDA_CHECK(cudaFree(d_ref_m1));
    CUDA_CHECK(cudaFree(d_ref_m2));
    CUDA_CHECK(cudaFree(d_pp_m1));
    CUDA_CHECK(cudaFree(d_pp_m2));
    CUDA_CHECK(cudaFree(d_q0));
    CUDA_CHECK(cudaFree(d_k0));
    CUDA_CHECK(cudaFree(d_v0));
    CUDA_CHECK(cudaFree(d_q1));
    CUDA_CHECK(cudaFree(d_k1));
    CUDA_CHECK(cudaFree(d_v1));
    CUDA_CHECK(cudaFree(d_d0));
    CUDA_CHECK(cudaFree(d_b0));
    CUDA_CHECK(cudaFree(d_d1));
    CUDA_CHECK(cudaFree(d_b1));
    CUDA_CHECK(cudaFree(d_ref_y0));
    CUDA_CHECK(cudaFree(d_ref_y1));
    CUDA_CHECK(cudaFree(d_pp_y0));
    CUDA_CHECK(cudaFree(d_pp_y1));
    CUDA_CHECK(cudaStreamDestroy(s));
    return ok ? 0 : 1;
}
