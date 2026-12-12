#include "exl3_ref.cuh"
#include "test_common.cuh"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <vector>

extern "C" void es_set_prefill_nvfp4_enabled(int32_t enabled);
extern "C" int32_t es_get_prefill_nvfp4_enabled(void);
extern "C" void es_set_nvfp4_4over6_enabled(int en);
extern "C" int es_get_nvfp4_4over6_enabled(void);

extern "C" es_status_t es_build_draft_lm_head_32k_exl3(
    const void* trellis,
    const void* suh,
    const void* svh,
    int8_t* out_w_i8,
    void* out_scales_f16,
    int32_t* out_token_ids,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    int32_t draft_vocab_n,
    es_stream_t stream);

extern "C" es_status_t es_build_lm_head_screen_4bit_exl3(
    const void* trellis,
    const void* suh,
    const void* svh,
    uint8_t* out_hi_nibbles,
    void* out_scales_f16,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    es_stream_t stream);

extern "C" es_status_t es_lm_head_screen_argmax_f16(
    const void* x_f16,
    const uint8_t* hi_nibbles,
    const void* scales_f16,
    const void* full_trellis,
    const void* full_suh,
    const void* full_svh,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    int32_t* d_out_token,
    es_stream_t stream);

extern "C" es_status_t es_lm_head_screen_argmax_f16_rows(
    const void* x_f16,
    const uint8_t* hi_nibbles,
    const void* scales_f16,
    const void* full_trellis,
    const void* full_suh,
    const void* full_svh,
    int32_t rows,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    int32_t* d_out_tokens,
    es_stream_t stream);

namespace {

__global__ void ref_gemm_f32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ W,
    float* __restrict__ C,
    int32_t rows, int32_t k_dim, int32_t n_dim)
{
    int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= rows || col >= n_dim) return;
    float acc = 0.0f;
    const float* a_row = A + (size_t)row * k_dim;
    for (int k = 0; k < k_dim; ++k) {
        acc = fmaf(a_row[k], W[(size_t)k * n_dim + col], acc);
    }
    C[(size_t)row * n_dim + col] = acc;
}

void ref_exl3_had_f32(
    const std::vector<half>& h_x,
    const std::vector<float>& h_w,
    const std::vector<half>& h_suh,
    const std::vector<half>& h_svh,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    std::vector<float>& h_ref)
{
    std::vector<float> h_wx((size_t)rows * k_dim);
    for (int r = 0; r < rows; ++r) {
        float* dst = h_wx.data() + (size_t)r * k_dim;
        for (int k = 0; k < k_dim; ++k) {
            dst[k] = f16_to_f32(h_x[(size_t)r * k_dim + k]) * f16_to_f32(h_suh[k]);
        }
        exl3_ref::fwht128_f32(dst, k_dim);
    }

    float *d_a = nullptr, *d_w = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, h_wx.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, (size_t)rows * n_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_wx.data(), h_wx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    dim3 blk(16, 16);
    dim3 grd((unsigned)((n_dim + 15) / 16), (unsigned)((rows + 15) / 16));
    ref_gemm_f32_kernel<<<grd, blk>>>(d_a, d_w, d_c, rows, k_dim, n_dim);
    CUDA_CHECK(cudaGetLastError());

    h_ref.resize((size_t)rows * n_dim);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_c, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_c));

    for (int r = 0; r < rows; ++r) {
        float* dst = h_ref.data() + (size_t)r * n_dim;
        exl3_ref::fwht128_f32(dst, n_dim);
        for (int n = 0; n < n_dim; ++n) {
            dst[n] *= f16_to_f32(h_svh[n]);
        }
    }
}

void run_decode_case(int32_t bpw, int32_t k_dim, int32_t n_dim, const TestArgs& args, int& fails) {
    Xorshift32 rng(0xE300u + (uint32_t)bpw);
    const int32_t rows = 1;
    std::vector<half> h_x((size_t)k_dim);
    std::vector<half> h_suh((size_t)k_dim);
    std::vector<half> h_svh((size_t)n_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    std::vector<float> h_w;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, h_w);
    std::vector<float> h_ref;
    ref_exl3_had_f32(h_x, h_w, h_suh, h_svh, rows, k_dim, n_dim, h_ref);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_wx = nullptr, *d_y = nullptr;
    uint32_t* d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_wx, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_y((size_t)n_dim);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_y.data(), h_ref.data(), (size_t)n_dim);

    double bytes = (double)trellis_u32 * 4.0 + (double)(k_dim * 2 + n_dim * 2) * 2.0;
    char label[64];
    std::snprintf(label, sizeof(label), "exl3_decode_bpw%d_k%d_n%d", bpw, k_dim, n_dim);
    bool pass = (err.rel_l2 < 2.5e-2f && err.max_abs < 0.25f);
    report_case(label, pass, err.max_abs, err.rel_l2, us, bytes, 0.0, fails);
    if (args.bench && bpw == 4 && k_dim == 4096 && n_dim == 4096 && us > 0.0f) {
        std::printf("BENCH exl3_gemv_4k_gbs %.2f\n", bytes / ((double)us * 1e3));
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_tr));
}

void run_argmax_case(int32_t k_dim, int32_t n_dim, int32_t bpw, const TestArgs& args, int& fails) {
    Xorshift32 rng(0xA641u);
    std::vector<half> h_x((size_t)k_dim);
    std::vector<half> h_suh((size_t)k_dim);
    std::vector<half> h_svh((size_t)n_dim);
    fill_rand_f16(h_x, rng, -0.3f, 0.3f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.2f);
    // Boost a single column's svh so the argmax winner is unambiguous above FP16 rounding noise.
    const int32_t planted = (n_dim * 7) / 13;
    h_svh[planted] = f32_to_f16(8.0f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    std::vector<float> h_w;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, h_w);
    std::vector<float> h_ref;
    ref_exl3_had_f32(h_x, h_w, h_suh, h_svh, 1, k_dim, n_dim, h_ref);

    int32_t ref_tok = 0;
    float ref_max = h_ref[0];
    for (int i = 1; i < n_dim; ++i) {
        if (h_ref[i] > ref_max) {
            ref_max = h_ref[i];
            ref_tok = i;
        }
    }

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr;
    uint32_t* d_tr = nullptr;
    int32_t* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
    }, args.warmup, args.iters);

    int32_t got_tok = -1;
    CUDA_CHECK(cudaMemcpy(&got_tok, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool pass = (got_tok == ref_tok);
    double bytes = (double)trellis_u32 * 4.0 + (double)(k_dim * 2 + n_dim) * 2.0;
    char label[64];
    std::snprintf(label, sizeof(label), "exl3_argmax_bpw%d_k%d_n%d", bpw, k_dim, n_dim);
    report_case(label, pass, pass ? 0.0f : (float)std::abs(got_tok - ref_tok), 0.0f, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_tok));
}

void run_prefill_case(int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bpw, const TestArgs& args, int& fails) {
    Xorshift32 rng(0x5120u + (uint32_t)bpw);
    std::vector<half> h_x((size_t)rows * k_dim);
    std::vector<half> h_suh((size_t)k_dim);
    std::vector<half> h_svh((size_t)n_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    std::vector<float> h_w;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, h_w);
    std::vector<float> h_ref;
    ref_exl3_had_f32(h_x, h_w, h_suh, h_svh, rows, k_dim, n_dim, h_ref);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_wx = nullptr, *d_y = nullptr;
    uint32_t* d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_wx, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_y((size_t)rows * n_dim);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_y.data(), h_ref.data(), h_y.size());

    double flops = 2.0 * (double)rows * (double)k_dim * (double)n_dim;
    char label[64];
    std::snprintf(label, sizeof(label), "exl3_prefill_r%d_bpw%d_k%d_n%d", rows, bpw, k_dim, n_dim);
    bool pass = (err.rel_l2 < 5.0e-2f && err.max_abs < 0.75f);
    report_case(label, pass, err.max_abs, err.rel_l2, us, 0.0, flops, fails);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_tr));
}

static inline uint8_t host_quant_e2m1(float v) {
    float av = std::fabs(v);
    uint8_t idx = (uint8_t)((av > 0.25f) + (av > 0.75f) + (av > 1.25f) + (av > 1.75f) +
                            (av > 2.50f) + (av > 3.50f) + (av > 5.00f));
    return (uint8_t)(idx | (v < 0.0f ? 8u : 0u));
}

static inline float host_dequant_e2m1(uint8_t q) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[q & 7u];
    return (q & 8u) ? -v : v;
}

static inline uint8_t host_f32_to_ue4m3(float v) {
    float c = v < 0.0f ? 0.0f : (v > 448.0f ? 448.0f : v);
    __nv_fp8_e4m3 f8(c);
    return (uint8_t)(f8.__x & 0x7Fu);
}

static inline float host_ue4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 f8;
    f8.__x = (uint8_t)(u & 0x7Fu);
    return (float)f8;
}

static inline size_t sf_swizzle_offset(int32_t r, int32_t k_sf, int32_t k_sf_tiles) {
    size_t r_tile = (size_t)(r >> 7);
    size_t sub_r  = (size_t)((r >> 5) & 3);
    size_t r32    = (size_t)(r & 31);
    size_t k_tile = (size_t)(k_sf >> 2);
    size_t k4     = (size_t)(k_sf & 3);
    return (r_tile * (size_t)k_sf_tiles + k_tile) * 512ULL + r32 * 16ULL + sub_r * 4ULL + k4;
}

static void host_quant_nvfp4_swizzled(
    const float* src, int32_t rows, int32_t k_dim,
    std::vector<uint8_t>& out_fp4, std::vector<uint8_t>& out_sf,
    std::vector<float>& out_dequant)
{
    const int32_t k_sf = k_dim / 16;
    const int32_t r_tiles = (rows + 127) / 128;
    const int32_t k_sf_tiles = (k_sf + 3) / 4;
    out_fp4.assign((size_t)rows * (size_t)(k_dim / 2), 0u);
    out_sf.assign((size_t)r_tiles * (size_t)k_sf_tiles * 512ULL, 0u);
    out_dequant.assign((size_t)rows * (size_t)k_dim, 0.0f);

    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t ks = 0; ks < k_sf; ++ks) {
            const float* blk = src + (size_t)r * k_dim + (size_t)ks * 16;
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                float a = std::fabs(blk[i]);
                if (a > amax) amax = a;
            }
            uint8_t sf_u8 = host_f32_to_ue4m3(amax / 6.0f);
            float sf = host_ue4m3_to_f32(sf_u8);
            float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            out_sf[sf_swizzle_offset(r, ks, k_sf_tiles)] = sf_u8;
            for (int i = 0; i < 16; i += 2) {
                uint8_t q0 = host_quant_e2m1(blk[i] * inv_sf);
                uint8_t q1 = host_quant_e2m1(blk[i + 1] * inv_sf);
                out_fp4[(size_t)r * (size_t)(k_dim / 2) + (size_t)ks * 8 + (size_t)(i / 2)] =
                    (uint8_t)(q0 | (q1 << 4));
                out_dequant[(size_t)r * k_dim + (size_t)ks * 16 + i]     = host_dequant_e2m1(q0) * sf;
                out_dequant[(size_t)r * k_dim + (size_t)ks * 16 + i + 1] = host_dequant_e2m1(q1) * sf;
            }
        }
    }
}

void run_cublaslt_nvfp4_verify(int& fails) {
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 12) {
        std::printf("  [SKIP] cublaslt_nvfp4_verify (requires sm_120+, got sm_%d0)\n", major);
        return;
    }

    cublasLtHandle_t lt_h = nullptr;
    if (cublasLtCreate(&lt_h) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasLtCreate failed\n");
        ++fails;
        return;
    }
    void* d_ws = nullptr;
    const size_t ws_bytes = 32ULL * 1024ULL * 1024ULL;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    auto test_one = [&](int32_t B, int32_t M, int32_t N, int32_t K, const char* label, bool fatal) {
        Xorshift32 rng(0x4F04u + (uint32_t)B * 17u);
        std::vector<float> h_a_f32((size_t)B * M * K);
        std::vector<float> h_b_f32((size_t)B * N * K);
        fill_rand_f32(h_a_f32, rng, -1.5f, 1.5f);
        fill_rand_f32(h_b_f32, rng, -1.5f, 1.5f);

        const size_t a_fp4_one = (size_t)M * (size_t)(K / 2);
        const size_t b_fp4_one = (size_t)N * (size_t)(K / 2);
        const size_t a_sf_one = (size_t)((M + 127) / 128) * (size_t)((K / 16 + 3) / 4) * 512ULL;
        const size_t b_sf_one = (size_t)((N + 127) / 128) * (size_t)((K / 16 + 3) / 4) * 512ULL;

        std::vector<uint8_t> h_a_fp4((size_t)B * a_fp4_one);
        std::vector<uint8_t> h_b_fp4((size_t)B * b_fp4_one);
        std::vector<uint8_t> h_a_sf((size_t)B * a_sf_one);
        std::vector<uint8_t> h_b_sf((size_t)B * b_sf_one);
        std::vector<float> h_ref((size_t)B * N * M, 0.0f);

        for (int32_t b = 0; b < B; ++b) {
            std::vector<uint8_t> af, asf, bf, bsf;
            std::vector<float> adq, bdq;
            host_quant_nvfp4_swizzled(h_a_f32.data() + (size_t)b * M * K, M, K, af, asf, adq);
            host_quant_nvfp4_swizzled(h_b_f32.data() + (size_t)b * N * K, N, K, bf, bsf, bdq);
            std::memcpy(h_a_fp4.data() + (size_t)b * a_fp4_one, af.data(), a_fp4_one);
            std::memcpy(h_b_fp4.data() + (size_t)b * b_fp4_one, bf.data(), b_fp4_one);
            std::memcpy(h_a_sf.data() + (size_t)b * a_sf_one, asf.data(), a_sf_one);
            std::memcpy(h_b_sf.data() + (size_t)b * b_sf_one, bsf.data(), b_sf_one);
            for (int32_t n = 0; n < N; ++n) {
                for (int32_t m = 0; m < M; ++m) {
                    float acc = 0.0f;
                    for (int32_t k = 0; k < K; ++k) {
                        acc += adq[(size_t)m * K + k] * bdq[(size_t)n * K + k];
                    }
                    h_ref[(size_t)b * N * M + (size_t)n * M + m] = acc;
                }
            }
        }

        uint8_t *d_a = nullptr, *d_b = nullptr, *d_asf = nullptr, *d_bsf = nullptr;
        half* d_c = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, h_a_fp4.size()));
        CUDA_CHECK(cudaMalloc(&d_b, h_b_fp4.size()));
        CUDA_CHECK(cudaMalloc(&d_asf, h_a_sf.size()));
        CUDA_CHECK(cudaMalloc(&d_bsf, h_b_sf.size()));
        CUDA_CHECK(cudaMalloc(&d_c, (size_t)B * N * M * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_a, h_a_fp4.data(), h_a_fp4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b_fp4.data(), h_b_fp4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_asf, h_a_sf.data(), h_a_sf.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bsf, h_b_sf.data(), h_b_sf.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_c, 0, (size_t)B * N * M * sizeof(half)));

        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int32_t sf_mode = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* pa = d_asf;
        const void* pb = d_bsf;
        bool ok = true;
        cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sf_mode, sizeof(sf_mode));
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sf_mode, sizeof(sf_mode));
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa));
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb));
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;

        if (ok) st = cublasLtMatrixLayoutCreate(&ad, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)M, (int64_t)K);
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatrixLayoutCreate(&bd, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)N, (int64_t)K);
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        if (ok) st = cublasLtMatrixLayoutCreate(&cd, CUDA_R_16F, (uint64_t)M, (uint64_t)N, (int64_t)M);
        if (st != CUBLAS_STATUS_SUCCESS) ok = false;

        if (ok && B > 1) {
            int32_t bc = B;
            int64_t strA = (int64_t)M * K;
            int64_t strB = (int64_t)N * K;
            int64_t strC = (int64_t)M * N;
            if (cublasLtMatrixLayoutSetAttribute(ad, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutSetAttribute(bd, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutSetAttribute(cd, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutSetAttribute(ad, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutSetAttribute(bd, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutSetAttribute(cd, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC)) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
            }
        }

        cublasLtMatmulHeuristicResult_t heur = {};
        int returned = 0;
        if (ok) {
            uint64_t max_ws = ws_bytes;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
            } else {
                st = cublasLtMatmulAlgoGetHeuristic(lt_h, op, ad, bd, cd, cd, pref, 1, &heur, &returned);
                if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
                    ok = false;
                }
            }
        }
        if (ok) {
            const float alpha = 1.0f, beta = 0.0f;
            st = cublasLtMatmul(lt_h, op, &alpha, d_a, ad, d_b, bd, &beta,
                                d_c, cd, d_c, cd, &heur.algo, d_ws, ws_bytes, nullptr);
            if (st != CUBLAS_STATUS_SUCCESS) ok = false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        if (!ok) {
            std::printf("  [%s] %s: cublasLt status=%d returned=%d\n",
                        fatal ? "FAIL" : "INFO", label, (int)st, returned);
            if (fatal) ++fails;
        } else {
            std::vector<half> h_c((size_t)B * N * M);
            CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, h_c.size() * sizeof(half), cudaMemcpyDeviceToHost));
            ErrStats err = compute_err_f16(h_c.data(), h_ref.data(), h_c.size());
            bool pass = (err.rel_l2 < 5.0e-3f && err.max_abs < 0.1f);
            std::printf("  [%s] %s: max_abs=%.6f rel_l2=%.6f\n",
                        pass ? "PASS" : (fatal ? "FAIL" : "INFO-MISMATCH"), label, err.max_abs, err.rel_l2);
            if (!pass && fatal) ++fails;
        }

        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (cd) cublasLtMatrixLayoutDestroy(cd);
        if (bd) cublasLtMatrixLayoutDestroy(bd);
        if (ad) cublasLtMatrixLayoutDestroy(ad);
        if (op) cublasLtMatmulDescDestroy(op);
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_asf));
        CUDA_CHECK(cudaFree(d_bsf));
        CUDA_CHECK(cudaFree(d_c));
    };

    test_one(1, 256, 128, 256, "cublaslt_nvfp4_b1_256x128x256", true);
    test_one(4, 256, 128, 256, "cublaslt_nvfp4_b4_strided_256x128x256", false);
    test_one(4, 256, 64, 256, "cublaslt_nvfp4_b4_strided_256x64x256", false);

    CUDA_CHECK(cudaFree(d_ws));
    cublasLtDestroy(lt_h);
}

void run_prefill_nvfp4_case(int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bpw, const TestArgs& args, int& fails) {
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 12) {
        std::printf("  [SKIP] exl3_prefill_nvfp4_r%d_bpw%d_k%d_n%d (sm_%d0 < sm_120)\n",
                    rows, bpw, k_dim, n_dim, major);
        return;
    }

    Xorshift32 rng(0x5120u + (uint32_t)bpw);
    std::vector<half> h_x((size_t)rows * k_dim);
    std::vector<half> h_suh((size_t)k_dim);
    std::vector<half> h_svh((size_t)n_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    std::vector<float> h_w;
    exl3_ref::dequant_exl3_cb0(h_trellis.data(), k_dim, n_dim, bpw, h_w);
    std::vector<float> h_ref;
    ref_exl3_had_f32(h_x, h_w, h_suh, h_svh, rows, k_dim, n_dim, h_ref);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_wx = nullptr, *d_y = nullptr;
    uint32_t* d_tr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    double flops = 2.0 * (double)rows * (double)k_dim * (double)n_dim;
    CudaTimer timer;
    std::vector<half> h_y((size_t)rows * n_dim);

    // Measure FP8 baseline (NVFP4 disabled)
    es_set_prefill_nvfp4_enabled(0);
    float us_fp8 = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_wx, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err_fp8 = compute_err_f16(h_y.data(), h_ref.data(), h_y.size());
    double tflops_fp8 = flops / ((double)us_fp8 * 1e6);

    // Verify 4/6 default is ON (1)
    if (es_get_nvfp4_4over6_enabled() != 1) {
        std::fprintf(stderr, "es_get_nvfp4_4over6_enabled() default != 1\n");
        ++fails;
    }

    // Measure NVFP4 with 4/6 OFF (standard max-6)
    es_set_prefill_nvfp4_enabled(1);
    es_set_nvfp4_4over6_enabled(0);
    if (es_get_prefill_nvfp4_enabled() != 1) {
        std::fprintf(stderr, "es_get_prefill_nvfp4_enabled() != 1 after enable on sm_120\n");
        ++fails;
    }
    CUDA_CHECK(cudaMemset(d_y, 0, (size_t)rows * n_dim * sizeof(half)));
    float us_fp4_max6 = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_wx, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
    }, args.warmup, args.iters);
    std::vector<half> h_y_max6((size_t)rows * n_dim);
    CUDA_CHECK(cudaMemcpy(h_y_max6.data(), d_y, h_y_max6.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err_fp4_max6 = compute_err_f16(h_y_max6.data(), h_ref.data(), h_y_max6.size());
    double tflops_fp4_max6 = flops / ((double)us_fp4_max6 * 1e6);

    // Measure NVFP4 with 4/6 ON (adaptive 4/6 block scaling, arXiv:2512.02010)
    es_set_nvfp4_4over6_enabled(1);
    CUDA_CHECK(cudaMemset(d_y, 0, (size_t)rows * n_dim * sizeof(half)));
    float us_fp4 = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_wx, d_y, rows, k_dim, n_dim, bpw, 0, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err_fp4 = compute_err_f16(h_y.data(), h_ref.data(), h_y.size());
    double tflops_fp4 = flops / ((double)us_fp4 * 1e6);

    es_set_prefill_nvfp4_enabled(0);

    // Also compute exact NVFP4-quantized reference to prove kernel bit-accuracy (separate from E2M1 quant noise).
    std::vector<float> h_ref_fp4;
    {
        std::vector<float> h_wx((size_t)rows * k_dim);
        for (int r = 0; r < rows; ++r) {
            float* dst = h_wx.data() + (size_t)r * k_dim;
            for (int k = 0; k < k_dim; ++k) {
                dst[k] = f16_to_f32(h_x[(size_t)r * k_dim + k]) * f16_to_f32(h_suh[k]);
            }
            exl3_ref::fwht128_f32(dst, k_dim);
        }
        std::vector<uint8_t> tmp_fp4, tmp_sf;
        std::vector<float> h_wx_dq, h_wt_dq;
        host_quant_nvfp4_swizzled(h_wx.data(), rows, k_dim, tmp_fp4, tmp_sf, h_wx_dq);
        // Transpose h_w [K, N] -> [N, K], quantize along K, transpose back to [K, N].
        std::vector<float> h_wt((size_t)n_dim * k_dim);
        for (int k = 0; k < k_dim; ++k) {
            for (int n = 0; n < n_dim; ++n) {
                h_wt[(size_t)n * k_dim + k] = h_w[(size_t)k * n_dim + n];
            }
        }
        host_quant_nvfp4_swizzled(h_wt.data(), n_dim, k_dim, tmp_fp4, tmp_sf, h_wt_dq);
        std::vector<float> h_w_dq((size_t)k_dim * n_dim);
        for (int k = 0; k < k_dim; ++k) {
            for (int n = 0; n < n_dim; ++n) {
                h_w_dq[(size_t)k * n_dim + n] = h_wt_dq[(size_t)n * k_dim + k];
            }
        }
        float *da = nullptr, *dw = nullptr, *dc = nullptr;
        CUDA_CHECK(cudaMalloc(&da, h_wx_dq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw, h_w_dq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dc, (size_t)rows * n_dim * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(da, h_wx_dq.data(), h_wx_dq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, h_w_dq.data(), h_w_dq.size() * sizeof(float), cudaMemcpyHostToDevice));
        dim3 blk(16, 16);
        dim3 grd((unsigned)((n_dim + 15) / 16), (unsigned)((rows + 15) / 16));
        ref_gemm_f32_kernel<<<grd, blk>>>(da, dw, dc, rows, k_dim, n_dim);
        CUDA_CHECK(cudaGetLastError());
        h_ref_fp4.resize((size_t)rows * n_dim);
        CUDA_CHECK(cudaMemcpy(h_ref_fp4.data(), dc, h_ref_fp4.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(da));
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dc));
        for (int r = 0; r < rows; ++r) {
            float* dst = h_ref_fp4.data() + (size_t)r * n_dim;
            exl3_ref::fwht128_f32(dst, n_dim);
            for (int n = 0; n < n_dim; ++n) dst[n] *= f16_to_f32(h_svh[n]);
        }
    }
    ErrStats err_exact = compute_err_f16(h_y_max6.data(), h_ref_fp4.data(), h_y_max6.size());

    char label[96];
    std::snprintf(label, sizeof(label), "exl3_prefill_nvfp4_r%d_bpw%d_k%d_n%d", rows, bpw, k_dim, n_dim);
    bool pass = (err_exact.rel_l2 < 1.5e-2f && err_fp4.rel_l2 < 1.6e-1f && err_fp4.rel_l2 < err_fp4_max6.rel_l2);
    report_case(label, pass, err_fp4.max_abs, err_fp4.rel_l2, us_fp4, 0.0, flops, fails);
    std::printf("    exact_vs_ref_max6: max_abs=%.5f rel_l2=%.6f | FP8=%.2f TFLOPS (rel_l2=%.4f, %.2f us)\n",
                err_exact.max_abs, err_exact.rel_l2,
                tflops_fp8, err_fp8.rel_l2, us_fp8);
    std::printf("    4/6 A/B: max6 rel_l2=%.6f (%.2f us, %.2f TFLOPS) | 4/6 rel_l2=%.6f (%.2f us, %.2f TFLOPS) | err_delta=%.2f%% | speedup_vs_fp8=%.2fx\n",
                err_fp4_max6.rel_l2, us_fp4_max6, tflops_fp4_max6,
                err_fp4.rel_l2, us_fp4, tflops_fp4,
                100.0 * ((double)err_fp4.rel_l2 - (double)err_fp4_max6.rel_l2) / ((double)err_fp4_max6.rel_l2 + 1e-12),
                us_fp8 / (us_fp4 > 1e-6f ? us_fp4 : 1e-6f));
    if (args.bench && rows == 1024 && k_dim == 4096 && n_dim == 4096 && bpw == 4) {
        std::printf("BENCH exl3_prefill_fp4_us %.2f\n", (double)us_fp4);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_tr));
}

void run_moe_nvfp4_case(int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t num_experts, int32_t top_k, int32_t bpw, const TestArgs& args, int& fails) {
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 12) {
        std::printf("  [SKIP] moe_prefill_nvfp4_r%d_h%d_i%d_e%d_k%d (sm_%d0 < sm_120)\n",
                    rows, hidden_dim, inter_dim, num_experts, top_k, major);
        return;
    }

    Xorshift32 rng(0x90E4u);
    std::vector<half> h_x((size_t)rows * hidden_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);
    std::vector<int32_t> h_eids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        int32_t base_e = (int32_t)(rng.next_u32() % (uint32_t)num_experts);
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t ek = (base_e + k) % num_experts;
            float wk = rng.next_f32(0.2f, 1.0f);
            h_eids[(size_t)r * top_k + k] = ek;
            h_wts[(size_t)r * top_k + k] = wk;
            wsum += wk;
        }
        for (int32_t k = 0; k < top_k; ++k) {
            h_wts[(size_t)r * top_k + k] /= wsum;
        }
    }

    const size_t tr_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t*> d_gtr(num_experts), d_utr(num_experts), d_dtr(num_experts);
    std::vector<half*> d_gsuh(num_experts), d_gsvh(num_experts), d_usuh(num_experts), d_usvh(num_experts), d_dsuh(num_experts), d_dsvh(num_experts);
    for (int32_t e = 0; e < num_experts; ++e) {
        std::vector<uint32_t> tr(tr_u32);
        std::vector<half> sh(hidden_dim), si(inter_dim);
        for (int i = 0; i < hidden_dim; ++i) sh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        for (int i = 0; i < inter_dim; ++i) si[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        auto alloc_tr = [&](uint32_t*& p) {
            exl3_ref::fill_rand_trellis(tr, rng);
            CUDA_CHECK(cudaMalloc(&p, tr_u32 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(p, tr.data(), tr_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        };
        auto alloc_h = [&](half*& p, const std::vector<half>& v) {
            CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(half), cudaMemcpyHostToDevice));
        };
        alloc_tr(d_gtr[e]); alloc_tr(d_utr[e]); alloc_tr(d_dtr[e]);
        alloc_h(d_gsuh[e], sh); alloc_h(d_usuh[e], sh); alloc_h(d_dsvh[e], sh);
        alloc_h(d_gsvh[e], si); alloc_h(d_usvh[e], si); alloc_h(d_dsuh[e], si);
    }

    auto upload_ptrs = [&](const auto& v) -> void** {
        void** dp = nullptr;
        CUDA_CHECK(cudaMalloc(&dp, v.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dp, v.data(), v.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return dp;
    };
    void** dp_gtr = upload_ptrs(d_gtr); void** dp_utr = upload_ptrs(d_utr); void** dp_dtr = upload_ptrs(d_dtr);
    void** dp_gsuh = upload_ptrs(d_gsuh); void** dp_gsvh = upload_ptrs(d_gsvh);
    void** dp_usuh = upload_ptrs(d_usuh); void** dp_usvh = upload_ptrs(d_usvh);
    void** dp_dsuh = upload_ptrs(d_dsuh); void** dp_dsvh = upload_ptrs(d_dsvh);

    half *d_x = nullptr, *d_scratch = nullptr, *d_out_fp8 = nullptr, *d_out_fp4 = nullptr;
    int32_t* d_eids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_fp8, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_fp4, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    CudaTimer timer;
    double flops = 6.0 * (double)rows * (double)top_k * (double)hidden_dim * (double)inter_dim;

    es_set_prefill_nvfp4_enabled(0);
    float us_fp8 = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_wts, dp_gtr, dp_gsuh, dp_gsvh, dp_utr, dp_usuh, dp_usvh,
            dp_dtr, dp_dsuh, dp_dsvh, d_scratch, d_out_fp8,
            rows, hidden_dim, inter_dim, top_k, bpw, bpw, nullptr, nullptr, nullptr, 0, nullptr));
    }, args.warmup, args.iters);

    es_set_prefill_nvfp4_enabled(1);
    es_set_nvfp4_4over6_enabled(0);
    float us_fp4_max6 = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_wts, dp_gtr, dp_gsuh, dp_gsvh, dp_utr, dp_usuh, dp_usvh,
            dp_dtr, dp_dsuh, dp_dsvh, d_scratch, d_out_fp4,
            rows, hidden_dim, inter_dim, top_k, bpw, bpw, nullptr, nullptr, nullptr, 0, nullptr));
    }, args.warmup, args.iters);
    std::vector<half> h_fp4_max6((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_fp4_max6.data(), d_out_fp4, h_fp4_max6.size() * sizeof(half), cudaMemcpyDeviceToHost));

    es_set_nvfp4_4over6_enabled(1);
    float us_fp4 = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_wts, dp_gtr, dp_gsuh, dp_gsvh, dp_utr, dp_usuh, dp_usvh,
            dp_dtr, dp_dsuh, dp_dsvh, d_scratch, d_out_fp4,
            rows, hidden_dim, inter_dim, top_k, bpw, bpw, nullptr, nullptr, nullptr, 0, nullptr));
    }, args.warmup, args.iters);
    es_set_prefill_nvfp4_enabled(0);

    std::vector<half> h_fp8((size_t)rows * hidden_dim), h_fp4((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_fp8.data(), d_out_fp8, h_fp8.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fp4.data(), d_out_fp4, h_fp4.size() * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> h_fp8_f32(h_fp8.size());
    for (size_t i = 0; i < h_fp8.size(); ++i) h_fp8_f32[i] = f16_to_f32(h_fp8[i]);
    ErrStats err_max6 = compute_err_f16(h_fp4_max6.data(), h_fp8_f32.data(), h_fp4_max6.size());
    ErrStats err = compute_err_f16(h_fp4.data(), h_fp8_f32.data(), h_fp4.size());

    char label[96];
    std::snprintf(label, sizeof(label), "moe_prefill_nvfp4_r%d_h%d_i%d_e%d_k%d", rows, hidden_dim, inter_dim, num_experts, top_k);
    bool pass = (err.rel_l2 < 0.30f && !std::isnan(err.max_abs) && err_max6.rel_l2 > 1e-4f && err.rel_l2 < err_max6.rel_l2);
    report_case(label, pass, err.max_abs, err.rel_l2, us_fp4, 0.0, flops, fails);
    std::printf("    MoE 4/6 A/B: FP8=%.2f TFLOPS (%.2f us) | max6 rel_l2=%.6f (%.2f us, %.2f TFLOPS) | 4/6 rel_l2=%.6f (%.2f us, %.2f TFLOPS) | err_delta=%.2f%% | speedup_vs_fp8=%.2fx\n",
                flops / ((double)us_fp8 * 1e6), us_fp8,
                err_max6.rel_l2, us_fp4_max6, flops / ((double)us_fp4_max6 * 1e6),
                err.rel_l2, us_fp4, flops / ((double)us_fp4 * 1e6),
                100.0 * ((double)err.rel_l2 - (double)err_max6.rel_l2) / ((double)err_max6.rel_l2 + 1e-12),
                us_fp8 / (us_fp4 > 1e-6f ? us_fp4 : 1e-6f));

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_eids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out_fp8)); CUDA_CHECK(cudaFree(d_out_fp4));
    CUDA_CHECK(cudaFree(dp_gtr)); CUDA_CHECK(cudaFree(dp_utr)); CUDA_CHECK(cudaFree(dp_dtr));
    CUDA_CHECK(cudaFree(dp_gsuh)); CUDA_CHECK(cudaFree(dp_gsvh));
    CUDA_CHECK(cudaFree(dp_usuh)); CUDA_CHECK(cudaFree(dp_usvh));
    CUDA_CHECK(cudaFree(dp_dsuh)); CUDA_CHECK(cudaFree(dp_dsvh));
    for (int32_t e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(d_gtr[e])); CUDA_CHECK(cudaFree(d_utr[e])); CUDA_CHECK(cudaFree(d_dtr[e]));
        CUDA_CHECK(cudaFree(d_gsuh[e])); CUDA_CHECK(cudaFree(d_gsvh[e]));
        CUDA_CHECK(cudaFree(d_usuh[e])); CUDA_CHECK(cudaFree(d_usvh[e]));
        CUDA_CHECK(cudaFree(d_dsuh[e])); CUDA_CHECK(cudaFree(d_dsvh[e]));
    }
}

void run_draft_lm_head_32k_case(
    int32_t k_dim, int32_t n_dim, int32_t draft_vocab_n, int32_t num_supp, int32_t bpw,
    const TestArgs& args, int& fails)
{
    Xorshift32 rng(0xD32Au + (uint32_t)bpw);
    std::vector<half> h_x((size_t)k_dim);
    std::vector<half> h_suh((size_t)k_dim);
    std::vector<half> h_svh((size_t)n_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.2f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    // Sub-case 1: Plant clear positive in-vocab winner in [0, draft_vocab_n - 32).
    // Compute baseline logits once to guarantee positive sign when boosting svh.
    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_draft_scales = nullptr;
    half *d_wx = nullptr, *d_logits = nullptr;
    uint32_t* d_tr = nullptr;
    int8_t* d_draft_w = nullptr;
    int32_t *d_draft_ids = nullptr, *d_supp_ids = nullptr, *d_tok_ref = nullptr, *d_tok_got = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_draft_w, (size_t)draft_vocab_n * (size_t)k_dim * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_draft_scales, (size_t)draft_vocab_n * (size_t)(k_dim >> 7) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_draft_ids, (size_t)draft_vocab_n * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_supp_ids, (size_t)num_supp * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_ref, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_got, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_gemv_exl3_had(d_x, d_tr, d_suh, d_svh, d_wx, d_logits, 1, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_base_logits((size_t)n_dim);
    CUDA_CHECK(cudaMemcpy(h_base_logits.data(), d_logits, h_base_logits.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_logits));

    // Pick an in-vocab token and an out-of-vocab token with non-trivial baseline magnitude, boost with matching sign.
    int32_t in_vocab_tok = (draft_vocab_n / 3) + 17;
    while (std::fabs(f16_to_f32(h_base_logits[in_vocab_tok])) < 0.25f) ++in_vocab_tok;
    const float in_sign = (f16_to_f32(h_base_logits[in_vocab_tok]) >= 0.0f) ? 1.0f : -1.0f;
    const float orig_in_svh = f16_to_f32(h_svh[in_vocab_tok]);
    h_svh[in_vocab_tok] = f32_to_f16(orig_in_svh * in_sign * 40.0f);
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_build_draft_lm_head_32k_exl3(
        d_tr, d_suh, d_svh, d_draft_w, d_draft_scales, d_draft_ids,
        k_dim, n_dim, bpw, 0, draft_vocab_n, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify token ID mapping (base BPE ranks + 32 control tokens).
    std::vector<int32_t> h_ids((size_t)draft_vocab_n);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_draft_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int32_t base_n = draft_vocab_n - 32;
    const int32_t expected_ctrl0 = (248044 + 32 <= n_dim && base_n <= 248044) ? 248044 : (n_dim - 32);
    bool ids_ok = (h_ids[0] == 0 && h_ids[base_n - 1] == base_n - 1 &&
                   h_ids[base_n] == expected_ctrl0 && h_ids[draft_vocab_n - 1] == expected_ctrl0 + 31);

    int32_t *d_supp_blks = nullptr, *d_num_blks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_supp_blks, 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_blks, sizeof(int32_t)));
    int32_t zero_n = 0;
    CUDA_CHECK(cudaMemcpy(d_num_blks, &zero_n, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Compare in-vocab argmax vs full EXL3 argmax via v2 persistent graph kernel.
    ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_ref, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
    ES_CHECK(es_draft_lm_head_32k_argmax_v2(
        d_x, d_draft_w, d_draft_scales, d_draft_ids, draft_vocab_n,
        d_tr, d_suh, d_svh, d_supp_blks, d_num_blks, k_dim, n_dim, bpw, 0, d_tok_got, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t ref_in = -1, got_in = -2;
    CUDA_CHECK(cudaMemcpy(&ref_in, d_tok_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_in, d_tok_got, sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Sub-case 2: Plant positive out-of-vocab winner in [draft_vocab_n, n_dim - 32) and include in supplement.
    int32_t oob_tok = draft_vocab_n + ((n_dim - draft_vocab_n - 32) / 2) + 5;
    while (std::fabs(f16_to_f32(h_base_logits[oob_tok])) < 0.25f) ++oob_tok;
    const float oob_sign = (f16_to_f32(h_base_logits[oob_tok]) >= 0.0f) ? 1.0f : -1.0f;
    h_svh[in_vocab_tok] = f32_to_f16(orig_in_svh);
    h_svh[oob_tok] = f32_to_f16(f16_to_f32(h_svh[oob_tok]) * oob_sign * 50.0f);
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_build_draft_lm_head_32k_exl3(
        d_tr, d_suh, d_svh, d_draft_w, d_draft_scales, d_draft_ids,
        k_dim, n_dim, bpw, 0, draft_vocab_n, nullptr));

    ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_ref, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t ref_oob = -1;
    CUDA_CHECK(cudaMemcpy(&ref_oob, d_tok_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Verify es_draft_lm_head_32k_argmax_v2 persistent CUDA graph: capture once with
    // d_num_supp_blocks = 0, then update d_supp_blocks + d_num_supp_blocks = 4 and replay
    // WITHOUT re-capturing; must recover oob_tok from its 128-token EXL3 block.
    cudaStream_t gstream2 = nullptr;
    CUDA_CHECK(cudaStreamCreate(&gstream2));
    cudaGraph_t graph2 = nullptr;
    cudaGraphExec_t exec2 = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(gstream2, cudaStreamCaptureModeGlobal));
    ES_CHECK(es_draft_lm_head_32k_argmax_v2(
        d_x, d_draft_w, d_draft_scales, d_draft_ids, draft_vocab_n,
        d_tr, d_suh, d_svh, d_supp_blks, d_num_blks, k_dim, n_dim, bpw, 0, d_tok_got, gstream2));
    CUDA_CHECK(cudaStreamEndCapture(gstream2, &graph2));
    CUDA_CHECK(cudaGraphInstantiate(&exec2, graph2, nullptr, nullptr, 0));
    int32_t h_blks[4] = { (draft_vocab_n >> 7), (draft_vocab_n >> 7) + 1, (oob_tok >> 7), (n_dim >> 7) - 1 };
    int32_t four_n = 4;
    CUDA_CHECK(cudaMemcpyAsync(d_supp_blks, h_blks, sizeof(h_blks), cudaMemcpyHostToDevice, gstream2));
    CUDA_CHECK(cudaMemcpyAsync(d_num_blks, &four_n, sizeof(int32_t), cudaMemcpyHostToDevice, gstream2));
    CUDA_CHECK(cudaGraphLaunch(exec2, gstream2));
    CUDA_CHECK(cudaStreamSynchronize(gstream2));
    int32_t got_oob_v2 = -3;
    CUDA_CHECK(cudaMemcpy(&got_oob_v2, d_tok_got, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaGraphExecDestroy(exec2));
    CUDA_CHECK(cudaGraphDestroy(graph2));
    CUDA_CHECK(cudaStreamDestroy(gstream2));

    // Benchmark full EXL3 vs 32K draft v2 (0 supp) vs 32K draft v2 + 4 supp blocks.
    CudaTimer timer;
    float us_full = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_ref, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(d_num_blks, &zero_n, sizeof(int32_t), cudaMemcpyHostToDevice));
    float us_draft0 = timer.measure_us([&]() {
        ES_CHECK(es_draft_lm_head_32k_argmax_v2(
            d_x, d_draft_w, d_draft_scales, d_draft_ids, draft_vocab_n,
            d_tr, d_suh, d_svh, d_supp_blks, d_num_blks, k_dim, n_dim, bpw, 0, d_tok_got, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaMemcpy(d_num_blks, &four_n, sizeof(int32_t), cudaMemcpyHostToDevice));
    float us_draft_supp = timer.measure_us([&]() {
        ES_CHECK(es_draft_lm_head_32k_argmax_v2(
            d_x, d_draft_w, d_draft_scales, d_draft_ids, draft_vocab_n,
            d_tr, d_suh, d_svh, d_supp_blks, d_num_blks, k_dim, n_dim, bpw, 0, d_tok_got, nullptr));
    }, args.warmup, args.iters);
    CUDA_CHECK(cudaFree(d_supp_blks));
    CUDA_CHECK(cudaFree(d_num_blks));

    bool pass = ids_ok && (got_in == ref_in) && (got_oob_v2 == ref_oob);
    double draft_bytes = (double)draft_vocab_n * (double)k_dim + (double)draft_vocab_n * (double)(k_dim >> 7) * 2.0;
    char label[96];
    std::snprintf(label, sizeof(label), "draft_lm32k_bpw%d_k%d_n%d_s%d", bpw, k_dim, n_dim, num_supp);
    report_case(label, pass, pass ? 0.0f : 1.0f, 0.0f, us_draft0, draft_bytes, 0.0, fails);
    std::printf("    draft32k: in_vocab=%d/%d oob_v2=%d/%d | full=%.2f us | draft0=%.2f us (%.2fx) | draft+supp%d=%.2f us (%.2fx)\n",
                got_in, ref_in, got_oob_v2, ref_oob,
                us_full, us_draft0, us_full / (us_draft0 > 1e-6f ? us_draft0 : 1e-6f),
                num_supp, us_draft_supp, us_full / (us_draft_supp > 1e-6f ? us_draft_supp : 1e-6f));

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_draft_w));
    CUDA_CHECK(cudaFree(d_draft_scales));
    CUDA_CHECK(cudaFree(d_draft_ids));
    CUDA_CHECK(cudaFree(d_supp_ids));
    CUDA_CHECK(cudaFree(d_tok_ref));
    CUDA_CHECK(cudaFree(d_tok_got));
}

void run_lm_head_screen_4bit_case(
    int32_t k_dim, int32_t n_dim, int32_t bpw, const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x5C4E00u + (uint32_t)bpw);
    std::vector<half> h_x((size_t)k_dim);
    std::vector<half> h_suh((size_t)k_dim);
    std::vector<half> h_svh((size_t)n_dim);
    for (int i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_scr_scales = nullptr;
    uint32_t* d_tr = nullptr;
    uint8_t* d_hi_nib = nullptr;
    int32_t *d_tok_ref = nullptr, *d_tok_got = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, h_svh.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_hi_nib, (size_t)n_dim * (size_t)(k_dim >> 1) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_scr_scales, (size_t)n_dim * (size_t)(k_dim >> 7) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tok_ref, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_got, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Part 1: 8 random unpeaked hidden states (hardest stress test for 6-sigma bound).
    ES_CHECK(es_build_lm_head_screen_4bit_exl3(
        d_tr, d_suh, d_svh, d_hi_nib, d_scr_scales, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    int rand_matches = 0;
    const int num_rand = 8;
    for (int t = 0; t < num_rand; ++t) {
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_ref, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
        ES_CHECK(es_lm_head_screen_argmax_f16(
            d_x, d_hi_nib, d_scr_scales, d_tr, d_suh, d_svh, k_dim, n_dim, bpw, 0, d_tok_got, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t r = -1, g = -2;
        CUDA_CHECK(cudaMemcpy(&r, d_tok_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&g, d_tok_got, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (r == g) ++rand_matches;
    }

    // Part 2: 8 peaked hidden states (realistic LLM decode: x correlated with a target row, normal svh)
    // + CUDA graph test + latency benchmark.
    const int32_t peaked_tok = (n_dim * 5) / 11 + 3;
    std::vector<uint8_t> h_row_nib((size_t)(k_dim >> 1));
    std::vector<half> h_row_sc((size_t)(k_dim >> 7));
    CUDA_CHECK(cudaMemcpy(h_row_nib.data(), d_hi_nib + (size_t)peaked_tok * (size_t)(k_dim >> 1),
                          h_row_nib.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_row_sc.data(), d_scr_scales + (size_t)peaked_tok * (size_t)(k_dim >> 7),
                          h_row_sc.size() * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> w_tok((size_t)k_dim);
    double w_sq = 0.0;
    for (int i = 0; i < k_dim; ++i) {
        uint8_t byte = h_row_nib[i >> 1];
        int u4 = (i & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
        float s = f16_to_f32(h_row_sc[i >> 7]);
        float w = (float)(u4 - 8) * s;
        w_tok[i] = w;
        w_sq += (double)w * (double)w;
    }
    const float inv_rms = (w_sq > 1e-12) ? (float)(1.0 / std::sqrt(w_sq / (double)k_dim)) : 1.0f;

    int peak_matches = 0;
    const int num_peak = 8;
    for (int t = 0; t < num_peak; ++t) {
        for (int i = 0; i < k_dim; ++i) {
            h_x[i] = f32_to_f16(0.30f * w_tok[i] * inv_rms + rng.next_f32(-0.20f, 0.20f));
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_ref, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
        ES_CHECK(es_lm_head_screen_argmax_f16(
            d_x, d_hi_nib, d_scr_scales, d_tr, d_suh, d_svh, k_dim, n_dim, bpw, 0, d_tok_got, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t r = -1, g = -2;
        CUDA_CHECK(cudaMemcpy(&r, d_tok_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&g, d_tok_got, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (r == g) ++peak_matches;
    }

    // Verify CUDA graph capture + replay on 4-bit screen + rescore.
    cudaStream_t gstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&gstream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
    ES_CHECK(es_lm_head_screen_argmax_f16(
        d_x, d_hi_nib, d_scr_scales, d_tr, d_suh, d_svh, k_dim, n_dim, bpw, 0, d_tok_got, gstream));
    CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, gstream));
    CUDA_CHECK(cudaStreamSynchronize(gstream));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(gstream));

    int32_t graph_ref = -1, graph_got = -2;
    CUDA_CHECK(cudaMemcpy(&graph_ref, d_tok_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&graph_got, d_tok_got, sizeof(int32_t), cudaMemcpyDeviceToHost));

    CudaTimer timer;
    float us_full = timer.measure_us([&]() {
        ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_ref, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
    }, args.warmup, args.iters);
    float us_screen = timer.measure_us([&]() {
        ES_CHECK(es_lm_head_screen_argmax_f16(
            d_x, d_hi_nib, d_scr_scales, d_tr, d_suh, d_svh, k_dim, n_dim, bpw, 0, d_tok_got, nullptr));
    }, args.warmup, args.iters);

    bool pass = (rand_matches == num_rand) && (peak_matches == num_peak) && (graph_got == graph_ref);
    double screen_bytes = (double)n_dim * (double)(k_dim >> 1) + (double)n_dim * (double)(k_dim >> 7) * 2.0;
    char label[96];
    std::snprintf(label, sizeof(label), "lm_screen4b_bpw%d_k%d_n%d", bpw, k_dim, n_dim);
    report_case(label, pass, pass ? 0.0f : (float)((num_rand - rand_matches) + (num_peak - peak_matches)), 0.0f, us_screen, screen_bytes, 0.0, fails);
    std::printf("    screen4b: rand=%d/%d peak=%d/%d graph=%d/%d | full=%.2f us | screen=%.2f us (%.2fx)\n",
                rand_matches, num_rand, peak_matches, num_peak, graph_got, graph_ref,
                us_full, us_screen, us_full / (us_screen > 1e-6f ? us_screen : 1e-6f));

    // Part 3: Multi-row certified screened LM head (rows = 4, 8, 16) exact parity + CUDA graph + speedup.
    const int32_t mr_list[3] = {4, 8, 16};
    for (int mi = 0; mi < 3; ++mi) {
        const int32_t mr = mr_list[mi];
        std::vector<half> h_xm((size_t)mr * k_dim);
        for (int32_t r = 0; r < mr; ++r) {
            for (int i = 0; i < k_dim; ++i) {
                if (r & 1) {
                    h_xm[(size_t)r * k_dim + i] = f32_to_f16(0.30f * w_tok[i] * inv_rms + rng.next_f32(-0.20f, 0.20f));
                } else {
                    h_xm[(size_t)r * k_dim + i] = f32_to_f16(rng.next_f32(-0.35f, 0.35f));
                }
            }
        }
        half* d_xm = nullptr;
        int32_t *d_toks_got = nullptr, *d_toks_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xm, h_xm.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_toks_got, (size_t)mr * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_toks_ref, (size_t)mr * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_xm, h_xm.data(), h_xm.size() * sizeof(half), cudaMemcpyHostToDevice));

        std::vector<int32_t> h_ref_mr(mr, -1), h_got_mr(mr, -2), h_graph_mr(mr, -3);
        for (int32_t r = 0; r < mr; ++r) {
            ES_CHECK(es_gemv_exl3_argmax_f16(
                d_xm + (size_t)r * k_dim, d_tr, d_suh, d_svh, d_toks_ref + r, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
        }
        ES_CHECK(es_lm_head_screen_argmax_f16_rows(
            d_xm, d_hi_nib, d_scr_scales, d_tr, d_suh, d_svh, mr, k_dim, n_dim, bpw, 0, d_toks_got, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref_mr.data(), d_toks_ref, (size_t)mr * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_mr.data(), d_toks_got, (size_t)mr * sizeof(int32_t), cudaMemcpyDeviceToHost));

        cudaStream_t mstream = nullptr;
        cudaGraph_t mgraph = nullptr;
        cudaGraphExec_t mexec = nullptr;
        CUDA_CHECK(cudaStreamCreate(&mstream));
        CUDA_CHECK(cudaStreamBeginCapture(mstream, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_lm_head_screen_argmax_f16_rows(
            d_xm, d_hi_nib, d_scr_scales, d_tr, d_suh, d_svh, mr, k_dim, n_dim, bpw, 0, d_toks_got, mstream));
        CUDA_CHECK(cudaStreamEndCapture(mstream, &mgraph));
        CUDA_CHECK(cudaGraphInstantiate(&mexec, mgraph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaMemsetAsync(d_toks_got, 0xFF, (size_t)mr * sizeof(int32_t), mstream));
        CUDA_CHECK(cudaGraphLaunch(mexec, mstream));
        CUDA_CHECK(cudaStreamSynchronize(mstream));
        CUDA_CHECK(cudaMemcpy(h_graph_mr.data(), d_toks_got, (size_t)mr * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaGraphExecDestroy(mexec));
        CUDA_CHECK(cudaGraphDestroy(mgraph));
        CUDA_CHECK(cudaStreamDestroy(mstream));

        int mr_match = 0, mr_graph_match = 0;
        for (int32_t r = 0; r < mr; ++r) {
            if (h_got_mr[r] == h_ref_mr[r]) ++mr_match;
            if (h_graph_mr[r] == h_ref_mr[r]) ++mr_graph_match;
        }
        float us_mr = timer.measure_us([&]() {
            ES_CHECK(es_lm_head_screen_argmax_f16_rows(
                d_xm, d_hi_nib, d_scr_scales, d_tr, d_suh, d_svh, mr, k_dim, n_dim, bpw, 0, d_toks_got, nullptr));
        }, args.warmup, args.iters);
        bool mr_pass = (mr_match == mr && mr_graph_match == mr);
        char mr_label[96];
        std::snprintf(mr_label, sizeof(mr_label), "lm_screen4b_r%d_bpw%d_k%d_n%d", mr, bpw, k_dim, n_dim);
        report_case(mr_label, mr_pass, mr_pass ? 0.0f : (float)(mr - mr_match), 0.0f, us_mr, screen_bytes, 0.0, fails);
        std::printf("    screen4b_r%d: match=%d/%d graph=%d/%d | screen_mr=%.2f us (%.2fx vs %dx full)\n",
                    mr, mr_match, mr, mr_graph_match, mr, us_mr,
                    ((double)mr * (double)us_full) / (us_mr > 1e-6f ? (double)us_mr : 1e-6), mr);
        CUDA_CHECK(cudaFree(d_xm));
        CUDA_CHECK(cudaFree(d_toks_got));
        CUDA_CHECK(cudaFree(d_toks_ref));
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_tr));
    CUDA_CHECK(cudaFree(d_hi_nib));
    CUDA_CHECK(cudaFree(d_scr_scales));
    CUDA_CHECK(cudaFree(d_tok_ref));
    CUDA_CHECK(cudaFree(d_tok_got));
}

void run_gemv_dense_r1_r4(const TestArgs& args, int& fails) {
    const int32_t k_dim = 2048;
    const int32_t n_dim = 1024;
    const int32_t row_list[2] = {1, 4};

    Xorshift32 rng(0xD345u);
    std::vector<half> h_w((size_t)n_dim * k_dim);
    fill_rand_f16(h_w, rng, -0.25f, 0.25f);

    half* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_x((size_t)rows * k_dim);
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);

        std::vector<float> h_ref((size_t)rows * n_dim, 0.0f);
        for (int32_t r = 0; r < rows; ++r) {
            const half* xr = h_x.data() + (size_t)r * k_dim;
            for (int32_t n = 0; n < n_dim; ++n) {
                const half* wn = h_w.data() + (size_t)n * k_dim;
                float acc = 0.0f;
                for (int32_t k = 0; k < k_dim; ++k) {
                    acc = std::fma(f16_to_f32(xr[k]), f16_to_f32(wn[k]), acc);
                }
                h_ref[(size_t)r * n_dim + n] = acc;
            }
        }

        half *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * n_dim * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_dense(d_x, d_w, d_y, rows, k_dim, n_dim, 0, nullptr));
        }, args.warmup, args.iters);
        if (rows == 1) us_r1 = us;

        std::vector<half> h_y((size_t)rows * n_dim);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats err = compute_err_f16(h_y.data(), h_ref.data(), h_y.size());
        worst_abs = std::max(worst_abs, err.max_abs);
        worst_rel = std::max(worst_rel, err.rel_l2);
        if (!(err.rel_l2 < 1.0e-2f && err.max_abs < 0.10f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
    }

    double bytes = (double)((size_t)n_dim * k_dim + k_dim + n_dim) * 2.0;
    report_case("gemv_dense_r1_r4", all_ok, worst_abs, worst_rel, us_r1, bytes, 0.0, fails);
    CUDA_CHECK(cudaFree(d_w));
}

void run_exl3_qkv_deinterleave_r1_r4(const TestArgs& args, int& fails) {
    const int32_t k_dim = 1024;
    const int32_t head_dim = 128;
    const int32_t num_q_heads = 2;
    const int32_t q_n = num_q_heads * 2 * head_dim;  // 512
    const int32_t k_n = 256;
    const int32_t v_n = 256;
    const int32_t bpw = 4;
    const int32_t row_list[2] = {1, 4};

    Xorshift32 rng(0x9C70u);
    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };

    const size_t q_u32 = ((size_t)(k_dim >> 4) * (size_t)(q_n >> 4)) * (size_t)(8 * bpw);
    const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_q_tr(q_u32), h_k_tr(kv_u32), h_v_tr(kv_u32);
    exl3_ref::fill_rand_trellis(h_q_tr, rng);
    exl3_ref::fill_rand_trellis(h_k_tr, rng);
    exl3_ref::fill_rand_trellis(h_v_tr, rng);

    std::vector<half> h_q_suh, h_q_svh, h_k_suh, h_k_svh, h_v_suh, h_v_svh;
    make_signs(h_q_suh, k_dim, 1.0f); make_signs(h_q_svh, q_n, 0.25f);
    make_signs(h_k_suh, k_dim, 1.0f); make_signs(h_k_svh, k_n, 0.25f);
    make_signs(h_v_suh, k_dim, 1.0f); make_signs(h_v_svh, v_n, 0.25f);

    std::vector<float> h_qw, h_kw, h_vw;
    exl3_ref::dequant_exl3_cb0(h_q_tr.data(), k_dim, q_n, bpw, h_qw);
    exl3_ref::dequant_exl3_cb0(h_k_tr.data(), k_dim, k_n, bpw, h_kw);
    exl3_ref::dequant_exl3_cb0(h_v_tr.data(), k_dim, v_n, bpw, h_vw);

    uint32_t *d_q_tr = nullptr, *d_k_tr = nullptr, *d_v_tr = nullptr;
    half *d_q_suh = nullptr, *d_q_svh = nullptr;
    half *d_k_suh = nullptr, *d_k_svh = nullptr;
    half *d_v_suh = nullptr, *d_v_svh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_tr, q_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_k_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_svh, (size_t)q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_svh, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_svh, (size_t)v_n * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q_tr, h_q_tr.data(), q_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_tr, h_k_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_tr, h_v_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_suh, h_q_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_svh, h_q_svh.data(), (size_t)q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_suh, h_k_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_svh, h_k_svh.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_suh, h_v_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_svh, h_v_svh.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_x((size_t)rows * k_dim);
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);

        std::vector<float> ref_qg, ref_k, ref_v;
        ref_exl3_had_f32(h_x, h_qw, h_q_suh, h_q_svh, rows, k_dim, q_n, ref_qg);
        ref_exl3_had_f32(h_x, h_kw, h_k_suh, h_k_svh, rows, k_dim, k_n, ref_k);
        ref_exl3_had_f32(h_x, h_vw, h_v_suh, h_v_svh, rows, k_dim, v_n, ref_v);

        const int32_t q_half_n = q_n / 2;
        std::vector<float> ref_q((size_t)rows * q_half_n), ref_g((size_t)rows * q_half_n);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t h = 0; h < num_q_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref_q[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                        ref_qg[(size_t)r * q_n + (size_t)(2 * h) * head_dim + d];
                    ref_g[(size_t)r * q_half_n + (size_t)h * head_dim + d] =
                        ref_qg[(size_t)r * q_n + (size_t)(2 * h + 1) * head_dim + d];
                }
            }
        }

        half *d_x = nullptr, *d_q_out = nullptr, *d_g_out = nullptr, *d_k_out = nullptr, *d_v_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q_out, (size_t)rows * q_half_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_g_out, (size_t)rows * q_half_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k_out, (size_t)rows * k_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v_out, (size_t)rows * v_n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
                d_x,
                d_q_tr, d_q_suh, d_q_svh, d_q_out, d_g_out, q_n, bpw, head_dim,
                d_k_tr, d_k_suh, d_k_svh, d_k_out, k_n, bpw,
                d_v_tr, d_v_suh, d_v_svh, d_v_out, v_n, bpw,
                rows, k_dim, 0, nullptr));
        }, args.warmup, args.iters);
        if (rows == 1) us_r1 = us;

        std::vector<half> got_q((size_t)rows * q_half_n), got_g((size_t)rows * q_half_n);
        std::vector<half> got_k((size_t)rows * k_n), got_v((size_t)rows * v_n);
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q_out, got_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_g.data(), d_g_out, got_g.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_k.data(), d_k_out, got_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_v.data(), d_v_out, got_v.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats eq = compute_err_f16(got_q.data(), ref_q.data(), got_q.size());
        ErrStats eg = compute_err_f16(got_g.data(), ref_g.data(), got_g.size());
        ErrStats ek = compute_err_f16(got_k.data(), ref_k.data(), got_k.size());
        ErrStats ev = compute_err_f16(got_v.data(), ref_v.data(), got_v.size());
        float ma = std::max(std::max(eq.max_abs, eg.max_abs), std::max(ek.max_abs, ev.max_abs));
        float rl = std::max(std::max(eq.rel_l2, eg.rel_l2), std::max(ek.rel_l2, ev.rel_l2));
        worst_abs = std::max(worst_abs, ma);
        worst_rel = std::max(worst_rel, rl);
        if (!(rl < 3.0e-2f && ma < 0.30f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_q_out));
        CUDA_CHECK(cudaFree(d_g_out));
        CUDA_CHECK(cudaFree(d_k_out));
        CUDA_CHECK(cudaFree(d_v_out));
    }

    double bytes = (double)(q_u32 + kv_u32 * 2) * 4.0;
    report_case("exl3_qkv_deinterleave_r1_r4", all_ok, worst_abs, worst_rel, us_r1, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q_tr)); CUDA_CHECK(cudaFree(d_k_tr)); CUDA_CHECK(cudaFree(d_v_tr));
    CUDA_CHECK(cudaFree(d_q_suh)); CUDA_CHECK(cudaFree(d_q_svh));
    CUDA_CHECK(cudaFree(d_k_suh)); CUDA_CHECK(cudaFree(d_k_svh));
    CUDA_CHECK(cudaFree(d_v_suh)); CUDA_CHECK(cudaFree(d_v_svh));
}

void run_exl3_dual_r1_r4(const TestArgs& args, int& fails) {
    const int32_t k_dim = 1024;
    const int32_t n_a = 512;
    const int32_t n_b = 256;
    const int32_t bpw_a = 4;
    const int32_t bpw_b = 4;
    const int32_t row_list[2] = {1, 4};

    Xorshift32 rng(0xD0A1u);
    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };

    const size_t a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw_a);
    const size_t b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw_b);
    std::vector<uint32_t> h_a_tr(a_u32), h_b_tr(b_u32);
    exl3_ref::fill_rand_trellis(h_a_tr, rng);
    exl3_ref::fill_rand_trellis(h_b_tr, rng);

    std::vector<half> h_a_suh, h_a_svh, h_b_suh, h_b_svh;
    make_signs(h_a_suh, k_dim, 1.0f); make_signs(h_a_svh, n_a, 0.25f);
    make_signs(h_b_suh, k_dim, 1.0f); make_signs(h_b_svh, n_b, 0.25f);

    std::vector<float> h_wa, h_wb;
    exl3_ref::dequant_exl3_cb0(h_a_tr.data(), k_dim, n_a, bpw_a, h_wa);
    exl3_ref::dequant_exl3_cb0(h_b_tr.data(), k_dim, n_b, bpw_b, h_wb);

    uint32_t *d_a_tr = nullptr, *d_b_tr = nullptr;
    half *d_a_suh = nullptr, *d_a_svh = nullptr, *d_b_suh = nullptr, *d_b_svh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a_tr, a_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_tr, b_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_a_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_svh, (size_t)n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b_svh, (size_t)n_b * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_a_tr, h_a_tr.data(), a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_tr, h_b_tr.data(), b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_suh, h_a_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_svh, h_a_svh.data(), (size_t)n_a * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_suh, h_b_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_svh, h_b_svh.data(), (size_t)n_b * sizeof(half), cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_r1 = 0.0f;
    bool all_ok = true;

    for (int ri = 0; ri < 2; ++ri) {
        const int32_t rows = row_list[ri];
        std::vector<half> h_x((size_t)rows * k_dim);
        fill_rand_f16(h_x, rng, -0.35f, 0.35f);

        std::vector<float> ref_a, ref_b;
        ref_exl3_had_f32(h_x, h_wa, h_a_suh, h_a_svh, rows, k_dim, n_a, ref_a);
        ref_exl3_had_f32(h_x, h_wb, h_b_suh, h_b_svh, rows, k_dim, n_b, ref_b);

        half *d_x = nullptr, *d_ya = nullptr, *d_yb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * n_a * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * n_b * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

        CudaTimer timer;
        float us = timer.measure_us([&]() {
            ES_CHECK(es_gemv_exl3_had_dual(
                d_x,
                d_a_tr, d_a_suh, d_a_svh, d_ya, n_a, bpw_a,
                d_b_tr, d_b_suh, d_b_svh, d_yb, n_b, bpw_b,
                rows, k_dim, 0, nullptr));
        }, args.warmup, args.iters);
        if (rows == 1) us_r1 = us;

        std::vector<half> got_a((size_t)rows * n_a), got_b((size_t)rows * n_b);
        CUDA_CHECK(cudaMemcpy(got_a.data(), d_ya, got_a.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_b.data(), d_yb, got_b.size() * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats ea = compute_err_f16(got_a.data(), ref_a.data(), got_a.size());
        ErrStats eb = compute_err_f16(got_b.data(), ref_b.data(), got_b.size());
        float ma = std::max(ea.max_abs, eb.max_abs);
        float rl = std::max(ea.rel_l2, eb.rel_l2);
        worst_abs = std::max(worst_abs, ma);
        worst_rel = std::max(worst_rel, rl);
        if (!(rl < 3.0e-2f && ma < 0.30f)) all_ok = false;

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_ya));
        CUDA_CHECK(cudaFree(d_yb));
    }

    double bytes = (double)(a_u32 + b_u32) * 4.0;
    report_case("exl3_dual_r1_r4", all_ok, worst_abs, worst_rel, us_r1, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_a_tr)); CUDA_CHECK(cudaFree(d_b_tr));
    CUDA_CHECK(cudaFree(d_a_suh)); CUDA_CHECK(cudaFree(d_a_svh));
    CUDA_CHECK(cudaFree(d_b_suh)); CUDA_CHECK(cudaFree(d_b_svh));
}

void run_mtp_shortlist_r1(const TestArgs& args, int& fails) {
    const int32_t k_dim = 1024;
    const int32_t n_dim = 4096;
    const int32_t bpw = 4;
    const int32_t nb = n_dim >> 7;  // 32 blocks of 128 tokens
    const int32_t num_hot = 8;
    const int32_t target_blk = 17;

    Xorshift32 rng(0x5407u);
    std::vector<half> h_suh((size_t)k_dim), h_svh((size_t)n_dim);
    for (int32_t i = 0; i < k_dim; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
    for (int32_t i = 0; i < n_dim; ++i) h_svh[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
    // Boost one token in target_blk so argmax is uniquely in target_blk.
    h_svh[(size_t)target_blk * 128 + 37] = f32_to_f16(8.0f);

    const size_t trellis_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_dim >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_trellis(trellis_u32);
    exl3_ref::fill_rand_trellis(h_trellis, rng);

    half *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_proto = nullptr;
    uint32_t* d_tr = nullptr;
    uint16_t *d_pinned = nullptr, *d_hot = nullptr;
    int32_t *d_tok_full = nullptr, *d_tok_short = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh, (size_t)n_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tr, trellis_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_proto, (size_t)nb * k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pinned, 2 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_hot, (size_t)num_hot * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_full, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_short, sizeof(int32_t)));

    const uint16_t h_pinned[2] = {0u, 1u};
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), (size_t)n_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tr, h_trellis.data(), trellis_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pinned, h_pinned, sizeof(h_pinned), cudaMemcpyHostToDevice));

    ES_CHECK(es_mtp_build_block_prototypes_exl3_f16(d_tr, d_suh, d_svh, d_proto, k_dim, n_dim, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Build x aligned with target_blk's prototype so target_blk is guaranteed in top-k hot blocks.
    std::vector<half> h_proto_tgt((size_t)k_dim);
    CUDA_CHECK(cudaMemcpy(h_proto_tgt.data(), d_proto + (size_t)target_blk * k_dim,
                          (size_t)k_dim * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<half> h_x((size_t)k_dim);
    for (int32_t i = 0; i < k_dim; ++i) {
        h_x[i] = f32_to_f16(f16_to_f32(h_proto_tgt[i]) + rng.next_f32(-0.02f, 0.02f));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_full, k_dim, n_dim, bpw, 0, nullptr, 0, nullptr));
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_mtp_select_hot_blocks_f16(d_x, d_proto, d_pinned, 2, d_hot, num_hot, nb, k_dim, nullptr));
        ES_CHECK(es_gemv_exl3_argmax_f16(d_x, d_tr, d_suh, d_svh, d_tok_short, k_dim, n_dim, bpw, 0, d_hot, num_hot, nullptr));
    }, args.warmup, args.iters);

    std::vector<uint16_t> h_hot((size_t)num_hot);
    int32_t tok_full = -1, tok_short = -2;
    CUDA_CHECK(cudaMemcpy(h_hot.data(), d_hot, (size_t)num_hot * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tok_full, d_tok_full, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tok_short, d_tok_short, sizeof(int32_t), cudaMemcpyDeviceToHost));

    bool has_p0 = false, has_p1 = false, has_tgt = false, valid_unique = true;
    for (int32_t i = 0; i < num_hot; ++i) {
        if (h_hot[i] >= (uint16_t)nb) valid_unique = false;
        if (h_hot[i] == 0u) has_p0 = true;
        if (h_hot[i] == 1u) has_p1 = true;
        if (h_hot[i] == (uint16_t)target_blk) has_tgt = true;
        for (int32_t j = i + 1; j < num_hot; ++j) {
            if (h_hot[i] == h_hot[j]) valid_unique = false;
        }
    }
    bool pass = valid_unique && has_p0 && has_p1 && has_tgt && (tok_short == tok_full);
    double bytes = (double)nb * (double)k_dim * 2.0 + (double)num_hot * (double)(k_dim * 128 * bpw) / 8.0;
    report_case("mtp_shortlist_r1", pass, pass ? 0.0f : (float)std::abs(tok_short - tok_full), 0.0f, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_suh)); CUDA_CHECK(cudaFree(d_svh));
    CUDA_CHECK(cudaFree(d_tr)); CUDA_CHECK(cudaFree(d_proto));
    CUDA_CHECK(cudaFree(d_pinned)); CUDA_CHECK(cudaFree(d_hot));
    CUDA_CHECK(cudaFree(d_tok_full)); CUDA_CHECK(cudaFree(d_tok_short));
}

void run_exl3_decode_determinism_and_nan_poison(int& fails) {
    const int32_t k_dim = 1024;
    const int32_t head_dim = 128;
    const int32_t num_q_heads = 2;
    const int32_t q_n = num_q_heads * 2 * head_dim;  // 512
    const int32_t q_half_n = q_n / 2;                // 256
    const int32_t k_n = 256;
    const int32_t v_n = 256;
    const int32_t bpw = 4;
    const int32_t rows = 1;
    constexpr int kRuns = 10;

    Xorshift32 rng(0xDE7E01u);
    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };
    auto poison_f16 = [&](half* d_ptr, size_t n, bool verify_landed) -> bool {
        std::vector<uint16_t> h_nan(n, 0x7E00u);
        CUDA_CHECK(cudaMemcpy(d_ptr, h_nan.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (!verify_landed || n == 0) return true;
        half probe;
        CUDA_CHECK(cudaMemcpy(&probe, d_ptr, sizeof(half), cudaMemcpyDeviceToHost));
        return std::isnan(f16_to_f32(probe));
    };
    auto has_nan_or_inf = [&](const std::vector<half>& v) -> bool {
        for (half h : v) {
            float f = f16_to_f32(h);
            if (std::isnan(f) || std::isinf(f)) return true;
        }
        return false;
    };

    std::vector<half> h_x((size_t)rows * k_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);

    const size_t q_u32 = ((size_t)(k_dim >> 4) * (size_t)(q_n >> 4)) * (size_t)(8 * bpw);
    const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_q_tr(q_u32), h_k_tr(kv_u32), h_v_tr(kv_u32);
    exl3_ref::fill_rand_trellis(h_q_tr, rng);
    exl3_ref::fill_rand_trellis(h_k_tr, rng);
    exl3_ref::fill_rand_trellis(h_v_tr, rng);

    std::vector<half> h_q_suh, h_q_svh, h_k_suh, h_k_svh, h_v_suh, h_v_svh;
    make_signs(h_q_suh, k_dim, 1.0f); make_signs(h_q_svh, q_n, 0.25f);
    make_signs(h_k_suh, k_dim, 1.0f); make_signs(h_k_svh, k_n, 0.25f);
    make_signs(h_v_suh, k_dim, 1.0f); make_signs(h_v_svh, v_n, 0.25f);

    uint32_t *d_q_tr = nullptr, *d_k_tr = nullptr, *d_v_tr = nullptr;
    half *d_x = nullptr, *d_wx = nullptr;
    half *d_q_suh = nullptr, *d_q_svh = nullptr;
    half *d_k_suh = nullptr, *d_k_svh = nullptr;
    half *d_v_suh = nullptr, *d_v_svh = nullptr;
    half *d_qg_sep = nullptr, *d_k_sep = nullptr, *d_v_sep = nullptr;
    half *d_q_out = nullptr, *d_g_out = nullptr, *d_k_out = nullptr, *d_v_out = nullptr;
    half *d_ya = nullptr, *d_yb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_tr, q_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_k_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_svh, (size_t)q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_svh, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_suh, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_svh, (size_t)v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qg_sep, (size_t)rows * q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_sep, (size_t)rows * k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_sep, (size_t)rows * v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_out, (size_t)rows * q_half_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g_out, (size_t)rows * q_half_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_out, (size_t)rows * k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_out, (size_t)rows * v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ya, (size_t)rows * q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_yb, (size_t)rows * k_n * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_tr, h_q_tr.data(), q_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_tr, h_k_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_tr, h_v_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_suh, h_q_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_svh, h_q_svh.data(), (size_t)q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_suh, h_k_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_svh, h_k_svh.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_suh, h_v_suh.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_svh, h_v_svh.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

    bool ok = true;

    // 1. es_gemv_exl3_had: 10-run bit-exact determinism + NaN poison
    std::vector<half> ref_qg_sep((size_t)rows * q_n), cur_qg((size_t)rows * q_n);
    for (int run = 0; run < kRuns; ++run) {
        if (!poison_f16(d_wx, h_x.size(), run == 0)) ok = false;
        if (!poison_f16(d_qg_sep, ref_qg_sep.size(), run == 0)) ok = false;
        ES_CHECK(es_gemv_exl3_had(d_x, d_q_tr, d_q_suh, d_q_svh, d_wx, d_qg_sep, rows, k_dim, q_n, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_qg.data(), d_qg_sep, cur_qg.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (has_nan_or_inf(cur_qg)) ok = false;
        if (run == 0) {
            ref_qg_sep = cur_qg;
        } else if (std::memcmp(cur_qg.data(), ref_qg_sep.data(), cur_qg.size() * sizeof(half)) != 0) {
            ok = false;
        }
    }
    // Separate K and V calls for cross-path equivalence vs es_gemv_exl3_had_qkv_deinterleave.
    if (!poison_f16(d_wx, h_x.size(), false) || !poison_f16(d_k_sep, (size_t)rows * k_n, true)) ok = false;
    ES_CHECK(es_gemv_exl3_had(d_x, d_k_tr, d_k_suh, d_k_svh, d_wx, d_k_sep, rows, k_dim, k_n, bpw, 0, nullptr));
    if (!poison_f16(d_wx, h_x.size(), false) || !poison_f16(d_v_sep, (size_t)rows * v_n, true)) ok = false;
    ES_CHECK(es_gemv_exl3_had(d_x, d_v_tr, d_v_suh, d_v_svh, d_wx, d_v_sep, rows, k_dim, v_n, bpw, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> ref_k_sep((size_t)rows * k_n), ref_v_sep((size_t)rows * v_n);
    CUDA_CHECK(cudaMemcpy(ref_k_sep.data(), d_k_sep, ref_k_sep.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_v_sep.data(), d_v_sep, ref_v_sep.size() * sizeof(half), cudaMemcpyDeviceToHost));
    if (has_nan_or_inf(ref_k_sep) || has_nan_or_inf(ref_v_sep)) ok = false;

    // 2. es_gemv_exl3_had_qkv_deinterleave: 10-run bit-exact determinism + NaN poison
    std::vector<half> ref_q((size_t)rows * q_half_n), ref_g((size_t)rows * q_half_n);
    std::vector<half> ref_k((size_t)rows * k_n), ref_v((size_t)rows * v_n);
    std::vector<half> cur_q(ref_q.size()), cur_g(ref_g.size()), cur_k(ref_k.size()), cur_v(ref_v.size());
    for (int run = 0; run < kRuns; ++run) {
        if (!poison_f16(d_q_out, cur_q.size(), run == 0)) ok = false;
        if (!poison_f16(d_g_out, cur_g.size(), run == 0)) ok = false;
        if (!poison_f16(d_k_out, cur_k.size(), run == 0)) ok = false;
        if (!poison_f16(d_v_out, cur_v.size(), run == 0)) ok = false;
        ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
            d_x,
            d_q_tr, d_q_suh, d_q_svh, d_q_out, d_g_out, q_n, bpw, head_dim,
            d_k_tr, d_k_suh, d_k_svh, d_k_out, k_n, bpw,
            d_v_tr, d_v_suh, d_v_svh, d_v_out, v_n, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_q.data(), d_q_out, cur_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_g.data(), d_g_out, cur_g.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_k.data(), d_k_out, cur_k.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_v.data(), d_v_out, cur_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (has_nan_or_inf(cur_q) || has_nan_or_inf(cur_g) || has_nan_or_inf(cur_k) || has_nan_or_inf(cur_v)) {
            ok = false;
        }
        if (run == 0) {
            ref_q = cur_q; ref_g = cur_g; ref_k = cur_k; ref_v = cur_v;
        } else if (std::memcmp(cur_q.data(), ref_q.data(), cur_q.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_g.data(), ref_g.data(), cur_g.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_k.data(), ref_k.data(), cur_k.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_v.data(), ref_v.data(), cur_v.size() * sizeof(half)) != 0) {
            ok = false;
        }
    }

    // Cross-path equivalence: qkv_deinterleave vs 3 separate es_gemv_exl3_had calls (<= 5e-3)
    float max_xerr = 0.0f;
    for (int32_t h = 0; h < num_q_heads; ++h) {
        for (int32_t d = 0; d < head_dim; ++d) {
            float dq = std::fabs(f16_to_f32(ref_q[(size_t)h * head_dim + d]) -
                                 f16_to_f32(ref_qg_sep[(size_t)(2 * h) * head_dim + d]));
            float dg = std::fabs(f16_to_f32(ref_g[(size_t)h * head_dim + d]) -
                                 f16_to_f32(ref_qg_sep[(size_t)(2 * h + 1) * head_dim + d]));
            max_xerr = std::max(max_xerr, std::max(dq, dg));
        }
    }
    for (int32_t i = 0; i < k_n; ++i) {
        max_xerr = std::max(max_xerr, std::fabs(f16_to_f32(ref_k[i]) - f16_to_f32(ref_k_sep[i])));
    }
    for (int32_t i = 0; i < v_n; ++i) {
        max_xerr = std::max(max_xerr, std::fabs(f16_to_f32(ref_v[i]) - f16_to_f32(ref_v_sep[i])));
    }
    if (max_xerr > 5.0e-3f) ok = false;

    // 3. es_gemv_exl3_had_dual: 10-run bit-exact determinism + NaN poison
    std::vector<half> ref_ya((size_t)rows * q_n), ref_yb((size_t)rows * k_n);
    std::vector<half> cur_ya(ref_ya.size()), cur_yb(ref_yb.size());
    for (int run = 0; run < kRuns; ++run) {
        if (!poison_f16(d_ya, cur_ya.size(), run == 0)) ok = false;
        if (!poison_f16(d_yb, cur_yb.size(), run == 0)) ok = false;
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x,
            d_q_tr, d_q_suh, d_q_svh, d_ya, q_n, bpw,
            d_k_tr, d_k_suh, d_k_svh, d_yb, k_n, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_ya.data(), d_ya, cur_ya.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_yb.data(), d_yb, cur_yb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        if (has_nan_or_inf(cur_ya) || has_nan_or_inf(cur_yb)) ok = false;
        if (run == 0) {
            ref_ya = cur_ya; ref_yb = cur_yb;
        } else if (std::memcmp(cur_ya.data(), ref_ya.data(), cur_ya.size() * sizeof(half)) != 0 ||
                   std::memcmp(cur_yb.data(), ref_yb.data(), cur_yb.size() * sizeof(half)) != 0) {
            ok = false;
        }
    }

    report_case("exl3_decode_determinism_and_nan_poison", ok, max_xerr, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_q_tr)); CUDA_CHECK(cudaFree(d_k_tr)); CUDA_CHECK(cudaFree(d_v_tr));
    CUDA_CHECK(cudaFree(d_q_suh)); CUDA_CHECK(cudaFree(d_q_svh));
    CUDA_CHECK(cudaFree(d_k_suh)); CUDA_CHECK(cudaFree(d_k_svh));
    CUDA_CHECK(cudaFree(d_v_suh)); CUDA_CHECK(cudaFree(d_v_svh));
    CUDA_CHECK(cudaFree(d_qg_sep)); CUDA_CHECK(cudaFree(d_k_sep)); CUDA_CHECK(cudaFree(d_v_sep));
    CUDA_CHECK(cudaFree(d_q_out)); CUDA_CHECK(cudaFree(d_g_out));
    CUDA_CHECK(cudaFree(d_k_out)); CUDA_CHECK(cudaFree(d_v_out));
    CUDA_CHECK(cudaFree(d_ya)); CUDA_CHECK(cudaFree(d_yb));
}

// Regression test for single-row (rows=1) split-K (num_sk >= 4) arrival-order
// non-associativity in gemv_exl3_wide.cu, gemv_exl3_dual.cu, and gemv_exl3_qkv.cu.
void run_exl3_gemv_r1_splitk_bit_exact_det20(int& fails) {
    constexpr int kRuns = 20;
    const int32_t rows = 1, k_dim = 2048;
    const int32_t n_a = 8192, n_b = 6144;
    const int32_t q_n = 8192, k_n = 1024, v_n = 1024, head_dim = 256, bpw = 4;
    Xorshift32 rng(0x5B17C4u);

    auto make_signs = [&](std::vector<half>& v, int32_t n, float scale) {
        v.resize((size_t)n);
        for (int32_t i = 0; i < n; ++i) {
            v[i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale);
        }
    };

    std::vector<half> h_x((size_t)k_dim);
    fill_rand_f16(h_x, rng, -0.4f, 0.4f);

    const size_t a_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_a >> 4)) * (size_t)(8 * bpw);
    const size_t b_u32 = ((size_t)(k_dim >> 4) * (size_t)(n_b >> 4)) * (size_t)(8 * bpw);
    const size_t kv_u32 = ((size_t)(k_dim >> 4) * (size_t)(k_n >> 4)) * (size_t)(8 * bpw);
    std::vector<uint32_t> h_a_tr(a_u32), h_b_tr(b_u32), h_k_tr(kv_u32), h_v_tr(kv_u32);
    exl3_ref::fill_rand_trellis(h_a_tr, rng);
    exl3_ref::fill_rand_trellis(h_b_tr, rng);
    exl3_ref::fill_rand_trellis(h_k_tr, rng);
    exl3_ref::fill_rand_trellis(h_v_tr, rng);

    std::vector<half> h_suh_a, h_svh_a, h_suh_b, h_svh_b, h_suh_k, h_svh_k, h_suh_v, h_svh_v;
    make_signs(h_suh_a, k_dim, 1.0f); make_signs(h_svh_a, n_a, 0.25f);
    make_signs(h_suh_b, k_dim, 1.0f); make_signs(h_svh_b, n_b, 0.25f);
    make_signs(h_suh_k, k_dim, 1.0f); make_signs(h_svh_k, k_n, 0.25f);
    make_signs(h_suh_v, k_dim, 1.0f); make_signs(h_svh_v, v_n, 0.25f);

    uint32_t *d_a_tr = nullptr, *d_b_tr = nullptr, *d_k_tr = nullptr, *d_v_tr = nullptr;
    half *d_x = nullptr, *d_wx = nullptr;
    half *d_suh_a = nullptr, *d_svh_a = nullptr, *d_suh_b = nullptr, *d_svh_b = nullptr;
    half *d_suh_k = nullptr, *d_svh_k = nullptr, *d_suh_v = nullptr, *d_svh_v = nullptr;
    half *d_ya = nullptr, *d_yb = nullptr, *d_q = nullptr, *d_g = nullptr, *d_k = nullptr, *d_v = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_wx, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a_tr, a_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_tr, b_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_k_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v_tr, kv_u32 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_suh_a, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_a, (size_t)n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh_b, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_b, (size_t)n_b * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh_k, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_k, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh_v, (size_t)k_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_svh_v, (size_t)v_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ya, (size_t)n_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_yb, (size_t)n_b * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)(q_n / 2) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g, (size_t)(q_n / 2) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, (size_t)k_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, (size_t)v_n * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_tr, h_a_tr.data(), a_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_tr, h_b_tr.data(), b_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_tr, h_k_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_tr, h_v_tr.data(), kv_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_a, h_suh_a.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_a, h_svh_a.data(), (size_t)n_a * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_b, h_suh_b.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_b, h_svh_b.data(), (size_t)n_b * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_k, h_suh_k.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_k, h_svh_k.data(), (size_t)k_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh_v, h_suh_v.data(), (size_t)k_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_svh_v, h_svh_v.data(), (size_t)v_n * sizeof(half), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<half> ref_w((size_t)n_a), cur_w((size_t)n_a);
    std::vector<half> ref_da((size_t)n_a), cur_da((size_t)n_a), ref_db((size_t)n_b), cur_db((size_t)n_b);
    std::vector<half> ref_q((size_t)(q_n / 2)), cur_q((size_t)(q_n / 2));
    std::vector<half> ref_g((size_t)(q_n / 2)), cur_g((size_t)(q_n / 2));
    std::vector<half> ref_k((size_t)k_n), cur_k((size_t)k_n), ref_v((size_t)v_n), cur_v((size_t)v_n);

    for (int run = 0; run < kRuns; ++run) {
        CUDA_CHECK(cudaMemset(d_ya, 0x7E, (size_t)n_a * sizeof(half)));
        ES_CHECK(es_gemv_exl3_had(d_x, d_a_tr, d_suh_a, d_svh_a, d_wx, d_ya, rows, k_dim, n_a, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_w.data(), d_ya, (size_t)n_a * sizeof(half), cudaMemcpyDeviceToHost));
        if (run == 0) ref_w = cur_w;
        else if (std::memcmp(ref_w.data(), cur_w.data(), (size_t)n_a * sizeof(half)) != 0) ok = false;

        CUDA_CHECK(cudaMemset(d_ya, 0x7E, (size_t)n_a * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_yb, 0x7E, (size_t)n_b * sizeof(half)));
        ES_CHECK(es_gemv_exl3_had_dual(
            d_x, d_a_tr, d_suh_a, d_svh_a, d_ya, n_a, bpw,
            d_b_tr, d_suh_b, d_svh_b, d_yb, n_b, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_da.data(), d_ya, (size_t)n_a * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_db.data(), d_yb, (size_t)n_b * sizeof(half), cudaMemcpyDeviceToHost));
        if (run == 0) { ref_da = cur_da; ref_db = cur_db; }
        else if (std::memcmp(ref_da.data(), cur_da.data(), (size_t)n_a * sizeof(half)) != 0 ||
                 std::memcmp(ref_db.data(), cur_db.data(), (size_t)n_b * sizeof(half)) != 0) ok = false;

        CUDA_CHECK(cudaMemset(d_q, 0x7E, (size_t)(q_n / 2) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_g, 0x7E, (size_t)(q_n / 2) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_k, 0x7E, (size_t)k_n * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_v, 0x7E, (size_t)v_n * sizeof(half)));
        ES_CHECK(es_gemv_exl3_had_qkv_deinterleave(
            d_x,
            d_a_tr, d_suh_a, d_svh_a, d_q, d_g, q_n, bpw, head_dim,
            d_k_tr, d_suh_k, d_svh_k, d_k, k_n, bpw,
            d_v_tr, d_suh_v, d_svh_v, d_v, v_n, bpw,
            rows, k_dim, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(cur_q.data(), d_q, (size_t)(q_n / 2) * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_g.data(), d_g, (size_t)(q_n / 2) * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_k.data(), d_k, (size_t)k_n * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cur_v.data(), d_v, (size_t)v_n * sizeof(half), cudaMemcpyDeviceToHost));
        if (run == 0) { ref_q = cur_q; ref_g = cur_g; ref_k = cur_k; ref_v = cur_v; }
        else if (std::memcmp(ref_q.data(), cur_q.data(), (size_t)(q_n / 2) * sizeof(half)) != 0 ||
                 std::memcmp(ref_g.data(), cur_g.data(), (size_t)(q_n / 2) * sizeof(half)) != 0 ||
                 std::memcmp(ref_k.data(), cur_k.data(), (size_t)k_n * sizeof(half)) != 0 ||
                 std::memcmp(ref_v.data(), cur_v.data(), (size_t)v_n * sizeof(half)) != 0) ok = false;
    }

    report_case("exl3_gemv_r1_splitk_bit_exact_det20", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wx));
    CUDA_CHECK(cudaFree(d_a_tr)); CUDA_CHECK(cudaFree(d_b_tr));
    CUDA_CHECK(cudaFree(d_k_tr)); CUDA_CHECK(cudaFree(d_v_tr));
    CUDA_CHECK(cudaFree(d_suh_a)); CUDA_CHECK(cudaFree(d_svh_a));
    CUDA_CHECK(cudaFree(d_suh_b)); CUDA_CHECK(cudaFree(d_svh_b));
    CUDA_CHECK(cudaFree(d_suh_k)); CUDA_CHECK(cudaFree(d_svh_k));
    CUDA_CHECK(cudaFree(d_suh_v)); CUDA_CHECK(cudaFree(d_svh_v));
    CUDA_CHECK(cudaFree(d_ya)); CUDA_CHECK(cudaFree(d_yb));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v));
}

void run_moe_multirow_deadzone_parity_case(
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t num_experts,
    int32_t top_k, int32_t bpw, const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x4B00u ^ ((uint32_t)rows << 8) ^ (uint32_t)top_k);
    std::vector<half> h_x((size_t)rows * hidden_dim);
    fill_rand_f16(h_x, rng, -0.35f, 0.35f);

    std::vector<int32_t> h_eids((size_t)rows * top_k);
    std::vector<float> h_wts((size_t)rows * top_k);
    for (int32_t r = 0; r < rows; ++r) {
        int32_t base_e = (int32_t)(rng.next_u32() % (uint32_t)num_experts);
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t ek = (base_e + k) % num_experts;
            float wk = rng.next_f32(0.2f, 1.0f);
            h_eids[(size_t)r * top_k + k] = ek;
            h_wts[(size_t)r * top_k + k] = wk;
            wsum += wk;
        }
        for (int32_t k = 0; k < top_k; ++k) {
            h_wts[(size_t)r * top_k + k] /= wsum;
        }
    }

    const size_t gu_u32 = ((size_t)(hidden_dim >> 4) * (size_t)(inter_dim >> 4)) * (size_t)(8 * bpw);
    const size_t dn_u32 = ((size_t)(inter_dim >> 4) * (size_t)(hidden_dim >> 4)) * (size_t)(8 * bpw);

    std::vector<std::vector<float>> h_wg(num_experts), h_wu(num_experts), h_wd(num_experts);
    std::vector<std::vector<half>> h_gsuh(num_experts), h_gsvh(num_experts);
    std::vector<std::vector<half>> h_usuh(num_experts), h_usvh(num_experts);
    std::vector<std::vector<half>> h_dsuh(num_experts), h_dsvh(num_experts);

    std::vector<uint32_t*> d_gtr(num_experts), d_utr(num_experts), d_dtr(num_experts);
    std::vector<half*> d_gsuh(num_experts), d_gsvh(num_experts);
    std::vector<half*> d_usuh(num_experts), d_usvh(num_experts);
    std::vector<half*> d_dsuh(num_experts), d_dsvh(num_experts);

    for (int32_t e = 0; e < num_experts; ++e) {
        std::vector<uint32_t> tr_g(gu_u32), tr_u(gu_u32), tr_d(dn_u32);
        exl3_ref::fill_rand_trellis(tr_g, rng);
        exl3_ref::fill_rand_trellis(tr_u, rng);
        exl3_ref::fill_rand_trellis(tr_d, rng);
        exl3_ref::dequant_exl3_cb0(tr_g.data(), hidden_dim, inter_dim, bpw, h_wg[e]);
        exl3_ref::dequant_exl3_cb0(tr_u.data(), hidden_dim, inter_dim, bpw, h_wu[e]);
        exl3_ref::dequant_exl3_cb0(tr_d.data(), inter_dim, hidden_dim, bpw, h_wd[e]);

        h_gsuh[e].resize(hidden_dim); h_usuh[e].resize(hidden_dim); h_dsvh[e].resize(hidden_dim);
        h_gsvh[e].resize(inter_dim);  h_usvh[e].resize(inter_dim);  h_dsuh[e].resize(inter_dim);
        for (int i = 0; i < hidden_dim; ++i) {
            h_gsuh[e][i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            h_usuh[e][i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
            h_dsvh[e][i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
        }
        for (int i = 0; i < inter_dim; ++i) {
            h_gsvh[e][i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
            h_usvh[e][i] = f32_to_f16(((rng.next_u32() & 1u) ? 1.0f : -1.0f) * 0.25f);
            h_dsuh[e][i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        }

        auto alloc_tr = [&](uint32_t*& p, const std::vector<uint32_t>& v) {
            CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        };
        auto alloc_h = [&](half*& p, const std::vector<half>& v) {
            CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(half), cudaMemcpyHostToDevice));
        };
        alloc_tr(d_gtr[e], tr_g); alloc_tr(d_utr[e], tr_u); alloc_tr(d_dtr[e], tr_d);
        alloc_h(d_gsuh[e], h_gsuh[e]); alloc_h(d_gsvh[e], h_gsvh[e]);
        alloc_h(d_usuh[e], h_usuh[e]); alloc_h(d_usvh[e], h_usvh[e]);
        alloc_h(d_dsuh[e], h_dsuh[e]); alloc_h(d_dsvh[e], h_dsvh[e]);
    }

    // CPU FP32 reference
    std::vector<float> h_ref((size_t)rows * hidden_dim, 0.0f);
    std::vector<float> xg(hidden_dim), xu(hidden_dim), g_out(inter_dim), u_out(inter_dim);
    std::vector<float> act(inter_dim), down_out(hidden_dim);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t eid = h_eids[(size_t)r * top_k + k];
            const float rw = h_wts[(size_t)r * top_k + k];
            for (int i = 0; i < hidden_dim; ++i) {
                float xv = f16_to_f32(h_x[(size_t)r * hidden_dim + i]);
                xg[i] = xv * f16_to_f32(h_gsuh[eid][i]);
                xu[i] = xv * f16_to_f32(h_usuh[eid][i]);
            }
            exl3_ref::fwht128_f32(xg.data(), hidden_dim);
            exl3_ref::fwht128_f32(xu.data(), hidden_dim);
            for (int j = 0; j < inter_dim; ++j) {
                float sg = 0.0f, su = 0.0f;
                for (int i = 0; i < hidden_dim; ++i) {
                    sg += xg[i] * h_wg[eid][(size_t)i * inter_dim + j];
                    su += xu[i] * h_wu[eid][(size_t)i * inter_dim + j];
                }
                g_out[j] = sg;
                u_out[j] = su;
            }
            exl3_ref::fwht128_f32(g_out.data(), inter_dim);
            exl3_ref::fwht128_f32(u_out.data(), inter_dim);
            for (int j = 0; j < inter_dim; ++j) {
                float gv = g_out[j] * f16_to_f32(h_gsvh[eid][j]);
                float uv = u_out[j] * f16_to_f32(h_usvh[eid][j]);
                float a = f16_to_f32(f32_to_f16((gv / (1.0f + std::exp(-gv))) * uv));
                act[j] = a * f16_to_f32(h_dsuh[eid][j]);
            }
            exl3_ref::fwht128_f32(act.data(), inter_dim);
            for (int c = 0; c < hidden_dim; ++c) {
                float sd = 0.0f;
                for (int j = 0; j < inter_dim; ++j) {
                    sd += act[j] * h_wd[eid][(size_t)j * hidden_dim + c];
                }
                down_out[c] = sd;
            }
            exl3_ref::fwht128_f32(down_out.data(), hidden_dim);
            for (int c = 0; c < hidden_dim; ++c) {
                h_ref[(size_t)r * hidden_dim + c] += rw * down_out[c] * f16_to_f32(h_dsvh[eid][c]);
            }
        }
    }

    auto upload_ptrs = [&](const auto& v) -> void** {
        void** dp = nullptr;
        CUDA_CHECK(cudaMalloc(&dp, v.size() * sizeof(void*)));
        CUDA_CHECK(cudaMemcpy(dp, v.data(), v.size() * sizeof(void*), cudaMemcpyHostToDevice));
        return dp;
    };
    void** dp_gtr = upload_ptrs(d_gtr); void** dp_utr = upload_ptrs(d_utr); void** dp_dtr = upload_ptrs(d_dtr);
    void** dp_gsuh = upload_ptrs(d_gsuh); void** dp_gsvh = upload_ptrs(d_gsvh);
    void** dp_usuh = upload_ptrs(d_usuh); void** dp_usvh = upload_ptrs(d_usvh);
    void** dp_dsuh = upload_ptrs(d_dsuh); void** dp_dsvh = upload_ptrs(d_dsvh);

    half *d_x = nullptr, *d_scratch = nullptr, *d_out = nullptr;
    int32_t* d_eids = nullptr;
    float* d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)rows * top_k * inter_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)rows * hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0x7E, (size_t)rows * hidden_dim * sizeof(half)));

    const int32_t prev_ballot = es_get_moe_ballot_verify_enabled();
    es_set_moe_ballot_verify_enabled(1);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_moe_experts_exl3_mixed(
            d_x, d_eids, d_wts, dp_gtr, dp_gsuh, dp_gsvh, dp_utr, dp_usuh, dp_usvh,
            dp_dtr, dp_dsuh, dp_dsvh, d_scratch, d_out,
            rows, hidden_dim, inter_dim, top_k, bpw, bpw, nullptr, nullptr, nullptr, 0, nullptr));
    }, args.warmup, args.iters);
    es_set_moe_ballot_verify_enabled(prev_ballot);

    std::vector<half> h_got((size_t)rows * hidden_dim);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_got.data(), h_ref.data(), h_got.size());

    char label[96];
    std::snprintf(label, sizeof(label), "moe_multirow_parity_r%d_k%d_bpw%d", rows, top_k, bpw);
    bool pass = (!std::isnan(err.max_abs) && !std::isnan(err.rel_l2) &&
                 err.rel_l2 < 4.0e-2f && err.max_abs < 0.35f);
    double flops = 6.0 * (double)rows * (double)top_k * (double)hidden_dim * (double)inter_dim;
    report_case(label, pass, err.max_abs, err.rel_l2, us, 0.0, flops, fails);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_eids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(dp_gtr)); CUDA_CHECK(cudaFree(dp_utr)); CUDA_CHECK(cudaFree(dp_dtr));
    CUDA_CHECK(cudaFree(dp_gsuh)); CUDA_CHECK(cudaFree(dp_gsvh));
    CUDA_CHECK(cudaFree(dp_usuh)); CUDA_CHECK(cudaFree(dp_usvh));
    CUDA_CHECK(cudaFree(dp_dsuh)); CUDA_CHECK(cudaFree(dp_dsvh));
    for (int32_t e = 0; e < num_experts; ++e) {
        CUDA_CHECK(cudaFree(d_gtr[e])); CUDA_CHECK(cudaFree(d_utr[e])); CUDA_CHECK(cudaFree(d_dtr[e]));
        CUDA_CHECK(cudaFree(d_gsuh[e])); CUDA_CHECK(cudaFree(d_gsvh[e]));
        CUDA_CHECK(cudaFree(d_usuh[e])); CUDA_CHECK(cudaFree(d_usvh[e]));
        CUDA_CHECK(cudaFree(d_dsuh[e])); CUDA_CHECK(cudaFree(d_dsvh[e]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_exl3_gemv_prefill (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_cublaslt_nvfp4_verify(fails);
    run_exl3_decode_determinism_and_nan_poison(fails);
    run_exl3_gemv_r1_splitk_bit_exact_det20(fails);

    const int32_t dk = args.bench ? 4096 : 2048;
    const int32_t dn = args.bench ? 4096 : 2048;
    run_decode_case(3, dk, dn, args, fails);
    run_decode_case(4, dk, dn, args, fails);
    run_decode_case(5, dk, dn, args, fails);

    const int32_t an = args.bench ? 16384 : 4096;
    run_argmax_case(2048, an, 4, args, fails);

    run_gemv_dense_r1_r4(args, fails);
    run_exl3_qkv_deinterleave_r1_r4(args, fails);
    run_exl3_dual_r1_r4(args, fails);
    run_mtp_shortlist_r1(args, fails);

    // Subagent R-C2: 32K BPE-Rank L2-Resident Draft lm_head + Supplement & 4-Bit Exact Screen
    const int32_t lm_n = args.bench ? 248320 : 40960;
    const int32_t lm_k = args.bench ? 2560 : 2048;
    const int32_t lm_bpw = args.bench ? 6 : 6;
    run_draft_lm_head_32k_case(lm_k, lm_n, 32768, args.bench ? 64 : 32, lm_bpw, args, fails);
    run_lm_head_screen_4bit_case(lm_k, lm_n, lm_bpw, args, fails);

    // Wide verify + prefill shapes (exercises sm_89 INT8 TC & sm_120 FP8/NVFP4 paths)
    run_prefill_case(32, 2048, 2048, 4, args, fails);
    run_prefill_case(64, 2048, 2048, 4, args, fails);
    run_prefill_case(128, 2048, 2048, 4, args, fails);
    run_prefill_case(256, 2048, 2048, 4, args, fails);
    run_prefill_case(512, 2048, 2048, 3, args, fails);
    run_prefill_case(512, 2048, 2048, 4, args, fails);

    run_prefill_nvfp4_case(512, 2048, 2048, 3, args, fails);
    run_prefill_nvfp4_case(512, 2048, 2048, 4, args, fails);
    if (args.bench) {
        run_prefill_nvfp4_case(1024, 4096, 4096, 4, args, fails);
    }
    run_moe_nvfp4_case(512, 512, 512, 8, 4, 4, args, fails);
    if (args.bench) {
        run_moe_nvfp4_case(1024, 2048, 1024, 8, 2, 4, args, fails);
    }

    run_moe_multirow_deadzone_parity_case(9, 256, 256, 16, 8, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(10, 256, 256, 16, 8, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(11, 256, 256, 16, 8, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(8, 256, 256, 16, 10, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(8, 256, 256, 16, 16, 4, args, fails);
    run_moe_multirow_deadzone_parity_case(10, 256, 256, 16, 10, 4, args, fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
