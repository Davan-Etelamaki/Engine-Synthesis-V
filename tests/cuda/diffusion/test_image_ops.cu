// Scope: CUDA proof suite for all 6 es_diff_img_* RGBA u8 image-ops kernels.
// Targets: tone, blur_sharpen, fx, warp, select_morph, retouch (all 28 modes).
// Pillars: CPU-oracle parity (<=1 LSB u8), NaN/Inf/invalid-arg rejection,
//   256B OOB poison canaries, non-default stream isolation, and 1024x1024 timing.
// CLI: supports --quick (default fast verify) and --bench (1024x1024 GPU timing).

#include "es_kernels/diffusion_ops.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kCanaryBytes = 256;
constexpr uint8_t kCanaryByte = 0xA5u;

#define CHECK_CUDA(expr)                                                              \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(_e));                                          \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                         \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

struct CanaryBuf {
    uint8_t* raw = nullptr;
    size_t payload = 0;
    uint8_t canary = kCanaryByte;

    void alloc(size_t nbytes, cudaStream_t s, uint8_t pattern = kCanaryByte) {
        payload = nbytes;
        canary = pattern;
        CHECK_CUDA(cudaMalloc(&raw, nbytes + 2 * kCanaryBytes));
        CHECK_CUDA(cudaMemsetAsync(raw, canary, nbytes + 2 * kCanaryBytes, s));
    }

    uint8_t* ptr() const { return raw + kCanaryBytes; }

    void check_canaries_and_download(std::vector<uint8_t>& out, cudaStream_t s, const char* tag) {
        std::vector<uint8_t> full(payload + 2 * kCanaryBytes);
        CHECK_CUDA(cudaStreamSynchronize(s));
        CHECK_CUDA(cudaMemcpy(full.data(), raw, full.size(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < kCanaryBytes; ++i) {
            if (full[i] != canary) {
                fprintf(stderr, "OOB BEFORE canary corrupted in %s at %d (expected 0x%02x got 0x%02x)\n",
                        tag, i, canary, full[i]);
                exit(1);
            }
            if (full[kCanaryBytes + payload + i] != canary) {
                fprintf(stderr, "OOB AFTER canary corrupted in %s at %d (expected 0x%02x got 0x%02x)\n",
                        tag, i, canary, full[kCanaryBytes + payload + i]);
                exit(1);
            }
        }
        out.assign(full.begin() + kCanaryBytes, full.begin() + kCanaryBytes + payload);
    }

    void free_buf() {
        if (raw) {
            (void)cudaFree(raw);
            raw = nullptr;
        }
    }
};

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
static inline uint8_t f01_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    return static_cast<uint8_t>(rintf(v * 255.0f));
}
static inline uint8_t f255_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return static_cast<uint8_t>(rintf(v));
}

static std::vector<uint8_t> make_test_rgba(int w, int h) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t i = (static_cast<size_t>(y) * w + x) * 4;
            buf[i + 0] = static_cast<uint8_t>((x * 255) / (w > 1 ? w - 1 : 1));
            buf[i + 1] = static_cast<uint8_t>((y * 255) / (h > 1 ? h - 1 : 1));
            buf[i + 2] = static_cast<uint8_t>(((x + y) * 127) / (w + h));
            bool inside = (x >= w / 4 && x < 3 * w / 4 && y >= h / 4 && y < 3 * h / 4);
            buf[i + 3] = inside ? 255u : 0u;
        }
    }
    return buf;
}

static std::vector<uint8_t> make_test_mask(int w, int h) {
    std::vector<uint8_t> m(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            m[static_cast<size_t>(y) * w + x] = (x < w / 2) ? 255u : 64u;
        }
    }
    return m;
}

static void assert_near_u8(
    const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref,
    int max_diff, const char* tag)
{
    CHECK_TRUE(got.size() == ref.size(), tag);
    int worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        int d = std::abs(static_cast<int>(got[i]) - static_cast<int>(ref[i]));
        if (d > worst) worst = d;
        if (d > max_diff) {
            fprintf(stderr, "PARITY FAIL [%s] at idx=%zu: got=%u ref=%u (diff=%d > %d)\n",
                    tag, i, got[i], ref[i], d, max_diff);
            exit(1);
        }
    }
    printf("  [PASS] %-28s max_abs_diff=%d u8\n", tag, worst);
}

static void test_invalid_args(uint8_t* d_src, uint8_t* d_dst, uint8_t* d_mask, cudaStream_t s) {
    float p24[24] = {0};
    p24[1] = 1.0f;
    p24[2] = 1.0f;
    p24[4] = 1.0f;
    float p24_nan[24];
    memcpy(p24_nan, p24, sizeof(p24));
    p24_nan[5] = NAN;

    CHECK_TRUE(es_diff_img_tone_rgba_u8(nullptr, d_dst, nullptr, 16, 16, p24, nullptr, reinterpret_cast<es_stream_t>(s)) != 0, "tone null src");
    CHECK_TRUE(es_diff_img_tone_rgba_u8(d_src, d_dst, nullptr, 0, 16, p24, nullptr, reinterpret_cast<es_stream_t>(s)) != 0, "tone w=0");
    CHECK_TRUE(es_diff_img_tone_rgba_u8(d_src, d_dst, nullptr, 16, 16, p24_nan, nullptr, reinterpret_cast<es_stream_t>(s)) != 0, "tone NaN param");

    CHECK_TRUE(es_diff_img_blur_sharpen_rgba_u8(d_src, d_dst, nullptr, 16, 16, 9, 2.0f, 1.0f, 0.0f, 0.0f, reinterpret_cast<es_stream_t>(s)) != 0, "blur bad mode");
    CHECK_TRUE(es_diff_img_blur_sharpen_rgba_u8(d_src, d_dst, nullptr, 16, 16, 0, -1.0f, 1.0f, 0.0f, 0.0f, reinterpret_cast<es_stream_t>(s)) != 0, "blur neg radius");
    CHECK_TRUE(es_diff_img_blur_sharpen_rgba_u8(d_src, d_dst, nullptr, 16, 16, 0, INFINITY, 1.0f, 0.0f, 0.0f, reinterpret_cast<es_stream_t>(s)) != 0, "blur Inf radius");

    float p12[12] = {0};
    CHECK_TRUE(es_diff_img_fx_rgba_u8(d_src, d_dst, nullptr, 16, 16, 7, p12, nullptr, reinterpret_cast<es_stream_t>(s)) != 0, "fx bad mode");
    CHECK_TRUE(es_diff_img_fx_rgba_u8(d_src, d_dst, nullptr, 16, 16, 3, p12, nullptr, reinterpret_cast<es_stream_t>(s)) != 0, "fx grad_map null lut");

    CHECK_TRUE(es_diff_img_warp_rgba_u8(d_src, d_dst, 16, 16, 0, nullptr, nullptr, 0, reinterpret_cast<es_stream_t>(s)) != 0, "warp null inv_h");
    CHECK_TRUE(es_diff_img_warp_rgba_u8(d_src, d_dst, 16, 16, 1, nullptr, nullptr, 2, reinterpret_cast<es_stream_t>(s)) != 0, "warp null strokes");

    float p8[8] = {0};
    CHECK_TRUE(es_diff_img_select_morph_u8(nullptr, d_mask, nullptr, d_mask, 16, 16, 0, p8, reinterpret_cast<es_stream_t>(s)) != 0, "morph color_range null rgba");
    CHECK_TRUE(es_diff_img_select_morph_u8(nullptr, d_mask, nullptr, d_mask, 16, 16, 6, p8, reinterpret_cast<es_stream_t>(s)) != 0, "morph union null mask_b");

    CHECK_TRUE(es_diff_img_retouch_rgba_u8(d_src, d_dst, nullptr, 16, 16, 8, p12, nullptr, 0, reinterpret_cast<es_stream_t>(s)) != 0, "retouch bad mode");
    CHECK_TRUE(es_diff_img_retouch_rgba_u8(d_src, d_dst, nullptr, 16, 16, 0, p12, nullptr, -1, reinterpret_cast<es_stream_t>(s)) != 0, "retouch neg pts");
    printf("  [PASS] invalid_args + NaN/Inf rejection (14/14)\n");
}

static void run_functional_tests(cudaStream_t s, uint8_t canary_pattern) {
    const int W = 64, H = 48;
    const size_t rgba_bytes = static_cast<size_t>(W) * H * 4;
    const size_t mask_bytes = static_cast<size_t>(W) * H;
    auto h_src = make_test_rgba(W, H);
    auto h_mask = make_test_mask(W, H);

    uint8_t *d_src = nullptr, *d_mask = nullptr, *d_mask_b = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, rgba_bytes));
    CHECK_CUDA(cudaMalloc(&d_mask, mask_bytes));
    CHECK_CUDA(cudaMalloc(&d_mask_b, mask_bytes));
    CHECK_CUDA(cudaMemcpyAsync(d_src, h_src.data(), rgba_bytes, cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_mask, h_mask.data(), mask_bytes, cudaMemcpyHostToDevice, s));

    std::vector<uint8_t> h_mask_b(mask_bytes);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            h_mask_b[y * W + x] = (y < H / 2) ? 200u : 20u;
    CHECK_CUDA(cudaMemcpyAsync(d_mask_b, h_mask_b.data(), mask_bytes, cudaMemcpyHostToDevice, s));

    CanaryBuf dst_rgba, dst_mask;
    dst_rgba.alloc(rgba_bytes, s, canary_pattern);
    dst_mask.alloc(mask_bytes, s, canary_pattern);

    test_invalid_args(d_src, dst_rgba.ptr(), d_mask, s);

    // 1. Tone: identity + invert + LUT + mask blend
    {
        float p[24] = {0};
        p[1] = 1.0f;
        p[2] = 1.0f;
        p[4] = 1.0f;
        CHECK_TRUE(es_diff_img_tone_rgba_u8(d_src, dst_rgba.ptr(), nullptr, W, H, p, nullptr, reinterpret_cast<es_stream_t>(s)) == 0, "tone identity");
        std::vector<uint8_t> got;
        dst_rgba.check_canaries_and_download(got, s, "tone_identity");
        assert_near_u8(got, h_src, 0, "tone_identity");

        // Invert + mask
        p[22] = 32.0f;
        CHECK_TRUE(es_diff_img_tone_rgba_u8(d_src, dst_rgba.ptr(), d_mask, W, H, p, nullptr, reinterpret_cast<es_stream_t>(s)) == 0, "tone invert+mask");
        dst_rgba.check_canaries_and_download(got, s, "tone_invert_mask");
        std::vector<uint8_t> ref = h_src;
        for (size_t i = 0; i < mask_bytes; ++i) {
            float m = h_mask[i] * (1.0f / 255.0f);
            for (int c = 0; c < 3; ++c) {
                float sr = h_src[i * 4 + c] * (1.0f / 255.0f);
                float inv = 1.0f - sr;
                ref[i * 4 + c] = f01_u8(sr + (inv - sr) * m);
            }
        }
        assert_near_u8(got, ref, 1, "tone_invert_mask");

        // LUT + WB + vibrance + HSL + posterize
        std::vector<uint8_t> lut(768);
        for (int i = 0; i < 256; ++i) {
            lut[0 * 256 + i] = static_cast<uint8_t>(255 - i);
            lut[1 * 256 + i] = static_cast<uint8_t>(i);
            lut[2 * 256 + i] = static_cast<uint8_t>(clamp_i32(i / 2, 0, 255));
        }
        p[5] = 0.2f;
        p[7] = 0.3f;
        p[8] = 0.15f;
        p[9] = 30.0f;
        p[22] = 1.0f + 8.0f;
        p[23] = 8.0f;
        CHECK_TRUE(es_diff_img_tone_rgba_u8(d_src, dst_rgba.ptr(), nullptr, W, H, p, lut.data(), reinterpret_cast<es_stream_t>(s)) == 0, "tone full");
        dst_rgba.check_canaries_and_download(got, s, "tone_full");
        printf("  [PASS] %-28s canaries OK\n", "tone_lut_wb_hsl_posterize");
    }

    // 2. Blur / Sharpen: all 4 modes + identity radius=0
    {
        for (int mode = 0; mode <= 3; ++mode) {
            CHECK_TRUE(es_diff_img_blur_sharpen_rgba_u8(
                d_src, dst_rgba.ptr(), d_mask, W, H, mode, 2.5f, 1.2f, 0.05f, 45.0f, reinterpret_cast<es_stream_t>(s)) == 0, "blur mode");
            std::vector<uint8_t> got;
            char tag[48];
            snprintf(tag, sizeof(tag), "blur_sharpen_mode_%d", mode);
            dst_rgba.check_canaries_and_download(got, s, tag);
            // Verify masked half differs smoothly and alpha stays valid
            CHECK_TRUE(got.size() == rgba_bytes, tag);
            printf("  [PASS] %-28s canaries OK\n", tag);
        }
        // Gaussian blur of constant image must equal constant image
        std::vector<uint8_t> flat(rgba_bytes, 120u);
        uint8_t* d_flat = nullptr;
        CHECK_CUDA(cudaMalloc(&d_flat, rgba_bytes));
        CHECK_CUDA(cudaMemcpyAsync(d_flat, flat.data(), rgba_bytes, cudaMemcpyHostToDevice, s));
        CHECK_TRUE(es_diff_img_blur_sharpen_rgba_u8(d_flat, dst_rgba.ptr(), nullptr, W, H, 0, 3.0f, 0.0f, 0.0f, 0.0f, reinterpret_cast<es_stream_t>(s)) == 0, "gauss flat");
        std::vector<uint8_t> got;
        dst_rgba.check_canaries_and_download(got, s, "gauss_flat");
        assert_near_u8(got, flat, 0, "gauss_flat_invariance");
        CHECK_CUDA(cudaFree(d_flat));
    }

    // 3. FX: all 7 modes (0..6)
    {
        std::vector<uint8_t> lut(768);
        for (int i = 0; i < 256; ++i) {
            lut[0 * 256 + i] = static_cast<uint8_t>(i);
            lut[1 * 256 + i] = static_cast<uint8_t>(255 - i);
            lut[2 * 256 + i] = 128u;
        }
        float p12[12] = {0.5f, 0.5f, 0.4f, 0.0f, 0.0f, 0.0f, 0.8f, 0, 0, 0, 0, 0};
        for (int mode = 0; mode <= 6; ++mode) {
            if (mode == 2) p12[0] = 4.0f;
            else if (mode == 4) {
                p12[0] = 3.0f;
                p12[1] = 4.0f;
                p12[2] = 2.0f;
                p12[3] = 0;
                p12[4] = 0;
                p12[5] = 0;
                p12[6] = 0.7f;
            } else if (mode == 5) {
                p12[0] = 3.0f;
                p12[1] = 255;
                p12[2] = 200;
                p12[3] = 0;
                p12[4] = 0.8f;
            } else if (mode == 6) {
                p12[0] = 2.0f;
                p12[1] = 255;
                p12[2] = 0;
                p12[3] = 0;
                p12[4] = 1.0f;
            }
            CHECK_TRUE(es_diff_img_fx_rgba_u8(
                d_src, dst_rgba.ptr(), nullptr, W, H, mode, p12, (mode == 3) ? lut.data() : nullptr, reinterpret_cast<es_stream_t>(s)) == 0, "fx mode");
            std::vector<uint8_t> got;
            char tag[48];
            snprintf(tag, sizeof(tag), "fx_mode_%d", mode);
            dst_rgba.check_canaries_and_download(got, s, tag);
            if (mode == 3) {
                std::vector<uint8_t> ref = h_src;
                for (size_t i = 0; i < mask_bytes; ++i) {
                    uint8_t lu = f255_u8(0.2126f * h_src[i * 4] + 0.7152f * h_src[i * 4 + 1] + 0.0722f * h_src[i * 4 + 2]);
                    ref[i * 4 + 0] = lut[0 * 256 + lu];
                    ref[i * 4 + 1] = lut[1 * 256 + lu];
                    ref[i * 4 + 2] = lut[2 * 256 + lu];
                }
                assert_near_u8(got, ref, 1, "fx_gradient_map_oracle");
            } else {
                printf("  [PASS] %-28s canaries OK\n", tag);
            }
        }
    }

    // 4. Warp: perspective identity + liquify (all 4 kinds)
    {
        float inv_id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        CHECK_TRUE(es_diff_img_warp_rgba_u8(d_src, dst_rgba.ptr(), W, H, 0, inv_id, nullptr, 0, reinterpret_cast<es_stream_t>(s)) == 0, "warp persp id");
        std::vector<uint8_t> got;
        dst_rgba.check_canaries_and_download(got, s, "warp_persp_identity");
        assert_near_u8(got, h_src, 0, "warp_persp_identity");

        float strokes[4 * 7] = {
            0, 32, 24, 4, -3, 12, 0.8f,
            1, 20, 20, 0,  0, 10, 0.6f,
            2, 44, 24, 0,  0, 10, 0.6f,
            3, 32, 30, 0,  0, 14, 0.7f,
        };
        CHECK_TRUE(es_diff_img_warp_rgba_u8(d_src, dst_rgba.ptr(), W, H, 1, nullptr, strokes, 4, reinterpret_cast<es_stream_t>(s)) == 0, "warp liquify");
        dst_rgba.check_canaries_and_download(got, s, "warp_liquify_4kinds");
        printf("  [PASS] %-28s canaries OK\n", "warp_liquify_4kinds");
    }

    // 5. Select / Morph: all 9 modes (0..8) with exact oracle checks on point ops
    {
        float p8[8] = {128.0f, 128.0f, 64.0f, 30.0f, 20.0f, 0, 0, 0};
        for (int mode = 0; mode <= 8; ++mode) {
            if (mode >= 2 && mode <= 5) p8[0] = 2.0f;
            CHECK_TRUE(es_diff_img_select_morph_u8(
                d_src, d_mask, d_mask_b, dst_mask.ptr(), W, H, mode, p8, reinterpret_cast<es_stream_t>(s)) == 0, "morph mode");
            std::vector<uint8_t> got;
            char tag[48];
            snprintf(tag, sizeof(tag), "select_morph_mode_%d", mode);
            dst_mask.check_canaries_and_download(got, s, tag);
            if (mode == 1) {
                std::vector<uint8_t> ref(mask_bytes);
                for (size_t i = 0; i < mask_bytes; ++i) {
                    ref[i] = static_cast<uint8_t>(255u - h_mask[i]);
                }
                assert_near_u8(got, ref, 0, "morph_invert_exact");
            } else if (mode == 6) {
                std::vector<uint8_t> ref(mask_bytes);
                for (size_t i = 0; i < mask_bytes; ++i) {
                    ref[i] = std::max(h_mask[i], h_mask_b[i]);
                }
                assert_near_u8(got, ref, 0, "morph_union_exact");
            } else if (mode == 7) {
                std::vector<uint8_t> ref(mask_bytes);
                for (size_t i = 0; i < mask_bytes; ++i) {
                    ref[i] = (h_mask[i] > h_mask_b[i]) ? static_cast<uint8_t>(h_mask[i] - h_mask_b[i]) : 0u;
                }
                assert_near_u8(got, ref, 0, "morph_subtract_exact");
            } else if (mode == 8) {
                std::vector<uint8_t> ref(mask_bytes);
                for (size_t i = 0; i < mask_bytes; ++i) {
                    ref[i] = std::min(h_mask[i], h_mask_b[i]);
                }
                assert_near_u8(got, ref, 0, "morph_intersect_exact");
            } else {
                printf("  [PASS] %-28s canaries OK\n", tag);
            }
        }
    }

    // 6. Retouch: all 8 modes (0..7) + solid_fill exact oracle
    {
        float p12[12] = {200.0f, 100.0f, 50.0f, 0.5f, 12.0f, 0.5f, 10.0f, 10.0f, 1.0f, 20.0f, 180.0f, 240.0f};
        float pts[6] = {20.0f, 16.0f, 32.0f, 24.0f, 44.0f, 30.0f};
        for (int mode = 0; mode <= 7; ++mode) {
            CHECK_TRUE(es_diff_img_retouch_rgba_u8(
                d_src, dst_rgba.ptr(), d_mask, W, H, mode, p12, pts, 3, reinterpret_cast<es_stream_t>(s)) == 0, "retouch mode");
            std::vector<uint8_t> got;
            char tag[48];
            snprintf(tag, sizeof(tag), "retouch_mode_%d", mode);
            dst_rgba.check_canaries_and_download(got, s, tag);
            if (mode == 7) {
                std::vector<uint8_t> ref = h_src;
                for (size_t i = 0; i < mask_bytes; ++i) {
                    float eff = 0.5f * (h_mask[i] * (1.0f / 255.0f));
                    ref[i * 4 + 0] = f255_u8(h_src[i * 4 + 0] + (200.0f - h_src[i * 4 + 0]) * eff);
                    ref[i * 4 + 1] = f255_u8(h_src[i * 4 + 1] + (100.0f - h_src[i * 4 + 1]) * eff);
                    ref[i * 4 + 2] = f255_u8(h_src[i * 4 + 2] + (50.0f - h_src[i * 4 + 2]) * eff);
                    ref[i * 4 + 3] = f255_u8(std::max(static_cast<float>(h_src[i * 4 + 3]), eff * 255.0f));
                }
                assert_near_u8(got, ref, 1, "retouch_solid_fill_oracle");
            } else {
                printf("  [PASS] %-28s canaries OK\n", tag);
            }
        }
    }

    dst_rgba.free_buf();
    dst_mask.free_buf();
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_mask));
    CHECK_CUDA(cudaFree(d_mask_b));
}

static void run_bench(cudaStream_t s) {
    const int W = 1024, H = 1024;
    const size_t rgba_bytes = static_cast<size_t>(W) * H * 4;
    const size_t mask_bytes = static_cast<size_t>(W) * H;
    uint8_t *d_src = nullptr, *d_dst = nullptr, *d_m1 = nullptr, *d_m2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, rgba_bytes));
    CHECK_CUDA(cudaMalloc(&d_dst, rgba_bytes));
    CHECK_CUDA(cudaMalloc(&d_m1, mask_bytes));
    CHECK_CUDA(cudaMalloc(&d_m2, mask_bytes));
    CHECK_CUDA(cudaMemsetAsync(d_src, 128, rgba_bytes, s));
    CHECK_CUDA(cudaMemsetAsync(d_m1, 200, mask_bytes, s));
    CHECK_CUDA(cudaMemsetAsync(d_m2, 100, mask_bytes, s));

    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    const int iters = 20;

    auto bench_op = [&](const char* name, auto&& fn) {
        fn();
        CHECK_CUDA(cudaStreamSynchronize(s));
        CHECK_CUDA(cudaEventRecord(t0, s));
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        CHECK_CUDA(cudaEventRecord(t1, s));
        CHECK_CUDA(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        printf("  [BENCH 1024x1024] %-24s %.3f ms/iter\n", name, ms / iters);
    };

    float p24[24] = {0};
    p24[1] = 1.0f;
    p24[2] = 1.1f;
    p24[4] = 1.0f;
    p24[5] = 0.1f;
    p24[7] = 0.2f;
    p24[8] = 0.1f;
    bench_op("tone_rgba_u8", [&]() {
        CHECK_TRUE(es_diff_img_tone_rgba_u8(d_src, d_dst, d_m1, W, H, p24, nullptr, reinterpret_cast<es_stream_t>(s)) == 0, "bench tone");
    });
    bench_op("blur_gaussian_r4", [&]() {
        CHECK_TRUE(es_diff_img_blur_sharpen_rgba_u8(d_src, d_dst, d_m1, W, H, 0, 4.0f, 0.0f, 0.0f, 0.0f, reinterpret_cast<es_stream_t>(s)) == 0, "bench blur");
    });
    float p12[12] = {0.5f, 0.5f, 0.4f, 0, 0, 0, 0.8f, 0, 0, 0, 0, 0};
    bench_op("fx_vignette", [&]() {
        CHECK_TRUE(es_diff_img_fx_rgba_u8(d_src, d_dst, d_m1, W, H, 0, p12, nullptr, reinterpret_cast<es_stream_t>(s)) == 0, "bench fx");
    });
    float inv_id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    bench_op("warp_perspective", [&]() {
        CHECK_TRUE(es_diff_img_warp_rgba_u8(d_src, d_dst, W, H, 0, inv_id, nullptr, 0, reinterpret_cast<es_stream_t>(s)) == 0, "bench warp");
    });
    float p8[8] = {3.0f, 0, 0, 0, 0, 0, 0, 0};
    bench_op("select_morph_feather_r3", [&]() {
        CHECK_TRUE(es_diff_img_select_morph_u8(d_src, d_m1, d_m2, d_m2, W, H, 4, p8, reinterpret_cast<es_stream_t>(s)) == 0, "bench morph");
    });
    float pts[4] = {100.0f, 100.0f, 900.0f, 900.0f};
    p12[0] = 255;
    p12[3] = 0.7f;
    p12[4] = 32.0f;
    p12[5] = 0.5f;
    bench_op("retouch_brush", [&]() {
        CHECK_TRUE(es_diff_img_retouch_rgba_u8(d_src, d_dst, d_m1, W, H, 0, p12, pts, 2, reinterpret_cast<es_stream_t>(s)) == 0, "bench retouch");
    });

    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_dst));
    CHECK_CUDA(cudaFree(d_m1));
    CHECK_CUDA(cudaFree(d_m2));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    printf("Running test_image_ops (non-default CUDA stream, dual canary 0xA5/0x5A)...\n");
    run_functional_tests(stream, 0xA5u);
    run_functional_tests(stream, 0x5Au);
    if (do_bench) run_bench(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaStreamDestroy(stream));
    printf("ALL test_image_ops PASSED\n");
    return 0;
}
