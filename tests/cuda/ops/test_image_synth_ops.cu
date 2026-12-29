// Scope: Real-dim Law 33 NaN poison + 256B OOB canary CUDA proofs for image-synthesis ops.
// Targets: es_patchmatch_vote_f32, es_jbu_mask_upsample_f32, es_geodesic_feather_step_f32,
// es_premul_area_downscale_u8, es_lindeberg_gauss_sep_f32.
// Invariants: Proven-landed NaN/0xA5 output poison, intact 256B head/tail OOB canaries,
// FP64 CPU oracle parity (max_abs <= 1e-4 f32, <= 1 LSB u8), NaN input resilience, invalid-arg fail-closed.
#include "test_common.cuh"
#include "es_kernels/image_synth_ops.h"

namespace {

inline int32_t host_clamp(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static void proof_patchmatch_vote(const TestArgs& args, int& fails) {
    const int32_t w = 256;
    const int32_t h = 256;
    const int32_t r = 3;
    const float sigma = 0.75f;
    const size_t pix_n = static_cast<size_t>(w) * h;

    Xorshift32 rng(0x504D5601u);
    std::vector<float> h_src(pix_n * 3);
    std::vector<int32_t> h_nnf(pix_n * 2);
    std::vector<float> h_dist(pix_n);
    std::vector<uint8_t> h_mask(pix_n);
    fill_rand_f32(h_src, rng, 0.05f, 0.95f);

    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            h_nnf[idx * 2 + 0] = (x + 29) % w;
            h_nnf[idx * 2 + 1] = (y + 17) % h;
            h_dist[idx] = rng.next_f32(0.0f, 1.5f);
            h_mask[idx] = (x >= 48 && x < 208 && y >= 48 && y < 208) ? 255u : 0u;
        }
    }

    // FP64 CPU oracle
    std::vector<float> ref(pix_n * 3, 0.0f);
    const double inv_2s2 = 1.0 / (2.0 * static_cast<double>(sigma) * static_cast<double>(sigma));
    parallel_for(h, [&](int32_t y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            if (h_mask[idx] == 0u) {
                ref[idx * 3 + 0] = h_src[idx * 3 + 0];
                ref[idx * 3 + 1] = h_src[idx * 3 + 1];
                ref[idx * 3 + 2] = h_src[idx * 3 + 2];
                continue;
            }
            double ar = 0.0, ag = 0.0, ab = 0.0, aw = 0.0;
            for (int32_t dy = -r; dy <= r; ++dy) {
                const int32_t qy = y + dy;
                if (qy < 0 || qy >= h) continue;
                for (int32_t dx = -r; dx <= r; ++dx) {
                    const int32_t qx = x + dx;
                    if (qx < 0 || qx >= w) continue;
                    const size_t q_idx = static_cast<size_t>(qy) * w + qx;
                    const int32_t px = h_nnf[q_idx * 2 + 0] - dx;
                    const int32_t py = h_nnf[q_idx * 2 + 1] - dy;
                    if (px < 0 || px >= w || py < 0 || py >= h) continue;
                    const double wt = std::exp(-static_cast<double>(h_dist[q_idx]) * inv_2s2);
                    const size_t pb = (static_cast<size_t>(py) * w + px) * 3;
                    ar += wt * static_cast<double>(h_src[pb + 0]);
                    ag += wt * static_cast<double>(h_src[pb + 1]);
                    ab += wt * static_cast<double>(h_src[pb + 2]);
                    aw += wt;
                }
            }
            ref[idx * 3 + 0] = static_cast<float>(ar / aw);
            ref[idx * 3 + 1] = static_cast<float>(ag / aw);
            ref[idx * 3 + 2] = static_cast<float>(ab / aw);
        }
    });

    law33::GuardedBuf<float> d_src(pix_n * 3);
    law33::GuardedBuf<int32_t> d_nnf(pix_n * 2);
    law33::GuardedBuf<float> d_dist(pix_n);
    law33::GuardedBuf<uint8_t> d_mask(pix_n);
    law33::GuardedBuf<float> d_dst(pix_n * 3);
    d_src.upload(h_src);
    d_nnf.upload(h_nnf);
    d_dist.upload(h_dist);
    d_mask.upload(h_mask);
    d_dst.poison_and_verify(1);

    // Invalid-arg checks
    const bool bad_ok =
        (es_patchmatch_vote_f32(d_src.cptr(), d_nnf.cptr(), d_dist.cptr(), d_mask.cptr(),
                                d_dst.ptr(), 0, h, r, sigma, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_patchmatch_vote_f32(d_src.cptr(), d_nnf.cptr(), d_dist.cptr(), d_mask.cptr(),
                                d_dst.ptr(), w, h, r, NAN, nullptr) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_patchmatch_vote_f32(d_src.cptr(), d_nnf.cptr(), d_dist.cptr(), d_mask.cptr(),
                                    d_dst.ptr(), w, h, r, sigma, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_dst.verify_canaries("patchmatch_vote_dst") &&
                        d_src.verify_canaries("patchmatch_vote_src");
    const std::vector<float> got = d_dst.download();
    const ErrStats es = compute_err_f32(got.data(), ref.data(), got.size());

    const double bytes = static_cast<double>(pix_n) * (3 * 4 * 2 + 2 * 4 + 4 + 1);
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_patchmatch_vote_f32(d_src.cptr(), d_nnf.cptr(), d_dist.cptr(), d_mask.cptr(),
                                        d_dst.ptr(), w, h, r, sigma, nullptr));
    });
    const bool pass = bad_ok && can_ok && (es.max_abs <= 1e-4f) && (es.rel_l2 <= 1e-4f);
    law33::report_roofline("es_patchmatch_vote_f32_256x256", pass, es.max_abs, es.rel_l2,
                           rm, "patch_gather_compute_bound", fails);

    // Regression: extreme high-distance NNF matches must hit 1e-6f weight floor (never drop hole pixels)
    std::vector<float> h_dist_huge(pix_n, 1.0e6f);
    d_dist.upload(h_dist_huge);
    d_dst.poison_and_verify(7);
    ES_CHECK(es_patchmatch_vote_f32(d_src.cptr(), d_nnf.cptr(), d_dist.cptr(), d_mask.cptr(),
                                    d_dst.ptr(), w, h, r, sigma, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> got_huge = d_dst.download();
    bool huge_ok = d_dst.verify_canaries("patchmatch_vote_huge_dist");
    for (size_t i = 0; i < got_huge.size(); ++i) {
        if (!std::isfinite(got_huge[i])) { huge_ok = false; break; }
    }
    // Hole center must receive voted shifted source color, not stay stuck at original unshifted src_rgb
    const size_t mid_idx = (static_cast<size_t>(128) * w + 128) * 3;
    const float shift_diff = std::fabs(got_huge[mid_idx] - h_src[mid_idx]) +
                             std::fabs(got_huge[mid_idx + 1] - h_src[mid_idx + 1]) +
                             std::fabs(got_huge[mid_idx + 2] - h_src[mid_idx + 2]);
    if (shift_diff <= 1e-4f) huge_ok = false;
    report_case("es_patchmatch_vote_high_dist_floor", huge_ok, huge_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

static void proof_jbu_mask_upsample(const TestArgs& args, int& fails) {
    const int32_t low_w = 64, low_h = 64;
    const int32_t high_w = 512, high_h = 512;
    const int32_t radius = 2;
    const float sig_s = 1.5f;
    const float sig_r = 0.12f;

    Xorshift32 rng(0x4A425502u);
    std::vector<float> h_low(static_cast<size_t>(low_w) * low_h);
    std::vector<float> h_guide(static_cast<size_t>(high_w) * high_h * 3);

    for (int32_t y = 0; y < low_h; ++y) {
        for (int32_t x = 0; x < low_w; ++x) {
            const float dx = static_cast<float>(x - low_w / 2);
            const float dy = static_cast<float>(y - low_h / 2);
            h_low[static_cast<size_t>(y) * low_w + x] = (dx * dx + dy * dy <= 16.0f * 16.0f) ? 1.0f : 0.0f;
        }
    }
    for (int32_t y = 0; y < high_h; ++y) {
        for (int32_t x = 0; x < high_w; ++x) {
            const float dx = static_cast<float>(x - high_w / 2);
            const float dy = static_cast<float>(y - high_h / 2);
            const bool inside = (dx * dx + dy * dy <= 128.0f * 128.0f);
            const size_t b = (static_cast<size_t>(y) * high_w + x) * 3;
            const float jitter = rng.next_f32(-0.02f, 0.02f);
            h_guide[b + 0] = (inside ? 0.85f : 0.15f) + jitter;
            h_guide[b + 1] = (inside ? 0.30f : 0.25f) + jitter;
            h_guide[b + 2] = (inside ? 0.20f : 0.80f) + jitter;
        }
    }

    // FP64 CPU reference
    std::vector<float> ref(static_cast<size_t>(high_w) * high_h, 0.0f);
    const double inv_2s2 = 1.0 / (2.0 * static_cast<double>(sig_s) * static_cast<double>(sig_s));
    const double inv_2r2 = 1.0 / (2.0 * static_cast<double>(sig_r) * static_cast<double>(sig_r));
    const double sx = static_cast<double>(low_w) / static_cast<double>(high_w);
    const double sy = static_cast<double>(low_h) / static_cast<double>(high_h);
    const double isx = static_cast<double>(high_w) / static_cast<double>(low_w);
    const double isy = static_cast<double>(high_h) / static_cast<double>(low_h);
    parallel_for(high_h, [&](int32_t hy) {
        for (int32_t hx = 0; hx < high_w; ++hx) {
            const double fx = (static_cast<double>(hx) + 0.5) * sx - 0.5;
            const double fy = (static_cast<double>(hy) + 0.5) * sy - 0.5;
            const int32_t cx = static_cast<int32_t>(std::floor(fx + 0.5));
            const int32_t cy = static_cast<int32_t>(std::floor(fy + 0.5));
            const size_t gb = (static_cast<size_t>(hy) * high_w + hx) * 3;
            const double gr = h_guide[gb + 0], gg = h_guide[gb + 1], gbl = h_guide[gb + 2];
            double num = 0.0, den = 0.0;
            for (int32_t dy = -radius; dy <= radius; ++dy) {
                const int32_t ly = host_clamp(cy + dy, 0, low_h - 1);
                const int32_t ghy = host_clamp(static_cast<int32_t>(std::floor((ly + 0.5) * isy)), 0, high_h - 1);
                for (int32_t dx = -radius; dx <= radius; ++dx) {
                    const int32_t lx = host_clamp(cx + dx, 0, low_w - 1);
                    const int32_t ghx = host_clamp(static_cast<int32_t>(std::floor((lx + 0.5) * isx)), 0, high_w - 1);
                    const size_t nb = (static_cast<size_t>(ghy) * high_w + ghx) * 3;
                    const double dr = gr - h_guide[nb + 0];
                    const double dg = gg - h_guide[nb + 1];
                    const double db = gbl - h_guide[nb + 2];
                    const double ds2 = (lx - fx) * (lx - fx) + (ly - fy) * (ly - fy);
                    const double dr2 = dr * dr + dg * dg + db * db;
                    const double wt = std::exp(-(ds2 * inv_2s2 + dr2 * inv_2r2));
                    num += wt * static_cast<double>(h_low[static_cast<size_t>(ly) * low_w + lx]);
                    den += wt;
                }
            }
            ref[static_cast<size_t>(hy) * high_w + hx] = static_cast<float>(num / den);
        }
    });

    law33::GuardedBuf<float> d_low(h_low.size());
    law33::GuardedBuf<float> d_guide(h_guide.size());
    law33::GuardedBuf<float> d_out(ref.size());
    d_low.upload(h_low);
    d_guide.upload(h_guide);
    d_out.poison_and_verify(2);

    const bool bad_ok =
        (es_jbu_mask_upsample_f32(d_low.cptr(), d_guide.cptr(), d_out.ptr(),
                                  low_w, low_h, high_w, high_h, radius, -1.0f, sig_r, nullptr) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_jbu_mask_upsample_f32(d_low.cptr(), d_guide.cptr(), d_out.ptr(),
                                      low_w, low_h, high_w, high_h, radius, sig_s, sig_r, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_out.verify_canaries("jbu_mask_out");
    const std::vector<float> got = d_out.download();
    const ErrStats es = compute_err_f32(got.data(), ref.data(), got.size());

    const double bytes = static_cast<double>(h_low.size() + h_guide.size() + ref.size()) * 4.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_jbu_mask_upsample_f32(d_low.cptr(), d_guide.cptr(), d_out.ptr(),
                                          low_w, low_h, high_w, high_h, radius, sig_s, sig_r, nullptr));
    });
    const bool pass = bad_ok && can_ok && (es.max_abs <= 1e-4f) && (es.rel_l2 <= 1e-4f);
    law33::report_roofline("es_jbu_mask_upsample_f32_64to512", pass, es.max_abs, es.rel_l2,
                           rm, "windowSum_skip_memory_bound", fails);
}

static void proof_geodesic_feather(const TestArgs& args, int& fails) {
    const int32_t w = 256, h = 256;
    const float spatial_step = 1.0f;
    const float color_weight = 5.0f;
    const size_t pix_n = static_cast<size_t>(w) * h;

    Xorshift32 rng(0x47454F03u);
    std::vector<float> h_dist(pix_n, 1.0e6f);
    std::vector<uint8_t> h_seed(pix_n, 0u);
    std::vector<float> h_guide(pix_n * 3);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            if (x >= 96 && x < 160 && y >= 96 && y < 160) {
                h_seed[idx] = 1u;
                h_dist[idx] = 0.0f;
            }
            const float base = (x >= 164) ? 0.9f : 0.15f;
            h_guide[idx * 3 + 0] = base + rng.next_f32(-0.02f, 0.02f);
            h_guide[idx * 3 + 1] = (1.0f - base) * 0.5f;
            h_guide[idx * 3 + 2] = 0.4f + rng.next_f32(-0.02f, 0.02f);
        }
    }

    // 4 relaxation steps on FP64 CPU oracle
    std::vector<float> ref_cur = h_dist;
    std::vector<float> ref_nxt(pix_n, 0.0f);
    for (int step = 0; step < 4; ++step) {
        parallel_for(h, [&](int32_t y) {
            for (int32_t x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                if (h_seed[idx] != 0u) {
                    ref_nxt[idx] = 0.0f;
                    continue;
                }
                double best = static_cast<double>(ref_cur[idx]);
                const double cr = h_guide[idx * 3 + 0];
                const double cg = h_guide[idx * 3 + 1];
                const double cb = h_guide[idx * 3 + 2];
                for (int32_t oy = -1; oy <= 1; ++oy) {
                    const int32_t ny = y + oy;
                    if (ny < 0 || ny >= h) continue;
                    for (int32_t ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        const int32_t nx = x + ox;
                        if (nx < 0 || nx >= w) continue;
                        const size_t nidx = static_cast<size_t>(ny) * w + nx;
                        const double dr = cr - h_guide[nidx * 3 + 0];
                        const double dg = cg - h_guide[nidx * 3 + 1];
                        const double db = cb - h_guide[nidx * 3 + 2];
                        const double dc = std::sqrt(dr * dr + dg * dg + db * db);
                        const double sl = (ox != 0 && oy != 0) ? (1.4142135623730951 * spatial_step) : spatial_step;
                        const double cand = static_cast<double>(ref_cur[nidx]) + sl + static_cast<double>(color_weight) * dc;
                        if (cand < best) best = cand;
                    }
                }
                ref_nxt[idx] = static_cast<float>(best);
            }
        });
        ref_cur.swap(ref_nxt);
    }

    law33::GuardedBuf<float> d_a(pix_n);
    law33::GuardedBuf<float> d_b(pix_n);
    law33::GuardedBuf<float> d_guide(pix_n * 3);
    law33::GuardedBuf<uint8_t> d_seed(pix_n);
    d_a.upload(h_dist);
    d_guide.upload(h_guide);
    d_seed.upload(h_seed);
    d_b.poison_and_verify(3);

    const bool bad_ok =
        (es_geodesic_feather_step_f32(d_a.cptr(), d_guide.cptr(), d_seed.cptr(), d_a.ptr(),
                                      w, h, spatial_step, color_weight, nullptr) == ES_ERR_INVALID_ARG);

    for (int step = 0; step < 4; ++step) {
        if ((step & 1) == 0) {
            ES_CHECK(es_geodesic_feather_step_f32(d_a.cptr(), d_guide.cptr(), d_seed.cptr(), d_b.ptr(),
                                                  w, h, spatial_step, color_weight, nullptr));
        } else {
            ES_CHECK(es_geodesic_feather_step_f32(d_b.cptr(), d_guide.cptr(), d_seed.cptr(), d_a.ptr(),
                                                  w, h, spatial_step, color_weight, nullptr));
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_a.verify_canaries("geodesic_a") && d_b.verify_canaries("geodesic_b");
    const std::vector<float> got = d_a.download();
    const ErrStats es = compute_err_f32(got.data(), ref_cur.data(), got.size());

    const double bytes = static_cast<double>(pix_n) * (4 + 4 + 12 + 1);
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_geodesic_feather_step_f32(d_a.cptr(), d_guide.cptr(), d_seed.cptr(), d_b.ptr(),
                                              w, h, spatial_step, color_weight, nullptr));
    });
    const bool pass = bad_ok && can_ok && (es.max_abs <= 1e-4f) && (es.rel_l2 <= 1e-5f);
    law33::report_roofline("es_geodesic_feather_step_f32_256x256", pass, es.max_abs, es.rel_l2,
                           rm, "stencil_memory_bound", fails);
}

static void proof_premul_area_downscale(const TestArgs& args, int& fails) {
    const int32_t sw = 385, sh = 257;
    const int32_t dw = 173, dh = 113;

    Xorshift32 rng(0x50524504u);
    std::vector<uint8_t> h_src(static_cast<size_t>(sw) * sh * 4);
    for (int32_t y = 0; y < sh; ++y) {
        for (int32_t x = 0; x < sw; ++x) {
            const size_t b = (static_cast<size_t>(y) * sw + x) * 4;
            if (x < sw / 3) {
                h_src[b + 0] = 0u;
                h_src[b + 1] = 0u;
                h_src[b + 2] = 0u;
                h_src[b + 3] = 0u;
            } else {
                h_src[b + 0] = static_cast<uint8_t>(rng.next_u32() & 255u);
                h_src[b + 1] = static_cast<uint8_t>(rng.next_u32() & 255u);
                h_src[b + 2] = static_cast<uint8_t>(rng.next_u32() & 255u);
                h_src[b + 3] = static_cast<uint8_t>(64u + (rng.next_u32() % 192u));
            }
        }
    }

    std::vector<uint8_t> ref(static_cast<size_t>(dw) * dh * 4, 0u);
    const double scx = static_cast<double>(sw) / static_cast<double>(dw);
    const double scy = static_cast<double>(sh) / static_cast<double>(dh);
    parallel_for(dh, [&](int32_t dy) {
        const double sy0 = dy * scy, sy1 = (dy + 1) * scy;
        const int32_t iy0 = host_clamp(static_cast<int32_t>(std::floor(sy0)), 0, sh - 1);
        const int32_t iy1 = host_clamp(static_cast<int32_t>(std::ceil(sy1)), 1, sh);
        for (int32_t dx = 0; dx < dw; ++dx) {
            const double sx0 = dx * scx, sx1 = (dx + 1) * scx;
            const int32_t ix0 = host_clamp(static_cast<int32_t>(std::floor(sx0)), 0, sw - 1);
            const int32_t ix1 = host_clamp(static_cast<int32_t>(std::ceil(sx1)), 1, sw);
            double spr = 0.0, spg = 0.0, spb = 0.0, sa = 0.0, sarea = 0.0;
            for (int32_t sy = iy0; sy < iy1; ++sy) {
                const double wy = std::min(static_cast<double>(sy + 1), sy1) - std::max(static_cast<double>(sy), sy0);
                if (wy <= 0.0) continue;
                for (int32_t sx = ix0; sx < ix1; ++sx) {
                    const double wx = std::min(static_cast<double>(sx + 1), sx1) - std::max(static_cast<double>(sx), sx0);
                    if (wx <= 0.0) continue;
                    const double area = wx * wy;
                    const size_t pb = (static_cast<size_t>(sy) * sw + sx) * 4;
                    const double af = static_cast<double>(h_src[pb + 3]) / 255.0;
                    const double wa = area * af;
                    spr += wa * h_src[pb + 0];
                    spg += wa * h_src[pb + 1];
                    spb += wa * h_src[pb + 2];
                    sa += wa;
                    sarea += area;
                }
            }
            const size_t ob = (static_cast<size_t>(dy) * dw + dx) * 4;
            if (sa > 1e-12) {
                ref[ob + 0] = static_cast<uint8_t>(std::floor(std::min(255.0, std::max(0.0, spr / sa)) + 0.5));
                ref[ob + 1] = static_cast<uint8_t>(std::floor(std::min(255.0, std::max(0.0, spg / sa)) + 0.5));
                ref[ob + 2] = static_cast<uint8_t>(std::floor(std::min(255.0, std::max(0.0, spb / sa)) + 0.5));
            }
            const double oa = (sarea > 1e-12) ? ((sa / sarea) * 255.0) : 0.0;
            ref[ob + 3] = static_cast<uint8_t>(std::floor(std::min(255.0, std::max(0.0, oa)) + 0.5));
        }
    });

    law33::GuardedBuf<uint8_t> d_src(h_src.size());
    law33::GuardedBuf<uint8_t> d_dst(ref.size());
    d_src.upload(h_src);
    d_dst.poison_and_verify(4);

    const bool bad_ok =
        (es_premul_area_downscale_u8(d_src.cptr(), d_dst.ptr(), sw, sh, sw + 1, dh, nullptr) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_premul_area_downscale_u8(d_src.cptr(), d_dst.ptr(), sw, sh, dw, dh, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_dst.verify_canaries("premul_area_dst");
    const std::vector<uint8_t> got = d_dst.download();
    int max_lsb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const int d = std::abs(static_cast<int>(got[i]) - static_cast<int>(ref[i]));
        if (d > max_lsb) max_lsb = d;
    }

    const double bytes = static_cast<double>(h_src.size() + ref.size());
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_premul_area_downscale_u8(d_src.cptr(), d_dst.ptr(), sw, sh, dw, dh, nullptr));
    });
    const bool pass = bad_ok && can_ok && (max_lsb <= 1);
    law33::report_roofline("es_premul_area_downscale_u8_385to173", pass,
                           static_cast<double>(max_lsb), 0.0, rm, "area_box_memory_bound", fails);
}

static void proof_lindeberg_gauss(const TestArgs& args, int& fails) {
    const int32_t w = 256, h = 256, ch = 3;
    const float sigma = 2.25f;
    const int32_t radius = 9;
    const size_t n = static_cast<size_t>(w) * h * ch;

    Xorshift32 rng(0x4C494E05u);
    std::vector<float> h_src(n);
    fill_rand_f32(h_src, rng, -1.0f, 1.0f);

    // FP64 discrete scale-space kernel weights via Miller downward recurrence
    const double t = static_cast<double>(sigma) * static_cast<double>(sigma);
    const int32_t m_start = radius + 64;
    std::vector<double> w64(radius + 1, 0.0);
    double f_next = 0.0, f_curr = 1.0e-30;
    for (int32_t k = m_start; k >= 1; --k) {
        const double f_prev = (2.0 * k / t) * f_curr + f_next;
        if (k <= radius) w64[k] = f_curr;
        if (k == 1) w64[0] = f_prev;
        f_next = f_curr;
        f_curr = f_prev;
        if (f_curr > 1.0e100) {
            f_curr *= 1.0e-100;
            f_next *= 1.0e-100;
            for (int32_t j = k; j <= radius; ++j) w64[j] *= 1.0e-100;
            if (k == 1) w64[0] *= 1.0e-100;
        }
    }
    double norm = w64[0];
    for (int32_t k = 1; k <= radius; ++k) norm += 2.0 * w64[k];
    for (int32_t k = 0; k <= radius; ++k) w64[k] /= norm;

    std::vector<double> tmp_ref(n, 0.0);
    parallel_for(h, [&](int32_t y) {
        for (int32_t x = 0; x < w; ++x) {
            for (int32_t c = 0; c < ch; ++c) {
                double acc = w64[0] * h_src[(static_cast<size_t>(y) * w + x) * ch + c];
                for (int32_t k = 1; k <= radius; ++k) {
                    const int32_t xl = host_clamp(x - k, 0, w - 1);
                    const int32_t xr = host_clamp(x + k, 0, w - 1);
                    acc += w64[k] * (static_cast<double>(h_src[(static_cast<size_t>(y) * w + xl) * ch + c]) +
                                     static_cast<double>(h_src[(static_cast<size_t>(y) * w + xr) * ch + c]));
                }
                tmp_ref[(static_cast<size_t>(y) * w + x) * ch + c] = acc;
            }
        }
    });
    std::vector<float> ref(n, 0.0f);
    parallel_for(h, [&](int32_t y) {
        for (int32_t x = 0; x < w; ++x) {
            for (int32_t c = 0; c < ch; ++c) {
                double acc = w64[0] * tmp_ref[(static_cast<size_t>(y) * w + x) * ch + c];
                for (int32_t k = 1; k <= radius; ++k) {
                    const int32_t yu = host_clamp(y - k, 0, h - 1);
                    const int32_t yd = host_clamp(y + k, 0, h - 1);
                    acc += w64[k] * (tmp_ref[(static_cast<size_t>(yu) * w + x) * ch + c] +
                                     tmp_ref[(static_cast<size_t>(yd) * w + x) * ch + c]);
                }
                ref[(static_cast<size_t>(y) * w + x) * ch + c] = static_cast<float>(acc);
            }
        }
    });

    law33::GuardedBuf<float> d_src(n);
    law33::GuardedBuf<float> d_tmp(n);
    law33::GuardedBuf<float> d_dst(n);
    d_src.upload(h_src);
    d_tmp.poison_and_verify(5);
    d_dst.poison_and_verify(6);

    const bool bad_ok =
        (es_lindeberg_gauss_sep_f32(d_src.cptr(), d_src.ptr(), d_dst.ptr(),
                                    w, h, ch, sigma, radius, nullptr) == ES_ERR_INVALID_ARG) &&
        (es_lindeberg_gauss_sep_f32(d_src.cptr(), d_tmp.ptr(), d_dst.ptr(),
                                    w, h, 5, sigma, radius, nullptr) == ES_ERR_INVALID_ARG);

    ES_CHECK(es_lindeberg_gauss_sep_f32(d_src.cptr(), d_tmp.ptr(), d_dst.ptr(),
                                        w, h, ch, sigma, radius, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const bool can_ok = d_tmp.verify_canaries("lindeberg_tmp") &&
                        d_dst.verify_canaries("lindeberg_dst");
    const std::vector<float> got = d_dst.download();
    const ErrStats es = compute_err_f32(got.data(), ref.data(), got.size());

    const double bytes = static_cast<double>(n) * 4.0 * 4.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_lindeberg_gauss_sep_f32(d_src.cptr(), d_tmp.ptr(), d_dst.ptr(),
                                            w, h, ch, sigma, radius, nullptr));
    });
    const bool pass = bad_ok && can_ok && (es.max_abs <= 1e-4f) && (es.rel_l2 <= 1e-4f);
    law33::report_roofline("es_lindeberg_gauss_sep_f32_256x256x3", pass, es.max_abs, es.rel_l2,
                           rm, "separable_2pass_memory_bound", fails);

    // Regression: tiny subnormal sigma must produce exact finite identity kernel (no 0/0 NaN/Inf)
    d_tmp.poison_and_verify(8);
    d_dst.poison_and_verify(9);
    ES_CHECK(es_lindeberg_gauss_sep_f32(d_src.cptr(), d_tmp.ptr(), d_dst.ptr(),
                                        w, h, ch, 1.0e-40f, 4, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> got_sub = d_dst.download();
    const ErrStats es_sub = compute_err_f32(got_sub.data(), h_src.data(), got_sub.size());
    const bool sub_ok = d_dst.verify_canaries("lindeberg_subnormal_dst") && (es_sub.max_abs <= 1e-6f);
    report_case("es_lindeberg_gauss_subnormal_sigma", sub_ok, es_sub.max_abs, es_sub.rel_l2, 0.0f, 0.0, 0.0, fails);
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int fails = 0;

    law33::run_canary_self_test(fails);
    proof_patchmatch_vote(args, fails);
    proof_jbu_mask_upsample(args, fails);
    proof_geodesic_feather(args, fails);
    proof_premul_area_downscale(args, fails);
    proof_lindeberg_gauss(args, fails);

    if (fails > 0) {
        std::fprintf(stderr, "FAIL: %d image_synth_ops proof(s) failed\n", fails);
        return 1;
    }
    std::printf("PASS: all image_synth_ops Law 33 proofs passed\n");
    return 0;
}
