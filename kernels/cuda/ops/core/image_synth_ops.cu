// Portable STACK:0 LOCAL:0 CUDA kernels for image-synthesis compute operations:
// 1. Parallel gather-based patch voting accumulation (es_patchmatch_vote_f32)
// 2. Fast uniform-window-skipping Joint-Bilateral Mask Upsampling (es_jbu_mask_upsample_f32)
// 3. Gradient-weighted geodesic relaxation step (es_geodesic_feather_step_f32)
// 4. Premultiplied-alpha exact area RGBA8 downscaling (es_premul_area_downscale_u8)
// 5. Separable discrete scale-space Gaussian convolution (es_lindeberg_gauss_sep_f32)

#include "es_kernels/image_synth_ops.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t kMaxPatchRadius = 16;
constexpr int32_t kMaxJbuRadius = 8;
constexpr int32_t kMaxGaussRadius = 64;
constexpr float kGeodesicInf = 1.0e6f;

__device__ __forceinline__ int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ uint8_t clamp_u8_f32(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return static_cast<uint8_t>(floorf(v + 0.5f));
}

// ============================================================================
// 1. Parallel Patch Voting Accumulation (Gather-based, zero atomics)
// ============================================================================
__global__ void es_patchmatch_vote_f32_kernel(
    const float* __restrict__ src_rgb,
    const int32_t* __restrict__ nnf_xy,
    const float* __restrict__ nnf_dist,
    const uint8_t* __restrict__ mask,
    float* __restrict__ dst_rgb,
    int32_t w,
    int32_t h,
    int32_t patch_radius,
    float inv_two_sigma2)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(w) * h;
    if (idx >= total) return;

    const int32_t y = static_cast<int32_t>(idx / w);
    const int32_t x = static_cast<int32_t>(idx - static_cast<int64_t>(y) * w);
    const int64_t out_base = idx * 3;

    if (mask != nullptr && mask[idx] == 0u) {
        const float r = src_rgb[out_base + 0];
        const float g = src_rgb[out_base + 1];
        const float b = src_rgb[out_base + 2];
        dst_rgb[out_base + 0] = isfinite(r) ? r : 0.0f;
        dst_rgb[out_base + 1] = isfinite(g) ? g : 0.0f;
        dst_rgb[out_base + 2] = isfinite(b) ? b : 0.0f;
        return;
    }

    const int32_t dy_lo = (y - patch_radius < 0) ? -y : -patch_radius;
    const int32_t dy_hi = (y + patch_radius >= h) ? (h - 1 - y) : patch_radius;
    const int32_t dx_lo = (x - patch_radius < 0) ? -x : -patch_radius;
    const int32_t dx_hi = (x + patch_radius >= w) ? (w - 1 - x) : patch_radius;

    float acc_r = 0.0f;
    float acc_g = 0.0f;
    float acc_b = 0.0f;
    float acc_w = 0.0f;

    for (int32_t dy = dy_lo; dy <= dy_hi; ++dy) {
        const int32_t qy = y + dy;
        const int64_t q_row = static_cast<int64_t>(qy) * w;
        for (int32_t dx = dx_lo; dx <= dx_hi; ++dx) {
            const int32_t qx = x + dx;
            const int64_t q_idx = q_row + qx;
            const int32_t sx = nnf_xy[q_idx * 2 + 0];
            const int32_t sy = nnf_xy[q_idx * 2 + 1];
            const int32_t px = sx - dx;
            const int32_t py = sy - dy;
            if (px < 0 || px >= w || py < 0 || py >= h) continue;

            float wt = 1.0f;
            if (nnf_dist != nullptr && inv_two_sigma2 > 0.0f) {
                const float d = nnf_dist[q_idx];
                if (!isfinite(d)) continue;
                const float d_clamped = (d > 0.0f) ? d : 0.0f;
                wt = fmaxf(1.0e-6f, expf(-d_clamped * inv_two_sigma2));
            }

            const int64_t p_base = (static_cast<int64_t>(py) * w + px) * 3;
            const float sr = src_rgb[p_base + 0];
            const float sg = src_rgb[p_base + 1];
            const float sb = src_rgb[p_base + 2];
            if (!isfinite(sr) || !isfinite(sg) || !isfinite(sb)) continue;

            acc_r = fmaf(wt, sr, acc_r);
            acc_g = fmaf(wt, sg, acc_g);
            acc_b = fmaf(wt, sb, acc_b);
            acc_w += wt;
        }
    }

    if (acc_w > 1.0e-12f && isfinite(acc_w)) {
        const float inv_w = 1.0f / acc_w;
        dst_rgb[out_base + 0] = acc_r * inv_w;
        dst_rgb[out_base + 1] = acc_g * inv_w;
        dst_rgb[out_base + 2] = acc_b * inv_w;
    } else {
        const float r = src_rgb[out_base + 0];
        const float g = src_rgb[out_base + 1];
        const float b = src_rgb[out_base + 2];
        dst_rgb[out_base + 0] = isfinite(r) ? r : 0.0f;
        dst_rgb[out_base + 1] = isfinite(g) ? g : 0.0f;
        dst_rgb[out_base + 2] = isfinite(b) ? b : 0.0f;
    }
}

// ============================================================================
// 2. Fast windowSum-Skipping Joint-Bilateral Mask Upsampling
// ============================================================================
__global__ void es_jbu_mask_upsample_f32_kernel(
    const float* __restrict__ low_mask,
    const float* __restrict__ guide_rgb,
    float* __restrict__ out_mask,
    int32_t low_w,
    int32_t low_h,
    int32_t high_w,
    int32_t high_h,
    int32_t radius,
    float inv_two_sigma_s2,
    float inv_two_sigma_r2)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(high_w) * high_h;
    if (idx >= total) return;

    const int32_t hy = static_cast<int32_t>(idx / high_w);
    const int32_t hx = static_cast<int32_t>(idx - static_cast<int64_t>(hy) * high_w);

    const float scale_x = static_cast<float>(low_w) / static_cast<float>(high_w);
    const float scale_y = static_cast<float>(low_h) / static_cast<float>(high_h);
    const float fx = (static_cast<float>(hx) + 0.5f) * scale_x - 0.5f;
    const float fy = (static_cast<float>(hy) + 0.5f) * scale_y - 0.5f;
    const int32_t cx = static_cast<int32_t>(floorf(fx + 0.5f));
    const int32_t cy = static_cast<int32_t>(floorf(fy + 0.5f));

    // Fast windowSum / uniform-window early exit:
    // If all finite mask samples in the window are identical (e.g. solid 0 or 1),
    // any positive-weighted bilateral average equals that constant value exactly.
    float win_min = 2.0f;
    float win_max = -1.0f;
    float win_sum = 0.0f;
    int32_t win_cnt = 0;

    for (int32_t dy = -radius; dy <= radius; ++dy) {
        const int32_t ly = clamp_i32(cy + dy, 0, low_h - 1);
        const int64_t l_row = static_cast<int64_t>(ly) * low_w;
        for (int32_t dx = -radius; dx <= radius; ++dx) {
            const int32_t lx = clamp_i32(cx + dx, 0, low_w - 1);
            const float m = low_mask[l_row + lx];
            if (!isfinite(m)) continue;
            const float mc = fminf(fmaxf(m, 0.0f), 1.0f);
            if (mc < win_min) win_min = mc;
            if (mc > win_max) win_max = mc;
            win_sum += mc;
            ++win_cnt;
        }
    }

    if (win_cnt == 0) {
        out_mask[idx] = 0.0f;
        return;
    }
    if ((win_max - win_min) <= 1.0e-6f) {
        out_mask[idx] = win_sum / static_cast<float>(win_cnt);
        return;
    }

    const int64_t g_base = idx * 3;
    const float gr = guide_rgb[g_base + 0];
    const float gg = guide_rgb[g_base + 1];
    const float gb = guide_rgb[g_base + 2];
    const bool center_ok = isfinite(gr) && isfinite(gg) && isfinite(gb);

    const float inv_scale_x = static_cast<float>(high_w) / static_cast<float>(low_w);
    const float inv_scale_y = static_cast<float>(high_h) / static_cast<float>(low_h);

    float num = 0.0f;
    float den = 0.0f;

    for (int32_t dy = -radius; dy <= radius; ++dy) {
        const int32_t ly = clamp_i32(cy + dy, 0, low_h - 1);
        const float dsy = static_cast<float>(ly) - fy;
        const int32_t ghy = clamp_i32(
            static_cast<int32_t>(floorf((static_cast<float>(ly) + 0.5f) * inv_scale_y)),
            0, high_h - 1);
        const int64_t l_row = static_cast<int64_t>(ly) * low_w;
        const int64_t gh_row = static_cast<int64_t>(ghy) * high_w;

        for (int32_t dx = -radius; dx <= radius; ++dx) {
            const int32_t lx = clamp_i32(cx + dx, 0, low_w - 1);
            const float m = low_mask[l_row + lx];
            if (!isfinite(m)) continue;
            const float mc = fminf(fmaxf(m, 0.0f), 1.0f);

            const float dsx = static_cast<float>(lx) - fx;
            const float ds2 = dsx * dsx + dsy * dsy;

            float dr2 = 0.0f;
            if (center_ok) {
                const int32_t ghx = clamp_i32(
                    static_cast<int32_t>(floorf((static_cast<float>(lx) + 0.5f) * inv_scale_x)),
                    0, high_w - 1);
                const int64_t nb_base = (gh_row + ghx) * 3;
                const float nr = guide_rgb[nb_base + 0];
                const float ng = guide_rgb[nb_base + 1];
                const float nb = guide_rgb[nb_base + 2];
                if (isfinite(nr) && isfinite(ng) && isfinite(nb)) {
                    const float dr = gr - nr;
                    const float dg = gg - ng;
                    const float db = gb - nb;
                    dr2 = dr * dr + dg * dg + db * db;
                }
            }

            const float wt = expf(-(ds2 * inv_two_sigma_s2 + dr2 * inv_two_sigma_r2));
            if (!isfinite(wt) || wt <= 0.0f) continue;
            num = fmaf(wt, mc, num);
            den += wt;
        }
    }

    out_mask[idx] = (den > 1.0e-12f && isfinite(den)) ? fminf(fmaxf(num / den, 0.0f), 1.0f) : 0.0f;
}

// ============================================================================
// 3. Parallel Gradient-Weighted Geodesic Relaxation Step (8-connected Jacobi)
// ============================================================================
__global__ void es_geodesic_feather_step_f32_kernel(
    const float* __restrict__ dist_in,
    const float* __restrict__ guide_rgb,
    const uint8_t* __restrict__ seed_mask,
    float* __restrict__ dist_out,
    int32_t w,
    int32_t h,
    float spatial_step,
    float color_weight)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(w) * h;
    if (idx >= total) return;

    if (seed_mask != nullptr && seed_mask[idx] != 0u) {
        dist_out[idx] = 0.0f;
        return;
    }

    const int32_t y = static_cast<int32_t>(idx / w);
    const int32_t x = static_cast<int32_t>(idx - static_cast<int64_t>(y) * w);

    float best = dist_in[idx];
    if (!isfinite(best) || best < 0.0f) {
        best = kGeodesicInf;
    }

    const int64_t c_base = idx * 3;
    const float cr = guide_rgb[c_base + 0];
    const float cg = guide_rgb[c_base + 1];
    const float cb = guide_rgb[c_base + 2];
    const bool c_ok = isfinite(cr) && isfinite(cg) && isfinite(cb);
    const float diag_step = 1.41421356237f * spatial_step;

    for (int32_t oy = -1; oy <= 1; ++oy) {
        const int32_t ny = y + oy;
        if (ny < 0 || ny >= h) continue;
        const int64_t n_row = static_cast<int64_t>(ny) * w;
        for (int32_t ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            const int32_t nx = x + ox;
            if (nx < 0 || nx >= w) continue;

            const int64_t n_idx = n_row + nx;
            const float nd = dist_in[n_idx];
            if (!isfinite(nd) || nd < 0.0f) continue;

            float dc = 0.0f;
            if (c_ok && color_weight > 0.0f) {
                const int64_t n_base = n_idx * 3;
                const float nr = guide_rgb[n_base + 0];
                const float ng = guide_rgb[n_base + 1];
                const float nb = guide_rgb[n_base + 2];
                if (isfinite(nr) && isfinite(ng) && isfinite(nb)) {
                    const float dr = cr - nr;
                    const float dg = cg - ng;
                    const float db = cb - nb;
                    dc = sqrtf(dr * dr + dg * dg + db * db);
                }
            }

            const float step_len = (ox != 0 && oy != 0) ? diag_step : spatial_step;
            const float cand = nd + step_len + color_weight * dc;
            if (isfinite(cand) && cand < best) {
                best = cand;
            }
        }
    }

    dist_out[idx] = best;
}

// ============================================================================
// 4. Premultiplied-Alpha Exact Area Downscaling (RGBA8)
// ============================================================================
__global__ void es_premul_area_downscale_u8_kernel(
    const uint8_t* __restrict__ src_rgba,
    uint8_t* __restrict__ dst_rgba,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(dst_w) * dst_h;
    if (idx >= total) return;

    const int32_t dy = static_cast<int32_t>(idx / dst_w);
    const int32_t dx = static_cast<int32_t>(idx - static_cast<int64_t>(dy) * dst_w);

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float sx0 = static_cast<float>(dx) * scale_x;
    const float sx1 = static_cast<float>(dx + 1) * scale_x;
    const float sy0 = static_cast<float>(dy) * scale_y;
    const float sy1 = static_cast<float>(dy + 1) * scale_y;

    const int32_t ix0 = clamp_i32(static_cast<int32_t>(floorf(sx0)), 0, src_w - 1);
    const int32_t ix1 = clamp_i32(static_cast<int32_t>(ceilf(sx1)), 1, src_w);
    const int32_t iy0 = clamp_i32(static_cast<int32_t>(floorf(sy0)), 0, src_h - 1);
    const int32_t iy1 = clamp_i32(static_cast<int32_t>(ceilf(sy1)), 1, src_h);

    float sum_pr = 0.0f;
    float sum_pg = 0.0f;
    float sum_pb = 0.0f;
    float sum_a = 0.0f;
    float sum_area = 0.0f;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int32_t sy = iy0; sy < iy1; ++sy) {
        const float y_hi = fminf(static_cast<float>(sy + 1), sy1);
        const float y_lo = fmaxf(static_cast<float>(sy), sy0);
        const float wy = y_hi - y_lo;
        if (wy <= 0.0f) continue;

        const int64_t row_base = static_cast<int64_t>(sy) * src_w;
        for (int32_t sx = ix0; sx < ix1; ++sx) {
            const float x_hi = fminf(static_cast<float>(sx + 1), sx1);
            const float x_lo = fmaxf(static_cast<float>(sx), sx0);
            const float wx = x_hi - x_lo;
            if (wx <= 0.0f) continue;

            const float area = wx * wy;
            const int64_t p_base = (row_base + sx) * 4;
            const float af = static_cast<float>(src_rgba[p_base + 3]) * kInv255;
            const float w_alpha = area * af;

            sum_pr = fmaf(w_alpha, static_cast<float>(src_rgba[p_base + 0]), sum_pr);
            sum_pg = fmaf(w_alpha, static_cast<float>(src_rgba[p_base + 1]), sum_pg);
            sum_pb = fmaf(w_alpha, static_cast<float>(src_rgba[p_base + 2]), sum_pb);
            sum_a += w_alpha;
            sum_area += area;
        }
    }

    const int64_t out_base = idx * 4;
    const float out_af = (sum_area > 1.0e-12f) ? (sum_a / sum_area) : 0.0f;
    if (sum_a > 1.0e-12f && isfinite(sum_a)) {
        const float inv_a = 1.0f / sum_a;
        dst_rgba[out_base + 0] = clamp_u8_f32(sum_pr * inv_a);
        dst_rgba[out_base + 1] = clamp_u8_f32(sum_pg * inv_a);
        dst_rgba[out_base + 2] = clamp_u8_f32(sum_pb * inv_a);
    } else {
        dst_rgba[out_base + 0] = 0u;
        dst_rgba[out_base + 1] = 0u;
        dst_rgba[out_base + 2] = 0u;
    }
    dst_rgba[out_base + 3] = clamp_u8_f32(out_af * 255.0f);
}

// ============================================================================
// 5. Separable Exact Discrete Scale-Space Gaussian Convolution
//    Computes T(k; t) = exp(-t) * I_k(t) via downward recurrence in __shared__
//    FP64 scratch (zero local/stack memory, exact DC normalization).
// ============================================================================
__device__ __forceinline__ void compute_discrete_gauss_weights_smem(
    double* sh_w64,
    float* sh_w,
    float sigma,
    int32_t radius)
{
    if (threadIdx.x == 0) {
        if (radius <= 0 || sigma <= 0.0f) {
            sh_w[0] = 1.0f;
            for (int32_t k = 1; k <= radius; ++k) {
                sh_w[k] = 0.0f;
            }
        } else {
            const double t = static_cast<double>(sigma) * static_cast<double>(sigma);
            if (!(t > 0.0) || !isfinite(t) || t < 1.0e-12) {
                sh_w[0] = 1.0f;
                for (int32_t k = 1; k <= radius; ++k) {
                    sh_w[k] = 0.0f;
                }
            } else {
                const int32_t extra = 48 + static_cast<int32_t>(ceil(2.0 * static_cast<double>(sigma)));
                const int32_t m_start = radius + extra;

                double f_next = 0.0;
                double f_curr = 1.0e-30;
                for (int32_t k = m_start; k >= 1; --k) {
                    const double f_prev = (2.0 * static_cast<double>(k) / t) * f_curr + f_next;
                    if (k <= radius) {
                        sh_w64[k] = f_curr;
                    }
                    if (k == 1) {
                        sh_w64[0] = f_prev;
                    }
                    f_next = f_curr;
                    f_curr = f_prev;
                    if (f_curr > 1.0e100) {
                        const double inv_scale = 1.0e-100;
                        f_curr *= inv_scale;
                        f_next *= inv_scale;
                        for (int32_t j = k; j <= radius; ++j) {
                            sh_w64[j] *= inv_scale;
                        }
                        if (k == 1) {
                            sh_w64[0] *= inv_scale;
                        }
                    }
                }

                double norm = sh_w64[0];
                for (int32_t k = 1; k <= radius; ++k) {
                    norm += 2.0 * sh_w64[k];
                }
                const double inv_norm = (norm > 0.0 && isfinite(norm)) ? (1.0 / norm) : 1.0;
                for (int32_t k = 0; k <= radius; ++k) {
                    sh_w[k] = static_cast<float>(sh_w64[k] * inv_norm);
                }
            }
        }
    }
    __syncthreads();
}

__global__ void es_lindeberg_gauss_horiz_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__ tmp,
    int32_t w,
    int32_t h,
    int32_t channels,
    float sigma,
    int32_t radius)
{
    __shared__ double sh_w64[kMaxGaussRadius + 1];
    __shared__ float sh_w[kMaxGaussRadius + 1];
    compute_discrete_gauss_weights_smem(sh_w64, sh_w, sigma, radius);

    const int64_t elem = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(w) * h * channels;
    if (elem >= total) return;

    const int32_t c = static_cast<int32_t>(elem % channels);
    const int64_t pix = elem / channels;
    const int32_t y = static_cast<int32_t>(pix / w);
    const int32_t x = static_cast<int32_t>(pix - static_cast<int64_t>(y) * w);
    const int64_t row_base = static_cast<int64_t>(y) * w;

    float center = src[elem];
    if (!isfinite(center)) center = 0.0f;
    float acc = sh_w[0] * center;

    for (int32_t k = 1; k <= radius; ++k) {
        const float wk = sh_w[k];
        const int32_t xl = clamp_i32(x - k, 0, w - 1);
        const int32_t xr = clamp_i32(x + k, 0, w - 1);
        float vl = src[(row_base + xl) * channels + c];
        float vr = src[(row_base + xr) * channels + c];
        if (!isfinite(vl)) vl = 0.0f;
        if (!isfinite(vr)) vr = 0.0f;
        acc = fmaf(wk, vl + vr, acc);
    }

    tmp[elem] = acc;
}

__global__ void es_lindeberg_gauss_vert_f32_kernel(
    const float* __restrict__ tmp,
    float* __restrict__ dst,
    int32_t w,
    int32_t h,
    int32_t channels,
    float sigma,
    int32_t radius)
{
    __shared__ double sh_w64[kMaxGaussRadius + 1];
    __shared__ float sh_w[kMaxGaussRadius + 1];
    compute_discrete_gauss_weights_smem(sh_w64, sh_w, sigma, radius);

    const int64_t elem = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(w) * h * channels;
    if (elem >= total) return;

    const int32_t c = static_cast<int32_t>(elem % channels);
    const int64_t pix = elem / channels;
    const int32_t y = static_cast<int32_t>(pix / w);
    const int32_t x = static_cast<int32_t>(pix - static_cast<int64_t>(y) * w);

    float center = tmp[elem];
    if (!isfinite(center)) center = 0.0f;
    float acc = sh_w[0] * center;

    for (int32_t k = 1; k <= radius; ++k) {
        const float wk = sh_w[k];
        const int32_t yu = clamp_i32(y - k, 0, h - 1);
        const int32_t yd = clamp_i32(y + k, 0, h - 1);
        float vu = tmp[(static_cast<int64_t>(yu) * w + x) * channels + c];
        float vd = tmp[(static_cast<int64_t>(yd) * w + x) * channels + c];
        if (!isfinite(vu)) vu = 0.0f;
        if (!isfinite(vd)) vd = 0.0f;
        acc = fmaf(wk, vu + vd, acc);
    }

    dst[elem] = acc;
}

}  // namespace

extern "C" {

es_status_t es_patchmatch_vote_f32(
    const float* src_rgb,
    const int32_t* nnf_xy,
    const float* nnf_dist,
    const uint8_t* mask,
    float* dst_rgb,
    int32_t w,
    int32_t h,
    int32_t patch_radius,
    float weight_sigma,
    es_stream_t stream)
{
    if (src_rgb == nullptr || nnf_xy == nullptr || dst_rgb == nullptr || src_rgb == dst_rgb) {
        return ES_ERR_INVALID_ARG;
    }
    if (w <= 0 || h <= 0 || patch_radius < 0 || patch_radius > kMaxPatchRadius) {
        return ES_ERR_INVALID_ARG;
    }
    if (!isfinite(weight_sigma) || weight_sigma < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t total = static_cast<int64_t>(w) * h;
    constexpr int32_t kThreads = 256;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks <= 0 || blocks > 0x7FFFFFFFLL) {
        return ES_ERR_INVALID_ARG;
    }

    const float inv_two_sigma2 =
        (weight_sigma > 0.0f) ? (1.0f / (2.0f * weight_sigma * weight_sigma)) : 0.0f;
    if (!isfinite(inv_two_sigma2)) {
        return ES_ERR_INVALID_ARG;
    }

    es_patchmatch_vote_f32_kernel<<<static_cast<uint32_t>(blocks), kThreads, 0,
                                    reinterpret_cast<cudaStream_t>(stream)>>>(
        src_rgb, nnf_xy, nnf_dist, mask, dst_rgb, w, h, patch_radius, inv_two_sigma2);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_jbu_mask_upsample_f32(
    const float* low_mask,
    const float* guide_rgb,
    float* out_mask,
    int32_t low_w,
    int32_t low_h,
    int32_t high_w,
    int32_t high_h,
    int32_t radius,
    float sigma_spatial,
    float sigma_range,
    es_stream_t stream)
{
    if (low_mask == nullptr || guide_rgb == nullptr || out_mask == nullptr || low_mask == out_mask) {
        return ES_ERR_INVALID_ARG;
    }
    if (low_w <= 0 || low_h <= 0 || high_w <= 0 || high_h <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (radius < 0 || radius > kMaxJbuRadius) {
        return ES_ERR_INVALID_ARG;
    }
    if (!isfinite(sigma_spatial) || sigma_spatial <= 0.0f ||
        !isfinite(sigma_range) || sigma_range <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }

    const float inv_two_s2 = 1.0f / (2.0f * sigma_spatial * sigma_spatial);
    const float inv_two_r2 = 1.0f / (2.0f * sigma_range * sigma_range);
    if (!isfinite(inv_two_s2) || !isfinite(inv_two_r2)) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t total = static_cast<int64_t>(high_w) * high_h;
    constexpr int32_t kThreads = 256;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks <= 0 || blocks > 0x7FFFFFFFLL) {
        return ES_ERR_INVALID_ARG;
    }

    es_jbu_mask_upsample_f32_kernel<<<static_cast<uint32_t>(blocks), kThreads, 0,
                                      reinterpret_cast<cudaStream_t>(stream)>>>(
        low_mask, guide_rgb, out_mask, low_w, low_h, high_w, high_h,
        radius, inv_two_s2, inv_two_r2);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_geodesic_feather_step_f32(
    const float* dist_in,
    const float* guide_rgb,
    const uint8_t* seed_mask,
    float* dist_out,
    int32_t w,
    int32_t h,
    float spatial_step,
    float color_weight,
    es_stream_t stream)
{
    if (dist_in == nullptr || guide_rgb == nullptr || dist_out == nullptr || dist_in == dist_out) {
        return ES_ERR_INVALID_ARG;
    }
    if (w <= 0 || h <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (!isfinite(spatial_step) || spatial_step <= 0.0f ||
        !isfinite(color_weight) || color_weight < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t total = static_cast<int64_t>(w) * h;
    constexpr int32_t kThreads = 256;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks <= 0 || blocks > 0x7FFFFFFFLL) {
        return ES_ERR_INVALID_ARG;
    }

    es_geodesic_feather_step_f32_kernel<<<static_cast<uint32_t>(blocks), kThreads, 0,
                                          reinterpret_cast<cudaStream_t>(stream)>>>(
        dist_in, guide_rgb, seed_mask, dist_out, w, h, spatial_step, color_weight);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_premul_area_downscale_u8(
    const uint8_t* src_rgba,
    uint8_t* dst_rgba,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    es_stream_t stream)
{
    if (src_rgba == nullptr || dst_rgba == nullptr || src_rgba == dst_rgba) {
        return ES_ERR_INVALID_ARG;
    }
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (dst_w > src_w || dst_h > src_h) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t total = static_cast<int64_t>(dst_w) * dst_h;
    constexpr int32_t kThreads = 256;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks <= 0 || blocks > 0x7FFFFFFFLL) {
        return ES_ERR_INVALID_ARG;
    }

    es_premul_area_downscale_u8_kernel<<<static_cast<uint32_t>(blocks), kThreads, 0,
                                         reinterpret_cast<cudaStream_t>(stream)>>>(
        src_rgba, dst_rgba, src_w, src_h, dst_w, dst_h);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lindeberg_gauss_sep_f32(
    const float* src,
    float* tmp,
    float* dst,
    int32_t w,
    int32_t h,
    int32_t channels,
    float sigma,
    int32_t radius,
    es_stream_t stream)
{
    if (src == nullptr || tmp == nullptr || dst == nullptr || tmp == src || tmp == dst) {
        return ES_ERR_INVALID_ARG;
    }
    if (w <= 0 || h <= 0 || channels < 1 || channels > 4) {
        return ES_ERR_INVALID_ARG;
    }
    if (!isfinite(sigma) || sigma < 0.0f || radius < 0 || radius > kMaxGaussRadius) {
        return ES_ERR_INVALID_ARG;
    }

    int32_t eff_radius = radius;
    if (sigma == 0.0f) {
        eff_radius = 0;
    } else if (eff_radius == 0) {
        const int32_t auto_r = static_cast<int32_t>(ceilf(4.0f * sigma));
        eff_radius = (auto_r < 1) ? 1 : ((auto_r > kMaxGaussRadius) ? kMaxGaussRadius : auto_r);
    }

    const int64_t total = static_cast<int64_t>(w) * h * channels;
    constexpr int32_t kThreads = 256;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks <= 0 || blocks > 0x7FFFFFFFLL) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    es_lindeberg_gauss_horiz_f32_kernel<<<static_cast<uint32_t>(blocks), kThreads, 0, cu_stream>>>(
        src, tmp, w, h, channels, sigma, eff_radius);
    if (cudaGetLastError() != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    es_lindeberg_gauss_vert_f32_kernel<<<static_cast<uint32_t>(blocks), kThreads, 0, cu_stream>>>(
        tmp, dst, w, h, channels, sigma, eff_radius);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
