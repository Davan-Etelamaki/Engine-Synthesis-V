// GPU CUDA RGBA u8 image-ops kernels for the AI image editor.
// Implements all 6 es_diff_img_* entry points matching kernels/cpu/es_image_ops_cpu.c.
// Zero device globals, explicit stream handle, STACK:0 LOCAL:0 on sm_89 and sm_120.

#include "es_kernels/types.h"
#include "diffusion/image_ops_common.cuh"

namespace {
using namespace es_img_detail;

// ============================================================================
// 1. Tone kernel (scalar fields -> 0 LOCAL / 0 STACK)
// ============================================================================

struct ToneParams {
    float in_black, inv_in, inv_gamma, out_black, out_span;
    float temp, tint, vibrance, saturation, hue_deg, lightness;
    float shadows, highlights;
    float sh_cr, sh_mg, sh_yb, mid_cr, mid_mg, mid_yb, hi_cr, hi_mg, hi_yb;
    uint32_t flags;
    int32_t levels;
    float thresh_v;
    int32_t do_gamma, do_wb, do_shhi, do_cb, do_vib, do_hsl;
};

__global__ __launch_bounds__(256) void img_tone_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ lut,
    int32_t w,
    int32_t h,
    ToneParams tp)
{
    __shared__ uint8_t sh_lut[768];
    const int use_lut = ((tp.flags & 1u) != 0u) && (lut != nullptr);
    if (use_lut) {
        const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
        for (int i = tid; i < 768; i += 256) {
            sh_lut[i] = lut[i];
        }
        __syncthreads();
    }

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const uint8_t* sp = src + idx * 4;
    const float sr = sp[0] * (1.0f / 255.0f);
    const float sg = sp[1] * (1.0f / 255.0f);
    const float sb = sp[2] * (1.0f / 255.0f);

    float r = clamp01((sr - tp.in_black) * tp.inv_in);
    float g = clamp01((sg - tp.in_black) * tp.inv_in);
    float b = clamp01((sb - tp.in_black) * tp.inv_in);
    if (tp.do_gamma) {
        r = powf(r, tp.inv_gamma);
        g = powf(g, tp.inv_gamma);
        b = powf(b, tp.inv_gamma);
    }
    r = clamp01(tp.out_black + r * tp.out_span);
    g = clamp01(tp.out_black + g * tp.out_span);
    b = clamp01(tp.out_black + b * tp.out_span);

    if (use_lut) {
        r = sh_lut[0 * 256 + f01_to_u8(r)] * (1.0f / 255.0f);
        g = sh_lut[1 * 256 + f01_to_u8(g)] * (1.0f / 255.0f);
        b = sh_lut[2 * 256 + f01_to_u8(b)] * (1.0f / 255.0f);
    }
    if (tp.do_wb) {
        r = clamp01(r + tp.temp * 0.25f + tp.tint * 0.125f);
        g = clamp01(g - tp.tint * 0.25f);
        b = clamp01(b - tp.temp * 0.25f + tp.tint * 0.125f);
    }
    if (tp.do_shhi) {
        float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float dlt = tp.shadows * 0.5f * (1.0f - luma) * (1.0f - luma) + tp.highlights * 0.5f * luma * luma;
        r = clamp01(r + dlt);
        g = clamp01(g + dlt);
        b = clamp01(b + dlt);
    }
    if (tp.do_cb) {
        float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float w_sh = fmaxf(0.0f, 1.0f - 2.0f * luma);
        float w_hi = fmaxf(0.0f, 2.0f * luma - 1.0f);
        float w_mid = 1.0f - fabsf(2.0f * luma - 1.0f);
        r = clamp01(r + (tp.sh_cr * w_sh + tp.mid_cr * w_mid + tp.hi_cr * w_hi) * 0.35f);
        g = clamp01(g + (tp.sh_mg * w_sh + tp.mid_mg * w_mid + tp.hi_mg * w_hi) * 0.35f);
        b = clamp01(b + (tp.sh_yb * w_sh + tp.mid_yb * w_mid + tp.hi_yb * w_hi) * 0.35f);
    }
    if (tp.do_vib) {
        float mx = fmaxf(r, fmaxf(g, b));
        float mn = fminf(r, fminf(g, b));
        float avg = (r + g + b) * (1.0f / 3.0f);
        float amt = tp.vibrance * (1.0f - (mx - mn));
        r = clamp01(r + (r - avg) * amt);
        g = clamp01(g + (g - avg) * amt);
        b = clamp01(b + (b - avg) * amt);
    }
    if (tp.do_hsl) {
        if ((tp.flags & 2u) != 0u) {
            float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            hsl_to_rgb(wrap01(tp.hue_deg * (1.0f / 360.0f)), clamp01(tp.saturation),
                       clamp01(luma + tp.lightness * 0.5f), r, g, b);
        } else {
            float hh, ss, ll;
            rgb_to_hsl(r, g, b, hh, ss, ll);
            hsl_to_rgb(wrap01(hh + tp.hue_deg * (1.0f / 360.0f)),
                       clamp01(ss * (1.0f + tp.saturation)),
                       clamp01(ll + tp.lightness * 0.5f), r, g, b);
        }
    }
    if ((tp.flags & 16u) != 0u) {
        float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        r = g = b = luma;
    }
    if ((tp.flags & 32u) != 0u) {
        r = 1.0f - r;
        g = 1.0f - g;
        b = 1.0f - b;
    }
    if ((tp.flags & 8u) != 0u) {
        float sc = static_cast<float>(tp.levels - 1);
        r = floorf(r * sc + 0.5f) / sc;
        g = floorf(g * sc + 0.5f) / sc;
        b = floorf(b * sc + 0.5f) / sc;
    }
    if ((tp.flags & 4u) != 0u) {
        float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float tv = (luma >= tp.thresh_v) ? 1.0f : 0.0f;
        r = g = b = tv;
    }
    if (mask != nullptr) {
        float m = mask[idx] * (1.0f / 255.0f);
        r = sr + (r - sr) * m;
        g = sg + (g - sg) * m;
        b = sb + (b - sb) * m;
    }
    uint8_t* dp = dst + idx * 4;
    dp[0] = f01_to_u8(r);
    dp[1] = f01_to_u8(g);
    dp[2] = f01_to_u8(b);
    dp[3] = sp[3];
}

// ============================================================================
// 2. Blur / Sharpen kernels
// ============================================================================

__global__ __launch_bounds__(256) void img_gauss_rgba_h_kernel(
    const uint8_t* __restrict__ src,
    float* __restrict__ tmp,
    int32_t w, int32_t h, int32_t rad, float inv2s2)
{
    __shared__ float sh_w[129];
    const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    const int klen = 2 * rad + 1;
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < klen; ++i) {
            int d = i - rad;
            float wt = expf(-static_cast<float>(d * d) * inv2s2);
            sh_w[i] = wt;
            sum += wt;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < klen; ++i) {
            sh_w[i] *= inv;
        }
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t row = static_cast<int64_t>(y) * w;
    float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        int32_t sx = clamp_i32(x + d, 0, w - 1);
        float wt = sh_w[d + rad];
        const uint8_t* sp = src + (row + sx) * 4;
        sr += sp[0] * wt;
        sg += sp[1] * wt;
        sb += sp[2] * wt;
        sa += sp[3] * wt;
    }
    float* tp = tmp + (row + x) * 4;
    tp[0] = sr;
    tp[1] = sg;
    tp[2] = sb;
    tp[3] = sa;
}

__global__ __launch_bounds__(256) void img_gauss_rgba_v_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ tmp,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    int32_t w, int32_t h, int32_t rad, float inv2s2,
    int32_t is_unsharp, float amount, float thresh_u8)
{
    __shared__ float sh_w[129];
    const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    const int klen = 2 * rad + 1;
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < klen; ++i) {
            int d = i - rad;
            float wt = expf(-static_cast<float>(d * d) * inv2s2);
            sh_w[i] = wt;
            sum += wt;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < klen; ++i) {
            sh_w[i] *= inv;
        }
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        int32_t sy = clamp_i32(y + d, 0, h - 1);
        float wt = sh_w[d + rad];
        const float* tp = tmp + (static_cast<int64_t>(sy) * w + x) * 4;
        sr += tp[0] * wt;
        sg += tp[1] * wt;
        sb += tp[2] * wt;
        sa += tp[3] * wt;
    }
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const uint8_t* sp = src + idx * 4;
    float or_ = sr, og = sg, ob = sb, oa = sa;
    if (is_unsharp) {
        float dr = static_cast<float>(sp[0]) - sr;
        float dg = static_cast<float>(sp[1]) - sg;
        float db = static_cast<float>(sp[2]) - sb;
        or_ = (fabsf(dr) >= thresh_u8) ? (static_cast<float>(sp[0]) + amount * dr) : static_cast<float>(sp[0]);
        og = (fabsf(dg) >= thresh_u8) ? (static_cast<float>(sp[1]) + amount * dg) : static_cast<float>(sp[1]);
        ob = (fabsf(db) >= thresh_u8) ? (static_cast<float>(sp[2]) + amount * db) : static_cast<float>(sp[2]);
        oa = static_cast<float>(sp[3]);
    }
    if (mask != nullptr) {
        float m = mask[idx] * (1.0f / 255.0f);
        or_ = sp[0] + (or_ - sp[0]) * m;
        og = sp[1] + (og - sp[1]) * m;
        ob = sp[2] + (ob - sp[2]) * m;
        oa = sp[3] + (oa - sp[3]) * m;
    }
    uint8_t* dp = dst + idx * 4;
    dp[0] = f255_to_u8(or_);
    dp[1] = f255_to_u8(og);
    dp[2] = f255_to_u8(ob);
    dp[3] = f255_to_u8(oa);
}

__global__ __launch_bounds__(256) void img_motion_blur_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    int32_t w, int32_t h, int32_t k_rad, float dx, float dy)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
    for (int32_t t = -k_rad; t <= k_rad; ++t) {
        float rr, gg, bb, aa;
        bilin_sample_clamp(src, w, h,
                           static_cast<float>(x) + static_cast<float>(t) * dx,
                           static_cast<float>(y) + static_cast<float>(t) * dy,
                           rr, gg, bb, aa);
        sr += rr;
        sg += gg;
        sb += bb;
        sa += aa;
    }
    float inv_n = 1.0f / static_cast<float>(2 * k_rad + 1);
    sr *= inv_n;
    sg *= inv_n;
    sb *= inv_n;
    sa *= inv_n;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const uint8_t* sp = src + idx * 4;
    if (mask != nullptr) {
        float m = mask[idx] * (1.0f / 255.0f);
        sr = sp[0] + (sr - sp[0]) * m;
        sg = sp[1] + (sg - sp[1]) * m;
        sb = sp[2] + (sb - sp[2]) * m;
        sa = sp[3] + (sa - sp[3]) * m;
    }
    uint8_t* dp = dst + idx * 4;
    dp[0] = f255_to_u8(sr); dp[1] = f255_to_u8(sg);
    dp[2] = f255_to_u8(sb); dp[3] = f255_to_u8(sa);
}

__global__ __launch_bounds__(256) void img_surface_blur_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    int32_t w, int32_t h, int32_t k_rad, float inv2s_s, float inv2s_r)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const uint8_t* cp = src + idx * 4;
    float cr = cp[0], cg = cp[1], cb = cp[2];
    float sr = 0.0f, sg = 0.0f, sb = 0.0f, sw = 0.0f;
    for (int32_t dy = -k_rad; dy <= k_rad; ++dy) {
        int32_t sy = clamp_i32(y + dy, 0, h - 1);
        for (int32_t dx = -k_rad; dx <= k_rad; ++dx) {
            int32_t sx = clamp_i32(x + dx, 0, w - 1);
            const uint8_t* sp = src + (static_cast<int64_t>(sy) * w + sx) * 4;
            float dr = static_cast<float>(sp[0]) - cr;
            float dg = static_cast<float>(sp[1]) - cg;
            float db = static_cast<float>(sp[2]) - cb;
            float d2_r = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
            float d2_s = static_cast<float>(dx * dx + dy * dy);
            float wt = expf(-d2_s * inv2s_s - d2_r * inv2s_r);
            sr += sp[0] * wt;
            sg += sp[1] * wt;
            sb += sp[2] * wt;
            sw += wt;
        }
    }
    float inv = 1.0f / fmaxf(sw, 1e-6f);
    sr *= inv;
    sg *= inv;
    sb *= inv;
    if (mask != nullptr) {
        float m = mask[idx] * (1.0f / 255.0f);
        sr = cr + (sr - cr) * m;
        sg = cg + (sg - cg) * m;
        sb = cb + (sb - cb) * m;
    }
    uint8_t* dp = dst + idx * 4;
    dp[0] = f255_to_u8(sr); dp[1] = f255_to_u8(sg);
    dp[2] = f255_to_u8(sb); dp[3] = cp[3];
}

// ============================================================================
// 3. FX kernels
// ============================================================================

struct FxParams {
    float p0, p1, p2, p3, p4, p5, p6;
};

__global__ __launch_bounds__(256) void img_fx_point_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ lut,
    int32_t w, int32_t h, int32_t mode, FxParams fp)
{
    __shared__ uint8_t sh_lut[768];
    if (mode == 3 && lut != nullptr) {
        const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
        for (int i = tid; i < 768; i += 256) {
            sh_lut[i] = lut[i];
        }
        __syncthreads();
    }

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const uint8_t* sp = src + idx * 4;
    float or_ = sp[0], og = sp[1], ob = sp[2], oa = sp[3];

    if (mode == 0) {
        float rgb_scale = (fp.p3 > 1.0f || fp.p4 > 1.0f || fp.p5 > 1.0f) ? 1.0f : 255.0f;
        float vr = clamp01(fp.p3 * (rgb_scale / 255.0f)) * 255.0f;
        float vg = clamp01(fp.p4 * (rgb_scale / 255.0f)) * 255.0f;
        float vb = clamp01(fp.p5 * (rgb_scale / 255.0f)) * 255.0f;
        float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
        float ny = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f;
        float dist = sqrtf(0.5f * (nx * nx + ny * ny));
        float mid = clamp01(fp.p1);
        float fth = fmaxf(fp.p2, 0.01f);
        float f = smoothstep_f(mid - fth * 0.5f, mid + fth * 0.5f, dist) * clamp01(fabsf(fp.p0));
        or_ = sp[0] + (vr - sp[0]) * f;
        og = sp[1] + (vg - sp[1]) * f;
        ob = sp[2] + (vb - sp[2]) * f;
    } else if (mode == 1) {
        float amp = clamp01(fabsf(fp.p0)) * 128.0f;
        uint32_t seed = static_cast<uint32_t>(static_cast<int32_t>(rintf(fp.p2)));
        int mono = fabsf(fp.p1) > 0.5f;
        float nr = grain_noise(x, y, 0, seed) * amp;
        float ng = mono ? nr : grain_noise(x, y, 1, seed) * amp;
        float nb = mono ? nr : grain_noise(x, y, 2, seed) * amp;
        or_ = sp[0] + nr;
        og = sp[1] + ng;
        ob = sp[2] + nb;
    } else if (mode == 2) {
        int32_t cell = clamp_i32(static_cast<int32_t>(rintf(fp.p0)), 1, 1024);
        int32_t cx = clamp_i32((x / cell) * cell + cell / 2, 0, w - 1);
        int32_t cy = clamp_i32((y / cell) * cell + cell / 2, 0, h - 1);
        const uint8_t* qp = src + (static_cast<int64_t>(cy) * w + cx) * 4;
        or_ = qp[0];
        og = qp[1];
        ob = qp[2];
        oa = qp[3];
    } else if (mode == 3) {
        uint8_t lu = f255_to_u8(0.2126f * sp[0] + 0.7152f * sp[1] + 0.0722f * sp[2]);
        or_ = sh_lut[0 * 256 + lu];
        og = sh_lut[1 * 256 + lu];
        ob = sh_lut[2 * 256 + lu];
    }

    if (mask != nullptr) {
        float m = mask[idx] * (1.0f / 255.0f);
        or_ = sp[0] + (or_ - sp[0]) * m;
        og = sp[1] + (og - sp[1]) * m;
        ob = sp[2] + (ob - sp[2]) * m;
        oa = sp[3] + (oa - sp[3]) * m;
    }
    uint8_t* dp = dst + idx * 4;
    dp[0] = f255_to_u8(or_); dp[1] = f255_to_u8(og);
    dp[2] = f255_to_u8(ob); dp[3] = f255_to_u8(oa);
}

__global__ __launch_bounds__(256) void img_fx_alpha_h_kernel(
    const uint8_t* __restrict__ src,
    float* __restrict__ tmp_a,
    int32_t w, int32_t h, int32_t mode, int32_t rad, float inv2s2,
    int32_t dx_sh, int32_t dy_sh)
{
    __shared__ float sh_w[129];
    const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    if (mode != 6 && tid == 0) {
        int klen = 2 * rad + 1;
        float sum = 0.0f;
        for (int i = 0; i < klen; ++i) {
            int d = i - rad;
            float wt = expf(-static_cast<float>(d * d) * inv2s2);
            sh_w[i] = wt;
            sum += wt;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < klen; ++i) {
            sh_w[i] *= inv;
        }
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    if (mode == 6) {
        for (int32_t d = -rad; d <= rad; ++d) {
            int32_t sx = clamp_i32(x + d, 0, w - 1);
            float a = src[(static_cast<int64_t>(y) * w + sx) * 4 + 3] * (1.0f / 255.0f);
            if (a > acc) acc = a;
        }
    } else {
        int32_t sy = y - dy_sh;
        for (int32_t d = -rad; d <= rad; ++d) {
            int32_t sx = x + d - dx_sh;
            float a = 0.0f;
            if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
                a = src[(static_cast<int64_t>(sy) * w + sx) * 4 + 3] * (1.0f / 255.0f);
            }
            acc += a * sh_w[d + rad];
        }
    }
    tmp_a[static_cast<int64_t>(y) * w + x] = acc;
}

__global__ __launch_bounds__(256) void img_fx_alpha_v_comp_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ tmp_a,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    int32_t w, int32_t h, int32_t mode, int32_t rad, float inv2s2,
    float cr, float cg, float cb, float op)
{
    __shared__ float sh_w[129];
    const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    if (mode != 6 && tid == 0) {
        int klen = 2 * rad + 1;
        float sum = 0.0f;
        for (int i = 0; i < klen; ++i) {
            int d = i - rad;
            float wt = expf(-static_cast<float>(d * d) * inv2s2);
            sh_w[i] = wt;
            sum += wt;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < klen; ++i) {
            sh_w[i] *= inv;
        }
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    if (mode == 6) {
        for (int32_t d = -rad; d <= rad; ++d) {
            int32_t sy = clamp_i32(y + d, 0, h - 1);
            float a = tmp_a[static_cast<int64_t>(sy) * w + x];
            if (a > acc) acc = a;
        }
    } else {
        for (int32_t d = -rad; d <= rad; ++d) {
            int32_t sy = clamp_i32(y + d, 0, h - 1);
            acc += tmp_a[static_cast<int64_t>(sy) * w + x] * sh_w[d + rad];
        }
    }
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const uint8_t* sp = src + idx * 4;
    float sa = sp[3] * (1.0f / 255.0f);
    float ea = clamp01(acc * op);
    float out_a = sa + ea * (1.0f - sa);
    float inv_a = (out_a > 1e-6f) ? (1.0f / out_a) : 0.0f;
    float or_ = (sp[0] * sa + cr * ea * (1.0f - sa)) * inv_a;
    float og = (sp[1] * sa + cg * ea * (1.0f - sa)) * inv_a;
    float ob = (sp[2] * sa + cb * ea * (1.0f - sa)) * inv_a;
    float oa = out_a * 255.0f;
    if (mask != nullptr) {
        float m = mask[idx] * (1.0f / 255.0f);
        or_ = sp[0] + (or_ - sp[0]) * m;
        og = sp[1] + (og - sp[1]) * m;
        ob = sp[2] + (ob - sp[2]) * m;
        oa = sp[3] + (oa - sp[3]) * m;
    }
    uint8_t* dp = dst + idx * 4;
    dp[0] = f255_to_u8(or_); dp[1] = f255_to_u8(og);
    dp[2] = f255_to_u8(ob); dp[3] = f255_to_u8(oa);
}

// ============================================================================
// 4. Warp kernels
// ============================================================================

struct Homog9 {
    float h0, h1, h2, h3, h4, h5, h6, h7, h8;
};

__global__ __launch_bounds__(256) void img_warp_persp_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int32_t w, int32_t h, Homog9 hm)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
    float denom = hm.h6 * x + hm.h7 * y + hm.h8;
    if (fabsf(denom) >= 1e-7f) {
        float sx = (hm.h0 * x + hm.h1 * y + hm.h2) / denom;
        float sy = (hm.h3 * x + hm.h4 * y + hm.h5) / denom;
        bilin_sample_zero(src, w, h, sx, sy, r, g, b, a);
    }
    uint8_t* dp = dst + (static_cast<int64_t>(y) * w + x) * 4;
    dp[0] = f255_to_u8(r); dp[1] = f255_to_u8(g);
    dp[2] = f255_to_u8(b); dp[3] = f255_to_u8(a);
}

__global__ __launch_bounds__(256) void img_warp_liquify_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const float* __restrict__ strokes,
    int32_t num_strokes, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    float sx = static_cast<float>(x), sy = static_cast<float>(y);
    for (int32_t i = num_strokes - 1; i >= 0; --i) {
        const float* s = strokes + static_cast<int64_t>(i) * 7;
        int32_t kind = static_cast<int32_t>(rintf(s[0]));
        float cx = s[1], cy = s[2], dx = s[3], dy = s[4];
        float rad = fmaxf(s[5], 1.0f);
        float str = fminf(fmaxf(s[6], -2.0f), 2.0f);
        float rx = sx - cx, ry = sy - cy;
        float d2 = rx * rx + ry * ry;
        if (d2 < rad * rad) {
            float t = 1.0f - sqrtf(d2) / rad;
            float fall = t * t * str;
            if (kind == 0) {
                sx -= dx * fall; sy -= dy * fall;
            } else if (kind == 1) {
                sx -= rx * fall * 0.5f; sy -= ry * fall * 0.5f;
            } else if (kind == 2) {
                sx += rx * fall * 0.5f; sy += ry * fall * 0.5f;
            } else if (kind == 3) {
                float ang = fall * (kPi * 0.5f);
                float cs = 1.0f, sn = 0.0f;
                __sincosf(ang, &sn, &cs);
                sx = cx + rx * cs - ry * sn;
                sy = cy + rx * sn + ry * cs;
            }
        }
    }
    float r, g, b, a;
    bilin_sample_clamp(src, w, h, sx, sy, r, g, b, a);
    uint8_t* dp = dst + (static_cast<int64_t>(y) * w + x) * 4;
    dp[0] = f255_to_u8(r); dp[1] = f255_to_u8(g);
    dp[2] = f255_to_u8(b); dp[3] = f255_to_u8(a);
}

// ============================================================================
// 5. Select / Morph kernels
// ============================================================================

__global__ __launch_bounds__(256) void img_morph_point_kernel(
    const uint8_t* __restrict__ rgba,
    const uint8_t* __restrict__ mask_a,
    const uint8_t* __restrict__ mask_b,
    uint8_t* __restrict__ dst,
    int64_t npix, int32_t mode,
    float tr, float tg, float tb, float tol, float fuzz)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= npix) return;
    if (mode == 0) {
        const uint8_t* sp = rgba + i * 4;
        float dr = sp[0] - tr, dg = sp[1] - tg, db = sp[2] - tb;
        float dist = sqrtf(dr * dr + dg * dg + db * db) * (1.0f / 1.7320508f);
        if (dist <= tol) dst[i] = 255u;
        else if (fuzz > 1e-5f && dist < tol + fuzz) dst[i] = f01_to_u8(1.0f - (dist - tol) / fuzz);
        else dst[i] = 0u;
    } else if (mode == 1) {
        dst[i] = static_cast<uint8_t>(255u - mask_a[i]);
    } else if (mode == 6) {
        uint8_t a = mask_a[i], b = mask_b[i];
        dst[i] = (a > b) ? a : b;
    } else if (mode == 7) {
        uint8_t a = mask_a[i], b = mask_b[i];
        dst[i] = (a > b) ? static_cast<uint8_t>(a - b) : 0u;
    } else {
        uint8_t a = mask_a[i], b = mask_b[i];
        dst[i] = (a < b) ? a : b;
    }
}

__global__ __launch_bounds__(256) void img_morph_minmax_h_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int32_t w, int32_t h, int32_t rad, int32_t is_max)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const uint8_t* row = src + static_cast<int64_t>(y) * w;
    uint8_t acc = is_max ? 0u : 255u;
    for (int32_t d = -rad; d <= rad; ++d) {
        uint8_t v = row[clamp_i32(x + d, 0, w - 1)];
        if (is_max) { if (v > acc) acc = v; } else { if (v < acc) acc = v; }
    }
    dst[static_cast<int64_t>(y) * w + x] = acc;
}

__global__ __launch_bounds__(256) void img_morph_minmax_v_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int32_t w, int32_t h, int32_t rad, int32_t is_max)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    uint8_t acc = is_max ? 0u : 255u;
    for (int32_t d = -rad; d <= rad; ++d) {
        int32_t sy = clamp_i32(y + d, 0, h - 1);
        uint8_t v = src[static_cast<int64_t>(sy) * w + x];
        if (is_max) { if (v > acc) acc = v; } else { if (v < acc) acc = v; }
    }
    dst[static_cast<int64_t>(y) * w + x] = acc;
}

__global__ __launch_bounds__(256) void img_morph_feather_h_kernel(
    const uint8_t* __restrict__ src, float* __restrict__ tmp,
    int32_t w, int32_t h, int32_t rad, float inv2s2)
{
    __shared__ float sh_w[129];
    const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    if (tid == 0) {
        int klen = 2 * rad + 1;
        float sum = 0.0f;
        for (int i = 0; i < klen; ++i) {
            int d = i - rad;
            float wt = expf(-static_cast<float>(d * d) * inv2s2);
            sh_w[i] = wt;
            sum += wt;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < klen; ++i) {
            sh_w[i] *= inv;
        }
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const uint8_t* row = src + static_cast<int64_t>(y) * w;
    float acc = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        acc += row[clamp_i32(x + d, 0, w - 1)] * sh_w[d + rad];
    }
    tmp[static_cast<int64_t>(y) * w + x] = acc;
}

__global__ __launch_bounds__(256) void img_morph_feather_v_kernel(
    const float* __restrict__ tmp, uint8_t* __restrict__ dst,
    int32_t w, int32_t h, int32_t rad, float inv2s2)
{
    __shared__ float sh_w[129];
    const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    if (tid == 0) {
        int klen = 2 * rad + 1;
        float sum = 0.0f;
        for (int i = 0; i < klen; ++i) {
            int d = i - rad;
            float wt = expf(-static_cast<float>(d * d) * inv2s2);
            sh_w[i] = wt;
            sum += wt;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < klen; ++i) {
            sh_w[i] *= inv;
        }
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        int32_t sy = clamp_i32(y + d, 0, h - 1);
        acc += tmp[static_cast<int64_t>(sy) * w + x] * sh_w[d + rad];
    }
    dst[static_cast<int64_t>(y) * w + x] = f255_to_u8(acc);
}

// ============================================================================
// 6. Retouch kernel
// ============================================================================

struct RetouchParams {
    float r1, g1, b1, op, rad, inner, inv_soft;
    float src_x, src_y;
    int32_t extra;
    float r2, g2, b2;
    float gx0, gy0, gdx, gdy, glen2, glen, gang0;
};

__device__ __forceinline__ float dist_to_polyline_dev(
    float px, float py, const float* __restrict__ pts, int32_t n)
{
    if (n <= 0 || !pts) return 1e30f;
    float dx0 = px - pts[0], dy0 = py - pts[1];
    float best = dx0 * dx0 + dy0 * dy0;
    for (int32_t i = 0; i + 1 < n; ++i) {
        float ax = pts[i * 2], ay = pts[i * 2 + 1];
        float bx = pts[(i + 1) * 2], by = pts[(i + 1) * 2 + 1];
        float vx = bx - ax, vy = by - ay;
        float len2 = vx * vx + vy * vy;
        float t = (len2 > 1e-8f) ? clamp01(((px - ax) * vx + (py - ay) * vy) / len2) : 0.0f;
        float qx = ax + t * vx - px;
        float qy = ay + t * vy - py;
        float d2 = qx * qx + qy * qy;
        if (d2 < best) best = d2;
    }
    return sqrtf(best);
}

__device__ __forceinline__ void local_avg_5x5_dev(
    const uint8_t* __restrict__ src, int32_t w, int32_t h, int32_t cx, int32_t cy,
    float& ar, float& ag, float& ab)
{
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    for (int32_t dy = -2; dy <= 2; ++dy) {
        int32_t sy = clamp_i32(cy + dy, 0, h - 1);
        for (int32_t dx = -2; dx <= 2; ++dx) {
            int32_t sx = clamp_i32(cx + dx, 0, w - 1);
            const uint8_t* p = src + (static_cast<int64_t>(sy) * w + sx) * 4;
            sr += p[0];
            sg += p[1];
            sb += p[2];
        }
    }
    ar = sr * (1.0f / 25.0f);
    ag = sg * (1.0f / 25.0f);
    ab = sb * (1.0f / 25.0f);
}

__global__ __launch_bounds__(256) void img_retouch_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    const float* __restrict__ pts,
    int32_t num_pts, int32_t w, int32_t h, int32_t mode, RetouchParams rp)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const uint8_t* sp = src + idx * 4;
    float m = mask ? (mask[idx] * (1.0f / 255.0f)) : 1.0f;
    float or_ = sp[0], og = sp[1], ob = sp[2], oa = sp[3];

    if (mode == 7) {
        float eff = rp.op * m;
        or_ = sp[0] + (rp.r1 - sp[0]) * eff;
        og = sp[1] + (rp.g1 - sp[1]) * eff;
        ob = sp[2] + (rp.b1 - sp[2]) * eff;
        oa = fmaxf(static_cast<float>(sp[3]), eff * 255.0f);
    } else if (mode == 6) {
        float t = 0.0f;
        if (rp.extra == 0) {
            t = clamp01(((static_cast<float>(x) - rp.gx0) * rp.gdx +
                         (static_cast<float>(y) - rp.gy0) * rp.gdy) / rp.glen2);
        } else if (rp.extra == 1) {
            t = clamp01(hypotf(static_cast<float>(x) - rp.gx0,
                               static_cast<float>(y) - rp.gy0) / rp.glen);
        } else {
            float a = atan2f(static_cast<float>(y) - rp.gy0,
                             static_cast<float>(x) - rp.gx0) - rp.gang0;
            float two_pi = 2.0f * kPi;
            a = a - floorf(a / two_pi) * two_pi;
            t = clamp01(a / two_pi);
        }
        float gr = rp.r1 + (rp.r2 - rp.r1) * t;
        float gg = rp.g1 + (rp.g2 - rp.g1) * t;
        float gb = rp.b1 + (rp.b2 - rp.b1) * t;
        float eff = rp.op * m;
        or_ = sp[0] + (gr - sp[0]) * eff;
        og = sp[1] + (gg - sp[1]) * eff;
        ob = sp[2] + (gb - sp[2]) * eff;
        oa = fmaxf(static_cast<float>(sp[3]), eff * 255.0f);
    } else {
        float d = dist_to_polyline_dev(static_cast<float>(x), static_cast<float>(y), pts, num_pts);
        float dab = 0.0f;
        if (d <= rp.inner) dab = 1.0f;
        else if (d < rp.rad) {
            float t = (d - rp.inner) * rp.inv_soft;
            dab = 1.0f - t * t * (3.0f - 2.0f * t);
        }
        float eff = dab * rp.op * m;
        if (eff > 1e-6f) {
            if (mode == 0) {
                or_ = sp[0] + (rp.r1 - sp[0]) * eff;
                og = sp[1] + (rp.g1 - sp[1]) * eff;
                ob = sp[2] + (rp.b1 - sp[2]) * eff;
                oa = fmaxf(static_cast<float>(sp[3]), eff * 255.0f);
            } else if (mode == 1) {
                oa = sp[3] * (1.0f - eff);
            } else if (mode == 2) {
                float ox = rp.src_x - pts[0];
                float oy = rp.src_y - pts[1];
                int32_t sx = clamp_i32(static_cast<int32_t>(rintf(static_cast<float>(x) + ox)), 0, w - 1);
                int32_t sy = clamp_i32(static_cast<int32_t>(rintf(static_cast<float>(y) + oy)), 0, h - 1);
                const uint8_t* qp = src + (static_cast<int64_t>(sy) * w + sx) * 4;
                or_ = sp[0] + (qp[0] - sp[0]) * eff;
                og = sp[1] + (qp[1] - sp[1]) * eff;
                ob = sp[2] + (qp[2] - sp[2]) * eff;
                oa = sp[3] + (qp[3] - sp[3]) * eff;
            } else if (mode == 3) {
                float ox = rp.src_x - pts[0];
                float oy = rp.src_y - pts[1];
                int32_t sx = clamp_i32(static_cast<int32_t>(rintf(static_cast<float>(x) + ox)), 0, w - 1);
                int32_t sy = clamp_i32(static_cast<int32_t>(rintf(static_cast<float>(y) + oy)), 0, h - 1);
                const uint8_t* qp = src + (static_cast<int64_t>(sy) * w + sx) * 4;
                float sar, sag, sab, dar, dag, dab_avg;
                local_avg_5x5_dev(src, w, h, sx, sy, sar, sag, sab);
                local_avg_5x5_dev(src, w, h, x, y, dar, dag, dab_avg);
                float hr = static_cast<float>(qp[0]) - sar + dar;
                float hg = static_cast<float>(qp[1]) - sag + dag;
                float hb = static_cast<float>(qp[2]) - sab + dab_avg;
                or_ = sp[0] + (hr - sp[0]) * eff;
                og = sp[1] + (hg - sp[1]) * eff;
                ob = sp[2] + (hb - sp[2]) * eff;
            } else {
                float luma = (0.2126f * sp[0] + 0.7152f * sp[1] + 0.0722f * sp[2]) * (1.0f / 255.0f);
                float wt = (rp.extra == 0) ? ((1.0f - luma) * (1.0f - luma))
                         : ((rp.extra == 2) ? (luma * luma) : (1.0f - fabsf(2.0f * luma - 1.0f)));
                float factor = (mode == 4) ? (1.0f + eff * wt) : (1.0f - eff * 0.5f * wt);
                or_ = sp[0] * factor;
                og = sp[1] * factor;
                ob = sp[2] * factor;
            }
        }
    }
    uint8_t* dp = dst + idx * 4;
    dp[0] = f255_to_u8(or_); dp[1] = f255_to_u8(og);
    dp[2] = f255_to_u8(ob); dp[3] = f255_to_u8(oa);
}

}  // namespace

extern "C" {

int32_t es_diff_img_tone_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, const float* params_24, const uint8_t* lut_rgb_768,
    es_stream_t stream)
{
    if (!src || !dst || !params_24 || !check_dims(w, h)) return ES_ERR_INVALID_ARG;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    float p[24];
    if (!load_host_floats(params_24, p, 24, s)) return ES_ERR_INVALID_ARG;

    ToneParams tp;
    tp.in_black = p[0];
    tp.inv_in = 1.0f / fmaxf(p[1] - p[0], 1e-5f);
    tp.inv_gamma = 1.0f / fmaxf(p[2], 0.01f);
    tp.out_black = p[3];
    tp.out_span = p[4] - p[3];
    tp.temp = p[5];
    tp.tint = p[6];
    tp.vibrance = p[7];
    tp.saturation = p[8];
    tp.hue_deg = p[9];
    tp.lightness = p[10];
    tp.shadows = p[11];
    tp.highlights = p[12];
    tp.sh_cr = p[13];
    tp.sh_mg = p[14];
    tp.sh_yb = p[15];
    tp.mid_cr = p[16];
    tp.mid_mg = p[17];
    tp.mid_yb = p[18];
    tp.hi_cr = p[19];
    tp.hi_mg = p[20];
    tp.hi_yb = p[21];
    tp.flags = static_cast<uint32_t>(static_cast<int32_t>(rintf(p[22])));
    tp.levels = clamp_i32(static_cast<int32_t>(rintf(p[23])), 2, 64);
    tp.thresh_v = clamp01(p[23]);
    tp.do_gamma = fabsf(p[2] - 1.0f) > 1e-5f ? 1 : 0;
    tp.do_wb = (fabsf(p[5]) > 1e-6f || fabsf(p[6]) > 1e-6f) ? 1 : 0;
    tp.do_shhi = (fabsf(p[11]) > 1e-6f || fabsf(p[12]) > 1e-6f) ? 1 : 0;
    tp.do_cb = (fabsf(p[13]) > 1e-6f || fabsf(p[14]) > 1e-6f || fabsf(p[15]) > 1e-6f ||
                fabsf(p[16]) > 1e-6f || fabsf(p[17]) > 1e-6f || fabsf(p[18]) > 1e-6f ||
                fabsf(p[19]) > 1e-6f || fabsf(p[20]) > 1e-6f || fabsf(p[21]) > 1e-6f) ? 1 : 0;
    tp.do_vib = fabsf(p[7]) > 1e-6f ? 1 : 0;
    tp.do_hsl = ((tp.flags & 2u) != 0u || fabsf(p[8]) > 1e-6f ||
                 fabsf(p[9]) > 1e-6f || fabsf(p[10]) > 1e-6f) ? 1 : 0;

    const void* d_lut = nullptr;
    void* lut_tmp = nullptr;
    if ((tp.flags & 1u) != 0u && lut_rgb_768 != nullptr) {
        if (!ensure_device_bytes(lut_rgb_768, 768, s, &d_lut, &lut_tmp)) return ES_ERR_CUDA;
    }

    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    img_tone_kernel<<<grid, block, 0, s>>>(src, dst, mask, static_cast<const uint8_t*>(d_lut), w, h, tp);
    cudaError_t err = cudaGetLastError();
    if (lut_tmp) (void)cudaFreeAsync(lut_tmp, s);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int32_t es_diff_img_blur_sharpen_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode,
    float radius, float amount, float threshold, float angle_deg,
    es_stream_t stream)
{
    if (!src || !dst || !check_dims(w, h) || mode < 0 || mode > 3) return ES_ERR_INVALID_ARG;
    if (!isfinite(radius) || !isfinite(amount) || !isfinite(threshold) || !isfinite(angle_deg)) return ES_ERR_INVALID_ARG;
    if (radius < 0.0f) return ES_ERR_INVALID_ARG;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    size_t rgba_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    if (radius < 0.05f) {
        if (src != dst) {
            if (cudaMemcpyAsync(dst, src, rgba_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    uint8_t* src_tmp = nullptr;
    const uint8_t* s_use = src;
    if (src == dst) {
        if (cudaMallocAsync(&src_tmp, rgba_bytes, s) != cudaSuccess) return ES_ERR_CUDA;
        if (cudaMemcpyAsync(src_tmp, src, rgba_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            (void)cudaFreeAsync(src_tmp, s);
            return ES_ERR_CUDA;
        }
        s_use = src_tmp;
    }

    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    cudaError_t err = cudaSuccess;

    if (mode == 0 || mode == 3) {
        float sigma = fminf(fmaxf(radius, 0.25f), 64.0f);
        int32_t rad = clamp_i32(static_cast<int32_t>(ceilf(sigma * 2.5f)), 1, 64);
        float inv2s2 = 0.5f / (sigma * sigma);
        float* d_tmp = nullptr;
        if (cudaMallocAsync(&d_tmp, static_cast<size_t>(w) * static_cast<size_t>(h) * 4u * sizeof(float), s) != cudaSuccess) {
            if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
            return ES_ERR_CUDA;
        }
        img_gauss_rgba_h_kernel<<<grid, block, 0, s>>>(s_use, d_tmp, w, h, rad, inv2s2);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            float thresh_u8 = (threshold <= 1.0f && threshold >= 0.0f) ? (threshold * 255.0f) : fmaxf(threshold, 0.0f);
            img_gauss_rgba_v_kernel<<<grid, block, 0, s>>>(
                s_use, d_tmp, dst, mask, w, h, rad, inv2s2, (mode == 3) ? 1 : 0, amount, thresh_u8);
            err = cudaGetLastError();
        }
        (void)cudaFreeAsync(d_tmp, s);
    } else if (mode == 1) {
        int32_t k_rad = clamp_i32(static_cast<int32_t>(ceilf(radius)), 1, 64);
        float ang = angle_deg * (kPi / 180.0f);
        img_motion_blur_kernel<<<grid, block, 0, s>>>(s_use, dst, mask, w, h, k_rad, cosf(ang), sinf(ang));
        err = cudaGetLastError();
    } else {
        int32_t k_rad = clamp_i32(static_cast<int32_t>(ceilf(radius)), 1, 16);
        float sigma_s = fmaxf(radius, 0.5f);
        float sigma_r = (threshold <= 0.0f) ? 25.0f : ((threshold <= 1.0f) ? (threshold * 255.0f) : threshold);
        img_surface_blur_kernel<<<grid, block, 0, s>>>(
            s_use, dst, mask, w, h, k_rad, 0.5f / (sigma_s * sigma_s), 0.5f / (sigma_r * sigma_r));
        err = cudaGetLastError();
    }

    if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int32_t es_diff_img_fx_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode,
    const float* params_12, const uint8_t* lut_rgb_768,
    es_stream_t stream)
{
    if (!src || !dst || !check_dims(w, h) || mode < 0 || mode > 6) return ES_ERR_INVALID_ARG;
    if (mode != 3 && !params_12) return ES_ERR_INVALID_ARG;
    if (mode == 3 && !lut_rgb_768) return ES_ERR_INVALID_ARG;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    float p[12] = {0};
    if (params_12 && !load_host_floats(params_12, p, 12, s)) return ES_ERR_INVALID_ARG;

    size_t rgba_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    uint8_t* src_tmp = nullptr;
    const uint8_t* s_use = src;
    if (src == dst && (mode == 2 || mode >= 4)) {
        if (cudaMallocAsync(&src_tmp, rgba_bytes, s) != cudaSuccess) return ES_ERR_CUDA;
        if (cudaMemcpyAsync(src_tmp, src, rgba_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            (void)cudaFreeAsync(src_tmp, s);
            return ES_ERR_CUDA;
        }
        s_use = src_tmp;
    }

    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    cudaError_t err = cudaSuccess;

    if (mode <= 3) {
        const void* d_lut = nullptr;
        void* lut_tmp = nullptr;
        if (mode == 3) {
            if (!ensure_device_bytes(lut_rgb_768, 768, s, &d_lut, &lut_tmp)) {
                if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
                return ES_ERR_CUDA;
            }
        }
        FxParams fp{p[0], p[1], p[2], p[3], p[4], p[5], p[6]};
        img_fx_point_kernel<<<grid, block, 0, s>>>(
            s_use, dst, mask, static_cast<const uint8_t*>(d_lut), w, h, mode, fp);
        err = cudaGetLastError();
        if (lut_tmp) (void)cudaFreeAsync(lut_tmp, s);
    } else {
        int32_t rad = 0;
        float inv2s2 = 0.0f;
        int32_t dx_sh = (mode == 4) ? static_cast<int32_t>(rintf(p[0])) : 0;
        int32_t dy_sh = (mode == 4) ? static_cast<int32_t>(rintf(p[1])) : 0;
        if (mode == 6) {
            rad = clamp_i32(static_cast<int32_t>(ceilf(fmaxf(p[0], 0.0f))), 0, 32);
        } else {
            float r_in = (mode == 4) ? p[2] : p[0];
            float sigma = fminf(fmaxf(r_in, 0.25f), 64.0f);
            rad = (r_in < 0.05f) ? 0 : clamp_i32(static_cast<int32_t>(ceilf(sigma * 2.5f)), 1, 64);
            inv2s2 = 0.5f / (sigma * sigma);
        }
        float* d_tmp_a = nullptr;
        if (cudaMallocAsync(&d_tmp_a, static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(float), s) != cudaSuccess) {
            if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
            return ES_ERR_CUDA;
        }
        img_fx_alpha_h_kernel<<<grid, block, 0, s>>>(s_use, d_tmp_a, w, h, mode, rad, inv2s2, dx_sh, dy_sh);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            int rgb_off = (mode == 4) ? 3 : 1;
            int op_off = (mode == 4) ? 6 : 4;
            float r0 = p[rgb_off], g0 = p[rgb_off + 1], b0 = p[rgb_off + 2];
            float sc = (r0 > 1.0f || g0 > 1.0f || b0 > 1.0f) ? 1.0f : 255.0f;
            float cr = clamp01(r0 * (sc / 255.0f)) * 255.0f;
            float cg = clamp01(g0 * (sc / 255.0f)) * 255.0f;
            float cb = clamp01(b0 * (sc / 255.0f)) * 255.0f;
            float op = clamp01(p[op_off]);
            img_fx_alpha_v_comp_kernel<<<grid, block, 0, s>>>(
                s_use, d_tmp_a, dst, mask, w, h, mode, rad, inv2s2, cr, cg, cb, op);
            err = cudaGetLastError();
        }
        (void)cudaFreeAsync(d_tmp_a, s);
    }

    if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int32_t es_diff_img_warp_rgba_u8(
    const uint8_t* src, uint8_t* dst, int32_t w, int32_t h,
    int32_t mode, const float* inv_h_9, const float* strokes_7n, int32_t num_strokes,
    es_stream_t stream)
{
    if (!src || !dst || !check_dims(w, h) || (mode != 0 && mode != 1)) return ES_ERR_INVALID_ARG;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    float h9[9] = {0};
    if (mode == 0 && (!inv_h_9 || !load_host_floats(inv_h_9, h9, 9, s))) return ES_ERR_INVALID_ARG;
    if (mode == 1 && (num_strokes < 0 || (num_strokes > 0 && !strokes_7n))) return ES_ERR_INVALID_ARG;

    size_t rgba_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    uint8_t* src_tmp = nullptr;
    const uint8_t* s_use = src;
    if (src == dst) {
        if (cudaMallocAsync(&src_tmp, rgba_bytes, s) != cudaSuccess) return ES_ERR_CUDA;
        if (cudaMemcpyAsync(src_tmp, src, rgba_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            (void)cudaFreeAsync(src_tmp, s);
            return ES_ERR_CUDA;
        }
        s_use = src_tmp;
    }

    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    cudaError_t err = cudaSuccess;

    if (mode == 0) {
        Homog9 hm{h9[0], h9[1], h9[2], h9[3], h9[4], h9[5], h9[6], h9[7], h9[8]};
        img_warp_persp_kernel<<<grid, block, 0, s>>>(s_use, dst, w, h, hm);
        err = cudaGetLastError();
    } else {
        const void* d_str = nullptr;
        void* str_tmp = nullptr;
        if (num_strokes > 0) {
            if (!ensure_device_bytes(strokes_7n, static_cast<size_t>(num_strokes) * 7u * sizeof(float), s, &d_str, &str_tmp)) {
                if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
                return ES_ERR_CUDA;
            }
        }
        img_warp_liquify_kernel<<<grid, block, 0, s>>>(
            s_use, dst, static_cast<const float*>(d_str), num_strokes, w, h);
        err = cudaGetLastError();
        if (str_tmp) (void)cudaFreeAsync(str_tmp, s);
    }

    if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int32_t es_diff_img_select_morph_u8(
    const uint8_t* rgba, const uint8_t* mask_a, const uint8_t* mask_b,
    uint8_t* dst_mask, int32_t w, int32_t h, int32_t mode, const float* params_8,
    es_stream_t stream)
{
    if (!dst_mask || !check_dims(w, h) || mode < 0 || mode > 8) return ES_ERR_INVALID_ARG;
    if (mode == 0 && (!rgba || !params_8)) return ES_ERR_INVALID_ARG;
    if (mode >= 1 && !mask_a) return ES_ERR_INVALID_ARG;
    if ((mode == 2 || mode == 3 || mode == 4 || mode == 5) && !params_8) return ES_ERR_INVALID_ARG;
    if (mode >= 6 && !mask_b) return ES_ERR_INVALID_ARG;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    float p[8] = {0};
    if (params_8 && !load_host_floats(params_8, p, 8, s)) return ES_ERR_INVALID_ARG;

    int64_t npix = static_cast<int64_t>(w) * static_cast<int64_t>(h);
    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    cudaError_t err = cudaSuccess;

    if (mode == 0 || mode == 1 || mode >= 6) {
        int64_t nblk = (npix + 255) / 256;
        img_morph_point_kernel<<<static_cast<uint32_t>(nblk), 256, 0, s>>>(
            rgba, mask_a, mask_b, dst_mask, npix, mode,
            p[0], p[1], p[2], fmaxf(p[3], 0.0f), fmaxf(p[4], 0.0f));
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    if (mode == 2 || mode == 3) {
        int32_t rad = clamp_i32(static_cast<int32_t>(ceilf(fmaxf(p[0], 0.0f))), 0, 64);
        if (rad == 0) {
            if (mask_a != dst_mask) {
                if (cudaMemcpyAsync(dst_mask, mask_a, static_cast<size_t>(npix), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return ES_ERR_CUDA;
            }
            return ES_OK;
        }
        uint8_t* d_tmp = nullptr;
        if (cudaMallocAsync(&d_tmp, static_cast<size_t>(npix), s) != cudaSuccess) return ES_ERR_CUDA;
        int32_t is_max = (mode == 2) ? 1 : 0;
        img_morph_minmax_h_kernel<<<grid, block, 0, s>>>(mask_a, d_tmp, w, h, rad, is_max);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            img_morph_minmax_v_kernel<<<grid, block, 0, s>>>(d_tmp, dst_mask, w, h, rad, is_max);
            err = cudaGetLastError();
        }
        (void)cudaFreeAsync(d_tmp, s);
        return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    if (mode == 4) {
        float r_in = fmaxf(p[0], 0.0f);
        if (r_in < 0.05f) {
            if (mask_a != dst_mask) {
                if (cudaMemcpyAsync(dst_mask, mask_a, static_cast<size_t>(npix), cudaMemcpyDeviceToDevice, s) != cudaSuccess) return ES_ERR_CUDA;
            }
            return ES_OK;
        }
        float sigma = fminf(fmaxf(r_in, 0.25f), 64.0f);
        int32_t rad = clamp_i32(static_cast<int32_t>(ceilf(sigma * 2.5f)), 1, 64);
        float inv2s2 = 0.5f / (sigma * sigma);
        float* d_tmp = nullptr;
        if (cudaMallocAsync(&d_tmp, static_cast<size_t>(npix) * sizeof(float), s) != cudaSuccess) return ES_ERR_CUDA;
        img_morph_feather_h_kernel<<<grid, block, 0, s>>>(mask_a, d_tmp, w, h, rad, inv2s2);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            img_morph_feather_v_kernel<<<grid, block, 0, s>>>(d_tmp, dst_mask, w, h, rad, inv2s2);
            err = cudaGetLastError();
        }
        (void)cudaFreeAsync(d_tmp, s);
        return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    // mode == 5: border = dilate(r) - erode(r)
    int32_t rad = clamp_i32(static_cast<int32_t>(ceilf(fmaxf(p[0], 0.0f))), 1, 64);
    uint8_t* d_buf = nullptr;
    if (cudaMallocAsync(&d_buf, static_cast<size_t>(npix) * 3u, s) != cudaSuccess) return ES_ERR_CUDA;
    uint8_t* d_tmp = d_buf;
    uint8_t* d_dil = d_buf + npix;
    uint8_t* d_ero = d_buf + 2 * npix;
    img_morph_minmax_h_kernel<<<grid, block, 0, s>>>(mask_a, d_tmp, w, h, rad, 1);
    err = cudaGetLastError();
    if (err == cudaSuccess) {
        img_morph_minmax_v_kernel<<<grid, block, 0, s>>>(d_tmp, d_dil, w, h, rad, 1);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        img_morph_minmax_h_kernel<<<grid, block, 0, s>>>(mask_a, d_tmp, w, h, rad, 0);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        img_morph_minmax_v_kernel<<<grid, block, 0, s>>>(d_tmp, d_ero, w, h, rad, 0);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        int64_t nblk = (npix + 255) / 256;
        img_morph_point_kernel<<<static_cast<uint32_t>(nblk), 256, 0, s>>>(
            nullptr, d_dil, d_ero, dst_mask, npix, 7, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        err = cudaGetLastError();
    }
    (void)cudaFreeAsync(d_buf, s);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int32_t es_diff_img_retouch_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode,
    const float* params_12, const float* pts_2n, int32_t num_pts,
    es_stream_t stream)
{
    if (!src || !dst || !params_12 || !check_dims(w, h) || mode < 0 || mode > 7) return ES_ERR_INVALID_ARG;
    if (num_pts < 0 || (num_pts > 0 && !pts_2n)) return ES_ERR_INVALID_ARG;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    float p[12];
    if (!load_host_floats(params_12, p, 12, s)) return ES_ERR_INVALID_ARG;

    size_t rgba_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    if (mode <= 5 && num_pts == 0) {
        if (src != dst) {
            if (cudaMemcpyAsync(dst, src, rgba_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    float gx0 = p[6], gy0 = p[7], gx1 = static_cast<float>(w - 1), gy1 = static_cast<float>(h - 1);
    if (mode == 6 && num_pts >= 2) {
        float gpts[4];
        if (!load_host_floats(pts_2n, gpts, 4, s)) return ES_ERR_INVALID_ARG;
        gx0 = gpts[0];
        gy0 = gpts[1];
        gx1 = gpts[2];
        gy1 = gpts[3];
    }

    uint8_t* src_tmp = nullptr;
    const uint8_t* s_use = src;
    if (src == dst && (mode == 2 || mode == 3)) {
        if (cudaMallocAsync(&src_tmp, rgba_bytes, s) != cudaSuccess) return ES_ERR_CUDA;
        if (cudaMemcpyAsync(src_tmp, src, rgba_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            (void)cudaFreeAsync(src_tmp, s);
            return ES_ERR_CUDA;
        }
        s_use = src_tmp;
    }

    const void* d_pts = nullptr;
    void* pts_tmp = nullptr;
    if (mode <= 5 && num_pts > 0) {
        if (!ensure_device_bytes(pts_2n, static_cast<size_t>(num_pts) * 2u * sizeof(float), s, &d_pts, &pts_tmp)) {
            if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
            return ES_ERR_CUDA;
        }
    }

    RetouchParams rp;
    rp.r1 = p[0];
    rp.g1 = p[1];
    rp.b1 = p[2];
    rp.op = clamp01(p[3]);
    rp.rad = fmaxf(p[4] * 0.5f, 0.5f);
    float hard = clamp01(p[5]);
    rp.inner = rp.rad * hard;
    rp.inv_soft = 1.0f / fmaxf(rp.rad - rp.inner, 1e-5f);
    rp.src_x = p[6]; rp.src_y = p[7];
    rp.extra = static_cast<int32_t>(rintf(p[8]));
    rp.r2 = p[9];
    rp.g2 = p[10];
    rp.b2 = p[11];
    rp.gx0 = gx0; rp.gy0 = gy0;
    rp.gdx = gx1 - gx0; rp.gdy = gy1 - gy0;
    rp.glen2 = fmaxf(rp.gdx * rp.gdx + rp.gdy * rp.gdy, 1e-6f);
    rp.glen = sqrtf(rp.glen2);
    rp.gang0 = atan2f(rp.gdy, rp.gdx);

    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    img_retouch_kernel<<<grid, block, 0, s>>>(
        s_use, dst, mask, static_cast<const float*>(d_pts), num_pts, w, h, mode, rp);
    cudaError_t err = cudaGetLastError();

    if (pts_tmp) (void)cudaFreeAsync(pts_tmp, s);
    if (src_tmp) (void)cudaFreeAsync(src_tmp, s);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
