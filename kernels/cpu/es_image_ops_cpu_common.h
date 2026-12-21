#ifndef ES_IMAGE_OPS_CPU_COMMON_H
#define ES_IMAGE_OPS_CPU_COMMON_H

#include <math.h>
#include <stdint.h>

#define ES_IMG_PI 3.14159265358979323846f

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float clamp01(float v) {
    return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

static inline uint8_t f01_to_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    return (uint8_t)rintf(v * 255.0f);
}

static inline uint8_t f255_to_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)rintf(v);
}

static inline int check_dims(int32_t w, int32_t h) {
    if (w <= 0 || h <= 0) return 0;
    int64_t npix = (int64_t)w * (int64_t)h;
    if (npix <= 0 || npix > (int64_t)0x1fffffff) return 0;
    return 1;
}

static inline int check_finite_arr(const float* p, int n) {
    for (int i = 0; i < n; ++i) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

static inline float wrap01(float h) {
    h = h - floorf(h);
    return (h < 0.0f) ? (h + 1.0f) : h;
}

static inline void rgb_to_hsl(float r, float g, float b, float* oh, float* os, float* ol) {
    float mx = fmaxf(r, fmaxf(g, b));
    float mn = fminf(r, fminf(g, b));
    float l = 0.5f * (mx + mn);
    float d = mx - mn;
    float h = 0.0f;
    float s = 0.0f;
    if (d > 1e-6f) {
        s = (l > 0.5f) ? (d / fmaxf(2.0f - mx - mn, 1e-6f)) : (d / fmaxf(mx + mn, 1e-6f));
        if (mx == r) {
            h = (g - b) / d + (g < b ? 6.0f : 0.0f);
        } else if (mx == g) {
            h = (b - r) / d + 2.0f;
        } else {
            h = (r - g) / d + 4.0f;
        }
        h *= (1.0f / 6.0f);
    }
    *oh = h;
    *os = s;
    *ol = l;
}

static inline float hue_to_rgb(float p, float q, float t) {
    if (t < 0.0f) t += 1.0f;
    if (t > 1.0f) t -= 1.0f;
    if (t < (1.0f / 6.0f)) return p + (q - p) * 6.0f * t;
    if (t < 0.5f) return q;
    if (t < (2.0f / 3.0f)) return p + (q - p) * ((2.0f / 3.0f) - t) * 6.0f;
    return p;
}

static inline void hsl_to_rgb(float h, float s, float l, float* or_, float* og, float* ob) {
    if (s <= 1e-6f) {
        *or_ = l;
        *og = l;
        *ob = l;
        return;
    }
    float q = (l < 0.5f) ? (l * (1.0f + s)) : (l + s - l * s);
    float p = 2.0f * l - q;
    *or_ = hue_to_rgb(p, q, h + (1.0f / 3.0f));
    *og = hue_to_rgb(p, q, h);
    *ob = hue_to_rgb(p, q, h - (1.0f / 3.0f));
}

static inline float smoothstep_f(float e0, float e1, float x) {
    float denom = e1 - e0;
    float t = (fabsf(denom) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / denom);
    return t * t * (3.0f - 2.0f * t);
}

static inline uint32_t wang_hash(uint32_t v) {
    v = (v ^ 61u) ^ (v >> 16);
    v *= 9u;
    v = v ^ (v >> 4);
    v *= 0x27d4eb2du;
    v = v ^ (v >> 15);
    return v;
}

static inline float grain_noise(int32_t x, int32_t y, int32_t c, uint32_t seed) {
    uint32_t h = wang_hash((uint32_t)x * 374761393u ^ (uint32_t)y * 668265263u ^
                           (uint32_t)c * 2147483647u ^ seed * 1274126177u);
    return ((float)(h & 0x00ffffffu) * (1.0f / 8388607.5f)) - 1.0f;
}

static inline void bilin_sample_clamp(
    const uint8_t* src, int32_t w, int32_t h, float fx, float fy,
    float* r, float* g, float* b, float* a)
{
    int32_t x0 = (int32_t)floorf(fx);
    int32_t y0 = (int32_t)floorf(fy);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    int32_t x1 = clamp_i32(x0 + 1, 0, w - 1);
    int32_t y1 = clamp_i32(y0 + 1, 0, h - 1);
    x0 = clamp_i32(x0, 0, w - 1);
    y0 = clamp_i32(y0, 0, h - 1);
    const uint8_t* p00 = src + ((int64_t)y0 * w + x0) * 4;
    const uint8_t* p10 = src + ((int64_t)y0 * w + x1) * 4;
    const uint8_t* p01 = src + ((int64_t)y1 * w + x0) * 4;
    const uint8_t* p11 = src + ((int64_t)y1 * w + x1) * 4;
    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;
    *r = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
    *g = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
    *b = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
    *a = p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11;
}

static inline void bilin_sample_zero(
    const uint8_t* src, int32_t w, int32_t h, float fx, float fy,
    float* r, float* g, float* b, float* a)
{
    if (fx < -0.5f || fx > (float)w - 0.5f || fy < -0.5f || fy > (float)h - 0.5f) {
        *r = 0.0f;
        *g = 0.0f;
        *b = 0.0f;
        *a = 0.0f;
        return;
    }
    bilin_sample_clamp(src, w, h, fx, fy, r, g, b, a);
}

#endif /* ES_IMAGE_OPS_CPU_COMMON_H */
