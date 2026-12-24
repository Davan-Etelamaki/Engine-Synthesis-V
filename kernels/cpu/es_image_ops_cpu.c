/* Portable multi-threaded C11 + AVX2/NEON RGBA u8 image-ops CPU fallback.
 * Implements all 6 es_img_* ops matching kernels/cuda/diffusion/image_ops.cu.
 * Zero -march=native, zero AVX-512 (%zmm), -Wall -Wextra -Werror clean. */

#include "es_image_ops_cpu.h"
#include "es_image_ops_cpu_common.h"

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__) && !defined(__TINYC__)
#include <immintrin.h>
#define ES_IMG_USE_AVX2 1
#elif defined(__ARM_NEON) && !defined(__TINYC__)
#include <arm_neon.h>
#define ES_IMG_USE_NEON 1
#endif

#define ES_IMG_MAX_THREADS 16

#if defined(__TINYC__)
#define ES_IMG_ALIGN64 __attribute__((aligned(64)))
#else
#define ES_IMG_ALIGN64 _Alignas(64)
#endif

typedef void (*es_img_slice_fn)(int tid, int nt, const void* ctx);

typedef struct {
    int n_threads;
    int initialized;
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    pthread_t threads[ES_IMG_MAX_THREADS];
    ES_IMG_ALIGN64 _Atomic uint64_t gen;
    ES_IMG_ALIGN64 _Atomic int done_count;
    ES_IMG_ALIGN64 _Atomic int sleeping_workers;
    es_img_slice_fn cur_fn;
    const void* cur_ctx;
    int active_threads;
} es_img_pool_t;

static es_img_pool_t g_img_pool = {
    .n_threads = 1,
    .initialized = 0,
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_cv = PTHREAD_COND_INITIALIZER,
};

static inline void es_img_cpu_pause(void) {
#if defined(__x86_64__)
#if defined(__TINYC__)
    __asm__ __volatile__("pause");
#else
    __builtin_ia32_pause();
#endif
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

static void* es_img_worker_main(void* arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_img_pool.gen, memory_order_acquire);
        if (cur == seen) {
            for (int sp = 0; sp < 1000; ++sp) {
                cur = atomic_load_explicit(&g_img_pool.gen, memory_order_acquire);
                if (cur != seen) break;
                es_img_cpu_pause();
            }
            if (cur == seen) {
                pthread_mutex_lock(&g_img_pool.wake_mu);
                atomic_fetch_add_explicit(&g_img_pool.sleeping_workers, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_img_pool.gen, memory_order_seq_cst)) == seen) {
                    pthread_cond_wait(&g_img_pool.wake_cv, &g_img_pool.wake_mu);
                }
                atomic_fetch_sub_explicit(&g_img_pool.sleeping_workers, 1, memory_order_relaxed);
                pthread_mutex_unlock(&g_img_pool.wake_mu);
            }
        }
        seen = cur;
        int nt = g_img_pool.active_threads;
        if (tid < nt && g_img_pool.cur_fn != NULL) {
            g_img_pool.cur_fn(tid, nt, g_img_pool.cur_ctx);
        }
        atomic_fetch_add_explicit(&g_img_pool.done_count, 1, memory_order_release);
    }
    return NULL;
}

static void es_img_pool_ensure_locked(void) {
    if (g_img_pool.initialized) return;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = (ncpu > ES_IMG_MAX_THREADS) ? ES_IMG_MAX_THREADS : (ncpu < 1 ? 1 : (int)ncpu);
    g_img_pool.n_threads = nt;
    atomic_init(&g_img_pool.gen, 0);
    atomic_init(&g_img_pool.done_count, 0);
    atomic_init(&g_img_pool.sleeping_workers, 0);
    for (int t = 1; t < nt; ++t) {
        if (pthread_create(&g_img_pool.threads[t], NULL, es_img_worker_main, (void*)(intptr_t)t) != 0) {
            g_img_pool.n_threads = t;
            break;
        }
    }
    g_img_pool.initialized = 1;
}

static void es_img_parallel_rows(int32_t h, es_img_slice_fn fn, const void* ctx) {
    if (h < 32) {
        fn(0, 1, ctx);
        return;
    }
    pthread_mutex_lock(&g_img_pool.dispatch_mu);
    es_img_pool_ensure_locked();
    int nt = g_img_pool.n_threads;
    if (h < nt) nt = (int)h;
    if (nt <= 1) {
        pthread_mutex_unlock(&g_img_pool.dispatch_mu);
        fn(0, 1, ctx);
        return;
    }
    g_img_pool.cur_fn = fn;
    g_img_pool.cur_ctx = ctx;
    g_img_pool.active_threads = nt;
    atomic_store_explicit(&g_img_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_img_pool.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_img_pool.sleeping_workers, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_img_pool.wake_mu);
        pthread_cond_broadcast(&g_img_pool.wake_cv);
        pthread_mutex_unlock(&g_img_pool.wake_mu);
    }
    fn(0, nt, ctx);
    int need = g_img_pool.n_threads - 1;
    while (atomic_load_explicit(&g_img_pool.done_count, memory_order_acquire) < need) {
        es_img_cpu_pause();
    }
    pthread_mutex_unlock(&g_img_pool.dispatch_mu);
}

/* ============================================================================
 * 1. es_img_tone_rgba_u8
 * ============================================================================ */

typedef struct {
    const uint8_t* src;
    uint8_t* dst;
    const uint8_t* mask;
    int32_t w, h;
    float p[24];
    const uint8_t* lut;
} tone_ctx_t;

static void tone_worker(int tid, int nt, const void* vctx) {
    const tone_ctx_t* c = (const tone_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    const float* p = c->p;
    float inv_in = 1.0f / fmaxf(p[1] - p[0], 1e-5f);
    float inv_gamma = 1.0f / fmaxf(p[2], 0.01f);
    int do_gamma = fabsf(p[2] - 1.0f) > 1e-5f;
    float out_span = p[4] - p[3];
    uint32_t flags = (uint32_t)(int32_t)rintf(p[22]);
    int use_lut = ((flags & 1u) != 0u) && (c->lut != NULL);
    int do_colorize = (flags & 2u) != 0u;
    int do_thresh = (flags & 4u) != 0u;
    int do_poster = (flags & 8u) != 0u;
    int do_desat = (flags & 16u) != 0u;
    int do_invert = (flags & 32u) != 0u;
    int do_wb = (fabsf(p[5]) > 1e-6f || fabsf(p[6]) > 1e-6f);
    int do_shhi = (fabsf(p[11]) > 1e-6f || fabsf(p[12]) > 1e-6f);
    int do_cb = (fabsf(p[13]) > 1e-6f || fabsf(p[14]) > 1e-6f || fabsf(p[15]) > 1e-6f ||
                 fabsf(p[16]) > 1e-6f || fabsf(p[17]) > 1e-6f || fabsf(p[18]) > 1e-6f ||
                 fabsf(p[19]) > 1e-6f || fabsf(p[20]) > 1e-6f || fabsf(p[21]) > 1e-6f);
    int do_vib = fabsf(p[7]) > 1e-6f;
    int do_hsl = do_colorize || fabsf(p[8]) > 1e-6f || fabsf(p[9]) > 1e-6f || fabsf(p[10]) > 1e-6f;
    int32_t levels = clamp_i32((int32_t)rintf(p[23]), 2, 64);
    float thresh_v = clamp01(p[23]);

    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            int64_t idx = row + x;
            const uint8_t* sp = c->src + idx * 4;
            uint8_t* dp = c->dst + idx * 4;
            float sr = sp[0] * (1.0f / 255.0f);
            float sg = sp[1] * (1.0f / 255.0f);
            float sb = sp[2] * (1.0f / 255.0f);
            float r = clamp01((sr - p[0]) * inv_in);
            float g = clamp01((sg - p[0]) * inv_in);
            float b = clamp01((sb - p[0]) * inv_in);
            if (do_gamma) {
                r = powf(r, inv_gamma);
                g = powf(g, inv_gamma);
                b = powf(b, inv_gamma);
            }
            r = clamp01(p[3] + r * out_span);
            g = clamp01(p[3] + g * out_span);
            b = clamp01(p[3] + b * out_span);
            if (use_lut) {
                r = c->lut[0 * 256 + f01_to_u8(r)] * (1.0f / 255.0f);
                g = c->lut[1 * 256 + f01_to_u8(g)] * (1.0f / 255.0f);
                b = c->lut[2 * 256 + f01_to_u8(b)] * (1.0f / 255.0f);
            }
            if (do_wb) {
                r = clamp01(r + p[5] * 0.25f + p[6] * 0.125f);
                g = clamp01(g - p[6] * 0.25f);
                b = clamp01(b - p[5] * 0.25f + p[6] * 0.125f);
            }
            if (do_shhi) {
                float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                float w_sh = (1.0f - luma) * (1.0f - luma);
                float w_hi = luma * luma;
                float dlt = p[11] * 0.5f * w_sh + p[12] * 0.5f * w_hi;
                r = clamp01(r + dlt);
                g = clamp01(g + dlt);
                b = clamp01(b + dlt);
            }
            if (do_cb) {
                float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                float w_sh = fmaxf(0.0f, 1.0f - 2.0f * luma);
                float w_hi = fmaxf(0.0f, 2.0f * luma - 1.0f);
                float w_mid = 1.0f - fabsf(2.0f * luma - 1.0f);
                r = clamp01(r + (p[13] * w_sh + p[16] * w_mid + p[19] * w_hi) * 0.35f);
                g = clamp01(g + (p[14] * w_sh + p[17] * w_mid + p[20] * w_hi) * 0.35f);
                b = clamp01(b + (p[15] * w_sh + p[18] * w_mid + p[21] * w_hi) * 0.35f);
            }
            if (do_vib) {
                float mx = fmaxf(r, fmaxf(g, b));
                float mn = fminf(r, fminf(g, b));
                float avg = (r + g + b) * (1.0f / 3.0f);
                float amt = p[7] * (1.0f - (mx - mn));
                r = clamp01(r + (r - avg) * amt);
                g = clamp01(g + (g - avg) * amt);
                b = clamp01(b + (b - avg) * amt);
            }
            if (do_hsl) {
                if (do_colorize) {
                    float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                    float hh = wrap01(p[9] * (1.0f / 360.0f));
                    float ss = clamp01(p[8]);
                    float ll = clamp01(luma + p[10] * 0.5f);
                    hsl_to_rgb(hh, ss, ll, &r, &g, &b);
                } else {
                    float hh, ss, ll;
                    rgb_to_hsl(r, g, b, &hh, &ss, &ll);
                    hh = wrap01(hh + p[9] * (1.0f / 360.0f));
                    ss = clamp01(ss * (1.0f + p[8]));
                    ll = clamp01(ll + p[10] * 0.5f);
                    hsl_to_rgb(hh, ss, ll, &r, &g, &b);
                }
            }
            if (do_desat) {
                float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                r = g = b = luma;
            }
            if (do_invert) {
                r = 1.0f - r;
                g = 1.0f - g;
                b = 1.0f - b;
            }
            if (do_poster) {
                float sc = (float)(levels - 1);
                r = floorf(r * sc + 0.5f) / sc;
                g = floorf(g * sc + 0.5f) / sc;
                b = floorf(b * sc + 0.5f) / sc;
            }
            if (do_thresh) {
                float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                float tv = (luma >= thresh_v) ? 1.0f : 0.0f;
                r = g = b = tv;
            }
            if (c->mask != NULL) {
                float m = c->mask[idx] * (1.0f / 255.0f);
                r = sr + (r - sr) * m;
                g = sg + (g - sg) * m;
                b = sb + (b - sb) * m;
            }
            dp[0] = f01_to_u8(r);
            dp[1] = f01_to_u8(g);
            dp[2] = f01_to_u8(b);
            dp[3] = sp[3];
        }
    }
}

int32_t es_img_tone_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, const float* params_24, const uint8_t* lut_rgb_768)
{
    if (!src || !dst || !params_24 || !check_dims(w, h)) return 1;
    if (!check_finite_arr(params_24, 24)) return 1;
    tone_ctx_t ctx;
    ctx.src = src;
    ctx.dst = dst;
    ctx.mask = mask;
    ctx.w = w;
    ctx.h = h;
    memcpy(ctx.p, params_24, sizeof(ctx.p));
    ctx.lut = lut_rgb_768;
    es_img_parallel_rows(h, tone_worker, &ctx);
    return 0;
}

/* ============================================================================
 * Separable Gaussian helpers (RGBA float4 and 1-ch float)
 * ============================================================================ */

static void build_gauss_weights(float sigma, int32_t rad, float* w_out) {
    float inv2s2 = 0.5f / (sigma * sigma);
    float sum = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        float w = expf(-(float)(d * d) * inv2s2);
        w_out[d + rad] = w;
        sum += w;
    }
    float inv = 1.0f / sum;
    for (int32_t i = 0; i < 2 * rad + 1; ++i) {
        w_out[i] *= inv;
    }
}

typedef struct {
    const uint8_t* src;
    float* tmp;
    uint8_t* dst;
    const uint8_t* mask;
    int32_t w, h, rad;
    const float* weights;
    int is_unsharp;
    float amount;
    float thresh_u8;
} gauss_rgba_ctx_t;

static void gauss_rgba_h_worker(int tid, int nt, const void* vctx) {
    const gauss_rgba_ctx_t* c = (const gauss_rgba_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    int32_t rad = c->rad;
    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
            for (int32_t d = -rad; d <= rad; ++d) {
                int32_t sx = clamp_i32(x + d, 0, c->w - 1);
                float wt = c->weights[d + rad];
                const uint8_t* sp = c->src + (row + sx) * 4;
                sr += sp[0] * wt;
                sg += sp[1] * wt;
                sb += sp[2] * wt;
                sa += sp[3] * wt;
            }
            float* tp = c->tmp + (row + x) * 4;
            tp[0] = sr;
            tp[1] = sg;
            tp[2] = sb;
            tp[3] = sa;
        }
    }
}

static void gauss_rgba_v_worker(int tid, int nt, const void* vctx) {
    const gauss_rgba_ctx_t* c = (const gauss_rgba_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    int32_t rad = c->rad;
    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
            for (int32_t d = -rad; d <= rad; ++d) {
                int32_t sy = clamp_i32(y + d, 0, c->h - 1);
                float wt = c->weights[d + rad];
                const float* tp = c->tmp + ((int64_t)sy * c->w + x) * 4;
                sr += tp[0] * wt;
                sg += tp[1] * wt;
                sb += tp[2] * wt;
                sa += tp[3] * wt;
            }
            int64_t idx = row + x;
            const uint8_t* sp = c->src + idx * 4;
            uint8_t* dp = c->dst + idx * 4;
            float or_ = sr, og = sg, ob = sb, oa = sa;
            if (c->is_unsharp) {
                float dr = (float)sp[0] - sr;
                float dg = (float)sp[1] - sg;
                float db = (float)sp[2] - sb;
                or_ = (fabsf(dr) >= c->thresh_u8) ? ((float)sp[0] + c->amount * dr) : (float)sp[0];
                og = (fabsf(dg) >= c->thresh_u8) ? ((float)sp[1] + c->amount * dg) : (float)sp[1];
                ob = (fabsf(db) >= c->thresh_u8) ? ((float)sp[2] + c->amount * db) : (float)sp[2];
                oa = (float)sp[3];
            }
            if (c->mask != NULL) {
                float m = c->mask[idx] * (1.0f / 255.0f);
                or_ = (float)sp[0] + (or_ - (float)sp[0]) * m;
                og = (float)sp[1] + (og - (float)sp[1]) * m;
                ob = (float)sp[2] + (ob - (float)sp[2]) * m;
                oa = (float)sp[3] + (oa - (float)sp[3]) * m;
            }
            dp[0] = f255_to_u8(or_);
            dp[1] = f255_to_u8(og);
            dp[2] = f255_to_u8(ob);
            dp[3] = f255_to_u8(oa);
        }
    }
}

/* ============================================================================
 * 2. es_img_blur_sharpen_rgba_u8
 * ============================================================================ */

typedef struct {
    const uint8_t* src;
    uint8_t* dst;
    const uint8_t* mask;
    int32_t w, h, k_rad;
    float dx, dy;
    float inv2s_s, inv2s_r;
} blur2d_ctx_t;

static void motion_blur_worker(int tid, int nt, const void* vctx) {
    const blur2d_ctx_t* c = (const blur2d_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    float inv_n = 1.0f / (float)(2 * c->k_rad + 1);
    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
            for (int32_t t = -c->k_rad; t <= c->k_rad; ++t) {
                float rr, gg, bb, aa;
                bilin_sample_clamp(c->src, c->w, c->h,
                                   (float)x + (float)t * c->dx,
                                   (float)y + (float)t * c->dy,
                                   &rr, &gg, &bb, &aa);
                sr += rr;
                sg += gg;
                sb += bb;
                sa += aa;
            }
            sr *= inv_n;
            sg *= inv_n;
            sb *= inv_n;
            sa *= inv_n;
            int64_t idx = row + x;
            const uint8_t* sp = c->src + idx * 4;
            uint8_t* dp = c->dst + idx * 4;
            if (c->mask != NULL) {
                float m = c->mask[idx] * (1.0f / 255.0f);
                sr = sp[0] + (sr - sp[0]) * m;
                sg = sp[1] + (sg - sp[1]) * m;
                sb = sp[2] + (sb - sp[2]) * m;
                sa = sp[3] + (sa - sp[3]) * m;
            }
            dp[0] = f255_to_u8(sr);
            dp[1] = f255_to_u8(sg);
            dp[2] = f255_to_u8(sb);
            dp[3] = f255_to_u8(sa);
        }
    }
}

static void surface_blur_worker(int tid, int nt, const void* vctx) {
    const blur2d_ctx_t* c = (const blur2d_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            int64_t idx = row + x;
            const uint8_t* cp = c->src + idx * 4;
            float cr = cp[0], cg = cp[1], cb = cp[2];
            float sr = 0.0f, sg = 0.0f, sb = 0.0f, sw = 0.0f;
            for (int32_t dy = -c->k_rad; dy <= c->k_rad; ++dy) {
                int32_t sy = clamp_i32(y + dy, 0, c->h - 1);
                for (int32_t dx = -c->k_rad; dx <= c->k_rad; ++dx) {
                    int32_t sx = clamp_i32(x + dx, 0, c->w - 1);
                    const uint8_t* sp = c->src + ((int64_t)sy * c->w + sx) * 4;
                    float dr = (float)sp[0] - cr;
                    float dg = (float)sp[1] - cg;
                    float db = (float)sp[2] - cb;
                    float d2_r = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
                    float d2_s = (float)(dx * dx + dy * dy);
                    float wt = expf(-d2_s * c->inv2s_s - d2_r * c->inv2s_r);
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
            if (c->mask != NULL) {
                float m = c->mask[idx] * (1.0f / 255.0f);
                sr = cr + (sr - cr) * m;
                sg = cg + (sg - cg) * m;
                sb = cb + (sb - cb) * m;
            }
            uint8_t* dp = c->dst + idx * 4;
            dp[0] = f255_to_u8(sr);
            dp[1] = f255_to_u8(sg);
            dp[2] = f255_to_u8(sb);
            dp[3] = cp[3];
        }
    }
}

int32_t es_img_blur_sharpen_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode,
    float radius, float amount, float threshold, float angle_deg)
{
    if (!src || !dst || !check_dims(w, h) || mode < 0 || mode > 3) return 1;
    if (!isfinite(radius) || !isfinite(amount) || !isfinite(threshold) || !isfinite(angle_deg)) return 1;
    if (radius < 0.0f) return 1;
    size_t rgba_bytes = (size_t)w * (size_t)h * 4u;
    if (radius < 0.05f) {
        if (src != dst) memcpy(dst, src, rgba_bytes);
        return 0;
    }
    uint8_t* src_copy = NULL;
    const uint8_t* s_use = src;
    if (src == dst) {
        src_copy = (uint8_t*)malloc(rgba_bytes);
        if (!src_copy) return 2;
        memcpy(src_copy, src, rgba_bytes);
        s_use = src_copy;
    }
    int32_t rc = 0;
    if (mode == 0 || mode == 3) {
        float sigma = fminf(fmaxf(radius, 0.25f), 64.0f);
        int32_t rad = clamp_i32((int32_t)ceilf(sigma * 2.5f), 1, 64);
        float weights[129];
        build_gauss_weights(sigma, rad, weights);
        float* tmp = (float*)malloc((size_t)w * (size_t)h * 4u * sizeof(float));
        if (!tmp) {
            free(src_copy);
            return 2;
        }
        gauss_rgba_ctx_t ctx;
        ctx.src = s_use;
        ctx.tmp = tmp;
        ctx.dst = dst;
        ctx.mask = mask;
        ctx.w = w;
        ctx.h = h;
        ctx.rad = rad;
        ctx.weights = weights;
        ctx.is_unsharp = (mode == 3);
        ctx.amount = amount;
        ctx.thresh_u8 = (threshold <= 1.0f && threshold >= 0.0f) ? (threshold * 255.0f) : fmaxf(threshold, 0.0f);
        es_img_parallel_rows(h, gauss_rgba_h_worker, &ctx);
        es_img_parallel_rows(h, gauss_rgba_v_worker, &ctx);
        free(tmp);
    } else if (mode == 1) {
        blur2d_ctx_t ctx;
        ctx.src = s_use;
        ctx.dst = dst;
        ctx.mask = mask;
        ctx.w = w;
        ctx.h = h;
        ctx.k_rad = clamp_i32((int32_t)ceilf(radius), 1, 64);
        float ang = angle_deg * (ES_IMG_PI / 180.0f);
        ctx.dx = cosf(ang);
        ctx.dy = sinf(ang);
        ctx.inv2s_s = 0.0f; ctx.inv2s_r = 0.0f;
        es_img_parallel_rows(h, motion_blur_worker, &ctx);
    } else {
        blur2d_ctx_t ctx;
        ctx.src = s_use;
        ctx.dst = dst;
        ctx.mask = mask;
        ctx.w = w;
        ctx.h = h;
        ctx.k_rad = clamp_i32((int32_t)ceilf(radius), 1, 16);
        float sigma_s = fmaxf(radius, 0.5f);
        float sigma_r = (threshold <= 0.0f) ? 25.0f : ((threshold <= 1.0f) ? (threshold * 255.0f) : threshold);
        ctx.inv2s_s = 0.5f / (sigma_s * sigma_s);
        ctx.inv2s_r = 0.5f / (sigma_r * sigma_r);
        ctx.dx = 0.0f; ctx.dy = 0.0f;
        es_img_parallel_rows(h, surface_blur_worker, &ctx);
    }
    free(src_copy);
    return rc;
}

/* ============================================================================
 * 3. es_img_fx_rgba_u8
 * ============================================================================ */

typedef struct {
    const uint8_t* src;
    uint8_t* dst;
    const uint8_t* mask;
    const uint8_t* lut;
    const float* alpha_buf;
    float* tmp_a;
    float* out_a;
    int32_t w, h, mode, rad;
    float p[12];
    const float* weights;
} fx_ctx_t;

static void fx_point_worker(int tid, int nt, const void* vctx) {
    const fx_ctx_t* c = (const fx_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    const float* p = c->p;
    float rgb_scale = (p[3] > 1.0f || p[4] > 1.0f || p[5] > 1.0f) ? 1.0f : 255.0f;
    float vr = clamp01(p[3] * (rgb_scale / 255.0f)) * 255.0f;
    float vg = clamp01(p[4] * (rgb_scale / 255.0f)) * 255.0f;
    float vb = clamp01(p[5] * (rgb_scale / 255.0f)) * 255.0f;
    int32_t cell = clamp_i32((int32_t)rintf(p[0]), 1, 1024);
    uint32_t seed = (uint32_t)(int32_t)rintf(p[2]);
    int mono = fabsf(p[1]) > 0.5f;

    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            int64_t idx = row + x;
            const uint8_t* sp = c->src + idx * 4;
            uint8_t* dp = c->dst + idx * 4;
            float or_ = sp[0], og = sp[1], ob = sp[2], oa = sp[3];
            if (c->mode == 0) {
                float nx = ((float)x + 0.5f) / (float)c->w * 2.0f - 1.0f;
                float ny = ((float)y + 0.5f) / (float)c->h * 2.0f - 1.0f;
                float dist = sqrtf(0.5f * (nx * nx + ny * ny));
                float mid = clamp01(p[1]);
                float fth = fmaxf(p[2], 0.01f);
                float f = smoothstep_f(mid - fth * 0.5f, mid + fth * 0.5f, dist) * clamp01(fabsf(p[0]));
                or_ = sp[0] + (vr - sp[0]) * f;
                og = sp[1] + (vg - sp[1]) * f;
                ob = sp[2] + (vb - sp[2]) * f;
            } else if (c->mode == 1) {
                float amp = clamp01(fabsf(p[0])) * 128.0f;
                float nr = grain_noise(x, y, 0, seed) * amp;
                float ng = mono ? nr : grain_noise(x, y, 1, seed) * amp;
                float nb = mono ? nr : grain_noise(x, y, 2, seed) * amp;
                or_ = sp[0] + nr;
                og = sp[1] + ng;
                ob = sp[2] + nb;
            } else if (c->mode == 2) {
                int32_t cx = clamp_i32((x / cell) * cell + cell / 2, 0, c->w - 1);
                int32_t cy = clamp_i32((y / cell) * cell + cell / 2, 0, c->h - 1);
                const uint8_t* qp = c->src + ((int64_t)cy * c->w + cx) * 4;
                or_ = qp[0];
                og = qp[1];
                ob = qp[2];
                oa = qp[3];
            } else if (c->mode == 3) {
                uint8_t lu = f255_to_u8(0.2126f * sp[0] + 0.7152f * sp[1] + 0.0722f * sp[2]);
                or_ = c->lut[0 * 256 + lu];
                og = c->lut[1 * 256 + lu];
                ob = c->lut[2 * 256 + lu];
            }
            if (c->mask != NULL) {
                float m = c->mask[idx] * (1.0f / 255.0f);
                or_ = sp[0] + (or_ - sp[0]) * m;
                og = sp[1] + (og - sp[1]) * m;
                ob = sp[2] + (ob - sp[2]) * m;
                oa = sp[3] + (oa - sp[3]) * m;
            }
            dp[0] = f255_to_u8(or_);
            dp[1] = f255_to_u8(og);
            dp[2] = f255_to_u8(ob);
            dp[3] = f255_to_u8(oa);
        }
    }
}

static void fx_alpha_h_worker(int tid, int nt, const void* vctx) {
    const fx_ctx_t* c = (const fx_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    int32_t dx_sh = (c->mode == 4) ? (int32_t)rintf(c->p[0]) : 0;
    int32_t dy_sh = (c->mode == 4) ? (int32_t)rintf(c->p[1]) : 0;
    for (int32_t y = y0; y < y1; ++y) {
        int32_t sy = y - dy_sh;
        for (int32_t x = 0; x < c->w; ++x) {
            float acc = 0.0f;
            if (c->mode == 6) {
                for (int32_t d = -c->rad; d <= c->rad; ++d) {
                    int32_t sx = clamp_i32(x + d, 0, c->w - 1);
                    float a = c->src[((int64_t)y * c->w + sx) * 4 + 3] * (1.0f / 255.0f);
                    if (a > acc) acc = a;
                }
            } else {
                for (int32_t d = -c->rad; d <= c->rad; ++d) {
                    int32_t sx = x + d - dx_sh;
                    float a = 0.0f;
                    if (sy >= 0 && sy < c->h && sx >= 0 && sx < c->w) {
                        a = c->src[((int64_t)sy * c->w + sx) * 4 + 3] * (1.0f / 255.0f);
                    }
                    acc += a * c->weights[d + c->rad];
                }
            }
            c->tmp_a[(int64_t)y * c->w + x] = acc;
        }
    }
}

static void fx_alpha_v_comp_worker(int tid, int nt, const void* vctx) {
    const fx_ctx_t* c = (const fx_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    int rgb_off = (c->mode == 4) ? 3 : 1;
    int op_off = (c->mode == 4) ? 6 : 4;
    float r0 = c->p[rgb_off], g0 = c->p[rgb_off + 1], b0 = c->p[rgb_off + 2];
    float sc = (r0 > 1.0f || g0 > 1.0f || b0 > 1.0f) ? 1.0f : 255.0f;
    float cr = clamp01(r0 * (sc / 255.0f)) * 255.0f;
    float cg = clamp01(g0 * (sc / 255.0f)) * 255.0f;
    float cb = clamp01(b0 * (sc / 255.0f)) * 255.0f;
    float op = clamp01(c->p[op_off]);

    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            float acc = 0.0f;
            if (c->mode == 6) {
                for (int32_t d = -c->rad; d <= c->rad; ++d) {
                    int32_t sy = clamp_i32(y + d, 0, c->h - 1);
                    float a = c->tmp_a[(int64_t)sy * c->w + x];
                    if (a > acc) acc = a;
                }
            } else {
                for (int32_t d = -c->rad; d <= c->rad; ++d) {
                    int32_t sy = clamp_i32(y + d, 0, c->h - 1);
                    acc += c->tmp_a[(int64_t)sy * c->w + x] * c->weights[d + c->rad];
                }
            }
            int64_t idx = row + x;
            const uint8_t* sp = c->src + idx * 4;
            uint8_t* dp = c->dst + idx * 4;
            float sa = sp[3] * (1.0f / 255.0f);
            float ea = clamp01(acc * op);
            float out_a = sa + ea * (1.0f - sa);
            float inv_a = (out_a > 1e-6f) ? (1.0f / out_a) : 0.0f;
            float or_ = (sp[0] * sa + cr * ea * (1.0f - sa)) * inv_a;
            float og = (sp[1] * sa + cg * ea * (1.0f - sa)) * inv_a;
            float ob = (sp[2] * sa + cb * ea * (1.0f - sa)) * inv_a;
            float oa = out_a * 255.0f;
            if (c->mask != NULL) {
                float m = c->mask[idx] * (1.0f / 255.0f);
                or_ = sp[0] + (or_ - sp[0]) * m;
                og = sp[1] + (og - sp[1]) * m;
                ob = sp[2] + (ob - sp[2]) * m;
                oa = sp[3] + (oa - sp[3]) * m;
            }
            dp[0] = f255_to_u8(or_);
            dp[1] = f255_to_u8(og);
            dp[2] = f255_to_u8(ob);
            dp[3] = f255_to_u8(oa);
        }
    }
}

int32_t es_img_fx_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode,
    const float* params_12, const uint8_t* lut_rgb_768)
{
    if (!src || !dst || !check_dims(w, h) || mode < 0 || mode > 6) return 1;
    if (mode != 3 && !params_12) return 1;
    if (params_12 && !check_finite_arr(params_12, 12)) return 1;
    if (mode == 3 && !lut_rgb_768) return 1;

    size_t rgba_bytes = (size_t)w * (size_t)h * 4u;
    uint8_t* src_copy = NULL;
    const uint8_t* s_use = src;
    if (src == dst && (mode == 2 || mode >= 4)) {
        src_copy = (uint8_t*)malloc(rgba_bytes);
        if (!src_copy) return 2;
        memcpy(src_copy, src, rgba_bytes);
        s_use = src_copy;
    }

    fx_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src = s_use;
    ctx.dst = dst;
    ctx.mask = mask;
    ctx.lut = lut_rgb_768;
    ctx.w = w;
    ctx.h = h;
    ctx.mode = mode;
    if (params_12) memcpy(ctx.p, params_12, sizeof(ctx.p));

    if (mode <= 3) {
        es_img_parallel_rows(h, fx_point_worker, &ctx);
    } else {
        float weights[129];
        if (mode == 6) {
            ctx.rad = clamp_i32((int32_t)ceilf(fmaxf(ctx.p[0], 0.0f)), 0, 32);
        } else {
            float r_in = (mode == 4) ? ctx.p[2] : ctx.p[0];
            float sigma = fminf(fmaxf(r_in, 0.25f), 64.0f);
            ctx.rad = (r_in < 0.05f) ? 0 : clamp_i32((int32_t)ceilf(sigma * 2.5f), 1, 64);
            build_gauss_weights(sigma, ctx.rad, weights);
            ctx.weights = weights;
        }
        ctx.tmp_a = (float*)malloc((size_t)w * (size_t)h * sizeof(float));
        if (!ctx.tmp_a) {
            free(src_copy);
            return 2;
        }
        es_img_parallel_rows(h, fx_alpha_h_worker, &ctx);
        es_img_parallel_rows(h, fx_alpha_v_comp_worker, &ctx);
        free(ctx.tmp_a);
    }
    free(src_copy);
    return 0;
}

/* ============================================================================
 * 4. es_img_warp_rgba_u8
 * ============================================================================ */

typedef struct {
    const uint8_t* src;
    uint8_t* dst;
    int32_t w, h, mode, num_strokes;
    float h9[9];
    const float* strokes;
} warp_ctx_t;

static void warp_worker(int tid, int nt, const void* vctx) {
    const warp_ctx_t* c = (const warp_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
            if (c->mode == 0) {
                float denom = c->h9[6] * x + c->h9[7] * y + c->h9[8];
                if (fabsf(denom) >= 1e-7f) {
                    float sx = (c->h9[0] * x + c->h9[1] * y + c->h9[2]) / denom;
                    float sy = (c->h9[3] * x + c->h9[4] * y + c->h9[5]) / denom;
                    bilin_sample_zero(c->src, c->w, c->h, sx, sy, &r, &g, &b, &a);
                }
            } else {
                float sx = (float)x, sy = (float)y;
                for (int32_t i = c->num_strokes - 1; i >= 0; --i) {
                    const float* s = c->strokes + (int64_t)i * 7;
                    int32_t kind = (int32_t)rintf(s[0]);
                    float cx = s[1], cy = s[2], dx = s[3], dy = s[4];
                    float rad = fmaxf(s[5], 1.0f);
                    float str = fminf(fmaxf(s[6], -2.0f), 2.0f);
                    float rx = sx - cx, ry = sy - cy;
                    float d2 = rx * rx + ry * ry;
                    if (d2 < rad * rad) {
                        float t = 1.0f - sqrtf(d2) / rad;
                        float fall = t * t * str;
                        if (kind == 0) {
                            sx -= dx * fall;
                            sy -= dy * fall;
                        } else if (kind == 1) {
                            sx -= rx * fall * 0.5f;
                            sy -= ry * fall * 0.5f;
                        } else if (kind == 2) {
                            sx += rx * fall * 0.5f;
                            sy += ry * fall * 0.5f;
                        } else if (kind == 3) {
                            float ang = fall * (ES_IMG_PI * 0.5f);
                            float cs = cosf(ang), sn = sinf(ang);
                            sx = cx + rx * cs - ry * sn;
                            sy = cy + rx * sn + ry * cs;
                        }
                    }
                }
                bilin_sample_clamp(c->src, c->w, c->h, sx, sy, &r, &g, &b, &a);
            }
            uint8_t* dp = c->dst + (row + x) * 4;
            dp[0] = f255_to_u8(r);
            dp[1] = f255_to_u8(g);
            dp[2] = f255_to_u8(b);
            dp[3] = f255_to_u8(a);
        }
    }
}

int32_t es_img_warp_rgba_u8(
    const uint8_t* src, uint8_t* dst, int32_t w, int32_t h,
    int32_t mode, const float* inv_h_9, const float* strokes_7n, int32_t num_strokes)
{
    if (!src || !dst || !check_dims(w, h) || (mode != 0 && mode != 1)) return 1;
    if (mode == 0 && (!inv_h_9 || !check_finite_arr(inv_h_9, 9))) return 1;
    if (mode == 1) {
        if (num_strokes < 0 || num_strokes > INT32_MAX / 7) return 1;
        if (num_strokes > 0 && (!strokes_7n || !check_finite_arr(strokes_7n, num_strokes * 7))) return 1;
    }
    size_t rgba_bytes = (size_t)w * (size_t)h * 4u;
    uint8_t* src_copy = NULL;
    const uint8_t* s_use = src;
    if (src == dst) {
        src_copy = (uint8_t*)malloc(rgba_bytes);
        if (!src_copy) return 2;
        memcpy(src_copy, src, rgba_bytes);
        s_use = src_copy;
    }
    warp_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src = s_use;
    ctx.dst = dst;
    ctx.w = w;
    ctx.h = h;
    ctx.mode = mode;
    ctx.num_strokes = num_strokes;
    ctx.strokes = strokes_7n;
    if (inv_h_9) memcpy(ctx.h9, inv_h_9, sizeof(ctx.h9));
    es_img_parallel_rows(h, warp_worker, &ctx);
    free(src_copy);
    return 0;
}

/* ============================================================================
 * 5. es_img_select_morph_u8
 * ============================================================================ */

typedef struct {
    const uint8_t* rgba;
    const uint8_t* mask_a;
    const uint8_t* mask_b;
    uint8_t* tmp_m;
    uint8_t* tmp_m2;
    uint8_t* dst;
    int32_t w, h, mode, rad;
    float p[8];
    const float* weights;
    float* tmp_f;
} morph_ctx_t;

static void morph_point_worker(int tid, int nt, const void* vctx) {
    const morph_ctx_t* c = (const morph_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    int64_t start = (int64_t)y0 * c->w;
    int64_t end = (int64_t)y1 * c->w;

    if (c->mode == 0) {
        float tr = c->p[0], tg = c->p[1], tb = c->p[2];
        float tol = fmaxf(c->p[3], 0.0f), fuzz = fmaxf(c->p[4], 0.0f);
        for (int64_t i = start; i < end; ++i) {
            const uint8_t* sp = c->rgba + i * 4;
            float dr = sp[0] - tr, dg = sp[1] - tg, db = sp[2] - tb;
            float dist = sqrtf(dr * dr + dg * dg + db * db) * (1.0f / 1.7320508f);
            if (dist <= tol) {
                c->dst[i] = 255u;
            } else if (fuzz > 1e-5f && dist < tol + fuzz) {
                c->dst[i] = f01_to_u8(1.0f - (dist - tol) / fuzz);
            } else {
                c->dst[i] = 0u;
            }
        }
        return;
    }

    int64_t i = start;
#if defined(ES_IMG_USE_AVX2)
    __m256i v255 = _mm256_set1_epi8((char)0xff);
    for (; i + 32 <= end; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(c->mask_a + i));
        __m256i vo;
        if (c->mode == 1) {
            vo = _mm256_sub_epi8(v255, va);
        } else {
            __m256i vb = _mm256_loadu_si256((const __m256i*)(c->mask_b + i));
            if (c->mode == 6) vo = _mm256_max_epu8(va, vb);
            else if (c->mode == 7) vo = _mm256_subs_epu8(va, vb);
            else vo = _mm256_min_epu8(va, vb);
        }
        _mm256_storeu_si256((__m256i*)(c->dst + i), vo);
    }
#elif defined(ES_IMG_USE_NEON)
    uint8x16_t v255 = vdupq_n_u8(255u);
    for (; i + 16 <= end; i += 16) {
        uint8x16_t va = vld1q_u8(c->mask_a + i);
        uint8x16_t vo;
        if (c->mode == 1) {
            vo = vsubq_u8(v255, va);
        } else {
            uint8x16_t vb = vld1q_u8(c->mask_b + i);
            if (c->mode == 6) vo = vmaxq_u8(va, vb);
            else if (c->mode == 7) vo = vqsubq_u8(va, vb);
            else vo = vminq_u8(va, vb);
        }
        vst1q_u8(c->dst + i, vo);
    }
#endif
    for (; i < end; ++i) {
        uint8_t a = c->mask_a[i];
        if (c->mode == 1) {
            c->dst[i] = (uint8_t)(255u - a);
        } else {
            uint8_t b = c->mask_b[i];
            if (c->mode == 6) c->dst[i] = (a > b) ? a : b;
            else if (c->mode == 7) c->dst[i] = (a > b) ? (uint8_t)(a - b) : 0u;
            else c->dst[i] = (a < b) ? a : b;
        }
    }
}

static void morph_minmax_h_worker(int tid, int nt, const void* vctx) {
    const morph_ctx_t* c = (const morph_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    int is_max = (c->mode == 2);
    for (int32_t y = y0; y < y1; ++y) {
        const uint8_t* row = c->mask_a + (int64_t)y * c->w;
        uint8_t* out = c->tmp_m + (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            uint8_t acc = is_max ? 0u : 255u;
            for (int32_t d = -c->rad; d <= c->rad; ++d) {
                uint8_t v = row[clamp_i32(x + d, 0, c->w - 1)];
                if (is_max) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            out[x] = acc;
        }
    }
}

static void morph_minmax_v_worker(int tid, int nt, const void* vctx) {
    const morph_ctx_t* c = (const morph_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    int is_max = (c->mode == 2);
    for (int32_t y = y0; y < y1; ++y) {
        uint8_t* out = c->dst + (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            uint8_t acc = is_max ? 0u : 255u;
            for (int32_t d = -c->rad; d <= c->rad; ++d) {
                int32_t sy = clamp_i32(y + d, 0, c->h - 1);
                uint8_t v = c->tmp_m[(int64_t)sy * c->w + x];
                if (is_max) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            out[x] = acc;
        }
    }
}

static void morph_feather_h_worker(int tid, int nt, const void* vctx) {
    const morph_ctx_t* c = (const morph_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    for (int32_t y = y0; y < y1; ++y) {
        const uint8_t* row = c->mask_a + (int64_t)y * c->w;
        float* out = c->tmp_f + (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            float acc = 0.0f;
            for (int32_t d = -c->rad; d <= c->rad; ++d) {
                acc += row[clamp_i32(x + d, 0, c->w - 1)] * c->weights[d + c->rad];
            }
            out[x] = acc;
        }
    }
}

static void morph_feather_v_worker(int tid, int nt, const void* vctx) {
    const morph_ctx_t* c = (const morph_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    for (int32_t y = y0; y < y1; ++y) {
        uint8_t* out = c->dst + (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            float acc = 0.0f;
            for (int32_t d = -c->rad; d <= c->rad; ++d) {
                int32_t sy = clamp_i32(y + d, 0, c->h - 1);
                acc += c->tmp_f[(int64_t)sy * c->w + x] * c->weights[d + c->rad];
            }
            out[x] = f255_to_u8(acc);
        }
    }
}

int32_t es_img_select_morph_u8(
    const uint8_t* rgba, const uint8_t* mask_a, const uint8_t* mask_b,
    uint8_t* dst_mask, int32_t w, int32_t h, int32_t mode, const float* params_8)
{
    if (!dst_mask || !check_dims(w, h) || mode < 0 || mode > 8) return 1;
    if (params_8 && !check_finite_arr(params_8, 8)) return 1;
    if (mode == 0 && (!rgba || !params_8)) return 1;
    if (mode >= 1 && !mask_a) return 1;
    if ((mode == 2 || mode == 3 || mode == 4 || mode == 5) && !params_8) return 1;
    if (mode >= 6 && !mask_b) return 1;

    size_t npix = (size_t)w * (size_t)h;
    morph_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.rgba = rgba;
    ctx.mask_a = mask_a;
    ctx.mask_b = mask_b;
    ctx.dst = dst_mask;
    ctx.w = w;
    ctx.h = h;
    ctx.mode = mode;
    if (params_8) memcpy(ctx.p, params_8, sizeof(ctx.p));

    if (mode == 0 || mode == 1 || mode >= 6) {
        es_img_parallel_rows(h, morph_point_worker, &ctx);
        return 0;
    }
    if (mode == 2 || mode == 3) {
        ctx.rad = clamp_i32((int32_t)ceilf(fmaxf(ctx.p[0], 0.0f)), 0, 64);
        if (ctx.rad == 0) {
            if (mask_a != dst_mask) memcpy(dst_mask, mask_a, npix);
            return 0;
        }
        ctx.tmp_m = (uint8_t*)malloc(npix);
        if (!ctx.tmp_m) return 2;
        es_img_parallel_rows(h, morph_minmax_h_worker, &ctx);
        es_img_parallel_rows(h, morph_minmax_v_worker, &ctx);
        free(ctx.tmp_m);
        return 0;
    }
    if (mode == 4) {
        float r_in = fmaxf(ctx.p[0], 0.0f);
        if (r_in < 0.05f) {
            if (mask_a != dst_mask) memcpy(dst_mask, mask_a, npix);
            return 0;
        }
        float sigma = fminf(fmaxf(r_in, 0.25f), 64.0f);
        ctx.rad = clamp_i32((int32_t)ceilf(sigma * 2.5f), 1, 64);
        float weights[129];
        build_gauss_weights(sigma, ctx.rad, weights);
        ctx.weights = weights;
        ctx.tmp_f = (float*)malloc(npix * sizeof(float));
        if (!ctx.tmp_f) return 2;
        es_img_parallel_rows(h, morph_feather_h_worker, &ctx);
        es_img_parallel_rows(h, morph_feather_v_worker, &ctx);
        free(ctx.tmp_f);
        return 0;
    }
    /* mode == 5: border = dilate(r) - erode(r) */
    int32_t rad = clamp_i32((int32_t)ceilf(fmaxf(ctx.p[0], 0.0f)), 1, 64);
    uint8_t* dil = (uint8_t*)malloc(npix);
    uint8_t* ero = (uint8_t*)malloc(npix);
    uint8_t* tmp = (uint8_t*)malloc(npix);
    if (!dil || !ero || !tmp) {
        free(dil);
        free(ero);
        free(tmp);
        return 2;
    }
    ctx.rad = rad; ctx.tmp_m = tmp;
    ctx.mode = 2; ctx.dst = dil;
    es_img_parallel_rows(h, morph_minmax_h_worker, &ctx);
    es_img_parallel_rows(h, morph_minmax_v_worker, &ctx);
    ctx.mode = 3; ctx.dst = ero;
    es_img_parallel_rows(h, morph_minmax_h_worker, &ctx);
    es_img_parallel_rows(h, morph_minmax_v_worker, &ctx);
    ctx.mode = 7;
    ctx.mask_a = dil;
    ctx.mask_b = ero;
    ctx.dst = dst_mask;
    es_img_parallel_rows(h, morph_point_worker, &ctx);
    free(dil);
    free(ero);
    free(tmp);
    return 0;
}

/* ============================================================================
 * 6. es_img_retouch_rgba_u8
 * ============================================================================ */

typedef struct {
    const uint8_t* src;
    uint8_t* dst;
    const uint8_t* mask;
    int32_t w, h, mode, num_pts;
    float p[12];
    const float* pts;
} retouch_ctx_t;

static inline float dist_to_polyline(float px, float py, const float* pts, int32_t n) {
    if (n <= 0) return 1e30f;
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

static inline void local_avg_5x5(
    const uint8_t* src, int32_t w, int32_t h, int32_t cx, int32_t cy,
    float* ar, float* ag, float* ab)
{
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    for (int32_t dy = -2; dy <= 2; ++dy) {
        int32_t sy = clamp_i32(cy + dy, 0, h - 1);
        for (int32_t dx = -2; dx <= 2; ++dx) {
            int32_t sx = clamp_i32(cx + dx, 0, w - 1);
            const uint8_t* p = src + ((int64_t)sy * w + sx) * 4;
            sr += p[0];
            sg += p[1];
            sb += p[2];
        }
    }
    *ar = sr * (1.0f / 25.0f);
    *ag = sg * (1.0f / 25.0f);
    *ab = sb * (1.0f / 25.0f);
}

static void retouch_worker(int tid, int nt, const void* vctx) {
    const retouch_ctx_t* c = (const retouch_ctx_t*)vctx;
    int32_t y0 = (int32_t)(((int64_t)c->h * tid) / nt);
    int32_t y1 = (int32_t)(((int64_t)c->h * (tid + 1)) / nt);
    const float* p = c->p;
    float r1 = p[0], g1 = p[1], b1 = p[2];
    float op = clamp01(p[3]);
    float rad = fmaxf(p[4] * 0.5f, 0.5f);
    float hard = clamp01(p[5]);
    float inner = rad * hard;
    float inv_soft = 1.0f / fmaxf(rad - inner, 1e-5f);
    int32_t extra = (int32_t)rintf(p[8]);
    float r2 = p[9], g2 = p[10], b2 = p[11];
    float ox = (c->num_pts > 0) ? (p[6] - c->pts[0]) : 0.0f;
    float oy = (c->num_pts > 0) ? (p[7] - c->pts[1]) : 0.0f;
    float gx0 = (c->num_pts >= 2) ? c->pts[0] : p[6];
    float gy0 = (c->num_pts >= 2) ? c->pts[1] : p[7];
    float gx1 = (c->num_pts >= 2) ? c->pts[2] : (float)(c->w - 1);
    float gy1 = (c->num_pts >= 2) ? c->pts[3] : (float)(c->h - 1);
    float gdx = gx1 - gx0, gdy = gy1 - gy0;
    float glen2 = fmaxf(gdx * gdx + gdy * gdy, 1e-6f);
    float glen = sqrtf(glen2);
    float gang0 = atan2f(gdy, gdx);

    for (int32_t y = y0; y < y1; ++y) {
        int64_t row = (int64_t)y * c->w;
        for (int32_t x = 0; x < c->w; ++x) {
            int64_t idx = row + x;
            const uint8_t* sp = c->src + idx * 4;
            uint8_t* dp = c->dst + idx * 4;
            float m = c->mask ? (c->mask[idx] * (1.0f / 255.0f)) : 1.0f;
            float or_ = sp[0], og = sp[1], ob = sp[2], oa = sp[3];

            if (c->mode == 7) {
                float eff = op * m;
                or_ = sp[0] + (r1 - sp[0]) * eff;
                og = sp[1] + (g1 - sp[1]) * eff;
                ob = sp[2] + (b1 - sp[2]) * eff;
                oa = fmaxf((float)sp[3], eff * 255.0f);
            } else if (c->mode == 6) {
                float t = 0.0f;
                if (extra == 0) {
                    t = clamp01((((float)x - gx0) * gdx + ((float)y - gy0) * gdy) / glen2);
                } else if (extra == 1) {
                    t = clamp01(hypotf((float)x - gx0, (float)y - gy0) / glen);
                } else {
                    float a = atan2f((float)y - gy0, (float)x - gx0) - gang0;
                    float two_pi = 2.0f * ES_IMG_PI;
                    a = a - floorf(a / two_pi) * two_pi;
                    t = clamp01(a / two_pi);
                }
                float gr = r1 + (r2 - r1) * t;
                float gg = g1 + (g2 - g1) * t;
                float gb = b1 + (b2 - b1) * t;
                float eff = op * m;
                or_ = sp[0] + (gr - sp[0]) * eff;
                og = sp[1] + (gg - sp[1]) * eff;
                ob = sp[2] + (gb - sp[2]) * eff;
                oa = fmaxf((float)sp[3], eff * 255.0f);
            } else {
                float d = dist_to_polyline((float)x, (float)y, c->pts, c->num_pts);
                float dab = 0.0f;
                if (d <= inner) dab = 1.0f;
                else if (d < rad) {
                    float t = (d - inner) * inv_soft;
                    dab = 1.0f - t * t * (3.0f - 2.0f * t);
                }
                float eff = dab * op * m;
                if (eff > 1e-6f) {
                    if (c->mode == 0) {
                        or_ = sp[0] + (r1 - sp[0]) * eff;
                        og = sp[1] + (g1 - sp[1]) * eff;
                        ob = sp[2] + (b1 - sp[2]) * eff;
                        oa = fmaxf((float)sp[3], eff * 255.0f);
                    } else if (c->mode == 1) {
                        oa = sp[3] * (1.0f - eff);
                    } else if (c->mode == 2) {
                        int32_t sx = clamp_i32((int32_t)rintf((float)x + ox), 0, c->w - 1);
                        int32_t sy = clamp_i32((int32_t)rintf((float)y + oy), 0, c->h - 1);
                        const uint8_t* qp = c->src + ((int64_t)sy * c->w + sx) * 4;
                        or_ = sp[0] + (qp[0] - sp[0]) * eff;
                        og = sp[1] + (qp[1] - sp[1]) * eff;
                        ob = sp[2] + (qp[2] - sp[2]) * eff;
                        oa = sp[3] + (qp[3] - sp[3]) * eff;
                    } else if (c->mode == 3) {
                        int32_t sx = clamp_i32((int32_t)rintf((float)x + ox), 0, c->w - 1);
                        int32_t sy = clamp_i32((int32_t)rintf((float)y + oy), 0, c->h - 1);
                        const uint8_t* qp = c->src + ((int64_t)sy * c->w + sx) * 4;
                        float sar, sag, sab, dar, dag, dab_avg;
                        local_avg_5x5(c->src, c->w, c->h, sx, sy, &sar, &sag, &sab);
                        local_avg_5x5(c->src, c->w, c->h, x, y, &dar, &dag, &dab_avg);
                        float hr = (float)qp[0] - sar + dar;
                        float hg = (float)qp[1] - sag + dag;
                        float hb = (float)qp[2] - sab + dab_avg;
                        or_ = sp[0] + (hr - sp[0]) * eff;
                        og = sp[1] + (hg - sp[1]) * eff;
                        ob = sp[2] + (hb - sp[2]) * eff;
                    } else {
                        float luma = (0.2126f * sp[0] + 0.7152f * sp[1] + 0.0722f * sp[2]) * (1.0f / 255.0f);
                        float wt = (extra == 0) ? ((1.0f - luma) * (1.0f - luma))
                                 : ((extra == 2) ? (luma * luma) : (1.0f - fabsf(2.0f * luma - 1.0f)));
                        float factor = (c->mode == 4) ? (1.0f + eff * wt) : (1.0f - eff * 0.5f * wt);
                        or_ = sp[0] * factor;
                        og = sp[1] * factor;
                        ob = sp[2] * factor;
                    }
                }
            }
            dp[0] = f255_to_u8(or_);
            dp[1] = f255_to_u8(og);
            dp[2] = f255_to_u8(ob);
            dp[3] = f255_to_u8(oa);
        }
    }
}

int32_t es_img_retouch_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode,
    const float* params_12, const float* pts_2n, int32_t num_pts)
{
    if (!src || !dst || !params_12 || !check_dims(w, h) || mode < 0 || mode > 7) return 1;
    if (!check_finite_arr(params_12, 12)) return 1;
    if (num_pts < 0 || num_pts > INT32_MAX / 2) return 1;
    if (num_pts > 0 && (!pts_2n || !check_finite_arr(pts_2n, num_pts * 2))) return 1;

    size_t rgba_bytes = (size_t)w * (size_t)h * 4u;
    if (mode <= 5 && num_pts == 0) {
        if (src != dst) memcpy(dst, src, rgba_bytes);
        return 0;
    }
    uint8_t* src_copy = NULL;
    const uint8_t* s_use = src;
    if (src == dst && (mode == 2 || mode == 3)) {
        src_copy = (uint8_t*)malloc(rgba_bytes);
        if (!src_copy) return 2;
        memcpy(src_copy, src, rgba_bytes);
        s_use = src_copy;
    }
    retouch_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src = s_use;
    ctx.dst = dst;
    ctx.mask = mask;
    ctx.w = w;
    ctx.h = h;
    ctx.mode = mode;
    ctx.num_pts = num_pts; ctx.pts = pts_2n;
    memcpy(ctx.p, params_12, sizeof(ctx.p));
    es_img_parallel_rows(h, retouch_worker, &ctx);
    free(src_copy);
    return 0;
}
