#include "es_cpu_kernels.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#define ES_CPU_MAX_THREADS 16
#define ES_MXCSR_FTZ_DAZ 0x00008040u /* DAZ (bit 6) | FTZ (bit 15) */

#if defined(__TINYC__)
#define ES_CACHELINE_ALIGN __attribute__((aligned(64)))
#else
#define ES_CACHELINE_ALIGN _Alignas(64)
#endif

#if defined(__x86_64__) && !defined(__TINYC__)
static uint32_t g_es_mxcsr_mask = 0x0000FFBFu;
static pthread_once_t g_es_mxcsr_mask_once = PTHREAD_ONCE_INIT;

static void es_cpu_init_mxcsr_mask(void) {
    _Alignas(16) unsigned char fx[512];
    memset(fx, 0, sizeof(fx));
    __asm__ __volatile__("fxsave %0" : "+m"(fx));
    uint32_t mask = 0;
    memcpy(&mask, fx + 28, sizeof(mask));
    /* Intel SDM Vol. 1 §11.6.6: zero mask means 0xFFBF (DAZ bit 6 unsupported). */
    g_es_mxcsr_mask = (mask != 0u) ? mask : 0x0000FFBFu;
}
#endif

static inline uint64_t es_cpu_ftz_daz_enter(void) {
#if defined(__x86_64__) && !defined(__TINYC__)
    pthread_once(&g_es_mxcsr_mask_once, es_cpu_init_mxcsr_mask);
    uint32_t bits = ES_MXCSR_FTZ_DAZ & g_es_mxcsr_mask;
    uint32_t saved = 0;
    __asm__ __volatile__("stmxcsr %0" : "=m"(saved));
    uint32_t next = saved | bits;
    if (next != saved) {
        __asm__ __volatile__("ldmxcsr %0" : : "m"(next) : "memory");
    }
    return (uint64_t)saved;
#elif defined(__aarch64__) && !defined(__TINYC__)
    uint64_t saved = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(saved));
    uint64_t next = saved | (1ULL << 24); /* FPCR.FZ */
    if (next != saved) {
        __asm__ __volatile__("msr fpcr, %0" : : "r"(next) : "memory");
    }
    return saved;
#else
    return 0;
#endif
}

static inline void es_cpu_ftz_daz_leave(uint64_t saved) {
#if defined(__x86_64__) && !defined(__TINYC__)
    uint32_t prev = (uint32_t)saved;
    uint32_t cur = 0;
    __asm__ __volatile__("stmxcsr %0" : "=m"(cur));
    if (cur != prev) {
        __asm__ __volatile__("ldmxcsr %0" : : "m"(prev) : "memory");
    }
#elif defined(__aarch64__) && !defined(__TINYC__)
    uint64_t cur = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(cur));
    if (cur != saved) {
        __asm__ __volatile__("msr fpcr, %0" : : "r"(saved) : "memory");
    }
#else
    (void)saved;
#endif
}

typedef struct {
    ES_CACHELINE_ALIGN int32_t best_idx;
    float best_val;
} es_cpu_argmax_slot_t;

typedef struct {
    int op; /* 0 = gemv, 1 = argmax */
    const uint16_t* w;
    const float* x;
    const uint16_t* x_bf16;
    float* out;
    int32_t out_d;
    int32_t in_d;
    es_cpu_argmax_slot_t argmax_slots[ES_CPU_MAX_THREADS];
} es_cpu_job_t;

typedef struct {
    int n_threads;
    int initialized;
    pthread_t threads[ES_CPU_MAX_THREADS];
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    ES_CACHELINE_ALIGN _Atomic uint64_t gen;
    ES_CACHELINE_ALIGN _Atomic int done_count;
    ES_CACHELINE_ALIGN _Atomic int sleeping_workers;
    es_cpu_job_t job;
} es_cpu_pool_t;

static es_cpu_pool_t g_pool = {
    .n_threads = 1,
    .initialized = 0,
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};
static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;

#if defined(__AVX512BF16__) && defined(__AVX512F__)
static inline void es_f32_to_bf16_vec(const float* src, uint16_t* dst, int32_t n) {
    int32_t c = 0;
    for (; c + 31 < n; c += 32) {
        __m512 lo = _mm512_loadu_ps(src + c);
        __m512 hi = _mm512_loadu_ps(src + c + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512((void*)(dst + c), (__m512i)bh);
    }
    for (; c < n; ++c) {
        uint32_t bits;
        memcpy(&bits, src + c, 4);
        dst[c] = (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
}

static inline float es_hsum512(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

static void es_bf16_gemv_range(const uint16_t* w, const float* x, const uint16_t* x_bf16,
                               float* out, int32_t r0, int32_t r1, int32_t in_d) {
    if (x_bf16 == NULL) {
        int32_t r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint16_t* w0 = w + (int64_t)r * in_d;
            const uint16_t* w1 = w0 + in_d;
            const uint16_t* w2 = w1 + in_d;
            const uint16_t* w3 = w2 + in_d;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            int32_t c = 0;
            for (; c + 15 < in_d; c += 16) {
                __m512 xv = _mm512_loadu_ps(x + c);
                __m512 wv0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w0 + c))), 16));
                __m512 wv1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w1 + c))), 16));
                __m512 wv2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2 + c))), 16));
                __m512 wv3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w3 + c))), 16));
                a0 = _mm512_fmadd_ps(wv0, xv, a0);
                a1 = _mm512_fmadd_ps(wv1, xv, a1);
                a2 = _mm512_fmadd_ps(wv2, xv, a2);
                a3 = _mm512_fmadd_ps(wv3, xv, a3);
            }
            float s0 = es_hsum512(a0), s1 = es_hsum512(a1), s2 = es_hsum512(a2), s3 = es_hsum512(a3);
            for (; c < in_d; ++c) {
                float xv = x[c];
                uint32_t b0 = (uint32_t)w0[c] << 16, b1 = (uint32_t)w1[c] << 16;
                uint32_t b2 = (uint32_t)w2[c] << 16, b3 = (uint32_t)w3[c] << 16;
                float f0, f1, f2, f3;
                memcpy(&f0, &b0, 4);
                memcpy(&f1, &b1, 4);
                memcpy(&f2, &b2, 4);
                memcpy(&f3, &b3, 4);
                s0 += f0 * xv;
                s1 += f1 * xv;
                s2 += f2 * xv;
                s3 += f3 * xv;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < r1; ++r) {
            const uint16_t* w0 = w + (int64_t)r * in_d;
            __m512 a0 = _mm512_setzero_ps();
            int32_t c = 0;
            for (; c + 15 < in_d; c += 16) {
                __m256i bf = _mm256_loadu_si256((const __m256i*)(w0 + c));
                __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x + c), a0);
            }
            float s0 = es_hsum512(a0);
            for (; c < in_d; ++c) {
                uint32_t b0 = (uint32_t)w0[c] << 16;
                float f0; memcpy(&f0, &b0, 4);
                s0 += f0 * x[c];
            }
            out[r] = s0;
        }
        return;
    }
    int32_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* w0 = w + (int64_t)r * in_d;
        const uint16_t* w1 = w0 + in_d;
        const uint16_t* w2 = w1 + in_d;
        const uint16_t* w3 = w2 + in_d;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        int32_t c = 0;
        for (; c + 31 < in_d; c += 32) {
            __m512bh xv = (__m512bh)_mm512_loadu_si512((const void*)(x_bf16 + c));
            a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512((const void*)(w0 + c)), xv);
            a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_loadu_si512((const void*)(w1 + c)), xv);
            a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_loadu_si512((const void*)(w2 + c)), xv);
            a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_loadu_si512((const void*)(w3 + c)), xv);
        }
        float s0 = es_hsum512(a0), s1 = es_hsum512(a1), s2 = es_hsum512(a2), s3 = es_hsum512(a3);
        for (; c < in_d; ++c) {
            float xv = x[c];
            uint32_t b0 = (uint32_t)w0[c] << 16, b1 = (uint32_t)w1[c] << 16;
            uint32_t b2 = (uint32_t)w2[c] << 16, b3 = (uint32_t)w3[c] << 16;
            float f0, f1, f2, f3;
            memcpy(&f0, &b0, 4); memcpy(&f1, &b1, 4); memcpy(&f2, &b2, 4); memcpy(&f3, &b3, 4);
            s0 += f0 * xv; s1 += f1 * xv; s2 += f2 * xv; s3 += f3 * xv;
        }
        out[r] = s0; out[r + 1] = s1; out[r + 2] = s2; out[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = w + (int64_t)r * in_d;
        __m512 a0 = _mm512_setzero_ps();
        int32_t c = 0;
        for (; c + 31 < in_d; c += 32) {
            __m512bh xv = (__m512bh)_mm512_loadu_si512((const void*)(x_bf16 + c));
            a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512((const void*)(w0 + c)), xv);
        }
        float s0 = es_hsum512(a0);
        for (; c < in_d; ++c) {
            uint32_t b0 = (uint32_t)w0[c] << 16;
            float f0; memcpy(&f0, &b0, 4);
            s0 += f0 * x[c];
        }
        out[r] = s0;
    }
}
#elif defined(__AVX512F__)
static void es_bf16_gemv_range(const uint16_t* w, const float* x, const uint16_t* x_bf16,
                               float* out, int32_t r0, int32_t r1, int32_t in_d) {
    (void)x_bf16;
    int32_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* w0 = w + (int64_t)r * in_d;
        const uint16_t* w1 = w0 + in_d;
        const uint16_t* w2 = w1 + in_d;
        const uint16_t* w3 = w2 + in_d;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        int32_t c = 0;
        for (; c + 15 < in_d; c += 16) {
            __builtin_prefetch(w0 + c + 64, 0, 0);
            __builtin_prefetch(w1 + c + 64, 0, 0);
            __builtin_prefetch(w2 + c + 64, 0, 0);
            __builtin_prefetch(w3 + c + 64, 0, 0);
            __m512 xv = _mm512_loadu_ps(x + c);
            __m512 wv0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w0 + c))), 16));
            __m512 wv1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w1 + c))), 16));
            __m512 wv2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2 + c))), 16));
            __m512 wv3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w3 + c))), 16));
            a0 = _mm512_fmadd_ps(wv0, xv, a0);
            a1 = _mm512_fmadd_ps(wv1, xv, a1);
            a2 = _mm512_fmadd_ps(wv2, xv, a2);
            a3 = _mm512_fmadd_ps(wv3, xv, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);
        for (; c < in_d; ++c) {
            float xv = x[c];
            uint32_t b0 = (uint32_t)w0[c] << 16, b1 = (uint32_t)w1[c] << 16;
            uint32_t b2 = (uint32_t)w2[c] << 16, b3 = (uint32_t)w3[c] << 16;
            float f0, f1, f2, f3;
            memcpy(&f0, &b0, 4); memcpy(&f1, &b1, 4); memcpy(&f2, &b2, 4); memcpy(&f3, &b3, 4);
            s0 += f0 * xv; s1 += f1 * xv; s2 += f2 * xv; s3 += f3 * xv;
        }
        out[r] = s0; out[r + 1] = s1; out[r + 2] = s2; out[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = w + (int64_t)r * in_d;
        __m512 a0 = _mm512_setzero_ps();
        int32_t c = 0;
        for (; c + 15 < in_d; c += 16) {
            __m256i bf = _mm256_loadu_si256((const __m256i*)(w0 + c));
            __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
            a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x + c), a0);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        for (; c < in_d; ++c) {
            uint32_t b0 = (uint32_t)w0[c] << 16;
            float f0; memcpy(&f0, &b0, 4);
            s0 += f0 * x[c];
        }
        out[r] = s0;
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline float es_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static void es_bf16_gemv_range(const uint16_t* w, const float* x, const uint16_t* x_bf16,
                               float* out, int32_t r0, int32_t r1, int32_t in_d) {
    (void)x_bf16;
    int32_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* w0 = w + (int64_t)r * in_d;
        const uint16_t* w1 = w0 + in_d;
        const uint16_t* w2 = w1 + in_d;
        const uint16_t* w3 = w2 + in_d;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 7 < in_d; c += 8) {
            __builtin_prefetch(w0 + c + 64, 0, 0);
            __builtin_prefetch(w1 + c + 64, 0, 0);
            __builtin_prefetch(w2 + c + 64, 0, 0);
            __builtin_prefetch(w3 + c + 64, 0, 0);
            __m256 xv = _mm256_loadu_ps(x + c);
            __m256 wv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w0 + c))), 16));
            __m256 wv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w1 + c))), 16));
            __m256 wv2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w2 + c))), 16));
            __m256 wv3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w3 + c))), 16));
            a0 = _mm256_fmadd_ps(wv0, xv, a0);
            a1 = _mm256_fmadd_ps(wv1, xv, a1);
            a2 = _mm256_fmadd_ps(wv2, xv, a2);
            a3 = _mm256_fmadd_ps(wv3, xv, a3);
        }
        float s0 = es_hsum256(a0), s1 = es_hsum256(a1), s2 = es_hsum256(a2), s3 = es_hsum256(a3);
        for (; c < in_d; ++c) {
            float xv = x[c];
            uint32_t b0 = (uint32_t)w0[c] << 16, b1 = (uint32_t)w1[c] << 16;
            uint32_t b2 = (uint32_t)w2[c] << 16, b3 = (uint32_t)w3[c] << 16;
            float f0, f1, f2, f3;
            memcpy(&f0, &b0, 4); memcpy(&f1, &b1, 4); memcpy(&f2, &b2, 4); memcpy(&f3, &b3, 4);
            s0 += f0 * xv; s1 += f1 * xv; s2 += f2 * xv; s3 += f3 * xv;
        }
        out[r] = s0; out[r + 1] = s1; out[r + 2] = s2; out[r + 3] = s3;
    }
    for (; r < r1; ++r) {
        const uint16_t* w0 = w + (int64_t)r * in_d;
        __m256 a0 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 7 < in_d; c += 8) {
            __m128i bf = _mm_loadu_si128((const __m128i*)(w0 + c));
            __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + c), a0);
        }
        float s0 = es_hsum256(a0);
        for (; c < in_d; ++c) {
            uint32_t b0 = (uint32_t)w0[c] << 16;
            float f0; memcpy(&f0, &b0, 4);
            s0 += f0 * x[c];
        }
        out[r] = s0;
    }
}
#else
static void es_bf16_gemv_range(const uint16_t* w, const float* x, const uint16_t* x_bf16,
                               float* out, int32_t r0, int32_t r1, int32_t in_d) {
    (void)x_bf16;
    for (int32_t r = r0; r < r1; ++r) {
        const uint16_t* w0 = w + (int64_t)r * in_d;
        float s0 = 0.0f;
        for (int32_t c = 0; c < in_d; ++c) {
            uint32_t b0 = (uint32_t)w0[c] << 16;
            float f0; memcpy(&f0, &b0, 4);
            s0 += f0 * x[c];
        }
        out[r] = s0;
    }
}
#endif

static void es_bf16_argmax_range(const uint16_t* w, const float* x, const uint16_t* x_bf16,
                                 int32_t r0, int32_t r1, int32_t in_d, int32_t* out_idx, float* out_val) {
    int32_t bi = r0;
    float bv = -INFINITY;
    float tmp[64];
    for (int32_t r = r0; r < r1; r += 64) {
        int32_t r_end = r + 64;
        if (r_end > r1) r_end = r1;
        int32_t chunk = r_end - r;
        es_bf16_gemv_range(w + (int64_t)r * in_d, x, x_bf16, tmp, 0, chunk, in_d);
        for (int32_t k = 0; k < chunk; ++k) {
            float v = tmp[k];
            if (!isnan(v) && v > bv) {
                bv = v;
                bi = r + k;
            }
        }
    }
    *out_idx = bi;
    *out_val = bv;
}

static void es_run_slice(int tid) {
    es_cpu_job_t* j = &g_pool.job;
    int nt = g_pool.n_threads;
    int32_t chunk = (j->out_d + nt - 1) / nt;
    int32_t r0 = tid * chunk;
    if (r0 < j->out_d) {
        int32_t r1 = r0 + chunk;
        if (r1 > j->out_d) r1 = j->out_d;
        uint64_t fp_saved = es_cpu_ftz_daz_enter();
        if (j->op == 0) {
            es_bf16_gemv_range(j->w, j->x, j->x_bf16, j->out, r0, r1, j->in_d);
        } else {
            es_bf16_argmax_range(j->w, j->x, j->x_bf16, r0, r1, j->in_d,
                                 &j->argmax_slots[tid].best_idx, &j->argmax_slots[tid].best_val);
        }
        es_cpu_ftz_daz_leave(fp_saved);
    } else if (j->op == 1) {
        j->argmax_slots[tid].best_idx = 0;
        j->argmax_slots[tid].best_val = -INFINITY;
    }
}

static inline void es_cpu_pause(void) {
#if defined(__x86_64__)
#if defined(__TINYC__)
    __asm__ __volatile__("pause");
#else
    __builtin_ia32_pause();
#endif
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

static void* es_worker_main(void* arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_pool.gen, memory_order_acquire);
        if (cur == seen) {
            for (int sp = 0; sp < 2000; ++sp) {
                cur = atomic_load_explicit(&g_pool.gen, memory_order_acquire);
                if (cur != seen) break;
                es_cpu_pause();
            }
            if (cur == seen) {
                pthread_mutex_lock(&g_pool.mu);
                atomic_fetch_add_explicit(&g_pool.sleeping_workers, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_pool.gen, memory_order_seq_cst)) == seen) {
                    pthread_cond_wait(&g_pool.cv, &g_pool.mu);
                }
                atomic_fetch_sub_explicit(&g_pool.sleeping_workers, 1, memory_order_relaxed);
                pthread_mutex_unlock(&g_pool.mu);
            }
        }
        seen = cur;
        es_run_slice(tid);
        atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
    }
    return NULL;
}

static void es_pool_init(void) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = (ncpu > ES_CPU_MAX_THREADS) ? ES_CPU_MAX_THREADS : (ncpu < 1 ? 1 : (int)ncpu);
    g_pool.n_threads = nt;
    atomic_init(&g_pool.gen, 0);
    atomic_init(&g_pool.done_count, 0);
    atomic_init(&g_pool.sleeping_workers, 0);
    for (int t = 1; t < nt; ++t) {
        if (pthread_create(&g_pool.threads[t], NULL, es_worker_main, (void*)(intptr_t)t) != 0) {
            g_pool.n_threads = t;
            break;
        }
    }
    g_pool.initialized = 1;
}

static void es_pool_ensure(void) {
    pthread_once(&g_pool_once, es_pool_init);
}

static void es_pool_dispatch(void) {
    int workers = g_pool.n_threads - 1;
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_pool.sleeping_workers, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        if (atomic_load_explicit(&g_pool.sleeping_workers, memory_order_relaxed) > 0) {
            pthread_cond_broadcast(&g_pool.cv);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
    es_run_slice(0);
    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < workers) {
        es_cpu_pause();
    }
}

void es_cpu_bf16_gemv(const uint16_t* w, const float* x, float* out, int32_t out_d, int32_t in_d) {
    if (!w || !x || !out || out_d <= 0 || in_d <= 0) return;
    uint16_t x_bf16_buf[8192];
    const uint16_t* x_bf16 = NULL;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (in_d <= 8192) {
        es_f32_to_bf16_vec(x, x_bf16_buf, in_d);
        x_bf16 = x_bf16_buf;
    }
#else
    (void)x_bf16_buf;
#endif
    if (out_d < 256) {
        uint64_t fp_saved = es_cpu_ftz_daz_enter();
        es_bf16_gemv_range(w, x, x_bf16, out, 0, out_d, in_d);
        es_cpu_ftz_daz_leave(fp_saved);
        return;
    }
    es_pool_ensure();
    pthread_mutex_lock(&g_pool.dispatch_mu);
    g_pool.job.op = 0;
    g_pool.job.w = w;
    g_pool.job.x = x;
    g_pool.job.x_bf16 = x_bf16;
    g_pool.job.out = out;
    g_pool.job.out_d = out_d;
    g_pool.job.in_d = in_d;
    es_pool_dispatch();
    pthread_mutex_unlock(&g_pool.dispatch_mu);
}

int32_t es_cpu_bf16_argmax(const uint16_t* w, const float* x, int32_t out_d, int32_t in_d) {
    if (!w || !x || out_d <= 0 || in_d <= 0) return 0;
    uint16_t x_bf16_buf[8192];
    const uint16_t* x_bf16 = NULL;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (in_d <= 8192) {
        es_f32_to_bf16_vec(x, x_bf16_buf, in_d);
        x_bf16 = x_bf16_buf;
    }
#else
    (void)x_bf16_buf;
#endif
    es_pool_ensure();
    pthread_mutex_lock(&g_pool.dispatch_mu);
    g_pool.job.op = 1;
    g_pool.job.w = w;
    g_pool.job.x = x;
    g_pool.job.x_bf16 = x_bf16;
    g_pool.job.out = NULL;
    g_pool.job.out_d = out_d;
    g_pool.job.in_d = in_d;
    es_pool_dispatch();
    int32_t best_i = g_pool.job.argmax_slots[0].best_idx;
    float best_v = g_pool.job.argmax_slots[0].best_val;
    for (int t = 1; t < g_pool.n_threads; ++t) {
        float v = g_pool.job.argmax_slots[t].best_val;
        if (!isnan(v) && v > best_v) {
            best_v = v;
            best_i = g_pool.job.argmax_slots[t].best_idx;
        }
    }
    pthread_mutex_unlock(&g_pool.dispatch_mu);
    return best_i;
}

/*
 * Table-seeded fast inverse square root (Ken Turkowski, Graphics Gems V, 1995, Ch. I.2).
 * 128-entry IEEE-754 seed table indexed by (unbiased_exp & 1) << 6 | top_6_mantissa_bits,
 * followed by 2 Newton-Raphson refinement iterations y = y * (1.5 - 0.5 * x * y * y).
 */
static const uint32_t es_invsqrt_seed_tbl[128] = {
    0x3F7F017Eu, 0x3F7D0D3Eu, 0x3F7B2452u, 0x3F79464Eu, 0x3F7772CBu, 0x3F75A969u, 0x3F73E9CBu, 0x3F723399u,
    0x3F708681u, 0x3F6EE232u, 0x3F6D4660u, 0x3F6BB2C5u, 0x3F6A271Au, 0x3F68A31Du, 0x3F672691u, 0x3F65B139u,
    0x3F6442DBu, 0x3F62DB41u, 0x3F617A36u, 0x3F601F87u, 0x3F5ECB04u, 0x3F5D7C7Fu, 0x3F5C33CCu, 0x3F5AF0BFu,
    0x3F59B330u, 0x3F587AF7u, 0x3F5747EEu, 0x3F5619F2u, 0x3F54F0DFu, 0x3F53CC93u, 0x3F52ACEEu, 0x3F5191D1u,
    0x3F507B1Du, 0x3F4F68B6u, 0x3F4E5A7Fu, 0x3F4D505Eu, 0x3F4C4A38u, 0x3F4B47F4u, 0x3F4A497Au, 0x3F494EB3u,
    0x3F485787u, 0x3F4763E2u, 0x3F4673ACu, 0x3F4586D3u, 0x3F449D42u, 0x3F43B6E6u, 0x3F42D3ADu, 0x3F41F383u,
    0x3F411659u, 0x3F403C1Cu, 0x3F3F64BDu, 0x3F3E902Cu, 0x3F3DBE58u, 0x3F3CEF34u, 0x3F3C22B1u, 0x3F3B58C0u,
    0x3F3A9154u, 0x3F39CC60u, 0x3F3909D6u, 0x3F3849AAu, 0x3F378BD0u, 0x3F36D03Du, 0x3F3616E4u, 0x3F355FBAu,
    0x3F3450FCu, 0x3F32EF41u, 0x3F319589u, 0x3F304387u, 0x3F2EF8F2u, 0x3F2DB587u, 0x3F2C7904u, 0x3F2B432Au,
    0x3F2A13C0u, 0x3F28EA8Cu, 0x3F27C759u, 0x3F26A9F4u, 0x3F25922Cu, 0x3F247FD3u, 0x3F2372BDu, 0x3F226ABEu,
    0x3F2167AFu, 0x3F206968u, 0x3F1F6FC4u, 0x3F1E7AA0u, 0x3F1D89D9u, 0x3F1C9D4Eu, 0x3F1BB4E1u, 0x3F1AD073u,
    0x3F19EFE6u, 0x3F191320u, 0x3F183A05u, 0x3F17647Cu, 0x3F16926Cu, 0x3F15C3BCu, 0x3F14F857u, 0x3F143026u,
    0x3F136B13u, 0x3F12A90Bu, 0x3F11E9F9u, 0x3F112DCAu, 0x3F10746Du, 0x3F0FBDCEu, 0x3F0F09DDu, 0x3F0E5889u,
    0x3F0DA9C2u, 0x3F0CFD79u, 0x3F0C539Fu, 0x3F0BAC25u, 0x3F0B06FDu, 0x3F0A641Au, 0x3F09C36Du, 0x3F0924ECu,
    0x3F088889u, 0x3F07EE37u, 0x3F0755EDu, 0x3F06BF9Eu, 0x3F062B40u, 0x3F0598C7u, 0x3F05082Au, 0x3F04795Fu,
    0x3F03EC5Cu, 0x3F036117u, 0x3F02D788u, 0x3F024FA6u, 0x3F01C967u, 0x3F0144C4u, 0x3F00C1B4u, 0x3F004030u,
};

float es_cpu_fast_invsqrt_f32(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t exp_bits = bits & 0x7F800000u;
    if (exp_bits == 0x7F800000u) {
        return 0.0f; /* +Inf */
    }
    float rescale = 1.0f;
    if (exp_bits <= (1u << 23)) {
        /* Pre-scale subnormals and exp==1 normals by 2^24 so x and 0.5*x stay normal. */
        x *= 16777216.0f;
        rescale = 4096.0f;
        memcpy(&bits, &x, sizeof(bits));
        exp_bits = bits & 0x7F800000u;
    }
    int32_t exp_unbiased = (int32_t)(exp_bits >> 23) - 127;
    int32_t r = exp_unbiased & 1;
    int32_t k = (exp_unbiased - r) / 2;
    uint32_t mant_hi = (bits >> 17) & 0x3Fu;
    uint32_t seed_bits = es_invsqrt_seed_tbl[((uint32_t)r << 6) | mant_hi] - ((uint32_t)k << 23);
    float y;
    memcpy(&y, &seed_bits, sizeof(y));
    float half_x = 0.5f * x;
    y = y * (1.5f - (half_x * y) * y);
    y = y * (1.5f - (half_x * y) * y);
    return y * rescale;
}
