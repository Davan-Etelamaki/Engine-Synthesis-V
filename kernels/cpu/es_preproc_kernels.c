#include "es_preproc_kernels.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__) && !defined(__TINYC__)
#include <immintrin.h>
#define ES_PP_USE_AVX2 1
#elif defined(__ARM_NEON) && !defined(__TINYC__)
#include <arm_neon.h>
#define ES_PP_USE_NEON 1
#endif

#define ES_PP_MAX_THREADS 16
#define ES_PP_KC 256

#if defined(__TINYC__)
#define ES_PP_ALIGN64 __attribute__((aligned(64)))
#else
#define ES_PP_ALIGN64 _Alignas(64)
#endif

typedef void (*es_pp_slice_fn)(int tid, int nt, const void* ctx);

typedef struct {
    int n_threads;
    int initialized;
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    pthread_t threads[ES_PP_MAX_THREADS];
    ES_PP_ALIGN64 _Atomic uint64_t gen;
    ES_PP_ALIGN64 _Atomic int done_count;
    ES_PP_ALIGN64 _Atomic int sleeping_workers;
    es_pp_slice_fn cur_fn;
    const void* cur_ctx;
    int active_threads;
} es_pp_pool_t;

static es_pp_pool_t g_pp_pool = {
    .n_threads = 1,
    .initialized = 0,
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_cv = PTHREAD_COND_INITIALIZER,
};

static inline void es_pp_cpu_pause(void) {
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

static void* es_pp_worker_main(void* arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_pp_pool.gen, memory_order_acquire);
        if (cur == seen) {
            for (int sp = 0; sp < 2000; ++sp) {
                cur = atomic_load_explicit(&g_pp_pool.gen, memory_order_acquire);
                if (cur != seen) break;
                es_pp_cpu_pause();
            }
            if (cur == seen) {
                pthread_mutex_lock(&g_pp_pool.wake_mu);
                atomic_fetch_add_explicit(&g_pp_pool.sleeping_workers, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_pp_pool.gen, memory_order_seq_cst)) == seen) {
                    pthread_cond_wait(&g_pp_pool.wake_cv, &g_pp_pool.wake_mu);
                }
                atomic_fetch_sub_explicit(&g_pp_pool.sleeping_workers, 1, memory_order_relaxed);
                pthread_mutex_unlock(&g_pp_pool.wake_mu);
            }
        }
        seen = cur;
        int nt = g_pp_pool.active_threads;
        if (tid < nt && g_pp_pool.cur_fn != NULL) {
            g_pp_pool.cur_fn(tid, nt, g_pp_pool.cur_ctx);
        }
        atomic_fetch_add_explicit(&g_pp_pool.done_count, 1, memory_order_release);
    }
    return NULL;
}

static void es_pp_pool_ensure_locked(void) {
    if (g_pp_pool.initialized) return;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = (ncpu > ES_PP_MAX_THREADS) ? ES_PP_MAX_THREADS : (ncpu < 1 ? 1 : (int)ncpu);
    g_pp_pool.n_threads = nt;
    atomic_init(&g_pp_pool.gen, 0);
    atomic_init(&g_pp_pool.done_count, 0);
    atomic_init(&g_pp_pool.sleeping_workers, 0);
    for (int t = 1; t < nt; ++t) {
        if (pthread_create(&g_pp_pool.threads[t], NULL, es_pp_worker_main, (void*)(intptr_t)t) != 0) {
            g_pp_pool.n_threads = t;
            break;
        }
    }
    g_pp_pool.initialized = 1;
}

static void es_pp_parallel_for(int want_threads, es_pp_slice_fn fn, const void* ctx) {
    if (want_threads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    pthread_mutex_lock(&g_pp_pool.dispatch_mu);
    es_pp_pool_ensure_locked();
    int nt = g_pp_pool.n_threads;
    if (want_threads < nt) nt = want_threads;
    if (nt <= 1) {
        pthread_mutex_unlock(&g_pp_pool.dispatch_mu);
        fn(0, 1, ctx);
        return;
    }
    int workers = g_pp_pool.n_threads - 1;
    g_pp_pool.cur_fn = fn;
    g_pp_pool.cur_ctx = ctx;
    g_pp_pool.active_threads = nt;
    atomic_store_explicit(&g_pp_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pp_pool.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_pp_pool.sleeping_workers, memory_order_acquire) > 0) {
        pthread_mutex_lock(&g_pp_pool.wake_mu);
        if (atomic_load_explicit(&g_pp_pool.sleeping_workers, memory_order_relaxed) > 0) {
            pthread_cond_broadcast(&g_pp_pool.wake_cv);
        }
        pthread_mutex_unlock(&g_pp_pool.wake_mu);
    }
    fn(0, nt, ctx);
    while (atomic_load_explicit(&g_pp_pool.done_count, memory_order_acquire) < workers) {
        es_pp_cpu_pause();
    }
    pthread_mutex_unlock(&g_pp_pool.dispatch_mu);
}

/* =========================================================================
 * Portable SGEMM microkernels (AVX2+FMA / NEON / scalar 4x4)
 * Computes C[mr, nr] += A[mr, kc] @ Bp[kc, NR_MAX] (Bp packed row-major by NR_MAX).
 * ========================================================================= */

#if defined(ES_PP_USE_AVX2)
#define ES_PP_MR 6
#define ES_PP_NR 16

static void es_pp_microkernel_6x16(
    int32_t kc,
    const float* a, int32_t lda,
    const float* bp,
    float* c, int32_t ldc,
    int first_k) {
    const float* a0 = a;
    const float* a1 = a + lda;
    const float* a2 = a + (int64_t)2 * lda;
    const float* a3 = a + (int64_t)3 * lda;
    const float* a4 = a + (int64_t)4 * lda;
    const float* a5 = a + (int64_t)5 * lda;
    float* c0 = c;
    float* c1 = c + ldc;
    float* c2 = c + (int64_t)2 * ldc;
    float* c3 = c + (int64_t)3 * ldc;
    float* c4 = c + (int64_t)4 * ldc;
    float* c5 = c + (int64_t)5 * ldc;

    __m256 r00, r01, r10, r11, r20, r21, r30, r31, r40, r41, r50, r51;
    if (first_k) {
        r00 = _mm256_setzero_ps(); r01 = _mm256_setzero_ps();
        r10 = _mm256_setzero_ps(); r11 = _mm256_setzero_ps();
        r20 = _mm256_setzero_ps(); r21 = _mm256_setzero_ps();
        r30 = _mm256_setzero_ps(); r31 = _mm256_setzero_ps();
        r40 = _mm256_setzero_ps(); r41 = _mm256_setzero_ps();
        r50 = _mm256_setzero_ps(); r51 = _mm256_setzero_ps();
    } else {
        r00 = _mm256_loadu_ps(c0); r01 = _mm256_loadu_ps(c0 + 8);
        r10 = _mm256_loadu_ps(c1); r11 = _mm256_loadu_ps(c1 + 8);
        r20 = _mm256_loadu_ps(c2); r21 = _mm256_loadu_ps(c2 + 8);
        r30 = _mm256_loadu_ps(c3); r31 = _mm256_loadu_ps(c3 + 8);
        r40 = _mm256_loadu_ps(c4); r41 = _mm256_loadu_ps(c4 + 8);
        r50 = _mm256_loadu_ps(c5); r51 = _mm256_loadu_ps(c5 + 8);
    }

    for (int32_t k = 0; k < kc; ++k) {
        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        bp += 16;
        __m256 av;
        av = _mm256_broadcast_ss(a0 + k); r00 = _mm256_fmadd_ps(av, b0, r00); r01 = _mm256_fmadd_ps(av, b1, r01);
        av = _mm256_broadcast_ss(a1 + k); r10 = _mm256_fmadd_ps(av, b0, r10); r11 = _mm256_fmadd_ps(av, b1, r11);
        av = _mm256_broadcast_ss(a2 + k); r20 = _mm256_fmadd_ps(av, b0, r20); r21 = _mm256_fmadd_ps(av, b1, r21);
        av = _mm256_broadcast_ss(a3 + k); r30 = _mm256_fmadd_ps(av, b0, r30); r31 = _mm256_fmadd_ps(av, b1, r31);
        av = _mm256_broadcast_ss(a4 + k); r40 = _mm256_fmadd_ps(av, b0, r40); r41 = _mm256_fmadd_ps(av, b1, r41);
        av = _mm256_broadcast_ss(a5 + k); r50 = _mm256_fmadd_ps(av, b0, r50); r51 = _mm256_fmadd_ps(av, b1, r51);
    }

    _mm256_storeu_ps(c0, r00); _mm256_storeu_ps(c0 + 8, r01);
    _mm256_storeu_ps(c1, r10); _mm256_storeu_ps(c1 + 8, r11);
    _mm256_storeu_ps(c2, r20); _mm256_storeu_ps(c2 + 8, r21);
    _mm256_storeu_ps(c3, r30); _mm256_storeu_ps(c3 + 8, r31);
    _mm256_storeu_ps(c4, r40); _mm256_storeu_ps(c4 + 8, r41);
    _mm256_storeu_ps(c5, r50); _mm256_storeu_ps(c5 + 8, r51);
}

#elif defined(ES_PP_USE_NEON)
#define ES_PP_MR 4
#define ES_PP_NR 8

static void es_pp_microkernel_4x8(
    int32_t kc,
    const float* a, int32_t lda,
    const float* bp,
    float* c, int32_t ldc,
    int first_k) {
    const float* a0 = a;
    const float* a1 = a + lda;
    const float* a2 = a + (int64_t)2 * lda;
    const float* a3 = a + (int64_t)3 * lda;
    float* c0 = c;
    float* c1 = c + ldc;
    float* c2 = c + (int64_t)2 * ldc;
    float* c3 = c + (int64_t)3 * ldc;

    float32x4_t r00, r01, r10, r11, r20, r21, r30, r31;
    if (first_k) {
        r00 = vdupq_n_f32(0.0f); r01 = vdupq_n_f32(0.0f);
        r10 = vdupq_n_f32(0.0f); r11 = vdupq_n_f32(0.0f);
        r20 = vdupq_n_f32(0.0f); r21 = vdupq_n_f32(0.0f);
        r30 = vdupq_n_f32(0.0f); r31 = vdupq_n_f32(0.0f);
    } else {
        r00 = vld1q_f32(c0); r01 = vld1q_f32(c0 + 4);
        r10 = vld1q_f32(c1); r11 = vld1q_f32(c1 + 4);
        r20 = vld1q_f32(c2); r21 = vld1q_f32(c2 + 4);
        r30 = vld1q_f32(c3); r31 = vld1q_f32(c3 + 4);
    }

    for (int32_t k = 0; k < kc; ++k) {
        float32x4_t b0 = vld1q_f32(bp);
        float32x4_t b1 = vld1q_f32(bp + 4);
        bp += 8;
        r00 = vfmaq_n_f32(r00, b0, a0[k]); r01 = vfmaq_n_f32(r01, b1, a0[k]);
        r10 = vfmaq_n_f32(r10, b0, a1[k]); r11 = vfmaq_n_f32(r11, b1, a1[k]);
        r20 = vfmaq_n_f32(r20, b0, a2[k]); r21 = vfmaq_n_f32(r21, b1, a2[k]);
        r30 = vfmaq_n_f32(r30, b0, a3[k]); r31 = vfmaq_n_f32(r31, b1, a3[k]);
    }

    vst1q_f32(c0, r00); vst1q_f32(c0 + 4, r01);
    vst1q_f32(c1, r10); vst1q_f32(c1 + 4, r11);
    vst1q_f32(c2, r20); vst1q_f32(c2 + 4, r21);
    vst1q_f32(c3, r30); vst1q_f32(c3 + 4, r31);
}

#else
#define ES_PP_MR 4
#define ES_PP_NR 4

static void es_pp_microkernel_4x4(
    int32_t kc,
    const float* a, int32_t lda,
    const float* bp,
    float* c, int32_t ldc,
    int first_k) {
    const float* a0 = a;
    const float* a1 = a + lda;
    const float* a2 = a + (int64_t)2 * lda;
    const float* a3 = a + (int64_t)3 * lda;
    float* c0 = c;
    float* c1 = c + ldc;
    float* c2 = c + (int64_t)2 * ldc;
    float* c3 = c + (int64_t)3 * ldc;

    float r00 = first_k ? 0.0f : c0[0], r01 = first_k ? 0.0f : c0[1], r02 = first_k ? 0.0f : c0[2], r03 = first_k ? 0.0f : c0[3];
    float r10 = first_k ? 0.0f : c1[0], r11 = first_k ? 0.0f : c1[1], r12 = first_k ? 0.0f : c1[2], r13 = first_k ? 0.0f : c1[3];
    float r20 = first_k ? 0.0f : c2[0], r21 = first_k ? 0.0f : c2[1], r22 = first_k ? 0.0f : c2[2], r23 = first_k ? 0.0f : c2[3];
    float r30 = first_k ? 0.0f : c3[0], r31 = first_k ? 0.0f : c3[1], r32 = first_k ? 0.0f : c3[2], r33 = first_k ? 0.0f : c3[3];

    for (int32_t k = 0; k < kc; ++k) {
        float b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
        bp += 4;
        float av0 = a0[k], av1 = a1[k], av2 = a2[k], av3 = a3[k];
        r00 += av0 * b0; r01 += av0 * b1; r02 += av0 * b2; r03 += av0 * b3;
        r10 += av1 * b0; r11 += av1 * b1; r12 += av1 * b2; r13 += av1 * b3;
        r20 += av2 * b0; r21 += av2 * b1; r22 += av2 * b2; r23 += av2 * b3;
        r30 += av3 * b0; r31 += av3 * b1; r32 += av3 * b2; r33 += av3 * b3;
    }

    c0[0] = r00; c0[1] = r01; c0[2] = r02; c0[3] = r03;
    c1[0] = r10; c1[1] = r11; c1[2] = r12; c1[3] = r13;
    c2[0] = r20; c2[1] = r21; c2[2] = r22; c2[3] = r23;
    c3[0] = r30; c3[1] = r31; c3[2] = r32; c3[3] = r33;
}
#endif

static void es_pp_microkernel_edge(
    int32_t mr, int32_t nr, int32_t kc,
    const float* a, int32_t lda,
    const float* bp,
    float* c, int32_t ldc,
    int first_k) {
    float tmp[ES_PP_MR][ES_PP_NR];
    for (int32_t i = 0; i < mr; ++i) {
        for (int32_t j = 0; j < nr; ++j) {
            tmp[i][j] = first_k ? 0.0f : c[(int64_t)i * ldc + j];
        }
    }
    for (int32_t k = 0; k < kc; ++k) {
        const float* bk = bp + (int64_t)k * ES_PP_NR;
        for (int32_t i = 0; i < mr; ++i) {
            float av = a[(int64_t)i * lda + k];
            for (int32_t j = 0; j < nr; ++j) {
                tmp[i][j] += av * bk[j];
            }
        }
    }
    for (int32_t i = 0; i < mr; ++i) {
        for (int32_t j = 0; j < nr; ++j) {
            c[(int64_t)i * ldc + j] = tmp[i][j];
        }
    }
}

static void es_pp_pack_b_panel(
    const float* b, int32_t ldb, int b_trans,
    int32_t k0, int32_t kc,
    int32_t j0, int32_t nr,
    float* bp) {
    if (!b_trans) {
        for (int32_t k = 0; k < kc; ++k) {
            const float* src = b + (int64_t)(k0 + k) * ldb + j0;
            float* dst = bp + (int64_t)k * ES_PP_NR;
            int32_t j = 0;
            for (; j < nr; ++j) dst[j] = src[j];
            for (; j < ES_PP_NR; ++j) dst[j] = 0.0f;
        }
    } else {
        for (int32_t k = 0; k < kc; ++k) {
            float* dst = bp + (int64_t)k * ES_PP_NR;
            int32_t j = 0;
            for (; j < nr; ++j) dst[j] = b[(int64_t)(j0 + j) * ldb + (k0 + k)];
            for (; j < ES_PP_NR; ++j) dst[j] = 0.0f;
        }
    }
}

typedef struct {
    int32_t m;
    int32_t n;
    int32_t k;
    const float* a;
    int32_t lda;
    const float* b;
    int32_t ldb;
    int b_trans;
    float* c;
    int32_t ldc;
    const float* bias;
    int bias_mode; /* 0=none, 1=per_row_m, 2=per_col_n */
    int split_m;   /* 1=split along M, 0=split along N */
} es_pp_sgemm_ctx_t;

static void es_pp_sgemm_worker(int tid, int nt, const void* vctx) {
    const es_pp_sgemm_ctx_t* ctx = (const es_pp_sgemm_ctx_t*)vctx;
    int32_t m0 = 0, m1 = ctx->m;
    int32_t n0 = 0, n1 = ctx->n;

    if (ctx->split_m) {
        int32_t m_blocks = (ctx->m + ES_PP_MR - 1) / ES_PP_MR;
        int32_t b0 = (int32_t)(((int64_t)m_blocks * tid) / nt);
        int32_t b1 = (int32_t)(((int64_t)m_blocks * (tid + 1)) / nt);
        m0 = b0 * ES_PP_MR;
        m1 = b1 * ES_PP_MR;
        if (m1 > ctx->m) m1 = ctx->m;
    } else {
        int32_t n_blocks = (ctx->n + ES_PP_NR - 1) / ES_PP_NR;
        int32_t b0 = (int32_t)(((int64_t)n_blocks * tid) / nt);
        int32_t b1 = (int32_t)(((int64_t)n_blocks * (tid + 1)) / nt);
        n0 = b0 * ES_PP_NR;
        n1 = b1 * ES_PP_NR;
        if (n1 > ctx->n) n1 = ctx->n;
    }
    if (m0 >= m1 || n0 >= n1) return;

    float bp[ES_PP_KC * ES_PP_NR];

    for (int32_t k0 = 0; k0 < ctx->k; k0 += ES_PP_KC) {
        int32_t kc = (k0 + ES_PP_KC <= ctx->k) ? ES_PP_KC : (ctx->k - k0);
        int first_k = (k0 == 0);
        for (int32_t j = n0; j < n1; j += ES_PP_NR) {
            int32_t nr = (j + ES_PP_NR <= n1) ? ES_PP_NR : (n1 - j);
            es_pp_pack_b_panel(ctx->b, ctx->ldb, ctx->b_trans, k0, kc, j, nr, bp);
            int32_t i = m0;
            if (nr == ES_PP_NR) {
                for (; i + ES_PP_MR <= m1; i += ES_PP_MR) {
                    const float* ap = ctx->a + (int64_t)i * ctx->lda + k0;
                    float* cp = ctx->c + (int64_t)i * ctx->ldc + j;
#if defined(ES_PP_USE_AVX2)
                    es_pp_microkernel_6x16(kc, ap, ctx->lda, bp, cp, ctx->ldc, first_k);
#elif defined(ES_PP_USE_NEON)
                    es_pp_microkernel_4x8(kc, ap, ctx->lda, bp, cp, ctx->ldc, first_k);
#else
                    es_pp_microkernel_4x4(kc, ap, ctx->lda, bp, cp, ctx->ldc, first_k);
#endif
                }
            }
            for (; i < m1; i += ES_PP_MR) {
                int32_t mr = (i + ES_PP_MR <= m1) ? ES_PP_MR : (m1 - i);
                const float* ap = ctx->a + (int64_t)i * ctx->lda + k0;
                float* cp = ctx->c + (int64_t)i * ctx->ldc + j;
                es_pp_microkernel_edge(mr, nr, kc, ap, ctx->lda, bp, cp, ctx->ldc, first_k);
            }
        }
    }

    if (ctx->bias != NULL) {
        if (ctx->bias_mode == 1) {
            for (int32_t i = m0; i < m1; ++i) {
                float bv = ctx->bias[i];
                float* cp = ctx->c + (int64_t)i * ctx->ldc + n0;
                int32_t len = n1 - n0;
                for (int32_t j = 0; j < len; ++j) cp[j] += bv;
            }
        } else if (ctx->bias_mode == 2) {
            for (int32_t i = m0; i < m1; ++i) {
                float* cp = ctx->c + (int64_t)i * ctx->ldc;
                for (int32_t j = n0; j < n1; ++j) cp[j] += ctx->bias[j];
            }
        }
    }
}

static void es_pp_sgemm(
    int32_t m, int32_t n, int32_t k,
    const float* a, int32_t lda,
    const float* b, int32_t ldb, int b_trans,
    float* c, int32_t ldc,
    const float* bias, int bias_mode) {
    int64_t ops = (int64_t)m * (int64_t)n * (int64_t)k;
    int32_t m_blocks = (m + ES_PP_MR - 1) / ES_PP_MR;
    int32_t n_blocks = (n + ES_PP_NR - 1) / ES_PP_NR;
    int split_m = (m_blocks >= n_blocks) ? 1 : 0;
    int max_blocks = split_m ? m_blocks : n_blocks;
    int want_threads = (ops < 16384) ? 1 : max_blocks;
    if (want_threads > ES_PP_MAX_THREADS) want_threads = ES_PP_MAX_THREADS;

    es_pp_sgemm_ctx_t ctx = {
        .m = m, .n = n, .k = k,
        .a = a, .lda = lda,
        .b = b, .ldb = ldb, .b_trans = b_trans,
        .c = c, .ldc = ldc,
        .bias = bias, .bias_mode = bias_mode,
        .split_m = split_m,
    };
    es_pp_parallel_for(want_threads, es_pp_sgemm_worker, &ctx);
}

int32_t es_preproc_linear_f32(
    const float* x, int32_t rows, int32_t in_dim,
    const float* w, const float* bias, int32_t out_dim,
    float* out) {
    if (!x || !w || !out || rows <= 0 || in_dim <= 0 || out_dim <= 0) {
        return -1;
    }
    es_pp_sgemm(rows, out_dim, in_dim, x, in_dim, w, in_dim, 1, out, out_dim,
                bias, bias ? 2 : 0);
    return 0;
}

/* =========================================================================
 * Depthwise 2D convolution (groups == c_in == c_out)
 * ========================================================================= */

typedef struct {
    const float* x;
    const float* weight;
    const float* bias;
    float* out;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t oh;
    int32_t ow;
    int32_t kh;
    int32_t kw;
    int32_t stride;
    int32_t pad;
} es_pp_dw_ctx_t;

static void es_pp_dw_worker(int tid, int nt, const void* vctx) {
    const es_pp_dw_ctx_t* ctx = (const es_pp_dw_ctx_t*)vctx;
    int32_t c0 = (int32_t)(((int64_t)ctx->c * tid) / nt);
    int32_t c1 = (int32_t)(((int64_t)ctx->c * (tid + 1)) / nt);
    int64_t in_hw = (int64_t)ctx->h * ctx->w;
    int64_t out_hw = (int64_t)ctx->oh * ctx->ow;
    int32_t ksz = ctx->kh * ctx->kw;

    for (int32_t ch = c0; ch < c1; ++ch) {
        const float* xc = ctx->x + (int64_t)ch * in_hw;
        const float* wc = ctx->weight + (int64_t)ch * ksz;
        float* oc = ctx->out + (int64_t)ch * out_hw;
        float bv = ctx->bias ? ctx->bias[ch] : 0.0f;
        for (int32_t oy = 0; oy < ctx->oh; ++oy) {
            int32_t iy0 = oy * ctx->stride - ctx->pad;
            for (int32_t ox = 0; ox < ctx->ow; ++ox) {
                int32_t ix0 = ox * ctx->stride - ctx->pad;
                float acc = bv;
                for (int32_t ky = 0; ky < ctx->kh; ++ky) {
                    int32_t iy = iy0 + ky;
                    if (iy < 0 || iy >= ctx->h) continue;
                    const float* xrow = xc + (int64_t)iy * ctx->w;
                    const float* wrow = wc + (int64_t)ky * ctx->kw;
                    for (int32_t kx = 0; kx < ctx->kw; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (ix >= 0 && ix < ctx->w) {
                            acc += xrow[ix] * wrow[kx];
                        }
                    }
                }
                oc[(int64_t)oy * ctx->ow + ox] = acc;
            }
        }
    }
}

/* =========================================================================
 * Tiled im2col + SGEMM 2D convolution
 * ========================================================================= */

typedef struct {
    const float* x_g;
    float* col_buf;
    int32_t in_g;
    int32_t h;
    int32_t w;
    int32_t oh;
    int32_t ow;
    int32_t kh;
    int32_t kw;
    int32_t stride;
    int32_t pad;
    int32_t col0;
    int32_t nc;
} es_pp_im2col_ctx_t;

static void es_pp_im2col_worker(int tid, int nt, const void* vctx) {
    const es_pp_im2col_ctx_t* ctx = (const es_pp_im2col_ctx_t*)vctx;
    int32_t total_k = ctx->in_g * ctx->kh * ctx->kw;
    int32_t k0 = (int32_t)(((int64_t)total_k * tid) / nt);
    int32_t k1 = (int32_t)(((int64_t)total_k * (tid + 1)) / nt);
    int64_t in_hw = (int64_t)ctx->h * ctx->w;
    int32_t ksz = ctx->kh * ctx->kw;

    for (int32_t k = k0; k < k1; ++k) {
        int32_t ic = k / ksz;
        int32_t rem = k % ksz;
        int32_t ky = rem / ctx->kw;
        int32_t kx = rem % ctx->kw;
        const float* x_ic = ctx->x_g + (int64_t)ic * in_hw;
        float* dst = ctx->col_buf + (int64_t)k * ctx->nc;
        for (int32_t j = 0; j < ctx->nc; ++j) {
            int32_t p = ctx->col0 + j;
            int32_t oy = p / ctx->ow;
            int32_t ox = p % ctx->ow;
            int32_t iy = oy * ctx->stride - ctx->pad + ky;
            int32_t ix = ox * ctx->stride - ctx->pad + kx;
            dst[j] = (iy >= 0 && iy < ctx->h && ix >= 0 && ix < ctx->w)
                         ? x_ic[(int64_t)iy * ctx->w + ix]
                         : 0.0f;
        }
    }
}

int32_t es_preproc_conv2d_nchw_f32(
    const float* x, int32_t c_in, int32_t h, int32_t w,
    const float* weight, const float* bias, int32_t c_out,
    int32_t kh, int32_t kw, int32_t stride, int32_t pad, int32_t groups,
    float* out) {
    if (!x || !weight || !out || c_in <= 0 || h <= 0 || w <= 0 || c_out <= 0
        || kh <= 0 || kw <= 0 || stride <= 0 || pad < 0 || groups <= 0
        || (c_in % groups) != 0 || (c_out % groups) != 0) {
        return -1;
    }
    int64_t nh = (int64_t)h + 2 * (int64_t)pad - (int64_t)kh;
    int64_t nw = (int64_t)w + 2 * (int64_t)pad - (int64_t)kw;
    if (nh < 0 || nw < 0) return -1;
    int64_t oh64 = nh / stride + 1;
    int64_t ow64 = nw / stride + 1;
    int64_t out_hw64 = oh64 * ow64;
    if (oh64 > INT32_MAX || ow64 > INT32_MAX || out_hw64 > INT32_MAX) return -1;
    int32_t oh = (int32_t)oh64;
    int32_t ow = (int32_t)ow64;
    int32_t in_g = c_in / groups;
    int32_t out_g = c_out / groups;
    int32_t out_hw = (int32_t)out_hw64;

    if (groups == c_in && groups == c_out && !(kh == 1 && kw == 1 && stride == 1 && pad == 0)) {
        es_pp_dw_ctx_t ctx = {
            .x = x, .weight = weight, .bias = bias, .out = out,
            .c = c_out, .h = h, .w = w, .oh = oh, .ow = ow,
            .kh = kh, .kw = kw, .stride = stride, .pad = pad,
        };
        int want = ((int64_t)c_out * out_hw * kh * kw < 16384) ? 1 : c_out;
        if (want > ES_PP_MAX_THREADS) want = ES_PP_MAX_THREADS;
        es_pp_parallel_for(want, es_pp_dw_worker, &ctx);
        return 0;
    }

    if (kh == 1 && kw == 1 && stride == 1 && pad == 0) {
        int64_t in_hw = (int64_t)h * w;
        for (int32_t g = 0; g < groups; ++g) {
            const float* wg = weight + (int64_t)g * out_g * in_g;
            const float* xg = x + (int64_t)g * in_g * in_hw;
            float* og = out + (int64_t)g * out_g * out_hw;
            const float* bg = bias ? (bias + (int64_t)g * out_g) : NULL;
            es_pp_sgemm(out_g, out_hw, in_g, wg, in_g, xg, out_hw, 0, og, out_hw,
                        bg, bg ? 1 : 0);
        }
        return 0;
    }

    int64_t ksz64 = (int64_t)kh * (int64_t)kw;
    if (ksz64 <= 0 || ksz64 > INT32_MAX) return -1;
    int64_t k_dim64 = (int64_t)in_g * ksz64;
    if (k_dim64 <= 0 || k_dim64 > INT32_MAX) return -1;
    int32_t k_dim = (int32_t)k_dim64;
    int32_t n_chunk = (1024 * 1024) / (k_dim > 0 ? k_dim : 1);
    if (n_chunk < 64) n_chunk = 64;
    if (n_chunk > out_hw) n_chunk = out_hw;

    float* col_buf = (float*)malloc((size_t)k_dim * (size_t)n_chunk * sizeof(float));
    if (!col_buf) return -2;

    int64_t in_hw = (int64_t)h * w;
    for (int32_t g = 0; g < groups; ++g) {
        const float* wg = weight + (int64_t)g * out_g * k_dim;
        const float* xg = x + (int64_t)g * in_g * in_hw;
        float* og = out + (int64_t)g * out_g * out_hw;
        const float* bg = bias ? (bias + (int64_t)g * out_g) : NULL;
        for (int32_t col0 = 0; col0 < out_hw; col0 += n_chunk) {
            int32_t nc = (col0 + n_chunk <= out_hw) ? n_chunk : (out_hw - col0);
            es_pp_im2col_ctx_t ictx = {
                .x_g = xg, .col_buf = col_buf,
                .in_g = in_g, .h = h, .w = w, .oh = oh, .ow = ow,
                .kh = kh, .kw = kw, .stride = stride, .pad = pad,
                .col0 = col0, .nc = nc,
            };
            int want = ((int64_t)k_dim * nc < 16384) ? 1 : k_dim;
            if (want > ES_PP_MAX_THREADS) want = ES_PP_MAX_THREADS;
            es_pp_parallel_for(want, es_pp_im2col_worker, &ictx);

            es_pp_sgemm(out_g, nc, k_dim, wg, k_dim, col_buf, nc, 0,
                        og + col0, out_hw, bg, bg ? 1 : 0);
        }
    }

    free(col_buf);
    return 0;
}

/* =========================================================================
 * Transposed 2D convolution (SGEMM + parallel per-channel col2im scatter)
 * ========================================================================= */

typedef struct {
    const float* col_buf;
    float* out;
    int32_t c_out;
    int32_t w;
    int32_t oh;
    int32_t ow;
    int32_t kh;
    int32_t kw;
    int32_t stride;
    int32_t pad;
    int32_t col0;
    int32_t nc;
} es_pp_col2im_ctx_t;

static void es_pp_col2im_worker(int tid, int nt, const void* vctx) {
    const es_pp_col2im_ctx_t* ctx = (const es_pp_col2im_ctx_t*)vctx;
    int32_t oc0 = (int32_t)(((int64_t)ctx->c_out * tid) / nt);
    int32_t oc1 = (int32_t)(((int64_t)ctx->c_out * (tid + 1)) / nt);
    int64_t out_hw = (int64_t)ctx->oh * ctx->ow;
    int32_t ksz = ctx->kh * ctx->kw;

    for (int32_t oc = oc0; oc < oc1; ++oc) {
        float* o_ch = ctx->out + (int64_t)oc * out_hw;
        for (int32_t ky = 0; ky < ctx->kh; ++ky) {
            for (int32_t kx = 0; kx < ctx->kw; ++kx) {
                int32_t m_row = oc * ksz + ky * ctx->kw + kx;
                const float* src = ctx->col_buf + (int64_t)m_row * ctx->nc;
                for (int32_t j = 0; j < ctx->nc; ++j) {
                    int32_t p = ctx->col0 + j;
                    int32_t iy = p / ctx->w;
                    int32_t ix = p % ctx->w;
                    int32_t oy = iy * ctx->stride - ctx->pad + ky;
                    int32_t ox = ix * ctx->stride - ctx->pad + kx;
                    if (oy >= 0 && oy < ctx->oh && ox >= 0 && ox < ctx->ow) {
                        o_ch[(int64_t)oy * ctx->ow + ox] += src[j];
                    }
                }
            }
        }
    }
}

int32_t es_preproc_conv_transpose2d_nchw_f32(
    const float* x, int32_t c_in, int32_t h, int32_t w,
    const float* weight, const float* bias, int32_t c_out,
    int32_t kh, int32_t kw, int32_t stride, int32_t pad,
    float* out) {
    if (!x || !weight || !out || c_in <= 0 || h <= 0 || w <= 0 || c_out <= 0
        || kh <= 0 || kw <= 0 || stride <= 0 || pad < 0) {
        return -1;
    }
    int64_t oh64 = (int64_t)(h - 1) * (int64_t)stride - 2 * (int64_t)pad + (int64_t)kh;
    int64_t ow64 = (int64_t)(w - 1) * (int64_t)stride - 2 * (int64_t)pad + (int64_t)kw;
    if (oh64 <= 0 || ow64 <= 0 || oh64 > INT32_MAX || ow64 > INT32_MAX) return -1;
    int32_t oh = (int32_t)oh64;
    int32_t ow = (int32_t)ow64;

    int64_t ksz64 = (int64_t)kh * (int64_t)kw;
    if (ksz64 <= 0 || ksz64 > INT32_MAX) return -1;
    int64_t m_dim64 = (int64_t)c_out * ksz64;
    int64_t in_hw64 = (int64_t)h * (int64_t)w;
    if (m_dim64 <= 0 || m_dim64 > INT32_MAX || in_hw64 <= 0 || in_hw64 > INT32_MAX) return -1;
    int32_t m_dim = (int32_t)m_dim64;
    int32_t in_hw = (int32_t)in_hw64;
    int64_t out_hw = oh64 * ow64;

    float* w_t = (float*)malloc((size_t)m_dim * (size_t)c_in * sizeof(float));
    if (!w_t) return -2;
    for (int32_t ic = 0; ic < c_in; ++ic) {
        const float* src = weight + (int64_t)ic * m_dim;
        for (int32_t m = 0; m < m_dim; ++m) {
            w_t[(int64_t)m * c_in + ic] = src[m];
        }
    }

    int32_t n_chunk = (2 * 1024 * 1024) / (m_dim > 0 ? m_dim : 1);
    if (n_chunk < 64) n_chunk = 64;
    if (n_chunk > in_hw) n_chunk = in_hw;
    float* col_buf = (float*)malloc((size_t)m_dim * (size_t)n_chunk * sizeof(float));
    if (!col_buf) {
        free(w_t);
        return -2;
    }

    for (int32_t oc = 0; oc < c_out; ++oc) {
        float bv = bias ? bias[oc] : 0.0f;
        float* o_ch = out + (int64_t)oc * out_hw;
        for (int64_t i = 0; i < out_hw; ++i) o_ch[i] = bv;
    }

    for (int32_t col0 = 0; col0 < in_hw; col0 += n_chunk) {
        int32_t nc = (col0 + n_chunk <= in_hw) ? n_chunk : (in_hw - col0);
        es_pp_sgemm(m_dim, nc, c_in, w_t, c_in, x + col0, in_hw, 0,
                    col_buf, nc, NULL, 0);
        es_pp_col2im_ctx_t cctx = {
            .col_buf = col_buf, .out = out,
            .c_out = c_out, .w = w, .oh = oh, .ow = ow,
            .kh = kh, .kw = kw, .stride = stride, .pad = pad,
            .col0 = col0, .nc = nc,
        };
        int want = ((int64_t)m_dim * nc < 16384) ? 1 : c_out;
        if (want > ES_PP_MAX_THREADS) want = ES_PP_MAX_THREADS;
        es_pp_parallel_for(want, es_pp_col2im_worker, &cctx);
    }

    free(col_buf);
    free(w_t);
    return 0;
}

/* =========================================================================
 * Multi-head scaled dot-product self-attention
 * ========================================================================= */

typedef struct {
    const float* q;
    int32_t q_stride;
    const float* k;
    int32_t k_stride;
    const float* v;
    int32_t v_stride;
    int32_t n_q;
    int32_t n_kv;
    int32_t dim;
    int32_t num_heads;
    int32_t hd_dim;
    float scale;
    float* out;
    _Atomic int oom;
} es_pp_mhsa_ctx_t;

static inline float es_pp_dot_f32(const float* a, const float* b, int32_t n) {
    int32_t i = 0;
    float acc = 0.0f;
#if defined(ES_PP_USE_AVX2)
    __m256 sum = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
    }
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    acc = _mm_cvtss_f32(s);
#elif defined(ES_PP_USE_NEON)
    float32x4_t sum = vdupq_n_f32(0.0f);
    for (; i + 3 < n; i += 4) {
        sum = vfmaq_f32(sum, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    acc = vaddvq_f32(sum);
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static inline void es_pp_axpy_f32(float* dst, const float* src, float w, int32_t n) {
    int32_t i = 0;
#if defined(ES_PP_USE_AVX2)
    __m256 wv = _mm256_set1_ps(w);
    for (; i + 7 < n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(wv, s, d));
    }
#elif defined(ES_PP_USE_NEON)
    float32x4_t wv = vdupq_n_f32(w);
    for (; i + 3 < n; i += 4) {
        float32x4_t d = vld1q_f32(dst + i);
        float32x4_t s = vld1q_f32(src + i);
        vst1q_f32(dst + i, vfmaq_f32(d, wv, s));
    }
#endif
    for (; i < n; ++i) dst[i] += w * src[i];
}

static void es_pp_mhsa_worker(int tid, int nt, const void* vctx) {
    es_pp_mhsa_ctx_t* ctx = (es_pp_mhsa_ctx_t*)vctx;
    int64_t total = (int64_t)ctx->num_heads * ctx->n_q;
    int64_t t0 = (total * tid) / nt;
    int64_t t1 = (total * (tid + 1)) / nt;
    if (t0 >= t1) return;

    float stack_scores[2048];
    float* scores = stack_scores;
    if (ctx->n_kv > 2048) {
        scores = (float*)malloc((size_t)ctx->n_kv * sizeof(float));
        if (!scores) {
            atomic_store_explicit(&ctx->oom, 1, memory_order_relaxed);
            return;
        }
    }

    for (int64_t t = t0; t < t1; ++t) {
        int32_t hd = (int32_t)(t / ctx->n_q);
        int32_t qi = (int32_t)(t % ctx->n_q);
        int32_t ho = hd * ctx->hd_dim;
        const float* q_row = ctx->q + (int64_t)qi * ctx->q_stride + ho;
        float* o_row = ctx->out + (int64_t)qi * ctx->dim + ho;

        float ms = -1e30f;
        for (int32_t j = 0; j < ctx->n_kv; ++j) {
            const float* k_row = ctx->k + (int64_t)j * ctx->k_stride + ho;
            float s = es_pp_dot_f32(q_row, k_row, ctx->hd_dim) * ctx->scale;
            scores[j] = s;
            if (s > ms) ms = s;
        }
        float es = 0.0f;
        for (int32_t j = 0; j < ctx->n_kv; ++j) {
            float e = expf(scores[j] - ms);
            scores[j] = e;
            es += e;
        }
        float inv_es = (es > 0.0f) ? (1.0f / es) : 0.0f;
        memset(o_row, 0, (size_t)ctx->hd_dim * sizeof(float));
        for (int32_t j = 0; j < ctx->n_kv; ++j) {
            const float* v_row = ctx->v + (int64_t)j * ctx->v_stride + ho;
            es_pp_axpy_f32(o_row, v_row, scores[j] * inv_es, ctx->hd_dim);
        }
    }

    if (scores != stack_scores) free(scores);
}

int32_t es_preproc_mhsa_f32(
    const float* q, int32_t q_stride,
    const float* k, int32_t k_stride,
    const float* v, int32_t v_stride,
    int32_t n_q, int32_t n_kv, int32_t dim, int32_t num_heads,
    float* out) {
    if (!q || !k || !v || !out || n_q <= 0 || n_kv <= 0 || dim <= 0
        || num_heads <= 0 || (dim % num_heads) != 0) {
        return -1;
    }
    int32_t hd_dim = dim / num_heads;
    int64_t total_tasks = (int64_t)num_heads * n_q;
    int64_t ops = total_tasks * n_kv * hd_dim;
    int want = (ops < 16384) ? 1 : (int)(total_tasks > ES_PP_MAX_THREADS ? ES_PP_MAX_THREADS : total_tasks);

    es_pp_mhsa_ctx_t ctx = {
        .q = q, .q_stride = q_stride,
        .k = k, .k_stride = k_stride,
        .v = v, .v_stride = v_stride,
        .n_q = n_q, .n_kv = n_kv, .dim = dim,
        .num_heads = num_heads, .hd_dim = hd_dim,
        .scale = 1.0f / sqrtf((float)hd_dim),
        .out = out,
    };
    atomic_init(&ctx.oom, 0);
    es_pp_parallel_for(want, es_pp_mhsa_worker, &ctx);
    return atomic_load_explicit(&ctx.oom, memory_order_relaxed) ? -2 : 0;
}

/* =========================================================================
 * NHWC im2col / transpose / col2im helpers for GPU cuBLAS SGEMM bridge
 * ========================================================================= */

typedef struct {
    const float* x_g;
    float* col_t;
    int32_t in_g;
    int32_t h;
    int32_t w;
    int32_t oh;
    int32_t ow;
    int32_t kh;
    int32_t kw;
    int32_t stride;
    int32_t pad;
    int32_t col0;
    int32_t nc;
} es_pp_im2col_nhwc_ctx_t;

static void es_pp_im2col_nhwc_worker(int tid, int nt, const void* vctx) {
    const es_pp_im2col_nhwc_ctx_t* ctx = (const es_pp_im2col_nhwc_ctx_t*)vctx;
    int32_t j0 = (int32_t)(((int64_t)ctx->nc * tid) / nt);
    int32_t j1 = (int32_t)(((int64_t)ctx->nc * (tid + 1)) / nt);
    int64_t in_hw = (int64_t)ctx->h * ctx->w;
    int32_t k_dim = ctx->in_g * ctx->kh * ctx->kw;

    for (int32_t j = j0; j < j1; ++j) {
        int32_t p = ctx->col0 + j;
        int32_t oy = p / ctx->ow;
        int32_t ox = p % ctx->ow;
        int32_t iy0 = oy * ctx->stride - ctx->pad;
        int32_t ix0 = ox * ctx->stride - ctx->pad;
        float* dst = ctx->col_t + (int64_t)j * k_dim;
        int32_t idx = 0;
        for (int32_t ic = 0; ic < ctx->in_g; ++ic) {
            const float* x_ic = ctx->x_g + (int64_t)ic * in_hw;
            for (int32_t ky = 0; ky < ctx->kh; ++ky) {
                int32_t iy = iy0 + ky;
                if (iy < 0 || iy >= ctx->h) {
                    for (int32_t kx = 0; kx < ctx->kw; ++kx) dst[idx++] = 0.0f;
                    continue;
                }
                const float* xrow = x_ic + (int64_t)iy * ctx->w;
                for (int32_t kx = 0; kx < ctx->kw; ++kx) {
                    int32_t ix = ix0 + kx;
                    dst[idx++] = (ix >= 0 && ix < ctx->w) ? xrow[ix] : 0.0f;
                }
            }
        }
    }
}

int32_t es_preproc_im2col_nhwc_f32(
    const float* x_g, int32_t in_g, int32_t h, int32_t w,
    int32_t oh, int32_t ow, int32_t kh, int32_t kw,
    int32_t stride, int32_t pad, int32_t col0, int32_t nc,
    float* col_t) {
    if (!x_g || !col_t || in_g <= 0 || h <= 0 || w <= 0 || oh <= 0 || ow <= 0
        || kh <= 0 || kw <= 0 || stride <= 0 || pad < 0 || col0 < 0 || nc <= 0) {
        return -1;
    }
    int64_t ksz64 = (int64_t)kh * (int64_t)kw;
    if (ksz64 <= 0 || ksz64 > INT32_MAX) return -1;
    int64_t k_dim64 = (int64_t)in_g * ksz64;
    if (k_dim64 <= 0 || k_dim64 > INT32_MAX) return -1;
    int64_t out_hw64 = (int64_t)oh * (int64_t)ow;
    if ((int64_t)col0 + (int64_t)nc > out_hw64) return -1;
    es_pp_im2col_nhwc_ctx_t ctx = {
        .x_g = x_g, .col_t = col_t,
        .in_g = in_g, .h = h, .w = w, .oh = oh, .ow = ow,
        .kh = kh, .kw = kw, .stride = stride, .pad = pad,
        .col0 = col0, .nc = nc,
    };
    int64_t elems = (int64_t)nc * k_dim64;
    int want = (elems < 16384) ? 1 : nc;
    if (want > ES_PP_MAX_THREADS) want = ES_PP_MAX_THREADS;
    es_pp_parallel_for(want, es_pp_im2col_nhwc_worker, &ctx);
    return 0;
}

typedef struct {
    const float* y_t;
    const float* bias_g;
    float* out_g_buf;
    int32_t nc;
    int32_t out_g;
    int32_t col0;
    int32_t out_hw;
} es_pp_tr_bias_ctx_t;

static void es_pp_tr_bias_worker(int tid, int nt, const void* vctx) {
    const es_pp_tr_bias_ctx_t* ctx = (const es_pp_tr_bias_ctx_t*)vctx;
    int32_t oc0 = (int32_t)(((int64_t)ctx->out_g * tid) / nt);
    int32_t oc1 = (int32_t)(((int64_t)ctx->out_g * (tid + 1)) / nt);
    for (int32_t oc = oc0; oc < oc1; ++oc) {
        float bv = ctx->bias_g ? ctx->bias_g[oc] : 0.0f;
        float* dst = ctx->out_g_buf + (int64_t)oc * ctx->out_hw + ctx->col0;
        for (int32_t j = 0; j < ctx->nc; ++j) {
            dst[j] = ctx->y_t[(int64_t)j * ctx->out_g + oc] + bv;
        }
    }
}

int32_t es_preproc_transpose_add_bias_f32(
    const float* y_t, int32_t nc, int32_t out_g,
    const float* bias_g, int32_t col0, int32_t out_hw,
    float* out_g_buf) {
    if (!y_t || !out_g_buf || nc <= 0 || out_g <= 0 || col0 < 0 || out_hw <= 0
        || col0 + nc > out_hw) {
        return -1;
    }
    es_pp_tr_bias_ctx_t ctx = {
        .y_t = y_t, .bias_g = bias_g, .out_g_buf = out_g_buf,
        .nc = nc, .out_g = out_g, .col0 = col0, .out_hw = out_hw,
    };
    int want = ((int64_t)nc * out_g < 16384) ? 1 : out_g;
    if (want > ES_PP_MAX_THREADS) want = ES_PP_MAX_THREADS;
    es_pp_parallel_for(want, es_pp_tr_bias_worker, &ctx);
    return 0;
}

typedef struct {
    const float* col_t;
    const float* bias;
    float* out;
    int32_t h;
    int32_t w;
    int32_t c_out;
    int32_t oh;
    int32_t ow;
    int32_t kh;
    int32_t kw;
    int32_t stride;
    int32_t pad;
} es_pp_col2im_nhwc_ctx_t;

static void es_pp_col2im_nhwc_worker(int tid, int nt, const void* vctx) {
    const es_pp_col2im_nhwc_ctx_t* ctx = (const es_pp_col2im_nhwc_ctx_t*)vctx;
    int32_t oc0 = (int32_t)(((int64_t)ctx->c_out * tid) / nt);
    int32_t oc1 = (int32_t)(((int64_t)ctx->c_out * (tid + 1)) / nt);
    int64_t out_hw = (int64_t)ctx->oh * ctx->ow;
    int32_t ksz = ctx->kh * ctx->kw;
    int32_t m_dim = ctx->c_out * ksz;

    for (int32_t oc = oc0; oc < oc1; ++oc) {
        float bv = ctx->bias ? ctx->bias[oc] : 0.0f;
        float* o_ch = ctx->out + (int64_t)oc * out_hw;
        for (int64_t i = 0; i < out_hw; ++i) o_ch[i] = bv;
        int32_t col_base = oc * ksz;
        for (int32_t iy = 0; iy < ctx->h; ++iy) {
            for (int32_t ix = 0; ix < ctx->w; ++ix) {
                const float* row = ctx->col_t + (int64_t)(iy * ctx->w + ix) * m_dim + col_base;
                for (int32_t ky = 0; ky < ctx->kh; ++ky) {
                    int32_t oy = iy * ctx->stride - ctx->pad + ky;
                    if (oy < 0 || oy >= ctx->oh) continue;
                    for (int32_t kx = 0; kx < ctx->kw; ++kx) {
                        int32_t ox = ix * ctx->stride - ctx->pad + kx;
                        if (ox >= 0 && ox < ctx->ow) {
                            o_ch[(int64_t)oy * ctx->ow + ox] += row[ky * ctx->kw + kx];
                        }
                    }
                }
            }
        }
    }
}

int32_t es_preproc_col2im_nhwc_f32(
    const float* col_t, int32_t h, int32_t w,
    int32_t c_out, int32_t oh, int32_t ow,
    int32_t kh, int32_t kw, int32_t stride, int32_t pad,
    const float* bias, float* out) {
    if (!col_t || !out || h <= 0 || w <= 0 || c_out <= 0 || oh <= 0 || ow <= 0
        || kh <= 0 || kw <= 0 || stride <= 0 || pad < 0) {
        return -1;
    }
    es_pp_col2im_nhwc_ctx_t ctx = {
        .col_t = col_t, .bias = bias, .out = out,
        .h = h, .w = w, .c_out = c_out, .oh = oh, .ow = ow,
        .kh = kh, .kw = kw, .stride = stride, .pad = pad,
    };
    int want = ((int64_t)h * w * c_out * kh * kw < 16384) ? 1 : c_out;
    if (want > ES_PP_MAX_THREADS) want = ES_PP_MAX_THREADS;
    es_pp_parallel_for(want, es_pp_col2im_nhwc_worker, &ctx);
    return 0;
}
