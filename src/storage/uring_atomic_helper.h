#ifndef ES_URING_ATOMIC_HELPER_H
#define ES_URING_ATOMIC_HELPER_H

#include <stdint.h>

static inline uint32_t esv_atomic_load_acquire_u32(const uint32_t* p);
static inline void esv_atomic_store_release_u32(uint32_t* p, uint32_t v);

#if !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER)
static inline uint32_t esv_atomic_load_acquire_u32(const uint32_t* p) {
#ifdef __TINYC__
#if defined(__x86_64__)
    uint32_t v = *(const volatile uint32_t*)p;
    __asm__ __volatile__("" ::: "memory");
    return v;
#elif defined(__aarch64__)
    uint32_t v = *(const volatile uint32_t*)p;
    __asm__ __volatile__("dmb ish" ::: "memory");
    return v;
#else
#error "esv_atomic_load_acquire_u32: unsupported architecture under TinyCC"
#endif
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void esv_atomic_store_release_u32(uint32_t* p, uint32_t v) {
#ifdef __TINYC__
#if defined(__x86_64__)
    __asm__ __volatile__("" ::: "memory");
    *(volatile uint32_t*)p = v;
#elif defined(__aarch64__)
    __asm__ __volatile__("dmb ish" ::: "memory");
    *(volatile uint32_t*)p = v;
#else
#error "esv_atomic_store_release_u32: unsupported architecture under TinyCC"
#endif
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}
#endif /* !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER) */

#endif
