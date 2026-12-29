#ifndef ESV_VOLATILE_ZERO_H
#define ESV_VOLATILE_ZERO_H

#include <stddef.h>
#include <stdint.h>

static inline void esv_volatile_zero(void *ptr, uint64_t len);

#if !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER)
static inline void esv_volatile_zero(void *ptr, uint64_t len) {
    if (!ptr || len == 0) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (uint64_t i = 0; i < len; i++) {
        p[i] = 0;
    }
}
#endif /* !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER) */

#endif
