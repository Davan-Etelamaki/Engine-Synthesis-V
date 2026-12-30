#ifndef ESV_MALLOC_TRIM_HELPER_H
#define ESV_MALLOC_TRIM_HELPER_H

#include <stddef.h>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

static inline int esv_malloc_trim(size_t pad);
static inline int esv_configure_glibc_allocator(void);

#if !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER)
static inline int esv_malloc_trim(size_t pad) {
#if defined(__linux__) && defined(__GLIBC__)
    return malloc_trim(pad);
#else
    (void)pad;
    return 0;
#endif
}

static inline int esv_configure_glibc_allocator(void) {
#if defined(__linux__) && defined(__GLIBC__)
    int r1 = mallopt(M_MMAP_THRESHOLD, 128 * 1024);
    int r2 = mallopt(M_ARENA_MAX, 4);
    return (r1 != 0 && r2 != 0) ? 1 : 0;
#else
    return 0;
#endif
}
#endif /* !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER) */

#endif
