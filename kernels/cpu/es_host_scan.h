#pragma once
/* Reusable host SIMD/bit-ops scan helpers (A1-#53):
 *   - 3-byte needle find_byte scan
 *   - Safe clzll / ffsll bit-scan helpers (explicit zero handling)
 */
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

static inline int es_host_clzll(uint64_t x) {
    if (x == 0u) return 64;
    return __builtin_clzll(x);
}

static inline int es_host_ffsll(uint64_t x) {
    if (x == 0u) return 0;
    return __builtin_ctzll(x) + 1;
}

static inline size_t es_host_find_byte3(
    const uint8_t* data,
    size_t len,
    uint8_t b0,
    uint8_t b1,
    uint8_t b2)
{
    if (!data) return len;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t c = data[i];
        if (c == b0 || c == b1 || c == b2) return i;
    }
    return len;
}

#if defined(__cplusplus)
}
#endif
