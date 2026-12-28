#pragma once
/* Checked-overflow {v, ub} integer arithmetic helpers (A1-#53). */
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

typedef struct {
    uint64_t v;
    int overflow;
} EsCheckedU64;

static inline EsCheckedU64 es_u64_add_checked(uint64_t a, uint64_t b, uint64_t ub) {
    EsCheckedU64 r;
    if (a > UINT64_MAX - b) {
        r.v = 0u;
        r.overflow = 1;
        return r;
    }
    r.v = a + b;
    r.overflow = (r.v > ub) ? 1 : 0;
    return r;
}

static inline EsCheckedU64 es_u64_mul_checked(uint64_t a, uint64_t b, uint64_t ub) {
    EsCheckedU64 r;
    if (a != 0u && b > UINT64_MAX / a) {
        r.v = 0u;
        r.overflow = 1;
        return r;
    }
    r.v = a * b;
    r.overflow = (r.v > ub) ? 1 : 0;
    return r;
}

#if defined(__cplusplus)
}
#endif
