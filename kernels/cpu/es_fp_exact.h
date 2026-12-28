#pragma once
/* Exact TwoSum / FMA error-free floating-point fold helper (A1-#53). */
#include <math.h>
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

typedef struct {
    double s;
    double e;
} EsTwoSum;

static inline EsTwoSum es_two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    const double e = (a - (s - bb)) + (b - bb);
    EsTwoSum out;
    out.s = s;
    out.e = e;
    return out;
}

static inline double es_fp_fold_exact(const double* vals, size_t n) {
    if (!vals || n == 0u) return 0.0;
    double sum = 0.0;
    double comp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(vals[i])) return vals[i];
        const EsTwoSum ts = es_two_sum(sum, vals[i]);
        sum = ts.s;
        comp += ts.e;
    }
    return sum + comp;
}

#if defined(__cplusplus)
}
#endif
