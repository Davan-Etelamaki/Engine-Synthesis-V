// Scope: Host C unit proof for kernels/cpu/{es_host_scan,es_fp_exact,es_int_checked,es_lmhead_pq128}.h.
// Targets: A1-#53 host scan/TwoSum/checked-int helpers and A1-#47 32 KB LMHeadPQ128 kernel.
// Invariants: exact TwoSum recovery, overflow flagged, PQ128 LUT <= 32 KB, NaN rejected, sabotage caught.
#include "es_fp_exact.h"
#include "es_host_scan.h"
#include "es_int_checked.h"
#include "es_lmhead_pq128.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    /* A1-#53: host scan & bit ops */
    const uint8_t buf[8] = {'a', 'b', 'c', '\n', 'e', 'f', 'g', 'h'};
    int scan_ok = (es_host_find_byte3(buf, 8, '\r', '\n', 0) == 3u) &&
                  (es_host_find_byte3(buf, 8, 'x', 'y', 'z') == 8u) &&
                  (es_host_clzll(0u) == 64) &&
                  (es_host_clzll(1ULL << 63) == 0) &&
                  (es_host_ffsll(0u) == 0) &&
                  (es_host_ffsll(0x10u) == 5);

    /* A1-#53: exact TwoSum fold cancels 1e16 - 1e16 leaving 1.0 */
    const double vals[3] = {1.0e16, 1.0, -1.0e16};
    const double exact = es_fp_fold_exact(vals, 3u);
    int fp_ok = (fabs(exact - 1.0) == 0.0);

    /* A1-#53: checked overflow */
    EsCheckedU64 a1 = es_u64_add_checked(UINT64_MAX - 1u, 10u, UINT64_MAX);
    EsCheckedU64 a2 = es_u64_add_checked(10u, 20u, 25u);
    EsCheckedU64 m1 = es_u64_mul_checked(UINT64_MAX / 2u + 1u, 3u, UINT64_MAX);
    EsCheckedU64 m2 = es_u64_mul_checked(4u, 5u, 20u);
    int int_ok = (a1.overflow == 1) && (a2.overflow == 1) &&
                 (m1.overflow == 1) && (m2.overflow == 0 && m2.v == 20u);

    /* A1-#47: 32 KB LMHeadPQ128 + NaN guard + FP64 oracle + sabotage */
    float* scores = (float*)malloc(ES_PQ128_LUT_BYTES * sizeof(float));
    if (!scores) return 1;
    for (size_t i = 0; i < ES_PQ128_LUT_BYTES; ++i) {
        scores[i] = -2.0f + 4.0f * (float)(i % 256u) / 255.0f;
    }
    EsLmHeadPq128Lut lut;
    int nan_rej = 0;
    float saved = scores[17];
    scores[17] = NAN;
    nan_rej = (es_pq128_build_lut_u8(scores, &lut) != 0);
    scores[17] = saved;

    int build_ok = (es_pq128_build_lut_u8(scores, &lut) == 0) &&
                   (sizeof(lut.lut) == 32768u);
    const size_t V = 4u;
    uint8_t codes[4u * ES_PQ128_SUBSPACES];
    double ref[4] = {0.0, 0.0, 0.0, 0.0};
    for (size_t v = 0; v < V; ++v) {
        for (size_t m = 0; m < ES_PQ128_SUBSPACES; ++m) {
            uint8_t c = (uint8_t)((v * 37u + m * 13u) & 0xFFu);
            codes[v * ES_PQ128_SUBSPACES + m] = c;
            ref[v] += (double)scores[m * ES_PQ128_CENTROIDS + c];
        }
    }
    float out[4] = {0};
    int score_ok = (es_pq128_score_vocab(&lut, codes, V, out) == 0);
    double max_err = 0.0;
    for (size_t v = 0; v < V; ++v) {
        double e = fabs((double)out[v] - ref[v]);
        if (e > max_err) max_err = e;
    }
    /* Sabotage: corrupt one LUT entry and confirm output diverges */
    lut.lut[codes[0]] = (uint8_t)(lut.lut[codes[0]] ^ 0xFFu);
    float out_sab[4] = {0};
    (void)es_pq128_score_vocab(&lut, codes, V, out_sab);
    double sab_err = fabs((double)out_sab[0] - ref[0]);
    int pq_ok = nan_rej && build_ok && score_ok && (max_err < 1.5) && (sab_err > 1.0) &&
                (es_cpu_unpack_lut32_coord(0x0000000Fu, 0) == -1);
    free(scores);

    int ok = scan_ok && fp_ok && int_ok && pq_ok;
    printf("[%s] cpu_wp10b2 scan=%d fp=%d int=%d pq=%d nan_rej=%d lut_bytes=%zu max_err=%.3e sab_err=%.3e\n",
           ok ? "PASS" : "FAIL", scan_ok, fp_ok, int_ok, pq_ok, nan_rej,
           sizeof(lut.lut), max_err, sab_err);
    return ok ? 0 : 1;
}
