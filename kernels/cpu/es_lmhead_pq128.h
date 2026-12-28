#pragma once
/* CPU packed_lut32 & 2-stage LMHeadPQ128 (32 KB L1D uint8_t LUT) kernel (A1-#47).
 * Enforces LUT table <= 32768 bytes and guards NaN/Inf inputs fail-closed.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

#define ES_PQ128_SUBSPACES 128u
#define ES_PQ128_CENTROIDS 256u
#define ES_PQ128_LUT_BYTES (ES_PQ128_SUBSPACES * ES_PQ128_CENTROIDS)  /* 32768 B == 32 KB L1D */

typedef struct {
    uint8_t lut[ES_PQ128_LUT_BYTES];
    float scale;
    float bias;
} EsLmHeadPq128Lut;

static inline int32_t es_cpu_unpack_lut32_coord(uint32_t packed, int idx) {
    const uint32_t shift = (uint32_t)(idx & 7) * 4u;
    const uint32_t nib = (packed >> shift) & 0x0Fu;
    return (nib & 0x08u) ? ((int32_t)nib - 16) : (int32_t)nib;
}

/* Stage 1: quantize float subspace dot scores into 32 KB uint8_t LUT (returns 0 on valid, -1 on NaN/Inf/bad arg). */
static inline int es_pq128_build_lut_u8(
    const float* scores_f32,
    EsLmHeadPq128Lut* out_lut)
{
    if (!scores_f32 || !out_lut) return -1;
    if (sizeof(out_lut->lut) > 32768u) return -1;
    float s_min = scores_f32[0];
    float s_max = scores_f32[0];
    for (size_t i = 0; i < ES_PQ128_LUT_BYTES; ++i) {
        const float v = scores_f32[i];
        if (!isfinite(v)) return -1;
        if (v < s_min) s_min = v;
        if (v > s_max) s_max = v;
    }
    const float span = s_max - s_min;
    const float scale = (span > 0.0f) ? (span / 255.0f) : 0.0f;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    out_lut->bias = s_min;
    out_lut->scale = scale;
    for (size_t i = 0; i < ES_PQ128_LUT_BYTES; ++i) {
        const float qf = (scores_f32[i] - s_min) * inv;
        int qi = (int)lrintf(qf);
        if (qi < 0) qi = 0;
        if (qi > 255) qi = 255;
        out_lut->lut[i] = (uint8_t)qi;
    }
    return 0;
}

/* Stage 2: score vocab rows via L1D-resident uint8_t LUT lookup. */
static inline int es_pq128_score_vocab(
    const EsLmHeadPq128Lut* lut,
    const uint8_t* codes_v_by_128,
    size_t vocab_size,
    float* out_logits_f32)
{
    if (!lut || !codes_v_by_128 || !out_logits_f32 || vocab_size == 0u) return -1;
    const float scale = lut->scale;
    const float base_bias = lut->bias * (float)ES_PQ128_SUBSPACES;
    for (size_t v = 0; v < vocab_size; ++v) {
        const uint8_t* row = codes_v_by_128 + v * ES_PQ128_SUBSPACES;
        uint32_t acc = 0u;
        for (size_t m = 0; m < ES_PQ128_SUBSPACES; ++m) {
            acc += (uint32_t)lut->lut[m * ES_PQ128_CENTROIDS + (size_t)row[m]];
        }
        out_logits_f32[v] = base_bias + scale * (float)acc;
    }
    return 0;
}

#if defined(__cplusplus)
}
#endif
