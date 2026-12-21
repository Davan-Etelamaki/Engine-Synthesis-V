#ifndef ES_CPU_KERNELS_H
#define ES_CPU_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void es_cpu_bf16_gemv(const uint16_t* w, const float* x, float* out, int32_t out_d, int32_t in_d);
int32_t es_cpu_bf16_argmax(const uint16_t* w, const float* x, int32_t out_d, int32_t in_d);
float es_cpu_fast_invsqrt_f32(float x);

#ifdef __cplusplus
}
#endif

#endif /* ES_CPU_KERNELS_H */
