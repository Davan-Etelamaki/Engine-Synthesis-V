#ifndef ES_KERNELS_EG2_H
#define ES_KERNELS_EG2_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* EmbeddingGemma-2 (EG2) Kernels */

/* EmbeddingGemma-2 (EG2) FP32 CUDA kernels */
int es_eg2_is_unified_memory(void);

int es_eg2_gemm_f32(
    const float* x, const float* w, float* y,
    int rows, int in_dim, int out_dim, es_stream_t stream);

int es_eg2_rmsnorm_f32(
    const float* x, const float* w, float* out,
    int rows, int dim, float eps, es_stream_t stream);

int es_eg2_rmsnorm_res_scale_f32(
    const float* x, const float* w, float* residual,
    int rows, int dim, float eps, float layer_scale, es_stream_t stream);

int es_eg2_rope_f32(
    float* vec, int seq_len, int n_heads, int head_dim,
    float theta, es_stream_t stream);

int es_eg2_geglu_tanh_f32(
    const float* gate, const float* up, float* out,
    int n, es_stream_t stream);

int es_eg2_attn_bidir_f32(
    const float* Q, const float* K, const float* V,
    const uint8_t* mask, float* O,
    int seq_len, int n_heads, int n_kv_heads, int head_dim,
    int window_size, float scale, es_stream_t stream);

int es_eg2_mean_pool_l2_f32(
    const float* hidden, const uint8_t* mask, const float* proj_w,
    float* out, int seq_len, int hidden_dim, int out_dim, es_stream_t stream);

int es_eg2_dequant_exl3_had_f32(
    const uint32_t* trellis, const void* suh, const void* svh,
    float* w_out_f32, int32_t k_dim, int32_t n_dim, int32_t bpw, int32_t cb,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_EG2_H */
