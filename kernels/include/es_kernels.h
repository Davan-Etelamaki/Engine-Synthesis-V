#ifndef ES_KERNELS_H
#define ES_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque CUDA stream handle (matches cudaStream_t at ABI level). */
typedef void* es_stream_t;

/* Status codes returned by all kernel entry points (0 = success). */
typedef enum {
    ES_OK = 0,
    ES_ERR_INVALID_ARG = 1,
    ES_ERR_CUDA = 2,
    ES_ERR_UNSUPPORTED = 3
} es_status_t;

/* MFlashKV-style fixed-address device descriptor for bucketed CUDA-graph replay. */
typedef struct EsGraphDesc {
    int32_t active_rows;       /* Actual live rows <= bucket_rows */
    int32_t bucket_rows;       /* Captured graph bucket (e.g. 8, 32, 64) */
    int32_t max_seq_pages;     /* Stride of block_table in pages */
    int32_t extra_tokens;      /* New tokens appended in this pass */
    int32_t* d_cache_seqlens;  /* [bucket_rows] device int32 */
    int32_t* d_block_table;    /* [bucket_rows * max_seq_pages] device int32 */
    int32_t* d_row_ids;        /* [bucket_rows] device int32 */
} EsGraphDesc;

/* EXL3 trellis GEMV/GEMM: y = x @ dequant(W_exl3) */
es_status_t es_gemv_exl3(
    const void* x,
    const void* w_packed,
    const void* scales,
    void* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_per_weight,
    int32_t codebook_id,
    es_stream_t stream);

/* NVFP4 GEMV/GEMM: y = x @ dequant(W_nvfp4) */
es_status_t es_gemv_nvfp4(
    const void* x,
    const void* w_packed,
    const void* w_scales_e4m3,
    float global_scale,
    void* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream);

/* SealKV: seal an FP16 settled KV page into NVFP4 with per-page K channel mean subtraction. */
es_status_t es_sealkv_seal_page(
    const void* k_fp16,
    const void* v_fp16,
    void* k_nvfp4,
    void* k_scales_e4m3,
    void* k_mean_fp16,
    void* v_nvfp4,
    void* v_scales_e4m3,
    int32_t num_pages,
    int32_t page_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    const int32_t* d_page_ids,
    es_stream_t stream);

/* Online-dequant NVFP4 paged attention decode (reads SealKV sink/tail FP16 + sealed NVFP4). */
es_status_t es_nvfp4_paged_attn_decode(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    void* out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    es_stream_t stream);

/* NVFP4 paged attention prefill. */
es_status_t es_nvfp4_paged_attn_prefill(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const EsGraphDesc* desc,
    void* out,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    es_stream_t stream);

/* TALA Base+Stage Gated Delta Net step (writes to stage buffers when staged_mode != 0). */
es_status_t es_gdn_step_staged(
    const void* qkvz,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* stage_conv_state,
    void* stage_ssm_state,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_heads,
    int32_t head_dim,
    int32_t staged_mode,
    es_stream_t stream);

/* MoE routing + dynamic top_k confidence pruning + grouped EXL3/NVFP4 GEMV. */
es_status_t es_moe_route_and_gemv(
    const void* hidden,
    const void* router_logits,
    const void* expert_weights,
    void* out,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float conf_prune_thresh,
    es_stream_t stream);

/* QSA sparse indexer top-k selection. */
es_status_t es_qsa_topk(
    const void* q_idx,
    const void* k_idx,
    const int32_t* d_seqlens,
    int32_t* d_topk_indices,
    int32_t bsz,
    int32_t top_k,
    int32_t page_size,
    es_stream_t stream);

/* Hyperconnections GatedResidual mix (ping-pong post slots). */
es_status_t es_gr_mix(
    const void* x,
    const void* proj_h,
    const void* upx_h,
    const void* w_h,
    float rms_eps,
    void* dots,
    void* post_out,
    void* mixed_out,
    const void* y_prev,
    const void* post_prev,
    int32_t rows,
    int32_t hidden_dim,
    int32_t proj_m,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_H */
