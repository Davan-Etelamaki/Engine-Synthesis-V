#ifndef ES_KERNELS_GR_MIX_H
#define ES_KERNELS_GR_MIX_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Gated Residual Mixing (GR-Mix) and Per-Layer Embedding (PLE) Kernels */

/* Qwen4Exp: broadcast FP16 hidden [rows, hidden_dim] into FP32 residual streams [rows, hc_mult, hidden_dim]. */
es_status_t es_hc_expand_f32(
    const void* x_f16,
    float* streams_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream);

/* Qwen4Exp: fused FP16 embedding lookup + broadcast into FP32 residual streams [rows, hc_mult, hidden_dim]. */
es_status_t es_embed_hc_expand_f32(
    const int32_t* d_token_ids,
    const void* embed_w,
    float* streams_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t vocab_size,
    int32_t hc_mult,
    es_stream_t stream);

/* Pre-warm per-stream static GR-Mix scratch buffers outside CUDA graph capture. */
es_status_t es_gr_mix_prewarm_scratch(es_stream_t stream);

/* Qwen4Exp GatedResidual mix: per-stream RMSNorm (1 + hc_norm_w), low-rank down/SiLU/up gate,
 * optional block_inject post gate, and mean-reduced mixed FP16 output. */
es_status_t es_gr_mix_f32(
    const float* streams_f32,
    const void* hc_norm_w,
    const void* down_w,
    const void* up_w,
    const void* inject_w,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

/* Load-time GPU INT8 quantizer for HyperConnection down/inject weights:
 * group-128 absmax (scale = max(|w|) / 127.0f in FP16, w_i8 = rint(w / scale)).
 * scales_f16 layout: [rows, (cols + 127) / 128] FP16. */
es_status_t es_quant_hc_int8_g128(
    const void* w_f16,
    int8_t* w_i8,
    void* scales_f16,
    int32_t rows,
    int32_t cols,
    es_stream_t stream);

/* Load-time GPU INT8 per-row quantizer for HyperConnection up_w:
 * per-row absmax (scale = max(|w|) / 127.0f in FP16, w_i8 = rint(w / scale)).
 * scales_f16 layout: [rows] FP16. */
/* Fine-grained INT8 (__dp4a) GatedResidual mix:
 * down_i8/inject_i8 quantized per group-128 (down_sc/inject_sc: [M, (K + 127) / 128] FP16),
 * up_i8 quantized per-row (up_sc: [hc_mult * hidden_dim] FP16).
 * Uses a 2-launch CUDA-graph-safe decode path for small rows. */
es_status_t es_gr_mix_int8_f32(
    const float* streams_f32,
    const void* hc_norm_w,
    const int8_t* down_i8,
    const void* down_sc,
    const int8_t* up_i8,
    const void* up_sc,
    const int8_t* inject_i8,
    const void* inject_sc,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

/* Qwen4Exp GatedResidual residual update: streams[r, h, d] += post_w[r, h] * (float)sub_f16[r, d]. */
es_status_t es_gr_apply_f32(
    float* streams_f32,
    const void* sub_f16,
    const float* post_w,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream);

/* Qwen4Exp final hyperconnection collapse (combine-less GatedResidual) -> out_f16 [rows, hidden_dim]. */
es_status_t es_hc_collapse_f16(
    const float* streams_f32,
    const void* hc_norm_w,
    const void* down_w,
    const void* up_w,
    float rms_eps,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

/* Qwen4Exp PLE GPU injection: RMSNorm(key, query) -> signed-sqrt sigmoid gate ->
 * residual add to streams_f32 -> RMSNorm(gv) -> dilated causal conv1d + SiLU -> residual add. */
es_status_t es_ple_inject_f32(
    float* streams_f32,
    const void* key_f16,
    const void* val_f16,
    const void* norm_key_w,
    const void* norm_query_w,
    const void* norm_conv_w,
    const void* conv1d_w,
    float* conv_state,
    const int32_t* d_slots,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    float eps,
    es_stream_t stream);

/* Repacked INT8 quantizer for HyperConnection up_w ([hc_mult, hidden_dim/16, lowrank/16, 16_d, 16_k]). */
es_status_t es_quantize_gr_up_repack_i8(
    const void* src_f16,
    void* dst_i8,
    void* dst_scales_f16,
    int32_t hc_mult,
    int32_t hidden_dim,
    int32_t lowrank,
    es_stream_t stream);

/* Pre-allocate dynamic PLE verify workspace for up to max_rows * hc_hidden elements. */
es_status_t es_ple_prealloc_verify(
    int32_t max_rows,
    int32_t hc_hidden,
    es_stream_t stream);

/* PLE GPU injection with per-step conv-state verification recording. */
es_status_t es_ple_inject_verify_batch_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t bsz, int32_t rows_per_seq, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream);

es_status_t es_ple_commit_verify_offset_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    int32_t keep_n, int32_t conv_win, int32_t hc_hidden, int32_t row_offset, es_stream_t stream);

es_status_t es_ple_inject_verify_f32(
    float* streams_f32,
    const void* key_f16,
    const void* val_f16,
    const void* norm_key_w,
    const void* norm_query_w,
    const void* norm_conv_w,
    const void* conv1d_w,
    float* conv_state,
    const int32_t* d_slots,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    float eps,
    es_stream_t stream);

/* Commit PLE conv_state to exact keep_n accepted tokens from staged snapshot + recorded verify buffer. */
es_status_t es_ple_commit_verify_f32(
    void* conv_state_dev,
    const void* stage_conv_state_dev,
    int32_t keep_n,
    int32_t conv_win,
    int32_t hc_hidden,
    es_stream_t stream);

/* Fused GatedResidual apply + next-sublayer RMSNorm + INT8 activation quantize. */
es_status_t es_gr_apply_and_norm_quant_int8_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    float rms_eps,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream);

/* INT8 GatedResidual mix consuming pre-normalized/quantized activations from fused apply. */
es_status_t es_gr_mix_int8_prenorm_f32(
    const float* streams_f32,
    const void* hc_norm_w,
    const int8_t* down_i8,
    const void* down_sc,
    const int8_t* up_i8,
    const void* up_sc,
    const int8_t* inject_i8,
    const void* inject_sc,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

/* Fused GatedResidual apply + next-sublayer RMSNorm -> FP16 prefill workspace. */
es_status_t es_gr_apply_and_norm_prefill_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    float rms_eps,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream);

/* FP16 GatedResidual mix consuming pre-normalized FP16 activations from fused prefill apply. */
es_status_t es_gr_mix_prenorm_f32(
    const float* streams_f32,
    const void* hc_norm_w,
    const void* down_w,
    const void* up_w,
    const void* inject_w,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

/* PLE GPU injection using scalar slot index (avoids d_slots[r] OOB on multi-row verify). */
es_status_t es_ple_inject_slot_f32(
    float* streams_f32,
    const void* key_f16,
    const void* val_f16,
    const void* norm_key_w,
    const void* norm_query_w,
    const void* norm_conv_w,
    const void* conv1d_w,
    float* conv_state,
    int32_t slot,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    float eps,
    es_stream_t stream);

/* PLE GPU injection with per-step conv-state verification recording using scalar slot index. */
es_status_t es_ple_inject_verify_slot_f32(
    float* streams_f32,
    const void* key_f16,
    const void* val_f16,
    const void* norm_key_w,
    const void* norm_query_w,
    const void* norm_conv_w,
    const void* conv1d_w,
    float* conv_state,
    int32_t slot,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    float eps,
    es_stream_t stream);

/* Wave R-A: Cooperative 3-phase GR-Mix (apply+norm_quant -> down -> up). */
es_status_t es_gr_apply_down_up_int8_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream);

es_status_t es_ple_inject_verify_tree_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t conv_k,
    int32_t dilation, int32_t max_slots, float eps, const int32_t* d_parent_idx,
    es_stream_t stream);

es_status_t es_ple_commit_verify_path_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    const int32_t* d_accept_path, int32_t keep_n, int32_t conv_win,
    int32_t hc_hidden, es_stream_t stream);

/* Fused hyper-connection prefill inject and INT8 decode with FP16 inject. */
es_status_t es_gr_apply_and_norm_inject_prefill_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const void* inject_w,
    int32_t inject_is_bf16,
    float rms_eps,
    float* post_out,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream);

es_status_t es_gr_apply_down_up_int8_f16inj_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8,
    const void* down_sc,
    const int8_t* up_i8,
    const void* up_sc,
    const void* inject_f16,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

es_status_t es_gr_apply_down_up_int8_f16inj_batch_fast_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8,
    const void* down_sc,
    const int8_t* up_i8,
    const void* up_sc,
    const void* inject_f16,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

es_status_t es_quant_hc_int4_fwht128_down(
    const void* w_f16,
    uint8_t* w_i4,
    void* scales_f16,
    int32_t rows,
    int32_t cols,
    es_stream_t stream);

es_status_t es_quantize_gr_up_fwht64_repack_i4(
    const void* src_f16,
    void* dst_i4,
    void* dst_scales_f16,
    int32_t hc_mult,
    int32_t hidden_dim,
    int32_t lowrank,
    es_stream_t stream);

es_status_t es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const uint8_t* down_i4,
    const void* down_sc,
    const uint8_t* up_i4,
    const void* up_sc,
    const void* inject_f16,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream);

es_status_t es_gr_apply_down_up_int4_fwht_f16inj_decode_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const uint8_t* down_i4, const void* down_sc,
    const uint8_t* up_i4, const void* up_sc,
    const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_GR_MIX_H */
