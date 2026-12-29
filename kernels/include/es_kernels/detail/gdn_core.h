#ifndef ES_KERNELS_GDN_CORE_H
#define ES_KERNELS_GDN_CORE_H

#include "../types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Gated DeltaNet (GDN) State, Replay, Codec, and Staged Recurrence Kernels */

/* Staged Base+Stage Gated Delta Net step.
 * qkvz: [bsz, seqlen, 4, num_heads, head_dim] (Q, K, V, Z)
 * conv_w: [3 * num_heads * head_dim, 4], conv_b: [3 * num_heads * head_dim] (optional)
 * base/stage_conv_state: [slots, 3 * num_heads * head_dim, 4] fp16
 * base/stage_ssm_state:  [slots, num_heads, head_dim, head_dim] fp32
 * staged_mode: 0 = commit on base; 1 = init stage from base + run; 2 = continue stage; 3 = commit stage -> base. */
/* GDN ABI v2 (Phase-1 item 4, LA GDN_REFERENCE_SPEC.md SS9): true a/b/A_log/dt
 * decay+beta semantics (no fabricated z-mean), per-layer x per-slot state
 * planes (no cross-layer aliasing), asymmetric k/v head topology with separate
 * z projection handled OUTSIDE this kernel (gdn_gated_rmsnorm stays in the call
 * site with gate_buf), fp32 accumulation mandatory for recurrence/beta/g.
 * qkv: [bsz, seqlen, (2*num_k_heads + num_v_heads) * head_dim] fp16 with the
 *   q|k|v projection columns in that order (per exllamav3 qwen3_next conv-state
 *   channel note); intra-block group-major-vs-flat ORDER is G-T2 fixture's call.
 * conv_w: [conv_channels, K] fp16, conv_channels =
 *   2*num_k_heads*head_k_dim + num_v_heads*head_v_dim; conv_b: [conv_channels]
 *   or NULL (checkpoints without conv1d bias — caller resolves nil, kernel
 *   zeroes the bias; name-collision fix, row 1.2 defect d).
 * State addressing (binding, mirrors ModelConfig::gdn_state_strides): the four
 *   state args are PLANE bases of one region laid out
 *   [base_conv | base_ssm | stage_conv | stage_ssm]; per-(layer, slot) stride =
 *   conv: conv_channels*K*sizeof(f16); ssm: num_v_heads*head_k_dim*head_v_dim
 *   *sizeof(f32); plane = num_gdn_layers*slots*stride, layer-major then
 *   slot-major: ptr = plane_base + (layer_idx*slots + slot)*stride.
 * a_proj/b_proj: per-row projected [bsz*seqlen, num_v_heads] fp16 activations
 *   (in_proj_a/in_proj_b applied by the caller; kernel converts to fp32).
 * A_log/dt_bias: per-head f32 checkpoint vectors [num_v_heads], capped at
 *   num_v_heads <= 64 (GDN_MAX_V_HEADS). Server path feeds per-layer pointers
 *   into the act-region f32 bands: 256 B/layer (64 f32 slots), bands at
 *   +448/+452 MiB of the 456 MiB 'act_scratch_and_graph_desc' reservation
 *   (R-8 item-2 widening from 128 B/layer at +432/+436 of 448, 2026-12-09);
 *   band pointers are V-computed, the kernel only indexes [0, num_v_heads).
 *   Gate-projection planes a_proj/b_proj are 16 MiB each (+416/+432),
 *   sized rows x num_v_heads f16 = 128 B/pos with rows capped 131 072.
 * staged_mode preserves v1 semantics (1 = init stage from base + run, 2 =
 *   continue stage, 3 = commit stage -> base over all layers x slots with
 *   qkv/out NULL), now gained the layer term via layer_idx.
 * layer_idx is the GDN ordinal among GDN layers (0 .. num_gdn_layers-1). */
es_status_t es_gdn_step_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* stage_conv_state,
    void* stage_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    es_stream_t stream);

/* GDN ABI v2 with FP16 compact SSM state planes (2 bytes/elem in HBM, FP32 registers). */
es_status_t es_gdn_step_v2_f16state(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* stage_conv_state,
    void* stage_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    es_stream_t stream);

/* GDN BF16-HBM state pack/unpack (fp32 <-> bf16 elementwise conversion). */
es_status_t es_gdn_state_pack_bf16(
    const void* ssm_f32,
    void* ssm_bf16,
    int64_t numel,
    es_stream_t stream);

es_status_t es_gdn_state_unpack_bf16(
    const void* ssm_bf16,
    void* ssm_f32,
    int64_t numel,
    es_stream_t stream);

/* Qwen4Exp GDN gated RMSNorm: out = rmsnorm(x, weight + unit_offset) * (is_sigmoid ? sigmoid(z) : silu(z)). */
es_status_t es_gdn_gated_rmsnorm_f16(
    const void* x_f16,
    const void* weight_f16,
    const void* z_f16,
    void* out_f16,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    float eps,
    int32_t unit_offset,
    int32_t is_sigmoid,
    es_stream_t stream);

/* GDN ABI v2 projection-keep capture for wide speculative verification (batched). */
int es_gdn_proj_keep_capture_batch_v2(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* base_conv_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const int32_t* d_slots,
    int32_t slot,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t layer_idx,
    es_stream_t stream);

/* GDN ABI v2 projection-keep capture for wide speculative verification. */
int es_gdn_proj_keep_capture_v2(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* base_conv_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const int32_t* d_slots,
    int32_t slot,
    int32_t rows,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t layer_idx,
    es_stream_t stream);

/* GDN ABI v2 staged step with projection capture into scratch buffers (batched). */
int es_gdn_step_proj_keep_batch_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    void* spare_conv_state,
    void* spare_ssm_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream);

/* GDN ABI v2 staged step with projection capture into scratch buffers. */
int es_gdn_step_proj_keep_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    void* spare_conv_state,
    void* spare_ssm_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream);

/* GDN ABI v2 in-place replay of accepted prefix from captured projections. */
int es_gdn_proj_replay_v2(
    const void* keep_qkv,
    const void* keep_a,
    const void* keep_b,
    const void* conv_hist_init,
    const void* conv_w,
    const void* conv_b,
    const void* A_log,
    const void* dt_bias,
    void* base_conv_state,
    void* base_ssm_state,
    const int32_t* d_slots,
    int32_t slot,
    int32_t keep,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream);

/* GDN ABI v2 with per-step verify checkpointing (FP32 SSM state). */
es_status_t es_gdn_step_v2_ckpt(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* stage_conv_state,
    void* stage_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems,
    int64_t step_ssm_stride_elems,
    es_stream_t stream);

/* GDN ABI v2 with per-step verify checkpointing (FP16 SSM state). */
es_status_t es_gdn_step_v2_f16state_ckpt(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* stage_conv_state,
    void* stage_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems,
    int64_t step_ssm_stride_elems,
    es_stream_t stream);

/* Fused GDN gated RMSNorm (SiLU) + out_proj suh sign-flip + FWHT-128 (head_dim == 128). */
/* Fused GDN gated RMSNorm (SiLU or Sigmoid) + out_proj suh sign-flip + FWHT-128. */
es_status_t es_gdn_gated_rmsnorm_suh_had_v2_f16(
    const void* y_f16,
    const void* z_f16,
    const void* norm_w_f16,
    const void* suh_f16,
    void* out_f16,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    float eps,
    int32_t is_sigmoid,
    es_stream_t stream);

/* Single-launch commit of checkpointed GDN verify step across all GDN layers for target_slot (FP32 SSM). */
es_status_t es_gdn_commit_step_all(
    void* base_conv,
    void* base_ssm,
    const void* stage_conv,
    const void* stage_ssm,
    int32_t step_idx,
    int32_t target_slot,
    int32_t max_slots,
    int64_t step_conv_stride_elems,
    int64_t step_ssm_stride_elems,
    int64_t conv_elems_per_slot,
    int64_t ssm_elems_per_slot,
    int32_t num_layers,
    es_stream_t stream);

/* Single-launch commit of checkpointed GDN verify step across all GDN layers for target_slot (FP16 SSM). */
es_status_t es_gdn_commit_step_all_f16state(
    void* base_conv,
    void* base_ssm,
    const void* stage_conv,
    const void* stage_ssm,
    int32_t step_idx,
    int32_t target_slot,
    int32_t max_slots,
    int64_t step_conv_stride_elems,
    int64_t step_ssm_stride_elems,
    int64_t conv_elems_per_slot,
    int64_t ssm_elems_per_slot,
    int32_t num_layers,
    es_stream_t stream);

/* Pre-allocate per-(device, stream) GDN decode scratch before CUDA stream capture. */
es_status_t es_gdn_v2_prewarm_scratch(es_stream_t stream);

/* Wave R-A: Fused GDN v2 f16-state decode + gated RMSNorm + suh + FWHT-128. */
es_status_t es_gdn_step_v2_f16state_fused_norm_had(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out_y_scratch,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16, void* out_had,
    float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream);

/* Fused GDN v2 f16-state checkpointed verify + gated RMSNorm + suh + FWHT-128 (seqlen <= 8). */
es_status_t es_gdn_step_v2_f16state_ckpt_fused_norm_had(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out_y_scratch,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16, void* out_had,
    float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream);

/* Wave 34B: Fused GDN v2 int8-state (optional EF4) decode + gated RMSNorm + suh + FWHT-128. */
es_status_t es_gdn_step_v2_int8state_fused_norm_had(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, int8_t* base_ssm_i8, float* base_ssm_scales, uint8_t* base_ssm_err_i4,
    void* stage_conv_state, int8_t* stage_ssm_i8, float* stage_ssm_scales, uint8_t* stage_ssm_err_i4,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out_y_scratch,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16, void* out_had,
    float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream);

/* Wave R-A: DeltaLog deferred GDN recurrent state materialization (arXiv:2608.15533). */
es_status_t es_gdn_deltalog_step_f16state(
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b, const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state, void* conv_ring,
    void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out, int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh,
    int32_t dk, int32_t dv, int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream);

es_status_t es_gdn_deltalog_step_f16state_fused_norm_had(
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b, const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state, void* conv_ring,
    void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out_y_scratch, const void* z_f16, const void* norm_w_f16, const void* suh_f16,
    void* out_had, float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh,
    int32_t dk, int32_t dv, int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream);

es_status_t es_gdn_deltalog_step_f32(
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b, const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state, void* conv_ring,
    void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out, int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh,
    int32_t dk, int32_t dv, int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream);

es_status_t es_gdn_deltalog_flush_all_f16state(
    void* base_conv_state, void* base_ssm_state, const void* conv_ring,
    const void* deltalog_k, const void* deltalog_delta, const void* deltalog_g,
    int32_t* d_log_len, int32_t target_slot, int32_t max_slots,
    int32_t num_gdn_layers, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t window_w, es_stream_t stream);

es_status_t es_gdn_deltalog_flush_all_f32(
    void* base_conv_state, void* base_ssm_state, const void* conv_ring,
    const void* deltalog_k, const void* deltalog_delta, const void* deltalog_g,
    int32_t* d_log_len, int32_t target_slot, int32_t max_slots,
    int32_t num_gdn_layers, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t window_w, es_stream_t stream);

/* Wave R-C: INT8 GDN state, 32K draft lm_head + 4-bit exact screen, ballot MoE verify, raw Top-20 sampler */
es_status_t es_gdn_state_quant_i8(
    const float* ssm_f32, int8_t* ssm_i8, float* ssm_scales,
    int64_t num_rows, int32_t dv, es_stream_t stream);

es_status_t es_gdn_state_dequant_i8(
    const int8_t* ssm_i8, const float* ssm_scales, float* ssm_f32,
    int64_t num_rows, int32_t dv, es_stream_t stream);

es_status_t es_gdn_step_v2_int8state(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, int8_t* base_ssm_i8, float* base_ssm_scales,
    void* stage_conv_state, int8_t* stage_ssm_i8, float* stage_ssm_scales,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream);

/* Wave R-D1: GDN Error-Feedback INT8, SuffixReplay, Unwrite */
int es_gdn_v2_pack_int8_ef_from_f16(
    const void* ssm_f16, int8_t* ssm_i8, float* ssm_scales, uint8_t* ssm_err_i4,
    int64_t num_rows, int32_t dv, es_stream_t stream);

int es_gdn_v2_unpack_int8_ef_to_f16(
    const int8_t* ssm_i8, const float* ssm_scales, const uint8_t* ssm_err_i4,
    void* ssm_f16, int64_t num_rows, int32_t dv, es_stream_t stream);

int es_gdn_v2_decode_int8_ef_f16(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, int8_t* base_ssm_i8, float* base_ssm_scales, uint8_t* base_ssm_err_i4,
    void* stage_conv_state, int8_t* stage_ssm_i8, float* stage_ssm_scales, uint8_t* stage_ssm_err_i4,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream);

int es_gdn_suffix_replay_f16(
    const void* q_anchors, const void* k_anchors, const void* v_anchors,
    const float* alpha_anchors, const float* beta_anchors,
    void* state_out_f16, int n_anchors, int nh_v, int nh_k, int dk, int dv,
    es_stream_t stream);

int es_gdn_unwrite_track_delta_f16(
    void* u_buf_f32, const void* k_f16, float alpha, float beta,
    int nh_v, int nh_k, int dk, int rank, es_stream_t stream);

int es_gdn_unwrite_apply_f16(
    void* state_f16, const void* u_buf_f32, const void* v_buf_f32,
    int nh_v, int dk, int dv, int rank, es_stream_t stream);

es_status_t es_gdn_state_i8_dequant_f16(
    const int8_t* ssm_i8, const void* ssm_scales, void* ssm_f16_out,
    int32_t num_rows, int32_t dv, es_stream_t stream);

/* GDN Extended Ops */
es_status_t es_gdn_deferred_replay_flush_f32(
    float* S,
    const float* q_log,
    const float* k_log,
    const float* v_log,
    const float* g_log,
    const float* b_log,
    float* y_out,
    int n_accepted,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream);

es_status_t es_gdn_tree_spec_conv_verify_f32(
    const float* x_tree,
    const float* conv_state,
    const float* conv_w,
    float* conv_out_tree,
    const float* S_root,
    float* S_tree,
    const float* q_tree,
    const float* k_tree,
    const float* v_tree,
    const float* g_tree,
    const float* b_tree,
    const int32_t* parent_idx,
    float* y_tree,
    int N,
    int C,
    int K,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream);

es_status_t es_gdn_chunk32_bf16_splitk_wy_f32(
    float* S,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* g_f32,
    const float* b_f32,
    float* y_out,
    int T,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream);

es_status_t es_gdn_per_key_channel_decay_pdl_f32(
    float* S,
    const float* q,
    const float* k,
    const float* v,
    const float* g_kc,
    const float* beta,
    float* y_out,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream);

es_status_t es_gdn_state_lossless_encode_f32(
    const float* d_states,
    void* d_packets,
    uint32_t* d_packet_sizes,
    int32_t num_matrices,
    int32_t packet_stride_bytes,
    es_stream_t stream);

es_status_t es_gdn_state_lossless_decode_f32(
    const void* d_packets,
    float* d_states_out,
    int32_t* d_matrix_status,
    int32_t num_matrices,
    int32_t packet_stride_bytes,
    int32_t verify_crc_sync,
    es_stream_t stream);


#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_GDN_CORE_H */
