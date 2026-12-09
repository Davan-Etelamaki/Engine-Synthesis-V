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

/* Exact EXL3 trellis + 128-element FWHT matmul:
 * work_x = FWHT_128(x * suh) -> raw_y = work_x @ dequant(trellis) -> y = FWHT_128(raw_y) * svh. */
es_status_t es_gemv_exl3_had(
    const void* x,
    const void* trellis,
    const void* suh,
    const void* svh,
    void* work_x,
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

/* SealKV: seal a page's FP16 open-tail slots into NVFP4 with per-page K channel mean
   subtraction. Reads the unified per-layer sealkv_fp16 arena ([slot*2]=K,[slot*2+1]=V)
   resolved through page_fp16_slot[phys]; sealed NVFP4 planes stay physical-page indexed. */
es_status_t es_sealkv_seal_page(
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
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

/* Online-dequant NVFP4 paged attention decode (reads SealKV sink/tail FP16 + sealed NVFP4).
 * sealkv_fp16 layout: [num_slots, 2, page_size, num_kv_heads, head_dim] (plane 0 = K, plane 1 = V). */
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

/* Finding A fix: mirror one page's already-committed tokens from the per-layer
 * NVFP4 planes into its freshly assigned FP16 slot (exact recompute of the
 * decode reader's dequant path; the per-token fp16 append polishes the newest
 * entry afterwards). Row-0/single-sequence descriptor. */
es_status_t es_nvfp4_mirror_page(
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    void* sealkv_fp16,
    const EsGraphDesc* desc,
    int32_t page_idx,
    int32_t phys,
    int32_t slot,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream);

/* NVFP4 paged attention prefill (causal flash-style over paged NVFP4 KV cache). */
es_status_t es_nvfp4_paged_attn_prefill(    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    void* out,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    es_stream_t stream);

/* TALA Base+Stage Gated Delta Net step.
 * qkvz: [bsz, seqlen, 4, num_heads, head_dim] (Q, K, V, Z)
 * conv_w: [3 * num_heads * head_dim, 4], conv_b: [3 * num_heads * head_dim] (optional)
 * base/stage_conv_state: [slots, 3 * num_heads * head_dim, 4] fp16
 * base/stage_ssm_state:  [slots, num_heads, head_dim, head_dim] fp32
 * staged_mode: 0 = commit on base; 1 = init stage from base + run; 2 = continue stage; 3 = commit stage -> base. */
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

/* MoE routing + dynamic top_k confidence pruning + grouped GEMV (graph-safe, shared-mem routed).
 * expert_weights: [num_experts, hidden_dim, hidden_dim] fp16. */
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

/* QSA sparse indexer top-k selection.
 * q_idx: [bsz, 64] fp16 (or NULL for sink+recent fallback)
 * k_idx: contiguous [sum_b n_pages(b), 64] fp8 e4m3 pooled page keys (or NULL) */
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

/* RMSNorm FP16 with optional residual add (residual += x) and +1 weight bias (QSA norm). */
es_status_t es_rmsnorm_f16(
    const void* x,
    const void* weight,
    void* residual,
    void* out,
    int32_t rows,
    int32_t hidden_dim,
    float eps,
    int32_t add_residual,
    int32_t unit_offset,
    es_stream_t stream);

/* Partial NEOX RoPE + YaRN frequency scaling (rotary_dim <= head_dim). */
es_status_t es_rope_yarn_f16(
    void* q,
    void* k,
    const int32_t* d_positions,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float base_theta,
    float yarn_scale,
    float yarn_attn_factor,
    float beta_fast,
    float beta_slow,
    int32_t orig_max_pos,
    es_stream_t stream);

/* SwiGLU activation: out = silu(gate) * up (FP16). */
es_status_t es_swiglu_f16(
    const void* gate,
    const void* up,
    void* out,
    int32_t rows,
    int32_t inter_dim,
    es_stream_t stream);

/* Append new K/V tokens into SealKV FP16 staging slots: [num_slots, 2, page_size, num_kv_heads, head_dim]. */
es_status_t es_kv_append_fp16(
    const void* k_new,
    const void* v_new,
    void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream);

/* Append and online-quantize new K/V tokens directly into NVFP4 paged KV pool. */
es_status_t es_kv_append_nvfp4(
    const void* k_new,
    const void* v_new,
    void* k_nvfp4,
    void* k_scales_e4m3,
    const void* k_mean_fp16,
    void* v_nvfp4,
    void* v_scales_e4m3,
    const EsGraphDesc* desc,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream);

/* QSA stage raw_k into NVFP4 + pooled FP8 E4M3 block keys covering (seqlen + cr - 2) / cr + 1 blocks. */
es_status_t es_qsa_stage_and_pool(
    const void* k_new,
    void* k_nvfp4,
    void* k_scales_e4m3,
    void* k_pooled_e4m3,
    const int32_t* d_seqlens,
    const int32_t* d_block_table,
    int32_t bsz,
    int32_t new_tokens,
    int32_t max_seq_pages,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t cr,
    es_stream_t stream);

/* Device-side repetition + presence + frequency penalties, top-k/top-p sampling, and logprobs. */
es_status_t es_sample_top_k_p(
    float* logits,
    const int32_t* d_history,
    const int32_t* d_hist_lens,
    int32_t* d_out_tokens,
    float* d_out_logprobs,
    int32_t bsz,
    int32_t vocab_size,
    int32_t history_stride,
    float temperature,
    int32_t top_k,
    float top_p,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty,
    uint64_t rng_seed,
    es_stream_t stream);

/* MTP draft head: fuse hidden + tok_emb via proj_w -> next_hidden_out (+ optional lm_head logits & argmax draft). */
es_status_t es_mtp_draft_step(
    const void* hidden,
    const void* tok_emb,
    const void* proj_w,
    const void* norm_w,
    const void* lm_head_w,
    void* next_hidden_out,
    float* logits_out,
    int32_t* draft_tok_out,
    int32_t bsz,
    int32_t hidden_dim,
    int32_t vocab_size,
    float rms_eps,
    es_stream_t stream);

/* FP16 embedding lookup: out[r, :] = embed_w[d_token_ids[r], :]. */
es_status_t es_embed_lookup_f16(
    const int32_t* d_token_ids,
    const void* embed_w,
    void* out,
    int32_t rows,
    int32_t hidden_dim,
    int32_t vocab_size,
    es_stream_t stream);

/* In-place FP16 residual addition: dst[i] += addend[i]. */
es_status_t es_residual_add_f16(
    void* dst,
    const void* addend,
    int32_t elems,
    es_stream_t stream);

/* In-place per-row gate-scaled residual add: dst[r,i] += gate_row[r] * addend[r,i] (FP16). */
es_status_t es_gate_scaled_residual_add_f16(
    void* dst,
    const void* addend,
    const float* gate_row,
    int32_t rows,
    int32_t hidden_dim,
    es_stream_t stream);

/* In-place per-head RMSNorm on [rows, num_heads, head_dim] FP16 with shared weight [head_dim]. */
es_status_t es_rmsnorm_per_head_f16(
    void* x,
    const void* weight,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    float eps,
    int32_t unit_offset,
    es_stream_t stream);

/* Grouped RMSNorm on FP32 [rows_total, group_dim] (row-major [row][group]), FP16 out.
 * Slice s uses weight[s % num_groups] (weight is [num_groups, group_dim]).
 * unit_offset adds 1.0 to each weight element (unit_bias convention). */
es_status_t es_rmsnorm_grouped_f32_f16(
    const void* x,
    const void* weight,
    void* out_f16,
    int32_t rows_total,
    int32_t num_groups,
    int32_t group_dim,
    float eps,
    int32_t unit_offset,
    es_stream_t stream);

/* Cast FP16 vector to FP32: dst[i] = (float)src[i]. */
es_status_t es_cast_f16_to_f32(
    const void* src,
    float* dst,
    int32_t elems,
    es_stream_t stream);

/* Qwen4Exp: broadcast FP16 hidden [rows, hidden_dim] into FP32 residual streams [rows, hc_mult, hidden_dim]. */
es_status_t es_hc_expand_f32(
    const void* x_f16,
    float* streams_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream);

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

/* Qwen4Exp attention interleaved sigmoid gate:
 * attn_out[r, h, d] = attn_in[r, h, d] * sigmoid(q_interleaved[r, h, 1, d]). */
es_status_t es_attn_sigmoid_gate_f16(
    const void* q_interleaved,
    const void* attn_in,
    void* attn_out,
    int32_t rows,
    int32_t num_q_heads,
    int32_t head_dim,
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

/* Qwen4Exp MoE router FP32 dot product + top-k softmax + optional shared_expert_gate sigmoid. */
es_status_t es_moe_topk_f32(
    const void* hidden_f16,
    const void* gate_w_f16,
    int32_t* out_expert_ids,
    float* out_weights,
    float* out_shared_gate,
    const void* shared_gate_w_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float conf_prune_thresh,
    es_stream_t stream);

/* Qwen4Exp grouped EXL3 Hadamard+trellis SwiGLU MoE experts -> weighted sum in out_f16.
 * scratch must hold at least rows * top_k * inter_dim * sizeof(uint16_t) bytes. */
es_status_t es_moe_experts_exl3(
    const void* hidden_f16,
    const int32_t* d_expert_ids,
    const float* d_weights,
    const void* const* d_gate_trellis,
    const void* const* d_gate_suh,
    const void* const* d_gate_svh,
    const void* const* d_up_trellis,
    const void* const* d_up_suh,
    const void* const* d_up_svh,
    const void* const* d_down_trellis,
    const void* const* d_down_suh,
    const void* const* d_down_svh,
    void* scratch,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    int32_t bpw,
    int32_t cb,
    es_stream_t stream);

/* Plain dense 16-bit GEMV (run_linear generic leg): y = x @ W^T, W row-major
 * [n_dim,k_dim], no scale operands, fp32 accumulation. dtype: 0 = f16 device
 * storage (BF16 sources are converted to f16 bits by staging); 1 = native
 * bf16 storage, reserved (returns ES_ERR_UNSUPPORTED until a native path
 * exists for R4/EG2). */
es_status_t es_gemv_dense(
    const void* x,
    const void* w,
    void* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t dtype,
    es_stream_t stream);

/* ── R-10(1): fused PLE injection (es_ple.cu) ───────────────────────────── */
/* Whole-pass PLE injection over segment-major rows: row r belongs to slot
 * slot_ids[r/rps] with intra-segment index i = r%rps; tmp buffers are
 * [rows][*] f32. Phase A projections (key/val from ple_emb through f16
 * weight packs + RMSNorm-style unit-offset gains), Phase B gate/modulation
 * into streams, Phase C causal conv1d with rolling state (silu), Phase D
 * next-arena ring update + per-segment D2D copyback into state. Disable legs
 * with conv1d == NULL || k_sz <= 0 (conv) and win <= 0 (state update).
 * Requires streams_f32 device pointer; CPU builds resolve via stub to
 * ES_ERR_UNSUPPORTED and callers must fall back to the CPU path. */
es_status_t es_ple_inject_f32(
    float* streams_f32,
    const float* ple_emb,
    const void* key_proj,
    const void* val_proj,
    const void* norm_key,
    const void* norm_qry,
    const void* norm_cnv,
    const void* conv1d,
    float* tmp_key,
    float* tmp_val,
    float* tmp_gated,
    float* state,
    float* state_next,
    const int32_t* slot_ids,
    int32_t rows,
    int32_t rps,
    int32_t nseg,
    int32_t ple_dim,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t win,
    int32_t k_sz,
    int32_t dilation,
    int32_t norm_key_len,
    int32_t norm_qry_len,
    int32_t norm_cnv_len,
    int32_t conv_len,
    float eps,
    float gate_scale,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_H */
