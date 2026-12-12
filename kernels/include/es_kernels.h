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

/* Fixed-address device descriptor for bucketed CUDA-graph replay. */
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

/* Thread-safe private-scratch FP16 EXL3 matmul (no shared global scratch, no NVFP4 re-quant). */
es_status_t es_gemv_exl3_had_f16_scratch(
    const void* x,
    const void* trellis,
    const void* suh,
    const void* svh,
    void* work_x,
    void* w_f16_scratch,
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
    const int32_t* d_topk_indices,
    int32_t top_k,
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

/* L2 cache persistence window (cudaAccessPolicyWindow) for hot weight/state residency. */
es_status_t es_set_l2_persist_window(
    void* base_ptr,
    uint64_t num_bytes,
    float hit_ratio,
    es_stream_t stream);

es_status_t es_reset_l2_persist_window(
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
/* Hyperconnections GatedResidual mix (ping-pong post slots). */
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

/* In-place GPU uint32 bitmask logit masking (XGrammar style): sets disallowed logits to -INFINITY. */
es_status_t es_apply_token_bitmask_f32(
    float* logits,
    const uint32_t* bitmask,
    int32_t vocab_size,
    int32_t rows,
    es_stream_t stream);

/* Fused GPU temperature scaling + min-p logit filter (FlashInfer style): 1 block per row. */
es_status_t es_min_p_filter_f32(
    float* logits,
    int32_t vocab_size,
    int32_t rows,
    float min_p,
    float inv_temp,
    es_stream_t stream);

es_status_t es_top_k_p_filter_f32(
    float* logits,
    int32_t vocab_size,
    int32_t rows,
    float temperature,
    int32_t top_k,
    float top_p,
    es_stream_t stream);

/* Zero-copy mapped pinned host memory allocation/free (Jetson Orin sm_87 unified memory). */
es_status_t es_host_alloc_mapped(
    void** host_ptr,
    void** dev_ptr,
    uint64_t bytes);

es_status_t es_host_free_mapped(
    void* host_ptr);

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

/* De-interleave fused Q+Gate [rows, num_q_heads, 2 * head_dim] (FP16) into
 * q_out [rows, num_q_heads, head_dim] and optional gate_out [rows, num_q_heads, head_dim]. */
es_status_t es_deinterleave_q_gate_f16(
    const void* q_gate_interleaved,
    void* q_out,
    void* gate_out,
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
/* Mixed per-expert / per-projection EXL3 MoE experts:
 * gate_up_bpw in 1..8 selects uniform gate+up bit-width; 0 reads per-expert d_gate_bpw/d_up_bpw.
 * down_bpw in 1..8 selects uniform down bit-width; 0 reads per-expert d_down_bpw. */
es_status_t es_moe_experts_exl3_mixed(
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
    int32_t gate_up_bpw,
    int32_t down_bpw,
    const uint8_t* d_gate_bpw,
    const uint8_t* d_up_bpw,
    const uint8_t* d_down_bpw,
    int32_t cb,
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

/* RetroAttention in-place FP16 output revision with FP32 accumulation:
 * attn_out[r, h, d] = (1.0f - alpha[r, h]) * attn_out[r, h, d] + alpha[r, h] * delta_out[r, h, d]. */
es_status_t es_retro_attn_revise_f16(
    void* attn_out,
    const void* delta_out,
    const float* alpha_weights,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    es_stream_t stream);

/* CompressKV GQA Semantic Retrieval Head (SRH) scorer: 1 block per Q head,
 * computes normalized dot product between q[qh] and k_sink[kvh] into head_scores[qh]. */
es_status_t es_compute_srh_head_scores_f32(
    const void* q,
    const void* k_sink,
    float* head_scores,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream);

/* PHOTON bottom-up context chunker: compresses each chunk_size fine FP16 K/V tokens
 * into 1 coarse latent K/V token via energy-weighted pooling in FP32, writing FP16. */
es_status_t es_photon_chunk_compress_f16(
    const void* k_fine,
    const void* v_fine,
    void* k_coarse,
    void* v_coarse,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream);

/* PHOTON top-down hierarchical decode attention: combines coarse latent stream (coarse_len)
 * and chunk-local fine window (fine_len) in a single online-softmax pass. */
es_status_t es_photon_hier_attn_decode_f16(
    const void* q,
    const void* k_fine,
    const void* v_fine,
    const void* k_coarse,
    const void* v_coarse,
    void* out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

/* PHOTON FP32 hyperconnection stream compressor: pools prefix rows by stride while preserving tail_keep rows verbatim. */
es_status_t es_photon_compress_streams_f32(
    const float* streams_in,
    float* streams_out,
    int32_t rows_in,
    int32_t tail_keep,
    int32_t stride,
    int32_t hidden_dim,
    int32_t hc_mult,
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

/* Bulk GPU BF16 -> FP16 cast for raw BF16 PLE staging. */
es_status_t es_cast_bf16_to_f16(
    const void* src_bf16,
    void* dst_f16,
    int64_t n,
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

/* Commit a specific checkpointed verify step from GDN verify ring -> base (FP32 SSM state). */
/* Commit a specific checkpointed verify step from GDN verify ring -> base (FP16 SSM state). */
/* Pre-allocate MoE grouping and FP32 accumulation workspace for up to max_rows * top_k. */
es_status_t es_moe_prealloc_workspace(
    int32_t max_rows,
    int32_t hidden_dim,
    int32_t top_k,
    es_stream_t stream);

/* Fused dual EXL3 Hadamard GEMV (e.g. GDN in_proj_qkv + in_proj_z). */
es_status_t es_gemv_exl3_had_dual(
    const void* x_f16,
    const void* trellis_a,
    const void* suh_a,
    const void* svh_a,
    void* y_a_f16,
    int32_t n_a,
    int32_t bpw_a,
    const void* trellis_b,
    const void* suh_b,
    const void* svh_b,
    void* y_b_f16,
    int32_t n_b,
    int32_t bpw_b,
    int32_t rows,
    int32_t k,
    int32_t cb,
    es_stream_t stream);

/* Fused dual dense FP16 GEMV (e.g. GDN in_proj_a + in_proj_b). */
es_status_t es_gemv_dense_dual(
    const void* x_f16,
    const void* w_a_f16,
    void* y_a_f16,
    int32_t n_a,
    const void* w_b_f16,
    void* y_b_f16,
    int32_t n_b,
    int32_t rows,
    int32_t k,
    es_stream_t stream);

/* Fused Q+Gate/K/V EXL3 Hadamard GEMV with on-the-fly Q/Gate de-interleave. */
es_status_t es_gemv_exl3_had_qkv_deinterleave(
    const void* x_f16,
    const void* q_trellis,
    const void* q_suh,
    const void* q_svh,
    void* q_out_f16,
    void* gate_out_f16,
    int32_t q_n,
    int32_t q_bpw,
    int32_t head_dim,
    const void* k_trellis,
    const void* k_suh,
    const void* k_svh,
    void* k_out_f16,
    int32_t k_n,
    int32_t k_bpw,
    const void* v_trellis,
    const void* v_suh,
    const void* v_svh,
    void* v_out_f16,
    int32_t v_n,
    int32_t v_bpw,
    int32_t rows,
    int32_t k,
    int32_t cb,
    es_stream_t stream);

/* Fused EXL3 Hadamard lm_head GEMV + greedy argmax directly into d_out_tok. */
es_status_t es_gemv_exl3_argmax_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh,
    const void* svh,
    int32_t* d_out_tok,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    const uint16_t* d_hot_blocks,
    int32_t num_hot_blocks,
    es_stream_t stream);

/* MoE router top-k with shared expert appended at slot top_k (expert id = num_experts). */
es_status_t es_moe_topk_with_shared_f32(
    const void* hidden_f16,
    const void* router_w_f16,
    const void* shared_gate_w_f16,
    int32_t* out_expert_ids,
    float* out_weights,
    float* out_shared_gate,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    int32_t norm_topk_prob,
    es_stream_t stream);

/* Fused Q/K RMSNorm + YaRN RoPE + NVFP4/FP16-ring KV append. */
/* Quest QSA Top-K v2 using per-page FP16 min/max key envelopes. */
/* Fused attention sigmoid gate + o_proj suh sign-flip + FWHT-128. */
es_status_t es_attn_sigmoid_gate_suh_had_f16(
    const void* attn_f16,
    const void* gate_f16,
    const void* suh_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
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

/* Fused Q/K RMSNorm + YaRN RoPE + SealKV FP16/NVFP4 KV append (v2 with unit_offset, orig_max, page_fp16_slot). */
es_status_t es_qk_norm_rope_kv_append_v3(
    void* q_f16,
    void* k_f16,
    const void* v_f16,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* d_positions,
    const int32_t* d_block_table,
    const int32_t* d_page_fp16_slot,
    int32_t max_blocks,
    void* k_nvfp4,
    void* k_scales,
    void* v_nvfp4,
    void* v_scales,
    void* k_fp16_ring,
    void* v_fp16_ring,
    void* k_mean_fp16,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t tail_pages,
    int32_t rotary_dim,
    float theta,
    float yarn_factor,
    float yarn_mscale,
    float orig_max,
    float eps,
    int32_t unit_offset,
    void* k_pooled_minmax,
    const int32_t* d_slots,
    int32_t qsa_max_blocks,
    es_stream_t stream);

/* Wide multi-row causal paged attention over NVFP4 + SealKV FP16 cache. */
es_status_t es_nvfp4_paged_attn_wide_verify(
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
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t local_tail_pages,
    int32_t rows,
    es_stream_t stream);

/* Wide multi-row causal paged attention with fused sigmoid gate and Hadamard rotation. */
es_status_t es_nvfp4_paged_attn_wide_verify_gated(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    const void* gate_buf,
    const void* o_suh,
    void* out_had,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t local_tail_pages,
    int32_t rows,
    es_stream_t stream);

/* Multi-row causal Split-KV GQA decode attention over NVFP4 + SealKV FP16 cache.
 * prefer_shared_kv: 1 = force shared-KV kernel (rows 2..4), 0 = force rows-grid kernel, <0 = auto (est_kv_toks >= 2048). */
es_status_t es_nvfp4_paged_attn_decode_mr_ex(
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
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t rows,
    int32_t prefer_shared_kv,
    es_stream_t stream);

/* Multi-row causal Split-KV GQA decode attention over NVFP4 + SealKV FP16 cache. */
es_status_t es_nvfp4_paged_attn_decode_mr(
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
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t rows,
    es_stream_t stream);

/* 1-pass NVFP4 + SealKV FP16 paged KV dequantization into flat FP16 [kv_len, num_kv_heads, head_dim]. */
/* FlashAttention-2 flat FP16 causal GQA prefill kernel. */
es_status_t es_flash_attn_prefill_flat_f16(
    const void* q_f16,
    const void* k_flat_f16,
    const void* v_flat_f16,
    void* out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    es_stream_t stream);

/* Wave R-A: Fused paged decode attention + sigmoid gate + suh + FWHT-128. */
es_status_t es_nvfp4_paged_attn_decode_gated_suh_had(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    es_stream_t stream);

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

/* Wave R-A: Lossless MTP shortlist lm_head block prototype builder + dynamic selector. */
es_status_t es_mtp_build_block_prototypes_exl3_f16(
    const void* trellis, const void* suh, const void* svh,
    void* block_proto_f16, int32_t k, int32_t n, int32_t bpw, int32_t cb,
    es_stream_t stream);

es_status_t es_mtp_select_hot_blocks_f16(
    const void* x_f16, const void* block_proto_f16,
    const uint16_t* pinned_blocks, int32_t num_pinned,
    uint16_t* out_hot_blocks, int32_t num_hot_blocks,
    int32_t nb, int32_t hidden_dim, es_stream_t stream);

/* Wave R-A: SealKV KVarN outlier-aware seal + k_mean/k_std-restoring dequant. */
es_status_t es_sealkv_seal_page_kvarn(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16, void* k_std_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream);

es_status_t es_nvfp4_dequant_kv_layer_f16_kvarn(
    const void* k_nvfp4, const void* k_scales,
    const void* k_mean_fp16, const void* k_std_fp16,
    const void* v_nvfp4, const void* v_scales,
    const void* k_fp16_ring, const void* v_fp16_ring,
    const int32_t* d_block_table, const int32_t* d_page_fp16_slot,
    void* k_flat_f16, void* v_flat_f16,
    int32_t kv_len, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, es_stream_t stream);

/* Wave R-B: Blackwell EXL3->NVFP4 native block-scaled prefill toggle (arXiv:2609.26333). */
void es_set_prefill_nvfp4_enabled(int32_t enabled);
int32_t es_get_prefill_nvfp4_enabled(void);

/* Wave R-B: MoE-Spec verification-time expert budgeting (arXiv:2602.16052). */
es_status_t es_moe_spec_budget_f32(
    int32_t* expert_ids, float* expert_weights,
    int32_t rows, int32_t stride, int32_t top_k,
    int32_t num_experts, int32_t budget_b, es_stream_t stream);

/* Wave R-B: TreeWY paged decode attention + KV compaction + PLE tree verify/commit (arXiv:2608.20961). */
es_status_t es_nvfp4_paged_attn_decode_tree(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices,
    int32_t top_k, int32_t rows, const uint16_t* d_tree_mask, es_stream_t stream);

es_status_t es_kv_compact_accepted_path(
    void* k_nvfp4, void* k_scales_e4m3, void* v_nvfp4, void* v_scales_e4m3,
    void* sealkv_fp16, const int32_t* page_fp16_slot, const int32_t* d_block_table,
    const int32_t* d_accept_path, int32_t base_kv, int32_t keep_n, int32_t kv_num_layers,
    int64_t layer_k_stride, int64_t layer_ks_stride, int64_t layer_v_stride,
    int64_t layer_vs_stride, int64_t layer_sk_stride, int32_t max_seq_pages,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream);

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

/* Wave R-B: TriangleMix sparse QSA prefill (arXiv:2507.21526) & UniPrefill (arXiv:2605.06221). */
es_status_t es_flash_attn_prefill_triangle_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    int32_t sink_tokens, int32_t window_tokens, int32_t last_full_tokens, es_stream_t stream);

es_status_t es_flash_attn_prefill_scored_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    float* d_block_scores, es_stream_t stream);

es_status_t es_uniprefill_select_and_compact_f32(
    const float* d_block_scores, float* streams_f32, int32_t* d_positions,
    int32_t* h_out_kept_rows, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t block_size, int32_t sink_blocks, int32_t tail_blocks,
    float keep_ratio, es_stream_t stream);

es_status_t es_kv_append_nvfp4_indexed(
    const void* k_new, const void* v_new, void* k_nvfp4, void* k_scales_e4m3,
    const void* k_mean_fp16, void* v_nvfp4, void* v_scales_e4m3,
    const EsGraphDesc* desc, const int32_t* d_positions,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream);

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

es_status_t es_build_draft_lm_head_32k_exl3(
    const void* trellis, const void* suh, const void* svh,
    int8_t* out_w_i8, void* out_scales_f16, int32_t* out_token_ids,
    int32_t k, int32_t n, int32_t bpw, int32_t cb, int32_t draft_vocab_n,
    es_stream_t stream);

es_status_t es_draft_lm_head_32k_argmax_v2(
    const void* x_f16, const int8_t* draft_w_i8, const void* draft_scales_f16,
    const int32_t* draft_token_ids, int32_t draft_vocab_n,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    const int32_t* d_supp_blocks, const int32_t* d_num_supp_blocks,
    int32_t k, int32_t n, int32_t bpw, int32_t cb,
    int32_t* d_out_token, es_stream_t stream);

es_status_t es_build_lm_head_screen_4bit_exl3(
    const void* trellis, const void* suh, const void* svh,
    uint8_t* out_hi_nibbles, void* out_scales_f16,
    int32_t k, int32_t n, int32_t bpw, int32_t cb, es_stream_t stream);

es_status_t es_lm_head_screen_argmax_f16(
    const void* x_f16, const uint8_t* hi_nibbles, const void* scales_f16,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    int32_t k, int32_t n, int32_t bpw, int32_t cb,
    int32_t* d_out_token, es_stream_t stream);

void es_set_moe_ballot_verify_enabled(int32_t enabled);
int32_t es_get_moe_ballot_verify_enabled(void);

es_status_t es_sample_top_k_p_raw_f16(
    const void* logits_f16, int32_t vocab_size,
    float temperature, int32_t top_k, float top_p, uint64_t rng_seed,
    int32_t* d_out_token, es_stream_t stream);

/* Audit-fix: Slot-indexed multi-head QSA sparse + PHOTON fine-tail & coarse-to-fine page selector */
es_status_t es_qsa_stage_and_pool_v2(
    const void* k_new, void* k_pooled_minmax, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t bsz, int32_t new_tokens, int32_t max_blocks,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream);

es_status_t es_qsa_topk_v3(
    const void* q_f16, const void* k_minmax_f16, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t* d_topk_indices, int32_t bsz, int32_t max_blocks,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t topk_n, es_stream_t stream);

es_status_t es_photon_tail_append_f16(
    const void* k_new, const void* v_new, void* k_fine_ring, void* v_fine_ring,
    const int32_t* d_positions, int32_t rows, int32_t tail_cap,
    int32_t num_kv_heads, int32_t head_dim, es_stream_t stream);

es_status_t es_photon_select_pages_f16(
    const void* q_f16, const void* k_coarse_f16, const int32_t* d_seqlens,
    int32_t* d_topk_pages, int32_t coarse_len, int32_t chunk_size, int32_t page_size,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t topk_pages, es_stream_t stream);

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

/* Wave R-D2: Four Over Six (4/6) NVFP4 + LDA MoE */
void es_set_nvfp4_4over6_enabled(int en);
int es_get_nvfp4_4over6_enabled(void);
void es_set_moe_lda_enabled(int en);
int es_get_moe_lda_enabled(void);

/* Wave R-D3: Hydragen, RelaxKV, SpeCache, PillarAttn */
int es_hydragen_shared_prefix_qsa_f16(
    const void* q_f16, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const int32_t* shared_page_ids, int n_shared_pages, int shared_len, int B, int num_q_heads,
    int num_kv_heads, int head_dim, int page_size, float scale, void* o_prefix_f16,
    float* lse_prefix_f32, es_stream_t stream);

int es_hydragen_merge_prefix_suffix_f16(
    const void* o_pfx_f16, const float* lse_pfx, const void* o_sfx_f16, const float* lse_sfx,
    void* o_out_f16, int B, int num_q_heads, int head_dim, es_stream_t stream);

int es_relaxkv_rerope_k_f16(
    const void* k_in_f16, void* k_out_f16, int num_tokens, int num_kv_heads,
    int head_dim, int rot_dim, int delta_pos, float rope_theta, float yarn_mscale,
    es_stream_t stream);

int es_specache_pack_k_2bit(
    const void* k_page_mean_f16, uint8_t* out_codes_2bit, void* out_scale_zero_f16,
    int num_pages, int num_kv_heads, int head_dim, es_stream_t stream);

int es_specache_score_pages_2bit(
    const void* q_f16, const uint8_t* codes_2bit, const void* scale_zero_f16,
    float* out_scores_f32, int num_pages, int num_q_heads, int num_kv_heads,
    int head_dim, es_stream_t stream);

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores, float* ema_page_scores, int num_pages,
    float ema_decay, es_stream_t stream);

int es_pillar_select_topk_pages(
    const float* ema_page_scores, int32_t* out_page_indices, int num_pages,
    int top_k, int sink_pages, int recent_pages, es_stream_t stream);

/* Batched logit bias & INT8->FP16 GDN state dequant */
es_status_t es_apply_logit_bias_f32(
    float* logits, const int32_t* d_ids, const float* d_deltas,
    int32_t n, int32_t vocab_size, es_stream_t stream);

es_status_t es_gdn_state_i8_dequant_f16(
    const int8_t* ssm_i8, const void* ssm_scales, void* ssm_f16_out,
    int32_t num_rows, int32_t dv, es_stream_t stream);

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

/* SealKV split-KV runtime cap and Async-Attn prefill shift */
void es_set_sealkv_max_splits(int32_t max_splits);

es_status_t es_async_attn_shift_prefill_f16(
    const void* in_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shift_n,
    es_stream_t stream);

/* LoopCD extrapolation, batch DMA, QSA trained indexer, 3D MRoPE, deterministic mode, turbo, frontier, and Vision ops */
int es_lm_head_screen_topk_batch_f16(
    int* out_ids,
    float* out_logits,
    const void* x_f16,
    const void* w_f16,
    int rows,
    int vocab,
    int hidden,
    int top_k,
    void* stream);

int es_spec_leviathan_verify_f16(
    int* out_accepted_count,
    int* out_bonus_token,
    const void* target_logits_f16,
    const int* draft_tokens,
    const float* draft_probs,
    int draft_len,
    int vocab,
    float temperature,
    float top_p,
    int top_k,
    unsigned long long seed,
    void* stream);

int es_spec_leviathan_accept_f32(
    int* out_accepted_count,
    float* logits_f32,
    const int* draft_tokens,
    int draft_len,
    int vocab,
    float temperature,
    unsigned long long seed,
    void* stream);

int es_loopcd_extrapolate_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    int n_rows,
    int dim,
    float omega,
    int preserve_rms,
    void* stream);

int es_lora_apply_f16(
    void* y_f16,
    const void* x_f16,
    const void* lora_a_f16,
    const void* lora_b_f16,
    int rows,
    int in_dim,
    int out_dim,
    int rank,
    float scale,
    void* stream);

int es_memcpy_batch_async(
    void** dsts,
    const void** srcs,
    const uint64_t* sizes,
    int count,
    int kind,
    void* stream);

int es_green_ctx_create_pair(
    int decode_sms,
    int prefill_sms,
    void** out_decode_stream,
    void** out_prefill_stream,
    int* out_active);

int es_green_ctx_destroy_pair(void* decode_stream, void* prefill_stream);

int es_attn_cluster_decode_f16(
    void* out_f16,
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    const void* gate_f16,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    void* stream);

int es_gr_cluster_norm_down_f16(
    void* out_f16,
    const void* streams_f16,
    const void* norm_w_f16,
    const void* down_w_f16,
    int rows,
    int n_streams,
    int dim,
    float eps,
    void* stream);

int es_moe_expdec_smem_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_f16,
    int rows,
    int in_dim,
    int out_dim,
    void* stream);

int es_moe_reduce_gated_shared_f16(
    void* out_f16,
    const void* routed_f16,
    const float* weights_f32,
    const void* shared_f16,
    const void* shared_gate_f16,
    int rows,
    int top_k,
    int dim,
    int deterministic,
    void* stream);

int es_moe_share_redirect_ids(
    int* expert_ids,
    float* expert_weights,
    int batch_size,
    int top_k,
    int num_experts,
    float min_ratio,
    void* stream);

int es_gemm_fp8_rowscaled_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_fp8_e4m3,
    const float* row_scales,
    int rows,
    int in_dim,
    int out_dim,
    void* stream);

int es_spec_select_bucket_dev(
    int* out_bucket,
    const float* draft_conf,
    int max_draft,
    float thresh,
    void* stream);

int es_gdn_fold_bg_copy(
    void* dst_state,
    const void* src_state,
    unsigned long long bytes,
    int max_ctas,
    void* aux_stream);

int es_qsa_indexer_compress_4tok_f16(
    void* dst_blocks_f16,
    const void* src_keys_f16,
    int num_tokens,
    int n_heads,
    int head_dim,
    int compress_ratio,
    void* stream);

int es_qsa_indexer_score_topk_f16(
    int* out_block_ids,
    float* out_scores,
    int* hot_page_recency,
    const void* q_idx_f16,
    const void* k_blocks_f16,
    const void* head_weights_f16,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    int page_blocks,
    int token_pos,
    void* stream);

int es_rope_mrope_3d_yarn_f16(
    void* q_f16, void* k_f16,
    const int* pos_t, const int* pos_h, const int* pos_w,
    int n_toks, int n_q_heads, int n_kv_heads, int head_dim, int rot_dim,
    int sec_t, int sec_h, int sec_w, float rope_theta, float yarn_factor,
    float yarn_attn_factor, float beta_fast, float beta_slow, int orig_max_pos,
    void* stream);

int es_set_deterministic_mode(int enabled);
int es_get_deterministic_mode(void);

int es_vision_layernorm_f16(
    void* dst_f16, const void* src_f16, const void* w_f16, const void* b_f16,
    int rows, int dim, float eps, void* stream);

int es_vision_add_bias_f16(
    void* dst_f16, const void* bias_f16, int rows, int dim, void* stream);

int es_vision_add_residual_f16(
    void* dst_f16, const void* add_f16, int n, void* stream);

int es_vision_gelu_tanh_f16(
    void* dst_f16, const void* src_f16, int n, void* stream);

int es_vision_rope_2d_f16(
    void* q_f16, void* k_f16, const void* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, void* stream);

int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, void* stream);

int es_vision_bf16_to_f16(
    void* dst_f16, const void* src_bf16, int n, void* stream);

int es_vision_split_qkv_f16(
    void* q_f16, void* k_f16, void* v_f16, const void* qkv_f16,
    int seq_len, int hidden_size, void* stream);

int es_vision_resize_norm_patchify_f16(
    void* dst_patches_f16,
    const unsigned char* src_rgb_u8,
    int src_h, int src_w,
    int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2,
    void* stream);

/* ============================================================================
 * Extended CUDA Kernel Exports (39 entry points + 3 descriptor structs)
 * ============================================================================ */

#if !defined(__CUDACC__)
typedef struct es_verify_packet_t {
    int32_t width;        /* 2, 4, or 8 */
    int32_t seq_id;
    int32_t base_pos;
    int32_t flags;
    int32_t draft_ids[8];
} es_verify_packet_t;

typedef struct es_graph_registry_profile_t {
    int32_t sm_arch;              /* e.g. 120, 90, 89, 86, 80 */
    int32_t max_graph_batch;      /* cliff-aware max captured batch */
    int32_t supports_pdl;         /* 1 on sm_90+ */
    int32_t supports_cond_switch; /* 1 on CUDA 12.4+/13.1+ */
    int32_t verify_buckets[3];    /* {2, 4, 8} */
    int32_t l2_persist_mib;       /* SKU L2 persist cap in MiB */
} es_graph_registry_profile_t;

typedef struct es_kv_sku_tuning_plan_t {
    int32_t decode_wave_target;   /* max(192, sms * 4) */
    int32_t l2_arena_mib;         /* per-SKU L2 arena MiB */
    int32_t prompt_rows;          /* dynamic PROMPT_ROWS (32 / 64 / 128) */
    int32_t swa_4warp_smem_bytes; /* static smem bytes (<= 38144) */
    int32_t num_graph_buckets;
    int32_t graph_buckets[10];
} es_kv_sku_tuning_plan_t;
#else
typedef struct es_verify_packet_t es_verify_packet_t;
typedef struct es_graph_registry_profile_t es_graph_registry_profile_t;
typedef struct es_kv_sku_tuning_plan_t es_kv_sku_tuning_plan_t;
#endif

/* MoE Fused Routing */
es_status_t es_moe_singleton_share_f32(
    int32_t* expert_ids,
    float* expert_weights,
    const float* router_logits,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t min_rows_thresh,
    float max_logit_delta,
    int32_t* out_swapped_count,
    es_stream_t stream);

es_status_t es_moe_route_prior_soft_keep_f32(
    const float* router_logits,
    const uint8_t* resident_mask,
    const float* prior_bias,
    int32_t* out_expert_ids,
    float* out_weights,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    float resident_bonus,
    float soft_route_thresh,
    int32_t keep_top_m,
    es_stream_t stream);

es_status_t es_moe_more_lookahead_f16(
    const void* hidden_f16,
    const void* next_router_w_f16,
    float* scratch_scores_f32,
    int32_t* out_prefetch_ids,
    float* out_prefetch_scores,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t prefetch_k,
    es_stream_t stream);

es_status_t es_moe_fused_router_shared_gu_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    const void* shared_gate_w_f16,
    const void* shared_up_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    void* out_shared_swiglu_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shared_inter_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream);

es_status_t es_moe_monomoe_swapab_f16(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    es_stream_t stream);

es_status_t es_moe_prefetch_l2(
    const void* const* expert_ptrs,
    const int32_t* expert_ids,
    int32_t num_ids,
    size_t bytes_per_expert,
    es_stream_t stream);

es_status_t es_moe_cluster_router_dsmem_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream);

/* MoE SM120 MMA & PDL Megakernel */
es_status_t es_moe_sm120_nvfp4_grouped_mma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    float global_scale,
    es_stream_t stream);

es_status_t es_moe_sm120_mxfp8_grouped_mma_f16(
    const uint8_t* a_e4m3,
    const uint8_t* a_sf_ue8m0,
    const uint8_t* b_e4m3,
    const uint8_t* b_sf_ue8m0,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    es_stream_t stream);

es_status_t es_moe_sublayer_pdl_megakernel_f16(
    const void* x_f16,
    const void* norm_w_f16,
    const void* gate_w_f16,
    const void* up_w_f16,
    const void* down_w_f16,
    void* out_f16,
    float* scratch_inter_f32,
    uint32_t* sentinel_epoch_buf,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    float eps,
    uint32_t step_epoch,
    es_stream_t stream);

/* GEMV FP8 W8A8, Split-K & EXL3 */
es_status_t es_fp8_w8a8_warmup_cache(es_stream_t stream);

es_status_t es_fp8_w8a8_linear_f16(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    float scale_a,
    float scale_b,
    const void* epilogue_aux_f16,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t epilogue_mode,
    int32_t a8_min_tokens,
    es_stream_t stream);

es_status_t es_gemv_splitk_det_f16(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    float* splitk_partials_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    int32_t l2_cold_hint,
    es_stream_t stream);

es_status_t es_exl3_tall_m_relu2_f16(
    const void* x_f16,
    const uint32_t* trellis_w,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits,
    int32_t cb,
    int32_t apply_relu2,
    int32_t mode3_fp32_accum,
    es_stream_t stream);

/* Norm/RoPE Cluster Mix */
es_status_t es_cluster_rmsnorm_mix_f16(
    const void* x_f16,
    const void* residual_f16,
    const void* weight_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream);

/* LM-Head Fused NVFP4 & Cluster-Major Readout */
es_status_t es_lmhead_nvfp4_fused_mask_top32(
    const uint8_t* x_q,
    const uint8_t* x_sf,
    const float* x_gs,
    const uint8_t* w_q,
    const uint8_t* w_sf,
    float w_gs,
    const uint32_t* grammar_mask,
    float* out_top32_vals,
    int32_t* out_top32_ids,
    float* scratch_vals,
    int32_t* scratch_ids,
    int B,
    int V,
    int K,
    int num_chunks,
    es_stream_t stream);

es_status_t es_lmhead_cluster_major_readout_f16(
    const void* x_f16,
    const void* centroids_f16,
    const int32_t* cluster_offsets,
    const int32_t* cluster_tok_ids,
    const void* w_clustered_f16,
    const uint32_t* grammar_mask,
    float* out_vals,
    int32_t* out_ids,
    int B,
    int V,
    int K,
    int num_clusters,
    int top_clusters,
    int top_k,
    es_stream_t stream);

/* Split-Vocab Sampler & CPU Exact Nucleus */
es_status_t es_split_vocab_gumbel_sample_f32(
    const float* logits,
    const uint32_t* grammar_mask,
    int32_t* out_token_ids,
    double* out_scores,
    void* scratch_buf,
    size_t scratch_bytes,
    int B,
    int V,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed,
    const uint64_t* seq_ids,
    const uint64_t* token_positions,
    es_stream_t stream);

es_status_t es_sparse_subvocab_residual_sample_f32(
    const float* p_sub,
    const float* q_sub,
    const int32_t* sub_to_full,
    int32_t* out_full_ids,
    float* out_residual_mass,
    int B,
    int M,
    uint64_t seed,
    const uint64_t* seq_ids,
    const uint64_t* token_positions,
    es_stream_t stream);

es_status_t es_cpu_simd16_argmax_f32(
    const float* logits,
    int V,
    int32_t* out_id,
    float* out_val);

es_status_t es_cpu_exact_nucleus_f32(
    const float* logits,
    int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    double u01,
    int32_t* out_id,
    double* out_prob);

/* Conditional Graph Switch, Three-Stream Overlap & MemOp DMA */
es_status_t es_graph_switch_verify_create(
    void** out_handle,
    int32_t* d_width,
    int32_t* d_packet_tokens,
    float* d_out_scores,
    int32_t* d_executed_width);

es_status_t es_graph_switch_verify_launch(
    void* handle,
    const es_verify_packet_t* host_pinned_packet,
    es_stream_t stream);

es_status_t es_graph_switch_verify_destroy(void* handle);

es_status_t es_three_stream_overlap_step(
    float* d_main,
    float* d_aux,
    float* d_bg,
    float* d_out,
    int n,
    es_stream_t main_stream,
    es_stream_t aux_stream,
    es_stream_t bg_stream);

es_status_t es_stream_write_value32_dma(
    uint32_t* host_mapped_flag,
    uint32_t value,
    int32_t* out_used_driver_memop,
    es_stream_t stream);

es_status_t es_graph_cost_probe_us(
    void* handle,
    const es_verify_packet_t* host_pinned_packet,
    int iters,
    float* out_eager_us,
    float* out_graph_us,
    int32_t* out_recommend_graph,
    es_stream_t stream);

es_status_t es_graph_registry_select_profile(
    int32_t sm_major,
    int32_t sm_minor,
    int32_t sm_count,
    es_graph_registry_profile_t* out_profile);

/* QSA Fused Prepare, Ring Read, BM32 Indexer & Sparse Verify */
es_status_t es_qsa_fused_prepare_ring_f16(
    const void* q_in_f16,
    const void* k_in_f16,
    const void* q_norm_w_f16,
    const void* k_norm_w_f16,
    const float* cos_table,
    const float* sin_table,
    void* q_out_f16,
    uint8_t* k_out_fp8,
    float* k_out_scales,
    void* raw_k_ring_f16,
    uint8_t* k_blocks_fp8,
    float* k_block_scales,
    int n_tok,
    int n_heads,
    int head_dim,
    int start_pos,
    float eps,
    es_stream_t stream);

es_status_t es_qsa_ring_read_slot_f16(
    const void* raw_k_ring_f16,
    void* out_k_f16,
    int pos,
    int n_heads,
    int head_dim,
    es_stream_t stream);

es_status_t es_qsa_indexer_bm32_fp8_topk(
    const void* q_idx_f16,
    const uint8_t* k_blk_fp8,
    const float* k_blk_scales,
    const void* head_weights_f16,
    int32_t* out_block_ids,
    float* out_scores,
    float* scratch_scores,
    void* scratch_meta,
    size_t scratch_meta_bytes,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    es_stream_t stream);

es_status_t es_qsa_sparse_verify_splitk_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    const int32_t* sel_blocks,
    void* out_f16,
    float* scratch_partial_o,
    float* scratch_partial_lse,
    int M,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int top_k,
    int block_tokens,
    int num_splits,
    float sm_scale,
    es_stream_t stream);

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

/* KV SKU Tuning, 4-Warp SWA Decode & PTHFA Int8 Attention */
es_status_t es_kv_sku_tuning_plan(
    int32_t sm_major,
    int32_t sm_minor,
    int32_t sm_count,
    int32_t seq_len,
    int32_t head_dim,
    es_kv_sku_tuning_plan_t* out_plan);

es_status_t es_kv_swa_4warp_decode_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    void* out_f16,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    float sm_scale,
    es_stream_t stream);

es_status_t es_kv_pthfa_int8_attn_f16(
    const void* q_f16,
    const int8_t* k_i8,
    const float* k_scale,
    const int8_t* v_i8,
    const float* v_scale,
    void* out_f16,
    int B,
    int seq_q,
    int seq_k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int causal,
    int q_pos_offset,
    float sm_scale,
    es_stream_t stream);

/* Dual-mode 4-warp SWA split-KV & Multiscale Residual VQ */
es_status_t es_kv_swa_4warp_splitkv_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    void* out_f16,
    float* scratch_partial_o,
    float* scratch_partial_lse,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    int mode,
    int max_splits,
    float sm_scale,
    es_stream_t stream);

es_status_t es_ncm_residual_vq_step_f16(
    const void* residual_in_f16,
    const void* codebook_f16,
    int32_t* out_codes,
    void* out_quantized_f16,
    int32_t num_pos,
    int32_t codebook_size,
    int32_t dim,
    es_stream_t stream);

es_status_t es_ncm_upsample_accum_f16(
    const void* coarse_f16,
    void* accum_f16,
    void* residual_inout_f16,
    int32_t coarse_len,
    int32_t target_len,
    int32_t dim,
    int32_t mode_linear,
    es_stream_t stream);

/* Hadamard TC MMA, EXL3 pair codebook, bitplane LM-head, SealKV CPTC10 */
es_status_t es_had128_tc_mma_f16(
    const void* x,
    void* y,
    const void* pre_scale,
    const void* post_scale,
    int32_t rows,
    int32_t cols,
    float scale,
    es_stream_t stream);

es_status_t es_exl3_pair_codebook_dequant_f16(
    const void* trellis_bytes,
    const void* scales_f16,
    void* out_f16,
    int32_t num_tiles,
    int32_t bits_x2,
    int32_t codebook_id,
    float global_scale,
    es_stream_t stream);

es_status_t es_lmhead_bitplane_prune_f16(
    const void* x_f16,
    const uint32_t* w_planes,
    const void* row_scales_f16,
    float* out_logits,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    int32_t* out_survivor_count,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k,
    float softcap,
    es_stream_t stream);

es_status_t es_sealkv_cptc10_encode_f16(
    const void* src_f16,
    uint8_t* out_codes,
    void* out_meta_f16,
    int32_t num_vecs,
    int32_t head_dim,
    es_stream_t stream);

es_status_t es_sealkv_cptc10_decode_attn_f16(
    const void* q_f16,
    const void* sink_k_f16,
    const void* sink_v_f16,
    const uint8_t* sealed_k_codes,
    const void* sealed_k_meta_f16,
    const uint8_t* sealed_v_codes,
    const void* sealed_v_meta_f16,
    const void* ring_k_f16,
    const void* ring_v_f16,
    void* out_f16,
    int32_t seq_len,
    int32_t sink_len,
    int32_t sealed_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

/* Green context trio, graph flushed deps, GDN lossless codec, GQA SplitKV verify */
es_status_t es_green_ctx_create_trio(
    int32_t transfer_sms,
    int32_t aux_sms,
    int32_t coscheduled_sm_count,
    void** out_compute_stream,
    void** out_transfer_stream,
    void** out_aux_stream,
    int32_t* out_active,
    int32_t* out_compute_sms,
    int32_t* out_transfer_sms,
    int32_t* out_aux_sms);

es_status_t es_green_ctx_destroy_trio(
    void* compute_stream,
    void* transfer_stream,
    void* aux_stream);

es_status_t es_graph_add_deps_flushed(
    void* graph,
    void* const* from_nodes,
    void* const* to_nodes,
    const int32_t* edge_types,
    int32_t num_deps,
    int32_t* out_flush_count);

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

es_status_t es_kv_gqa_splitkv_verify_f16(
    const void* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_verify,
    const void* v_verify,
    const uint64_t* d_tree_mask,
    float* d_split_out,
    float* d_split_lse,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_prefix_splits,
    float sm_scale,
    es_stream_t stream);

/* Photon LSE hierarchical attention, QSA subblock8 max-score, guarded LoopCD */
es_status_t es_photon_lse_compress_f16(
    const void* k_fine,
    const void* v_fine,
    const void* q_probe,
    void* k_coarse,
    void* v_coarse,
    float* log_m_eff_out,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_photon_lse_hier_attn_f16(
    const void* q,
    const void* k_fine,
    const void* v_fine,
    const void* k_coarse,
    const void* v_coarse,
    const float* coarse_log_m_eff,
    void* out,
    float* lse_out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_photon_inclusion_exclusion_sub_f16(
    const void* q,
    void* o_total_io,
    float* lse_total_io,
    const void* k_coarse_sub,
    const void* v_coarse_sub,
    const float* log_m_eff_sub,
    const void* k_fine_add,
    const void* v_fine_add,
    int32_t rows,
    int32_t num_promoted,
    int32_t num_fine_add,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_qsa_subblock8_pool_f16(
    const void* k_in_f16,
    void* k_rope_out_f16,
    void* k_sub_f16_out,
    void* k_sub_fp8_out,
    const int32_t* pos_dev,
    int32_t pos_is_per_token,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_base_theta,
    es_stream_t stream);

es_status_t es_qsa_subblock8_max_score_topk_f16(
    const void* q_f16,
    const void* k_sub_in,
    const int32_t* d_num_pages,
    float* page_scores_out,
    int32_t* topk_pages_out,
    int32_t* selected_k_out,
    int32_t bsz,
    int32_t max_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_is_fp8,
    float sm_scale,
    float mass_thresh,
    int32_t min_k,
    int32_t max_k,
    int32_t sink_pages,
    int32_t recent_pages,
    es_stream_t stream);

int es_loopcd_extrapolate_guarded_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    const uint8_t* think_mask_dev,
    int n_rows,
    int dim,
    float alpha,
    float outlier_rms_mult,
    int preserve_rms,
    void* stream);

/* ============================================================================
 * Fused Quantization, MoE LRU, GDN, Fused Norm/LoRA, and Cumulant/Trie Kernels
 * ============================================================================ */

es_status_t es_exl3_bias_trick_gemv_f16(
    const uint16_t* trellis_states,
    const void* x_f16,
    const void* suh_f16,
    const void* svh_f16,
    void* out_f16,
    int32_t batch_size,
    int32_t m_dim,
    int32_t k_dim,
    float global_scale,
    es_stream_t stream);

es_status_t es_ple_row_trellis_lookup_f16(
    const uint8_t* trellis_table,
    const int32_t* token_ids,
    const void* suh_f16,
    const void* svh_f16,
    void* out_f16,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t dim,
    int32_t bits_per_weight,
    int32_t codebook_id,
    es_stream_t stream);

es_status_t es_fused_res_rmsnorm_had128_nvfp4_f16(
    const void* x_f16,
    const void* residual_f16,
    const void* gamma_f16,
    void* residual_out_f16,
    uint8_t* out_nvfp4,
    uint8_t* out_scales,
    int32_t rows,
    int32_t cols,
    float eps,
    float global_scale,
    es_stream_t stream);

es_status_t es_quant_ue8m0x2_fp8_branchless_f16(
    const void* x_f16,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int32_t rows,
    int32_t cols,
    int32_t round_mode,
    int32_t force_branchless,
    es_stream_t stream);

es_status_t es_micro_dequant_f16(
    const uint8_t* src_bytes,
    void* out_f16,
    int32_t num_elems,
    int32_t mode,
    float scale,
    es_stream_t stream);

es_status_t es_cuda_enforce_zero_stack_limit(
    const void* kernel_func,
    size_t* out_prev_limit,
    size_t* out_new_limit,
    size_t* out_local_bytes);

es_status_t es_moe_gpu_lru_cache_update(
    int32_t* expert_slot,
    int32_t* slot_expert,
    uint64_t* slot_stamp,
    uint64_t* clock_dev,
    const int32_t* req_experts,
    int32_t* out_slots,
    int32_t* out_miss_experts,
    int32_t* out_miss_slots,
    int32_t* out_miss_count,
    int32_t num_experts,
    int32_t num_slots,
    int32_t num_req,
    es_stream_t stream);

es_status_t es_gdn_fused_gate_m1_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* a_raw,
    const float* b_raw,
    const float* a_log,
    const float* dt_bias,
    float* state,
    float* out,
    int32_t num_heads,
    int32_t d_k,
    int32_t d_v,
    int32_t l2_norm,
    float eps,
    es_stream_t stream);

es_status_t es_exp2_anchor_wy_f32(
    const float* x,
    const float* k,
    const float* g_nat,
    float* gc_log2_scratch,
    float* a_out,
    int32_t batch_heads,
    int32_t chunk_len,
    int32_t d_k,
    es_stream_t stream);

es_status_t es_folded_rmsnorm_splitk_add_f16(
    const void* x,
    const void* w_folded,
    const void* residual,
    float* d_workspace,
    int32_t* d_dep_counter,
    int32_t* d_done_counter,
    void* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t split_k,
    int32_t dep_target,
    int32_t epoch,
    float eps,
    es_stream_t stream);

es_status_t es_sys_acquire_spin_wait_u64(
    const uint64_t* d_counter,
    uint64_t target_val,
    uint32_t max_spins,
    int32_t* d_status_out,
    uint64_t* d_observed_out,
    es_stream_t stream);

es_status_t es_lora_stacked_sibling_blockdiag_f16(
    const void* x,
    const void* a_stacked,
    const void* b_packed,
    const int32_t* d_rank_off,
    const int32_t* d_rank_len,
    const int32_t* d_out_off,
    const int32_t* d_out_len,
    const int32_t* d_b_off,
    const float* d_slice_scales,
    float* d_mid_f32,
    void* y,
    int32_t rows,
    int32_t in_dim,
    int32_t total_out_dim,
    int32_t total_rank,
    int32_t num_slices,
    float global_scale,
    int32_t bypass_flag,
    es_stream_t stream);

es_status_t es_shared_gumbel_couple_sample_f32(
    const float* logits,
    int32_t* d_out_tokens,
    float* d_out_scores,
    int32_t batch_size,
    int32_t vocab_size,
    float temperature,
    uint64_t seed,
    uint64_t base_counter,
    es_stream_t stream);

es_status_t es_lmhead_3bit_mma_f16(
    const void* x,
    const uint8_t* w_codes_3b,
    const void* w_scales_f16,
    const void* w_zeros_f16,
    float* logits_f32,
    int32_t rows,
    int32_t vocab_size,
    int32_t k_dim,
    es_stream_t stream);

es_status_t es_fwht128_nosmem_swizzle_f16(
    const void* x,
    const void* scale_in,
    void* y,
    int32_t num_chunks,
    int32_t swizzle_out,
    es_stream_t stream);

es_status_t es_gdn_compact_decode_prep_f16(
    const void* qkv_packed,
    const void* a_raw,
    const void* b_raw,
    const float* a_log,
    const float* dt_bias,
    void* q_out,
    void* k_out,
    void* v_out,
    float* g_out,
    float* beta_out,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t val_dim,
    float eps,
    es_stream_t stream);

es_status_t es_compensated_bf16_pair_dot_f32(
    const float* a,
    const float* b,
    float* out,
    int32_t rows,
    int32_t n_dim,
    int32_t k_dim,
    es_stream_t stream);

es_status_t es_gpu_sort_verify_trie_u32(
    const uint32_t* d_root_tokens,
    const uint32_t* d_candidates,
    uint32_t* d_out_tokens,
    int32_t* d_out_parents,
    uint64_t* d_out_mask,
    int32_t* d_out_valid_count,
    int32_t batch_size,
    int32_t num_cands,
    int32_t depth_k,
    int32_t tree_width,
    es_stream_t stream);

es_status_t es_fa2_bias_ssmax_f16(
    const void* q,
    const void* k,
    const void* v,
    const float* key_bias,
    const float* ssmax_sigma,
    const int32_t* d_orig_pos,
    const int32_t* d_kept_pos,
    void* out,
    int32_t bsz,
    int32_t seqlen_q,
    int32_t seqlen_k,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t ssmax_enabled,
    es_stream_t stream);

es_status_t es_cumulant_hull_attn_f16(
    const void* q,
    const void* k_raw,
    const void* v_raw,
    const void* k_bg_mean,
    const void* v_bg_mean,
    const float* k_bg_var,
    const float* bg_n_eff,
    const uint8_t* bg_excluded,
    const void* k_bg_peak,
    const void* v_bg_peak,
    const void* k_rel,
    const void* k_dc_mean,
    const float* psi_cos,
    const float* psi_sin,
    const float* center_cos,
    const float* center_sin,
    void* out,
    float* d_page_scores,
    int32_t bsz,
    int32_t n_raw,
    int32_t n_bg,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float tau_bg,
    float c_max,
    es_stream_t stream);

/* Binary-factored XOR4 GEMV, MoE SwiGLU Kronecker-Hadamard NVFP4,
 * GDN single-pass KQ step, Householder QR + Beta Lloyd-Max,
 * Kronecker-LSTM chunked state, and Thin-M A-page dual-mode attention. */
es_status_t es_binary_xor4_factored_gemv_f16(
    const void* x_f16,
    const void* s_g_f16,
    const uint32_t* u_bits,
    const void* s_l_f16,
    const uint32_t* v_bits,
    const void* s_h_f16,
    void* z_scratch_f16,
    void* y_f16,
    int32_t M,
    int32_t K,
    int32_t R,
    int32_t N,
    es_stream_t stream);

es_status_t es_moe_swiglu_kronecker_had_nvfp4_f16(
    const void* gate_f16,
    const void* up_f16,
    const int32_t* token_idx,
    const float* router_w,
    const int8_t* rad_signs,
    uint8_t* out_q,
    uint8_t* out_scales,
    int32_t T,
    int32_t Q,
    int32_t N,
    es_stream_t stream);

es_status_t es_gdn_single_pass_kq_step_f32(
    float* state,
    float* ring_snapshots,
    const float* k_in,
    const float* q_in,
    const float* v_in,
    const float* gamma_in,
    const float* beta_in,
    float* o_out,
    int32_t BH,
    int32_t Dk,
    int32_t Dv,
    int32_t ring_slot,
    int32_t ring_cap,
    es_stream_t stream);

es_status_t es_householder_qr_beta_lloydmax_f32(
    const float* in_a,
    float* out_q,
    float* work_r,
    int32_t qr_dim,
    float* out_centroids,
    int32_t num_levels,
    int32_t lloyd_iters,
    const float* k_in,
    const float* v_in,
    int8_t* k_q,
    uint16_t* k_scale_f16,
    uint8_t* v_q,
    uint16_t* v_scale_f16,
    int32_t* contract_err_count,
    int32_t kv_rows,
    int32_t kv_dim,
    es_stream_t stream);

es_status_t es_kronecker_lstm_chunk_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* g_in,
    const float* beta_in,
    const float* c_in,
    float* state,
    float* o_out,
    int32_t BH,
    int32_t T,
    int32_t K,
    int32_t V,
    int32_t chunk_size,
    int32_t allow_neg_eig,
    float beta_max,
    es_stream_t stream);

es_status_t es_thin_m_apage_dual_attn_f16(
    const void* thin_a_f16,
    const void* thin_b_f16,
    void* thin_c_f16,
    int32_t thin_M,
    int32_t thin_N,
    int32_t thin_K,
    const void* q_f16,
    void* k_cache_f16,
    void* v_cache_f16,
    const void* k_new_f16,
    const void* v_new_f16,
    const float* cos_pos,
    const float* sin_pos,
    float* split_partial_o,
    float* split_partial_m,
    float* split_partial_l,
    void* o_out_f16,
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t head_dim,
    int32_t sm_count,
    int32_t max_splits,
    int32_t* out_selected_mode,
    int32_t* out_selected_splits,
    void* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t watchdog_limit,
    uint32_t* watchdog_faults,
    int32_t trigger_watchdog_test,
    es_stream_t stream);

/* MXFP4/NVFP4 quantization, LoRA-interleaved MMA, EXL3 dual-dp4a GEMV & coop MoE */
es_status_t es_moe_nvfp4_dynamic_quant_f16(
    const void* x_f16,
    uint8_t* out_fp4,
    uint8_t* out_sf_ue4m3,
    float* out_token_scales,
    int32_t rows,
    int32_t K,
    es_stream_t stream);

es_status_t es_ue8m0_ceil_scale_quant_f16(
    const void* x_f16,
    uint8_t* out_q,
    uint8_t* out_sf_ue8m0,
    float* out_sf_inv,
    int32_t active_rows,
    int32_t padded_rows,
    int32_t K,
    int32_t is_fp8,
    es_stream_t stream);

es_status_t es_lora_interleaved_w4a4_mma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const void* lora_a_f16,
    const void* lora_u_f16,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t R,
    float alpha,
    float lora_scale,
    es_stream_t stream);

es_status_t es_mxfp4_fp8_int8_dequant_f16(
    const uint32_t* w_fp4_u32,
    const uint32_t* sf_ue8m0_u32,
    uint8_t* out_q8,
    int32_t num_groups,
    int32_t mode_int8,
    int32_t exp_bias_shift,
    es_stream_t stream);

es_status_t es_sm120_multiwarp_mxmma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf,
    const uint8_t* b_fp4,
    const uint8_t* b_sf,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_vec_mode,
    float alpha,
    es_stream_t stream);

es_status_t es_swap_ab_masked_moe_gemm_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const int32_t* masked_m,
    void* out_f16,
    int32_t num_experts,
    int32_t m_max,
    int32_t N,
    int32_t K,
    float alpha,
    es_stream_t stream);

es_status_t es_exl3_dual_dp4a_mul1_gemv_f16(
    const void* x_f16,
    const uint32_t* trellis_u32,
    void* y_f16,
    int32_t M,
    int32_t K,
    int32_t N,
    int32_t bits2,
    int32_t residual_mode,
    es_stream_t stream);

es_status_t es_exl3_coop_decode_moe_f16(
    const void* x_f16,
    const int32_t* expert_ids,
    const float* routing_weights,
    const uint32_t* const* gate_trellis,
    const uint32_t* const* up_trellis,
    const uint32_t* const* down_trellis,
    const void* const* gate_suh,
    const void* const* gate_svh,
    const void* const* up_svh,
    const void* const* down_suh,
    const void* const* down_svh,
    const void* shared_gate_w_f16,
    const void* shared_out_f16,
    void* out_f16,
    float* scratch_f32,
    int32_t* scratch_i32,
    int32_t bsz,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t bits2,
    int32_t gated,
    es_stream_t stream);

/* Log2 conditional-rescale & Split-D M4N2 attention, Cauchy-Schwarz cert top-k, LongRoPE guard */
es_status_t es_attn_log2_cond_rescale_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    uint64_t* d_rescale_cnt,
    uint64_t* d_tile_cnt,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float fp8_v_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream);

es_status_t es_attn_splitd_m4n2_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream);

es_status_t es_kv_cauchy_schwarz_build_err_f16(
    const void* keys_exact,
    const int8_t* keys_q8,
    const float* row_scales,
    float* out_err_pad,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream);

es_status_t es_kv_cauchy_schwarz_cert_topk_f16(
    const void* queries,
    const int8_t* keys_q8,
    const float* row_scales,
    const float* err_pad,
    const void* keys_exact,
    int32_t* out_indices,
    float* out_scores,
    int32_t* out_refined_cnt,
    int32_t num_queries,
    int32_t num_rows,
    int32_t dim,
    int32_t top_k,
    int32_t disable_cert_refinement,
    es_stream_t stream);

es_status_t es_longrope_freq_switch_guard_f16(
    const void* x,
    void* out,
    const int32_t* positions,
    const float* short_factors,
    const float* long_factors,
    int32_t* d_active_regime,
    int32_t* d_mismatch_flag,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float base_theta,
    int32_t original_max_pos,
    int32_t total_seq_len,
    int32_t cached_regime_id,
    int32_t lock_long_regime,
    es_stream_t stream);

/* Euler-tree GDN conv1d, WY verification, and decay half-life telemetry */
es_status_t es_gdn_euler_tree_conv1d_f32(
    const float* in_proj,
    const float* conv_state,
    const float* conv_weight,
    const float* conv_bias,
    const int32_t* parent,
    float* out_conv,
    int32_t bsz,
    int32_t tree_size,
    int32_t channels,
    int32_t apply_silu,
    es_stream_t stream);

es_status_t es_gdn_euler_tree_wy_verify_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    const float* h0,
    const int32_t* trie_start,
    const int32_t* trie_end,
    float* out,
    int32_t bsz,
    int32_t tree_size,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim_k,
    int32_t head_dim_v,
    es_stream_t stream);

es_status_t es_gdn_decay_halflife_telemetry_f32(
    const float* a_log,
    const float* dt_bias,
    const float* in_proj_a,
    const float* in_proj_b,
    const int32_t* token_pos,
    const float* state,
    int32_t state_pos,
    float* out_lambda_static,
    float* out_beta_open,
    float* out_g_mean,
    float* out_half_life,
    float* out_state_rms,
    float* out_bucket_rms_sum,
    uint32_t* out_bucket_rms_cnt,
    float* out_bucket_beta_sum,
    float* out_bucket_g_sum,
    uint32_t* out_bucket_tok_cnt,
    int32_t num_heads,
    int32_t num_tokens,
    int32_t head_dim_k,
    int32_t head_dim_v,
    es_stream_t stream);

/* Philox-4x32-10 Gumbel-Max sampler */
int es_philox_gumbel_max_sample_f32(
    int32_t* out_tokens,
    float* out_gumbel_noise,
    uint32_t* out_revidx_offset,
    uint32_t* out_revidx_word,
    const float* logits_f32,
    int32_t batch_size,
    int32_t vocab_size,
    float temperature,
    uint64_t seed,
    void* stream);

/* Stream-K MoE, FP8 two-level promotion, Schur-replay NVFP4, WHT, hybrid sink attn */
es_status_t es_fused_smooth_nvfp4_lora_down_f16(
    const void* x,
    const void* smooth,
    const void* lora_down,
    void* qout,
    void* oscales,
    float* lora_act,
    int32_t* d_regime_flag,
    int32_t M,
    int32_t K,
    int32_t R,
    int32_t k_splits,
    float global_scale,
    es_stream_t stream);

es_status_t es_streamk_grouped_moe_expbias_f16(
    const void* x,
    const void* w_e2m1,
    const void* w_scales,
    const int32_t* expert_offsets,
    void* y,
    float* partial_accum,
    int32_t* tile_counters,
    int32_t* d_tile_k_audit,
    int32_t* d_align_err_flag,
    int32_t num_experts,
    int32_t total_tokens,
    int32_t N,
    int32_t K,
    int32_t num_ctas,
    es_stream_t stream);

es_status_t es_fp8_w8a8_twolevel_fp32_promo_f16(
    const void* a_fp8,
    const void* b_fp8,
    const float* scale_a,
    const float* scale_b,
    void* y,
    float* d_out_amax,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t disable_twolevel_promo,
    es_stream_t stream);

es_status_t es_nvfp4_schur_replay_scale_f32(
    const float* w_f32,
    const float* hessian_blocks,
    void* qout,
    void* scales_e4m3,
    float* out_losses,
    int32_t M,
    int32_t K,
    float global_scale,
    float base_damping,
    int32_t disable_schur_replay,
    es_stream_t stream);

es_status_t es_wht_reg_shuffle_pow2_f16(
    const void* x_in,
    void* x_out,
    const float* mean_in,
    float* mean_out,
    int32_t num_rows,
    int32_t mean_rows,
    int32_t d_orig,
    int32_t d_pad,
    es_stream_t stream);

es_status_t es_attn_hybrid_sink_fp16_tail_q_f16(
    const void* q,
    const void* k_early,
    const void* v_early,
    const void* k_tail_q,
    const void* v_tail_q,
    const void* k_tail_scales,
    const void* v_tail_scales,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_early,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    int32_t tail_mode,
    es_stream_t stream);

/* Cell-parallel ranked GDN scan, MoE REAP audit, QDQ fragility, MTP stage, KD-tree & LUT32 */
es_status_t es_gdn_cell_parallel_ranked_scan_f32(
    const int64_t* write_cell_keys,
    const int64_t* read_cell_keys,
    const float* k,
    const float* v,
    const float* q,
    const float* alpha,
    const float* beta,
    const float* phi_w,
    const float* phi_r,
    float* cell_states,
    float* out,
    int32_t* out_stats,
    int32_t seq_len,
    int32_t cells_per_token,
    int32_t dim,
    int32_t num_cells_cap,
    float crossover_ratio,
    int32_t force_mode,
    es_stream_t stream);

es_status_t es_moe_reap_corouting_audit_f32(
    const int32_t* topk_ids,
    const float* topk_weights,
    const float* expert_out_norms,
    const float* router_probs,
    float* reap_importance,
    int32_t* expert_counts,
    float* corouting_lift,
    float* layer_metrics,
    int32_t* pruned_mask,
    int32_t* out_guard_counts,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    int32_t min_cooccur,
    float prune_weight_thresh,
    es_stream_t stream);

es_status_t es_quant_fragility_qdq_audit_f32(
    const float* base_logits,
    const float* quant_logits,
    const float* act_orig,
    const float* act_quant,
    float* out_metrics,
    int32_t seq_len,
    int32_t vocab_size,
    int32_t num_rows,
    int32_t channels,
    float deployed_global_scale,
    es_stream_t stream);

es_status_t es_mtp_chain_graph_stage_meta_i32(
    const int64_t* packed_inputs,
    const int32_t* page_table,
    const int32_t* full_to_swa_map,
    int32_t* positions,
    int32_t* mrope_positions,
    int32_t* out_loc,
    int32_t* kv_lens,
    int32_t* indptr,
    int32_t* gather_kv_indices,
    int32_t active_bs,
    int32_t padded_bs,
    int32_t num_steps,
    int32_t dummy_row,
    int32_t num_table_rows,
    int32_t max_seq_len,
    int32_t max_gather_total,
    int32_t shared_kv_readonly,
    es_stream_t stream);

es_status_t es_kv_kdtree_dual_bound_prune_f32(
    const float* node_centroids,
    const double* node_radii,
    const float* node_aabb_min,
    const float* node_aabb_max,
    const int32_t* node_left,
    const int32_t* node_right,
    const int32_t* node_leaf_offset,
    const int32_t* node_leaf_count,
    const int32_t* leaf_row_ids,
    const float* keys,
    const float* queries,
    int32_t* out_topk_ids,
    float* out_topk_scores,
    int32_t* out_decoded_rows,
    int32_t* out_pruned_nodes,
    int32_t num_queries,
    int32_t num_keys,
    int32_t num_nodes,
    int32_t dim,
    int32_t top_k,
    es_stream_t stream);

es_status_t es_kv_affine8_lut32_score_f32(
    const uint8_t* codes,
    const float* scales,
    const float* precomputed_m,
    const float* queries,
    float* out_scores,
    int32_t num_queries,
    int32_t num_keys,
    int32_t dim,
    es_stream_t stream);

/* Epilogue-fused next-layer NVFP4 quantization, Givens-rotation lop3 INT4
 * dequantization, hardware swizzle-atom NHD layout routing, 2D raised-cosine
 * bump bridge, and GPU Algorithm R reservoir sketch + top-K fire accumulator. */
es_status_t es_epilogue_nextlayer_nvfp4_quant_f16(
    const float* acc_f32,
    const float* wcscales,
    const float* bias,
    const float* smooth_next,
    void* out_f16,
    uint8_t* out_q_e2m1,
    uint8_t* out_scales_e4m3,
    uint32_t* tile_counters,
    int32_t rows,
    int32_t cols,
    int32_t had_block_size,
    float global_scale,
    es_stream_t stream);

es_status_t es_givens_rot_lop3_int4_dequant_f16(
    const uint32_t* in_int4_packed,
    const void* in_f16,
    const float* scales,
    const int32_t* pair_indices,
    const float* pair_angles,
    const float* dxxt_corr,
    const int32_t* active_mask,
    void* out_f16,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    int32_t k_rot,
    int32_t reverse,
    int32_t is_routed_expert,
    es_stream_t stream);

es_status_t es_swizzle_atom_nhd_layout_f16(
    const void* src_f16,
    void* dst_f16,
    int32_t* out_atom_bytes,
    int32_t batch_size,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int64_t src_stride_b,
    int64_t src_stride_n,
    int64_t src_stride_h,
    int64_t dst_stride_b,
    int64_t dst_stride_n,
    int64_t dst_stride_h,
    int32_t emit_swizzled,
    es_stream_t stream);

es_status_t es_raised_cosine_2d_bump_bridge_f32(
    const float* write_coords,
    const float* read_coords,
    const float* retention_logits,
    const float* backbone_hidden,
    const float* bridge_readout,
    int32_t* out_write_cells,
    float* out_write_phi,
    int32_t* out_read_cells,
    float* out_read_phi,
    float* out_alpha,
    float* out_hidden,
    int32_t* out_cache_positions,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t bump_kind,
    float bridge_gate_logit,
    int32_t num_soft_tokens,
    int32_t num_prompt_tokens,
    es_stream_t stream);

es_status_t es_gpu_algo_r_reservoir_sketch_f16(
    const void* acts_f16,
    double* abs_sum_f64,
    double* fire_counts_f64,
    void* sketch_f16,
    int32_t n_tok,
    int32_t num_neurons,
    int32_t reservoir_cap,
    int32_t top_k,
    int32_t domain_id,
    int32_t num_domains,
    int64_t m_seen_before,
    uint64_t rng_seed,
    int32_t store_abs,
    es_stream_t stream);

/* Speculative block drafter kernels (BF16 tap, dynamic conv, sliding KV ring, chain/tree select). */
int es_dflash2_tap_hc_mean_bf16(
    const float* streams_f32,
    const void* hidden_f16,
    void* tap_out,
    int bsz,
    int rows,
    int num_streams,
    int hidden_dim,
    int tap_slot,
    int num_taps,
    es_stream_t stream);

int es_dflash2_dynamic_conv_bf16(
    const void* x_in,
    const void* base_kernel,
    const void* dyn_proj_out,
    void* x_out,
    int bsz,
    int block_size,
    int hidden_dim,
    int group_size,
    int kernel_size,
    int side,
    es_stream_t stream);

int es_dflash2_kv_ring_append_bf16(
    const void* k_new,
    const void* v_new,
    void* k_ring,
    void* v_ring,
    const void* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ring_pos,
    int bsz,
    int n_new,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    es_stream_t stream);

int es_dflash2_bidir_sliding_attn_bf16(
    const void* q_in,
    const void* k_block,
    const void* v_block,
    const void* k_ring,
    const void* v_ring,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ctx_lens,
    const int32_t* base_pos,
    void* attn_out,
    int bsz,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    es_stream_t stream);

int es_dflash2_select_chain_bf16(
    const float* logits_f32,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    es_stream_t stream);

int es_dflash2_select_tree_bf16(
    const float* logits_f32,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    int32_t root_token,
    int32_t* out_tokens,
    int32_t* out_parents,
    float* out_scores,
    int* out_count,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor,
    es_stream_t stream);

/* Embed draft block [root, mask, ..., mask] from FP16 table to BF16. */
es_status_t es_dflash2_embed_block_bf16(
    const int32_t* d_root_tokens,
    int32_t mask_token_id,
    const void* target_embed_f16,
    void* x_out_bf16,
    int32_t bsz,
    int32_t block_size,
    int32_t hidden_dim,
    int32_t vocab_size,
    es_stream_t stream);

/* BF16 SwiGLU activation: out = silu(gate) * up in FP32. */
es_status_t es_dflash2_swiglu_bf16(
    const void* gate_bf16,
    const void* up_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t inter_dim,
    es_stream_t stream);

/* BF16 in-place residual add: dst += addend in FP32. */
es_status_t es_dflash2_residual_add_bf16(
    void* dst_bf16,
    const void* addend_bf16,
    int32_t elems,
    es_stream_t stream);

/* BF16 to FP16 elementwise cast. */
es_status_t es_dflash2_cast_bf16_to_f16(
    const void* src_bf16,
    void* dst_f16,
    int32_t elems,
    es_stream_t stream);

/* GDN Strahler tree verification, accepted-branch commit, and multi-lane projection replay. */
int es_gdn_tree_verify_strahler_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* parent_idx,
    const int32_t* d_slots,
    int32_t slot,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    void* out,
    int32_t num_nodes,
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

int es_gdn_tree_keep_commit_v2(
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
    const int32_t* accepted_nodes,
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

int es_gdn_proj_replay_many_v2(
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
    const int32_t* d_keep,
    int32_t num_lanes,
    int32_t lane_proj_stride,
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

/* Tensor-core NVFP4 paged prefill GQA attention. */
int es_nvfp4_paged_prefill_gqa_tc(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales,
    const void* k_mean,
    const void* v_nvfp4,
    const void* v_scales,
    const void* page_fp16_buf,
    const int32_t* page_fp16_slot,
    const int32_t* block_table,
    void* out,
    int32_t rows,
    int32_t start_pos,
    int32_t kv_len,
    int32_t max_seq_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* topk_indices,
    int32_t topk_k,
    void* stream);

/* GDN direct k-head prefill and FP8-scaled SSM state step. */
es_status_t es_gdn_prefill_kh_direct_v2(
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
    int32_t state_is_f16,
    es_stream_t stream);

es_status_t es_gdn_step_v2_fp8s_state(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* base_ssm_scales,
    void* stage_conv_state,
    void* stage_ssm_state,
    void* stage_ssm_scales,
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
    int32_t mode,
    uint64_t fp32_mask,
    es_stream_t stream);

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

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_H */
