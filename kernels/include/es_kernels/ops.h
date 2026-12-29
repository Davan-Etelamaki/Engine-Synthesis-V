#ifndef ES_KERNELS_OPS_H
#define ES_KERNELS_OPS_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Norm, RoPE, Sampling, MTP, Loop, Vision, UniPrefill, Givens, NCM, and LoRA Kernels */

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

/* Per-call ephemeral MLP weight adaptation on edited SwiGLU units (FP16). */
es_status_t es_swiglu_ephemeral_patch_f16(
    const void* gate,
    const void* up,
    void* out,
    const int32_t* unit_indices,
    const float* scale_gate,
    const float* mix_up_to_gate,
    const float* scale_down,
    int32_t rows,
    int32_t inter_dim,
    int32_t num_edits,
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

es_status_t es_uniprefill_select_and_compact_f32(
    const float* d_block_scores, float* streams_f32, int32_t* d_positions,
    int32_t* h_out_kept_rows, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t block_size, int32_t sink_blocks, int32_t tail_blocks,
    float keep_ratio, es_stream_t stream);

es_status_t es_sample_top_k_p_raw_f16(
    const void* logits_f16, int32_t vocab_size,
    float temperature, int32_t top_k, float top_p, uint64_t rng_seed,
    int32_t* d_out_token, es_stream_t stream);

/* Multi-row FP16 greedy argmax: d_out_tokens[r] = argmax_v logits_f16[r, v]. */
es_status_t es_argmax_f16_rows(
    const void* logits_f16,
    int32_t* d_out_tokens,
    int32_t rows,
    int32_t vocab_size,
    es_stream_t stream);

/* Batched logit bias & INT8->FP16 GDN state dequant */
es_status_t es_apply_logit_bias_f32(
    float* logits, const int32_t* d_ids, const float* d_deltas,
    int32_t n, int32_t vocab_size, es_stream_t stream);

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
    es_stream_t stream);

int es_spec_leviathan_accept_f32(
    int* out_accepted_count,
    float* logits_f32,
    const int* draft_tokens,
    int draft_len,
    int vocab,
    float temperature,
    unsigned long long seed,
    es_stream_t stream);

int es_loopcd_extrapolate_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    int n_rows,
    int dim,
    float omega,
    int preserve_rms,
    es_stream_t stream);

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
    es_stream_t stream);

int es_spec_select_bucket_dev(
    int* out_bucket,
    const float* draft_conf,
    int max_draft,
    float thresh,
    es_stream_t stream);

int es_gdn_fold_bg_copy(
    void* dst_state,
    const void* src_state,
    unsigned long long bytes,
    int max_ctas,
    es_stream_t aux_stream);

int es_rope_mrope_3d_yarn_f16(
    void* q_f16, void* k_f16,
    const int* pos_t, const int* pos_h, const int* pos_w,
    int n_toks, int n_q_heads, int n_kv_heads, int head_dim, int rot_dim,
    int sec_t, int sec_h, int sec_w, float rope_theta, float yarn_factor,
    float yarn_attn_factor, float beta_fast, float beta_slow, int orig_max_pos,
    es_stream_t stream);

int es_set_deterministic_mode(int enabled);

int es_get_deterministic_mode(void);

int es_vision_layernorm_f16(
    void* dst_f16, const void* src_f16, const void* w_f16, const void* b_f16,
    int rows, int dim, float eps, es_stream_t stream);

int es_vision_add_bias_f16(
    void* dst_f16, const void* bias_f16, int rows, int dim, es_stream_t stream);

int es_vision_add_residual_f16(
    void* dst_f16, const void* add_f16, int n, es_stream_t stream);

int es_vision_gelu_tanh_f16(
    void* dst_f16, const void* src_f16, int n, es_stream_t stream);

int es_vision_rope_2d_f16(
    void* q_f16, void* k_f16, const void* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, es_stream_t stream);

int es_vision_transpose_merge_f16(
    const void* src_f16, void* dst_f16,
    int32_t num_tokens, int32_t merge_sq, int32_t h_dim, es_stream_t stream);

int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, es_stream_t stream);

int es_vision_bf16_to_f16(
    void* dst_f16, const void* src_bf16, int n, es_stream_t stream);

int es_vision_split_qkv_f16(
    void* q_f16, void* k_f16, void* v_f16, const void* qkv_f16,
    int seq_len, int hidden_size, es_stream_t stream);

int es_vision_resize_norm_patchify_f16(
    void* dst_patches_f16,
    const unsigned char* src_rgb_u8,
    int src_h, int src_w,
    int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2,
    es_stream_t stream);

int es_vision_f16_to_bf16(
    void* dst_bf16, const void* src_f16, int n, es_stream_t stream);

int es_vision_add_bias_bf16(
    void* dst_bf16, const void* bias_bf16, int rows, int dim, es_stream_t stream);

int es_vision_gelu_tanh_bf16(
    void* dst_bf16, const void* src_bf16, int n, es_stream_t stream);

int es_vision_rope_2d_interleaved_bf16(
    void* q_bf16, void* k_bf16, const float* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, es_stream_t stream);

int es_vision_sdpa_bf16(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    int seq_len, int num_heads, int head_dim, es_stream_t stream);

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
    es_stream_t stream);

es_status_t es_loopcd_extrapolate_guarded_f32(
    float* dst,
    const float* h_cur,
    const float* h_ref,
    uint8_t* out_clamped,
    int32_t n_rows,
    int32_t dim,
    float omega,
    float outlier_rms_mult,
    int32_t preserve_rms,
    es_stream_t stream);

es_status_t es_loopcd_delta_norm_f16(
    const void* h_cur_f16,
    const void* h_ref_f16,
    int32_t n_rows,
    int32_t dim,
    float* out_delta_f32,
    es_stream_t stream);

es_status_t es_loopcd_delta_norm_f32(
    const float* h_cur_f32,
    const float* h_ref_f32,
    int32_t n_rows,
    int32_t dim,
    float* out_delta_f32,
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

es_status_t es_apply_penalties_f32(
    float* logits,
    const int32_t* history,
    const int32_t* hist_lens,
    int32_t rows,
    int32_t vocab_size,
    int32_t hist_stride,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty,
    es_stream_t stream);

es_status_t es_ple_ngram_gather_f16(
    const int32_t* d_token_ids,
    const int32_t* d_slots,
    int32_t* d_slot_tok_hist,
    const void* table_bf16_dev,
    const int64_t* d_head_offsets,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_layer_multipliers,
    void* out_f16,
    int32_t rows,
    int32_t ngram_size,
    int32_t heads_per_ngram,
    int32_t num_heads,
    int32_t head_dim,
    int64_t total_rows,
    int64_t eos_token_id,
    int32_t update_hist,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_OPS_H */
