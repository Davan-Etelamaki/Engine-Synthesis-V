#ifndef ES_KERNELS_GEMV_H
#define ES_KERNELS_GEMV_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* EXL3, Dense, NVFP4, FP8, MXFP4, Schur, and LM-Head GEMV/GEMM Kernels */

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

/* EXLR8 (kindlingai/exlr8 FORMAT.md v4) codebook/width support.
 * Codebook ids extend the EXL3 0..5 space (unchanged):
 *   6 mcg(E4M3), 7 mul1(E4M3), 8 pmcgx(E4M3), 9 pmul1x(E4M3), 10 q7x(E4M3),
 *   11 mcg-f16, 12 mul1-f16, 13 pmcgx-f16, 14 pmul1x-f16.
 * Width code: plain K 1..6 for 16-bit codebooks and integer-K pair codebooks;
 * 100+2K (101..112) for pair codebooks at half-integer K; 200+4K (203..205)
 * for q7x K0.75/K1/K1.25. Every E4M3 value is rounded round-to-nearest-even
 * and clamped to +-448; EXL3 ids 0..5 keep their unrounded behaviour.
 * Layout: 0 = grouped (gate/up, row-major tile grid), 1 = item128 (down). */
es_status_t es_exlr8_tile_dequant_f32(
    const void* trellis_bytes,
    int32_t num_tiles,
    int32_t bits_code,
    int32_t codebook_id,
    float global_scale,
    void* out_f32,
    es_stream_t stream);

/* scales_f16 (optional, num_tiles half values) applies per-tile scale exactly like
 * the legacy EXL3 pair dequant path; nullptr means global_scale only. */
es_status_t es_exlr8_tile_dequant_f16(
    const void* trellis_bytes,
    int32_t num_tiles,
    int32_t bits_code,
    int32_t codebook_id,
    const void* scales_f16,
    float global_scale,
    void* out_f16,
    es_stream_t stream);

es_status_t es_exlr8_gemv_had(
    const void* x,
    const void* trellis,
    const void* suh,
    const void* svh,
    void* work_x,
    void* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_code,
    int32_t codebook_id,
    int32_t layout,
    es_stream_t stream);

es_status_t es_exlr8_gemv_had_f16_scratch(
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
    int32_t bits_code,
    int32_t codebook_id,
    int32_t layout,
    es_stream_t stream);

/* Mixed-codebook file: unit_codebook_ids is a device u8[] of EXLR8 codebook ids
 * (num_units entries). unit_axis 0 = output 128-channel units (gate/up grouped),
 * 1 = input 128-channel units (down item128). Invalid ids write NaN tiles
 * (fail closed, never a silently wrong codebook). */
es_status_t es_exlr8_gemv_had_mixed(
    const void* x,
    const void* trellis,
    const void* suh,
    const void* svh,
    void* work_x,
    void* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_code,
    const uint8_t* unit_codebook_ids,
    int32_t num_units,
    int32_t unit_axis,
    int32_t layout,
    es_stream_t stream);

/* Native stores (FORMAT.md "Native stores"): dequantize one unit (HF
 * orientation) to row-major fp16. store 0 = mxfp4, 1 = fp8b32;
 * proj 0/1 = gate/up (out=128, in=hidden), 2 = down (out=hidden, in=128). */
es_status_t es_exlr8_native_unit_dequant_f16(
    const void* unit_bytes,
    int32_t store,
    int32_t proj,
    int32_t hidden_dim,
    void* out_f16,
    es_stream_t stream);

es_status_t es_gemv_exl3_had_banded(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end,
    int32_t bits_per_weight, int32_t codebook_id, int32_t x_is_bf16, es_stream_t stream);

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

/* Fused dual EXL3 Hadamard + dual dense FP16 GEMV (GDN qkv + z + a + b). */
es_status_t es_gemv_exl3_had_dual_ab(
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
    const void* w_da_f16,
    void* y_da_f16,
    int32_t n_da,
    const void* w_db_f16,
    void* y_db_f16,
    int32_t n_db,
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

/* Fused BF16 Q+K+V projection GEMM: partitions q_dim + 2*kv_dim across one launch. */
es_status_t es_gemv_dense_bf16_qkv(
    const void* x,
    const void* wq,
    const void* wk,
    const void* wv,
    void* out_q,
    void* out_k,
    void* out_v,
    int32_t rows,
    int32_t k_dim,
    int32_t q_dim,
    int32_t kv_dim,
    es_stream_t stream);

/* Fused multi-layer BF16 K+V projection GEMM (n_layers <= 8) in one launch. */
es_status_t es_gemv_dense_bf16_batched_kv_proj(
    const void* x,
    const void* const* k_ws,
    const void* const* v_ws,
    void* const* k_outs,
    void* const* v_outs,
    int32_t n_layers,
    int32_t rows,
    int32_t k_dim,
    int32_t kv_dim,
    es_stream_t stream);

/* Fused BF16 gate_proj + up_proj + silu(gate)*up GEMM in one launch. */
es_status_t es_gemv_dense_bf16_gate_up_swiglu(
    const void* x,
    const void* wg,
    const void* wu,
    void* out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    es_stream_t stream);

/* Row-wise BF16 -> FP8 E4M3 quantization for dense MLP weights. */
es_status_t es_quant_bf16_to_fp8_e4m3_rowwise(
    const void* w_bf16,
    uint8_t* w_fp8,
    float* scales_f32,
    int32_t rows_n,
    int32_t cols_k,
    es_stream_t stream);

/* Fused W8A16 (FP8 E4M3 weights, BF16 activations) gate+up+SwiGLU GEMV. */
es_status_t es_gemv_dense_bf16_fp8_gate_up_swiglu(
    const void* x_bf16,
    const uint8_t* wg_fp8,
    const float* sg_f32,
    const uint8_t* wu_fp8,
    const float* su_f32,
    void* out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    es_stream_t stream);

/* W8A16 (FP8 E4M3 weights, BF16 activations) dense GEMV. */
es_status_t es_gemv_dense_bf16_fp8(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const float* s_f32,
    void* y_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream);

/* Row-wise BF16 -> signed int8 quantization, same 1-byte weight + f32 row-scale
 * layout as the FP8 path but 7-bit mantissa (much lower quantization error for
 * sensitive drafters such as DFlash2 where E4M3 per-row scaling collapses acceptance). */
es_status_t es_quant_bf16_to_int8_rowwise(
    const void* w_bf16,
    uint8_t* w_i8,
    float* scales_f32,
    int32_t rows_n,
    int32_t cols_k,
    es_stream_t stream);

/* Fused W8A16 (signed int8 weights, BF16 activations) gate+up+SwiGLU GEMV. */
es_status_t es_gemv_dense_bf16_int8_gate_up_swiglu(
    const void* x_bf16,
    const uint8_t* wg_i8,
    const float* sg_f32,
    const uint8_t* wu_i8,
    const float* su_f32,
    void* out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    es_stream_t stream);

/* W8A16 (signed int8 weights, BF16 activations) dense GEMV. */
es_status_t es_gemv_dense_bf16_int8(
    const void* x_bf16,
    const uint8_t* w_i8,
    const float* s_f32,
    void* y_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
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

/* Wave R-B: Blackwell EXL3->NVFP4 native block-scaled prefill toggle (arXiv:2609.26333). */
void es_set_prefill_nvfp4_enabled(int32_t enabled);

int32_t es_get_prefill_nvfp4_enabled(void);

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

es_status_t es_lm_head_screen_argmax_f16_rows(
    const void* x_f16, const uint8_t* hi_nibbles, const void* scales_f16,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    int32_t rows, int32_t k, int32_t n, int32_t bpw, int32_t cb,
    int32_t* d_out_tokens, es_stream_t stream);

/* Wave R-D2: Four Over Six (4/6) NVFP4 + LDA MoE */
void es_set_nvfp4_4over6_enabled(int en);

int es_get_nvfp4_4over6_enabled(void);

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

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_GEMV_H */
