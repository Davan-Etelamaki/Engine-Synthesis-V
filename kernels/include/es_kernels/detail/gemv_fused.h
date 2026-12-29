#ifndef ES_KERNELS_GEMV_FUSED_H
#define ES_KERNELS_GEMV_FUSED_H

#include "../types.h"

#ifdef __cplusplus
extern "C" {
#endif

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

/* === Folded from es_gemv_moe_synth.h === */
/* ============================================================================
 * Sub-Warp Short-K GEMV, SoA Q4_0/Q3 __dp4a GEMV, and Ternary BF16 Decode GEMV
 * ============================================================================ */

/* 4-rows/warp x 8-lanes/row Short-K Sub-Warp BF16->FP32 GEMV.
 * Designed for narrow-K projections (n_in <= 256, general n_in >= 1 supported)
 * using width-8 __shfl_down_sync reductions so all 32 warp lanes stay active.
 * w_bf16:  [n_out, n_in] row-major BF16 weights.
 * x_bf16:  [bsz, n_in]   row-major BF16 activations.
 * out_f32: [bsz, n_out]  row-major FP32 output. */
es_status_t es_gemv_shortk_subwarp_f32(
    const void* w_bf16,
    const void* x_bf16,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream);

/* Structure-of-Arrays [qs | d] Q4_0 LDG.128 + __dp4a GEMV (group size = 32).
 * Each 32-weight group stores 16 contiguous bytes in w_qs:
 *   low nibbles of bytes 0..15  = unsigned q[0..15]  (signed q - 8)
 *   high nibbles of bytes 0..15 = unsigned q[16..31] (signed q - 8)
 * w_qs:     [n_out, n_in / 2]  packed 4-bit weights (16B aligned per row).
 * w_d_f16:  [n_out, n_in / 32] FP16 per-group scales.
 * x_q8:     [bsz, n_in]        int8 quantized activations (16B aligned per row).
 * x_d_f32:  [bsz, n_in / 32]   FP32 per-group activation scales.
 * out_f32:  [bsz, n_out]       FP32 output. */
es_status_t es_gemv_q4_soa_dp4a_f32(
    const uint8_t* w_qs,
    const void* w_d_f16,
    const int8_t* x_q8,
    const float* x_d_f32,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream);

/* Structure-of-Arrays 3-bit signed [-4..+3] __dp4a GEMV (group size = 32).
 * Uses branchless 4-lane signed unpack:
 *   (((u | 0x80808080u) - 0x04040404u) ^ 0x80808080u)
 * Each 32-weight group stores 3 uint32_t words (12 bytes):
 *   word 0: 4 stripes of 4 low-2-bit values for weights 0..15
 *   word 1: 4 stripes of 4 low-2-bit values for weights 16..31
 *   word 2: 8 stripes of 4 high-1-bit values for weights 0..31
 * w_q3:     [n_out, (n_in / 32) * 3] packed uint32_t words.
 * w_d_f16:  [n_out, n_in / 32]       FP16 per-group scales.
 * x_q8:     [bsz, n_in]              int8 quantized activations.
 * x_d_f32:  [bsz, n_in / 32]         FP32 per-group activation scales.
 * out_f32:  [bsz, n_out]             FP32 output. */
es_status_t es_gemv_q3_soa_dp4a_f32(
    const uint32_t* w_q3,
    const void* w_d_f16,
    const int8_t* x_q8,
    const float* x_d_f32,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream);

/* Branchless 2-bit ternary BF16-pair decode GEMV.
 * Code mapping (2 bits per weight, 4 weights per byte, LSB first):
 *   00 -> 0.0 (0x0000), 01 -> +1.0 (0x3F80), 11 -> -1.0 (0xBF80), 10 -> 0.0 (0x0000).
 * w_packed_2b: [n_out, n_in / 4] packed 2-bit ternary weights (n_in % 4 == 0).
 * row_scales:  optional [n_out] FP32 per-row scales (NULL => 1.0f).
 * x_bf16:      [bsz, n_in] row-major BF16 activations.
 * out_f32:     [bsz, n_out] row-major FP32 output. */
es_status_t es_gemv_ternary_bf16_f32(
    const uint8_t* w_packed_2b,
    const float* row_scales,
    const void* x_bf16,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream);

/* ============================================================================
 * Sparse MoE Bucketed Dispatcher, Sliding-Window LRU Heat Planner, & MXFP4
 * ============================================================================ */

/* Descending token-count bucketed sparse MoE dispatcher (bucket_size = 32).
 * Counts per-expert token assignments, sorts active experts descending by token
 * count (tie-breaking by ascending expert_id), and computes per-bucket max token
 * counts to minimize padded GEMM FLOPs. Supports 1 <= num_experts <= 1024.
 * d_expert_ids:          [num_tokens * top_k] int32 routed expert IDs (<0 ignored).
 * d_out_sorted_experts:  [num_experts] int32 active IDs descending, -1 for inactive.
 * d_out_sorted_counts:   [num_experts] int32 token counts in sorted order.
 * d_out_expert_offsets:  [num_experts + 1] int32 exclusive prefix sum of sorted counts.
 * d_out_bucket_max:      [(num_experts + 31) / 32] int32 max token count per 32-expert bucket.
 * d_out_num_active:      [1] int32 count of active experts (count > 0). */
es_status_t es_moe_bucket_sort_experts(
    const int32_t* d_expert_ids,
    int32_t* d_out_sorted_experts,
    int32_t* d_out_sorted_counts,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_bucket_max,
    int32_t* d_out_num_active,
    int32_t num_tokens,
    int32_t top_k,
    int32_t num_experts,
    es_stream_t stream);

/* Sliding-window LRU expert-heat planner with hysteresis.
 * Updates d_heat_ema[e] = decay * d_heat_ema[e] + (1 - decay) * d_expert_counts[e].
 * Plans a single (evict, promote) cache swap only when both experts satisfy
 * (current_step - last_swap_step[e]) >= min_steps (default 32) and relative gain
 * (heat[promote] - heat[evict]) / total_heat >= min_gain (default 0.02f).
 * If apply_swap != 0 and a swap triggers, updates d_resident_mask and d_last_swap_step. */
es_status_t es_moe_lru_heat_step(
    const int32_t* d_expert_counts,
    float* d_heat_ema,
    uint8_t* d_resident_mask,
    int32_t* d_last_swap_step,
    int32_t* d_out_evict_id,
    int32_t* d_out_promote_id,
    float* d_out_swap_gain,
    int32_t num_experts,
    int32_t current_step,
    float decay,
    float min_gain,
    int32_t min_steps,
    int32_t apply_swap,
    es_stream_t stream);

/* OCP MXFP4 E2M1/E8M0 block decoder (32 elements per block) with exact edge cases:
 *   E8M0 u8 == 0   -> exact IEEE-754 FP32 subnormal 2^-127 (0x00400000)
 *   E8M0 u8 == 255 -> NaN sentinel flushed cleanly to 0.0f
 *   E8M0 1..254    -> exact normal power-of-two 2^(u8 - 127)
 * packed_e2m1: [num_blocks, 16] packed E2M1 nibbles (low=even, high=odd).
 * scales_e8m0: [num_blocks]     OCP E8M0 unsigned 8-bit exponents.
 * out_f32:     [num_blocks, 32] decoded FP32 values. */
es_status_t es_mxfp4_e2m1_e8m0_decode_f32(
    const uint8_t* packed_e2m1,
    const uint8_t* scales_e8m0,
    float* out_f32,
    int32_t num_blocks,
    es_stream_t stream);

/* === Folded from es_gemv_moe_gap.h === */
/* ============================================================================
 * NVFP4 16-Instruction Decode, MXFP8 Bit-Reinterpretation, IEEE div_cap,
 * Padded-SMEM (stride=9) Q4_0 Prefill MMQ, and 16D Integer Lattice Unranker
 * ============================================================================ */

/* 16-instruction register-only NVFP4 (E2M1) -> FP16 decoder (zero LUTs).
 * Unpacks 8 nibbles per uint32_t word (low nibble = even index, high = odd)
 * via direct FP16 subnormal/normal bit placement + hmul2 by 2^14.
 * packed_e2m1: [num_elems / 2] packed E2M1 nibbles (num_elems > 0, multiple of 16).
 * scales_f16:  optional [num_elems / 16] FP16 per-16-element scales (NULL => 1.0).
 * out_f16:     [num_elems] decoded FP16 values. */
es_status_t es_nvfp4_decode16_f16(
    const uint8_t* packed_e2m1,
    const void* scales_f16,
    void* out_f16,
    int32_t num_elems,
    es_stream_t stream);

/* OCP MXFP8 (E4M3FN + E8M0) bit-reinterpretation decoder to BF16 (32 elems/block).
 * Handles E4M3FN normals, subnormals, signed zero, NaN (0x7F/0xFF -> 0.0), and
 * E8M0 edge exponents (0x00 -> 2^-127, 0xFF -> NaN flushed to 0.0).
 * data_e4m3:   [num_blocks * 32] E4M3FN bytes.
 * scales_e8m0: [num_blocks]      OCP E8M0 unsigned 8-bit exponents.
 * out_bf16:    [num_blocks * 32] decoded BF16 values. */
es_status_t es_mxfp8_decode_bf16(
    const uint8_t* data_e4m3,
    const uint8_t* scales_e8m0,
    void* out_bf16,
    int32_t num_blocks,
    es_stream_t stream);

/* Bit-exact IEEE-754 division by 25.0f using fused residual refinement:
 *   q = x * 0.04f;
 *   r = fmaxf(fmaf(q, 25.0f, -x), -FLT_MAX);
 *   out = fmaf(-r, 0.04f, q);
 * Bit-identical to IEEE-754 (x / 25.0f) across finite, signed-zero, Inf, and NaN.
 * in_f32:  [n] FP32 inputs.
 * out_f32: [n] FP32 outputs. */
es_status_t es_div_cap_25_f32(
    const float* in_f32,
    float* out_f32,
    int32_t n,
    es_stream_t stream);

/* Padded-SMEM (stride=9) 2D register-tiled __dp4a Q4_0 prefill MMQ.
 * Tile geometry: BN=64 x BM=32 with smem_w[64][9] and smem_x[32][9] (8 int8x4
 * words + 1 scale word per row, gcd(9,32)==1 => zero SMEM bank conflicts).
 * w_qs:    [n_out, n_in / 2]  packed 4-bit weights (low=0..15, high=16..31, signed q-8).
 * w_d_f16: [n_out, n_in / 32] FP16 per-group scales (group size = 32).
 * x_q8:    [bsz, n_in]        int8 quantized activations.
 * x_d_f32: [bsz, n_in / 32]   FP32 per-group activation scales.
 * out_f32: [bsz, n_out]       FP32 output. */
es_status_t es_mmq_q4_soa_smem9_f32(
    const uint8_t* w_qs,
    const void* w_d_f16,
    const int8_t* x_q8,
    const float* x_d_f32,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream);

/* 9-step branchless bitwise binary search 16D integer lattice unranker.
 * Unpacks each 16-element int8 block from a 64-bit integer rank (four 16-bit
 * quad keys, LSB-first) via four Z^4 energy-shell quads (512 lattice points,
 * ||v||^2 <= 10) using a 9-step warp-uniform bitwise split (256..1).
 * ranks:      [num_blocks]      uint64_t packed 4x16-bit quad keys per block.
 * cdf_512:    optional [512]    strictly monotonic uint32_t CDF (cdf[0]==0);
 *                               NULL uses built-in Z^4 energy-shell CDF.
 * out_i8:     [num_blocks * 16] unpacked int8 lattice vectors. */
es_status_t es_lattice16_unrank_i8(
    const uint64_t* ranks,
    const uint32_t* cdf_512,
    int8_t* out_i8,
    int32_t num_blocks,
    es_stream_t stream);

/* ============================================================================
 * Per-Token Entropy-Matched MoE Router, Warp-Shuffle Top-8, & Branchless E2M1
 * ============================================================================ */

/* Per-token intrinsic entropy-matched MoE router temperature solver T*(x).
 * Runs 10 vectorized warp-parallel bisection steps on [0.05, 2.50] solving
 *   exp(H(softmax(r / T*))) == k_target
 * per token using single-pass log-sum-exp entropy accumulation.
 * logits_f32:     [num_tokens, num_experts] input router logits.
 * out_temp_f32:   optional [num_tokens]     solved per-token T*(x).
 * out_eff_k_f32:  optional [num_tokens]     achieved exp(H(softmax(r / T*))).
 * out_probs_f32:  optional [num_tokens, num_experts] softmax(r / T*) probabilities.
 * k_target:       target effective expert count (> 1.0f). */
es_status_t es_moe_entropy_temp_route_f32(
    const float* logits_f32,
    float* out_temp_f32,
    float* out_eff_k_f32,
    float* out_probs_f32,
    int32_t num_tokens,
    int32_t num_experts,
    float k_target,
    es_stream_t stream);

/* 8-round warp-shuffle warp_max_idx top-8 MoE selector with deterministic
 * lowest-ID tie-breaking.
 * scores_f32:      [num_tokens, num_experts] router scores/probabilities (num_experts >= 8).
 * out_ids_i32:     [num_tokens, 8]           selected top-8 expert IDs.
 * out_weights_f32: [num_tokens, 8]           selected top-8 weights (renormalized if renorm != 0).
 * renorm:          non-zero to normalize top-8 weights to sum to 1.0f. */
es_status_t es_moe_warp_top8_f32(
    const float* scores_f32,
    int32_t* out_ids_i32,
    float* out_weights_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t renorm,
    es_stream_t stream);

/* Hardware-exact branchless IEEE-RNE E2M1 quantizer.
 * Uses alternating <= / < midpoint chain (!(ax<=0.25f) + !(ax<0.75f) + ...)
 * with NaN -> magnitude 7 and -0.0 sign preservation.
 * in_f32:        [n]     FP32 inputs (n > 0 and even).
 * out_packed_u8: [n / 2] packed E2M1 nibbles (low=even, high=odd). */
es_status_t es_quant_e2m1_branchless_u8(
    const float* in_f32,
    uint8_t* out_packed_u8,
    int32_t n,
    es_stream_t stream);


#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_GEMV_FUSED_H */
