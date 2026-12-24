#ifndef ES_KERNELS_ES_GEMV_MOE_SYNTH_H
#define ES_KERNELS_ES_GEMV_MOE_SYNTH_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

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

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_ES_GEMV_MOE_SYNTH_H */
