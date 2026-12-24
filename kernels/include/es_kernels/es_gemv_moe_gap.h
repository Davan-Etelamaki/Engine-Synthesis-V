#ifndef ES_KERNELS_ES_GEMV_MOE_GAP_H
#define ES_KERNELS_ES_GEMV_MOE_GAP_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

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

#endif /* ES_KERNELS_ES_GEMV_MOE_GAP_H */
