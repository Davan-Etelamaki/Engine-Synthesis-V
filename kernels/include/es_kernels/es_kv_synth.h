#ifndef ES_KERNELS_KV_SYNTH_H
#define ES_KERNELS_KV_SYNTH_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Engine-Synthesis KV Compaction, SWAR Trellis Codec, Dual-Axis Variance-
 * Balanced KV, Fixed-Max Scale-Shift Softmax, and Nibble-Paired V^T Kernels.
 *
 * All entry points are stateless and stream-safe: callers supply explicit
 * stream-keyed scratch buffers and an es_stream_t (ABI-identical to
 * cudaStream_t). Zero static per-device globals or thread_local scratch.
 * ============================================================================ */

/* Returns required device scratch size (bytes, 256B-aligned regions) for
 * es_kv_compact_prerope_f32. Returns 0 if arguments are invalid. */
size_t es_kv_compact_prerope_scratch_bytes(
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim);

/* Zero-copy GPU Pre-RoPE Semantic KV Compaction (arXiv:2606.03458):
 *   1. Inverse NeoX half-split RoPE on k_in -> k_pre, L2-normalized k_unit,
 *      and 4-bit orthogonal Walsh sign-hash over v_in.
 *   2. Tiled upper-triangular (mirrored symmetric) Gram similarity matrix.
 *   3. Single-CTA persistent O(N) exact bilinear Gram merge with zero-atomic
 *      1024-bit warp-ballot dirty bitmask + __ffs, sharpness preservation on
 *      asymmetric-mass merges, and bounded log-mass attention bias
 *      min(bias_alpha * ln(M), bias_max).
 *   4. Forward NeoX half-split RoPE materialize into k_out/v_out/out_pos.
 *
 * Layouts:
 *   k_in, v_in     : [num_heads, seq_len, head_dim] FP32
 *   pos_in         : [seq_len] int32 (optional; NULL -> 0..seq_len-1)
 *   k_out, v_out   : [num_heads, target_len, head_dim] FP32
 *   attn_bias_out  : [num_heads, target_len] FP32
 *   out_pos        : [num_heads, target_len] int32
 *   scratch        : caller-owned stream-keyed device buffer (>= scratch_bytes)
 * Constraints:
 *   1 <= seq_len <= 1024, 1 <= target_len <= seq_len,
 *   head_dim even in [16, 256], rope_theta > 0. */
es_status_t es_kv_compact_prerope_f32(
    const float* k_in,
    const float* v_in,
    const int32_t* pos_in,
    float* k_out,
    float* v_out,
    float* attn_bias_out,
    int32_t* out_pos,
    void* scratch,
    size_t scratch_bytes,
    int32_t num_heads,
    int32_t seq_len,
    int32_t target_len,
    int32_t head_dim,
    float rope_theta,
    float bias_alpha,
    float bias_max,
    float sharpen_gamma,
    es_stream_t stream);

/* Composed-RoPE Window Shift:
 * Applies in-place relative NeoX half-split RoPE rotation by delta_pos to
 * k_inout [num_heads, seq_len, head_dim] without inverse-RoPE round-trip. */
es_status_t es_kv_shift_rope_f32(
    float* k_inout,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    int32_t delta_pos,
    float rope_theta,
    es_stream_t stream);

/* Register-only __byte_perm SWAR Tail-Biting 16-State Trellis KV Encoder:
 * Encodes x_in [num_rows, dim] FP32 into 2-bit-per-element tail-biting trellis
 * symbols packed 4 per byte into codes_out [num_rows, dim / 4] and per-row
 * scales_out [num_rows]. Requires dim >= 4 and (dim % 4) == 0. */
es_status_t es_kv_trellis_encode_i8(
    const float* x_in,
    int8_t* codes_out,
    float* scales_out,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream);

/* Register-only __byte_perm SWAR Tail-Biting 16-State Trellis KV Decoder:
 * Decodes codes_in [num_rows, dim / 4] + scales_in [num_rows] into FP32
 * x_out [num_rows, dim] using pre-biased +64 dual-table uint32 immediates,
 * 4 values/instruction via __byte_perm, and zero-carry 32-bit add. */
es_status_t es_kv_trellis_decode_f32(
    const int8_t* codes_in,
    const float* scales_in,
    float* x_out,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream);

/* Returns required device scratch size (bytes) for es_kv_varbal_quant_k4v2. */
size_t es_kv_varbal_quant_scratch_bytes(
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim);

/* Calibration-free Dual-Axis Variance-Balanced KV Quantizer (arXiv:2612.20134):
 *   1. Normalized Sylvester Hadamard transform along head_dim on K.
 *   2. 8-iteration log-domain Sinkhorn balancing across (seq_len, head_dim).
 *   3. Absorbed-scale asymmetric RTN: K -> 4-bit [num_heads, seq_len, head_dim/2]
 *      with absorbed row scale in k_scale_out/k_zp_out and inverse col scale in
 *      col_scale_out [num_heads, head_dim]; V -> 2-bit [num_heads, seq_len, head_dim/4]
 *      with v_scale_out/v_zp_out [num_heads, seq_len].
 * Constraints: head_dim in {32, 64, 128}, seq_len >= 1. */
es_status_t es_kv_varbal_quant_k4v2(
    const float* k_in,
    const float* v_in,
    uint8_t* k4_out,
    float* k_scale_out,
    float* k_zp_out,
    uint8_t* v2_out,
    float* v_scale_out,
    float* v_zp_out,
    float* col_scale_out,
    void* scratch,
    size_t scratch_bytes,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    es_stream_t stream);

/* VQ_INDIRECT Per-Query Variance-Balanced Decode Attention with Fixed-Max +
 * Deferred Power-of-Two 2^r Scale-Shift Softmax:
 *   - Resolves each query q via req_row = req_row_ptr[q], len = seq_len_ptr[q].
 *   - Applies Sylvester Hadamard + col_scale[req_row, h, :] to q_in[q, h, :].
 *   - Computes global max via __reduce_max_sync on __float_as_int(fmaxf(x,0)),
 *     anchors integer log2 ceiling r_max for zero per-tile O rescaling, and
 *     uses FTZ-safe two-half pow2i scaling.
 * Layouts:
 *   q_in         : [num_queries, num_heads, head_dim] FP32
 *   k4_pool      : [num_reqs, num_heads, max_seq_len, head_dim / 2] uint8
 *   k_scale_pool : [num_reqs, num_heads, max_seq_len] FP32
 *   k_zp_pool    : [num_reqs, num_heads, max_seq_len] FP32
 *   v2_pool      : [num_reqs, num_heads, max_seq_len, head_dim / 4] uint8
 *   v_scale_pool : [num_reqs, num_heads, max_seq_len] FP32
 *   v_zp_pool    : [num_reqs, num_heads, max_seq_len] FP32
 *   col_scale_pool: [num_reqs, num_heads, head_dim] FP32
 *   req_row_ptr  : [num_queries] int32 (index in [0, num_reqs))
 *   seq_len_ptr  : [num_queries] int32 (length in [1, max_seq_len])
 *   out          : [num_queries, num_heads, head_dim] FP32 */
es_status_t es_kv_varbal_decode_indirect_f32(
    const float* q_in,
    const uint8_t* k4_pool,
    const float* k_scale_pool,
    const float* k_zp_pool,
    const uint8_t* v2_pool,
    const float* v_scale_pool,
    const float* v_zp_pool,
    const float* col_scale_pool,
    const int32_t* req_row_ptr,
    const int32_t* seq_len_ptr,
    float* out,
    int32_t num_queries,
    int32_t num_reqs,
    int32_t num_heads,
    int32_t max_seq_len,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

/* Race-free Even/Odd Nibble-Paired V^T Writer:
 * Quantizes v_in [num_heads, num_tokens, head_dim] (with per-token scale/zp
 * [num_heads, num_tokens]) into 4-bit transposed nibble-paired layout
 * vt_out [num_heads, head_dim, max_seq_len / 2] starting at start_pos.
 * Each byte k = pair_idx is owned by exactly one thread (even=low nibble,
 * odd=high nibble), eliminating RMW races without atomics. */
es_status_t es_kv_write_vt_nibble_paired(
    const float* v_in,
    const float* v_scale,
    const float* v_zp,
    uint8_t* vt_out,
    int32_t num_heads,
    int32_t head_dim,
    int32_t max_seq_len,
    int32_t start_pos,
    int32_t num_tokens,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_KV_SYNTH_H */
