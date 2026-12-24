#ifndef ES_KERNELS_GDN_OPS_SYNTH_H
#define ES_KERNELS_GDN_OPS_SYNTH_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Synthesized GDN SMEM-Fused, Transposed Decode, Subspace Projection,
 * Pre-SiLU Z-Needle Shaving, Middle-Band Residual Steering, and Histogram
 * / Sampled-Bound Split-Row Radix Top-K Kernels.
 *
 * All kernels are stateless with respect to host/device globals (caller-owned
 * stream-keyed scratch only; zero static per-device or thread_local buffers).
 * ============================================================================ */

/* 1. Fused SMEM-only chunked GDN WY preparation: T_inv -> W, U.
 * Computes lower-triangular A[i,j] = beta[i] * exp(g_cum[i] - g_cum[j]) * <k_i, k_j>
 * and T_inv = (I + A)^(-1) purely in SMEM (bank-conflict-free stride 20, chunk_size <= 16),
 * immediately emitting W and U without writing T_inv to HBM.
 *
 * Layouts:
 *   k:        [bsz, num_heads, seqlen, k_dim] fp32
 *   v:        [bsz, num_heads, seqlen, v_dim] fp32
 *   beta:     [bsz, num_heads, seqlen] fp32
 *   g_cumsum: [bsz, num_heads, seqlen] fp32 (chunk-local cumulative log-decay <= 0)
 *   w_out:    [bsz, num_heads, seqlen, k_dim] fp32
 *   u_out:    [bsz, num_heads, seqlen, v_dim] fp32
 */
es_status_t es_gdn_prepare_wy_wu_smem_f32(
    const float* k,
    const float* v,
    const float* beta,
    const float* g_cumsum,
    float* w_out,
    float* u_out,
    int32_t bsz,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    es_stream_t stream);

/* 2a. Transposed GDN decode S[bsz, num_v_heads, v_dim, k_dim] fp32.
 * 32-lane float4 coalesced row streaming with register-resident k4/q4,
 * zero __syncthreads() in the row loop, and 5-step __shfl_xor_sync reductions.
 *
 * Layouts:
 *   q:     [bsz, num_k_heads, k_dim] fp32
 *   k:     [bsz, num_k_heads, k_dim] fp32
 *   v:     [bsz, num_v_heads, v_dim] fp32
 *   g:     [bsz, num_v_heads] fp32 (log-decay <= 0; decay = exp(g))
 *   beta:  [bsz, num_v_heads] fp32
 *   state: [bsz, num_v_heads, v_dim, k_dim] fp32 (updated in-place)
 *   out:   [bsz, num_v_heads, v_dim] fp32
 */
es_status_t es_gdn_decode_transposed_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* state,
    float* out,
    int32_t bsz,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    es_stream_t stream);

/* 2b. Causal depthwise Conv1D (K=4) + piggybacked inter-token RMSNorm barrier
 * with L2 global prefetch (prefetch.global.L2 on sm_80+).
 *
 * Layouts:
 *   x:            [bsz, channels] fp32
 *   conv_w:       [channels, 4] fp32
 *   conv_b:       [channels] fp32 (optional, may be NULL)
 *   conv_state:   [bsz, channels, 4] fp32 (shifted and updated in-place)
 *   norm_w:       [channels] fp32 (optional, may be NULL -> unit weight)
 *   out:          [bsz, channels] fp32
 *   prefetch_ptr: optional global pointer to prefetch into L2 (may be NULL)
 */
es_status_t es_conv_rmsnorm_piggyback_f32(
    const float* x,
    const float* conv_w,
    const float* conv_b,
    float* conv_state,
    const float* norm_w,
    float* out,
    const void* prefetch_ptr,
    size_t prefetch_bytes,
    int32_t bsz,
    int32_t channels,
    int32_t apply_silu,
    float eps,
    es_stream_t stream);

/* 3. Zero-weight-copy runtime subspace projection + optional tangential
 * projection and soft magnitude cap:
 *   y = x - beta * (x @ Q^T) @ Q
 *   if (tangential != 0 && ref != NULL): y <- y - (<y, ref> / ||ref||^2) * ref
 *   if (cap_ratio > 0 && ref != NULL):   y <- y * (limit * tanh(||y|| / limit) / ||y||),
 *                                        where limit = cap_ratio * ||ref||.
 *
 * Layouts:
 *   x:   [rows, dim] fp32
 *   q:   [rank, dim] fp32 (row-major orthonormal basis, rank <= 1024)
 *   ref: [rows, dim] fp32 (optional, may be NULL)
 *   out: [rows, dim] fp32 (may alias x)
 */
es_status_t es_subspace_project_f32(
    const float* x,
    const float* q,
    const float* ref,
    float* out,
    int32_t rows,
    int32_t dim,
    int32_t rank,
    float beta,
    int32_t tangential,
    float cap_ratio,
    es_stream_t stream);

/* 4a. Pre-SiLU dimensionless z-needle shaving fused with SwiGLU:
 *   g_sm = (g > 0) ? (s_g * c * tanh(g / (c * s_g))) : g   (exact f(0) == 0)
 *   out  = silu(g_sm) * up
 *
 * Layouts:
 *   gate:      [rows, cols] fp32
 *   up:        [rows, cols] fp32
 *   row_scale: [rows] fp32 (optional per-row s_g; if NULL, uses default_scale)
 *   out:       [rows, cols] fp32
 */
es_status_t es_swiglu_zshave_f32(
    const float* gate,
    const float* up,
    const float* row_scale,
    float* out,
    int32_t rows,
    int32_t cols,
    float default_scale,
    float shave_c,
    es_stream_t stream);

/* 4b. Middle-band residual steering add:
 *   Active iff band_start <= layer_idx <= band_end.
 *   out[r, d] = residual[r, d] + (alpha * gate_r) * steer_vec[d]
 *   Outside band: copies residual -> out if out != residual.
 *
 * Layouts:
 *   residual:  [rows, dim] fp32
 *   steer_vec: [dim] fp32
 *   row_gate:  [rows] fp32 (optional per-row multiplier; if NULL, 1.0)
 *   out:       [rows, dim] fp32 (may alias residual)
 */
es_status_t es_residual_steer_add_f32(
    const float* residual,
    const float* steer_vec,
    const float* row_gate,
    float* out,
    int32_t rows,
    int32_t dim,
    int32_t layer_idx,
    int32_t band_start,
    int32_t band_end,
    float alpha,
    es_stream_t stream);

/* 5. 256-bin IEEE-754 float-order top-byte histogram top-k (N <= 6144) and
 * sampled-bound split-row radix top-k (N > 6144).
 *
 * Query required caller-owned scratch size via es_hist_topk_scratch_bytes().
 * For N <= 6144, scratch may be NULL (0 bytes required).
 * For N > 6144, caller supplies device scratch of at least scratch_bytes.
 *
 * Layouts:
 *   scores:   [rows, n] fp32
 *   out_vals: [rows, k] fp32 (sorted descending for k <= 256)
 *   out_idx:  [rows, k] int32 (0-based column indices)
 */
size_t es_hist_topk_scratch_bytes(int32_t rows, int32_t n, int32_t k);

es_status_t es_hist_topk_f32(
    const float* scores,
    float* out_vals,
    int32_t* out_idx,
    void* scratch,
    size_t scratch_bytes,
    int32_t rows,
    int32_t n,
    int32_t k,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_GDN_OPS_SYNTH_H */
