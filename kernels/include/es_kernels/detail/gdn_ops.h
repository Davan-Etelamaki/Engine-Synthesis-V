#ifndef ES_KERNELS_GDN_OPS_H
#define ES_KERNELS_GDN_OPS_H

#include "../types.h"

#ifdef __cplusplus
extern "C" {
#endif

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

es_status_t es_gdn_step_v2_fp8s_state_fused_norm_had(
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
    void* out_y_scratch,
    const void* z_f16,
    const void* norm_w_f16,
    const void* suh_f16,
    void* out_had,
    float norm_eps,
    int32_t is_sigmoid,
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

/* 2x-SM split ping-pong GDN B=2 recurrent decode launcher (stream-keyed done flags). */
es_status_t es_gdn_pingpong_b2_f32(
    const float* src_m0,
    float* dst_m1,
    float* dst_m2,
    const float* q0,
    const float* k0,
    const float* v0,
    const float* q1,
    const float* k1,
    const float* v1,
    const float* decay0,
    const float* beta0,
    const float* decay1,
    const float* beta1,
    float* out_y0,
    float* out_y1,
    int32_t num_heads,
    int32_t dim,
    es_stream_t stream);

/* === Folded from es_gdn_ops_synth.h === */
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

/* === Folded from es_gdn_tp_gap.h === */
/* ============================================================================
 * Block-Diagonal Neumann Series (I + A)^(-1) for BT=64 Chunked GDN,
 * Chunk-Boundary-Independent Sparse GDN State Snapshot,
 * Push-Only Double-Buffered Flag-Free (-0.0 / 0x8000) TP All-Reduce with
 * Host Fault-Release, Pre-Ada Branchless E4M3x4 -> FP32 Bit-Shift, and
 * Order-Independent Two-Pass XOR xxHash32 KV Page Hash.
 *
 * All entry points are stateless with respect to host/device globals:
 * caller-owned stream-keyed scratch only; zero static per-device or
 * thread_local buffers.
 * ============================================================================ */

/* 1a. Block-Diagonal Neumann Series inverse T = (I + A)^(-1) for BT=64.
 * Splits 64x64 strictly lower-triangular (I + A) = D + N into four 16x16
 * diagonal blocks inverted in parallel (15 sequential rounds), computes
 * nilpotent M = D^(-1) N (M^4 = 0), (I + M)^(-1) = (I - M)(I + M^2),
 * and T = (I + M)^(-1) D^(-1).
 *
 * Layouts:
 *   a_in:      [num_mats, 64, 64] row-major fp32 (strict lower triangle used)
 *   t_out:     [num_mats, 64, 64] row-major fp32 (lower triangular; may alias a_in)
 *   num_mats:  number of 64x64 matrices (>= 1)
 *   valid_len: active leading dimension in [1, 64] (entries >= valid_len masked)
 */
es_status_t es_gdn_neumann_inv64_f32(
    const float* a_in,
    float* t_out,
    int32_t num_mats,
    int32_t valid_len,
    es_stream_t stream);

/* 1b. Chunk-boundary-independent sparse GDN state snapshot.
 * Computes exact intra-chunk recurrent state S_t ONLY for rows where
 * out_rows[t] > 0 (1-based output slot index into snap_out):
 *   S_t = exp(g_cum[t]) * s_chunk_init[bh, c]
 *       + sum_{j=0}^{r} exp(g_cum[t] - g_cum[t0 + j]) * k[bh, t0 + j] (x) v_new[bh, t0 + j]
 * where c = t / chunk_size, t0 = c * chunk_size, r = t - t0.
 *
 * Layouts:
 *   s_chunk_init: [bsz * num_heads, num_chunks, k_dim, v_dim] fp32
 *   k:            [bsz * num_heads, seqlen, k_dim] fp32
 *   v_new:        [bsz * num_heads, seqlen, v_dim] fp32
 *   g_cum:        [bsz * num_heads, seqlen] fp32 (chunk-local cumulative log-decay <= 0)
 *   out_rows:     [seqlen] int32 (0 = skip; > 0 = 1-based slot index in [1, max_snaps])
 *   snap_out:     [max_snaps, bsz * num_heads, k_dim, v_dim] fp32
 */
es_status_t es_gdn_sparse_state_snap_f32(
    const float* s_chunk_init,
    const float* k,
    const float* v_new,
    const float* g_cum,
    const int32_t* out_rows,
    float* snap_out,
    int32_t bsz,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    int32_t max_snaps,
    es_stream_t stream);

/* 2a. Initialize a rank's double-buffered Lamport staging inbox to -0.0 (0x8000).
 *   peer_buf: [2 * world_size * num_elems] uint16 (raw BF16 bits)
 */
es_status_t es_tp_lamport_init_buf_bf16(
    uint16_t* peer_buf,
    int32_t world_size,
    int32_t num_elems,
    es_stream_t stream);

/* 2b. Push-only double-buffered flag-free (-0.0 / 0x8000) Lamport one-shot
 * TP all-reduce with fixed rank-order FP32 accumulation, single BF16 round,
 * and host fault-release clean exit.
 *
 * Layouts:
 *   in_bf16:         [num_elems] uint16 (raw BF16 bits for my_rank)
 *   out_bf16:        [num_elems] uint16 (raw BF16 reduced output)
 *   peer_bufs:       [world_size] device array of uint16_t* UVA staging buffers,
 *                    each of length 2 * world_size * num_elems uint16s
 *   fault_flag:      optional host-mapped or device int32 flag (!= 0 aborts poll cleanly)
 *   fault_triggered: optional device int32 set to 1 if any thread exited on fault_flag
 *   my_rank:         rank id in [0, world_size - 1]
 *   world_size:      number of participating ranks in [1, 8]
 *   num_elems:       number of BF16 elements (>= 1)
 *   step:            monotonically increasing step counter (selects double-buffer slot step & 1)
 */
es_status_t es_tp_lamport_allreduce_bf16(
    const uint16_t* in_bf16,
    uint16_t* out_bf16,
    uint16_t* const* peer_bufs,
    const int32_t* fault_flag,
    int32_t* fault_triggered,
    int32_t my_rank,
    int32_t world_size,
    int32_t num_elems,
    int32_t step,
    es_stream_t stream);

/* 3. Pre-Ada branchless exact E4M3x4 -> FP32 bit-shift conversion.
 * Maps all 256 OCP FP8 E4M3FN codes (normal, subnormal, signed zero, and NaN)
 * via __byte_perm + (>> 1) to FP16 * 2^(-8), then scales by 256.0f * extra_scale.
 *
 * Layouts:
 *   e4m3_in:     [num_elems] uint8 (E4M3FN bit patterns)
 *   f32_out:     [num_elems] fp32
 *   num_elems:   element count (>= 1)
 *   extra_scale: additional multiplicative scale (pass 1.0f for exact E4M3 value)
 */
es_status_t es_e4m3x4_to_f32(
    const uint8_t* e4m3_in,
    float* f32_out,
    int64_t num_elems,
    float extra_scale,
    es_stream_t stream);

/* 4. Order-independent GPU-parallel two-pass XOR xxHash32 KV page hash.
 * Computes bit-identical 64-bit hash across any warp/block reduction order
 * and CPU reference using commutative/associative XOR reduction of
 * position-salted avalanche(word ^ (idx * PRIME + seed)) seeded from
 * (layer_id, head_id, page_idx, kv_tag, dtype_tag, n_lo, n_hi).
 *
 * Layouts:
 *   page_data:               [num_pages, page_bytes] raw byte buffer
 *   out_hashes:              [num_pages] uint64 output hashes
 *   scratch_partials:        optional caller-owned [num_pages * blocks_per_page] uint64
 *                            (required when blocks_per_page > 1; may be NULL if == 1)
 *   num_pages:               number of pages (>= 1)
 *   page_bytes:              byte size per page (>= 1)
 *   layer_id, head_id, base_page_idx, kv_tag, dtype_tag: 32-bit metadata tags
 *                            (page p uses page_idx = base_page_idx + p)
 *   blocks_per_page:         Pass-1 blocks per page (>= 1; > 1 runs two-pass reduction)
 */
es_status_t es_kv_page_xor_xxhash64(
    const uint8_t* page_data,
    uint64_t* out_hashes,
    uint64_t* scratch_partials,
    int32_t num_pages,
    uint64_t page_bytes,
    uint32_t layer_id,
    uint32_t head_id,
    uint32_t base_page_idx,
    uint32_t kv_tag,
    uint32_t dtype_tag,
    int32_t blocks_per_page,
    es_stream_t stream);


#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_GDN_OPS_H */
