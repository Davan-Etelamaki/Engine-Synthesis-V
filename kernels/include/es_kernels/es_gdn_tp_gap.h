#ifndef ES_KERNELS_GDN_TP_GAP_H
#define ES_KERNELS_GDN_TP_GAP_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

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

#endif /* ES_KERNELS_GDN_TP_GAP_H */
