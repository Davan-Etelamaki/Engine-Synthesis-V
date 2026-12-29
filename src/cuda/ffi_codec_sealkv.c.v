module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/common.h>
#include <es_kernels/gdn.h>
#include <es_kernels/gemv.h>
#include <es_kernels/kv_attn.h>
#include <es_kernels/kv_cache.h>
#include <es_kernels/ops.h>

// Hadamard TC MMA, EXL3 pair codebook, bitplane LM-head, SealKV CPTC10
fn C.es_had128_tc_mma_f16(x voidptr, y voidptr, pre_scale voidptr, post_scale voidptr, rows i32, cols i32, scale f32, stream voidptr) int
fn C.es_exl3_pair_codebook_dequant_f16(trellis_bytes voidptr, scales_f16 voidptr, out_f16 voidptr, num_tiles i32, bits_x2 i32, codebook_id i32, global_scale f32, stream voidptr) int
fn C.es_exlr8_tile_dequant_f32(trellis_bytes voidptr, num_tiles i32, bits_code i32, codebook_id i32, global_scale f32, out_f32 voidptr, stream voidptr) int
fn C.es_exlr8_tile_dequant_f16(trellis_bytes voidptr, num_tiles i32, bits_code i32, codebook_id i32, scales_f16 voidptr, global_scale f32, out_f16 voidptr, stream voidptr) int
fn C.es_exlr8_gemv_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_code i32, codebook_id i32, layout i32, stream voidptr) int
fn C.es_exlr8_gemv_had_f16_scratch(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, w_f16_scratch voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_code i32, codebook_id i32, layout i32, stream voidptr) int
fn C.es_exlr8_gemv_had_mixed(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_code i32, unit_codebook_ids &u8, num_units i32, unit_axis i32, layout i32, stream voidptr) int
fn C.es_exlr8_native_unit_dequant_f16(unit_bytes voidptr, store i32, proj i32, hidden_dim i32, out_f16 voidptr, stream voidptr) int
fn C.es_lmhead_bitplane_prune_f16(x_f16 voidptr, w_planes &u32, row_scales_f16 voidptr, out_logits &f32, out_topk_ids &i32, out_topk_vals &f32, out_survivor_count &i32, vocab_size i32, k_dim i32, top_k i32, softcap f32, stream voidptr) int
fn C.es_sealkv_cptc10_encode_f16(src_f16 voidptr, out_codes &u8, out_meta_f16 voidptr, num_vecs i32, head_dim i32, stream voidptr) int
fn C.es_sealkv_cptc10_decode_attn_f16(q_f16 voidptr, sink_k_f16 voidptr, sink_v_f16 voidptr, sealed_k_codes &u8, sealed_k_meta_f16 voidptr, sealed_v_codes &u8, sealed_v_meta_f16 voidptr, ring_k_f16 voidptr, ring_v_f16 voidptr, out_f16 voidptr, seq_len i32, sink_len i32, sealed_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream voidptr) int

// Green context trio, graph flushed deps, GDN lossless codec, GQA SplitKV verify
// Pass voidptr to C11 es_stream_t* / const es_graph_node_t* params (implicit void* conversion).
fn C.es_green_ctx_create_trio(transfer_sms i32, aux_sms i32, coscheduled_sm_count i32, out_compute_stream voidptr, out_transfer_stream voidptr, out_aux_stream voidptr, out_active &i32, out_compute_sms &i32, out_transfer_sms &i32, out_aux_sms &i32) int
fn C.es_green_ctx_destroy_trio(compute_stream voidptr, transfer_stream voidptr, aux_stream voidptr) int
fn C.es_graph_add_deps_flushed(graph voidptr, from_nodes voidptr, to_nodes voidptr, edge_types &i32, num_deps i32, out_flush_count &i32) int
fn C.es_gdn_state_lossless_encode_f32(d_states &f32, d_packets voidptr, d_packet_sizes &u32, num_matrices i32, packet_stride_bytes i32, stream voidptr) int
fn C.es_gdn_state_lossless_decode_f32(d_packets voidptr, d_states_out &f32, d_matrix_status &i32, num_matrices i32, packet_stride_bytes i32, verify_crc_sync i32, stream voidptr) int
fn C.es_kv_gqa_splitkv_verify_f16(q voidptr, k_prefix voidptr, v_prefix voidptr, k_verify voidptr, v_verify voidptr, d_tree_mask &u64, d_split_out &f32, d_split_lse &f32, out voidptr, out_lse &f32, bsz i32, verify_len i32, prefix_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, num_prefix_splits i32, sm_scale f32, stream voidptr) int

// Photon LSE hierarchical attention, QSA subblock8 max-score, guarded LoopCD
fn C.es_photon_lse_compress_f16(k_fine voidptr, v_fine voidptr, q_probe voidptr, k_coarse voidptr, v_coarse voidptr, log_m_eff_out &f32, num_chunks i32, chunk_size i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream voidptr) int
fn C.es_photon_lse_hier_attn_f16(q voidptr, k_fine voidptr, v_fine voidptr, k_coarse voidptr, v_coarse voidptr, coarse_log_m_eff &f32, out voidptr, lse_out &f32, rows i32, fine_len i32, coarse_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream voidptr) int
fn C.es_photon_inclusion_exclusion_sub_f16(q voidptr, o_total_io voidptr, lse_total_io &f32, k_coarse_sub voidptr, v_coarse_sub voidptr, log_m_eff_sub &f32, k_fine_add voidptr, v_fine_add voidptr, rows i32, num_promoted i32, num_fine_add i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream voidptr) int
fn C.es_qsa_subblock8_pool_f16(k_in_f16 voidptr, k_rope_out_f16 voidptr, k_sub_f16_out voidptr, k_sub_fp8_out voidptr, pos_dev &i32, pos_is_per_token i32, num_tokens i32, num_kv_heads i32, head_dim i32, rotary_dim i32, rope_base_theta f32, stream voidptr) int
fn C.es_qsa_subblock8_max_score_topk_f16(q_f16 voidptr, k_sub_in voidptr, d_num_pages &i32, page_scores_out &f32, topk_pages_out &i32, selected_k_out &i32, bsz i32, max_pages i32, num_q_heads i32, num_kv_heads i32, head_dim i32, k_is_fp8 i32, sm_scale f32, mass_thresh f32, min_k i32, max_k i32, sink_pages i32, recent_pages i32, stream voidptr) int
fn C.es_loopcd_extrapolate_guarded_f16(dst_f16 voidptr, h_cur_f16 voidptr, h_ref_f16 voidptr, think_mask_dev &u8, n_rows int, dim int, alpha f32, outlier_rms_mult f32, preserve_rms int, stream voidptr) int
fn C.es_loopcd_extrapolate_guarded_f32(dst &f32, h_cur &f32, h_ref &f32, out_clamped &u8, n_rows i32, dim i32, omega f32, outlier_rms_mult f32, preserve_rms i32, stream voidptr) int
fn C.es_loopcd_delta_norm_f16(h_cur_f16 voidptr, h_ref_f16 voidptr, n_rows i32, dim i32, out_delta_f32 &f32, stream voidptr) int
fn C.es_loopcd_delta_norm_f32(h_cur_f32 &f32, h_ref_f32 &f32, n_rows i32, dim i32, out_delta_f32 &f32, stream voidptr) int

// ============================================================================
// Public V Wrappers (17 codec, SealKV, and hierarchical attention entry points)
// ============================================================================

pub fn had128_tc_mma_f16(x voidptr, y voidptr, pre_scale voidptr, post_scale voidptr, rows i32, cols i32, scale f32, stream Stream) int {
	return C.es_had128_tc_mma_f16(x, y, pre_scale, post_scale, rows, cols, scale, stream)
}

pub fn exl3_pair_codebook_dequant_f16(trellis_bytes voidptr, scales_f16 voidptr, out_f16 voidptr, num_tiles i32, bits_x2 i32, codebook_id i32, global_scale f32, stream Stream) int {
	return C.es_exl3_pair_codebook_dequant_f16(trellis_bytes, scales_f16, out_f16, num_tiles, bits_x2, codebook_id, global_scale, stream)
}

pub fn exlr8_tile_dequant_f32(trellis_bytes voidptr, num_tiles i32, bits_code i32, codebook_id i32, global_scale f32, out_f32 voidptr, stream Stream) int {
	return C.es_exlr8_tile_dequant_f32(trellis_bytes, num_tiles, bits_code, codebook_id, global_scale, out_f32, stream)
}

pub fn exlr8_tile_dequant_f16(trellis_bytes voidptr, num_tiles i32, bits_code i32, codebook_id i32, scales_f16 voidptr, global_scale f32, out_f16 voidptr, stream Stream) int {
	return C.es_exlr8_tile_dequant_f16(trellis_bytes, num_tiles, bits_code, codebook_id, scales_f16, global_scale, out_f16, stream)
}

pub fn exlr8_gemv_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_code i32, codebook_id i32, layout i32, stream Stream) int {
	return C.es_exlr8_gemv_had(x, trellis, suh, svh, work_x, y, rows, k_dim, n_dim, bits_code, codebook_id, layout, stream)
}

pub fn exlr8_gemv_had_f16_scratch(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, w_f16_scratch voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_code i32, codebook_id i32, layout i32, stream Stream) int {
	return C.es_exlr8_gemv_had_f16_scratch(x, trellis, suh, svh, work_x, w_f16_scratch, y, rows, k_dim, n_dim, bits_code, codebook_id, layout, stream)
}

pub fn exlr8_gemv_had_mixed(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_code i32, unit_codebook_ids &u8, num_units i32, unit_axis i32, layout i32, stream Stream) int {
	return C.es_exlr8_gemv_had_mixed(x, trellis, suh, svh, work_x, y, rows, k_dim, n_dim, bits_code, unit_codebook_ids, num_units, unit_axis, layout, stream)
}

pub fn exlr8_native_unit_dequant_f16(unit_bytes voidptr, store i32, proj i32, hidden_dim i32, out_f16 voidptr, stream Stream) int {
	return C.es_exlr8_native_unit_dequant_f16(unit_bytes, store, proj, hidden_dim, out_f16, stream)
}

pub fn lmhead_bitplane_prune_f16(x_f16 voidptr, w_planes &u32, row_scales_f16 voidptr, out_logits &f32, out_topk_ids &i32, out_topk_vals &f32, out_survivor_count &i32, vocab_size i32, k_dim i32, top_k i32, softcap f32, stream Stream) int {
	return C.es_lmhead_bitplane_prune_f16(x_f16, w_planes, row_scales_f16, out_logits, out_topk_ids, out_topk_vals, out_survivor_count, vocab_size, k_dim, top_k, softcap, stream)
}

pub fn sealkv_cptc10_encode_f16(src_f16 voidptr, out_codes &u8, out_meta_f16 voidptr, num_vecs i32, head_dim i32, stream Stream) int {
	return C.es_sealkv_cptc10_encode_f16(src_f16, out_codes, out_meta_f16, num_vecs, head_dim, stream)
}

pub fn sealkv_cptc10_decode_attn_f16(q_f16 voidptr, sink_k_f16 voidptr, sink_v_f16 voidptr, sealed_k_codes &u8, sealed_k_meta_f16 voidptr, sealed_v_codes &u8, sealed_v_meta_f16 voidptr, ring_k_f16 voidptr, ring_v_f16 voidptr, out_f16 voidptr, seq_len i32, sink_len i32, sealed_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream Stream) int {
	return C.es_sealkv_cptc10_decode_attn_f16(q_f16, sink_k_f16, sink_v_f16, sealed_k_codes, sealed_k_meta_f16, sealed_v_codes, sealed_v_meta_f16, ring_k_f16, ring_v_f16, out_f16, seq_len, sink_len, sealed_tokens, num_q_heads, num_kv_heads, head_dim, sm_scale, stream)
}

pub fn green_ctx_create_trio(transfer_sms i32, aux_sms i32, coscheduled_sm_count i32, out_compute_stream &voidptr, out_transfer_stream &voidptr, out_aux_stream &voidptr, out_active &i32, out_compute_sms &i32, out_transfer_sms &i32, out_aux_sms &i32) int {
	return C.es_green_ctx_create_trio(transfer_sms, aux_sms, coscheduled_sm_count, voidptr(out_compute_stream), voidptr(out_transfer_stream), voidptr(out_aux_stream), out_active, out_compute_sms, out_transfer_sms, out_aux_sms)
}

pub fn green_ctx_destroy_trio(compute_stream voidptr, transfer_stream voidptr, aux_stream voidptr) int {
	return C.es_green_ctx_destroy_trio(compute_stream, transfer_stream, aux_stream)
}

pub fn graph_add_deps_flushed(graph voidptr, from_nodes &voidptr, to_nodes &voidptr, edge_types &i32, num_deps i32, out_flush_count &i32) int {
	return C.es_graph_add_deps_flushed(graph, voidptr(from_nodes), voidptr(to_nodes), edge_types, num_deps, out_flush_count)
}

pub fn gdn_state_lossless_encode_f32(d_states &f32, d_packets voidptr, d_packet_sizes &u32, num_matrices i32, packet_stride_bytes i32, stream Stream) int {
	return C.es_gdn_state_lossless_encode_f32(d_states, d_packets, d_packet_sizes, num_matrices, packet_stride_bytes, stream)
}

pub fn gdn_state_lossless_decode_f32(d_packets voidptr, d_states_out &f32, d_matrix_status &i32, num_matrices i32, packet_stride_bytes i32, verify_crc_sync i32, stream Stream) int {
	return C.es_gdn_state_lossless_decode_f32(d_packets, d_states_out, d_matrix_status, num_matrices, packet_stride_bytes, verify_crc_sync, stream)
}

pub fn kv_gqa_splitkv_verify_f16(q voidptr, k_prefix voidptr, v_prefix voidptr, k_verify voidptr, v_verify voidptr, d_tree_mask &u64, d_split_out &f32, d_split_lse &f32, out voidptr, out_lse &f32, bsz i32, verify_len i32, prefix_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, num_prefix_splits i32, sm_scale f32, stream Stream) int {
	return C.es_kv_gqa_splitkv_verify_f16(q, k_prefix, v_prefix, k_verify, v_verify, d_tree_mask, d_split_out, d_split_lse, out, out_lse, bsz, verify_len, prefix_len, num_q_heads, num_kv_heads, head_dim, num_prefix_splits, sm_scale, stream)
}

pub fn photon_lse_compress_f16(k_fine voidptr, v_fine voidptr, q_probe voidptr, k_coarse voidptr, v_coarse voidptr, log_m_eff_out &f32, num_chunks i32, chunk_size i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream Stream) int {
	return C.es_photon_lse_compress_f16(k_fine, v_fine, q_probe, k_coarse, v_coarse, log_m_eff_out, num_chunks, chunk_size, num_kv_heads, head_dim, sm_scale, stream)
}

pub fn photon_lse_hier_attn_f16(q voidptr, k_fine voidptr, v_fine voidptr, k_coarse voidptr, v_coarse voidptr, coarse_log_m_eff &f32, out voidptr, lse_out &f32, rows i32, fine_len i32, coarse_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream Stream) int {
	return C.es_photon_lse_hier_attn_f16(q, k_fine, v_fine, k_coarse, v_coarse, coarse_log_m_eff, out, lse_out, rows, fine_len, coarse_len, num_q_heads, num_kv_heads, head_dim, sm_scale, stream)
}

pub fn photon_inclusion_exclusion_sub_f16(q voidptr, o_total_io voidptr, lse_total_io &f32, k_coarse_sub voidptr, v_coarse_sub voidptr, log_m_eff_sub &f32, k_fine_add voidptr, v_fine_add voidptr, rows i32, num_promoted i32, num_fine_add i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream Stream) int {
	return C.es_photon_inclusion_exclusion_sub_f16(q, o_total_io, lse_total_io, k_coarse_sub, v_coarse_sub, log_m_eff_sub, k_fine_add, v_fine_add, rows, num_promoted, num_fine_add, num_q_heads, num_kv_heads, head_dim, sm_scale, stream)
}

pub fn qsa_subblock8_pool_f16(k_in_f16 voidptr, k_rope_out_f16 voidptr, k_sub_f16_out voidptr, k_sub_fp8_out voidptr, pos_dev &i32, pos_is_per_token i32, num_tokens i32, num_kv_heads i32, head_dim i32, rotary_dim i32, rope_base_theta f32, stream Stream) int {
	return C.es_qsa_subblock8_pool_f16(k_in_f16, k_rope_out_f16, k_sub_f16_out, k_sub_fp8_out, pos_dev, pos_is_per_token, num_tokens, num_kv_heads, head_dim, rotary_dim, rope_base_theta, stream)
}

pub fn qsa_subblock8_max_score_topk_f16(q_f16 voidptr, k_sub_in voidptr, d_num_pages &i32, page_scores_out &f32, topk_pages_out &i32, selected_k_out &i32, bsz i32, max_pages i32, num_q_heads i32, num_kv_heads i32, head_dim i32, k_is_fp8 i32, sm_scale f32, mass_thresh f32, min_k i32, max_k i32, sink_pages i32, recent_pages i32, stream Stream) int {
	return C.es_qsa_subblock8_max_score_topk_f16(q_f16, k_sub_in, d_num_pages, page_scores_out, topk_pages_out, selected_k_out, bsz, max_pages, num_q_heads, num_kv_heads, head_dim, k_is_fp8, sm_scale, mass_thresh, min_k, max_k, sink_pages, recent_pages, stream)
}

pub fn loopcd_extrapolate_guarded_f16(dst_f16 voidptr, h_cur_f16 voidptr, h_ref_f16 voidptr, think_mask_dev &u8, n_rows int, dim int, alpha f32, outlier_rms_mult f32, preserve_rms bool, stream Stream) int {
	flag := if preserve_rms { 1 } else { 0 }
	return C.es_loopcd_extrapolate_guarded_f16(dst_f16, h_cur_f16, h_ref_f16, think_mask_dev, n_rows, dim, alpha, outlier_rms_mult, flag, stream)
}

pub fn loopcd_extrapolate_guarded_f32(dst &f32, h_cur &f32, h_ref &f32, out_clamped &u8, n_rows i32, dim i32, omega f32, outlier_rms_mult f32, preserve_rms bool, stream Stream) int {
	flag := if preserve_rms { i32(1) } else { i32(0) }
	return C.es_loopcd_extrapolate_guarded_f32(dst, h_cur, h_ref, out_clamped, n_rows, dim, omega, outlier_rms_mult, flag, stream)
}

pub fn loopcd_delta_norm_f16(h_cur_f16 voidptr, h_ref_f16 voidptr, n_rows i32, dim i32, out_delta_f32 &f32, stream Stream) int {
	return C.es_loopcd_delta_norm_f16(h_cur_f16, h_ref_f16, n_rows, dim, out_delta_f32, stream)
}

pub fn loopcd_delta_norm_f32(h_cur_f32 &f32, h_ref_f32 &f32, n_rows i32, dim i32, out_delta_f32 &f32, stream Stream) int {
	return C.es_loopcd_delta_norm_f32(h_cur_f32, h_ref_f32, n_rows, dim, out_delta_f32, stream)
}
