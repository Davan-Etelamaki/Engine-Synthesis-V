module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

// Epilogue-fused next-layer NVFP4 quantization, Givens-rotation lop3 INT4
// dequantization, hardware swizzle-atom NHD layout routing, 2D raised-cosine
// bump bridge, and GPU Algorithm R reservoir sketch + top-K fire accumulator.
fn C.es_epilogue_nextlayer_nvfp4_quant_f16(acc_f32 &f32, wcscales &f32, bias &f32, smooth_next &f32, out_f16 voidptr, out_q_e2m1 &u8, out_scales_e4m3 &u8, tile_counters &u32, rows i32, cols i32, had_block_size i32, global_scale f32, stream voidptr) int
fn C.es_givens_rot_lop3_int4_dequant_f16(in_int4_packed &u32, in_f16 voidptr, scales &f32, pair_indices &i32, pair_angles &f32, dxxt_corr &f32, active_mask &i32, out_f16 voidptr, rows i32, cols i32, group_size i32, k_rot i32, reverse i32, is_routed_expert i32, stream voidptr) int
fn C.es_swizzle_atom_nhd_layout_f16(src_f16 voidptr, dst_f16 voidptr, out_atom_bytes &i32, batch_size i32, seq_len i32, num_heads i32, head_dim i32, src_stride_b i64, src_stride_n i64, src_stride_h i64, dst_stride_b i64, dst_stride_n i64, dst_stride_h i64, emit_swizzled i32, stream voidptr) int
fn C.es_raised_cosine_2d_bump_bridge_f32(write_coords &f32, read_coords &f32, retention_logits &f32, backbone_hidden &f32, bridge_readout &f32, out_write_cells &i32, out_write_phi &f32, out_read_cells &i32, out_read_phi &f32, out_alpha &f32, out_hidden &f32, out_cache_positions &i32, num_tokens i32, hidden_dim i32, bump_kind i32, bridge_gate_logit f32, num_soft_tokens i32, num_prompt_tokens i32, stream voidptr) int
fn C.es_gpu_algo_r_reservoir_sketch_f16(acts_f16 voidptr, abs_sum_f64 &f64, fire_counts_f64 &f64, sketch_f16 voidptr, n_tok i32, num_neurons i32, reservoir_cap i32, top_k i32, domain_id i32, num_domains i32, m_seen_before i64, rng_seed u64, store_abs i32, stream voidptr) int

// ============================================================================
// Public V Wrappers
// ============================================================================

pub fn epilogue_nextlayer_nvfp4_quant_f16(acc_f32 &f32, wcscales &f32, bias &f32, smooth_next &f32, out_f16 voidptr, out_q_e2m1 &u8, out_scales_e4m3 &u8, tile_counters &u32, rows i32, cols i32, had_block_size i32, global_scale f32, stream Stream) int {
	return C.es_epilogue_nextlayer_nvfp4_quant_f16(acc_f32, wcscales, bias, smooth_next, out_f16, out_q_e2m1, out_scales_e4m3, tile_counters, rows, cols, had_block_size, global_scale, stream)
}

pub fn givens_rot_lop3_int4_dequant_f16(in_int4_packed &u32, in_f16 voidptr, scales &f32, pair_indices &i32, pair_angles &f32, dxxt_corr &f32, active_mask &i32, out_f16 voidptr, rows i32, cols i32, group_size i32, k_rot i32, reverse i32, is_routed_expert i32, stream Stream) int {
	return C.es_givens_rot_lop3_int4_dequant_f16(in_int4_packed, in_f16, scales, pair_indices, pair_angles, dxxt_corr, active_mask, out_f16, rows, cols, group_size, k_rot, reverse, is_routed_expert, stream)
}

pub fn swizzle_atom_nhd_layout_f16(src_f16 voidptr, dst_f16 voidptr, out_atom_bytes &i32, batch_size i32, seq_len i32, num_heads i32, head_dim i32, src_stride_b i64, src_stride_n i64, src_stride_h i64, dst_stride_b i64, dst_stride_n i64, dst_stride_h i64, emit_swizzled i32, stream Stream) int {
	return C.es_swizzle_atom_nhd_layout_f16(src_f16, dst_f16, out_atom_bytes, batch_size, seq_len, num_heads, head_dim, src_stride_b, src_stride_n, src_stride_h, dst_stride_b, dst_stride_n, dst_stride_h, emit_swizzled, stream)
}

pub fn raised_cosine_2d_bump_bridge_f32(write_coords &f32, read_coords &f32, retention_logits &f32, backbone_hidden &f32, bridge_readout &f32, out_write_cells &i32, out_write_phi &f32, out_read_cells &i32, out_read_phi &f32, out_alpha &f32, out_hidden &f32, out_cache_positions &i32, num_tokens i32, hidden_dim i32, bump_kind i32, bridge_gate_logit f32, num_soft_tokens i32, num_prompt_tokens i32, stream Stream) int {
	return C.es_raised_cosine_2d_bump_bridge_f32(write_coords, read_coords, retention_logits, backbone_hidden, bridge_readout, out_write_cells, out_write_phi, out_read_cells, out_read_phi, out_alpha, out_hidden, out_cache_positions, num_tokens, hidden_dim, bump_kind, bridge_gate_logit, num_soft_tokens, num_prompt_tokens, stream)
}

pub fn gpu_algo_r_reservoir_sketch_f16(acts_f16 voidptr, abs_sum_f64 &f64, fire_counts_f64 &f64, sketch_f16 voidptr, n_tok i32, num_neurons i32, reservoir_cap i32, top_k i32, domain_id i32, num_domains i32, m_seen_before i64, rng_seed u64, store_abs i32, stream Stream) int {
	return C.es_gpu_algo_r_reservoir_sketch_f16(acts_f16, abs_sum_f64, fire_counts_f64, sketch_f16, n_tok, num_neurons, reservoir_cap, top_k, domain_id, num_domains, m_seen_before, rng_seed, store_abs, stream)
}
