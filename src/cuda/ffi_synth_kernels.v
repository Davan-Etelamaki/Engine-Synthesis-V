module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/es_kv_synth.h>
#include <es_kernels/es_gdn_ops_synth.h>
#include <es_kernels/es_gemv_moe_synth.h>
#include <es_kernels/es_gemv_moe_gap.h>
#include <es_kernels/es_gdn_tp_gap.h>

// ---- 1. KV Compaction, SWAR Trellis, Variance-Balanced KV, & Nibble-Paired V^T ----
fn C.es_kv_compact_prerope_scratch_bytes(num_heads i32, seq_len i32, head_dim i32) u64
fn C.es_kv_compact_prerope_f32(k_in &f32, v_in &f32, pos_in &i32, k_out &f32, v_out &f32, attn_bias_out &f32, out_pos &i32, scratch voidptr, scratch_bytes u64, num_heads i32, seq_len i32, target_len i32, head_dim i32, rope_theta f32, bias_alpha f32, bias_max f32, sharpen_gamma f32, stream voidptr) int
fn C.es_kv_shift_rope_f32(k_inout &f32, num_heads i32, seq_len i32, head_dim i32, delta_pos i32, rope_theta f32, stream voidptr) int
fn C.es_kv_trellis_encode_i8(x_in &f32, codes_out &i8, scales_out &f32, num_rows i32, dim i32, stream voidptr) int
fn C.es_kv_trellis_decode_f32(codes_in &i8, scales_in &f32, x_out &f32, num_rows i32, dim i32, stream voidptr) int
fn C.es_kv_varbal_quant_scratch_bytes(num_heads i32, seq_len i32, head_dim i32) u64
fn C.es_kv_varbal_quant_k4v2(k_in &f32, v_in &f32, k4_out &u8, k_scale_out &f32, k_zp_out &f32, v2_out &u8, v_scale_out &f32, v_zp_out &f32, col_scale_out &f32, scratch voidptr, scratch_bytes u64, num_heads i32, seq_len i32, head_dim i32, stream voidptr) int
fn C.es_kv_varbal_decode_indirect_f32(q_in &f32, k4_pool &u8, k_scale_pool &f32, k_zp_pool &f32, v2_pool &u8, v_scale_pool &f32, v_zp_pool &f32, col_scale_pool &f32, req_row_ptr &i32, seq_len_ptr &i32, out &f32, num_queries i32, num_reqs i32, num_heads i32, max_seq_len i32, head_dim i32, sm_scale f32, stream voidptr) int
fn C.es_kv_write_vt_nibble_paired(v_in &f32, v_scale &f32, v_zp &f32, vt_out &u8, num_heads i32, head_dim i32, max_seq_len i32, start_pos i32, num_tokens i32, stream voidptr) int

// ---- 2. GDN SMEM-Fused WY/Decode, Subspace Projection, Z-Shave, Steer, & Hist Top-K ----
fn C.es_gdn_prepare_wy_wu_smem_f32(k &f32, v &f32, beta &f32, g_cumsum &f32, w_out &f32, u_out &f32, bsz i32, num_heads i32, seqlen i32, k_dim i32, v_dim i32, chunk_size i32, stream voidptr) int
fn C.es_gdn_decode_transposed_f32(q &f32, k &f32, v &f32, g &f32, beta &f32, state &f32, out &f32, bsz i32, num_k_heads i32, num_v_heads i32, k_dim i32, v_dim i32, stream voidptr) int
fn C.es_conv_rmsnorm_piggyback_f32(x &f32, conv_w &f32, conv_b &f32, conv_state &f32, norm_w &f32, out &f32, prefetch_ptr voidptr, prefetch_bytes u64, bsz i32, channels i32, apply_silu i32, eps f32, stream voidptr) int
fn C.es_subspace_project_f32(x &f32, q &f32, ref &f32, out &f32, rows i32, dim i32, rank i32, beta f32, tangential i32, cap_ratio f32, stream voidptr) int
fn C.es_swiglu_zshave_f32(gate &f32, up &f32, row_scale &f32, out &f32, rows i32, cols i32, default_scale f32, shave_c f32, stream voidptr) int
fn C.es_residual_steer_add_f32(residual &f32, steer_vec &f32, row_gate &f32, out &f32, rows i32, dim i32, layer_idx i32, band_start i32, band_end i32, alpha f32, stream voidptr) int
fn C.es_hist_topk_scratch_bytes(rows i32, n i32, k i32) u64
fn C.es_hist_topk_f32(scores &f32, out_vals &f32, out_idx &i32, scratch voidptr, scratch_bytes u64, rows i32, n i32, k i32, stream voidptr) int

// ---- 3. Sub-Warp Short-K / SoA Q4/Q3 / Ternary GEMV, MoE Bucket/LRU, & MXFP4 ----
fn C.es_gemv_shortk_subwarp_f32(w_bf16 voidptr, x_bf16 voidptr, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream voidptr) int
fn C.es_gemv_q4_soa_dp4a_f32(w_qs &u8, w_d_f16 voidptr, x_q8 &i8, x_d_f32 &f32, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream voidptr) int
fn C.es_gemv_q3_soa_dp4a_f32(w_q3 &u32, w_d_f16 voidptr, x_q8 &i8, x_d_f32 &f32, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream voidptr) int
fn C.es_gemv_ternary_bf16_f32(w_packed_2b &u8, row_scales &f32, x_bf16 voidptr, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream voidptr) int
fn C.es_moe_bucket_sort_experts(d_expert_ids &i32, d_out_sorted_experts &i32, d_out_sorted_counts &i32, d_out_expert_offsets &i32, d_out_bucket_max &i32, d_out_num_active &i32, num_tokens i32, top_k i32, num_experts i32, stream voidptr) int
fn C.es_moe_lru_heat_step(d_expert_counts &i32, d_heat_ema &f32, d_resident_mask &u8, d_last_swap_step &i32, d_out_evict_id &i32, d_out_promote_id &i32, d_out_swap_gain &f32, num_experts i32, current_step i32, decay f32, min_gain f32, min_steps i32, apply_swap i32, stream voidptr) int
fn C.es_mxfp4_e2m1_e8m0_decode_f32(packed_e2m1 &u8, scales_e8m0 &u8, out_f32 &f32, num_blocks i32, stream voidptr) int

// ---- 4. NVFP4 Decode16, MXFP8 BF16, IEEE div_cap, MMQ SMEM9, Lattice16, Entropy MoE ----
fn C.es_nvfp4_decode16_f16(packed_e2m1 &u8, scales_f16 voidptr, out_f16 voidptr, num_elems i32, stream voidptr) int
fn C.es_mxfp8_decode_bf16(data_e4m3 &u8, scales_e8m0 &u8, out_bf16 voidptr, num_blocks i32, stream voidptr) int
fn C.es_div_cap_25_f32(in_f32 &f32, out_f32 &f32, n i32, stream voidptr) int
fn C.es_mmq_q4_soa_smem9_f32(w_qs &u8, w_d_f16 voidptr, x_q8 &i8, x_d_f32 &f32, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream voidptr) int
fn C.es_lattice16_unrank_i8(ranks &u64, cdf_512 &u32, out_i8 &i8, num_blocks i32, stream voidptr) int
fn C.es_moe_entropy_temp_route_f32(logits_f32 &f32, out_temp_f32 &f32, out_eff_k_f32 &f32, out_probs_f32 &f32, num_tokens i32, num_experts i32, k_target f32, stream voidptr) int
fn C.es_moe_warp_top8_f32(scores_f32 &f32, out_ids_i32 &i32, out_weights_f32 &f32, num_tokens i32, num_experts i32, renorm i32, stream voidptr) int
fn C.es_quant_e2m1_branchless_u8(in_f32 &f32, out_packed_u8 &u8, n i32, stream voidptr) int

// ---- 5. GDN Neumann Inv64, Sparse Snapshot, Lamport TP All-Reduce, E4M3x4, KV XOR Hash ----
fn C.es_gdn_neumann_inv64_f32(a_in &f32, t_out &f32, num_mats i32, valid_len i32, stream voidptr) int
fn C.es_gdn_sparse_state_snap_f32(s_chunk_init &f32, k &f32, v_new &f32, g_cum &f32, out_rows &i32, snap_out &f32, bsz i32, num_heads i32, seqlen i32, k_dim i32, v_dim i32, chunk_size i32, max_snaps i32, stream voidptr) int
fn C.es_tp_lamport_init_buf_bf16(peer_buf &u16, world_size i32, num_elems i32, stream voidptr) int
fn C.es_tp_lamport_allreduce_bf16(in_bf16 &u16, out_bf16 &u16, peer_bufs &&u16, fault_flag &i32, fault_triggered &i32, my_rank i32, world_size i32, num_elems i32, step i32, stream voidptr) int
fn C.es_e4m3x4_to_f32(e4m3_in &u8, f32_out &f32, num_elems i64, extra_scale f32, stream voidptr) int
fn C.es_kv_page_xor_xxhash64(page_data &u8, out_hashes &u64, scratch_partials &u64, num_pages i32, page_bytes u64, layer_id u32, head_id u32, base_page_idx u32, kv_tag u32, dtype_tag u32, blocks_per_page i32, stream voidptr) int

// ============================================================================
// Public V FFI Wrappers (Domain 1: KV Synthesis)
// ============================================================================

pub fn kv_compact_prerope_scratch_bytes(num_heads i32, seq_len i32, head_dim i32) u64 {
	$if cuda ? {
		return u64(C.es_kv_compact_prerope_scratch_bytes(num_heads, seq_len, head_dim))
	} $else {
		return 0
	}
}

pub fn kv_compact_prerope_f32(k_in &f32, v_in &f32, pos_in &i32, k_out &f32, v_out &f32, attn_bias_out &f32, out_pos &i32, scratch voidptr, scratch_bytes u64, num_heads i32, seq_len i32, target_len i32, head_dim i32, rope_theta f32, bias_alpha f32, bias_max f32, sharpen_gamma f32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_compact_prerope_f32(k_in, v_in, pos_in, k_out, v_out, attn_bias_out,
			out_pos, scratch, scratch_bytes, num_heads, seq_len, target_len, head_dim, rope_theta,
			bias_alpha, bias_max, sharpen_gamma, stream)
	} $else {
		return -1
	}
}

pub fn kv_shift_rope_f32(k_inout &f32, num_heads i32, seq_len i32, head_dim i32, delta_pos i32, rope_theta f32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_shift_rope_f32(k_inout, num_heads, seq_len, head_dim, delta_pos, rope_theta,
			stream)
	} $else {
		return -1
	}
}

pub fn kv_trellis_encode_i8(x_in &f32, codes_out &i8, scales_out &f32, num_rows i32, dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_trellis_encode_i8(x_in, codes_out, scales_out, num_rows, dim, stream)
	} $else {
		return -1
	}
}

pub fn kv_trellis_decode_f32(codes_in &i8, scales_in &f32, x_out &f32, num_rows i32, dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_trellis_decode_f32(codes_in, scales_in, x_out, num_rows, dim, stream)
	} $else {
		return -1
	}
}

pub fn kv_varbal_quant_scratch_bytes(num_heads i32, seq_len i32, head_dim i32) u64 {
	$if cuda ? {
		return u64(C.es_kv_varbal_quant_scratch_bytes(num_heads, seq_len, head_dim))
	} $else {
		return 0
	}
}

pub fn kv_varbal_quant_k4v2(k_in &f32, v_in &f32, k4_out &u8, k_scale_out &f32, k_zp_out &f32, v2_out &u8, v_scale_out &f32, v_zp_out &f32, col_scale_out &f32, scratch voidptr, scratch_bytes u64, num_heads i32, seq_len i32, head_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_varbal_quant_k4v2(k_in, v_in, k4_out, k_scale_out, k_zp_out, v2_out,
			v_scale_out, v_zp_out, col_scale_out, scratch, scratch_bytes, num_heads, seq_len,
			head_dim, stream)
	} $else {
		return -1
	}
}

pub fn kv_varbal_decode_indirect_f32(q_in &f32, k4_pool &u8, k_scale_pool &f32, k_zp_pool &f32, v2_pool &u8, v_scale_pool &f32, v_zp_pool &f32, col_scale_pool &f32, req_row_ptr &i32, seq_len_ptr &i32, out &f32, num_queries i32, num_reqs i32, num_heads i32, max_seq_len i32, head_dim i32, sm_scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_varbal_decode_indirect_f32(q_in, k4_pool, k_scale_pool, k_zp_pool,
			v2_pool, v_scale_pool, v_zp_pool, col_scale_pool, req_row_ptr, seq_len_ptr, out,
			num_queries, num_reqs, num_heads, max_seq_len, head_dim, sm_scale, stream)
	} $else {
		return -1
	}
}

pub fn kv_write_vt_nibble_paired(v_in &f32, v_scale &f32, v_zp &f32, vt_out &u8, num_heads i32, head_dim i32, max_seq_len i32, start_pos i32, num_tokens i32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_write_vt_nibble_paired(v_in, v_scale, v_zp, vt_out, num_heads, head_dim,
			max_seq_len, start_pos, num_tokens, stream)
	} $else {
		return -1
	}
}

// ============================================================================
// Public V FFI Wrappers (Domain 2: GDN SMEM & Ops Synthesis)
// ============================================================================

pub fn gdn_prepare_wy_wu_smem_f32(k &f32, v &f32, beta &f32, g_cumsum &f32, w_out &f32, u_out &f32, bsz i32, num_heads i32, seqlen i32, k_dim i32, v_dim i32, chunk_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_gdn_prepare_wy_wu_smem_f32(k, v, beta, g_cumsum, w_out, u_out, bsz, num_heads,
			seqlen, k_dim, v_dim, chunk_size, stream)
	} $else {
		return -1
	}
}

pub fn gdn_decode_transposed_f32(q &f32, k &f32, v &f32, g &f32, beta &f32, state &f32, out &f32, bsz i32, num_k_heads i32, num_v_heads i32, k_dim i32, v_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_gdn_decode_transposed_f32(q, k, v, g, beta, state, out, bsz, num_k_heads,
			num_v_heads, k_dim, v_dim, stream)
	} $else {
		return -1
	}
}

pub fn conv_rmsnorm_piggyback_f32(x &f32, conv_w &f32, conv_b &f32, conv_state &f32, norm_w &f32, out &f32, prefetch_ptr voidptr, prefetch_bytes u64, bsz i32, channels i32, apply_silu i32, eps f32, stream Stream) int {
	$if cuda ? {
		return C.es_conv_rmsnorm_piggyback_f32(x, conv_w, conv_b, conv_state, norm_w, out,
			prefetch_ptr, prefetch_bytes, bsz, channels, apply_silu, eps, stream)
	} $else {
		return -1
	}
}

pub fn subspace_project_f32(x &f32, q &f32, ref &f32, out &f32, rows i32, dim i32, rank i32, beta f32, tangential i32, cap_ratio f32, stream Stream) int {
	$if cuda ? {
		return C.es_subspace_project_f32(x, q, ref, out, rows, dim, rank, beta, tangential,
			cap_ratio, stream)
	} $else {
		return -1
	}
}

pub fn swiglu_zshave_f32(gate &f32, up &f32, row_scale &f32, out &f32, rows i32, cols i32, default_scale f32, shave_c f32, stream Stream) int {
	$if cuda ? {
		return C.es_swiglu_zshave_f32(gate, up, row_scale, out, rows, cols, default_scale,
			shave_c, stream)
	} $else {
		return -1
	}
}

pub fn residual_steer_add_f32(residual &f32, steer_vec &f32, row_gate &f32, out &f32, rows i32, dim i32, layer_idx i32, band_start i32, band_end i32, alpha f32, stream Stream) int {
	$if cuda ? {
		return C.es_residual_steer_add_f32(residual, steer_vec, row_gate, out, rows, dim,
			layer_idx, band_start, band_end, alpha, stream)
	} $else {
		return -1
	}
}

pub fn hist_topk_scratch_bytes(rows i32, n i32, k i32) u64 {
	$if cuda ? {
		return u64(C.es_hist_topk_scratch_bytes(rows, n, k))
	} $else {
		return 0
	}
}

pub fn hist_topk_f32(scores &f32, out_vals &f32, out_idx &i32, scratch voidptr, scratch_bytes u64, rows i32, n i32, k i32, stream Stream) int {
	$if cuda ? {
		return C.es_hist_topk_f32(scores, out_vals, out_idx, scratch, scratch_bytes, rows, n,
			k, stream)
	} $else {
		return -1
	}
}

// ============================================================================
// Public V FFI Wrappers (Domain 3: GEMV & MoE Synthesis)
// ============================================================================

pub fn gemv_shortk_subwarp_f32(w_bf16 voidptr, x_bf16 voidptr, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream Stream) int {
	$if cuda ? {
		return C.es_gemv_shortk_subwarp_f32(w_bf16, x_bf16, out_f32, bsz, n_out, n_in, stream)
	} $else {
		return -1
	}
}

pub fn gemv_q4_soa_dp4a_f32(w_qs &u8, w_d_f16 voidptr, x_q8 &i8, x_d_f32 &f32, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream Stream) int {
	$if cuda ? {
		return C.es_gemv_q4_soa_dp4a_f32(w_qs, w_d_f16, x_q8, x_d_f32, out_f32, bsz, n_out,
			n_in, stream)
	} $else {
		return -1
	}
}

pub fn gemv_q3_soa_dp4a_f32(w_q3 &u32, w_d_f16 voidptr, x_q8 &i8, x_d_f32 &f32, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream Stream) int {
	$if cuda ? {
		return C.es_gemv_q3_soa_dp4a_f32(w_q3, w_d_f16, x_q8, x_d_f32, out_f32, bsz, n_out,
			n_in, stream)
	} $else {
		return -1
	}
}

pub fn gemv_ternary_bf16_f32(w_packed_2b &u8, row_scales &f32, x_bf16 voidptr, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream Stream) int {
	$if cuda ? {
		return C.es_gemv_ternary_bf16_f32(w_packed_2b, row_scales, x_bf16, out_f32, bsz, n_out,
			n_in, stream)
	} $else {
		return -1
	}
}

pub fn moe_bucket_sort_experts(d_expert_ids &i32, d_out_sorted_experts &i32, d_out_sorted_counts &i32, d_out_expert_offsets &i32, d_out_bucket_max &i32, d_out_num_active &i32, num_tokens i32, top_k i32, num_experts i32, stream Stream) int {
	$if cuda ? {
		return C.es_moe_bucket_sort_experts(d_expert_ids, d_out_sorted_experts, d_out_sorted_counts,
			d_out_expert_offsets, d_out_bucket_max, d_out_num_active, num_tokens, top_k, num_experts,
			stream)
	} $else {
		return -1
	}
}

pub fn moe_lru_heat_step(d_expert_counts &i32, d_heat_ema &f32, d_resident_mask &u8, d_last_swap_step &i32, d_out_evict_id &i32, d_out_promote_id &i32, d_out_swap_gain &f32, num_experts i32, current_step i32, decay f32, min_gain f32, min_steps i32, apply_swap i32, stream Stream) int {
	$if cuda ? {
		return C.es_moe_lru_heat_step(d_expert_counts, d_heat_ema, d_resident_mask, d_last_swap_step,
			d_out_evict_id, d_out_promote_id, d_out_swap_gain, num_experts, current_step, decay,
			min_gain, min_steps, apply_swap, stream)
	} $else {
		return -1
	}
}

pub fn mxfp4_e2m1_e8m0_decode_f32(packed_e2m1 &u8, scales_e8m0 &u8, out_f32 &f32, num_blocks i32, stream Stream) int {
	$if cuda ? {
		return C.es_mxfp4_e2m1_e8m0_decode_f32(packed_e2m1, scales_e8m0, out_f32, num_blocks,
			stream)
	} $else {
		return -1
	}
}

// ============================================================================
// Public V FFI Wrappers (Domain 4: GEMV/MoE Gap)
// ============================================================================

pub fn nvfp4_decode16_f16(packed_e2m1 &u8, scales_f16 voidptr, out_f16 voidptr, num_elems i32, stream Stream) int {
	$if cuda ? {
		return C.es_nvfp4_decode16_f16(packed_e2m1, scales_f16, out_f16, num_elems, stream)
	} $else {
		return -1
	}
}

pub fn mxfp8_decode_bf16(data_e4m3 &u8, scales_e8m0 &u8, out_bf16 voidptr, num_blocks i32, stream Stream) int {
	$if cuda ? {
		return C.es_mxfp8_decode_bf16(data_e4m3, scales_e8m0, out_bf16, num_blocks, stream)
	} $else {
		return -1
	}
}

pub fn div_cap_25_f32(in_f32 &f32, out_f32 &f32, n i32, stream Stream) int {
	$if cuda ? {
		return C.es_div_cap_25_f32(in_f32, out_f32, n, stream)
	} $else {
		return -1
	}
}

pub fn mmq_q4_soa_smem9_f32(w_qs &u8, w_d_f16 voidptr, x_q8 &i8, x_d_f32 &f32, out_f32 &f32, bsz i32, n_out i32, n_in i32, stream Stream) int {
	$if cuda ? {
		return C.es_mmq_q4_soa_smem9_f32(w_qs, w_d_f16, x_q8, x_d_f32, out_f32, bsz, n_out,
			n_in, stream)
	} $else {
		return -1
	}
}

pub fn lattice16_unrank_i8(ranks &u64, cdf_512 &u32, out_i8 &i8, num_blocks i32, stream Stream) int {
	$if cuda ? {
		return C.es_lattice16_unrank_i8(ranks, cdf_512, out_i8, num_blocks, stream)
	} $else {
		return -1
	}
}

pub fn moe_entropy_temp_route_f32(logits_f32 &f32, out_temp_f32 &f32, out_eff_k_f32 &f32, out_probs_f32 &f32, num_tokens i32, num_experts i32, k_target f32, stream Stream) int {
	$if cuda ? {
		return C.es_moe_entropy_temp_route_f32(logits_f32, out_temp_f32, out_eff_k_f32, out_probs_f32,
			num_tokens, num_experts, k_target, stream)
	} $else {
		return -1
	}
}

pub fn moe_warp_top8_f32(scores_f32 &f32, out_ids_i32 &i32, out_weights_f32 &f32, num_tokens i32, num_experts i32, renorm i32, stream Stream) int {
	$if cuda ? {
		return C.es_moe_warp_top8_f32(scores_f32, out_ids_i32, out_weights_f32, num_tokens,
			num_experts, renorm, stream)
	} $else {
		return -1
	}
}

pub fn quant_e2m1_branchless_u8(in_f32 &f32, out_packed_u8 &u8, n i32, stream Stream) int {
	$if cuda ? {
		return C.es_quant_e2m1_branchless_u8(in_f32, out_packed_u8, n, stream)
	} $else {
		return -1
	}
}

// ============================================================================
// Public V FFI Wrappers (Domain 5: GDN Neumann/Sparse, Lamport TP, E4M3, Hash)
// ============================================================================

pub fn gdn_neumann_inv64_f32(a_in &f32, t_out &f32, num_mats i32, valid_len i32, stream Stream) int {
	$if cuda ? {
		return C.es_gdn_neumann_inv64_f32(a_in, t_out, num_mats, valid_len, stream)
	} $else {
		return -1
	}
}

pub fn gdn_sparse_state_snap_f32(s_chunk_init &f32, k &f32, v_new &f32, g_cum &f32, out_rows &i32, snap_out &f32, bsz i32, num_heads i32, seqlen i32, k_dim i32, v_dim i32, chunk_size i32, max_snaps i32, stream Stream) int {
	$if cuda ? {
		return C.es_gdn_sparse_state_snap_f32(s_chunk_init, k, v_new, g_cum, out_rows, snap_out,
			bsz, num_heads, seqlen, k_dim, v_dim, chunk_size, max_snaps, stream)
	} $else {
		return -1
	}
}

pub fn tp_lamport_init_buf_bf16(peer_buf &u16, world_size i32, num_elems i32, stream Stream) int {
	$if cuda ? {
		return C.es_tp_lamport_init_buf_bf16(peer_buf, world_size, num_elems, stream)
	} $else {
		return -1
	}
}

pub fn tp_lamport_allreduce_bf16(in_bf16 &u16, out_bf16 &u16, peer_bufs &&u16, fault_flag &i32, fault_triggered &i32, my_rank i32, world_size i32, num_elems i32, step i32, stream Stream) int {
	$if cuda ? {
		return C.es_tp_lamport_allreduce_bf16(in_bf16, out_bf16, peer_bufs, fault_flag, fault_triggered,
			my_rank, world_size, num_elems, step, stream)
	} $else {
		return -1
	}
}

pub fn e4m3x4_to_f32(e4m3_in &u8, f32_out &f32, num_elems i64, extra_scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_e4m3x4_to_f32(e4m3_in, f32_out, num_elems, extra_scale, stream)
	} $else {
		return -1
	}
}

pub fn kv_page_xor_xxhash64(page_data &u8, out_hashes &u64, scratch_partials &u64, num_pages i32, page_bytes u64, layer_id u32, head_id u32, base_page_idx u32, kv_tag u32, dtype_tag u32, blocks_per_page i32, stream Stream) int {
	$if cuda ? {
		return C.es_kv_page_xor_xxhash64(page_data, out_hashes, scratch_partials, num_pages,
			page_bytes, layer_id, head_id, base_page_idx, kv_tag, dtype_tag, blocks_per_page,
			stream)
	} $else {
		return -1
	}
}
