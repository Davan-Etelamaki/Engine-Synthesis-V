module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels.h>

fn C.es_qsa_indexer_compress_4tok_f16(dst_blocks_f16 voidptr, src_keys_f16 voidptr, num_tokens int, n_heads int, head_dim int, compress_ratio int, stream voidptr) int
fn C.es_qsa_indexer_score_topk_f16(out_block_ids &i32, out_scores &f32, hot_page_recency &i32, q_idx_f16 voidptr, k_blocks_f16 voidptr, head_weights_f16 voidptr, num_blocks int, n_heads int, head_dim int, top_k int, page_blocks int, token_pos int, stream voidptr) int
fn C.es_kv_hot_cache_step_u32(hot_tags &u32, dirty_bm &u32, promote_bm &u32, promote_count &i32, promote_slots &i32, promote_blocks &u32, src_rows_u4 &u32, dst_host_rows_u4 &u32, out_slots &i32, out_promoted &i32, req_blocks &u32, n_reqs i32, num_sets i32, pin_blocks i32, dirty_bm_words i32, promote_bm_words i32, max_q i32, vec4_per_row u32, admit_mode u32, stream voidptr) int
fn C.es_kv_nvfp4_pack_row128(src_f32 &f32, dst_packed voidptr, dst_decoded_f32 &f32, n_rows i32, scaled_mode i32, stream voidptr) int
fn C.es_kv_spec_splitk_attn_128(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, out_v_skipped &i32, n_blocks i32, block_tokens i32, k_splits i32, sm_scale f32, enable_v_skip i32, stream voidptr) int
fn C.es_moe_lat8_dot_225bpw(blocks_ptr voidptr, lut32_ptr &u32, lut_size u32, x_f32 &f32, out_y_f32 &f32, out_rows i32, n_blocks i32, stream voidptr) int
fn C.es_kv_flash_decode_6tier_f32(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, seq_len i32, head_dim i32, num_tiers i32, sm_scale f32, stream voidptr) int
fn C.es_gdn_pingpong_b2_f32(src_m0 &f32, dst_m1 &f32, dst_m2 &f32, q0 &f32, k0 &f32, v0 &f32, q1 &f32, k1 &f32, v1 &f32, decay0 &f32, beta0 &f32, decay1 &f32, beta1 &f32, out_y0 &f32, out_y1 &f32, num_heads i32, dim i32, stream voidptr) int
fn C.es_common_dual_argmax_f32(logits0_f32 &f32, logits1_f32 &f32, vocab_size i32, out_pair_i32 &i32, stream voidptr) int
fn C.es_kv_wavefront_mask_f32(seed_key_f32 &f32, block_keys_f32 &f32, out_mask &u8, num_blocks i32, key_dim i32, coh_tau f32, stream voidptr) int

pub fn qsa_indexer_compress_4tok_f16(dst_blocks_f16 voidptr, src_keys_f16 voidptr, num_tokens int, n_heads int, head_dim int, compress_ratio int, stream Stream) int {
	return C.es_qsa_indexer_compress_4tok_f16(dst_blocks_f16, src_keys_f16, num_tokens, n_heads, head_dim, compress_ratio, stream)
}

pub fn qsa_indexer_score_topk_f16(out_block_ids &i32, out_scores &f32, hot_page_recency &i32, q_idx_f16 voidptr, k_blocks_f16 voidptr, head_weights_f16 voidptr, num_blocks int, n_heads int, head_dim int, top_k int, page_blocks int, token_pos int, stream Stream) int {
	return C.es_qsa_indexer_score_topk_f16(out_block_ids, out_scores, hot_page_recency, q_idx_f16, k_blocks_f16, head_weights_f16, num_blocks, n_heads, head_dim, top_k, page_blocks, token_pos, stream)
}

pub fn kv_hot_cache_step_u32(hot_tags &u32, dirty_bm &u32, promote_bm &u32, promote_count &i32, promote_slots &i32, promote_blocks &u32, src_rows_u4 &u32, dst_host_rows_u4 &u32, out_slots &i32, out_promoted &i32, req_blocks &u32, n_reqs i32, num_sets i32, pin_blocks i32, dirty_bm_words i32, promote_bm_words i32, max_q i32, vec4_per_row u32, admit_mode u32, stream Stream) int {
	return C.es_kv_hot_cache_step_u32(hot_tags, dirty_bm, promote_bm, promote_count, promote_slots, promote_blocks, src_rows_u4, dst_host_rows_u4, out_slots, out_promoted, req_blocks, n_reqs, num_sets, pin_blocks, dirty_bm_words, promote_bm_words, max_q, vec4_per_row, admit_mode, stream)
}

pub fn kv_nvfp4_pack_row128(src_f32 &f32, dst_packed voidptr, dst_decoded_f32 &f32, n_rows i32, scaled_mode i32, stream Stream) int {
	return C.es_kv_nvfp4_pack_row128(src_f32, dst_packed, dst_decoded_f32, n_rows, scaled_mode, stream)
}

pub fn kv_spec_splitk_attn_128(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, out_v_skipped &i32, n_blocks i32, block_tokens i32, k_splits i32, sm_scale f32, enable_v_skip i32, stream Stream) int {
	return C.es_kv_spec_splitk_attn_128(q_f32, k_f32, v_f32, out_f32, out_v_skipped, n_blocks, block_tokens, k_splits, sm_scale, enable_v_skip, stream)
}

pub fn moe_lat8_dot_225bpw(blocks_ptr voidptr, lut32_ptr &u32, lut_size u32, x_f32 &f32, out_y_f32 &f32, out_rows i32, n_blocks i32, stream Stream) int {
	return C.es_moe_lat8_dot_225bpw(blocks_ptr, lut32_ptr, lut_size, x_f32, out_y_f32, out_rows, n_blocks, stream)
}

pub fn kv_flash_decode_6tier_f32(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, seq_len i32, head_dim i32, num_tiers i32, sm_scale f32, stream Stream) int {
	return C.es_kv_flash_decode_6tier_f32(q_f32, k_f32, v_f32, out_f32, seq_len, head_dim, num_tiers, sm_scale, stream)
}

pub fn gdn_pingpong_b2_f32(src_m0 &f32, dst_m1 &f32, dst_m2 &f32, q0 &f32, k0 &f32, v0 &f32, q1 &f32, k1 &f32, v1 &f32, decay0 &f32, beta0 &f32, decay1 &f32, beta1 &f32, out_y0 &f32, out_y1 &f32, num_heads i32, dim i32, stream Stream) int {
	return C.es_gdn_pingpong_b2_f32(src_m0, dst_m1, dst_m2, q0, k0, v0, q1, k1, v1, decay0, beta0, decay1, beta1, out_y0, out_y1, num_heads, dim, stream)
}

pub fn common_dual_argmax_f32(logits0_f32 &f32, logits1_f32 &f32, vocab_size i32, out_pair_i32 &i32, stream Stream) int {
	return C.es_common_dual_argmax_f32(logits0_f32, logits1_f32, vocab_size, out_pair_i32, stream)
}

pub fn kv_wavefront_mask_f32(seed_key_f32 &f32, block_keys_f32 &f32, out_mask &u8, num_blocks i32, key_dim i32, coh_tau f32, stream Stream) int {
	return C.es_kv_wavefront_mask_f32(seed_key_f32, block_keys_f32, out_mask, num_blocks, key_dim, coh_tau, stream)
}
