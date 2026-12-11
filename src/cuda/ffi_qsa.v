module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

fn C.es_qsa_indexer_compress_4tok_f16(dst_blocks_f16 voidptr, src_keys_f16 voidptr, num_tokens int, n_heads int, head_dim int, compress_ratio int, stream voidptr) int
fn C.es_qsa_indexer_score_topk_f16(out_block_ids &i32, out_scores &f32, hot_page_recency &i32, q_idx_f16 voidptr, k_blocks_f16 voidptr, head_weights_f16 voidptr, num_blocks int, n_heads int, head_dim int, top_k int, page_blocks int, token_pos int, stream voidptr) int

pub fn qsa_indexer_compress_4tok_f16(dst_blocks_f16 voidptr, src_keys_f16 voidptr, num_tokens int, n_heads int, head_dim int, compress_ratio int, stream Stream) int {
	return C.es_qsa_indexer_compress_4tok_f16(dst_blocks_f16, src_keys_f16, num_tokens, n_heads, head_dim, compress_ratio, stream)
}

pub fn qsa_indexer_score_topk_f16(out_block_ids &i32, out_scores &f32, hot_page_recency &i32, q_idx_f16 voidptr, k_blocks_f16 voidptr, head_weights_f16 voidptr, num_blocks int, n_heads int, head_dim int, top_k int, page_blocks int, token_pos int, stream Stream) int {
	return C.es_qsa_indexer_score_topk_f16(out_block_ids, out_scores, hot_page_recency, q_idx_f16, k_blocks_f16, head_weights_f16, num_blocks, n_heads, head_dim, top_k, page_blocks, token_pos, stream)
}
