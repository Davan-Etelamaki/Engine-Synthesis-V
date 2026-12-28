module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels.h>

// Closed-form bounded-mixture logit bias C ABI declaration (matches es_kernels/draft.h).
fn C.es_draft_bounded_mixture_bias_f32(d_logits &f32, d_token_bitmask &u32, d_stop_tokens &i32, num_stop_tokens i32, vocab i32, cand_id i32, alpha f32, d_out_skipped &i32, d_out_stats &f32, stream voidptr) int

// draft_bounded_mixture_bias_f32 applies closed-form bounded-mixture bias to
// post-temperature FP32 logits in place at cand_id, skipping masked, stop, or
// non-finite candidates fail-closed. d_out_stats (optional, length 5) receives
// [entropy_h, top1_logit, top2_logit, p_stop, delta_z].
pub fn draft_bounded_mixture_bias_f32(d_logits &f32, d_token_bitmask &u32, d_stop_tokens &i32, num_stop_tokens int, vocab int, cand_id int, alpha f32, d_out_skipped &i32, d_out_stats &f32, stream Stream) int {
	return C.es_draft_bounded_mixture_bias_f32(d_logits, d_token_bitmask, d_stop_tokens,
		i32(num_stop_tokens), i32(vocab), i32(cand_id), alpha, d_out_skipped, d_out_stats,
		stream)
}
