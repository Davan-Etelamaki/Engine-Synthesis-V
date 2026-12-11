module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

$if !cuda ? {
	#flag @VMODROOT/kernels/cuda/es_turbo_stub.c
}

fn C.es_lm_head_screen_topk_batch_f16(out_ids &i32, out_logits &f32, x_f16 voidptr, w_f16 voidptr, rows int, vocab int, hidden int, top_k int, stream voidptr) int
fn C.es_spec_leviathan_verify_f16(out_accepted_count &i32, out_bonus_token &i32, target_logits_f16 voidptr, draft_tokens &i32, draft_probs &f32, draft_len int, vocab int, temperature f32, top_p f32, top_k int, seed u64, stream voidptr) int
fn C.es_spec_leviathan_accept_f32(out_accepted_count &i32, logits_f32 &f32, draft_tokens &i32, draft_len int, vocab int, temperature f32, seed u64, stream voidptr) int
fn C.es_loopcd_extrapolate_f16(dst_f16 voidptr, h_cur_f16 voidptr, h_ref_f16 voidptr, n_rows int, dim int, omega f32, preserve_rms int, stream voidptr) int
fn C.es_lora_apply_f16(y_f16 voidptr, x_f16 voidptr, lora_a_f16 voidptr, lora_b_f16 voidptr, rows int, in_dim int, out_dim int, rank int, scale f32, stream voidptr) int
fn C.es_memcpy_batch_async(dsts &voidptr, srcs &voidptr, sizes &u64, count int, kind int, stream voidptr) int

pub fn lm_head_screen_topk_batch_f16(out_ids &i32, out_logits &f32, x_f16 voidptr, w_f16 voidptr, rows int, vocab int, hidden int, top_k int, stream Stream) int {
	return C.es_lm_head_screen_topk_batch_f16(out_ids, out_logits, x_f16, w_f16, rows, vocab, hidden, top_k, stream)
}

pub fn spec_leviathan_verify_f16(out_accepted_count &i32, out_bonus_token &i32, target_logits_f16 voidptr, draft_tokens &i32, draft_probs &f32, draft_len int, vocab int, temperature f32, top_p f32, top_k int, seed u64, stream Stream) int {
	return C.es_spec_leviathan_verify_f16(out_accepted_count, out_bonus_token, target_logits_f16, draft_tokens, draft_probs, draft_len, vocab, temperature, top_p, top_k, seed, stream)
}

pub fn spec_leviathan_accept_f32(out_accepted_count &i32, logits_f32 &f32, draft_tokens &i32, draft_len int, vocab int, temperature f32, seed u64, stream Stream) int {
	return C.es_spec_leviathan_accept_f32(out_accepted_count, logits_f32, draft_tokens, draft_len, vocab, temperature, seed, stream)
}

pub fn loopcd_extrapolate_f16(dst_f16 voidptr, h_cur_f16 voidptr, h_ref_f16 voidptr, n_rows int, dim int, omega f32, preserve_rms bool, stream Stream) int {
	flag := if preserve_rms { 1 } else { 0 }
	return C.es_loopcd_extrapolate_f16(dst_f16, h_cur_f16, h_ref_f16, n_rows, dim, omega, flag, stream)
}

pub fn lora_apply_f16(y_f16 voidptr, x_f16 voidptr, lora_a_f16 voidptr, lora_b_f16 voidptr, rows int, in_dim int, out_dim int, rank int, scale f32, stream Stream) int {
	return C.es_lora_apply_f16(y_f16, x_f16, lora_a_f16, lora_b_f16, rows, in_dim, out_dim, rank, scale, stream)
}

pub fn memcpy_batch_async(dsts &voidptr, srcs &voidptr, sizes &u64, count int, kind int, stream Stream) int {
	return C.es_memcpy_batch_async(dsts, srcs, sizes, count, kind, stream)
}
