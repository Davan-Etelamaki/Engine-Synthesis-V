module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/common.h>
#include <es_kernels/gemv.h>
#include <es_kernels/kv_attn.h>
#include <es_kernels/moe.h>
#include <es_kernels/ops.h>

$if !cuda ? {
	#flag @VMODROOT/kernels/cuda/stubs/llm/es_frontier_stub.c
	#flag @VMODROOT/kernels/cuda/stubs/llm/es_turbo_stub.c
}

// Pass voidptr to C11 es_stream_t* out-params (implicit void* -> struct es_stream_st** conversion).
fn C.es_green_ctx_create_pair(decode_sms int, prefill_sms int, out_decode_stream voidptr, out_prefill_stream voidptr, out_active &i32) int
fn C.es_green_ctx_destroy_pair(decode_stream voidptr, prefill_stream voidptr) int
fn C.es_attn_cluster_decode_f16(out_f16 voidptr, q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, gate_f16 voidptr, seq_len int, num_q_heads int, num_kv_heads int, head_dim int, scale f32, stream voidptr) int
fn C.es_gr_cluster_norm_down_f16(out_f16 voidptr, streams_f16 voidptr, norm_w_f16 voidptr, down_w_f16 voidptr, rows int, n_streams int, dim int, eps f32, stream voidptr) int
fn C.es_moe_expdec_smem_f16(out_f16 voidptr, x_f16 voidptr, w_f16 voidptr, rows int, in_dim int, out_dim int, stream voidptr) int
fn C.es_moe_share_redirect_ids(expert_ids &i32, expert_weights &f32, batch_size int, top_k int, num_experts int, min_ratio f32, stream voidptr) int
fn C.es_gemm_fp8_rowscaled_f16(out_f16 voidptr, x_f16 voidptr, w_fp8_e4m3 voidptr, row_scales &f32, rows int, in_dim int, out_dim int, stream voidptr) int
fn C.es_spec_select_bucket_dev(out_bucket &i32, draft_conf &f32, max_draft int, thresh f32, stream voidptr) int
fn C.es_gdn_fold_bg_copy(dst_state voidptr, src_state voidptr, bytes u64, max_ctas int, aux_stream voidptr) int
fn C.es_set_deterministic_mode(enabled int) int
fn C.es_get_deterministic_mode() int

pub fn green_ctx_create_pair(decode_sms int, prefill_sms int, out_decode_stream &voidptr, out_prefill_stream &voidptr, out_active &i32) int {
	return C.es_green_ctx_create_pair(decode_sms, prefill_sms, voidptr(out_decode_stream), voidptr(out_prefill_stream), out_active)
}

pub fn green_ctx_destroy_pair(decode_stream voidptr, prefill_stream voidptr) int {
	return C.es_green_ctx_destroy_pair(decode_stream, prefill_stream)
}

pub fn attn_cluster_decode_f16(out_f16 voidptr, q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, gate_f16 voidptr, seq_len int, num_q_heads int, num_kv_heads int, head_dim int, scale f32, stream voidptr) int {
	return C.es_attn_cluster_decode_f16(out_f16, q_f16, k_f16, v_f16, gate_f16, seq_len, num_q_heads, num_kv_heads, head_dim, scale, stream)
}

pub fn gr_cluster_norm_down_f16(out_f16 voidptr, streams_f16 voidptr, norm_w_f16 voidptr, down_w_f16 voidptr, rows int, n_streams int, dim int, eps f32, stream voidptr) int {
	return C.es_gr_cluster_norm_down_f16(out_f16, streams_f16, norm_w_f16, down_w_f16, rows, n_streams, dim, eps, stream)
}

pub fn moe_expdec_smem_f16(out_f16 voidptr, x_f16 voidptr, w_f16 voidptr, rows int, in_dim int, out_dim int, stream voidptr) int {
	return C.es_moe_expdec_smem_f16(out_f16, x_f16, w_f16, rows, in_dim, out_dim, stream)
}

pub fn moe_share_redirect_ids(expert_ids &i32, expert_weights &f32, batch_size int, top_k int, num_experts int, min_ratio f32, stream voidptr) int {
	return C.es_moe_share_redirect_ids(expert_ids, expert_weights, batch_size, top_k, num_experts, min_ratio, stream)
}

pub fn gemm_fp8_rowscaled_f16(out_f16 voidptr, x_f16 voidptr, w_fp8_e4m3 voidptr, row_scales &f32, rows int, in_dim int, out_dim int, stream voidptr) int {
	return C.es_gemm_fp8_rowscaled_f16(out_f16, x_f16, w_fp8_e4m3, row_scales, rows, in_dim, out_dim, stream)
}

pub fn spec_select_bucket_dev(out_bucket &i32, draft_conf &f32, max_draft int, thresh f32, stream voidptr) int {
	return C.es_spec_select_bucket_dev(out_bucket, draft_conf, max_draft, thresh, stream)
}

pub fn gdn_fold_bg_copy(dst_state voidptr, src_state voidptr, bytes u64, max_ctas int, aux_stream voidptr) int {
	return C.es_gdn_fold_bg_copy(dst_state, src_state, bytes, max_ctas, aux_stream)
}

pub fn set_deterministic_mode(enabled bool) int {
	return C.es_set_deterministic_mode(if enabled { 1 } else { 0 })
}

pub fn get_deterministic_mode() bool {
	return C.es_get_deterministic_mode() != 0
}

// --- Merged from src/cuda/ffi_turbo.v (turbo screen/Leviathan/LoopCD) ---
fn C.es_lm_head_screen_topk_batch_f16(out_ids &i32, out_logits &f32, x_f16 voidptr, w_f16 voidptr, rows int, vocab int, hidden int, top_k int, stream voidptr) int
fn C.es_spec_leviathan_verify_f16(out_accepted_count &i32, out_bonus_token &i32, target_logits_f16 voidptr, draft_tokens &i32, draft_probs &f32, draft_len int, vocab int, temperature f32, top_p f32, top_k int, seed u64, stream voidptr) int
fn C.es_spec_leviathan_accept_f32(out_accepted_count &i32, logits_f32 &f32, draft_tokens &i32, draft_len int, vocab int, temperature f32, seed u64, stream voidptr) int
fn C.es_loopcd_extrapolate_f16(dst_f16 voidptr, h_cur_f16 voidptr, h_ref_f16 voidptr, n_rows int, dim int, omega f32, preserve_rms int, stream voidptr) int
fn C.es_lora_apply_f16(y_f16 voidptr, x_f16 voidptr, lora_a_f16 voidptr, lora_b_f16 voidptr, rows int, in_dim int, out_dim int, rank int, scale f32, stream voidptr) int
fn C.es_memcpy_batch_async(dsts voidptr, srcs voidptr, sizes &u64, count int, kind int, stream voidptr) int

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
	return C.es_memcpy_batch_async(voidptr(dsts), voidptr(srcs), sizes, count, kind, stream)
}
