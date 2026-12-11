module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

$if !cuda ? {
	#flag @VMODROOT/kernels/cuda/es_frontier_stub.c
}

fn C.es_green_ctx_create_pair(decode_sms int, prefill_sms int, out_decode_stream &voidptr, out_prefill_stream &voidptr, out_active &i32) int
fn C.es_green_ctx_destroy_pair(decode_stream voidptr, prefill_stream voidptr) int
fn C.es_attn_cluster_decode_f16(out_f16 voidptr, q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, gate_f16 voidptr, seq_len int, num_q_heads int, num_kv_heads int, head_dim int, scale f32, stream voidptr) int
fn C.es_gr_cluster_norm_down_f16(out_f16 voidptr, streams_f16 voidptr, norm_w_f16 voidptr, down_w_f16 voidptr, rows int, n_streams int, dim int, eps f32, stream voidptr) int
fn C.es_moe_expdec_smem_f16(out_f16 voidptr, x_f16 voidptr, w_f16 voidptr, rows int, in_dim int, out_dim int, stream voidptr) int
fn C.es_moe_reduce_gated_shared_f16(out_f16 voidptr, routed_f16 voidptr, weights_f32 &f32, shared_f16 voidptr, shared_gate_f16 voidptr, rows int, top_k int, dim int, deterministic int, stream voidptr) int
fn C.es_moe_share_redirect_ids(expert_ids &i32, expert_weights &f32, batch_size int, top_k int, num_experts int, min_ratio f32, stream voidptr) int
fn C.es_gemm_fp8_rowscaled_f16(out_f16 voidptr, x_f16 voidptr, w_fp8_e4m3 voidptr, row_scales &f32, rows int, in_dim int, out_dim int, stream voidptr) int
fn C.es_spec_select_bucket_dev(out_bucket &i32, draft_conf &f32, max_draft int, thresh f32, stream voidptr) int
fn C.es_gdn_fold_bg_copy(dst_state voidptr, src_state voidptr, bytes u64, max_ctas int, aux_stream voidptr) int
fn C.es_set_deterministic_mode(enabled int) int
fn C.es_get_deterministic_mode() int

pub fn green_ctx_create_pair(decode_sms int, prefill_sms int, out_decode_stream &voidptr, out_prefill_stream &voidptr, out_active &i32) int {
	return C.es_green_ctx_create_pair(decode_sms, prefill_sms, out_decode_stream, out_prefill_stream, out_active)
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

pub fn moe_reduce_gated_shared_f16(out_f16 voidptr, routed_f16 voidptr, weights_f32 &f32, shared_f16 voidptr, shared_gate_f16 voidptr, rows int, top_k int, dim int, deterministic bool, stream voidptr) int {
	det_flag := if deterministic { 1 } else { 0 }
	return C.es_moe_reduce_gated_shared_f16(out_f16, routed_f16, weights_f32, shared_f16, shared_gate_f16, rows, top_k, dim, det_flag, stream)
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
