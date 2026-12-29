module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/nemochonk.h>

@[typedef]
pub struct C.es_nc_gemv_proj_t {
pub mut:
	trellis voidptr
	suh_f16 voidptr
	svh_f16 voidptr
	y_f16   voidptr
	n_dim   i32
	bpw     i32
}

pub type NcGemvProj = C.es_nc_gemv_proj_t

fn C.es_nc_wide_res_init_f16(embed_f16 voidptr, state_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, stream voidptr) int
fn C.es_nc_wide_res_read_rmsnorm_f16(state_f16 voidptr, read_logit_f32 &f32, norm_weight_f16 voidptr, out_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, eps f32, stream voidptr) int
fn C.es_nc_wide_res_write_f16(state_f16 voidptr, u_f16 voidptr, write_logit_f32 &f32, retention_logit_f32 &f32, max_forget f32, rows i32, num_residuals i32, hidden_dim i32, stream voidptr) int
fn C.es_nc_wide_res_write_read_rmsnorm_f16(state_f16 voidptr, u_f16 voidptr, write_logit_f32 &f32, retention_logit_f32 &f32, max_forget f32, next_read_logit_f32 &f32, next_norm_weight_f16 voidptr, norm_out_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, eps f32, stream voidptr) int
fn C.es_nc_clamped_squared_relu_f16(x_f16 voidptr, out_f16 voidptr, numel i64, scale f32, stream voidptr) int
fn C.es_nc_router_norm_sigmoid_topk_f32(x_f16 voidptr, gate_f16 voidptr, router_biases_f32 &f32, out_ids &i32, out_weights &f32, rows i32, hidden_dim i32, num_experts i32, top_k i32, routed_scale f32, stream voidptr) int
fn C.es_nc_layernorm_bias_f16(x_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, eps f32, stream voidptr) int
fn C.es_nc_gdp_step_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q voidptr, conv_state_k voidptr, conv_state_v voidptr, ssm_state &f32, out voidptr, batch_size i32, seq_len i32, h_v i32, d_k i32, d_v i32, stream voidptr) int
fn C.es_nc_dsa_indexer_topk_f16(q_idx voidptr, k_idx voidptr, w_idx voidptr, out_topk_indices &i32, num_queries i32, kv_len i32, q_pos_offset i32, h_idx i32, d_idx i32, topk i32, stream voidptr) int
fn C.es_nc_embed_lookup_int8_w32_f16(token_ids &i32, weight_i8 &i8, scales_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, vocab_size i32, stream voidptr) int
fn C.es_nc_gemv_int8_w32_f16(x_f16 voidptr, weight_i8 &i8, scales_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) int
fn C.es_nc_dsa_sparse_attn_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, idx_topk &i32, out_f16 voidptr, rows i32, kv_len i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, q_pos_offset i32, stream voidptr) int
fn C.es_nc_moe_mul24_w1_act_f16(latent_in_f16 voidptr, moe_ids &i32, w1_trellis_ptrs &voidptr, w1_suh_ptrs &voidptr, w1_svh_ptrs &voidptr, out_act_f16 voidptr, rows i32, top_k i32, num_experts i32, latent_dim i32, moe_inter i32, clamp_scale f32, stream voidptr) int
fn C.es_nc_moe_mul24_w2_accum_f16(act_in_f16 voidptr, moe_ids &i32, moe_weights &f32, w2_trellis_ptrs &voidptr, w2_suh_ptrs &voidptr, w2_svh_ptrs &voidptr, out_sum_f16 voidptr, rows i32, top_k i32, num_experts i32, moe_inter i32, latent_dim i32, stream voidptr) int
fn C.es_nc_gemv_exl3_mul24_decode_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, k_dim i32, n_dim i32, bpw i32, stream voidptr) int
fn C.es_nc_moe_mxfp4_w1_act_f16(latent_in_f16 voidptr, moe_ids &i32, w1_w_ptrs &voidptr, w1_sc_ptrs &voidptr, out_act_f16 voidptr, rows i32, top_k i32, num_experts i32, latent_dim i32, moe_inter i32, clamp_scale f32, stream voidptr) int
fn C.es_nc_moe_mxfp4_w2_accum_f16(act_in_f16 voidptr, moe_ids &i32, moe_weights &f32, w2_w_ptrs &voidptr, w2_sc_ptrs &voidptr, out_sum_f16 voidptr, rows i32, top_k i32, num_experts i32, moe_inter i32, latent_dim i32, stream voidptr) int
fn C.es_nc_moe_mxfp4_prewarm_scratch(max_rows i32, latent_dim i32, stream voidptr) int
fn C.es_nc_gdp_step_batched_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q_ptrs &voidptr, conv_state_k_ptrs &voidptr, conv_state_v_ptrs &voidptr, ssm_state_ptrs &voidptr, out voidptr, d_slot_ids &i32, batch_size i32, h_v i32, d_k i32, d_v i32, stream voidptr) int
fn C.es_nc_gdp_step_verify_dpos_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q_ptrs &voidptr, conv_state_k_ptrs &voidptr, conv_state_v_ptrs &voidptr, ssm_state_ptrs &voidptr, verify_conv_q_ptrs &voidptr, verify_conv_k_ptrs &voidptr, verify_conv_v_ptrs &voidptr, verify_ssm_ptrs &voidptr, out voidptr, d_slot_ids &i32, stride i32, h_v i32, d_k i32, d_v i32, stream voidptr) int
fn C.es_nc_dsa_kv_append_batched_dpos_f16(k_in voidptr, v_in voidptr, idx_k_in voidptr, k_cache_ptrs &voidptr, v_cache_ptrs &voidptr, idx_k_cache_ptrs &voidptr, d_slot_ids &i32, d_positions &i32, batch_size i32, kv_dim i32, idx_dim i32, kv_cap i32, stream voidptr) int
fn C.es_nc_dsa_indexer_topk_batched_dpos_f16(q_idx voidptr, k_idx_cache_ptrs &voidptr, weights voidptr, out_topk &i32, d_slot_ids &i32, d_positions &i32, batch_size i32, h_idx i32, d_idx i32, topk i32, stream voidptr) int
fn C.es_nc_dsa_sparse_attn_batched_dpos_f16(q_f16 voidptr, k_cache_ptrs &voidptr, v_cache_ptrs &voidptr, idx_topk &i32, out_f16 voidptr, d_slot_ids &i32, d_positions &i32, batch_size i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, stream voidptr) int
fn C.es_nc_dsa_indexer_prewarm_scratch(max_batch_size i32, stream voidptr) int
fn C.es_nc_dsa_attn_prewarm_scratch(max_batch_size i32, max_q_heads i32, max_head_dim i32, stream voidptr) int
fn C.es_nc_gemv_4b6b_prewarm_scratch(max_rows i32, max_sum_n i32, max_splitk i32, stream voidptr) int
fn C.es_nc_gemv_4b6b_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, bpw i32, pool_id i32, stream voidptr) int
fn C.es_nc_gemv_4b6b_fused_f16(x_f16 voidptr, projs &C.es_nc_gemv_proj_t, num_projs i32, rows i32, k_dim i32, pool_id i32, stream voidptr) int
fn C.es_nc_gemv_6b_lmhead_persistent_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, grid_ctas i32, stream voidptr) int
fn C.es_nc_dsa_attn_mqa_prewarm_scratch(max_batch_size i32, max_q_heads i32, max_head_dim i32, stream voidptr) int
fn C.es_nc_dsa_sparse_attn_fp8(q_f16 voidptr, k_fp8 voidptr, k_scale &f32, v_fp8 voidptr, v_scale &f32, idx_topk &i32, out_f16 voidptr, rows i32, kv_len i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, q_pos_offset i32, stream voidptr) int
fn C.es_nc_dsa_sparse_attn_batched_dpos_fp8(q_f16 voidptr, k_fp8_ptrs &voidptr, k_scale_ptrs &&f32, v_fp8_ptrs &voidptr, v_scale_ptrs &&f32, idx_topk &i32, out_f16 voidptr, d_slot_ids &i32, d_positions &i32, batch_size i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, stream voidptr) int
fn C.es_nc_dsa_kv_quant_append_fp8(k_f16 voidptr, v_f16 voidptr, idx_k_f16 voidptr, k_fp8 voidptr, k_scale &f32, v_fp8 voidptr, v_scale &f32, idx_k_fp8 voidptr, idx_k_scale &f32, rows i32, dst_pos i32, kv_heads i32, head_dim i32, idx_dim i32, kv_cap i32, stream voidptr) int
fn C.es_nc_dsa_kv_append_batched_dpos_fp8(k_f16 voidptr, v_f16 voidptr, idx_k_f16 voidptr, k_fp8_ptrs &voidptr, k_scale_ptrs &&f32, v_fp8_ptrs &voidptr, v_scale_ptrs &&f32, idx_k_fp8_ptrs &voidptr, idx_k_scale_ptrs &&f32, d_slot_ids &i32, d_positions &i32, batch_size i32, kv_heads i32, head_dim i32, idx_dim i32, kv_cap i32, stream voidptr) int
fn C.es_nc_dsa_indexer_fp8_prewarm_scratch(max_batch_size i32, stream voidptr) int
fn C.es_nc_dsa_indexer_topk_fp8(q_idx_f16 voidptr, k_idx_fp8 voidptr, k_idx_scale &f32, w_idx_f16 voidptr, out_topk &i32, num_queries i32, kv_len i32, q_pos_offset i32, h_idx i32, d_idx i32, topk i32, stream voidptr) int
fn C.es_nc_dsa_indexer_topk_batched_dpos_fp8(q_idx_f16 voidptr, k_idx_fp8_ptrs &voidptr, k_idx_scale_ptrs &&f32, w_idx_f16 voidptr, out_topk &i32, d_slot_ids &i32, d_positions &i32, batch_size i32, h_idx i32, d_idx i32, topk i32, stream voidptr) int
fn C.es_nc_gemm_4b6b_prefill_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, work_x_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, bpw i32, stream voidptr) int
fn C.es_nc_gemv_dense_pair_f16(x_f16 voidptr, w_a_f16 voidptr, y_a_f16 voidptr, n_a i32, w_b_f16 voidptr, y_b_f16 voidptr, n_b i32, rows i32, k_dim i32, stream voidptr) int
fn C.es_nc_wide_res_write_read_shortcut_rmsnorm_f16(state_f16 voidptr, u_f16 voidptr, write_logit_f32 &f32, retention_logit_f32 &f32, max_forget f32, shortcut_read_logit_f32 &f32, shortcut_norm_weight_f16 voidptr, shortcut_out_f16 voidptr, next_read_logit_f32 &f32, next_norm_weight_f16 voidptr, norm_out_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, eps f32, stream voidptr) int
fn C.es_nc_gdp_commit_verify_slot(n_gdp i32, sid i32, t_idx i32, conv_q_bytes u64, conv_k_bytes u64, conv_v_bytes u64, ssm_bytes u64, dst_conv_q_ptrs &voidptr, dst_conv_k_ptrs &voidptr, dst_conv_v_ptrs &voidptr, dst_ssm_ptrs &voidptr, verify_conv_q_ptrs &voidptr, verify_conv_k_ptrs &voidptr, verify_conv_v_ptrs &voidptr, verify_ssm_ptrs &voidptr, stream voidptr) int
fn C.es_nc_gdp_zero_slot(n_gdp i32, sid i32, conv_q_bytes u64, conv_k_bytes u64, conv_v_bytes u64, ssm_bytes u64, dst_conv_q_ptrs &voidptr, dst_conv_k_ptrs &voidptr, dst_conv_v_ptrs &voidptr, dst_ssm_ptrs &voidptr, stream voidptr) int
fn C.es_nc_gdp_copy_slot(n_gdp i32, sid i32, conv_q_bytes u64, conv_k_bytes u64, conv_v_bytes u64, ssm_bytes u64, dst_conv_q_ptrs &voidptr, dst_conv_k_ptrs &voidptr, dst_conv_v_ptrs &voidptr, dst_ssm_ptrs &voidptr, src_conv_q_ptrs &voidptr, src_conv_k_ptrs &voidptr, src_conv_v_ptrs &voidptr, src_ssm_ptrs &voidptr, stream voidptr) int

pub fn nc_wide_res_init_f16(embed_f16 voidptr, state_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_wide_res_init_f16(embed_f16, state_f16, rows, num_residuals, hidden_dim,
			stream)
	} $else {
		return -1
	}
}

pub fn nc_wide_res_read_rmsnorm_f16(state_f16 voidptr, read_logit_f32 &f32, norm_weight_f16 voidptr, out_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, eps f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_wide_res_read_rmsnorm_f16(state_f16, read_logit_f32, norm_weight_f16,
			out_f16, rows, num_residuals, hidden_dim, eps, stream)
	} $else {
		return -1
	}
}

pub fn nc_wide_res_write_f16(state_f16 voidptr, u_f16 voidptr, write_logit_f32 &f32, retention_logit_f32 &f32, max_forget f32, rows i32, num_residuals i32, hidden_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_wide_res_write_f16(state_f16, u_f16, write_logit_f32, retention_logit_f32,
			max_forget, rows, num_residuals, hidden_dim, stream)
	} $else {
		return -1
	}
}

pub fn nc_wide_res_write_read_rmsnorm_f16(state_f16 voidptr, u_f16 voidptr, write_logit_f32 &f32, retention_logit_f32 &f32, max_forget f32, next_read_logit_f32 &f32, next_norm_weight_f16 voidptr, norm_out_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, eps f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_wide_res_write_read_rmsnorm_f16(state_f16, u_f16, write_logit_f32,
			retention_logit_f32, max_forget, next_read_logit_f32, next_norm_weight_f16,
			norm_out_f16, rows, num_residuals, hidden_dim, eps, stream)
	} $else {
		return -1
	}
}

pub fn nc_clamped_squared_relu_f16(x_f16 voidptr, out_f16 voidptr, numel i64, scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_clamped_squared_relu_f16(x_f16, out_f16, numel, scale, stream)
	} $else {
		return -1
	}
}

pub fn nc_router_norm_sigmoid_topk_f32(x_f16 voidptr, gate_f16 voidptr, router_biases_f32 &f32, out_ids &i32, out_weights &f32, rows i32, hidden_dim i32, num_experts i32, top_k i32, routed_scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_router_norm_sigmoid_topk_f32(x_f16, gate_f16, router_biases_f32, out_ids,
			out_weights, rows, hidden_dim, num_experts, top_k, routed_scale, stream)
	} $else {
		return -1
	}
}

pub fn nc_layernorm_bias_f16(x_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, eps f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_layernorm_bias_f16(x_f16, weight_f16, bias_f16, out_f16, rows, hidden_dim,
			eps, stream)
	} $else {
		return -1
	}
}

pub fn nc_gdp_step_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q voidptr, conv_state_k voidptr, conv_state_v voidptr, ssm_state &f32, out voidptr, batch_size i32, seq_len i32, h_v i32, d_k i32, d_v i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_step_f16(q_in, k_in, v_in, w_beta, w_decay, wo_gate, conv_w_q,
			conv_w_k, conv_w_v, a_log, dt_bias, o_norm, conv_state_q, conv_state_k, conv_state_v,
			ssm_state, out, batch_size, seq_len, h_v, d_k, d_v, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_indexer_topk_f16(q_idx voidptr, k_idx voidptr, w_idx voidptr, out_topk_indices &i32, num_queries i32, kv_len i32, q_pos_offset i32, h_idx i32, d_idx i32, topk i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_indexer_topk_f16(q_idx, k_idx, w_idx, out_topk_indices, num_queries,
			kv_len, q_pos_offset, h_idx, d_idx, topk, stream)
	} $else {
		return -1
	}
}

pub fn nc_embed_lookup_int8_w32_f16(token_ids &i32, weight_i8 &i8, scales_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, vocab_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_embed_lookup_int8_w32_f16(token_ids, weight_i8, scales_f16, out_f16, rows,
			hidden_dim, vocab_size, stream)
	} $else {
		return -1
	}
}

pub fn nc_gemv_int8_w32_f16(x_f16 voidptr, weight_i8 &i8, scales_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_int8_w32_f16(x_f16, weight_i8, scales_f16, y_f16, rows, k_dim, n_dim,
			stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_sparse_attn_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, idx_topk &i32, out_f16 voidptr, rows i32, kv_len i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, q_pos_offset i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_sparse_attn_f16(q_f16, k_cache_f16, v_cache_f16, idx_topk, out_f16,
			rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, q_pos_offset, stream)
	} $else {
		return -1
	}
}

pub fn nc_moe_mul24_w1_act_f16(latent_in_f16 voidptr, moe_ids &i32, w1_trellis_ptrs &voidptr, w1_suh_ptrs &voidptr, w1_svh_ptrs &voidptr, out_act_f16 voidptr, rows i32, top_k i32, num_experts i32, latent_dim i32, moe_inter i32, clamp_scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_moe_mul24_w1_act_f16(latent_in_f16, moe_ids, w1_trellis_ptrs, w1_suh_ptrs,
			w1_svh_ptrs, out_act_f16, rows, top_k, num_experts, latent_dim, moe_inter, clamp_scale,
			stream)
	} $else {
		return -1
	}
}

pub fn nc_moe_mul24_w2_accum_f16(act_in_f16 voidptr, moe_ids &i32, moe_weights &f32, w2_trellis_ptrs &voidptr, w2_suh_ptrs &voidptr, w2_svh_ptrs &voidptr, out_sum_f16 voidptr, rows i32, top_k i32, num_experts i32, moe_inter i32, latent_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_moe_mul24_w2_accum_f16(act_in_f16, moe_ids, moe_weights, w2_trellis_ptrs,
			w2_suh_ptrs, w2_svh_ptrs, out_sum_f16, rows, top_k, num_experts, moe_inter, latent_dim,
			stream)
	} $else {
		return -1
	}
}

pub fn nc_gemv_exl3_mul24_decode_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, k_dim i32, n_dim i32, bpw i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_exl3_mul24_decode_f16(x_f16, trellis, suh_f16, svh_f16, y_f16, k_dim,
			n_dim, bpw, stream)
	} $else {
		return -1
	}
}

pub fn nc_moe_mxfp4_w1_act_f16(latent_in_f16 voidptr, moe_ids &i32, w1_w_ptrs &voidptr, w1_sc_ptrs &voidptr, out_act_f16 voidptr, rows i32, top_k i32, num_experts i32, latent_dim i32, moe_inter i32, clamp_scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_moe_mxfp4_w1_act_f16(latent_in_f16, moe_ids, w1_w_ptrs, w1_sc_ptrs,
			out_act_f16, rows, top_k, num_experts, latent_dim, moe_inter, clamp_scale, stream)
	} $else {
		return -1
	}
}

pub fn nc_moe_mxfp4_w2_accum_f16(act_in_f16 voidptr, moe_ids &i32, moe_weights &f32, w2_w_ptrs &voidptr, w2_sc_ptrs &voidptr, out_sum_f16 voidptr, rows i32, top_k i32, num_experts i32, moe_inter i32, latent_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_moe_mxfp4_w2_accum_f16(act_in_f16, moe_ids, moe_weights, w2_w_ptrs,
			w2_sc_ptrs, out_sum_f16, rows, top_k, num_experts, moe_inter, latent_dim, stream)
	} $else {
		return -1
	}
}

pub fn nc_moe_mxfp4_prewarm_scratch(max_rows i32, latent_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_moe_mxfp4_prewarm_scratch(max_rows, latent_dim, stream)
	} $else {
		return -1
	}
}

pub fn nc_gdp_step_batched_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q_ptrs &voidptr, conv_state_k_ptrs &voidptr, conv_state_v_ptrs &voidptr, ssm_state_ptrs &voidptr, out voidptr, d_slot_ids &i32, batch_size i32, h_v i32, d_k i32, d_v i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_step_batched_f16(q_in, k_in, v_in, w_beta, w_decay, wo_gate, conv_w_q,
			conv_w_k, conv_w_v, a_log, dt_bias, o_norm, conv_state_q_ptrs, conv_state_k_ptrs,
			conv_state_v_ptrs, ssm_state_ptrs, out, d_slot_ids, batch_size, h_v, d_k, d_v, stream)
	} $else {
		return -1
	}
}

pub fn nc_gdp_step_verify_dpos_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q_ptrs &voidptr, conv_state_k_ptrs &voidptr, conv_state_v_ptrs &voidptr, ssm_state_ptrs &voidptr, verify_conv_q_ptrs &voidptr, verify_conv_k_ptrs &voidptr, verify_conv_v_ptrs &voidptr, verify_ssm_ptrs &voidptr, out voidptr, d_slot_ids &i32, stride i32, h_v i32, d_k i32, d_v i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_step_verify_dpos_f16(q_in, k_in, v_in, w_beta, w_decay, wo_gate,
			conv_w_q, conv_w_k, conv_w_v, a_log, dt_bias, o_norm, conv_state_q_ptrs,
			conv_state_k_ptrs, conv_state_v_ptrs, ssm_state_ptrs, verify_conv_q_ptrs,
			verify_conv_k_ptrs, verify_conv_v_ptrs, verify_ssm_ptrs, out, d_slot_ids, stride,
			h_v, d_k, d_v, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_kv_append_batched_dpos_f16(k_in voidptr, v_in voidptr, idx_k_in voidptr, k_cache_ptrs &voidptr, v_cache_ptrs &voidptr, idx_k_cache_ptrs &voidptr, d_slot_ids &i32, d_positions &i32, batch_size i32, kv_dim i32, idx_dim i32, kv_cap i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_kv_append_batched_dpos_f16(k_in, v_in, idx_k_in, k_cache_ptrs,
			v_cache_ptrs, idx_k_cache_ptrs, d_slot_ids, d_positions, batch_size, kv_dim, idx_dim,
			kv_cap, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_indexer_topk_batched_dpos_f16(q_idx voidptr, k_idx_cache_ptrs &voidptr, weights voidptr, out_topk &i32, d_slot_ids &i32, d_positions &i32, batch_size i32, h_idx i32, d_idx i32, topk i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_indexer_topk_batched_dpos_f16(q_idx, k_idx_cache_ptrs, weights,
			out_topk, d_slot_ids, d_positions, batch_size, h_idx, d_idx, topk, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_sparse_attn_batched_dpos_f16(q_f16 voidptr, k_cache_ptrs &voidptr, v_cache_ptrs &voidptr, idx_topk &i32, out_f16 voidptr, d_slot_ids &i32, d_positions &i32, batch_size i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_sparse_attn_batched_dpos_f16(q_f16, k_cache_ptrs, v_cache_ptrs,
			idx_topk, out_f16, d_slot_ids, d_positions, batch_size, q_heads, kv_heads, head_dim,
			topk, sm_scale, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_indexer_prewarm_scratch(max_batch_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_indexer_prewarm_scratch(max_batch_size, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_attn_prewarm_scratch(max_batch_size i32, max_q_heads i32, max_head_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_attn_prewarm_scratch(max_batch_size, max_q_heads, max_head_dim, stream)
	} $else {
		return -1
	}
}

pub fn nc_gemv_4b6b_prewarm_scratch(max_rows i32, max_sum_n i32, max_splitk i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_4b6b_prewarm_scratch(max_rows, max_sum_n, max_splitk, stream)
	} $else {
		return -1
	}
}

pub fn nc_gemv_4b6b_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, bpw i32, pool_id i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_4b6b_f16(x_f16, trellis, suh_f16, svh_f16, y_f16, rows, k_dim, n_dim,
			bpw, pool_id, stream)
	} $else {
		return -1
	}
}

pub fn nc_gemv_4b6b_fused_f16(x_f16 voidptr, projs &C.es_nc_gemv_proj_t, num_projs i32, rows i32, k_dim i32, pool_id i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_4b6b_fused_f16(x_f16, projs, num_projs, rows, k_dim, pool_id, stream)
	} $else {
		return -1
	}
}

pub fn nc_gemv_6b_lmhead_persistent_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, grid_ctas i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_6b_lmhead_persistent_f16(x_f16, trellis, suh_f16, svh_f16, y_f16, rows,
			k_dim, n_dim, grid_ctas, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_attn_mqa_prewarm_scratch(max_batch_size i32, max_q_heads i32, max_head_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_attn_mqa_prewarm_scratch(max_batch_size, max_q_heads, max_head_dim,
			stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_sparse_attn_fp8(q_f16 voidptr, k_fp8 voidptr, k_scale &f32, v_fp8 voidptr, v_scale &f32, idx_topk &i32, out_f16 voidptr, rows i32, kv_len i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, q_pos_offset i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_sparse_attn_fp8(q_f16, k_fp8, k_scale, v_fp8, v_scale, idx_topk,
			out_f16, rows, kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, q_pos_offset,
			stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_sparse_attn_batched_dpos_fp8(q_f16 voidptr, k_fp8_ptrs &voidptr, k_scale_ptrs &voidptr, v_fp8_ptrs &voidptr, v_scale_ptrs &voidptr, idx_topk &i32, out_f16 voidptr, d_slot_ids &i32, d_positions &i32, batch_size i32, q_heads i32, kv_heads i32, head_dim i32, topk i32, sm_scale f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_sparse_attn_batched_dpos_fp8(q_f16, k_fp8_ptrs,
			unsafe { &&f32(k_scale_ptrs) }, v_fp8_ptrs, unsafe { &&f32(v_scale_ptrs) }, idx_topk,
			out_f16, d_slot_ids, d_positions, batch_size, q_heads, kv_heads, head_dim, topk,
			sm_scale, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_kv_quant_append_fp8(k_f16 voidptr, v_f16 voidptr, idx_k_f16 voidptr, k_fp8 voidptr, k_scale &f32, v_fp8 voidptr, v_scale &f32, idx_k_fp8 voidptr, idx_k_scale &f32, rows i32, dst_pos i32, kv_heads i32, head_dim i32, idx_dim i32, kv_cap i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_kv_quant_append_fp8(k_f16, v_f16, idx_k_f16, k_fp8, k_scale, v_fp8,
			v_scale, idx_k_fp8, idx_k_scale, rows, dst_pos, kv_heads, head_dim, idx_dim, kv_cap,
			stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_kv_append_batched_dpos_fp8(k_f16 voidptr, v_f16 voidptr, idx_k_f16 voidptr, k_fp8_ptrs &voidptr, k_scale_ptrs &voidptr, v_fp8_ptrs &voidptr, v_scale_ptrs &voidptr, idx_k_fp8_ptrs &voidptr, idx_k_scale_ptrs &voidptr, d_slot_ids &i32, d_positions &i32, batch_size i32, kv_heads i32, head_dim i32, idx_dim i32, kv_cap i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_kv_append_batched_dpos_fp8(k_f16, v_f16, idx_k_f16, k_fp8_ptrs,
			unsafe { &&f32(k_scale_ptrs) }, v_fp8_ptrs, unsafe { &&f32(v_scale_ptrs) },
			idx_k_fp8_ptrs, unsafe { &&f32(idx_k_scale_ptrs) }, d_slot_ids, d_positions,
			batch_size, kv_heads, head_dim, idx_dim, kv_cap, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_indexer_fp8_prewarm_scratch(max_batch_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_indexer_fp8_prewarm_scratch(max_batch_size, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_indexer_topk_fp8(q_idx_f16 voidptr, k_idx_fp8 voidptr, k_idx_scale &f32, w_idx_f16 voidptr, out_topk &i32, num_queries i32, kv_len i32, q_pos_offset i32, h_idx i32, d_idx i32, topk i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_indexer_topk_fp8(q_idx_f16, k_idx_fp8, k_idx_scale, w_idx_f16,
			out_topk, num_queries, kv_len, q_pos_offset, h_idx, d_idx, topk, stream)
	} $else {
		return -1
	}
}

pub fn nc_dsa_indexer_topk_batched_dpos_fp8(q_idx_f16 voidptr, k_idx_fp8_ptrs &voidptr, k_idx_scale_ptrs &voidptr, w_idx_f16 voidptr, out_topk &i32, d_slot_ids &i32, d_positions &i32, batch_size i32, h_idx i32, d_idx i32, topk i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_dsa_indexer_topk_batched_dpos_fp8(q_idx_f16, k_idx_fp8_ptrs,
			unsafe { &&f32(k_idx_scale_ptrs) }, w_idx_f16, out_topk, d_slot_ids, d_positions,
			batch_size, h_idx, d_idx, topk, stream)
	} $else {
		return -1
	}
}

pub fn nc_gemm_4b6b_prefill_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, work_x_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, bpw i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemm_4b6b_prefill_f16(x_f16, trellis, suh_f16, svh_f16, work_x_f16, y_f16,
			rows, k_dim, n_dim, bpw, stream)
	} $else {
		return -1
	}
}

pub fn nc_gemv_dense_pair_f16(x_f16 voidptr, w_a_f16 voidptr, y_a_f16 voidptr, n_a i32, w_b_f16 voidptr, y_b_f16 voidptr, n_b i32, rows i32, k_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_dense_pair_f16(x_f16, w_a_f16, y_a_f16, n_a, w_b_f16, y_b_f16, n_b,
			rows, k_dim, stream)
	} $else {
		return -1
	}
}

pub fn nc_wide_res_write_read_shortcut_rmsnorm_f16(state_f16 voidptr, u_f16 voidptr, write_logit_f32 &f32, retention_logit_f32 &f32, max_forget f32, shortcut_read_logit_f32 &f32, shortcut_norm_weight_f16 voidptr, shortcut_out_f16 voidptr, next_read_logit_f32 &f32, next_norm_weight_f16 voidptr, norm_out_f16 voidptr, rows i32, num_residuals i32, hidden_dim i32, eps f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_wide_res_write_read_shortcut_rmsnorm_f16(state_f16, u_f16, write_logit_f32,
			retention_logit_f32, max_forget, shortcut_read_logit_f32, shortcut_norm_weight_f16,
			shortcut_out_f16, next_read_logit_f32, next_norm_weight_f16, norm_out_f16, rows,
			num_residuals, hidden_dim, eps, stream)
	} $else {
		return -1
	}
}

pub fn nc_gdp_commit_verify_slot(n_gdp i32, sid i32, t_idx i32, conv_q_bytes u64, conv_k_bytes u64, conv_v_bytes u64, ssm_bytes u64, dst_conv_q_ptrs &voidptr, dst_conv_k_ptrs &voidptr, dst_conv_v_ptrs &voidptr, dst_ssm_ptrs &voidptr, verify_conv_q_ptrs &voidptr, verify_conv_k_ptrs &voidptr, verify_conv_v_ptrs &voidptr, verify_ssm_ptrs &voidptr, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_commit_verify_slot(n_gdp, sid, t_idx, conv_q_bytes, conv_k_bytes,
			conv_v_bytes, ssm_bytes, dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs,
			dst_ssm_ptrs, verify_conv_q_ptrs, verify_conv_k_ptrs, verify_conv_v_ptrs,
			verify_ssm_ptrs, stream)
	} $else {
		return -1
	}
}

pub fn nc_gdp_zero_slot(n_gdp i32, sid i32, conv_q_bytes u64, conv_k_bytes u64, conv_v_bytes u64, ssm_bytes u64, dst_conv_q_ptrs &voidptr, dst_conv_k_ptrs &voidptr, dst_conv_v_ptrs &voidptr, dst_ssm_ptrs &voidptr, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_zero_slot(n_gdp, sid, conv_q_bytes, conv_k_bytes, conv_v_bytes,
			ssm_bytes, dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs, stream)
	} $else {
		return -1
	}
}

pub fn nc_gdp_copy_slot(n_gdp i32, sid i32, conv_q_bytes u64, conv_k_bytes u64, conv_v_bytes u64, ssm_bytes u64, dst_conv_q_ptrs &voidptr, dst_conv_k_ptrs &voidptr, dst_conv_v_ptrs &voidptr, dst_ssm_ptrs &voidptr, src_conv_q_ptrs &voidptr, src_conv_k_ptrs &voidptr, src_conv_v_ptrs &voidptr, src_ssm_ptrs &voidptr, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_copy_slot(n_gdp, sid, conv_q_bytes, conv_k_bytes, conv_v_bytes,
			ssm_bytes, dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs,
			src_conv_q_ptrs, src_conv_k_ptrs, src_conv_v_ptrs, src_ssm_ptrs, stream)
	} $else {
		return -1
	}
}
