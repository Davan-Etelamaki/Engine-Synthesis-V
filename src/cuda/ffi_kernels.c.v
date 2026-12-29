module cuda

import contracts

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/common.h>
#include <es_kernels/draft.h>
#include <es_kernels/eg2.h>
#include <es_kernels/gdn.h>
#include <es_kernels/gemv.h>
#include <es_kernels/gr_mix.h>
#include <es_kernels/kv_attn.h>
#include <es_kernels/kv_cache.h>
#include <es_kernels/moe.h>
#include <es_kernels/ops.h>

// Kernel ABI wrappers
pub fn gemv_exl3_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream Stream) int {
	return C.es_gemv_exl3_had(x, trellis, suh, svh, work_x, y, rows, k_dim, n_dim, bits_per_weight, codebook_id, stream)
}

pub fn gemv_exl3_had_banded(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, full_n_dim i32, band0_end i32, band1_start i32, band1_end i32, bits_per_weight i32, codebook_id i32, x_is_bf16 i32, stream Stream) ! {
	rc := C.es_gemv_exl3_had_banded(x, trellis, suh, svh, work_x, y, rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, bits_per_weight, codebook_id, x_is_bf16, stream)
	if rc != 0 {
		return error('es_gemv_exl3_had_banded failed: rc=${rc}')
	}
}

pub fn gemv_exl3_had_f16_scratch(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, w_f16_scratch voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream Stream) int {
	return C.es_gemv_exl3_had_f16_scratch(x, trellis, suh, svh, work_x, w_f16_scratch, y, rows, k_dim, n_dim, bits_per_weight, codebook_id, stream)
}

pub fn gemv_nvfp4(x voidptr, w_packed voidptr, w_scales_e4m3 voidptr, global_scale f32, y voidptr, rows i32, k_dim i32, n_dim i32, stream Stream) int {
	return C.es_gemv_nvfp4(x, w_packed, w_scales_e4m3, global_scale, y, rows, k_dim, n_dim, stream)
}

// Dense 16-bit GEMV (generic run_linear leg): y = x @ W^T, W row-major [n,k],
// no scales, fp32 accumulation. dtype 0 = f16 device storage (staging converts
// BF16 sources to f16 bits); dtype 1 = native bf16, reserved (ES_ERR_UNSUPPORTED).
pub fn gemv_dense(x voidptr, w voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, dtype i32, stream Stream) int {
	return C.es_gemv_dense(x, w, y, rows, k_dim, n_dim, dtype, stream)
}

pub fn sealkv_seal_page(sealkv_fp16 voidptr, page_fp16_slot &i32, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, num_pages i32, page_size i32, num_kv_heads i32, head_dim i32, d_page_ids &i32, stream Stream) int {
	return C.es_sealkv_seal_page(sealkv_fp16, page_fp16_slot, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, num_pages, page_size, num_kv_heads, head_dim, d_page_ids, stream)
}

pub fn nvfp4_paged_attn_decode(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, stream)
}

pub fn nvfp4_mirror_page(k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, desc &EsGraphDesc, page_idx i32, phys i32, slot i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_nvfp4_mirror_page(k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, desc, page_idx, phys, slot, num_kv_heads, head_dim, page_size, stream)
}

pub fn nvfp4_paged_attn_prefill(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, out voidptr, total_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream Stream) int {
	return C.es_nvfp4_paged_attn_prefill(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, stream)
}

// gdn_step_v2 wraps the GDN ABI v2 kernel (Phase-1 item 4). See es_kernels/gdn.h
// es_gdn_step_v2 for the binding argument and state-layout contract.
pub fn gdn_step_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_v2(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn gdn_step_v2_f16state(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_v2_f16state(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn gdn_state_pack_bf16(ssm_f32 voidptr, ssm_bf16 voidptr, numel i64, stream Stream) int {
	return C.es_gdn_state_pack_bf16(ssm_f32, ssm_bf16, numel, stream)
}

pub fn gdn_state_unpack_bf16(ssm_bf16 voidptr, ssm_f32 voidptr, numel i64, stream Stream) int {
	return C.es_gdn_state_unpack_bf16(ssm_bf16, ssm_f32, numel, stream)
}

pub fn set_l2_persist_window(base_ptr voidptr, num_bytes u64, hit_ratio f32, stream Stream) int {
	return C.es_set_l2_persist_window(base_ptr, num_bytes, hit_ratio, stream)
}

pub fn reset_l2_persist_window(stream Stream) int {
	return C.es_reset_l2_persist_window(stream)
}

pub fn moe_route_and_gemv(hidden voidptr, router_logits voidptr, expert_weights voidptr, out voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream Stream) int {
	return C.es_moe_route_and_gemv(hidden, router_logits, expert_weights, out, rows, hidden_dim, num_experts, top_k, conf_prune_thresh, stream)
}

pub fn rmsnorm_f16(x voidptr, weight voidptr, residual voidptr, out voidptr, rows i32, hidden_dim i32, eps f32, add_residual i32, unit_offset i32, stream Stream) int {
	return C.es_rmsnorm_f16(x, weight, residual, out, rows, hidden_dim, eps, add_residual, unit_offset, stream)
}

pub fn rope_yarn_f16(q voidptr, k voidptr, d_positions &i32, rows i32, num_q_heads i32, num_kv_heads i32, head_dim i32, rotary_dim i32, base_theta f32, yarn_scale f32, yarn_attn_factor f32, beta_fast f32, beta_slow f32, orig_max_pos i32, stream Stream) int {
	return C.es_rope_yarn_f16(q, k, d_positions, rows, num_q_heads, num_kv_heads, head_dim, rotary_dim, base_theta, yarn_scale, yarn_attn_factor, beta_fast, beta_slow, orig_max_pos, stream)
}

pub fn swiglu_f16(gate voidptr, up voidptr, out voidptr, rows i32, inter_dim i32, stream Stream) int {
	return C.es_swiglu_f16(gate, up, out, rows, inter_dim, stream)
}

pub fn swiglu_ephemeral_patch_f16(gate voidptr, up voidptr, out voidptr, unit_indices &i32, scale_gate &f32, mix_up_to_gate &f32, scale_down &f32, rows i32, inter_dim i32, num_edits i32, stream Stream) int {
	return C.es_swiglu_ephemeral_patch_f16(gate, up, out, unit_indices, scale_gate, mix_up_to_gate, scale_down, rows, inter_dim, num_edits, stream)
}

pub fn kv_append_fp16(k_new voidptr, v_new voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_kv_append_fp16(k_new, v_new, sealkv_fp16, page_fp16_slot, desc, num_kv_heads, head_dim, page_size, stream)
}

pub fn kv_append_nvfp4(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_kv_append_nvfp4(k_new, v_new, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, desc, num_kv_heads, head_dim, page_size, stream)
}

pub fn sample_top_k_p(logits &f32, d_history &i32, d_hist_lens &i32, d_out_tokens &i32, d_out_logprobs &f32, bsz i32, vocab_size i32, history_stride i32, temperature f32, top_k i32, top_p f32, rep_penalty f32, freq_penalty f32, pres_penalty f32, rng_seed u64, stream Stream) int {
	return C.es_sample_top_k_p(logits, d_history, d_hist_lens, d_out_tokens, d_out_logprobs, bsz, vocab_size, history_stride, temperature, top_k, top_p, rep_penalty, freq_penalty, pres_penalty, rng_seed, stream)
}

pub fn apply_token_bitmask_f32(logits &f32, bitmask &u32, vocab_size i32, rows i32, stream Stream) int {
	return C.es_apply_token_bitmask_f32(logits, bitmask, vocab_size, rows, stream)
}

pub fn min_p_filter_f32(logits &f32, vocab_size i32, rows i32, min_p f32, inv_temp f32, stream Stream) int {
	return C.es_min_p_filter_f32(logits, vocab_size, rows, min_p, inv_temp, stream)
}

pub fn top_k_p_filter_f32(logits &f32, vocab_size i32, rows i32, temperature f32, top_k i32, top_p f32, stream Stream) int {
	return C.es_top_k_p_filter_f32(logits, vocab_size, rows, temperature, top_k, top_p, stream)
}

pub fn host_alloc_mapped(host_ptr &voidptr, dev_ptr &voidptr, bytes u64) int {
	if bytes > 0 {
		reserved := reserve_host_ram(bytes, 'cuda.host_alloc_mapped') or {
			return cuda_err_memory_allocation
		}
		defer {
			release_host_ram_reservation(reserved)
		}
		rc := C.es_host_alloc_mapped(host_ptr, dev_ptr, bytes)
		if rc == 0 && host_ptr != unsafe { nil } {
			unsafe {
				track_pinned_alloc(*host_ptr, bytes)
			}
		}
		return rc
	}
	return C.es_host_alloc_mapped(host_ptr, dev_ptr, bytes)
}

pub fn host_free_mapped(host_ptr voidptr) int {
	track_pinned_free(host_ptr)
	return C.es_host_free_mapped(host_ptr)
}

// host_query_mem_available reads Linux /proc/meminfo MemAvailable in bytes.
pub fn host_query_mem_available(out_bytes &u64) int {
	return C.es_host_query_mem_available(out_bytes)
}

// host_register_chunked pins a 2 MiB-aligned host buffer in 2 GiB chunks with transactional rollback.
pub fn host_register_chunked(host_ptr voidptr, bytes u64, flags u32, out_registered_chunks &u64) int {
	return C.es_host_register_chunked(host_ptr, bytes, flags, out_registered_chunks)
}

// host_unregister_chunked unregisters a region pinned by host_register_chunked.
pub fn host_unregister_chunked(host_ptr voidptr) int {
	return C.es_host_unregister_chunked(host_ptr)
}

// host_register_embed_uva maps a 2 MiB-aligned host embedding table for UVA access with rollback.
pub fn host_register_embed_uva(host_ptr voidptr, bytes u64, out_dev_ptr &voidptr) int {
	mut avail := u64(0)
	if C.es_host_query_mem_available(&avail) == 0 && avail > 0 && bytes > avail {
		return cuda_err_memory_allocation
	}
	return C.es_host_register_embed_uva(host_ptr, bytes, out_dev_ptr)
}

pub fn mtp_draft_step(hidden voidptr, tok_emb voidptr, proj_w voidptr, norm_w voidptr, lm_head_w voidptr, next_hidden_out voidptr, logits_out &f32, draft_tok_out &i32, bsz i32, hidden_dim i32, vocab_size i32, rms_eps f32, stream Stream) int {
	return C.es_mtp_draft_step(hidden, tok_emb, proj_w, norm_w, lm_head_w, next_hidden_out, logits_out, draft_tok_out, bsz, hidden_dim, vocab_size, rms_eps, stream)
}

pub fn embed_lookup_f16(d_token_ids &i32, embed_w voidptr, out voidptr, rows i32, hidden_dim i32, vocab_size i32, stream Stream) int {
	return C.es_embed_lookup_f16(d_token_ids, embed_w, out, rows, hidden_dim, vocab_size, stream)
}

pub fn residual_add_f16(dst voidptr, addend voidptr, elems i32, stream Stream) int {
	return C.es_residual_add_f16(dst, addend, elems, stream)
}

pub fn gate_scaled_residual_add_f16(dst voidptr, addend voidptr, gate_row &f32, rows i32, hidden_dim i32, stream Stream) int {
	return C.es_gate_scaled_residual_add_f16(dst, addend, gate_row, rows, hidden_dim, stream)
}

pub fn rmsnorm_per_head_f16(x voidptr, weight voidptr, rows i32, num_heads i32, head_dim i32, eps f32, unit_offset i32, stream Stream) int {
	return C.es_rmsnorm_per_head_f16(x, weight, rows, num_heads, head_dim, eps, unit_offset, stream)
}

pub fn rmsnorm_grouped_f32_f16(x voidptr, weight voidptr, out voidptr, rows_total i32, num_groups i32, group_dim i32, eps f32, unit_offset i32, stream Stream) int {
	return C.es_rmsnorm_grouped_f32_f16(x, weight, out, rows_total, num_groups, group_dim, eps, unit_offset, stream)
}

pub fn cast_f16_to_f32(src voidptr, dst &f32, elems i32, stream Stream) int {
	return C.es_cast_f16_to_f32(src, dst, elems, stream)
}

pub fn hc_expand_f32(x_f16 voidptr, streams_f32 &f32, rows i32, hidden_dim i32, hc_mult i32, stream Stream) int {
	return C.es_hc_expand_f32(x_f16, streams_f32, rows, hidden_dim, hc_mult, stream)
}

pub fn embed_hc_expand_f32(d_token_ids &i32, embed_w voidptr, streams_f32 &f32, rows i32, hidden_dim i32, vocab_size i32, hc_mult i32, stream Stream) int {
	return C.es_embed_hc_expand_f32(d_token_ids, embed_w, streams_f32, rows, hidden_dim, vocab_size, hc_mult, stream)
}

pub fn gr_mix_f32(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, inject_w voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_mix_f32(streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn quant_hc_int8_g128(w_f16 voidptr, w_i8 &i8, scales_f16 voidptr, rows i32, cols i32, stream Stream) int {
	return C.es_quant_hc_int8_g128(w_f16, w_i8, scales_f16, rows, cols, stream)
}

pub fn gr_mix_int8_f32(streams_f32 &f32, hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_mix_int8_f32(streams_f32, hc_norm_w, down_i8, down_sc, up_i8, up_sc, inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn gr_apply_f32(streams_f32 &f32, sub_f16 voidptr, post_w &f32, rows i32, hidden_dim i32, hc_mult i32, stream Stream) int {
	return C.es_gr_apply_f32(streams_f32, sub_f16, post_w, rows, hidden_dim, hc_mult, stream)
}

pub fn hc_collapse_f16(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, rms_eps f32, out_f16 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_hc_collapse_f16(streams_f32, hc_norm_w, down_w, up_w, rms_eps, out_f16, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn attn_sigmoid_gate_f16(q_interleaved voidptr, attn_in voidptr, attn_out voidptr, rows i32, num_q_heads i32, head_dim i32, stream Stream) int {
	return C.es_attn_sigmoid_gate_f16(q_interleaved, attn_in, attn_out, rows, num_q_heads, head_dim, stream)
}

pub fn gdn_gated_rmsnorm_f16(x_f16 voidptr, weight_f16 voidptr, z_f16 voidptr, out_f16 voidptr, rows i32, num_heads i32, head_dim i32, eps f32, unit_offset i32, is_sigmoid i32, stream Stream) int {
	return C.es_gdn_gated_rmsnorm_f16(x_f16, weight_f16, z_f16, out_f16, rows, num_heads, head_dim, eps, unit_offset, is_sigmoid, stream)
}

pub fn moe_topk_f32(hidden_f16 voidptr, gate_w_f16 voidptr, out_expert_ids &i32, out_weights &f32, out_shared_gate &f32, shared_gate_w_f16 voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream Stream) int {
	return C.es_moe_topk_f32(hidden_f16, gate_w_f16, out_expert_ids, out_weights, out_shared_gate, shared_gate_w_f16, rows, hidden_dim, num_experts, top_k, conf_prune_thresh, stream)
}

pub fn moe_experts_exl3_mixed(hidden_f16 voidptr, d_expert_ids &i32, d_weights &f32, d_gate_trellis &voidptr, d_gate_suh &voidptr, d_gate_svh &voidptr, d_up_trellis &voidptr, d_up_suh &voidptr, d_up_svh &voidptr, d_down_trellis &voidptr, d_down_suh &voidptr, d_down_svh &voidptr, scratch voidptr, out_f16 voidptr, rows i32, hidden_dim i32, inter_dim i32, top_k i32, gate_up_bpw i32, down_bpw i32, d_gate_bpw &u8, d_up_bpw &u8, d_down_bpw &u8, cb i32, stream Stream) int {
	return C.es_moe_experts_exl3_mixed(hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, scratch, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, cb, stream)
}

pub fn ple_inject_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream Stream) int {
	return C.es_ple_inject_f32(streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, conv_state, d_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream)
}

pub fn retro_attn_revise_f16(attn_out voidptr, delta_out voidptr, alpha_weights &f32, rows i32, num_heads i32, head_dim i32, stream Stream) int {
	return C.es_retro_attn_revise_f16(attn_out, delta_out, alpha_weights, rows, num_heads, head_dim, stream)
}

pub fn compute_srh_head_scores_f32(q voidptr, k_sink voidptr, head_scores &f32, num_q_heads i32, num_kv_heads i32, head_dim i32, stream Stream) int {
	return C.es_compute_srh_head_scores_f32(q, k_sink, head_scores, num_q_heads, num_kv_heads, head_dim, stream)
}

pub fn photon_chunk_compress_f16(k_fine voidptr, v_fine voidptr, k_coarse voidptr, v_coarse voidptr, num_chunks i32, chunk_size i32, num_kv_heads i32, head_dim i32, stream Stream) int {
	return C.es_photon_chunk_compress_f16(k_fine, v_fine, k_coarse, v_coarse, num_chunks, chunk_size, num_kv_heads, head_dim, stream)
}

pub fn photon_hier_attn_decode_f16(q voidptr, k_fine voidptr, v_fine voidptr, k_coarse voidptr, v_coarse voidptr, out voidptr, rows i32, fine_len i32, coarse_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream Stream) int {
	return C.es_photon_hier_attn_decode_f16(q, k_fine, v_fine, k_coarse, v_coarse, out, rows, fine_len, coarse_len, num_q_heads, num_kv_heads, head_dim, sm_scale, stream)
}

pub fn photon_compress_streams_f32(streams_in &f32, streams_out &f32, rows_in i32, tail_keep i32, stride i32, hidden_dim i32, hc_mult i32, stream Stream) int {
	return C.es_photon_compress_streams_f32(streams_in, streams_out, rows_in, tail_keep, stride, hidden_dim, hc_mult, stream)
}

pub fn deinterleave_q_gate_f16(q_gate_interleaved voidptr, q_out voidptr, gate_out voidptr, rows i32, num_q_heads i32, head_dim i32, stream Stream) int {
	return C.es_deinterleave_q_gate_f16(q_gate_interleaved, q_out, gate_out, rows, num_q_heads, head_dim, stream)
}

pub fn quantize_gr_up_repack_i8(src_f16 voidptr, dst_i8 voidptr, dst_scales_f16 voidptr, hc_mult i32, hidden_dim i32, lowrank i32, stream Stream) int {
	return C.es_quantize_gr_up_repack_i8(src_f16, dst_i8, dst_scales_f16, hc_mult, hidden_dim, lowrank, stream)
}

pub fn ple_prealloc_verify(max_rows i32, hc_hidden i32, stream Stream) int {
	return C.es_ple_prealloc_verify(max_rows, hc_hidden, stream)
}

pub fn ple_inject_verify_batch_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, bsz i32, rows_per_seq i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream Stream) int {
	return C.es_ple_inject_verify_batch_f32(streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, conv_state, d_slots, bsz, rows_per_seq, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream)
}

pub fn ple_commit_verify_offset_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, keep_n i32, conv_win i32, hc_hidden i32, row_offset i32, stream Stream) int {
	return C.es_ple_commit_verify_offset_f32(conv_state_dev, stage_conv_state_dev, keep_n, conv_win, hc_hidden, row_offset, stream)
}

pub fn ple_inject_verify_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream Stream) int {
	return C.es_ple_inject_verify_f32(streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, conv_state, d_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream)
}

pub fn ple_commit_verify_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, keep_n i32, conv_win i32, hc_hidden i32, stream Stream) int {
	return C.es_ple_commit_verify_f32(conv_state_dev, stage_conv_state_dev, keep_n, conv_win, hc_hidden, stream)
}

pub fn cast_bf16_to_f16(src_bf16 voidptr, dst_f16 voidptr, n i64, stream Stream) int {
	return C.es_cast_bf16_to_f16(src_bf16, dst_f16, n, stream)
}

pub fn ple_ngram_gather_f16(d_token_ids &i32, d_slots &i32, d_slot_tok_hist &i32, table_bf16_dev voidptr, d_head_offsets &i64, d_head_vocab_sizes &i64, d_layer_multipliers &i64, out_f16 voidptr, rows i32, ngram_size i32, heads_per_ngram i32, num_heads i32, head_dim i32, total_rows i64, eos_token_id i64, update_hist i32, stream Stream) int {
	return C.es_ple_ngram_gather_f16(d_token_ids, d_slots, d_slot_tok_hist, table_bf16_dev, d_head_offsets,
		d_head_vocab_sizes, d_layer_multipliers, out_f16, rows, ngram_size, heads_per_ngram, num_heads,
		head_dim, total_rows, eos_token_id, update_hist, stream)
}

pub fn gdn_proj_keep_capture_batch_v2(qkv voidptr, a_proj voidptr, b_proj voidptr, base_conv_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, d_slots &i32, slot i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, layer_idx i32, stream Stream) int {
	return C.es_gdn_proj_keep_capture_batch_v2(qkv, a_proj, b_proj, base_conv_state, keep_qkv, keep_a, keep_b, conv_hist_init, d_slots, slot, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, layer_idx, stream)
}

pub fn gdn_proj_keep_capture_v2(qkv voidptr, a_proj voidptr, b_proj voidptr, base_conv_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, d_slots &i32, slot i32, rows i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, layer_idx i32, stream Stream) int {
	return C.es_gdn_proj_keep_capture_v2(qkv, a_proj, b_proj, base_conv_state, keep_qkv, keep_a, keep_b, conv_hist_init, d_slots, slot, rows, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, layer_idx, stream)
}

pub fn gdn_step_proj_keep_batch_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, spare_conv_state voidptr, spare_ssm_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream Stream) int {
	return C.es_gdn_step_proj_keep_batch_v2(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, spare_conv_state, spare_ssm_state, keep_qkv, keep_a, keep_b, conv_hist_init, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, state_is_f16, stream)
}

pub fn gdn_step_proj_keep_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, spare_conv_state voidptr, spare_ssm_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, rows i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream Stream) int {
	return C.es_gdn_step_proj_keep_v2(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, spare_conv_state, spare_ssm_state, keep_qkv, keep_a, keep_b, conv_hist_init, a_proj, b_proj, a_log, dt_bias, d_slots, out, rows, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, state_is_f16, stream)
}

pub fn gdn_proj_replay_v2(keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, d_slots &i32, slot i32, keep i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream Stream) int {
	return C.es_gdn_proj_replay_v2(keep_qkv, keep_a, keep_b, conv_hist_init, conv_w, conv_b, a_log, dt_bias, base_conv_state, base_ssm_state, d_slots, slot, keep, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, state_is_f16, stream)
}

pub fn gdn_step_v2_ckpt(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream Stream) int {
	return C.es_gdn_step_v2_ckpt(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, step_conv_stride_elems, step_ssm_stride_elems, stream)
}

pub fn gdn_step_v2_f16state_ckpt(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream Stream) int {
	return C.es_gdn_step_v2_f16state_ckpt(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, step_conv_stride_elems, step_ssm_stride_elems, stream)
}

pub fn moe_prealloc_workspace(max_rows i32, hidden_dim i32, top_k i32, stream Stream) int {
	return C.es_moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream)
}

pub fn gemv_exl3_had_dual(x_f16 voidptr, trellis_a voidptr, suh_a voidptr, svh_a voidptr, y_a_f16 voidptr, n_a i32, bpw_a i32, trellis_b voidptr, suh_b voidptr, svh_b voidptr, y_b_f16 voidptr, n_b i32, bpw_b i32, rows i32, k i32, cb i32, stream Stream) int {
	return C.es_gemv_exl3_had_dual(x_f16, trellis_a, suh_a, svh_a, y_a_f16, n_a, bpw_a, trellis_b, suh_b, svh_b, y_b_f16, n_b, bpw_b, rows, k, cb, stream)
}

pub fn gemv_exl3_had_dual_ab(x_f16 voidptr, trellis_a voidptr, suh_a voidptr, svh_a voidptr, y_a_f16 voidptr, n_a i32, bpw_a i32, trellis_b voidptr, suh_b voidptr, svh_b voidptr, y_b_f16 voidptr, n_b i32, bpw_b i32, w_da_f16 voidptr, y_da_f16 voidptr, n_da i32, w_db_f16 voidptr, y_db_f16 voidptr, n_db i32, rows i32, k i32, cb i32, stream Stream) int {
	return C.es_gemv_exl3_had_dual_ab(x_f16, trellis_a, suh_a, svh_a, y_a_f16, n_a, bpw_a, trellis_b, suh_b, svh_b, y_b_f16, n_b, bpw_b, w_da_f16, y_da_f16, n_da, w_db_f16, y_db_f16, n_db, rows, k, cb, stream)
}

pub fn gemv_dense_dual(x_f16 voidptr, w_a_f16 voidptr, y_a_f16 voidptr, n_a i32, w_b_f16 voidptr, y_b_f16 voidptr, n_b i32, rows i32, k i32, stream Stream) int {
	return C.es_gemv_dense_dual(x_f16, w_a_f16, y_a_f16, n_a, w_b_f16, y_b_f16, n_b, rows, k, stream)
}

pub fn gemv_exl3_had_qkv_deinterleave(x_f16 voidptr, q_trellis voidptr, q_suh voidptr, q_svh voidptr, q_out_f16 voidptr, gate_out_f16 voidptr, q_n i32, q_bpw i32, head_dim i32, k_trellis voidptr, k_suh voidptr, k_svh voidptr, k_out_f16 voidptr, k_n i32, k_bpw i32, v_trellis voidptr, v_suh voidptr, v_svh voidptr, v_out_f16 voidptr, v_n i32, v_bpw i32, rows i32, k i32, cb i32, stream Stream) int {
	return C.es_gemv_exl3_had_qkv_deinterleave(x_f16, q_trellis, q_suh, q_svh, q_out_f16, gate_out_f16, q_n, q_bpw, head_dim, k_trellis, k_suh, k_svh, k_out_f16, k_n, k_bpw, v_trellis, v_suh, v_svh, v_out_f16, v_n, v_bpw, rows, k, cb, stream)
}

pub fn gemv_exl3_argmax_f16(x_f16 voidptr, trellis voidptr, suh voidptr, svh voidptr, d_out_tok &i32, k i32, n i32, bpw i32, cb i32, d_hot_blocks &u16, num_hot_blocks i32, stream Stream) int {
	return C.es_gemv_exl3_argmax_f16(x_f16, trellis, suh, svh, d_out_tok, k, n, bpw, cb, d_hot_blocks, num_hot_blocks, stream)
}

pub fn moe_topk_with_shared_f32(hidden_f16 voidptr, router_w_f16 voidptr, shared_gate_w_f16 voidptr, out_expert_ids &i32, out_weights &f32, out_shared_gate &f32, rows i32, hidden_dim i32, num_experts i32, top_k i32, norm_topk_prob i32, stream Stream) int {
	return C.es_moe_topk_with_shared_f32(hidden_f16, router_w_f16, shared_gate_w_f16, out_expert_ids, out_weights, out_shared_gate, rows, hidden_dim, num_experts, top_k, norm_topk_prob, stream)
}

pub fn attn_sigmoid_gate_suh_had_f16(attn_f16 voidptr, gate_f16 voidptr, suh_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, stream Stream) int {
	return C.es_attn_sigmoid_gate_suh_had_f16(attn_f16, gate_f16, suh_f16, out_f16, rows, hidden_dim, stream)
}

pub fn gdn_gated_rmsnorm_suh_had_v2_f16(y_f16 voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_f16 voidptr, rows i32, num_heads i32, head_dim i32, eps f32, is_sigmoid i32, stream Stream) int {
	return C.es_gdn_gated_rmsnorm_suh_had_v2_f16(y_f16, z_f16, norm_w_f16, suh_f16, out_f16, rows, num_heads, head_dim, eps, is_sigmoid, stream)
}

pub fn gr_apply_and_norm_quant_int8_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, rms_eps f32, rows i32, hidden_dim i32, hc_mult i32, stream Stream) int {
	return C.es_gr_apply_and_norm_quant_int8_f32(streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, rms_eps, rows, hidden_dim, hc_mult, stream)
}

pub fn gr_mix_int8_prenorm_f32(streams_f32 &f32, hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_mix_int8_prenorm_f32(streams_f32, hc_norm_w, down_i8, down_sc, up_i8, up_sc, inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn gr_apply_and_norm_prefill_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, rms_eps f32, rows i32, hidden_dim i32, hc_mult i32, stream Stream) int {
	return C.es_gr_apply_and_norm_prefill_f32(streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, rms_eps, rows, hidden_dim, hc_mult, stream)
}

pub fn gr_mix_prenorm_f32(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, inject_w voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_mix_prenorm_f32(streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn ple_inject_slot_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, slot i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream Stream) int {
	return C.es_ple_inject_slot_f32(streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, conv_state, slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream)
}

pub fn ple_inject_verify_slot_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, slot i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream Stream) int {
	return C.es_ple_inject_verify_slot_f32(streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, conv_state, slot, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream)
}

pub fn gdn_commit_step_all(base_conv voidptr, base_ssm voidptr, stage_conv voidptr, stage_ssm voidptr, step_idx i32, target_slot i32, max_slots i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, conv_elems_per_slot i64, ssm_elems_per_slot i64, num_layers i32, stream Stream) int {
	return C.es_gdn_commit_step_all(base_conv, base_ssm, stage_conv, stage_ssm, step_idx, target_slot, max_slots, step_conv_stride_elems, step_ssm_stride_elems, conv_elems_per_slot, ssm_elems_per_slot, num_layers, stream)
}

pub fn gdn_commit_step_all_f16state(base_conv voidptr, base_ssm voidptr, stage_conv voidptr, stage_ssm voidptr, step_idx i32, target_slot i32, max_slots i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, conv_elems_per_slot i64, ssm_elems_per_slot i64, num_layers i32, stream Stream) int {
	return C.es_gdn_commit_step_all_f16state(base_conv, base_ssm, stage_conv, stage_ssm, step_idx, target_slot, max_slots, step_conv_stride_elems, step_ssm_stride_elems, conv_elems_per_slot, ssm_elems_per_slot, num_layers, stream)
}

pub fn qk_norm_rope_kv_append_v3(q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, q_norm_w voidptr, k_norm_w voidptr, d_positions &i32, d_block_table &i32, d_page_fp16_slot &i32, max_blocks i32, k_nvfp4 voidptr, k_scales voidptr, v_nvfp4 voidptr, v_scales voidptr, k_fp16_ring voidptr, v_fp16_ring voidptr, k_mean_fp16 voidptr, rows i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, tail_pages i32, rotary_dim i32, theta f32, yarn_factor f32, yarn_mscale f32, orig_max f32, eps f32, unit_offset i32, k_pooled_minmax voidptr, d_slots &i32, qsa_max_blocks i32, stream Stream) int {
	return C.es_qk_norm_rope_kv_append_v3(q_f16, k_f16, v_f16, q_norm_w, k_norm_w, d_positions, d_block_table, d_page_fp16_slot, max_blocks, k_nvfp4, k_scales, v_nvfp4, v_scales, k_fp16_ring, v_fp16_ring, k_mean_fp16, rows, num_q_heads, num_kv_heads, head_dim, page_size, tail_pages, rotary_dim, theta, yarn_factor, yarn_mscale, orig_max, eps, unit_offset, k_pooled_minmax, d_slots, qsa_max_blocks, stream)
}

pub fn nvfp4_paged_attn_wide_verify(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, local_tail_pages i32, rows i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_wide_verify(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, local_tail_pages, rows, stream)
}

pub fn nvfp4_paged_attn_wide_verify_gated(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, local_tail_pages i32, rows i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_wide_verify_gated(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, gate_buf, o_suh, out_had, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, local_tail_pages, rows, stream)
}

pub fn nvfp4_paged_attn_decode_mr_ex(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, prefer_shared_kv i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode_mr_ex(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, rows, prefer_shared_kv, stream)
}

pub fn nvfp4_paged_attn_decode_mr_gated(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, prefer_shared_kv i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode_mr_gated(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, gate_buf, o_suh, out_had, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, rows, prefer_shared_kv, stream)
}

pub fn flash_attn_prefill_flat_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, stream Stream) int {
	return C.es_flash_attn_prefill_flat_f16(q_f16, k_flat_f16, v_flat_f16, out_f16, q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset, stream)
}

pub fn nvfp4_paged_attn_decode_gated_suh_had(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode_gated_suh_had(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, gate_buf, o_suh, out_had, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, stream)
}

pub fn gdn_v2_prewarm_scratch(stream Stream) int {
	return C.es_gdn_v2_prewarm_scratch(stream)
}

pub fn sealkv_prewarm_scratch(stream Stream) int {
	return C.es_sealkv_prewarm_scratch(stream)
}

pub fn gr_mix_prewarm_scratch(stream Stream) int {
	return C.es_gr_mix_prewarm_scratch(stream)
}

pub fn gdn_step_v2_f16state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_v2_f16state_fused_norm_had(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out_y_scratch, z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn gdn_step_v2_f16state_ckpt_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream Stream) int {
	return C.es_gdn_step_v2_f16state_ckpt_fused_norm_had(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out_y_scratch, z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, step_conv_stride_elems, step_ssm_stride_elems, stream)
}

pub fn gdn_step_v2_int8state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_i8 voidptr, base_ssm_scales voidptr, base_ssm_err_i4 voidptr, stage_conv_state voidptr, stage_ssm_i8 voidptr, stage_ssm_scales voidptr, stage_ssm_err_i4 voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_v2_int8state_fused_norm_had(qkv, conv_w, conv_b, base_conv_state, base_ssm_i8, base_ssm_scales, base_ssm_err_i4, stage_conv_state, stage_ssm_i8, stage_ssm_scales, stage_ssm_err_i4, a_proj, b_proj, a_log, dt_bias, d_slots, out_y_scratch, z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn gr_apply_down_up_int8_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_apply_down_up_int8_f32(streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, down_i8, down_sc, up_i8, up_sc, inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn gdn_deltalog_step_f16state(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out voidptr, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream Stream) int {
	return C.es_gdn_deltalog_step_f16state(qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias, base_conv_state, base_ssm_state, conv_ring, deltalog_k, deltalog_delta, deltalog_g, d_log_len, d_slots, d_parent_idx, out, bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream)
}

pub fn gdn_deltalog_step_f16state_fused_norm_had(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream Stream) int {
	return C.es_gdn_deltalog_step_f16state_fused_norm_had(qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias, base_conv_state, base_ssm_state, conv_ring, deltalog_k, deltalog_delta, deltalog_g, d_log_len, d_slots, d_parent_idx, out_y_scratch, z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid, bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream)
}

pub fn gdn_deltalog_step_f32(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out voidptr, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream Stream) int {
	return C.es_gdn_deltalog_step_f32(qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias, base_conv_state, base_ssm_state, conv_ring, deltalog_k, deltalog_delta, deltalog_g, d_log_len, d_slots, d_parent_idx, out, bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream)
}

pub fn gdn_deltalog_flush_all_f16state(base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, target_slot i32, max_slots i32, num_gdn_layers i32, kh i32, vh i32, dk i32, dv i32, window_w i32, stream Stream) int {
	return C.es_gdn_deltalog_flush_all_f16state(base_conv_state, base_ssm_state, conv_ring, deltalog_k, deltalog_delta, deltalog_g, d_log_len, target_slot, max_slots, num_gdn_layers, kh, vh, dk, dv, window_w, stream)
}

pub fn gdn_deltalog_flush_all_f32(base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, target_slot i32, max_slots i32, num_gdn_layers i32, kh i32, vh i32, dk i32, dv i32, window_w i32, stream Stream) int {
	return C.es_gdn_deltalog_flush_all_f32(base_conv_state, base_ssm_state, conv_ring, deltalog_k, deltalog_delta, deltalog_g, d_log_len, target_slot, max_slots, num_gdn_layers, kh, vh, dk, dv, window_w, stream)
}

pub fn mtp_build_block_prototypes_exl3_f16(trellis voidptr, suh voidptr, svh voidptr, block_proto_f16 voidptr, k i32, n i32, bpw i32, cb i32, stream Stream) int {
	return C.es_mtp_build_block_prototypes_exl3_f16(trellis, suh, svh, block_proto_f16, k, n, bpw, cb, stream)
}

pub fn mtp_select_hot_blocks_f16(x_f16 voidptr, block_proto_f16 voidptr, pinned_blocks &u16, num_pinned i32, out_hot_blocks &u16, num_hot_blocks i32, nb i32, hidden_dim i32, stream Stream) int {
	return C.es_mtp_select_hot_blocks_f16(x_f16, block_proto_f16, pinned_blocks, num_pinned, out_hot_blocks, num_hot_blocks, nb, hidden_dim, stream)
}

pub fn nvfp4_dequant_kv_layer_f16_kvarn(k_nvfp4 voidptr, k_scales voidptr, k_mean_fp16 voidptr, k_std_fp16 voidptr, v_nvfp4 voidptr, v_scales voidptr, k_fp16_ring voidptr, v_fp16_ring voidptr, d_block_table &i32, d_page_fp16_slot &i32, k_flat_f16 voidptr, v_flat_f16 voidptr, kv_len i32, num_kv_heads i32, head_dim i32, page_size i32, tail_pages i32, stream Stream) int {
	return C.es_nvfp4_dequant_kv_layer_f16_kvarn(k_nvfp4, k_scales, k_mean_fp16, k_std_fp16, v_nvfp4, v_scales, k_fp16_ring, v_fp16_ring, d_block_table, d_page_fp16_slot, k_flat_f16, v_flat_f16, kv_len, num_kv_heads, head_dim, page_size, tail_pages, stream)
}

pub fn set_prefill_nvfp4_enabled(enabled int) {
	C.es_set_prefill_nvfp4_enabled(i32(enabled))
}

pub fn get_prefill_nvfp4_enabled() int {
	return int(C.es_get_prefill_nvfp4_enabled())
}

pub fn moe_spec_budget_f32(expert_ids &i32, expert_weights &f32, rows i32, stride i32, top_k i32, num_experts i32, budget_b i32, root_stride i32, stream Stream) int {
	return C.es_moe_spec_budget_f32(expert_ids, expert_weights, rows, stride, top_k, num_experts, budget_b, root_stride, stream)
}

pub fn nvfp4_paged_attn_decode_tree(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, d_tree_mask &u16, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode_tree(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, rows, d_tree_mask, stream)
}

pub fn kv_compact_accepted_path(k_nvfp4 voidptr, k_scales_e4m3 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, d_block_table &i32, d_accept_path &i32, base_kv i32, keep_n i32, kv_num_layers i32, layer_k_stride i64, layer_ks_stride i64, layer_v_stride i64, layer_vs_stride i64, layer_sk_stride i64, max_seq_pages i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_kv_compact_accepted_path(k_nvfp4, k_scales_e4m3, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, d_block_table, d_accept_path, base_kv, keep_n, kv_num_layers, layer_k_stride, layer_ks_stride, layer_v_stride, layer_vs_stride, layer_sk_stride, max_seq_pages, num_kv_heads, head_dim, page_size, stream)
}

pub fn ple_inject_verify_tree_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, d_parent_idx &i32, stream Stream) int {
	return C.es_ple_inject_verify_tree_f32(streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, conv_state, d_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, d_parent_idx, stream)
}

pub fn ple_commit_verify_path_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, d_accept_path &i32, keep_n i32, conv_win i32, hc_hidden i32, stream Stream) int {
	return C.es_ple_commit_verify_path_f32(conv_state_dev, stage_conv_state_dev, d_accept_path, keep_n, conv_win, hc_hidden, stream)
}

pub fn flash_attn_prefill_triangle_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, sink_tokens i32, window_tokens i32, last_full_tokens i32, stream Stream) int {
	return C.es_flash_attn_prefill_triangle_f16(q_f16, k_flat_f16, v_flat_f16, out_f16, q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset, sink_tokens, window_tokens, last_full_tokens, stream)
}

pub fn flash_attn_prefill_scored_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, d_block_scores &f32, stream Stream) int {
	return C.es_flash_attn_prefill_scored_f16(q_f16, k_flat_f16, v_flat_f16, out_f16, q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset, d_block_scores, stream)
}

pub fn uniprefill_select_and_compact_f32(d_block_scores &f32, streams_f32 &f32, d_positions &i32, h_out_kept_rows &i32, rows i32, hidden_dim i32, hc_mult i32, block_size i32, sink_blocks i32, tail_blocks i32, keep_ratio f32, stream Stream) int {
	return C.es_uniprefill_select_and_compact_f32(d_block_scores, streams_f32, d_positions, h_out_kept_rows, rows, hidden_dim, hc_mult, block_size, sink_blocks, tail_blocks, keep_ratio, stream)
}

pub fn kv_append_nvfp4_indexed(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &EsGraphDesc, d_positions &i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_kv_append_nvfp4_indexed(k_new, v_new, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, desc, d_positions, num_kv_heads, head_dim, page_size, stream)
}

pub fn gdn_state_quant_i8(ssm_f32 &f32, ssm_i8 &i8, ssm_scales &f32, num_rows i64, dv i32, stream Stream) int {
	return C.es_gdn_state_quant_i8(ssm_f32, ssm_i8, ssm_scales, num_rows, dv, stream)
}

pub fn gdn_state_dequant_i8(ssm_i8 &i8, ssm_scales &f32, ssm_f32 &f32, num_rows i64, dv i32, stream Stream) int {
	return C.es_gdn_state_dequant_i8(ssm_i8, ssm_scales, ssm_f32, num_rows, dv, stream)
}

pub fn gdn_step_v2_int8state(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_i8 &i8, base_ssm_scales &f32, stage_conv_state voidptr, stage_ssm_i8 &i8, stage_ssm_scales &f32, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_v2_int8state(qkv, conv_w, conv_b, base_conv_state, base_ssm_i8, base_ssm_scales, stage_conv_state, stage_ssm_i8, stage_ssm_scales, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn build_draft_lm_head_32k_exl3(trellis voidptr, suh voidptr, svh voidptr, out_w_i8 &i8, out_scales_f16 voidptr, out_token_ids &i32, k i32, n i32, bpw i32, cb i32, draft_vocab_n i32, stream Stream) int {
	return C.es_build_draft_lm_head_32k_exl3(trellis, suh, svh, out_w_i8, out_scales_f16, out_token_ids, k, n, bpw, cb, draft_vocab_n, stream)
}

pub fn draft_lm_head_32k_argmax_v2(x_f16 voidptr, draft_w_i8 &i8, draft_scales_f16 voidptr, draft_token_ids &i32, draft_vocab_n i32, full_trellis voidptr, full_suh voidptr, full_svh voidptr, d_supp_blocks &i32, d_num_supp_blocks &i32, k i32, n i32, bpw i32, cb i32, d_out_token &i32, stream Stream) int {
	return C.es_draft_lm_head_32k_argmax_v2(x_f16, draft_w_i8, draft_scales_f16, draft_token_ids, draft_vocab_n, full_trellis, full_suh, full_svh, d_supp_blocks, d_num_supp_blocks, k, n, bpw, cb, d_out_token, stream)
}

pub fn build_lm_head_screen_4bit_exl3(trellis voidptr, suh voidptr, svh voidptr, out_hi_nibbles &u8, out_scales_f16 voidptr, k i32, n i32, bpw i32, cb i32, stream Stream) int {
	return C.es_build_lm_head_screen_4bit_exl3(trellis, suh, svh, out_hi_nibbles, out_scales_f16, k, n, bpw, cb, stream)
}

pub fn lm_head_screen_argmax_f16(x_f16 voidptr, hi_nibbles &u8, scales_f16 voidptr, full_trellis voidptr, full_suh voidptr, full_svh voidptr, k i32, n i32, bpw i32, cb i32, d_out_token &i32, stream Stream) int {
	return C.es_lm_head_screen_argmax_f16(x_f16, hi_nibbles, scales_f16, full_trellis, full_suh, full_svh, k, n, bpw, cb, d_out_token, stream)
}

pub fn lm_head_screen_argmax_f16_rows(x_f16 voidptr, hi_nibbles &u8, scales_f16 voidptr, full_trellis voidptr, full_suh voidptr, full_svh voidptr, rows i32, k i32, n i32, bpw i32, cb i32, d_out_tokens &i32, stream Stream) int {
	return C.es_lm_head_screen_argmax_f16_rows(x_f16, hi_nibbles, scales_f16, full_trellis, full_suh, full_svh, rows, k, n, bpw, cb, d_out_tokens, stream)
}

pub fn set_moe_ballot_verify_enabled(enabled int) {
	C.es_set_moe_ballot_verify_enabled(i32(enabled))
}

pub fn get_moe_ballot_verify_enabled() int {
	return int(C.es_get_moe_ballot_verify_enabled())
}

pub fn sample_top_k_p_raw_f16(logits_f16 voidptr, vocab_size i32, temperature f32, top_k i32, top_p f32, rng_seed u64, d_out_token &i32, stream Stream) int {
	return C.es_sample_top_k_p_raw_f16(logits_f16, vocab_size, temperature, top_k, top_p, rng_seed, d_out_token, stream)
}

pub fn argmax_f16_rows(logits_f16 voidptr, d_out_tokens &i32, rows i32, vocab_size i32, stream Stream) int {
	return C.es_argmax_f16_rows(logits_f16, d_out_tokens, rows, vocab_size, stream)
}

pub fn qsa_stage_and_pool_v2(k_new voidptr, k_pooled_minmax voidptr, d_seqlens &i32, d_slots &i32, bsz i32, new_tokens i32, max_blocks i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_qsa_stage_and_pool_v2(k_new, k_pooled_minmax, d_seqlens, d_slots, bsz, new_tokens, max_blocks, num_kv_heads, head_dim, page_size, stream)
}

pub fn qsa_repool_nvfp4_f16(k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, d_block_table &i32, k_pooled_minmax voidptr, slot i32, seq_len i32, max_blocks i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_qsa_repool_nvfp4_f16(k_nvfp4, k_scales_e4m3, k_mean_fp16, sealkv_fp16, page_fp16_slot, d_block_table, k_pooled_minmax, slot, seq_len, max_blocks, num_kv_heads, head_dim, page_size, stream)
}

pub fn qsa_topk_v3(q_f16 voidptr, k_minmax_f16 voidptr, d_seqlens &i32, d_slots &i32, d_topk_indices &i32, bsz i32, max_blocks i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, topk_n i32, stream Stream) int {
	return C.es_qsa_topk_v3(q_f16, k_minmax_f16, d_seqlens, d_slots, d_topk_indices, bsz, max_blocks, num_q_heads, num_kv_heads, head_dim, page_size, topk_n, stream)
}

pub fn photon_tail_append_f16(k_new voidptr, v_new voidptr, k_fine_ring voidptr, v_fine_ring voidptr, d_positions &i32, rows i32, tail_cap i32, num_kv_heads i32, head_dim i32, stream Stream) int {
	return C.es_photon_tail_append_f16(k_new, v_new, k_fine_ring, v_fine_ring, d_positions, rows, tail_cap, num_kv_heads, head_dim, stream)
}

pub fn photon_select_pages_f16(q_f16 voidptr, k_coarse_f16 voidptr, d_seqlens &i32, d_topk_pages &i32, coarse_len i32, chunk_size i32, page_size i32, num_q_heads i32, num_kv_heads i32, head_dim i32, topk_pages i32, stream Stream) int {
	return C.es_photon_select_pages_f16(q_f16, k_coarse_f16, d_seqlens, d_topk_pages, coarse_len, chunk_size, page_size, num_q_heads, num_kv_heads, head_dim, topk_pages, stream)
}

pub fn gdn_v2_pack_int8_ef_from_f16(ssm_f16 voidptr, ssm_i8 &i8, ssm_scales &f32, ssm_err_i4 &u8, num_rows i64, dv i32, stream Stream) int {
	return C.es_gdn_v2_pack_int8_ef_from_f16(ssm_f16, ssm_i8, ssm_scales, ssm_err_i4, num_rows, dv, stream)
}

pub fn gdn_v2_unpack_int8_ef_to_f16(ssm_i8 &i8, ssm_scales &f32, ssm_err_i4 &u8, ssm_f16 voidptr, num_rows i64, dv i32, stream Stream) int {
	return C.es_gdn_v2_unpack_int8_ef_to_f16(ssm_i8, ssm_scales, ssm_err_i4, ssm_f16, num_rows, dv, stream)
}

pub fn gdn_v2_decode_int8_ef_f16(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_i8 &i8, base_ssm_scales &f32, base_ssm_err_i4 &u8, stage_conv_state voidptr, stage_ssm_i8 &i8, stage_ssm_scales &f32, stage_ssm_err_i4 &u8, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_v2_decode_int8_ef_f16(qkv, conv_w, conv_b, base_conv_state, base_ssm_i8, base_ssm_scales, base_ssm_err_i4, stage_conv_state, stage_ssm_i8, stage_ssm_scales, stage_ssm_err_i4, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn gdn_suffix_replay_f16(q_anchors voidptr, k_anchors voidptr, v_anchors voidptr, alpha_anchors &f32, beta_anchors &f32, state_out_f16 voidptr, n_anchors int, nh_v int, nh_k int, dk int, dv int, stream Stream) int {
	return C.es_gdn_suffix_replay_f16(q_anchors, k_anchors, v_anchors, alpha_anchors, beta_anchors, state_out_f16, n_anchors, nh_v, nh_k, dk, dv, stream)
}

pub fn gdn_unwrite_track_delta_f16(u_buf_f32 voidptr, k_f16 voidptr, alpha f32, beta f32, nh_v int, nh_k int, dk int, rank int, stream Stream) int {
	return C.es_gdn_unwrite_track_delta_f16(u_buf_f32, k_f16, alpha, beta, nh_v, nh_k, dk, rank, stream)
}

pub fn gdn_unwrite_apply_f16(state_f16 voidptr, u_buf_f32 voidptr, v_buf_f32 voidptr, nh_v int, dk int, dv int, rank int, stream Stream) int {
	return C.es_gdn_unwrite_apply_f16(state_f16, u_buf_f32, v_buf_f32, nh_v, dk, dv, rank, stream)
}

pub fn set_nvfp4_4over6_enabled(en int) {
	C.es_set_nvfp4_4over6_enabled(en)
}

pub fn get_nvfp4_4over6_enabled() int {
	return C.es_get_nvfp4_4over6_enabled()
}

pub fn set_moe_lda_enabled(en int) {
	C.es_set_moe_lda_enabled(en)
}

pub fn set_pdl_enabled(en int) {
	C.es_set_pdl_enabled(en)
}

pub fn get_moe_lda_enabled() int {
	return C.es_get_moe_lda_enabled()
}

pub fn hydragen_shared_prefix_qsa_f16(q_f16 voidptr, k_nvfp4 voidptr, k_scales voidptr, k_mean voidptr, v_nvfp4 voidptr, v_scales voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, shared_page_ids &i32, n_shared_pages int, shared_len int, b int, num_q_heads int, num_kv_heads int, head_dim int, page_size int, scale f32, o_prefix_f16 voidptr, lse_prefix_f32 &f32, stream Stream) int {
	return C.es_hydragen_shared_prefix_qsa_f16(q_f16, k_nvfp4, k_scales, k_mean, v_nvfp4, v_scales, sealkv_fp16, page_fp16_slot, shared_page_ids, n_shared_pages, shared_len, b, num_q_heads, num_kv_heads, head_dim, page_size, scale, o_prefix_f16, lse_prefix_f32, stream)
}

pub fn hydragen_merge_prefix_suffix_f16(o_pfx_f16 voidptr, lse_pfx &f32, o_sfx_f16 voidptr, lse_sfx &f32, o_out_f16 voidptr, b int, num_q_heads int, head_dim int, stream Stream) int {
	return C.es_hydragen_merge_prefix_suffix_f16(o_pfx_f16, lse_pfx, o_sfx_f16, lse_sfx, o_out_f16, b, num_q_heads, head_dim, stream)
}

pub fn relaxkv_rerope_k_f16(k_in_f16 voidptr, k_out_f16 voidptr, num_tokens int, num_kv_heads int, head_dim int, rot_dim int, delta_pos int, rope_theta f32, yarn_mscale f32, stream Stream) int {
	return C.es_relaxkv_rerope_k_f16(k_in_f16, k_out_f16, num_tokens, num_kv_heads, head_dim, rot_dim, delta_pos, rope_theta, yarn_mscale, stream)
}

pub fn specache_pack_k_2bit(k_page_mean_f16 voidptr, out_codes_2bit &u8, out_scale_zero_f16 voidptr, num_pages int, num_kv_heads int, head_dim int, stream Stream) int {
	return C.es_specache_pack_k_2bit(k_page_mean_f16, out_codes_2bit, out_scale_zero_f16, num_pages, num_kv_heads, head_dim, stream)
}

pub fn specache_score_pages_2bit(q_f16 voidptr, codes_2bit &u8, scale_zero_f16 voidptr, out_scores_f32 &f32, num_pages int, num_q_heads int, num_kv_heads int, head_dim int, stream Stream) int {
	return C.es_specache_score_pages_2bit(q_f16, codes_2bit, scale_zero_f16, out_scores_f32, num_pages, num_q_heads, num_kv_heads, head_dim, stream)
}

pub fn pillar_accumulate_scores_f16(verify_page_scores &f32, ema_page_scores &f32, num_pages int, ema_decay f32, stream Stream) int {
	return C.es_pillar_accumulate_scores_f16(verify_page_scores, ema_page_scores, num_pages, ema_decay, stream)
}

pub fn pillar_select_topk_pages(ema_page_scores &f32, out_page_indices &i32, num_pages int, top_k int, sink_pages int, recent_pages int, stream Stream) int {
	return C.es_pillar_select_topk_pages(ema_page_scores, out_page_indices, num_pages, top_k, sink_pages, recent_pages, stream)
}

pub fn apply_logit_bias_f32(logits &f32, d_ids &i32, d_deltas &f32, n int, vocab_size int, stream Stream) int {
	return C.es_apply_logit_bias_f32(logits, d_ids, d_deltas, i32(n), i32(vocab_size), stream)
}

pub fn gdn_state_i8_dequant_f16(ssm_i8 &i8, ssm_scales voidptr, ssm_f16_out voidptr, num_rows int, dv int, stream Stream) int {
	return C.es_gdn_state_i8_dequant_f16(ssm_i8, ssm_scales, ssm_f16_out, i32(num_rows), i32(dv), stream)
}

pub fn eg2_is_unified_memory() bool {
	$if cuda ? {
		return C.es_eg2_is_unified_memory() != 0
	}
	return false
}

pub fn eg2_gemm_f32(x voidptr, w voidptr, y voidptr, rows int, in_dim int, out_dim int, stream Stream) int {
	return unsafe { C.es_eg2_gemm_f32(&f32(x), &f32(w), &f32(y), rows, in_dim, out_dim, stream) }
}

pub fn eg2_rmsnorm_f32(x voidptr, w voidptr, out voidptr, rows int, dim int, eps f32, stream Stream) int {
	return unsafe { C.es_eg2_rmsnorm_f32(&f32(x), &f32(w), &f32(out), rows, dim, eps, stream) }
}

pub fn eg2_rmsnorm_res_scale_f32(x voidptr, w voidptr, residual voidptr, rows int, dim int, eps f32, layer_scale f32, stream Stream) int {
	return unsafe { C.es_eg2_rmsnorm_res_scale_f32(&f32(x), &f32(w), &f32(residual), rows, dim, eps, layer_scale, stream) }
}

pub fn eg2_rope_f32(vec voidptr, seq_len int, n_heads int, head_dim int, theta f32, stream Stream) int {
	return unsafe { C.es_eg2_rope_f32(&f32(vec), seq_len, n_heads, head_dim, theta, stream) }
}

pub fn eg2_geglu_tanh_f32(gate voidptr, up voidptr, out voidptr, n int, stream Stream) int {
	return unsafe { C.es_eg2_geglu_tanh_f32(&f32(gate), &f32(up), &f32(out), n, stream) }
}

pub fn eg2_attn_bidir_f32(q voidptr, k voidptr, v voidptr, mask voidptr, out voidptr, seq_len int, n_heads int, n_kv_heads int, head_dim int, window_size int, scale f32, stream Stream) int {
	return unsafe { C.es_eg2_attn_bidir_f32(&f32(q), &f32(k), &f32(v), &u8(mask), &f32(out), seq_len, n_heads, n_kv_heads, head_dim, window_size, scale, stream) }
}

pub fn eg2_mean_pool_l2_f32(hidden voidptr, mask voidptr, proj_w voidptr, out voidptr, seq_len int, hidden_dim int, out_dim int, stream Stream) int {
	return unsafe { C.es_eg2_mean_pool_l2_f32(&f32(hidden), &u8(mask), &f32(proj_w), &f32(out), seq_len, hidden_dim, out_dim, stream) }
}

pub fn eg2_dequant_exl3_had_f32(trellis voidptr, suh voidptr, svh voidptr, w_out_f32 voidptr, k_dim int, n_dim int, bpw int, cb int, stream Stream) int {
	return unsafe { C.es_eg2_dequant_exl3_had_f32(&u32(trellis), suh, svh, &f32(w_out_f32), k_dim, n_dim, bpw, cb, stream) }
}

pub fn set_sealkv_max_splits(max_splits i32) {
	C.es_set_sealkv_max_splits(max_splits)
}

// sync_atomic_knobs applies hot runtime atomic toggles in one canonical place.
pub fn sync_atomic_knobs(knobs contracts.CudaAtomicKnobs) {
	set_prefill_nvfp4_enabled(if knobs.prefill_nvfp4_enabled { 1 } else { 0 })
	set_moe_ballot_verify_enabled(if knobs.moe_ballot_verify_enabled { 1 } else { 0 })
	set_nvfp4_4over6_enabled(if knobs.nvfp4_4over6_enabled { 1 } else { 0 })
	set_moe_lda_enabled(if knobs.moe_lda_enabled { 1 } else { 0 })
	set_pdl_enabled(if knobs.pdl_enabled { 1 } else { 0 })
	set_sealkv_max_splits(knobs.sealkv_max_splits)
	set_deterministic_mode(knobs.deterministic)
}

pub fn async_attn_shift_prefill_f16(in_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, shift_n i32, stream Stream) i32 {
	return C.es_async_attn_shift_prefill_f16(in_f16, out_f16, rows, hidden_dim, shift_n, stream)
}

pub fn vision_layernorm_f16(dst_f16 voidptr, src_f16 voidptr, w_f16 voidptr, b_f16 voidptr, rows int, dim int, eps f32, stream Stream) int {
	return C.es_vision_layernorm_f16(dst_f16, src_f16, w_f16, b_f16, rows, dim, eps, stream)
}

pub fn vision_add_bias_f16(dst_f16 voidptr, bias_f16 voidptr, rows int, dim int, stream Stream) int {
	return C.es_vision_add_bias_f16(dst_f16, bias_f16, rows, dim, stream)
}

pub fn vision_add_residual_f16(dst_f16 voidptr, add_f16 voidptr, n int, stream Stream) int {
	return C.es_vision_add_residual_f16(dst_f16, add_f16, n, stream)
}

pub fn vision_gelu_tanh_f16(dst_f16 voidptr, src_f16 voidptr, n int, stream Stream) int {
	return C.es_vision_gelu_tanh_f16(dst_f16, src_f16, n, stream)
}

pub fn vision_rope_2d_f16(q_f16 voidptr, k_f16 voidptr, inv_freq_f32 voidptr, seq_len int, num_heads int, head_dim int, stream Stream) int {
	return C.es_vision_rope_2d_f16(q_f16, k_f16, inv_freq_f32, seq_len, num_heads, head_dim, stream)
}

pub fn vision_transpose_merge_f16(src_f16 voidptr, dst_f16 voidptr, num_tokens i32, merge_sq i32, h_dim i32, stream Stream) int {
	return C.es_vision_transpose_merge_f16(src_f16, dst_f16, num_tokens, merge_sq, h_dim, stream)
}

pub fn vision_sdpa_f16(out_f16 voidptr, q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, seq_len int, num_heads int, head_dim int, stream Stream) int {
	return C.es_vision_sdpa_f16(out_f16, q_f16, k_f16, v_f16, seq_len, num_heads, head_dim, stream)
}

pub fn vision_bf16_to_f16(dst_f16 voidptr, src_bf16 voidptr, n int, stream Stream) int {
	return C.es_vision_bf16_to_f16(dst_f16, src_bf16, n, stream)
}

pub fn vision_split_qkv_f16(q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, qkv_f16 voidptr, seq_len int, hidden_size int, stream Stream) int {
	return C.es_vision_split_qkv_f16(q_f16, k_f16, v_f16, qkv_f16, seq_len, hidden_size, stream)
}

pub fn vision_resize_norm_patchify_f16(dst_patches_f16 voidptr, src_rgb_u8 &u8, src_h int, src_w int, dst_h int, dst_w int, patch_size int, merge_size int, temporal_patch_size int, mean0 f32, mean1 f32, mean2 f32, inv_std0 f32, inv_std1 f32, inv_std2 f32, stream Stream) int {
	return C.es_vision_resize_norm_patchify_f16(dst_patches_f16, src_rgb_u8, src_h, src_w, dst_h, dst_w, patch_size, merge_size, temporal_patch_size, mean0, mean1, mean2, inv_std0, inv_std1, inv_std2, stream)
}

pub fn vision_f16_to_bf16(dst_bf16 voidptr, src_f16 voidptr, n int, stream Stream) int {
	return C.es_vision_f16_to_bf16(dst_bf16, src_f16, n, stream)
}

pub fn vision_add_bias_bf16(dst_bf16 voidptr, bias_bf16 voidptr, rows int, dim int, stream Stream) int {
	return C.es_vision_add_bias_bf16(dst_bf16, bias_bf16, rows, dim, stream)
}

pub fn vision_gelu_tanh_bf16(dst_bf16 voidptr, src_bf16 voidptr, n int, stream Stream) int {
	return C.es_vision_gelu_tanh_bf16(dst_bf16, src_bf16, n, stream)
}

pub fn vision_rope_2d_interleaved_bf16(q_bf16 voidptr, k_bf16 voidptr, inv_freq_f32 voidptr, seq_len int, num_heads int, head_dim int, stream Stream) int {
	return C.es_vision_rope_2d_interleaved_bf16(q_bf16, k_bf16, inv_freq_f32, seq_len, num_heads, head_dim, stream)
}

pub fn vision_sdpa_bf16(out_bf16 voidptr, q_bf16 voidptr, k_bf16 voidptr, v_bf16 voidptr, seq_len int, num_heads int, head_dim int, stream Stream) int {
	return C.es_vision_sdpa_bf16(out_bf16, q_bf16, k_bf16, v_bf16, seq_len, num_heads, head_dim, stream)
}

pub fn rope_mrope_3d_yarn_f16(q_f16 voidptr, k_f16 voidptr, pos_t &i32, pos_h &i32, pos_w &i32, n_toks int, n_q_heads int, n_kv_heads int, head_dim int, rot_dim int, sec_t int, sec_h int, sec_w int, rope_theta f32, yarn_factor f32, yarn_attn_factor f32, beta_fast f32, beta_slow f32, orig_max_pos int, stream Stream) int {
	return C.es_rope_mrope_3d_yarn_f16(q_f16, k_f16, pos_t, pos_h, pos_w, n_toks, n_q_heads, n_kv_heads, head_dim, rot_dim, sec_t, sec_h, sec_w, rope_theta, yarn_factor, yarn_attn_factor, beta_fast, beta_slow, orig_max_pos, stream)
}

// --- Speculative block drafter FFI wrappers ---

pub fn dflash2_tap_hc_mean_bf16(streams_f32 &f32, hidden_f16 voidptr, tap_out voidptr, bsz int, rows int, num_streams int, hidden_dim int, tap_slot int, num_taps int, stream Stream) int {
	return C.es_dflash2_tap_hc_mean_bf16(streams_f32, hidden_f16, tap_out, bsz, rows, num_streams,
		hidden_dim, tap_slot, num_taps, stream)
}

pub fn dflash2_dynamic_conv_bf16(x_in voidptr, base_kernel voidptr, dyn_proj_out voidptr, x_out voidptr, bsz int, block_size int, hidden_dim int, group_size int, kernel_size int, side int, stream Stream) int {
	return C.es_dflash2_dynamic_conv_bf16(x_in, base_kernel, dyn_proj_out, x_out, bsz, block_size,
		hidden_dim, group_size, kernel_size, side, stream)
}

pub fn dflash2_dynamic_conv_res_rmsnorm_bf16(x_in voidptr, base_kernel voidptr, dyn_proj_out voidptr, residual_io voidptr, norm_w voidptr, norm_out voidptr, bsz int, block_size int, hidden_dim int, group_size int, kernel_size int, side int, rms_eps f32, stream Stream) int {
	$if cuda ? {
		return C.es_dflash2_dynamic_conv_res_rmsnorm_bf16(x_in, base_kernel, dyn_proj_out,
			residual_io, norm_w, norm_out, bsz, block_size, hidden_dim, group_size, kernel_size,
			side, rms_eps, stream)
	} $else {
		return 0
	}
}

pub fn dflash2_kv_ring_append_bf16(k_new voidptr, v_new voidptr, k_ring voidptr, v_ring voidptr, k_norm_w voidptr, slot_ids &i32, ring_pos &i32, bsz int, n_new int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream Stream) int {
	return C.es_dflash2_kv_ring_append_bf16(k_new, v_new, k_ring, v_ring, k_norm_w, slot_ids,
		ring_pos, bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, stream)
}

pub fn dflash2_kv_ring_append_multi_bf16(k_news &voidptr, v_news &voidptr, k_rings &voidptr, v_rings &voidptr, k_norm_ws &voidptr, n_layers int, slot_ids &i32, ring_pos &i32, bsz int, n_new int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream Stream) int {
	return C.es_dflash2_kv_ring_append_multi_bf16(k_news, v_news, k_rings, v_rings, k_norm_ws,
		n_layers, slot_ids, ring_pos, bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta,
		rms_eps, stream)
}

pub fn dflash2_bidir_sliding_attn_bf16(q_in voidptr, k_block voidptr, v_block voidptr, k_ring voidptr, v_ring voidptr, q_norm_w voidptr, k_norm_w voidptr, slot_ids &i32, ctx_lens &i32, base_pos &i32, attn_out voidptr, bsz int, block_size int, num_q_heads int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream Stream) int {
	return C.es_dflash2_bidir_sliding_attn_bf16(q_in, k_block, v_block, k_ring, v_ring, q_norm_w,
		k_norm_w, slot_ids, ctx_lens, base_pos, attn_out, bsz, block_size, num_q_heads,
		num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, stream)
}

pub fn dflash2_prealloc_splitk_scratch(max_bsz int, block_size int, num_q_heads int, head_dim int, ring_cap int, stream Stream) int {
	return C.es_dflash2_prealloc_splitk_scratch(max_bsz, block_size, num_q_heads, head_dim, ring_cap,
		stream)
}

pub fn dflash2_select_chain_bf16(logits_f32 &f32, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, vocab_size int, selector_rank int, top_k int, stream Stream) int {
	return C.es_dflash2_select_chain_bf16(logits_f32, proj_hidden, pred_cb, succ_cb, root_tokens, out_tokens, out_probs, out_sum_sq, bsz, block_size, vocab_size, selector_rank, top_k, stream)
}

pub fn dflash2_apply_presence_penalty_f16(logits_f16 voidptr, d_unique_ids &i32, d_count &i32, d_penalty &f32, rows i32, eff_vocab i32, short_vocab i32, stream Stream) int {
	return C.es_dflash2_apply_presence_penalty_f16(logits_f16, d_unique_ids, d_count, d_penalty, rows, eff_vocab, short_vocab, stream)
}

pub fn dflash2_select_chain_f16(logits_f16 voidptr, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, vocab_size int, selector_rank int, top_k int, has_root_row int, scratch_buf voidptr, stream Stream) int {
	return C.es_dflash2_select_chain_f16(logits_f16, proj_hidden, pred_cb, succ_cb, root_tokens, out_tokens, out_probs, out_sum_sq, bsz, block_size, vocab_size, selector_rank, top_k, has_root_row, scratch_buf, stream)
}

pub fn dflash2_select_chain_f16_mapped(logits_f16 voidptr, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, vocab_map &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, short_vocab_size int, full_vocab_size int, selector_rank int, top_k int, has_root_row int, scratch_buf voidptr, stream Stream) int {
	return C.es_dflash2_select_chain_f16_mapped(logits_f16, proj_hidden, pred_cb, succ_cb, root_tokens, vocab_map, out_tokens, out_probs, out_sum_sq, bsz, block_size, short_vocab_size, full_vocab_size, selector_rank, top_k, has_root_row, scratch_buf, stream)
}

pub fn dflash2_draft_lm_head_32k_f16(x_f16 voidptr, draft_w_i8 &i8, draft_scales_f16 voidptr, out_logits_f16 voidptr, rows i32, k_dim i32, draft_vocab_n i32, stream Stream) int {
	return C.es_dflash2_draft_lm_head_32k_f16(x_f16, draft_w_i8, draft_scales_f16, out_logits_f16, rows, k_dim, draft_vocab_n, stream)
}

pub fn dflash2_select_tree_bf16(logits_f32 &f32, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_token i32, out_tokens &i32, out_parents &i32, out_scores &f32, out_count &int, block_size int, vocab_size int, selector_rank int, top_k int, max_nodes int, branch_factor int, stream Stream) int {
	return C.es_dflash2_select_tree_bf16(logits_f32, proj_hidden, pred_cb, succ_cb, root_token, out_tokens, out_parents, out_scores, out_count, block_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor, stream)
}

pub fn dflash2_select_tree_f16_mapped(logits_f16 voidptr, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_token i32, vocab_map &i32, out_tokens &i32, out_parents &i32, out_scores &f32, out_count &int, block_size int, short_vocab_size int, full_vocab_size int, selector_rank int, top_k int, max_nodes int, branch_factor int, has_root_row int, scratch_buf voidptr, stream Stream) int {
	return C.es_dflash2_select_tree_f16_mapped(logits_f16, proj_hidden, pred_cb, succ_cb, root_token, vocab_map, out_tokens, out_parents, out_scores, out_count, block_size, short_vocab_size, full_vocab_size, selector_rank, top_k, max_nodes, branch_factor, has_root_row, scratch_buf, stream)
}

pub fn dflash2_embed_block_bf16(d_root_tokens &i32, mask_token_id i32, target_embed_f16 voidptr, x_out_bf16 voidptr, bsz i32, block_size i32, hidden_dim i32, vocab_size i32, stream Stream) int {
	return C.es_dflash2_embed_block_bf16(d_root_tokens, mask_token_id, target_embed_f16, x_out_bf16, bsz, block_size, hidden_dim, vocab_size, stream)
}

pub fn dflash2_swiglu_bf16(gate_bf16 voidptr, up_bf16 voidptr, out_bf16 voidptr, rows i32, inter_dim i32, stream Stream) int {
	return C.es_dflash2_swiglu_bf16(gate_bf16, up_bf16, out_bf16, rows, inter_dim, stream)
}

pub fn dflash2_residual_add_bf16(dst_bf16 voidptr, addend_bf16 voidptr, elems i32, stream Stream) int {
	return C.es_dflash2_residual_add_bf16(dst_bf16, addend_bf16, elems, stream)
}

pub fn dflash2_cast_bf16_to_f16(src_bf16 voidptr, dst_f16 voidptr, elems i32, stream Stream) int {
	return C.es_dflash2_cast_bf16_to_f16(src_bf16, dst_f16, elems, stream)
}

// --- GDN Strahler tree verification, commit, multi-lane replay, prefill & FP8S ---

pub fn gdn_tree_verify_strahler_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, parent_idx &i32, d_slots &i32, slot i32, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, out voidptr, num_nodes i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream Stream) int {
	return C.es_gdn_tree_verify_strahler_v2(qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
		a_proj, b_proj, a_log, dt_bias, parent_idx, d_slots, slot, keep_qkv, keep_a, keep_b,
		conv_hist_init, out, num_nodes, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
		num_gdn_layers, slots, group_factor, layer_idx, state_is_f16, stream)
}

pub fn gdn_tree_keep_commit_v2(keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, accepted_nodes &i32, d_slots &i32, slot i32, keep i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream Stream) int {
	return C.es_gdn_tree_keep_commit_v2(keep_qkv, keep_a, keep_b, conv_hist_init, conv_w, conv_b,
		a_log, dt_bias, base_conv_state, base_ssm_state, accepted_nodes, d_slots, slot, keep,
		num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor,
		layer_idx, state_is_f16, stream)
}

pub fn gdn_proj_replay_many_v2(keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, d_slots &i32, d_keep &i32, num_lanes i32, lane_proj_stride i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream Stream) int {
	return C.es_gdn_proj_replay_many_v2(keep_qkv, keep_a, keep_b, conv_hist_init, conv_w, conv_b,
		a_log, dt_bias, base_conv_state, base_ssm_state, d_slots, d_keep, num_lanes,
		lane_proj_stride, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots,
		group_factor, layer_idx, state_is_f16, stream)
}

pub fn nvfp4_paged_prefill_gqa_tc(q voidptr, k_nvfp4 voidptr, k_scales voidptr, k_mean voidptr, v_nvfp4 voidptr, v_scales voidptr, page_fp16_buf voidptr, page_fp16_slot &i32, block_table &i32, out voidptr, rows i32, start_pos i32, kv_len i32, max_seq_pages i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, topk_indices &i32, topk_k i32, stream Stream) int {
	return C.es_nvfp4_paged_prefill_gqa_tc(q, k_nvfp4, k_scales, k_mean, v_nvfp4, v_scales,
		page_fp16_buf, page_fp16_slot, block_table, out, rows, start_pos, kv_len, max_seq_pages,
		num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, topk_indices, topk_k, stream)
}

pub fn gdn_prefill_kh_direct_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, state_is_f16 i32, stream Stream) int {
	return C.es_gdn_prefill_kh_direct_v2(qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
		stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz,
		seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots,
		group_factor, layer_idx, staged_mode, state_is_f16, stream)
}

pub fn gdn_step_v2_fp8s_state(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, base_ssm_scales voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, stage_ssm_scales voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, mode i32, fp32_mask u64, stream Stream) int {
	return C.es_gdn_step_v2_fp8s_state(qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
		base_ssm_scales, stage_conv_state, stage_ssm_state, stage_ssm_scales, a_proj, b_proj,
		a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads,
		head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, mode, fp32_mask,
		stream)
}

pub fn gdn_step_v2_fp8s_state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, base_ssm_scales voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, stage_ssm_scales voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, mode i32, fp32_mask u64, stream Stream) int {
	return C.es_gdn_step_v2_fp8s_state_fused_norm_had(qkv, conv_w, conv_b, base_conv_state,
		base_ssm_state, base_ssm_scales, stage_conv_state, stage_ssm_state, stage_ssm_scales,
		a_proj, b_proj, a_log, dt_bias, d_slots, out_y_scratch, z_f16, norm_w_f16, suh_f16,
		out_had, norm_eps, is_sigmoid, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads,
		head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, mode, fp32_mask,
		stream)
}

pub fn gr_apply_and_norm_inject_prefill_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, inject_w voidptr, inject_is_bf16 i32, rms_eps f32, post_out &f32, rows i32, hidden_dim i32, hc_mult i32, stream Stream) int {
	return C.es_gr_apply_and_norm_inject_prefill_f32(streams_f32, sublayer_out_f16, prev_post_f32,
		next_hc_norm_w, inject_w, inject_is_bf16, rms_eps, post_out, rows, hidden_dim, hc_mult,
		stream)
}

pub fn gr_apply_down_up_int8_f16inj_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_apply_down_up_int8_f16inj_f32(streams_f32, sublayer_out_f16, prev_post_f32,
		next_hc_norm_w, down_i8, down_sc, up_i8, up_sc, inject_f16, rms_eps, post_out, mixed_f16,
		dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn gr_apply_down_up_int8_f16inj_batch_fast_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_apply_down_up_int8_f16inj_batch_fast_f32(streams_f32, sublayer_out_f16, prev_post_f32,
		next_hc_norm_w, down_i8, down_sc, up_i8, up_sc, inject_f16, rms_eps, post_out, mixed_f16,
		dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn quant_hc_int4_fwht128_down(w_f16 voidptr, w_i4 &u8, scales_f16 voidptr, rows i32, cols i32, stream Stream) int {
	return C.es_quant_hc_int4_fwht128_down(w_f16, w_i4, scales_f16, rows, cols, stream)
}

pub fn quantize_gr_up_fwht64_repack_i4(src_f16 voidptr, dst_i4 voidptr, dst_scales_f16 voidptr, hc_mult i32, hidden_dim i32, lowrank i32, stream Stream) int {
	return C.es_quantize_gr_up_fwht64_repack_i4(src_f16, dst_i4, dst_scales_f16, hc_mult, hidden_dim,
		lowrank, stream)
}

pub fn gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i4 &u8, down_sc voidptr, up_i4 &u8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(streams_f32, sublayer_out_f16,
		prev_post_f32, next_hc_norm_w, down_i4, down_sc, up_i4, up_sc, inject_f16, rms_eps,
		post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn gr_apply_down_up_int4_fwht_f16inj_decode_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i4 &u8, down_sc voidptr, up_i4 &u8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_apply_down_up_int4_fwht_f16inj_decode_f32(streams_f32, sublayer_out_f16,
		prev_post_f32, next_hc_norm_w, down_i4, down_sc, up_i4, up_sc, inject_f16, rms_eps,
		post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

// --- Merged from src/cuda/ffi_draft_bias.v (draft logit bias) ---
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
