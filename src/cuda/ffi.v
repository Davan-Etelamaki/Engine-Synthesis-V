module cuda

import sync
import time

#flag linux -ldl
#include <dlfcn.h>

fn C.dlopen(filename &char, flags int) voidptr
fn C.dlsym(handle voidptr, symbol &char) voidptr

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

$if cuda ? {
	#flag -I /usr/local/cuda-13.5/include
	#flag -L /usr/local/cuda-13.5/lib64
	#flag -Wl,-rpath,/usr/local/cuda-13.5/lib64
	#flag -L @VMODROOT/bin
	#flag -Wl,-rpath,@VMODROOT/bin
	#flag -les_kernels
	#flag -lcudart
	#include <cuda_runtime.h>

	fn C.cudaMalloc(devPtr &voidptr, size u64) int
	fn C.cudaFree(devPtr voidptr) int
	fn C.cudaHostAlloc(pHost &voidptr, size u64, flags u32) int
	fn C.cudaFreeHost(ptr voidptr) int
	fn C.cudaMemcpyAsync(dst voidptr, src voidptr, count u64, kind int, stream voidptr) int
	fn C.cudaMemcpy2DAsync(dst voidptr, dpitch u64, src voidptr, spitch u64, width u64, height u64, kind int, stream voidptr) int
	fn C.cudaMemsetAsync(devPtr voidptr, value int, count u64, stream voidptr) int
	fn C.cudaStreamCreateWithPriority(pStream &voidptr, flags u32, priority int) int
	fn C.cudaStreamDestroy(stream voidptr) int
	fn C.cudaStreamSynchronize(stream voidptr) int
	fn C.cudaEventCreateWithFlags(pEvent &voidptr, flags u32) int
	fn C.cudaEventDestroy(event voidptr) int
	fn C.cudaEventRecord(event voidptr, stream voidptr) int
	fn C.cudaEventSynchronize(event voidptr) int
	fn C.cudaMemcpy(dst voidptr, src voidptr, count u64, kind int) int
	fn C.cudaStreamWaitEvent(stream voidptr, event voidptr, flags u32) int
	fn C.cudaGraphCreate(pGraph &voidptr, flags u32) int
	fn C.cudaStreamBeginCapture(stream voidptr, mode int) int
	fn C.cudaStreamEndCapture(stream voidptr, pGraph &voidptr) int
	fn C.cudaGraphInstantiate(pGraphExec &voidptr, graph voidptr, flags u64) int
	fn C.cudaGraphExecUpdate(hGraphExec voidptr, hGraph voidptr, resultInfo voidptr) int
	fn C.cudaGraphLaunch(graphExec voidptr, stream voidptr) int
	fn C.cudaGraphExecDestroy(graphExec voidptr) int
	fn C.cudaGraphDestroy(graph voidptr) int
	fn C.cudaGetDeviceCount(count &int) int
	fn C.cudaMemGetInfo(free &u64, total &u64) int
	fn C.cudaGetLastError() int
} $else {
	#flag @VMODROOT/kernels/cuda/es_stub.c
}

pub type Stream = voidptr
pub type Event = voidptr
pub type Graph = voidptr
pub type GraphExec = voidptr

pub const es_ok = 0
pub const es_err_invalid_arg = 1
pub const es_err_cuda = 2
pub const es_err_unsupported = 3

pub const cuda_memcpy_host_to_device = 1
pub const cuda_memcpy_device_to_host = 2
pub const cuda_memcpy_device_to_device = 3
pub const cuda_stream_capture_mode_relaxed = 2
pub const cuda_err_memory_allocation = 2
pub const cuda_err_not_permitted = 800

const vmm_rtld_lazy = 0x00001
const vmm_rtld_local = 0x00000
const vmm_rtld_noload = 0x00004
const cu_mem_allocation_type_pinned = u32(1)
const cu_mem_location_type_device = u32(1)
const cu_mem_alloc_granularity_minimum = u32(0)
const cu_mem_access_flags_prot_readwrite = u32(3)

@[typedef]
pub struct C.EsGraphDesc {
pub mut:
	active_rows     i32
	bucket_rows     i32
	max_seq_pages   i32
	extra_tokens    i32
	d_cache_seqlens &i32
	d_block_table   &i32
	d_row_ids       &i32
}

fn C.es_gemv_exl3_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream voidptr) int
fn C.es_gemv_exl3_had_f16_scratch(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, w_f16_scratch voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream voidptr) int
fn C.es_gemv_nvfp4(x voidptr, w_packed voidptr, w_scales_e4m3 voidptr, global_scale f32, y voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) int
fn C.es_gemv_dense(x voidptr, w voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, dtype i32, stream voidptr) int
fn C.es_sealkv_seal_page(sealkv_fp16 voidptr, page_fp16_slot &i32, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, num_pages i32, page_size i32, num_kv_heads i32, head_dim i32, d_page_ids &i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_decode(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, stream voidptr) int
fn C.es_nvfp4_mirror_page(k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, desc &C.EsGraphDesc, page_idx i32, phys i32, slot i32, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_prefill(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, total_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream voidptr) int
fn C.es_gdn_step_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_gdn_step_v2_f16state(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_gdn_state_pack_bf16(ssm_f32 voidptr, ssm_bf16 voidptr, numel i64, stream voidptr) int
fn C.es_gdn_state_unpack_bf16(ssm_bf16 voidptr, ssm_f32 voidptr, numel i64, stream voidptr) int
fn C.es_set_l2_persist_window(base_ptr voidptr, num_bytes u64, hit_ratio f32, stream voidptr) int
fn C.es_reset_l2_persist_window(stream voidptr) int
fn C.es_moe_route_and_gemv(hidden voidptr, router_logits voidptr, expert_weights voidptr, out voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream voidptr) int
fn C.es_rmsnorm_f16(x voidptr, weight voidptr, residual voidptr, out voidptr, rows i32, hidden_dim i32, eps f32, add_residual i32, unit_offset i32, stream voidptr) int
fn C.es_rope_yarn_f16(q voidptr, k voidptr, d_positions &i32, rows i32, num_q_heads i32, num_kv_heads i32, head_dim i32, rotary_dim i32, base_theta f32, yarn_scale f32, yarn_attn_factor f32, beta_fast f32, beta_slow f32, orig_max_pos i32, stream voidptr) int
fn C.es_swiglu_f16(gate voidptr, up voidptr, out voidptr, rows i32, inter_dim i32, stream voidptr) int
fn C.es_kv_append_fp16(k_new voidptr, v_new voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_kv_append_nvfp4(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_sample_top_k_p(logits &f32, d_history &i32, d_hist_lens &i32, d_out_tokens &i32, d_out_logprobs &f32, bsz i32, vocab_size i32, history_stride i32, temperature f32, top_k i32, top_p f32, rep_penalty f32, freq_penalty f32, pres_penalty f32, rng_seed u64, stream voidptr) int
fn C.es_apply_token_bitmask_f32(logits &f32, bitmask &u32, vocab_size i32, rows i32, stream voidptr) int
fn C.es_min_p_filter_f32(logits &f32, vocab_size i32, rows i32, min_p f32, inv_temp f32, stream voidptr) int
fn C.es_top_k_p_filter_f32(logits &f32, vocab_size i32, rows i32, temperature f32, top_k i32, top_p f32, stream voidptr) int
fn C.es_host_alloc_mapped(host_ptr &voidptr, dev_ptr &voidptr, bytes u64) int
fn C.es_host_free_mapped(host_ptr voidptr) int
fn C.es_mtp_draft_step(hidden voidptr, tok_emb voidptr, proj_w voidptr, norm_w voidptr, lm_head_w voidptr, next_hidden_out voidptr, logits_out &f32, draft_tok_out &i32, bsz i32, hidden_dim i32, vocab_size i32, rms_eps f32, stream voidptr) int
fn C.es_embed_lookup_f16(d_token_ids &i32, embed_w voidptr, out voidptr, rows i32, hidden_dim i32, vocab_size i32, stream voidptr) int
fn C.es_residual_add_f16(dst voidptr, addend voidptr, elems i32, stream voidptr) int
fn C.es_gate_scaled_residual_add_f16(dst voidptr, addend voidptr, gate_row &f32, rows i32, hidden_dim i32, stream voidptr) int
fn C.es_rmsnorm_per_head_f16(x voidptr, weight voidptr, rows i32, num_heads i32, head_dim i32, eps f32, unit_offset i32, stream voidptr) int
fn C.es_rmsnorm_grouped_f32_f16(x voidptr, weight voidptr, out voidptr, rows_total i32, num_groups i32, group_dim i32, eps f32, unit_offset i32, stream voidptr) int
fn C.es_cast_f16_to_f32(src voidptr, dst &f32, elems i32, stream voidptr) int
fn C.es_hc_expand_f32(x_f16 voidptr, streams_f32 &f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_gr_mix_f32(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, inject_w voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_quant_hc_int8_g128(w_f16 voidptr, w_i8 &i8, scales_f16 voidptr, rows i32, cols i32, stream voidptr) int
fn C.es_gr_mix_int8_f32(streams_f32 &f32, hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_gr_apply_f32(streams_f32 &f32, sub_f16 voidptr, post_w &f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_hc_collapse_f16(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, rms_eps f32, out_f16 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_attn_sigmoid_gate_f16(q_interleaved voidptr, attn_in voidptr, attn_out voidptr, rows i32, num_q_heads i32, head_dim i32, stream voidptr) int
fn C.es_deinterleave_q_gate_f16(q_gate_interleaved voidptr, q_out voidptr, gate_out voidptr, rows i32, num_q_heads i32, head_dim i32, stream voidptr) int
fn C.es_gdn_gated_rmsnorm_f16(x_f16 voidptr, weight_f16 voidptr, z_f16 voidptr, out_f16 voidptr, rows i32, num_heads i32, head_dim i32, eps f32, unit_offset i32, is_sigmoid i32, stream voidptr) int
fn C.es_moe_topk_f32(hidden_f16 voidptr, gate_w_f16 voidptr, out_expert_ids &i32, out_weights &f32, out_shared_gate &f32, shared_gate_w_f16 voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream voidptr) int
fn C.es_moe_experts_exl3_mixed(hidden_f16 voidptr, d_expert_ids &i32, d_weights &f32, d_gate_trellis &voidptr, d_gate_suh &voidptr, d_gate_svh &voidptr, d_up_trellis &voidptr, d_up_suh &voidptr, d_up_svh &voidptr, d_down_trellis &voidptr, d_down_suh &voidptr, d_down_svh &voidptr, scratch voidptr, out_f16 voidptr, rows i32, hidden_dim i32, inter_dim i32, top_k i32, gate_up_bpw i32, down_bpw i32, d_gate_bpw &u8, d_up_bpw &u8, d_down_bpw &u8, cb i32, stream voidptr) int
fn C.es_ple_inject_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream voidptr) int
fn C.es_retro_attn_revise_f16(attn_out voidptr, delta_out voidptr, alpha_weights &f32, rows i32, num_heads i32, head_dim i32, stream voidptr) int
fn C.es_compute_srh_head_scores_f32(q voidptr, k_sink voidptr, head_scores &f32, num_q_heads i32, num_kv_heads i32, head_dim i32, stream voidptr) int
fn C.es_photon_chunk_compress_f16(k_fine voidptr, v_fine voidptr, k_coarse voidptr, v_coarse voidptr, num_chunks i32, chunk_size i32, num_kv_heads i32, head_dim i32, stream voidptr) int
fn C.es_photon_hier_attn_decode_f16(q voidptr, k_fine voidptr, v_fine voidptr, k_coarse voidptr, v_coarse voidptr, out voidptr, rows i32, fine_len i32, coarse_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, stream voidptr) int
fn C.es_photon_compress_streams_f32(streams_in &f32, streams_out &f32, rows_in i32, tail_keep i32, stride i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_quantize_gr_up_repack_i8(src_f16 voidptr, dst_i8 voidptr, dst_scales_f16 voidptr, hc_mult i32, hidden_dim i32, lowrank i32, stream voidptr) int
fn C.es_ple_prealloc_verify(max_rows i32, hc_hidden i32, stream voidptr) int
fn C.es_ple_inject_verify_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream voidptr) int
fn C.es_ple_commit_verify_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, keep_n i32, conv_win i32, hc_hidden i32, stream voidptr) int
fn C.es_cast_bf16_to_f16(src_bf16 voidptr, dst_f16 voidptr, n i64, stream voidptr) int
fn C.es_gdn_proj_keep_capture_v2(qkv voidptr, a_proj voidptr, b_proj voidptr, base_conv_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, d_slots &i32, slot i32, rows i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_step_proj_keep_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, spare_conv_state voidptr, spare_ssm_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, rows i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_proj_replay_v2(keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, d_slots &i32, slot i32, keep i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_step_v2_ckpt(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream voidptr) int
fn C.es_gdn_step_v2_f16state_ckpt(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream voidptr) int
fn C.es_moe_prealloc_workspace(max_rows i32, hidden_dim i32, top_k i32, stream voidptr) int
fn C.es_gemv_exl3_had_dual(x_f16 voidptr, trellis_a voidptr, suh_a voidptr, svh_a voidptr, y_a_f16 voidptr, n_a i32, bpw_a i32, trellis_b voidptr, suh_b voidptr, svh_b voidptr, y_b_f16 voidptr, n_b i32, bpw_b i32, rows i32, k i32, cb i32, stream voidptr) int
fn C.es_gemv_dense_dual(x_f16 voidptr, w_a_f16 voidptr, y_a_f16 voidptr, n_a i32, w_b_f16 voidptr, y_b_f16 voidptr, n_b i32, rows i32, k i32, stream voidptr) int
fn C.es_gemv_exl3_had_qkv_deinterleave(x_f16 voidptr, q_trellis voidptr, q_suh voidptr, q_svh voidptr, q_out_f16 voidptr, gate_out_f16 voidptr, q_n i32, q_bpw i32, head_dim i32, k_trellis voidptr, k_suh voidptr, k_svh voidptr, k_out_f16 voidptr, k_n i32, k_bpw i32, v_trellis voidptr, v_suh voidptr, v_svh voidptr, v_out_f16 voidptr, v_n i32, v_bpw i32, rows i32, k i32, cb i32, stream voidptr) int
fn C.es_gemv_exl3_argmax_f16(x_f16 voidptr, trellis voidptr, suh voidptr, svh voidptr, d_out_tok &i32, k i32, n i32, bpw i32, cb i32, d_hot_blocks &u16, num_hot_blocks i32, stream voidptr) int
fn C.es_moe_topk_with_shared_f32(hidden_f16 voidptr, router_w_f16 voidptr, shared_gate_w_f16 voidptr, out_expert_ids &i32, out_weights &f32, out_shared_gate &f32, rows i32, hidden_dim i32, num_experts i32, top_k i32, norm_topk_prob i32, stream voidptr) int
fn C.es_attn_sigmoid_gate_suh_had_f16(attn_f16 voidptr, gate_f16 voidptr, suh_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, stream voidptr) int
fn C.es_gdn_gated_rmsnorm_suh_had_v2_f16(y_f16 voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_f16 voidptr, rows i32, num_heads i32, head_dim i32, eps f32, is_sigmoid i32, stream voidptr) int
fn C.es_gr_apply_and_norm_quant_int8_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, rms_eps f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_gr_mix_int8_prenorm_f32(streams_f32 &f32, hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_gr_apply_and_norm_prefill_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, rms_eps f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_gr_mix_prenorm_f32(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, inject_w voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_ple_inject_slot_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, slot i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream voidptr) int
fn C.es_ple_inject_verify_slot_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, slot i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream voidptr) int
fn C.es_gdn_commit_step_all(base_conv voidptr, base_ssm voidptr, stage_conv voidptr, stage_ssm voidptr, step_idx i32, target_slot i32, max_slots i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, conv_elems_per_slot i64, ssm_elems_per_slot i64, num_layers i32, stream voidptr) int
fn C.es_gdn_commit_step_all_f16state(base_conv voidptr, base_ssm voidptr, stage_conv voidptr, stage_ssm voidptr, step_idx i32, target_slot i32, max_slots i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, conv_elems_per_slot i64, ssm_elems_per_slot i64, num_layers i32, stream voidptr) int
fn C.es_qk_norm_rope_kv_append_v3(q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, q_norm_w voidptr, k_norm_w voidptr, d_positions &i32, d_block_table &i32, d_page_fp16_slot &i32, max_blocks i32, k_nvfp4 voidptr, k_scales voidptr, v_nvfp4 voidptr, v_scales voidptr, k_fp16_ring voidptr, v_fp16_ring voidptr, k_mean_fp16 voidptr, rows i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, tail_pages i32, rotary_dim i32, theta f32, yarn_factor f32, yarn_mscale f32, orig_max f32, eps f32, unit_offset i32, k_pooled_minmax voidptr, d_slots &i32, qsa_max_blocks i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_wide_verify(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, local_tail_pages i32, rows i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_wide_verify_gated(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, local_tail_pages i32, rows i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_decode_mr_ex(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, prefer_shared_kv i32, stream voidptr) int
fn C.es_flash_attn_prefill_flat_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_decode_gated_suh_had(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, stream voidptr) int
fn C.es_gdn_step_v2_f16state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_gr_apply_down_up_int8_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_gdn_deltalog_step_f16state(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out voidptr, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_deltalog_step_f32(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out voidptr, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_deltalog_flush_all_f16state(base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, target_slot i32, max_slots i32, num_gdn_layers i32, kh i32, vh i32, dk i32, dv i32, window_w i32, stream voidptr) int
fn C.es_gdn_deltalog_flush_all_f32(base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, target_slot i32, max_slots i32, num_gdn_layers i32, kh i32, vh i32, dk i32, dv i32, window_w i32, stream voidptr) int
fn C.es_mtp_build_block_prototypes_exl3_f16(trellis voidptr, suh voidptr, svh voidptr, block_proto_f16 voidptr, k i32, n i32, bpw i32, cb i32, stream voidptr) int
fn C.es_mtp_select_hot_blocks_f16(x_f16 voidptr, block_proto_f16 voidptr, pinned_blocks &u16, num_pinned i32, out_hot_blocks &u16, num_hot_blocks i32, nb i32, hidden_dim i32, stream voidptr) int
fn C.es_nvfp4_dequant_kv_layer_f16_kvarn(k_nvfp4 voidptr, k_scales voidptr, k_mean_fp16 voidptr, k_std_fp16 voidptr, v_nvfp4 voidptr, v_scales voidptr, k_fp16_ring voidptr, v_fp16_ring voidptr, d_block_table &i32, d_page_fp16_slot &i32, k_flat_f16 voidptr, v_flat_f16 voidptr, kv_len i32, num_kv_heads i32, head_dim i32, page_size i32, tail_pages i32, stream voidptr) int
fn C.es_set_prefill_nvfp4_enabled(enabled i32)
fn C.es_get_prefill_nvfp4_enabled() i32
fn C.es_moe_spec_budget_f32(expert_ids &i32, expert_weights &f32, rows i32, stride i32, top_k i32, num_experts i32, budget_b i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_decode_tree(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, d_tree_mask &u16, stream voidptr) int
fn C.es_kv_compact_accepted_path(k_nvfp4 voidptr, k_scales_e4m3 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, d_block_table &i32, d_accept_path &i32, base_kv i32, keep_n i32, kv_num_layers i32, layer_k_stride i64, layer_ks_stride i64, layer_v_stride i64, layer_vs_stride i64, layer_sk_stride i64, max_seq_pages i32, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_ple_inject_verify_tree_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, d_parent_idx &i32, stream voidptr) int
fn C.es_ple_commit_verify_path_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, d_accept_path &i32, keep_n i32, conv_win i32, hc_hidden i32, stream voidptr) int
fn C.es_flash_attn_prefill_triangle_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, sink_tokens i32, window_tokens i32, last_full_tokens i32, stream voidptr) int
fn C.es_flash_attn_prefill_scored_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, d_block_scores &f32, stream voidptr) int
fn C.es_uniprefill_select_and_compact_f32(d_block_scores &f32, streams_f32 &f32, d_positions &i32, h_out_kept_rows &i32, rows i32, hidden_dim i32, hc_mult i32, block_size i32, sink_blocks i32, tail_blocks i32, keep_ratio f32, stream voidptr) int
fn C.es_kv_append_nvfp4_indexed(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &C.EsGraphDesc, d_positions &i32, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_gdn_state_quant_i8(ssm_f32 &f32, ssm_i8 &i8, ssm_scales &f32, num_rows i64, dv i32, stream voidptr) int
fn C.es_gdn_state_dequant_i8(ssm_i8 &i8, ssm_scales &f32, ssm_f32 &f32, num_rows i64, dv i32, stream voidptr) int
fn C.es_gdn_step_v2_int8state(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_i8 &i8, base_ssm_scales &f32, stage_conv_state voidptr, stage_ssm_i8 &i8, stage_ssm_scales &f32, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_build_draft_lm_head_32k_exl3(trellis voidptr, suh voidptr, svh voidptr, out_w_i8 &i8, out_scales_f16 voidptr, out_token_ids &i32, k i32, n i32, bpw i32, cb i32, draft_vocab_n i32, stream voidptr) int
fn C.es_draft_lm_head_32k_argmax_v2(x_f16 voidptr, draft_w_i8 &i8, draft_scales_f16 voidptr, draft_token_ids &i32, draft_vocab_n i32, full_trellis voidptr, full_suh voidptr, full_svh voidptr, d_supp_blocks &i32, d_num_supp_blocks &i32, k i32, n i32, bpw i32, cb i32, d_out_token &i32, stream voidptr) int
fn C.es_build_lm_head_screen_4bit_exl3(trellis voidptr, suh voidptr, svh voidptr, out_hi_nibbles &u8, out_scales_f16 voidptr, k i32, n i32, bpw i32, cb i32, stream voidptr) int
fn C.es_lm_head_screen_argmax_f16(x_f16 voidptr, hi_nibbles &u8, scales_f16 voidptr, full_trellis voidptr, full_suh voidptr, full_svh voidptr, k i32, n i32, bpw i32, cb i32, d_out_token &i32, stream voidptr) int
fn C.es_lm_head_screen_argmax_f16_rows(x_f16 voidptr, hi_nibbles &u8, scales_f16 voidptr, full_trellis voidptr, full_suh voidptr, full_svh voidptr, rows i32, k i32, n i32, bpw i32, cb i32, d_out_tokens &i32, stream voidptr) int
fn C.es_set_moe_ballot_verify_enabled(enabled i32)
fn C.es_get_moe_ballot_verify_enabled() i32
fn C.es_sample_top_k_p_raw_f16(logits_f16 voidptr, vocab_size i32, temperature f32, top_k i32, top_p f32, rng_seed u64, d_out_token &i32, stream voidptr) int
fn C.es_argmax_f16_rows(logits_f16 voidptr, d_out_tokens &i32, rows i32, vocab_size i32, stream voidptr) int
fn C.es_qsa_stage_and_pool_v2(k_new voidptr, k_pooled_minmax voidptr, d_seqlens &i32, d_slots &i32, bsz i32, new_tokens i32, max_blocks i32, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_qsa_topk_v3(q_f16 voidptr, k_minmax_f16 voidptr, d_seqlens &i32, d_slots &i32, d_topk_indices &i32, bsz i32, max_blocks i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, topk_n i32, stream voidptr) int
fn C.es_photon_tail_append_f16(k_new voidptr, v_new voidptr, k_fine_ring voidptr, v_fine_ring voidptr, d_positions &i32, rows i32, tail_cap i32, num_kv_heads i32, head_dim i32, stream voidptr) int
fn C.es_photon_select_pages_f16(q_f16 voidptr, k_coarse_f16 voidptr, d_seqlens &i32, d_topk_pages &i32, coarse_len i32, chunk_size i32, page_size i32, num_q_heads i32, num_kv_heads i32, head_dim i32, topk_pages i32, stream voidptr) int
fn C.es_gdn_v2_pack_int8_ef_from_f16(ssm_f16 voidptr, ssm_i8 &i8, ssm_scales &f32, ssm_err_i4 &u8, num_rows i64, dv i32, stream voidptr) int
fn C.es_gdn_v2_unpack_int8_ef_to_f16(ssm_i8 &i8, ssm_scales &f32, ssm_err_i4 &u8, ssm_f16 voidptr, num_rows i64, dv i32, stream voidptr) int
fn C.es_gdn_v2_decode_int8_ef_f16(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_i8 &i8, base_ssm_scales &f32, base_ssm_err_i4 &u8, stage_conv_state voidptr, stage_ssm_i8 &i8, stage_ssm_scales &f32, stage_ssm_err_i4 &u8, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_gdn_suffix_replay_f16(q_anchors voidptr, k_anchors voidptr, v_anchors voidptr, alpha_anchors &f32, beta_anchors &f32, state_out_f16 voidptr, n_anchors int, nh_v int, nh_k int, dk int, dv int, stream voidptr) int
fn C.es_gdn_unwrite_track_delta_f16(u_buf_f32 voidptr, k_f16 voidptr, alpha f32, beta f32, nh_v int, nh_k int, dk int, rank int, stream voidptr) int
fn C.es_gdn_unwrite_apply_f16(state_f16 voidptr, u_buf_f32 voidptr, v_buf_f32 voidptr, nh_v int, dk int, dv int, rank int, stream voidptr) int
fn C.es_set_nvfp4_4over6_enabled(en int)
fn C.es_get_nvfp4_4over6_enabled() int
fn C.es_set_moe_lda_enabled(en int)
fn C.es_get_moe_lda_enabled() int
fn C.es_hydragen_shared_prefix_qsa_f16(q_f16 voidptr, k_nvfp4 voidptr, k_scales voidptr, k_mean voidptr, v_nvfp4 voidptr, v_scales voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, shared_page_ids &i32, n_shared_pages int, shared_len int, b int, num_q_heads int, num_kv_heads int, head_dim int, page_size int, scale f32, o_prefix_f16 voidptr, lse_prefix_f32 &f32, stream voidptr) int
fn C.es_hydragen_merge_prefix_suffix_f16(o_pfx_f16 voidptr, lse_pfx &f32, o_sfx_f16 voidptr, lse_sfx &f32, o_out_f16 voidptr, b int, num_q_heads int, head_dim int, stream voidptr) int
fn C.es_relaxkv_rerope_k_f16(k_in_f16 voidptr, k_out_f16 voidptr, num_tokens int, num_kv_heads int, head_dim int, rot_dim int, delta_pos int, rope_theta f32, yarn_mscale f32, stream voidptr) int
fn C.es_specache_pack_k_2bit(k_page_mean_f16 voidptr, out_codes_2bit &u8, out_scale_zero_f16 voidptr, num_pages int, num_kv_heads int, head_dim int, stream voidptr) int
fn C.es_specache_score_pages_2bit(q_f16 voidptr, codes_2bit &u8, scale_zero_f16 voidptr, out_scores_f32 &f32, num_pages int, num_q_heads int, num_kv_heads int, head_dim int, stream voidptr) int
fn C.es_pillar_accumulate_scores_f16(verify_page_scores &f32, ema_page_scores &f32, num_pages int, ema_decay f32, stream voidptr) int
fn C.es_pillar_select_topk_pages(ema_page_scores &f32, out_page_indices &i32, num_pages int, top_k int, sink_pages int, recent_pages int, stream voidptr) int
fn C.es_apply_logit_bias_f32(logits &f32, d_ids &i32, d_deltas &f32, n i32, vocab_size i32, stream voidptr) int
fn C.es_gdn_state_i8_dequant_f16(ssm_i8 &i8, ssm_scales voidptr, ssm_f16_out voidptr, num_rows i32, dv i32, stream voidptr) int
fn C.es_eg2_is_unified_memory() int
fn C.es_eg2_gemm_f32(x &f32, w &f32, y &f32, rows int, in_dim int, out_dim int, stream voidptr) int
fn C.es_eg2_rmsnorm_f32(x &f32, w &f32, out &f32, rows int, dim int, eps f32, stream voidptr) int
fn C.es_eg2_rmsnorm_res_scale_f32(x &f32, w &f32, residual &f32, rows int, dim int, eps f32, layer_scale f32, stream voidptr) int
fn C.es_eg2_rope_f32(vec &f32, seq_len int, n_heads int, head_dim int, theta f32, stream voidptr) int
fn C.es_eg2_geglu_tanh_f32(gate &f32, up &f32, out &f32, n int, stream voidptr) int
fn C.es_eg2_attn_bidir_f32(q &f32, k &f32, v &f32, mask &u8, out &f32, seq_len int, n_heads int, n_kv_heads int, head_dim int, window_size int, scale f32, stream voidptr) int
fn C.es_eg2_mean_pool_l2_f32(hidden &f32, mask &u8, proj_w &f32, out &f32, seq_len int, hidden_dim int, out_dim int, stream voidptr) int
fn C.es_eg2_dequant_exl3_had_f32(trellis &u32, suh voidptr, svh voidptr, w_out_f32 &f32, k_dim int, n_dim int, bpw int, cb int, stream voidptr) int
fn C.es_set_sealkv_max_splits(max_splits i32)
fn C.es_async_attn_shift_prefill_f16(in_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, shift_n i32, stream voidptr) i32
fn C.es_vision_layernorm_f16(dst_f16 voidptr, src_f16 voidptr, w_f16 voidptr, b_f16 voidptr, rows int, dim int, eps f32, stream voidptr) int
fn C.es_vision_add_bias_f16(dst_f16 voidptr, bias_f16 voidptr, rows int, dim int, stream voidptr) int
fn C.es_vision_add_residual_f16(dst_f16 voidptr, add_f16 voidptr, n int, stream voidptr) int
fn C.es_vision_gelu_tanh_f16(dst_f16 voidptr, src_f16 voidptr, n int, stream voidptr) int
fn C.es_vision_rope_2d_f16(q_f16 voidptr, k_f16 voidptr, inv_freq_f32 voidptr, seq_len int, num_heads int, head_dim int, stream voidptr) int
fn C.es_vision_sdpa_f16(out_f16 voidptr, q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, seq_len int, num_heads int, head_dim int, stream voidptr) int
fn C.es_vision_bf16_to_f16(dst_f16 voidptr, src_bf16 voidptr, n int, stream voidptr) int
fn C.es_vision_split_qkv_f16(q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, qkv_f16 voidptr, seq_len int, hidden_size int, stream voidptr) int
fn C.es_vision_resize_norm_patchify_f16(dst_patches_f16 voidptr, src_rgb_u8 &u8, src_h int, src_w int, dst_h int, dst_w int, patch_size int, merge_size int, temporal_patch_size int, mean0 f32, mean1 f32, mean2 f32, inv_std0 f32, inv_std1 f32, inv_std2 f32, stream voidptr) int
fn C.es_rope_mrope_3d_yarn_f16(q_f16 voidptr, k_f16 voidptr, pos_t &i32, pos_h &i32, pos_w &i32, n_toks int, n_q_heads int, n_kv_heads int, head_dim int, rot_dim int, sec_t int, sec_h int, sec_w int, rope_theta f32, yarn_factor f32, yarn_attn_factor f32, beta_fast f32, beta_slow f32, orig_max_pos int, stream voidptr) int
fn C.es_dflash2_tap_hc_mean_bf16(streams_f32 &f32, hidden_f16 voidptr, tap_out voidptr, bsz int, rows int, num_streams int, hidden_dim int, tap_slot int, num_taps int, stream voidptr) int
fn C.es_dflash2_dynamic_conv_bf16(x_in voidptr, base_kernel voidptr, dyn_proj_out voidptr, x_out voidptr, bsz int, block_size int, hidden_dim int, group_size int, kernel_size int, side int, stream voidptr) int
fn C.es_dflash2_kv_ring_append_bf16(k_new voidptr, v_new voidptr, k_ring voidptr, v_ring voidptr, k_norm_w voidptr, slot_ids &i32, ring_pos &i32, bsz int, n_new int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream voidptr) int
fn C.es_dflash2_bidir_sliding_attn_bf16(q_in voidptr, k_block voidptr, v_block voidptr, k_ring voidptr, v_ring voidptr, q_norm_w voidptr, k_norm_w voidptr, slot_ids &i32, ctx_lens &i32, base_pos &i32, attn_out voidptr, bsz int, block_size int, num_q_heads int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream voidptr) int
fn C.es_dflash2_select_chain_bf16(logits_f32 &f32, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, vocab_size int, selector_rank int, top_k int, stream voidptr) int
fn C.es_dflash2_select_chain_f16(logits_f16 voidptr, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, vocab_size int, selector_rank int, top_k int, has_root_row int, scratch_buf voidptr, stream voidptr) int
fn C.es_dflash2_select_chain_f16_mapped(logits_f16 voidptr, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, vocab_map &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, short_vocab_size int, full_vocab_size int, selector_rank int, top_k int, has_root_row int, scratch_buf voidptr, stream voidptr) int
fn C.es_dflash2_draft_lm_head_32k_f16(x_f16 voidptr, draft_w_i8 &i8, draft_scales_f16 voidptr, out_logits_f16 voidptr, rows i32, k_dim i32, draft_vocab_n i32, stream voidptr) int
fn C.es_dflash2_select_tree_bf16(logits_f32 &f32, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_token i32, out_tokens &i32, out_parents &i32, out_scores &f32, out_count &int, block_size int, vocab_size int, selector_rank int, top_k int, max_nodes int, branch_factor int, stream voidptr) int
fn C.es_dflash2_select_tree_f16_mapped(logits_f16 voidptr, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_token i32, vocab_map &i32, out_tokens &i32, out_parents &i32, out_scores &f32, out_count &int, block_size int, short_vocab_size int, full_vocab_size int, selector_rank int, top_k int, max_nodes int, branch_factor int, has_root_row int, scratch_buf voidptr, stream voidptr) int
fn C.es_dflash2_embed_block_bf16(d_root_tokens &i32, mask_token_id i32, target_embed_f16 voidptr, x_out_bf16 voidptr, bsz i32, block_size i32, hidden_dim i32, vocab_size i32, stream voidptr) int
fn C.es_dflash2_swiglu_bf16(gate_bf16 voidptr, up_bf16 voidptr, out_bf16 voidptr, rows i32, inter_dim i32, stream voidptr) int
fn C.es_dflash2_residual_add_bf16(dst_bf16 voidptr, addend_bf16 voidptr, elems i32, stream voidptr) int
fn C.es_dflash2_cast_bf16_to_f16(src_bf16 voidptr, dst_f16 voidptr, elems i32, stream voidptr) int
fn C.es_gdn_tree_verify_strahler_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, parent_idx &i32, d_slots &i32, slot i32, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, out voidptr, num_nodes i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_tree_keep_commit_v2(keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, accepted_nodes &i32, d_slots &i32, slot i32, keep i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_proj_replay_many_v2(keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, d_slots &i32, d_keep &i32, num_lanes i32, lane_proj_stride i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_nvfp4_paged_prefill_gqa_tc(q voidptr, k_nvfp4 voidptr, k_scales voidptr, k_mean voidptr, v_nvfp4 voidptr, v_scales voidptr, page_fp16_buf voidptr, page_fp16_slot &i32, block_table &i32, out voidptr, rows i32, start_pos i32, kv_len i32, max_seq_pages i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, topk_indices &i32, topk_k i32, stream voidptr) int
fn C.es_gdn_prefill_kh_direct_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_step_v2_fp8s_state(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, base_ssm_scales voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, stage_ssm_scales voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, mode i32, fp32_mask u64, stream voidptr) int
fn C.es_gr_apply_and_norm_inject_prefill_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, inject_w voidptr, inject_is_bf16 i32, rms_eps f32, post_out &f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_gr_apply_down_up_int8_f16inj_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int

pub fn is_cuda_enabled() bool {
	$if cuda ? {
		return true
	}
	return false
}

pub fn device_count() int {
	$if cuda ? {
		mut cnt := 0
		if C.cudaGetDeviceCount(&cnt) == 0 {
			return cnt
		}
	}
	return 0
}

pub fn mem_info_bytes() !(u64, u64) {
	$if cuda ? {
		mut free_b := u64(0)
		mut total_b := u64(0)
		rc := C.cudaMemGetInfo(&free_b, &total_b)
		if rc != 0 {
			return error('cudaMemGetInfo failed: rc=${rc}')
		}
		return free_b, total_b
	}
	return u64(0), u64(0)
}

pub fn malloc_device(bytes u64) !voidptr {
	if bytes == 0 {
		return unsafe { nil }
	}
	$if cuda ? {
		mut ptr := voidptr(unsafe { nil })
		rc := C.cudaMalloc(&ptr, bytes)
		if rc != 0 {
			return error('cudaMalloc(${bytes}) failed: rc=${rc}')
		}
		return ptr
	}
	return error('cudaMalloc unavailable in CPU stub build')
}

pub fn free_device(ptr voidptr) {
	if ptr == unsafe { nil } {
		return
	}
	$if cuda ? {
		C.cudaFree(ptr)
	}
}

pub fn malloc_host_pinned(bytes u64) !voidptr {
	if bytes == 0 {
		return unsafe { nil }
	}
	$if cuda ? {
		mut ptr := voidptr(unsafe { nil })
		rc := C.cudaHostAlloc(&ptr, bytes, 0)
		if rc != 0 {
			return error('cudaHostAlloc(${bytes}) failed: rc=${rc}')
		}
		return ptr
	}
	return error('cudaHostAlloc unavailable in CPU stub build')
}

pub fn free_host_pinned(ptr voidptr) {
	if ptr == unsafe { nil } {
		return
	}
	$if cuda ? {
		C.cudaFreeHost(ptr)
	}
}

pub fn memcpy_async(dst voidptr, src voidptr, bytes u64, kind int, stream Stream) int {
	if bytes == 0 {
		return 0
	}
	$if cuda ? {
		return C.cudaMemcpyAsync(dst, src, bytes, kind, stream)
	}
	_ = dst
	_ = src
	_ = kind
	_ = stream
	return 0
}

pub fn memset_async(dst voidptr, val int, bytes u64, stream Stream) int {
	if bytes == 0 {
		return 0
	}
	$if cuda ? {
		return C.cudaMemsetAsync(dst, val, bytes, stream)
	}
	_ = dst
	_ = val
	_ = stream
	return 0
}

pub fn stream_synchronize(stream Stream) int {
	$if cuda ? {
		return C.cudaStreamSynchronize(stream)
	}
	_ = stream
	return 0
}

pub struct StreamPair {
pub:
	compute     Stream
	dma         Stream
	dma_ev      Event
	aux         Stream
	aux_fork_ev Event
	aux_join_ev Event
}

pub fn new_stream_pair() StreamPair {
	$if cuda ? {
		mut c_st := voidptr(unsafe { nil })
		mut d_st := voidptr(unsafe { nil })
		mut ev := voidptr(unsafe { nil })
		mut a_st := voidptr(unsafe { nil })
		mut af_ev := voidptr(unsafe { nil })
		mut aj_ev := voidptr(unsafe { nil })
		C.cudaStreamCreateWithPriority(&c_st, 0, 0)
		C.cudaStreamCreateWithPriority(&d_st, 0, -1)
		C.cudaEventCreateWithFlags(&ev, 2)
		C.cudaStreamCreateWithPriority(&a_st, 1, 0)
		C.cudaEventCreateWithFlags(&af_ev, 2)
		C.cudaEventCreateWithFlags(&aj_ev, 2)
		return StreamPair{
			compute:     c_st
			dma:         d_st
			dma_ev:      ev
			aux:         a_st
			aux_fork_ev: af_ev
			aux_join_ev: aj_ev
		}
	}
	return StreamPair{
		compute:     unsafe { nil }
		dma:         unsafe { nil }
		dma_ev:      unsafe { nil }
		aux:         unsafe { nil }
		aux_fork_ev: unsafe { nil }
		aux_join_ev: unsafe { nil }
	}
}

pub fn (mut sp StreamPair) destroy() {
	$if cuda ? {
		if sp.aux_join_ev != unsafe { nil } {
			C.cudaEventDestroy(sp.aux_join_ev)
		}
		if sp.aux_fork_ev != unsafe { nil } {
			C.cudaEventDestroy(sp.aux_fork_ev)
		}
		if sp.aux != unsafe { nil } {
			C.cudaStreamDestroy(sp.aux)
		}
		if sp.dma_ev != unsafe { nil } {
			C.cudaEventDestroy(sp.dma_ev)
		}
		if sp.dma != unsafe { nil } {
			C.cudaStreamDestroy(sp.dma)
		}
		if sp.compute != unsafe { nil } {
			C.cudaStreamDestroy(sp.compute)
		}
	}
}

pub fn (sp &StreamPair) fork_aux() {
	$if cuda ? {
		if sp.aux != unsafe { nil } && sp.aux_fork_ev != unsafe { nil } {
			C.cudaEventRecord(sp.aux_fork_ev, sp.compute)
			C.cudaStreamWaitEvent(sp.aux, sp.aux_fork_ev, 0)
		}
	}
}

pub fn (sp &StreamPair) join_aux() {
	$if cuda ? {
		if sp.aux != unsafe { nil } && sp.aux_join_ev != unsafe { nil } {
			C.cudaEventRecord(sp.aux_join_ev, sp.aux)
			C.cudaStreamWaitEvent(sp.compute, sp.aux_join_ev, 0)
		}
	}
}

pub fn stream_create_non_blocking() Stream {
	$if cuda ? {
		mut s := voidptr(unsafe { nil })
		C.cudaStreamCreateWithPriority(&s, 1, 0)
		return s
	}
	return unsafe { nil }
}

pub fn stream_destroy(s Stream) {
	$if cuda ? {
		if s != unsafe { nil } {
			C.cudaStreamDestroy(s)
		}
	}
}

pub fn memcpy_2d_async(dst voidptr, dpitch u64, src voidptr, spitch u64, width u64, height u64, kind int, stream Stream) int {
	$if cuda ? {
		return C.cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream)
	}
	return 0
}

pub fn (sp &StreamPair) dma_h2d_sync(dst voidptr, src voidptr, bytes u64) int {
	$if cuda ? {
		if bytes == 0 {
			return 0
		}
		if sp.dma_ev != unsafe { nil } {
			C.cudaEventRecord(sp.dma_ev, sp.compute)
			C.cudaStreamWaitEvent(sp.dma, sp.dma_ev, 0)
		}
		rc := C.cudaMemcpyAsync(dst, src, bytes, cuda_memcpy_host_to_device, sp.dma)
		if rc != 0 {
			return rc
		}
		rc_sync := C.cudaStreamSynchronize(sp.dma)
		if rc_sync != 0 {
			return rc_sync
		}
		return 0
	}
	_ = dst
	_ = src
	_ = bytes
	return 0
}

pub fn (sp &StreamPair) dma_d2h_sync(dst voidptr, src voidptr, bytes u64) int {
	$if cuda ? {
		if bytes == 0 {
			return 0
		}
		C.cudaEventRecord(sp.dma_ev, sp.compute)
		C.cudaStreamWaitEvent(sp.dma, sp.dma_ev, 0)
		rc := C.cudaMemcpyAsync(dst, src, bytes, cuda_memcpy_device_to_host, sp.dma)
		if rc != 0 {
			return rc
		}
		return C.cudaStreamSynchronize(sp.dma)
	}
	_ = dst
	_ = src
	_ = bytes
	return 0
}

pub fn (sp &StreamPair) record_dma_wait_compute() {
	$if cuda ? {
		if sp.dma_ev != unsafe { nil } {
			C.cudaEventRecord(sp.dma_ev, sp.dma)
			C.cudaStreamWaitEvent(sp.compute, sp.dma_ev, 0)
		}
	}
}

pub fn event_create() Event {
	$if cuda ? {
		mut ev := voidptr(unsafe { nil })
		if C.cudaEventCreateWithFlags(&ev, 2) == 0 {
			return ev
		}
	}
	return unsafe { nil }
}

pub fn event_destroy(ev Event) {
	$if cuda ? {
		if ev != unsafe { nil } {
			C.cudaEventDestroy(ev)
		}
	}
	_ = ev
}

pub fn event_record(ev Event, stream Stream) int {
	$if cuda ? {
		if ev != unsafe { nil } {
			return C.cudaEventRecord(ev, stream)
		}
	}
	_ = ev
	_ = stream
	return 0
}

pub fn event_synchronize(ev Event) int {
	$if cuda ? {
		if ev != unsafe { nil } {
			return C.cudaEventSynchronize(ev)
		}
	}
	_ = ev
	return 0
}

pub fn memcpy_sync(dst voidptr, src voidptr, bytes u64, kind int) int {
	$if cuda ? {
		if bytes == 0 {
			return 0
		}
		return C.cudaMemcpy(dst, src, bytes, kind)
	}
	_ = dst
	_ = src
	_ = bytes
	_ = kind
	return 0
}

// Kernel ABI wrappers
pub fn gemv_exl3_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream Stream) int {
	return C.es_gemv_exl3_had(x, trellis, suh, svh, work_x, y, rows, k_dim, n_dim, bits_per_weight, codebook_id, stream)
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

pub fn nvfp4_paged_attn_decode(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, stream)
}

pub fn nvfp4_mirror_page(k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, desc &C.EsGraphDesc, page_idx i32, phys i32, slot i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_nvfp4_mirror_page(k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, desc, page_idx, phys, slot, num_kv_heads, head_dim, page_size, stream)
}

pub fn nvfp4_paged_attn_prefill(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, total_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream Stream) int {
	return C.es_nvfp4_paged_attn_prefill(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, stream)
}

// gdn_step_v2 wraps the GDN ABI v2 kernel (Phase-1 item 4). See es_kernels.h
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

pub fn kv_append_fp16(k_new voidptr, v_new voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_kv_append_fp16(k_new, v_new, sealkv_fp16, page_fp16_slot, desc, num_kv_heads, head_dim, page_size, stream)
}

pub fn kv_append_nvfp4(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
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
	return C.es_host_alloc_mapped(host_ptr, dev_ptr, bytes)
}

pub fn host_free_mapped(host_ptr voidptr) int {
	return C.es_host_free_mapped(host_ptr)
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

pub fn ple_inject_verify_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream Stream) int {
	return C.es_ple_inject_verify_f32(streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w, conv1d_w, conv_state, d_slots, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream)
}

pub fn ple_commit_verify_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, keep_n i32, conv_win i32, hc_hidden i32, stream Stream) int {
	return C.es_ple_commit_verify_f32(conv_state_dev, stage_conv_state_dev, keep_n, conv_win, hc_hidden, stream)
}

pub fn cast_bf16_to_f16(src_bf16 voidptr, dst_f16 voidptr, n i64, stream Stream) int {
	return C.es_cast_bf16_to_f16(src_bf16, dst_f16, n, stream)
}

pub fn gdn_proj_keep_capture_v2(qkv voidptr, a_proj voidptr, b_proj voidptr, base_conv_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, d_slots &i32, slot i32, rows i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, layer_idx i32, stream Stream) int {
	return C.es_gdn_proj_keep_capture_v2(qkv, a_proj, b_proj, base_conv_state, keep_qkv, keep_a, keep_b, conv_hist_init, d_slots, slot, rows, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, layer_idx, stream)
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

pub fn nvfp4_paged_attn_wide_verify(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, local_tail_pages i32, rows i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_wide_verify(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, local_tail_pages, rows, stream)
}

pub fn nvfp4_paged_attn_wide_verify_gated(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, local_tail_pages i32, rows i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_wide_verify_gated(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, gate_buf, o_suh, out_had, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, local_tail_pages, rows, stream)
}

pub fn nvfp4_paged_attn_decode_mr_ex(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, prefer_shared_kv i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode_mr_ex(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, rows, prefer_shared_kv, stream)
}

pub fn flash_attn_prefill_flat_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, stream Stream) int {
	return C.es_flash_attn_prefill_flat_f16(q_f16, k_flat_f16, v_flat_f16, out_f16, q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset, stream)
}

pub fn nvfp4_paged_attn_decode_gated_suh_had(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode_gated_suh_had(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, gate_buf, o_suh, out_had, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k, stream)
}

pub fn gdn_step_v2_f16state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_v2_f16state_fused_norm_had(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out_y_scratch, z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn gr_apply_down_up_int8_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream Stream) int {
	return C.es_gr_apply_down_up_int8_f32(streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, down_i8, down_sc, up_i8, up_sc, inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream)
}

pub fn gdn_deltalog_step_f16state(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out voidptr, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream Stream) int {
	return C.es_gdn_deltalog_step_f16state(qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias, base_conv_state, base_ssm_state, conv_ring, deltalog_k, deltalog_delta, deltalog_g, d_log_len, d_slots, d_parent_idx, out, bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream)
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

pub fn moe_spec_budget_f32(expert_ids &i32, expert_weights &f32, rows i32, stride i32, top_k i32, num_experts i32, budget_b i32, stream Stream) int {
	return C.es_moe_spec_budget_f32(expert_ids, expert_weights, rows, stride, top_k, num_experts, budget_b, stream)
}

pub fn nvfp4_paged_attn_decode_tree(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, d_tree_mask &u16, stream Stream) int {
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

pub fn kv_append_nvfp4_indexed(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &C.EsGraphDesc, d_positions &i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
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

pub fn rope_mrope_3d_yarn_f16(q_f16 voidptr, k_f16 voidptr, pos_t &i32, pos_h &i32, pos_w &i32, n_toks int, n_q_heads int, n_kv_heads int, head_dim int, rot_dim int, sec_t int, sec_h int, sec_w int, rope_theta f32, yarn_factor f32, yarn_attn_factor f32, beta_fast f32, beta_slow f32, orig_max_pos int, stream Stream) int {
	return C.es_rope_mrope_3d_yarn_f16(q_f16, k_f16, pos_t, pos_h, pos_w, n_toks, n_q_heads, n_kv_heads, head_dim, rot_dim, sec_t, sec_h, sec_w, rope_theta, yarn_factor, yarn_attn_factor, beta_fast, beta_slow, orig_max_pos, stream)
}

pub fn stream_begin_capture(stream Stream) int {
	$if cuda ? {
		return C.cudaStreamBeginCapture(stream, cuda_stream_capture_mode_relaxed)
	}
	_ = stream
	return 0
}

pub fn stream_end_capture_and_instantiate(stream Stream, out_graph &Graph, out_exec &GraphExec) int {
	$if cuda ? {
		mut gr := voidptr(unsafe { nil })
		rc_end := C.cudaStreamEndCapture(stream, &gr)
		if rc_end != 0 {
			return rc_end
		}
		mut ex := voidptr(unsafe { nil })
		rc_inst := C.cudaGraphInstantiate(&ex, gr, 0)
		if rc_inst != 0 {
			C.cudaGraphDestroy(gr)
			return rc_inst
		}
		unsafe {
			*out_graph = gr
			*out_exec = ex
		}
		return 0
	}
	_ = stream
	_ = out_graph
	_ = out_exec
	return 0
}

pub fn graph_launch(exec GraphExec, stream Stream) int {
	$if cuda ? {
		if exec != unsafe { nil } {
			return C.cudaGraphLaunch(exec, stream)
		}
	}
	_ = exec
	_ = stream
	return 0
}

pub fn graph_destroy_pair(graph Graph, exec GraphExec) {
	$if cuda ? {
		if exec != unsafe { nil } {
			C.cudaGraphExecDestroy(exec)
		}
		if graph != unsafe { nil } {
			C.cudaGraphDestroy(graph)
		}
	}
	_ = graph
	_ = exec
}

// CUDA Graph bucket capture & replay runner keyed by (bucket_rows, max_seq_pages)
// plus exact token width (':w<rows>') only when I-1 multi-row extents are armed
// (EXL3_DEV_EXTENTS); with the gate OFF keys and graphs are identical to before.
pub struct GraphBucketKey {
pub:
	bucket_rows          int
	max_seq_pages        int
	rows                 int  // 0 = legacy single-width key; >0 = exact capture width
	bsz                  int  // 0/1 = single-sequence; >1 = multi-lane batched decode
	full_greedy          bool // true = graph captures layers + final collapse/norm + lm_head + cast + greedy argmax
	staged_gdn           bool // true = GDN staged_mode=1 (writes stage_*), false = base_*
	use_qsa_topk         bool // true = QSA top-K paged attention path active
	gdn_state_ef_enabled bool // true = GDN INT8 error-feedback decode path active
	long_kv              bool // true = KV length >= 2048 (HBM-bound long context)
	photon_active        bool // true = PHOTON coarse-to-fine page selection active
	slot_id              int  // >0 when verify_ckpt or multi-row PLE bakes slot0 into graph
	rope_pos_active      bool // true = separate M-RoPE d_rope_positions active (non-fused KV append)
	dflash_active        bool // true = DFlash2 target-layer tap active inside graph
	tree_verify          bool // true = tree-verify QSA mask, GDN Strahler, PLE tree conv
}

pub fn (k GraphBucketKey) str_key() string {
	mut base := if k.rows > 0 {
		'${k.bucket_rows}:${k.max_seq_pages}:w${k.rows}'
	} else {
		'${k.bucket_rows}:${k.max_seq_pages}'
	}
	if k.bsz > 1 {
		base += ':b${k.bsz}'
	}
	if k.full_greedy {
		base += ':fg'
	}
	if k.staged_gdn {
		base += ':sg'
	}
	if k.use_qsa_topk {
		base += ':qsa'
	}
	if k.gdn_state_ef_enabled {
		base += ':ef'
	}
	if k.long_kv {
		base += ':lkv'
	}
	if k.photon_active {
		base += ':ph'
	}
	if k.slot_id > 0 { base += ':sl${k.slot_id}' }
	if k.rope_pos_active { base += ':rp' }
	if k.dflash_active { base += ':df' }
	if k.tree_verify { base += ':tv' }
	return base
}

pub fn (k GraphBucketKey) shape_key() string {
	mut base := if k.rows > 0 {
		'${k.bucket_rows}:${k.max_seq_pages}:w${k.rows}'
	} else {
		'${k.bucket_rows}:${k.max_seq_pages}'
	}
	if k.bsz > 1 {
		base += ':b${k.bsz}'
	}
	if k.full_greedy {
		base += ':fg'
	}
	if k.staged_gdn {
		base += ':sg'
	}
	if k.use_qsa_topk {
		base += ':qsa'
	}
	if k.gdn_state_ef_enabled {
		base += ':ef'
	}
	if k.long_kv {
		base += ':lkv'
	}
	if k.photon_active { base += ':ph' }
	if k.rope_pos_active { base += ':rp' }
	if k.dflash_active { base += ':df' }
	if k.tree_verify { base += ':tv' }
	return base
}

pub fn (k GraphBucketKey) moving_key() string {
	return 'sl${k.slot_id}'
}

pub struct GraphBucketEntry {
pub:
	key GraphBucketKey
pub mut:
	graph        Graph
	exec         GraphExec
	desc         C.EsGraphDesc
	captured     bool
	replay_count u64
	last_used    u64
	host_seqlens []i32
	host_table   []i32
	host_row_ids []i32
}

pub struct GraphBucketRunner {
pub:
	buckets       []int
	max_seq_pages int
pub mut:
	max_cached_graphs     int         = 48
	tier_ways             int         = 4
	sighting_need         int         = 2
	use_clock             u64
	entries               map[string]GraphBucketEntry
	sightings             map[string]int
	capture_mu            &sync.Mutex = sync.new_mutex()
	capture_locked        bool
	cooldown_until_ms     i64
	capture_fail_count    int
	cooldown_ms           i64 = 250
	aux_stream            Stream
	dma_stream            Stream
	exec_update_hits      u64
	exec_update_fallbacks u64
	tier_evictions        u64
	d_lane_slots          &i32 = unsafe { nil }
	lane_table_cap        int
	host_lane_slots       []i32
}

pub fn new_graph_bucket_runner(buckets []int, max_seq_pages int) GraphBucketRunner {
	mut sorted := buckets.clone()
	sorted.sort()
	return GraphBucketRunner{
		buckets:       sorted
		max_seq_pages: max_seq_pages
		entries:       map[string]GraphBucketEntry{}
		sightings:     map[string]int{}
		capture_mu:    sync.new_mutex()
	}
}

// should_capture gates graph capture behind a sighting threshold (default 2) so
// one-shot transient shapes do not pollute the graph cache.
pub fn (mut r GraphBucketRunner) should_capture(key GraphBucketKey) bool {
	sk := key.str_key()
	if e := r.entries[sk] {
		if e.captured {
			return false
		}
	}
	need := if key.rows >= 16 && key.rows == key.bucket_rows { 1 } else if r.sighting_need > 0 { r.sighting_need } else { 1 }
	cnt := (r.sightings[sk] or { 0 }) + 1
	r.sightings[sk] = cnt
	return cnt >= need
}

// stage_lane_table uploads per-lane slot IDs to a fixed device buffer so multi-lane
// decode graphs can share a single shape entry without baking slot_id into the key.
pub fn (mut r GraphBucketRunner) stage_lane_table(slots []i32, stream Stream) !&i32 {
	if slots.len == 0 {
		return r.d_lane_slots
	}
	r.host_lane_slots = slots.clone()
	if !is_cuda_enabled() {
		return r.d_lane_slots
	}
	if slots.len > r.lane_table_cap || r.d_lane_slots == unsafe { nil } {
		mut new_cap := if r.lane_table_cap > 0 { r.lane_table_cap } else { 8 }
		for new_cap < slots.len {
			new_cap *= 2
		}
		new_ptr := &i32(malloc_device(u64(new_cap) * 4)!)
		if r.d_lane_slots != unsafe { nil } {
			r.invalidate_captured()
			free_device(r.d_lane_slots)
		}
		r.d_lane_slots = new_ptr
		r.lane_table_cap = new_cap
	}
	rc := memcpy_async(r.d_lane_slots, r.host_lane_slots.data, u64(slots.len) * 4,
		cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		return error('stage_lane_table H2D failed: rc=${rc}')
	}
	return r.d_lane_slots
}

// evict_shape_tier_if_full enforces a 2-tier (shape, moving) N-way LRU (default 4 ways
// per shape_key) so moving variants cannot crowd out other shapes.
fn (mut r GraphBucketRunner) evict_shape_tier_if_full(key GraphBucketKey) {
	ways := if r.tier_ways > 0 { r.tier_ways } else { 4 }
	target_shape := key.shape_key()
	exclude_key := key.str_key()
	for {
		mut shape_n := 0
		mut oldest_k := ''
		mut oldest_ts := u64(0xFFFFFFFFFFFFFFFF)
		for k, e in r.entries {
			if k == exclude_key || !e.captured {
				continue
			}
			if e.key.shape_key() != target_shape {
				continue
			}
			shape_n++
			if e.last_used < oldest_ts {
				oldest_ts = e.last_used
				oldest_k = k
			}
		}
		if shape_n < ways || oldest_k.len == 0 {
			break
		}
		mut ev := r.entries[oldest_k] or { break }
		$if cuda ? {
			if ev.exec != unsafe { nil } {
				C.cudaGraphExecDestroy(ev.exec)
				ev.exec = unsafe { nil }
			}
			if ev.graph != unsafe { nil } {
				C.cudaGraphDestroy(ev.graph)
				ev.graph = unsafe { nil }
			}
		}
		ev.captured = false
		r.entries[oldest_k] = ev
		r.tier_evictions++
	}
}

pub fn (mut r GraphBucketRunner) attach_streams(sp StreamPair) {
	r.aux_stream = sp.aux
	r.dma_stream = sp.dma
}

pub fn (r &GraphBucketRunner) select_bucket(active_rows int) int {
	if active_rows <= 0 {
		return 0
	}
	for b in r.buckets {
		if b >= active_rows {
			return b
		}
	}
	return 0
}

pub fn (mut r GraphBucketRunner) get_or_alloc(key GraphBucketKey) !&GraphBucketEntry {
	sk := key.str_key()
	if sk !in r.entries {
		mut d_seqlens := &i32(unsafe { nil })
		mut d_table := &i32(unsafe { nil })
		mut d_rows := &i32(unsafe { nil })
		if is_cuda_enabled() && key.bucket_rows > 0 && key.max_seq_pages > 0 {
			d_seqlens = &i32(malloc_device(u64(key.bucket_rows) * 4)!)
			d_table = &i32(malloc_device(u64(key.bucket_rows) * u64(key.max_seq_pages) * 4)!)
			d_rows = &i32(malloc_device(u64(key.bucket_rows) * 4)!)
		}
		r.entries[sk] = GraphBucketEntry{
			key:          key
			desc:         C.EsGraphDesc{
				active_rows:     0
				bucket_rows:     i32(key.bucket_rows)
				max_seq_pages:   i32(key.max_seq_pages)
				extra_tokens:    1
				d_cache_seqlens: d_seqlens
				d_block_table:   d_table
				d_row_ids:       d_rows
			}
			host_seqlens: []i32{len: key.bucket_rows}
			host_table:   []i32{len: key.bucket_rows * key.max_seq_pages}
			host_row_ids: []i32{len: key.bucket_rows}
		}
	}
	return unsafe { &r.entries[sk] }
}

fn (mut r GraphBucketRunner) evict_lru_if_full(exclude_key string) {
	if r.max_cached_graphs <= 0 {
		return
	}
	for {
		mut captured_n := 0
		mut oldest_k := ''
		mut oldest_ts := u64(0xFFFFFFFFFFFFFFFF)
		for k, e in r.entries {
			if k == exclude_key || !e.captured {
				continue
			}
			captured_n++
			if e.last_used < oldest_ts {
				oldest_ts = e.last_used
				oldest_k = k
			}
		}
		if captured_n < r.max_cached_graphs || oldest_k.len == 0 {
			break
		}
		mut ev := r.entries[oldest_k] or { break }
		$if cuda ? {
			if ev.exec != unsafe { nil } {
				C.cudaGraphExecDestroy(ev.exec)
				ev.exec = unsafe { nil }
			}
			if ev.graph != unsafe { nil } {
				C.cudaGraphDestroy(ev.graph)
				ev.graph = unsafe { nil }
			}
		}
		ev.captured = false
		r.entries[oldest_k] = ev
	}
}

fn (mut r GraphBucketRunner) evict_lru_half(keep_key GraphBucketKey) int {
	keep := keep_key.str_key()
	mut keys := []string{}
	mut times := []u64{}
	for k, e in r.entries {
		if k == keep || !e.captured {
			continue
		}
		keys << k
		times << e.last_used
	}
	if keys.len == 0 {
		return 0
	}
	// Sort ascending by last_used so oldest graphs are evicted first.
	for i := 0; i < keys.len; i++ {
		mut min_idx := i
		for j := i + 1; j < keys.len; j++ {
			if times[j] < times[min_idx] {
				min_idx = j
			}
		}
		if min_idx != i {
			tk := keys[i]
			keys[i] = keys[min_idx]
			keys[min_idx] = tk
			tt := times[i]
			times[i] = times[min_idx]
			times[min_idx] = tt
		}
	}
	mut to_evict := keys.len / 2
	if to_evict < 1 {
		to_evict = 1
	}
	mut evicted := 0
	for i := 0; i < to_evict; i++ {
		k := keys[i]
		mut ev := r.entries[k] or { continue }
		$if cuda ? {
			if ev.exec != unsafe { nil } {
				C.cudaGraphExecDestroy(ev.exec)
				ev.exec = unsafe { nil }
			}
			if ev.graph != unsafe { nil } {
				C.cudaGraphDestroy(ev.graph)
				ev.graph = unsafe { nil }
			}
		}
		ev.captured = false
		r.entries[k] = ev
		evicted++
	}
	return evicted
}

fn (mut r GraphBucketRunner) tighten_cap_and_cooldown() {
	if r.max_cached_graphs > 4 {
		next_cap := r.max_cached_graphs * 3 / 4
		r.max_cached_graphs = if next_cap >= 4 { next_cap } else { 4 }
	}
	r.capture_fail_count++
	cd := if r.cooldown_ms > 0 { r.cooldown_ms } else { i64(250) }
	r.cooldown_until_ms = time.now().unix_milli() + cd
}

fn (mut r GraphBucketRunner) sync_aux_and_dma_streams() {
	$if cuda ? {
		if r.aux_stream != unsafe { nil } {
			_ = C.cudaStreamSynchronize(r.aux_stream)
		}
		if r.dma_stream != unsafe { nil } {
			_ = C.cudaStreamSynchronize(r.dma_stream)
		}
	}
}

pub fn (mut r GraphBucketRunner) begin_capture(key GraphBucketKey, stream Stream) ! {
	if r.capture_mu == unsafe { nil } {
		r.capture_mu = sync.new_mutex()
	}
	r.capture_mu.lock()
	if r.cooldown_until_ms > 0 && time.now().unix_milli() < r.cooldown_until_ms {
		r.capture_mu.unlock()
		return error('cudaStreamBeginCapture(${key.str_key()}) deferred during self-heal cooldown')
	}
	r.evict_shape_tier_if_full(key)
	r.evict_lru_if_full(key.str_key())
	mut entry := r.get_or_alloc(key) or {
		r.capture_mu.unlock()
		return err
	}
	r.sync_aux_and_dma_streams()
	$if cuda ? {
		// Preserve entry.exec across recapture so end_capture_and_instantiate can
		// attempt an in-place cudaGraphExecUpdate before falling back to destroy+instantiate.
		if entry.graph != unsafe { nil } {
			C.cudaGraphDestroy(entry.graph)
			entry.graph = unsafe { nil }
		}
		rc := C.cudaStreamBeginCapture(stream, cuda_stream_capture_mode_relaxed)
		if rc != 0 {
			_ = C.cudaGetLastError()
			if rc == cuda_err_memory_allocation || rc == cuda_err_not_permitted {
				_ = r.evict_lru_half(key)
				r.tighten_cap_and_cooldown()
			}
			r.capture_mu.unlock()
			return error('cudaStreamBeginCapture(${key.str_key()}) failed: rc=${rc}')
		}
	}
	_ = stream
	entry.captured = false
	r.capture_locked = true
}

pub fn (mut r GraphBucketRunner) evict_other_graphs(keep_key GraphBucketKey) int {
	keep := keep_key.str_key()
	mut evicted := 0
	for k, _ in r.entries {
		if k == keep {
			continue
		}
		mut e := r.entries[k] or { continue }
		if !e.captured && e.exec == unsafe { nil } && e.graph == unsafe { nil } {
			continue
		}
		$if cuda ? {
			if e.exec != unsafe { nil } {
				C.cudaGraphExecDestroy(e.exec)
				e.exec = unsafe { nil }
			}
			if e.graph != unsafe { nil } {
				C.cudaGraphDestroy(e.graph)
				e.graph = unsafe { nil }
			}
		}
		e.captured = false
		r.entries[k] = e
		evicted++
	}
	return evicted
}

pub fn (mut r GraphBucketRunner) end_capture_and_instantiate(key GraphBucketKey, stream Stream) ! {
	defer {
		if r.capture_locked && r.capture_mu != unsafe { nil } {
			r.capture_locked = false
			r.capture_mu.unlock()
		}
	}
	mut entry := r.get_or_alloc(key)!
	$if cuda ? {
		mut gr := voidptr(unsafe { nil })
		rc_end := C.cudaStreamEndCapture(stream, &gr)
		if rc_end != 0 {
			if gr != unsafe { nil } {
				C.cudaGraphDestroy(gr)
			}
			_ = C.cudaGetLastError()
			if rc_end == cuda_err_memory_allocation || rc_end == cuda_err_not_permitted {
				_ = r.evict_lru_half(key)
				r.tighten_cap_and_cooldown()
			}
			return error('cudaStreamEndCapture(${key.str_key()}) failed: rc=${rc_end}')
		}
		mut updated_in_place := false
		if entry.exec != unsafe { nil } {
			mut upd_info := [8]u64{}
			rc_upd := C.cudaGraphExecUpdate(entry.exec, gr, voidptr(&upd_info[0]))
			if rc_upd == 0 {
				updated_in_place = true
				r.exec_update_hits++
				entry.graph = gr
			} else {
				_ = C.cudaGetLastError()
				r.exec_update_fallbacks++
				C.cudaGraphExecDestroy(entry.exec)
				entry.exec = unsafe { nil }
			}
		}
		if !updated_in_place {
			mut ex := voidptr(unsafe { nil })
			mut rc_inst := C.cudaGraphInstantiate(&ex, gr, 0)
			if rc_inst == cuda_err_memory_allocation || rc_inst == cuda_err_not_permitted {
				// Self-heal on OOM/not-permitted: evict half LRU, tighten cap, retry once.
				_ = C.cudaGetLastError()
				evicted := r.evict_lru_half(key)
				if r.max_cached_graphs > 4 {
					next_cap := r.max_cached_graphs * 3 / 4
					r.max_cached_graphs = if next_cap >= 4 { next_cap } else { 4 }
				}
				if evicted > 0 {
					ex = unsafe { nil }
					rc_inst = C.cudaGraphInstantiate(&ex, gr, 0)
				}
				if rc_inst != 0 { r.tighten_cap_and_cooldown() }
			}
			if rc_inst != 0 {
				_ = C.cudaGetLastError()
				C.cudaGraphDestroy(gr)
				entry.captured = false
				return error('cudaGraphInstantiate(${key.str_key()}) failed: rc=${rc_inst}')
			}
			entry.graph = gr
			entry.exec = ex
		}
	}
	_ = stream
	r.capture_fail_count = 0
	r.cooldown_until_ms = 0
	r.use_clock++
	entry.last_used = r.use_clock
	entry.captured = true
}

// update_or_instantiate_cpu exercises the in-place exec update vs fallback
// state machine on CPU builds for deterministic verification.
pub fn (mut r GraphBucketRunner) update_or_instantiate_cpu(key GraphBucketKey, update_succeeds bool) !bool {
	r.evict_shape_tier_if_full(key)
	r.evict_lru_if_full(key.str_key())
	mut entry := r.get_or_alloc(key)!
	mut updated := false
	if entry.captured {
		if update_succeeds {
			r.exec_update_hits++
			updated = true
		} else {
			r.exec_update_fallbacks++
			updated = false
		}
	}
	r.use_clock++
	entry.last_used = r.use_clock
	entry.captured = true
	return updated
}

pub fn (mut r GraphBucketRunner) abort_capture(stream Stream) {
	defer {
		if r.capture_locked && r.capture_mu != unsafe { nil } {
			r.capture_locked = false
			r.capture_mu.unlock()
		}
	}
	$if cuda ? {
		mut gr := voidptr(unsafe { nil })
		_ = C.cudaStreamEndCapture(stream, &gr)
		if gr != unsafe { nil } {
			C.cudaGraphDestroy(gr)
		}
	}
	_ = stream
}

pub fn (mut r GraphBucketRunner) launch_only(key GraphBucketKey, active_rows int, extra_tokens int, sp &StreamPair) !bool {
	if r.aux_stream == unsafe { nil } && sp.aux != unsafe { nil } {
		r.aux_stream = sp.aux
	}
	if r.dma_stream == unsafe { nil } && sp.dma != unsafe { nil } {
		r.dma_stream = sp.dma
	}
	mut entry := r.get_or_alloc(key)!
	if active_rows > key.bucket_rows {
		return error('active_rows ${active_rows} exceeds bucket ${key.bucket_rows}')
	}
	entry.desc.active_rows = i32(active_rows)
	entry.desc.extra_tokens = i32(extra_tokens)
	if !entry.captured {
		return false
	}
	$if cuda ? {
		if entry.exec != unsafe { nil } {
			rc := C.cudaGraphLaunch(entry.exec, sp.compute)
			if rc != 0 {
				return error('cudaGraphLaunch(${key.str_key()}) failed: rc=${rc}')
			}
		}
	}
	r.use_clock++
	entry.last_used = r.use_clock
	entry.replay_count++
	return true
}

pub fn (mut r GraphBucketRunner) invalidate_captured() {
	for _, mut entry in r.entries {
		$if cuda ? {
			if entry.exec != unsafe { nil } {
				C.cudaGraphExecDestroy(entry.exec)
				entry.exec = unsafe { nil }
			}
			if entry.graph != unsafe { nil } {
				C.cudaGraphDestroy(entry.graph)
				entry.graph = unsafe { nil }
			}
		}
		entry.captured = false
	}
	r.sightings.clear()
}

pub fn (mut r GraphBucketRunner) destroy() {
	for _, mut entry in r.entries {
		$if cuda ? {
			if entry.exec != unsafe { nil } {
				C.cudaGraphExecDestroy(entry.exec)
			}
			if entry.graph != unsafe { nil } {
				C.cudaGraphDestroy(entry.graph)
			}
		}
		free_device(entry.desc.d_cache_seqlens)
		free_device(entry.desc.d_block_table)
		free_device(entry.desc.d_row_ids)
		entry.captured = false
	}
	r.entries.clear()
	r.sightings.clear()
	if r.d_lane_slots != unsafe { nil } {
		free_device(r.d_lane_slots)
		r.d_lane_slots = unsafe { nil }
		r.lane_table_cap = 0
	}
	r.host_lane_slots.clear()
}

// CUDA Driver Virtual Memory Management (VMM) FFI loaded dynamically via
// dlopen("libcuda.so.1") / dlsym so non-driver hosts link and build cleanly.
struct CuMemLocation {
	loc_type u32
	id       i32
}

struct CuMemAllocationProp {
	alloc_type             u32
	requested_handle_types u32
	location               CuMemLocation
	win32_handle_meta_data voidptr
	compression_type       u8
	gpu_direct_rdma        u8
	usage                  u16
	reserved               [4]u8
}

struct CuMemAccessDesc {
	location CuMemLocation
	flags    u32
}

type FnCuMemAddressReserve = fn (ptr &u64, size u64, alignment u64, addr u64, flags u64) int
type FnCuMemAddressFree = fn (ptr u64, size u64) int
type FnCuMemGetAllocationGranularity = fn (granularity &u64, prop &CuMemAllocationProp, option u32) int
type FnCuMemCreate = fn (handle &u64, size u64, prop &CuMemAllocationProp, flags u64) int
type FnCuMemMap = fn (ptr u64, size u64, offset u64, handle u64, flags u64) int
type FnCuMemSetAccess = fn (ptr u64, size u64, desc &CuMemAccessDesc, count u64) int
type FnCuMemUnmap = fn (ptr u64, size u64) int
type FnCuMemRelease = fn (handle u64) int
type FnCuMemExportToShareableHandle = fn (shareable_handle voidptr, handle u64, handle_type u32, flags u64) int
type FnCuMemImportFromShareableHandle = fn (handle &u64, os_handle voidptr, sh_handle_type u32) int

const cu_mem_handle_type_posix_fd = u32(1)

struct VmmDriverApi {
	reserve       voidptr
	free_va       voidptr
	granularity   voidptr
	create_phys   voidptr
	map_chunk     voidptr
	set_access    voidptr
	unmap_chunk   voidptr
	release_phys  voidptr
	export_handle voidptr
	import_handle voidptr
}

fn vmm_load_api() ?VmmDriverApi {
	mut h := C.dlopen(c'libcuda.so.1', vmm_rtld_lazy | vmm_rtld_local | vmm_rtld_noload)
	if h == unsafe { nil } {
		h = C.dlopen(c'libcuda.so.1', vmm_rtld_lazy | vmm_rtld_local)
	}
	if h == unsafe { nil } {
		return none
	}
	api := VmmDriverApi{
		reserve:       C.dlsym(h, c'cuMemAddressReserve')
		free_va:       C.dlsym(h, c'cuMemAddressFree')
		granularity:   C.dlsym(h, c'cuMemGetAllocationGranularity')
		create_phys:   C.dlsym(h, c'cuMemCreate')
		map_chunk:     C.dlsym(h, c'cuMemMap')
		set_access:    C.dlsym(h, c'cuMemSetAccess')
		unmap_chunk:   C.dlsym(h, c'cuMemUnmap')
		release_phys:  C.dlsym(h, c'cuMemRelease')
		export_handle: C.dlsym(h, c'cuMemExportToShareableHandle')
		import_handle: C.dlsym(h, c'cuMemImportFromShareableHandle')
	}
	if api.reserve == unsafe { nil } || api.free_va == unsafe { nil }
		|| api.granularity == unsafe { nil } || api.create_phys == unsafe { nil }
		|| api.map_chunk == unsafe { nil } || api.set_access == unsafe { nil }
		|| api.unmap_chunk == unsafe { nil } || api.release_phys == unsafe { nil } {
		return none
	}
	return api
}

pub fn vmm_available() bool {
	if !is_cuda_enabled() {
		return false
	}
	_ := vmm_load_api() or { return false }
	return true
}

pub fn vmm_alloc_granularity(device int) !u64 {
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	prop := CuMemAllocationProp{
		alloc_type: cu_mem_allocation_type_pinned
		location:   CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
	}
	mut gran := u64(0)
	f := unsafe { FnCuMemGetAllocationGranularity(api.granularity) }
	rc := f(&gran, &prop, cu_mem_alloc_granularity_minimum)
	if rc != 0 {
		return error('cuMemGetAllocationGranularity failed: rc=${rc}')
	}
	return gran
}

pub fn vmm_reserve_va(size u64, alignment u64) !u64 {
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	mut ptr := u64(0)
	f := unsafe { FnCuMemAddressReserve(api.reserve) }
	rc := f(&ptr, size, alignment, 0, 0)
	if rc != 0 {
		return error('cuMemAddressReserve(${size}) failed: rc=${rc}')
	}
	return ptr
}

pub fn vmm_free_va(ptr u64, size u64) int {
	if ptr == 0 || size == 0 {
		return 0
	}
	api := vmm_load_api() or { return es_err_unsupported }
	f := unsafe { FnCuMemAddressFree(api.free_va) }
	return f(ptr, size)
}

pub fn vmm_create_physical(size u64, device int) !u64 {
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	prop := CuMemAllocationProp{
		alloc_type: cu_mem_allocation_type_pinned
		location:   CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
	}
	mut handle := u64(0)
	f := unsafe { FnCuMemCreate(api.create_phys) }
	rc := f(&handle, size, &prop, 0)
	if rc != 0 {
		return error('cuMemCreate(${size}) failed: rc=${rc}')
	}
	return handle
}

pub fn vmm_map_chunk(va u64, size u64, handle u64, device int) int {
	api := vmm_load_api() or { return es_err_unsupported }
	f_map := unsafe { FnCuMemMap(api.map_chunk) }
	rc_map := f_map(va, size, 0, handle, 0)
	if rc_map != 0 {
		return rc_map
	}
	desc := CuMemAccessDesc{
		location: CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
		flags:    cu_mem_access_flags_prot_readwrite
	}
	f_acc := unsafe { FnCuMemSetAccess(api.set_access) }
	return f_acc(va, size, &desc, 1)
}

pub fn vmm_unmap_chunk(va u64, size u64) int {
	if va == 0 || size == 0 {
		return 0
	}
	api := vmm_load_api() or { return es_err_unsupported }
	f := unsafe { FnCuMemUnmap(api.unmap_chunk) }
	return f(va, size)
}

pub fn vmm_release_physical(handle u64) int {
	if handle == 0 {
		return 0
	}
	api := vmm_load_api() or { return es_err_unsupported }
	f := unsafe { FnCuMemRelease(api.release_phys) }
	return f(handle)
}

pub fn vmm_create_physical_shareable(size u64, device int) !u64 {
	if !is_cuda_enabled() {
		return error('CUDA disabled')
	}
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	prop := CuMemAllocationProp{
		alloc_type:             cu_mem_allocation_type_pinned
		requested_handle_types: cu_mem_handle_type_posix_fd
		location:               CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
	}
	mut handle := u64(0)
	f := unsafe { FnCuMemCreate(api.create_phys) }
	rc := f(&handle, size, &prop, 0)
	if rc != 0 {
		return error('cuMemCreate(shareable, ${size}) failed: rc=${rc}')
	}
	return handle
}

pub fn vmm_export_posix_fd(handle u64) !int {
	if !is_cuda_enabled() {
		return error('CUDA disabled')
	}
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	if api.export_handle == unsafe { nil } {
		return error('cuMemExportToShareableHandle unavailable')
	}
	mut fd := i32(-1)
	f := unsafe { FnCuMemExportToShareableHandle(api.export_handle) }
	rc := f(voidptr(&fd), handle, cu_mem_handle_type_posix_fd, 0)
	if rc != 0 || fd < 0 {
		return error('cuMemExportToShareableHandle failed: rc=${rc} fd=${fd}')
	}
	return int(fd)
}

pub fn vmm_import_posix_fd(fd int) !u64 {
	if !is_cuda_enabled() {
		return error('CUDA disabled')
	}
	if fd < 0 {
		return error('invalid POSIX fd: ${fd}')
	}
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	if api.import_handle == unsafe { nil } {
		return error('cuMemImportFromShareableHandle unavailable')
	}
	mut handle := u64(0)
	f := unsafe { FnCuMemImportFromShareableHandle(api.import_handle) }
	rc := f(&handle, unsafe { voidptr(u64(fd)) }, cu_mem_handle_type_posix_fd)
	if rc != 0 || handle == 0 {
		return error('cuMemImportFromShareableHandle(fd=${fd}) failed: rc=${rc}')
	}
	return handle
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

pub fn dflash2_kv_ring_append_bf16(k_new voidptr, v_new voidptr, k_ring voidptr, v_ring voidptr, k_norm_w voidptr, slot_ids &i32, ring_pos &i32, bsz int, n_new int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream Stream) int {
	return C.es_dflash2_kv_ring_append_bf16(k_new, v_new, k_ring, v_ring, k_norm_w, slot_ids,
		ring_pos, bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, stream)
}

pub fn dflash2_bidir_sliding_attn_bf16(q_in voidptr, k_block voidptr, v_block voidptr, k_ring voidptr, v_ring voidptr, q_norm_w voidptr, k_norm_w voidptr, slot_ids &i32, ctx_lens &i32, base_pos &i32, attn_out voidptr, bsz int, block_size int, num_q_heads int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream Stream) int {
	return C.es_dflash2_bidir_sliding_attn_bf16(q_in, k_block, v_block, k_ring, v_ring, q_norm_w,
		k_norm_w, slot_ids, ctx_lens, base_pos, attn_out, bsz, block_size, num_q_heads,
		num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, stream)
}

pub fn dflash2_select_chain_bf16(logits_f32 &f32, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, vocab_size int, selector_rank int, top_k int, stream Stream) int {
	return C.es_dflash2_select_chain_bf16(logits_f32, proj_hidden, pred_cb, succ_cb, root_tokens, out_tokens, out_probs, out_sum_sq, bsz, block_size, vocab_size, selector_rank, top_k, stream)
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
