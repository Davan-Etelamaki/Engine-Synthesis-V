module cuda

import sync
import sys

#flag linux -ldl
#flag linux -D_GNU_SOURCE
#include <dlfcn.h>
#include <sched.h>

$if linux {
	#include <sys/mman.h>

	@[nonnull: 'name']
	@[noescape: 'name']
	fn C.memfd_create(name &char, flags u32) int
}

@[nonnull: 'filename']
@[noescape: 'filename']
fn C.dlopen(filename &char, flags int) voidptr

@[nonnull: 'symbol']
@[noescape: 'handle, symbol']
fn C.dlsym(handle voidptr, symbol &char) voidptr

fn C.sched_yield() int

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
#include <es_kernels/nemochonk.h>
#include <es_kernels/ops.h>

$if cuda ? {
	#flag -I /usr/local/cuda-13.5/include
	#flag -L /usr/local/cuda-13.5/lib64
	#flag -Wl,-rpath,/usr/local/cuda-13.5/lib64
	#flag -L @VMODROOT/bin
	#flag -Wl,-rpath,$ORIGIN
	#flag -les_kernels
	#flag -lcudart
	#include <es_cudart_compat.h>

	@[nonnull: 'devPtr']
	@[noescape: 'devPtr']
	fn C.cudaMalloc(devPtr &voidptr, size u64) int
	fn C.cudaFree(devPtr voidptr) int
	@[nonnull: 'devPtr']
	@[noescape: 'devPtr']
	fn C.es_cuda_malloc_tracked(devPtr &voidptr, bytes u64) int
	fn C.es_cuda_free_tracked(devPtr voidptr) int
	@[nonnull: 'pHost']
	@[noescape: 'pHost']
	fn C.cudaHostAlloc(pHost &voidptr, size u64, flags u32) int
	@[nonnull: 'ptr']
	fn C.cudaHostRegister(ptr voidptr, size u64, flags u32) int
	@[nonnull: 'ptr']
	fn C.cudaHostUnregister(ptr voidptr) int
	fn C.cudaFreeHost(ptr voidptr) int
	fn C.cudaMemcpyAsync(dst voidptr, src voidptr, count u64, kind int, stream voidptr) int
	fn C.cudaMemcpy2DAsync(dst voidptr, dpitch u64, src voidptr, spitch u64, width u64, height u64, kind int, stream voidptr) int
	fn C.cudaMemsetAsync(devPtr voidptr, value int, count u64, stream voidptr) int
	@[nonnull: 'pStream']
	@[noescape: 'pStream']
	fn C.cudaStreamCreateWithPriority(pStream voidptr, flags u32, priority int) int
	fn C.cudaStreamDestroy(stream voidptr) int
	fn C.es_cublas_release_stream(stream voidptr)
	fn C.es_diff_live_workspace_bytes(stream voidptr) u64
	fn C.es_diff_live_lt_handle_count(stream voidptr) u32
	fn C.cudaStreamSynchronize(stream voidptr) int
	@[nonnull: 'pEvent']
	@[noescape: 'pEvent']
	fn C.cudaEventCreateWithFlags(pEvent voidptr, flags u32) int
	fn C.cudaEventDestroy(event voidptr) int
	fn C.cudaEventRecord(event voidptr, stream voidptr) int
	fn C.cudaEventQuery(event voidptr) int
	fn C.cudaEventSynchronize(event voidptr) int
	@[nonnull: 'dst, src']
	fn C.cudaMemcpy(dst voidptr, src voidptr, count u64, kind int) int
	fn C.cudaStreamWaitEvent(stream voidptr, event voidptr, flags u32) int
	@[nonnull: 'pGraph']
	@[noescape: 'pGraph']
	fn C.cudaGraphCreate(pGraph voidptr, flags u32) int
	fn C.cudaStreamBeginCapture(stream voidptr, mode int) int
	@[nonnull: 'pGraph']
	@[noescape: 'pGraph']
	fn C.cudaStreamEndCapture(stream voidptr, pGraph voidptr) int
	@[nonnull: 'pGraphExec, graph']
	@[noescape: 'pGraphExec, graph']
	fn C.cudaGraphInstantiate(pGraphExec voidptr, graph voidptr, flags u64) int
	@[nonnull: 'hGraphExec, hGraph']
	@[noescape: 'hGraphExec, hGraph, resultInfo']
	fn C.cudaGraphExecUpdate(hGraphExec voidptr, hGraph voidptr, resultInfo voidptr) int
	fn C.cudaGraphUpload(graphExec voidptr, stream voidptr) int
	fn C.cudaGraphLaunch(graphExec voidptr, stream voidptr) int
	fn C.cudaGraphExecDestroy(graphExec voidptr) int
	fn C.cudaGraphDestroy(graph voidptr) int
	@[nonnull: 'memPool']
	@[noescape: 'memPool']
	fn C.cudaDeviceGetDefaultMemPool(memPool voidptr, device int) int
	@[nonnull: 'count']
	@[noescape: 'count']
	fn C.cudaGetDeviceCount(count &int) int
	@[nonnull: 'device']
	@[noescape: 'device']
	fn C.cudaGetDevice(device &int) int
	@[nonnull: 'value']
	@[noescape: 'value']
	fn C.cudaDeviceGetAttribute(value &int, attr int, device int) int
	@[nonnull: 'free, total']
	@[noescape: 'free, total']
	fn C.cudaMemGetInfo(free &u64, total &u64) int
	fn C.cudaGetLastError() int
} $else {
	#flag @VMODROOT/kernels/cuda/stubs/host/es_stub.c
	#flag @VMODROOT/kernels/cuda/stubs/host/es_stub_gdn.c
	#flag @VMODROOT/kernels/cuda/stubs/host/es_stub_gemv.c
	#flag @VMODROOT/kernels/cuda/stubs/host/es_stub_kv.c
	#flag @VMODROOT/kernels/cuda/stubs/host/es_stub_moe.c
	#flag @VMODROOT/kernels/cuda/stubs/host/es_stub_nemochonk.c
	#flag @VMODROOT/kernels/cuda/stubs/host/es_stub_diffusion.c
}

pub type Stream = voidptr
// EsStream mirrors C es_stream_t (currently `typedef void* es_stream_t;`).
// If es_stream_t changes to an opaque `typedef struct es_stream_st* es_stream_t;`,
// value-arg `voidptr` stays C-compatible, while out-pointer params (`&voidptr`)
// in green-context APIs must switch to an opaque C struct pointer binding.
pub type EsStream = voidptr
pub type Event = voidptr
pub type Graph = voidptr
pub type GraphExec = voidptr
pub type MemPool = voidptr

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
const cuda_event_blocking_sync = u32(0x01)
const cuda_event_disable_timing = u32(0x02)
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

pub type EsGraphDesc = C.EsGraphDesc

fn C.es_gemv_exl3_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream voidptr) int
fn C.es_gemv_exl3_had_banded(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, full_n_dim i32, band0_end i32, band1_start i32, band1_end i32, bits_per_weight i32, codebook_id i32, x_is_bf16 i32, stream voidptr) int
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
fn C.es_swiglu_ephemeral_patch_f16(gate voidptr, up voidptr, out voidptr, unit_indices &i32, scale_gate &f32, mix_up_to_gate &f32, scale_down &f32, rows i32, inter_dim i32, num_edits i32, stream voidptr) int
fn C.es_kv_append_fp16(k_new voidptr, v_new voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_kv_append_nvfp4(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_sample_top_k_p(logits &f32, d_history &i32, d_hist_lens &i32, d_out_tokens &i32, d_out_logprobs &f32, bsz i32, vocab_size i32, history_stride i32, temperature f32, top_k i32, top_p f32, rep_penalty f32, freq_penalty f32, pres_penalty f32, rng_seed u64, stream voidptr) int
fn C.es_apply_token_bitmask_f32(logits &f32, bitmask &u32, vocab_size i32, rows i32, stream voidptr) int
fn C.es_min_p_filter_f32(logits &f32, vocab_size i32, rows i32, min_p f32, inv_temp f32, stream voidptr) int
fn C.es_top_k_p_filter_f32(logits &f32, vocab_size i32, rows i32, temperature f32, top_k i32, top_p f32, stream voidptr) int

@[noescape: 'host_ptr, dev_ptr']
fn C.es_host_alloc_mapped(host_ptr &voidptr, dev_ptr &voidptr, bytes u64) int

fn C.es_host_free_mapped(host_ptr voidptr) int

@[noescape: 'out_bytes']
fn C.es_host_query_mem_available(out_bytes &u64) int

@[noescape: 'out_registered_chunks']
fn C.es_host_register_chunked(host_ptr voidptr, bytes u64, flags u32, out_registered_chunks &u64) int

fn C.es_host_unregister_chunked(host_ptr voidptr) int

@[noescape: 'out_dev_ptr']
fn C.es_host_register_embed_uva(host_ptr voidptr, bytes u64, out_dev_ptr &voidptr) int

fn C.es_mtp_draft_step(hidden voidptr, tok_emb voidptr, proj_w voidptr, norm_w voidptr, lm_head_w voidptr, next_hidden_out voidptr, logits_out &f32, draft_tok_out &i32, bsz i32, hidden_dim i32, vocab_size i32, rms_eps f32, stream voidptr) int
fn C.es_embed_lookup_f16(d_token_ids &i32, embed_w voidptr, out voidptr, rows i32, hidden_dim i32, vocab_size i32, stream voidptr) int
fn C.es_residual_add_f16(dst voidptr, addend voidptr, elems i32, stream voidptr) int
fn C.es_gate_scaled_residual_add_f16(dst voidptr, addend voidptr, gate_row &f32, rows i32, hidden_dim i32, stream voidptr) int
fn C.es_rmsnorm_per_head_f16(x voidptr, weight voidptr, rows i32, num_heads i32, head_dim i32, eps f32, unit_offset i32, stream voidptr) int
fn C.es_rmsnorm_grouped_f32_f16(x voidptr, weight voidptr, out voidptr, rows_total i32, num_groups i32, group_dim i32, eps f32, unit_offset i32, stream voidptr) int
fn C.es_cast_f16_to_f32(src voidptr, dst &f32, elems i32, stream voidptr) int
fn C.es_hc_expand_f32(x_f16 voidptr, streams_f32 &f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_embed_hc_expand_f32(d_token_ids &i32, embed_w voidptr, streams_f32 &f32, rows i32, hidden_dim i32, vocab_size i32, hc_mult i32, stream voidptr) int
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
fn C.es_ple_inject_verify_batch_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, bsz i32, rows_per_seq i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream voidptr) int
fn C.es_ple_commit_verify_offset_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, keep_n i32, conv_win i32, hc_hidden i32, row_offset i32, stream voidptr) int
fn C.es_ple_inject_verify_f32(streams_f32 &f32, key_f16 voidptr, val_f16 voidptr, norm_key_w voidptr, norm_query_w voidptr, norm_conv_w voidptr, conv1d_w voidptr, conv_state &f32, d_slots &i32, rows i32, hidden_dim i32, hc_mult i32, conv_k i32, dilation i32, max_slots i32, eps f32, stream voidptr) int
fn C.es_ple_commit_verify_f32(conv_state_dev voidptr, stage_conv_state_dev voidptr, keep_n i32, conv_win i32, hc_hidden i32, stream voidptr) int
fn C.es_cast_bf16_to_f16(src_bf16 voidptr, dst_f16 voidptr, n i64, stream voidptr) int
fn C.es_ple_ngram_gather_f16(d_token_ids &i32, d_slots &i32, d_slot_tok_hist &i32, table_bf16_dev voidptr, d_head_offsets &i64, d_head_vocab_sizes &i64, d_layer_multipliers &i64, out_f16 voidptr, rows i32, ngram_size i32, heads_per_ngram i32, num_heads i32, head_dim i32, total_rows i64, eos_token_id i64, update_hist i32, stream voidptr) int
fn C.es_gdn_proj_keep_capture_batch_v2(qkv voidptr, a_proj voidptr, b_proj voidptr, base_conv_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, d_slots &i32, slot i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_proj_keep_capture_v2(qkv voidptr, a_proj voidptr, b_proj voidptr, base_conv_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, d_slots &i32, slot i32, rows i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_step_proj_keep_batch_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, spare_conv_state voidptr, spare_ssm_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_step_proj_keep_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, spare_conv_state voidptr, spare_ssm_state voidptr, keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, rows i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_proj_replay_v2(keep_qkv voidptr, keep_a voidptr, keep_b voidptr, conv_hist_init voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, d_slots &i32, slot i32, keep i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, state_is_f16 i32, stream voidptr) int
fn C.es_gdn_step_v2_ckpt(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream voidptr) int
fn C.es_gdn_step_v2_f16state_ckpt(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream voidptr) int
fn C.es_moe_prealloc_workspace(max_rows i32, hidden_dim i32, top_k i32, stream voidptr) int
fn C.es_gemv_exl3_had_dual(x_f16 voidptr, trellis_a voidptr, suh_a voidptr, svh_a voidptr, y_a_f16 voidptr, n_a i32, bpw_a i32, trellis_b voidptr, suh_b voidptr, svh_b voidptr, y_b_f16 voidptr, n_b i32, bpw_b i32, rows i32, k i32, cb i32, stream voidptr) int
fn C.es_gemv_exl3_had_dual_ab(x_f16 voidptr, trellis_a voidptr, suh_a voidptr, svh_a voidptr, y_a_f16 voidptr, n_a i32, bpw_a i32, trellis_b voidptr, suh_b voidptr, svh_b voidptr, y_b_f16 voidptr, n_b i32, bpw_b i32, w_da_f16 voidptr, y_da_f16 voidptr, n_da i32, w_db_f16 voidptr, y_db_f16 voidptr, n_db i32, rows i32, k i32, cb i32, stream voidptr) int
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
fn C.es_nvfp4_paged_attn_decode_mr_gated(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, rows i32, prefer_shared_kv i32, stream voidptr) int
fn C.es_flash_attn_prefill_flat_f16(q_f16 voidptr, k_flat_f16 voidptr, v_flat_f16 voidptr, out_f16 voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal_offset i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_decode_gated_suh_had(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, gate_buf voidptr, o_suh voidptr, out_had voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, d_topk_indices &i32, top_k i32, stream voidptr) int
fn C.es_gdn_v2_prewarm_scratch(stream voidptr) int
fn C.es_sealkv_prewarm_scratch(stream voidptr) int
fn C.es_gr_mix_prewarm_scratch(stream voidptr) int
fn C.es_gdn_step_v2_f16state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_gdn_step_v2_f16state_ckpt_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, step_conv_stride_elems i64, step_ssm_stride_elems i64, stream voidptr) int
fn C.es_gdn_step_v2_int8state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_i8 voidptr, base_ssm_scales voidptr, base_ssm_err_i4 voidptr, stage_conv_state voidptr, stage_ssm_i8 voidptr, stage_ssm_scales voidptr, stage_ssm_err_i4 voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_gr_apply_down_up_int8_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_i8 &i8, inject_sc voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_gdn_deltalog_step_f16state(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out voidptr, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_deltalog_step_f16state_fused_norm_had(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_deltalog_step_f32(qkv voidptr, a_proj voidptr, b_proj voidptr, conv_w voidptr, conv_b voidptr, a_log voidptr, dt_bias voidptr, base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, d_slots &i32, d_parent_idx &i32, out voidptr, bsz i32, seqlen i32, kh i32, vh i32, dk i32, dv i32, max_slots i32, window_w i32, layer_idx i32, stream voidptr) int
fn C.es_gdn_deltalog_flush_all_f16state(base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, target_slot i32, max_slots i32, num_gdn_layers i32, kh i32, vh i32, dk i32, dv i32, window_w i32, stream voidptr) int
fn C.es_gdn_deltalog_flush_all_f32(base_conv_state voidptr, base_ssm_state voidptr, conv_ring voidptr, deltalog_k voidptr, deltalog_delta voidptr, deltalog_g voidptr, d_log_len &i32, target_slot i32, max_slots i32, num_gdn_layers i32, kh i32, vh i32, dk i32, dv i32, window_w i32, stream voidptr) int
fn C.es_mtp_build_block_prototypes_exl3_f16(trellis voidptr, suh voidptr, svh voidptr, block_proto_f16 voidptr, k i32, n i32, bpw i32, cb i32, stream voidptr) int
fn C.es_mtp_select_hot_blocks_f16(x_f16 voidptr, block_proto_f16 voidptr, pinned_blocks &u16, num_pinned i32, out_hot_blocks &u16, num_hot_blocks i32, nb i32, hidden_dim i32, stream voidptr) int
fn C.es_nvfp4_dequant_kv_layer_f16_kvarn(k_nvfp4 voidptr, k_scales voidptr, k_mean_fp16 voidptr, k_std_fp16 voidptr, v_nvfp4 voidptr, v_scales voidptr, k_fp16_ring voidptr, v_fp16_ring voidptr, d_block_table &i32, d_page_fp16_slot &i32, k_flat_f16 voidptr, v_flat_f16 voidptr, kv_len i32, num_kv_heads i32, head_dim i32, page_size i32, tail_pages i32, stream voidptr) int
fn C.es_set_prefill_nvfp4_enabled(enabled i32)
fn C.es_get_prefill_nvfp4_enabled() i32
fn C.es_moe_spec_budget_f32(expert_ids &i32, expert_weights &f32, rows i32, stride i32, top_k i32, num_experts i32, budget_b i32, root_stride i32, stream voidptr) int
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
fn C.es_qsa_repool_nvfp4_f16(k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, d_block_table &i32, k_pooled_minmax voidptr, slot i32, seq_len i32, max_blocks i32, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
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
fn C.es_set_pdl_enabled(en int)
fn C.es_get_moe_lda_enabled() int
fn C.es_hydragen_shared_prefix_qsa_f16(q_f16 voidptr, k_nvfp4 voidptr, k_scales voidptr, k_mean voidptr, v_nvfp4 voidptr, v_scales voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, shared_page_ids &i32, n_shared_pages int, shared_len int, b int, num_q_heads int, num_kv_heads int, head_dim int, page_size int, scale f32, o_prefix_f16 voidptr, lse_prefix_f32 &f32, stream voidptr) int
fn C.es_hydragen_merge_prefix_suffix_f16(o_pfx_f16 voidptr, lse_pfx &f32, o_sfx_f16 voidptr, lse_sfx &f32, o_out_f16 voidptr, b int, num_q_heads int, head_dim int, stream voidptr) int
fn C.es_relaxkv_rerope_k_f16(k_in_f16 voidptr, k_out_f16 voidptr, num_tokens int, num_kv_heads int, head_dim int, rot_dim int, delta_pos int, rope_theta f32, yarn_mscale f32, stream voidptr) int
fn C.es_specache_pack_k_2bit(k_page_mean_f16 voidptr, out_codes_2bit &u8, out_scale_zero_f16 voidptr, num_pages int, num_kv_heads int, head_dim int, stream voidptr) int
fn C.es_specache_score_pages_2bit(q_f16 voidptr, codes_2bit &u8, scale_zero_f16 voidptr, out_scores_f32 &f32, num_pages int, num_q_heads int, num_kv_heads int, head_dim int, stream voidptr) int
fn C.es_pillar_accumulate_scores_f16(verify_page_scores &f32, ema_page_scores &f32, num_pages int, ema_decay f32, stream voidptr) int
fn C.es_pillar_select_topk_pages(ema_page_scores &f32, out_page_indices &i32, num_pages int, top_k int, sink_pages int, recent_pages int, stream voidptr) int
fn C.es_apply_logit_bias_f32(logits &f32, d_ids &i32, d_deltas &f32, n i32, vocab_size i32, stream voidptr) int
fn C.es_nc_mtp_shortlist_argmax_6b_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, shortlist_blocks &i32, num_short_blocks i32, k_dim i32, n_dim i32, out_token_id &i32, scratch_vals &f32, scratch_ids &i32, stream voidptr) int
fn C.es_nc_mtp_subvocab_int8_argmax_f16(x_f16 voidptr, active_w_i8 &i8, active_scales_f32 &f32, active_token_ids &i32, active_cap i32, k_dim i32, out_token_id &i32, scratch_vals &f32, scratch_ids &i32, stream voidptr) int
fn C.es_nc_quant_f16_to_fp8_e4m3_rowwise(src_f16 voidptr, dst_fp8 voidptr, row_scales_f32 &f32, rows i32, cols i32, stream voidptr) int
fn C.es_nc_gemv_fp8_e4m3_rowwise_f16(x_f16 voidptr, w_fp8 voidptr, row_scales_f32 &f32, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) int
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
fn C.es_vision_transpose_merge_f16(src_f16 voidptr, dst_f16 voidptr, num_tokens i32, merge_sq i32, h_dim i32, stream voidptr) int
fn C.es_vision_sdpa_f16(out_f16 voidptr, q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, seq_len int, num_heads int, head_dim int, stream voidptr) int
fn C.es_vision_bf16_to_f16(dst_f16 voidptr, src_bf16 voidptr, n int, stream voidptr) int
fn C.es_vision_split_qkv_f16(q_f16 voidptr, k_f16 voidptr, v_f16 voidptr, qkv_f16 voidptr, seq_len int, hidden_size int, stream voidptr) int
fn C.es_vision_resize_norm_patchify_f16(dst_patches_f16 voidptr, src_rgb_u8 &u8, src_h int, src_w int, dst_h int, dst_w int, patch_size int, merge_size int, temporal_patch_size int, mean0 f32, mean1 f32, mean2 f32, inv_std0 f32, inv_std1 f32, inv_std2 f32, stream voidptr) int
fn C.es_vision_f16_to_bf16(dst_bf16 voidptr, src_f16 voidptr, n int, stream voidptr) int
fn C.es_vision_add_bias_bf16(dst_bf16 voidptr, bias_bf16 voidptr, rows int, dim int, stream voidptr) int
fn C.es_vision_gelu_tanh_bf16(dst_bf16 voidptr, src_bf16 voidptr, n int, stream voidptr) int
fn C.es_vision_rope_2d_interleaved_bf16(q_bf16 voidptr, k_bf16 voidptr, inv_freq_f32 voidptr, seq_len int, num_heads int, head_dim int, stream voidptr) int
fn C.es_vision_sdpa_bf16(out_bf16 voidptr, q_bf16 voidptr, k_bf16 voidptr, v_bf16 voidptr, seq_len int, num_heads int, head_dim int, stream voidptr) int
fn C.es_rope_mrope_3d_yarn_f16(q_f16 voidptr, k_f16 voidptr, pos_t &i32, pos_h &i32, pos_w &i32, n_toks int, n_q_heads int, n_kv_heads int, head_dim int, rot_dim int, sec_t int, sec_h int, sec_w int, rope_theta f32, yarn_factor f32, yarn_attn_factor f32, beta_fast f32, beta_slow f32, orig_max_pos int, stream voidptr) int
fn C.es_dflash2_tap_hc_mean_bf16(streams_f32 &f32, hidden_f16 voidptr, tap_out voidptr, bsz int, rows int, num_streams int, hidden_dim int, tap_slot int, num_taps int, stream voidptr) int
fn C.es_dflash2_dynamic_conv_bf16(x_in voidptr, base_kernel voidptr, dyn_proj_out voidptr, x_out voidptr, bsz int, block_size int, hidden_dim int, group_size int, kernel_size int, side int, stream voidptr) int
fn C.es_dflash2_dynamic_conv_res_rmsnorm_bf16(x_in voidptr, base_kernel voidptr, dyn_proj_out voidptr, residual_io voidptr, norm_w voidptr, norm_out voidptr, bsz int, block_size int, hidden_dim int, group_size int, kernel_size int, side int, rms_eps f32, stream voidptr) int
fn C.es_dflash2_kv_ring_append_bf16(k_new voidptr, v_new voidptr, k_ring voidptr, v_ring voidptr, k_norm_w voidptr, slot_ids &i32, ring_pos &i32, bsz int, n_new int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream voidptr) int
fn C.es_dflash2_kv_ring_append_multi_bf16(k_news &voidptr, v_news &voidptr, k_rings &voidptr, v_rings &voidptr, k_norm_ws &voidptr, n_layers int, slot_ids &i32, ring_pos &i32, bsz int, n_new int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream voidptr) int
fn C.es_dflash2_bidir_sliding_attn_bf16(q_in voidptr, k_block voidptr, v_block voidptr, k_ring voidptr, v_ring voidptr, q_norm_w voidptr, k_norm_w voidptr, slot_ids &i32, ctx_lens &i32, base_pos &i32, attn_out voidptr, bsz int, block_size int, num_q_heads int, num_kv_heads int, head_dim int, ring_cap int, rope_theta f32, rms_eps f32, stream voidptr) int
fn C.es_dflash2_prealloc_splitk_scratch(max_bsz int, block_size int, num_q_heads int, head_dim int, ring_cap int, stream voidptr) int
fn C.es_dflash2_select_chain_bf16(logits_f32 &f32, proj_hidden voidptr, pred_cb voidptr, succ_cb voidptr, root_tokens &i32, out_tokens &i32, out_probs &f32, out_sum_sq &f32, bsz int, block_size int, vocab_size int, selector_rank int, top_k int, stream voidptr) int
fn C.es_dflash2_apply_presence_penalty_f16(logits_f16 voidptr, d_unique_ids &i32, d_count &i32, d_penalty &f32, rows i32, eff_vocab i32, short_vocab i32, stream voidptr) int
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
fn C.es_gdn_step_v2_fp8s_state_fused_norm_had(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, base_ssm_scales voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, stage_ssm_scales voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out_y_scratch voidptr, z_f16 voidptr, norm_w_f16 voidptr, suh_f16 voidptr, out_had voidptr, norm_eps f32, is_sigmoid i32, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, mode i32, fp32_mask u64, stream voidptr) int
fn C.es_gr_apply_and_norm_inject_prefill_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, inject_w voidptr, inject_is_bf16 i32, rms_eps f32, post_out &f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_gr_apply_down_up_int8_f16inj_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_gr_apply_down_up_int8_f16inj_batch_fast_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i8 &i8, down_sc voidptr, up_i8 &i8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_quant_hc_int4_fwht128_down(w_f16 voidptr, w_i4 &u8, scales_f16 voidptr, rows i32, cols i32, stream voidptr) int
fn C.es_quantize_gr_up_fwht64_repack_i4(src_f16 voidptr, dst_i4 voidptr, dst_scales_f16 voidptr, hc_mult i32, hidden_dim i32, lowrank i32, stream voidptr) int
fn C.es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i4 &u8, down_sc voidptr, up_i4 &u8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_gr_apply_down_up_int4_fwht_f16inj_decode_f32(streams_f32 &f32, sublayer_out_f16 voidptr, prev_post_f32 &f32, next_hc_norm_w voidptr, down_i4 &u8, down_sc voidptr, up_i4 &u8, up_sc voidptr, inject_f16 voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int

pub fn is_cuda_enabled() bool {
	$if cuda ? {
		return true
	}
	return false
}

pub fn current_device() !int {
	$if cuda ? {
		mut dev := -1
		rc := C.cudaGetDevice(&dev)
		if rc != 0 {
			return error('cudaGetDevice failed: rc=${rc}')
		}
		if dev < 0 {
			return error('cudaGetDevice returned invalid device=${dev}')
		}
		return dev
	}
	return error('CUDA device query unavailable in CPU stub build')
}

pub fn device_multi_processor_count(device_id int) !int {
	if !is_cuda_enabled() {
		return error('device_multi_processor_count requires a CUDA build')
	}
	if device_id < 0 {
		return error('device_id must be non-negative, got ${device_id}')
	}
	$if cuda ? {
		mut count := 0
		rc := C.cudaDeviceGetAttribute(&count, 16, device_id) // cudaDevAttrMultiProcessorCount
		if rc != 0 {
			return error('cudaDeviceGetAttribute(MultiProcessorCount) failed: rc=${rc}')
		}
		if count <= 0 {
			return error('invalid multiProcessorCount=${count} for device ${device_id}')
		}
		return count
	} $else {
		return error('device_multi_processor_count requires a CUDA build')
	}
}

pub fn device_compute_capability(device_id int) !(int, int) {
	if device_id < 0 {
		return error('device_id must be non-negative, got ${device_id}')
	}
	$if cuda ? {
		mut major := 0
		mut minor := 0
		rc_maj := C.cudaDeviceGetAttribute(&major, 75, device_id) // cudaDevAttrComputeCapabilityMajor
		if rc_maj != 0 {
			return error('cudaDeviceGetAttribute(ComputeCapabilityMajor) failed: rc=${rc_maj}')
		}
		rc_min := C.cudaDeviceGetAttribute(&minor, 76, device_id) // cudaDevAttrComputeCapabilityMinor
		if rc_min != 0 {
			return error('cudaDeviceGetAttribute(ComputeCapabilityMinor) failed: rc=${rc_min}')
		}
		if major <= 0 || minor < 0 {
			return error('invalid CUDA compute capability ${major}.${minor} on device ${device_id}')
		}
		return major, minor
	} $else {
		return error('CUDA disabled')
	}
}

pub fn device_default_mem_pool(device_id int) !MemPool {
	if device_id < 0 {
		return error('device_default_mem_pool requires non-negative device_id, got ${device_id}')
	}
	$if cuda ? {
		mut pool := voidptr(unsafe { nil })
		rc := C.cudaDeviceGetDefaultMemPool(unsafe { voidptr(&pool) }, device_id)
		if rc != 0 {
			return error('cudaDeviceGetDefaultMemPool(device=${device_id}) failed: rc=${rc}')
		}
		if pool == unsafe { nil } {
			return error('cudaDeviceGetDefaultMemPool(device=${device_id}) returned null mempool handle')
		}
		return pool
	}
	return error('CUDA memory pool unavailable in CPU stub build')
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
		rc := C.es_cuda_malloc_tracked(&ptr, bytes)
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
		C.es_cuda_free_tracked(ptr)
	}
}

const host_pinned_memfd_threshold = u64(64 * 1024 * 1024)
const host_pinned_mfd_cloexec = u32(0x0001)

struct HostPinnedAllocEntry {
	ptr          voidptr
	bytes        u64
	is_memfd_reg bool
}

struct HostPinnedAllocRegistry {
mut:
	mu      &sync.Mutex = sync.new_mutex()
	entries map[u64]HostPinnedAllocEntry
}

const g_host_pinned_reg = &HostPinnedAllocRegistry{
	mu:      sync.new_mutex()
	entries: map[u64]HostPinnedAllocEntry{}
}

fn page_align_host_pinned_bytes(bytes u64) !u64 {
	pg := sys.page_size()
	page_sz := if pg > 0 { u64(pg) } else { u64(4096) }
	rem := bytes % page_sz
	if rem == 0 {
		return bytes
	}
	pad := page_sz - rem
	if bytes > max_u64 - pad {
		return error('host pinned size ${bytes} overflows page alignment (${page_sz})')
	}
	return bytes + pad
}

fn alloc_host_pinned_memfd(map_bytes u64) !voidptr {
	$if cuda ? {
		$if linux {
			if map_bytes > u64(max_i64) {
				return error('memfd host pinned size ${map_bytes} exceeds off_t max')
			}
			fd := C.memfd_create(&char(c'es_host_pinned'), host_pinned_mfd_cloexec)
			if fd < 0 {
				return error('memfd_create failed (errno=${sys.last_errno()})')
			}
			if sys.ftruncate(fd, i64(map_bytes)) != 0 {
				err_no := sys.last_errno()
				_ = sys.close(fd)
				return error('ftruncate(${map_bytes}) failed (errno=${err_no})')
			}
			ptr := sys.mmap(unsafe { nil }, map_bytes, sys.prot_read | sys.prot_write,
				sys.map_shared, fd, 0)
			mmap_err := sys.last_errno()
			close_rc := sys.close(fd)
			close_err := sys.last_errno()
			if ptr == sys.map_failed || ptr == unsafe { nil } {
				return error('mmap(MAP_SHARED, ${map_bytes}) failed (errno=${mmap_err})')
			}
			if close_rc != 0 {
				_ = sys.munmap(ptr, map_bytes)
				return error('close(memfd) failed (errno=${close_err})')
			}
			reg_rc := C.cudaHostRegister(ptr, map_bytes, 0)
			if reg_rc != 0 {
				_ = C.cudaGetLastError()
				_ = sys.munmap(ptr, map_bytes)
				return error('cudaHostRegister(${map_bytes}) failed: rc=${reg_rc}')
			}
			return ptr
		}
	}
	return error('memfd host pinned allocation unsupported on this build/platform')
}

pub fn malloc_host_pinned(bytes u64) !voidptr {
	if bytes == 0 {
		return unsafe { nil }
	}
	$if cuda ? {
		mut use_memfd := false
		mut map_bytes := bytes
		$if linux {
			if bytes >= host_pinned_memfd_threshold {
				if aligned := page_align_host_pinned_bytes(bytes) {
					map_bytes = aligned
					use_memfd = true
				} else {
					eprintln('[cuda] WARN: memfd alignment failed for ${bytes} B (${err}); falling back to cudaHostAlloc')
				}
			}
		}
		reserved := reserve_host_ram(map_bytes, 'cuda.malloc_host_pinned')!
		defer {
			release_host_ram_reservation(reserved)
		}
		mut ptr := voidptr(unsafe { nil })
		mut entry_bytes := bytes
		mut is_memfd_reg := false
		if use_memfd {
			if mp := alloc_host_pinned_memfd(map_bytes) {
				ptr = mp
				entry_bytes = map_bytes
				is_memfd_reg = true
			} else {
				eprintln('[cuda] WARN: memfd pinned alloc (${map_bytes} B) failed (${err}); falling back to cudaHostAlloc')
			}
		}
		if !is_memfd_reg {
			rc := C.cudaHostAlloc(&ptr, bytes, 0)
			if rc != 0 {
				return error('cudaHostAlloc(${bytes}) failed: rc=${rc}')
			}
			entry_bytes = bytes
		}
		mut reg := unsafe { g_host_pinned_reg }
		reg.mu.lock()
		reg.entries[u64(ptr)] = HostPinnedAllocEntry{
			ptr:          ptr
			bytes:        entry_bytes
			is_memfd_reg: is_memfd_reg
		}
		reg.mu.unlock()
		track_pinned_alloc(ptr, entry_bytes)
		return ptr
	}
	return error('cudaHostAlloc unavailable in CPU stub build')
}

pub fn free_host_pinned(ptr voidptr) {
	if ptr == unsafe { nil } {
		return
	}
	$if cuda ? {
		key := u64(ptr)
		mut reg := unsafe { g_host_pinned_reg }
		reg.mu.lock()
		mut found := false
		mut entry := HostPinnedAllocEntry{}
		if e := reg.entries[key] {
			found = true
			entry = e
			reg.entries.delete(key)
		}
		reg.mu.unlock()
		if found && entry.is_memfd_reg {
			$if linux {
				unreg_rc := C.cudaHostUnregister(ptr)
				if unreg_rc != 0 {
					_ = C.cudaGetLastError()
					eprintln('[cuda] ERROR: cudaHostUnregister(${entry.bytes} B) failed: rc=${unreg_rc}; retaining mapping')
					reg.mu.lock()
					reg.entries[key] = entry
					reg.mu.unlock()
					return
				}
				if sys.munmap(ptr, entry.bytes) != 0 {
					eprintln('[cuda] ERROR: munmap(${entry.bytes} B) failed after cudaHostUnregister')
				}
				track_pinned_free(ptr)
				return
			}
		}
		track_pinned_free(ptr)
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
		C.cudaStreamCreateWithPriority(unsafe { voidptr(&c_st) }, 0, 0)
		C.cudaStreamCreateWithPriority(unsafe { voidptr(&d_st) }, 0, -1)
		C.cudaEventCreateWithFlags(unsafe { voidptr(&ev) }, 2)
		C.cudaStreamCreateWithPriority(unsafe { voidptr(&a_st) }, 1, 0)
		C.cudaEventCreateWithFlags(unsafe { voidptr(&af_ev) }, 2)
		C.cudaEventCreateWithFlags(unsafe { voidptr(&aj_ev) }, 2)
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
			C.es_cublas_release_stream(sp.aux)
			C.cudaStreamDestroy(sp.aux)
		}
		if sp.dma_ev != unsafe { nil } {
			C.cudaEventDestroy(sp.dma_ev)
		}
		if sp.dma != unsafe { nil } {
			C.es_cublas_release_stream(sp.dma)
			C.cudaStreamDestroy(sp.dma)
		}
		if sp.compute != unsafe { nil } {
			C.es_cublas_release_stream(sp.compute)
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
		C.cudaStreamCreateWithPriority(unsafe { voidptr(&s) }, 1, 0)
		return s
	}
	return unsafe { nil }
}

pub fn es_diff_live_workspace_bytes(stream Stream) u64 {
	$if cuda ? {
		return C.es_diff_live_workspace_bytes(stream)
	}
	return 0
}

pub fn es_diff_live_lt_handle_count(stream Stream) u32 {
	$if cuda ? {
		return C.es_diff_live_lt_handle_count(stream)
	}
	return 0
}

pub fn stream_destroy(s Stream) {
	$if cuda ? {
		if s != unsafe { nil } {
			C.es_cublas_release_stream(s)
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
		if C.cudaEventCreateWithFlags(unsafe { voidptr(&ev) }, cuda_event_disable_timing) == 0 {
			return ev
		}
	}
	return unsafe { nil }
}

pub fn event_create_blocking() !Event {
	$if cuda ? {
		mut ev := voidptr(unsafe { nil })
		rc := C.cudaEventCreateWithFlags(unsafe { voidptr(&ev) }, cuda_event_blocking_sync | cuda_event_disable_timing)
		if rc != 0 || ev == unsafe { nil } {
			return error('cudaEventCreateWithFlags(blocking) failed: rc=${rc}')
		}
		return ev
	}
	return error('cudaEventCreateWithFlags unavailable in CPU stub build')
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

pub fn event_query(ev Event) int {
	$if cuda ? {
		if ev != unsafe { nil } {
			return C.cudaEventQuery(ev)
		}
	}
	_ = ev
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

pub fn event_poll_sync(ev Event, stream Stream) int {
	$if cuda ? {
		if ev != unsafe { nil } && C.cudaEventRecord(ev, stream) == 0 {
			for {
				rc := event_query(ev)
				if rc == 0 {
					return 0
				}
				if rc != 600 {
					return C.cudaStreamSynchronize(stream)
				}
				C.sched_yield()
			}
		}
		return C.cudaStreamSynchronize(stream)
	}
	_ = ev
	_ = stream
	return 0
}

pub fn stream_wait_event(stream Stream, ev Event) int {
	$if cuda ? {
		if ev != unsafe { nil } {
			return C.cudaStreamWaitEvent(voidptr(stream), voidptr(ev), 0)
		}
	}
	_ = stream
	_ = ev
	return 0
}

pub fn memcpy_sync(dst voidptr, src voidptr, bytes u64, kind int) int {
	$if cuda ? {
		if bytes == 0 {
			return 0
		}
		rc := C.cudaMemcpy(dst, src, bytes, kind)
		if rc == 0 && kind != cuda_memcpy_device_to_host {
			// Pageable H2D/D2D cudaMemcpy returns after staging on legacy stream 0;
			// synchronize stream 0 so subsequent non-blocking stream work cannot race.
			return C.cudaStreamSynchronize(unsafe { nil })
		}
		return rc
	}
	_ = dst
	_ = src
	_ = bytes
	_ = kind
	return 0
}

pub fn supports_fp8_tc() bool {
	$if cuda ? {
		mut dev := 0
		if C.cudaGetDevice(&dev) != 0 {
			return false
		}
		mut major := 0
		mut minor := 0
		if C.cudaDeviceGetAttribute(&major, 75, dev) != 0 {
			return false
		}
		if C.cudaDeviceGetAttribute(&minor, 76, dev) != 0 {
			return false
		}
		return major > 8 || (major == 8 && minor >= 9)
	}
	return false
}

pub fn nc_mtp_shortlist_argmax_6b_f16(x_f16 voidptr, trellis voidptr, suh_f16 voidptr, svh_f16 voidptr, shortlist_blocks &i32, num_short_blocks i32, k_dim i32, n_dim i32, out_token_id &i32, scratch_vals &f32, scratch_ids &i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_mtp_shortlist_argmax_6b_f16(x_f16, trellis, suh_f16, svh_f16,
			shortlist_blocks, num_short_blocks, k_dim, n_dim, out_token_id, scratch_vals,
			scratch_ids, stream)
	}
	return es_err_unsupported
}

pub fn nc_mtp_subvocab_int8_argmax_f16(x_f16 voidptr, active_w_i8 &i8, active_scales_f32 &f32, active_token_ids &i32, active_cap i32, k_dim i32, out_token_id &i32, scratch_vals &f32, scratch_ids &i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_mtp_subvocab_int8_argmax_f16(x_f16, active_w_i8, active_scales_f32,
			active_token_ids, active_cap, k_dim, out_token_id, scratch_vals, scratch_ids, stream)
	}
	return es_err_unsupported
}

pub fn nc_quant_f16_to_fp8_e4m3_rowwise(src_f16 voidptr, dst_fp8 voidptr, row_scales_f32 &f32, rows i32, cols i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_quant_f16_to_fp8_e4m3_rowwise(src_f16, dst_fp8, row_scales_f32, rows,
			cols, stream)
	}
	return es_err_unsupported
}

pub fn nc_gemv_fp8_e4m3_rowwise_f16(x_f16 voidptr, w_fp8 voidptr, row_scales_f32 &f32, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_fp8_e4m3_rowwise_f16(x_f16, w_fp8, row_scales_f32, y_f16, rows,
			k_dim, n_dim, stream)
	}
	return es_err_unsupported
}

fn C.es_nc_gdp_wy_prewarm_scratch(max_batch_size i32, max_seq_len i32, h_v i32, stream voidptr) int
fn C.es_nc_gdp_step_verify_dpos_batched_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q_ptrs &voidptr, conv_state_k_ptrs &voidptr, conv_state_v_ptrs &voidptr, ssm_state_ptrs &voidptr, verify_conv_q_ptrs &voidptr, verify_conv_k_ptrs &voidptr, verify_conv_v_ptrs &voidptr, verify_ssm_ptrs &voidptr, out voidptr, d_slot_ids &i32, batch_size i32, slot_id_stride i32, stride i32, h_v i32, d_k i32, d_v i32, stream voidptr) int
fn C.es_nc_gdp_unwrite_rank3m_f32(ssm_state &f32, u_log &f32, k_log &f32, gamma_log &f32, ckpt_ssm &f32, fallback_flags &i32, batch_size i32, m_steps i32, h_v i32, d_k i32, d_v i32, gamma_min f32, stream voidptr) int
fn C.es_nc_gdp_wy_tree_verify_f16(q_norm voidptr, k_norm voidptr, v_in voidptr, beta_in voidptr, g_step_in &f32, ssm_in &f32, parent_idx &i32, out_raw voidptr, out_node_states &f32, batch_size i32, num_nodes i32, h_v i32, d_k i32, d_v i32, stream voidptr) int

pub fn nc_gdp_wy_prewarm_scratch(max_batch_size i32, max_seq_len i32, h_v i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_wy_prewarm_scratch(max_batch_size, max_seq_len, h_v, stream)
	}
	return es_err_unsupported
}

pub fn nc_gdp_step_verify_dpos_batched_f16(q_in voidptr, k_in voidptr, v_in voidptr, w_beta voidptr, w_decay voidptr, wo_gate voidptr, conv_w_q voidptr, conv_w_k voidptr, conv_w_v voidptr, a_log &f32, dt_bias &f32, o_norm voidptr, conv_state_q_ptrs &voidptr, conv_state_k_ptrs &voidptr, conv_state_v_ptrs &voidptr, ssm_state_ptrs &voidptr, verify_conv_q_ptrs &voidptr, verify_conv_k_ptrs &voidptr, verify_conv_v_ptrs &voidptr, verify_ssm_ptrs &voidptr, out voidptr, d_slot_ids &i32, batch_size i32, slot_id_stride i32, stride i32, h_v i32, d_k i32, d_v i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_step_verify_dpos_batched_f16(q_in, k_in, v_in, w_beta, w_decay,
			wo_gate, conv_w_q, conv_w_k, conv_w_v, a_log, dt_bias, o_norm, conv_state_q_ptrs,
			conv_state_k_ptrs, conv_state_v_ptrs, ssm_state_ptrs, verify_conv_q_ptrs,
			verify_conv_k_ptrs, verify_conv_v_ptrs, verify_ssm_ptrs, out, d_slot_ids, batch_size,
			slot_id_stride, stride, h_v, d_k, d_v, stream)
	}
	return es_err_unsupported
}

pub fn nc_gdp_unwrite_rank3m_f32(ssm_state &f32, u_log &f32, k_log &f32, gamma_log &f32, ckpt_ssm &f32, fallback_flags &i32, batch_size i32, m_steps i32, h_v i32, d_k i32, d_v i32, gamma_min f32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_unwrite_rank3m_f32(ssm_state, u_log, k_log, gamma_log, ckpt_ssm,
			fallback_flags, batch_size, m_steps, h_v, d_k, d_v, gamma_min, stream)
	}
	return es_err_unsupported
}

pub fn nc_gdp_wy_tree_verify_f16(q_norm voidptr, k_norm voidptr, v_in voidptr, beta_in voidptr, g_step_in &f32, ssm_in &f32, parent_idx &i32, out_raw voidptr, out_node_states &f32, batch_size i32, num_nodes i32, h_v i32, d_k i32, d_v i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gdp_wy_tree_verify_f16(q_norm, k_norm, v_in, beta_in, g_step_in, ssm_in,
			parent_idx, out_raw, out_node_states, batch_size, num_nodes, h_v, d_k, d_v, stream)
	}
	return es_err_unsupported
}

fn C.es_nc_gemv_lmhead_pruned_f16(x_f16 voidptr, w_planes voidptr, row_scales_f16 voidptr, out_logits &f32, out_topk_ids &i32, out_topk_vals &f32, out_survivor_counts &i32, rows i32, vocab_size i32, k_dim i32, num_planes i32, top_k i32, softcap f32, want_full_logits i32, stream voidptr) int
fn C.es_nc_gemv_4b6b_qkvgate_f16(x_f16 voidptr, shared_suh_f16 voidptr, trellis_q voidptr, svh_q_f16 voidptr, y_q_f16 voidptr, n_q i32, bpw_q i32, trellis_k voidptr, svh_k_f16 voidptr, y_k_f16 voidptr, n_k i32, bpw_k i32, trellis_v voidptr, svh_v_f16 voidptr, y_v_f16 voidptr, n_v i32, bpw_v i32, trellis_g voidptr, svh_g_f16 voidptr, y_g_f16 voidptr, n_g i32, bpw_g i32, work_x_rot_f16 voidptr, rows i32, k_dim i32, stream voidptr) int

pub fn nc_gemv_lmhead_pruned_f16(x_f16 voidptr, w_planes voidptr, row_scales_f16 voidptr, out_logits &f32, out_topk_ids &i32, out_topk_vals &f32, out_survivor_counts &i32, rows i32, vocab_size i32, k_dim i32, num_planes i32, top_k i32, softcap f32, want_full_logits i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_lmhead_pruned_f16(x_f16, w_planes, row_scales_f16, out_logits,
			out_topk_ids, out_topk_vals, out_survivor_counts, rows, vocab_size, k_dim,
			num_planes, top_k, softcap, want_full_logits, stream)
	}
	return es_err_unsupported
}

pub fn nc_gemv_4b6b_qkvgate_f16(x_f16 voidptr, shared_suh_f16 voidptr, trellis_q voidptr, svh_q_f16 voidptr, y_q_f16 voidptr, n_q i32, bpw_q i32, trellis_k voidptr, svh_k_f16 voidptr, y_k_f16 voidptr, n_k i32, bpw_k i32, trellis_v voidptr, svh_v_f16 voidptr, y_v_f16 voidptr, n_v i32, bpw_v i32, trellis_g voidptr, svh_g_f16 voidptr, y_g_f16 voidptr, n_g i32, bpw_g i32, work_x_rot_f16 voidptr, rows i32, k_dim i32, stream Stream) int {
	$if cuda ? {
		return C.es_nc_gemv_4b6b_qkvgate_f16(x_f16, shared_suh_f16, trellis_q, svh_q_f16,
			y_q_f16, n_q, bpw_q, trellis_k, svh_k_f16, y_k_f16, n_k, bpw_k, trellis_v,
			svh_v_f16, y_v_f16, n_v, bpw_v, trellis_g, svh_g_f16, y_g_f16, n_g, bpw_g,
			work_x_rot_f16, rows, k_dim, stream)
	}
	return es_err_unsupported
}
