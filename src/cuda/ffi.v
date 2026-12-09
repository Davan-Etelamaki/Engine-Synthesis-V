module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

$if cuda ? {
	#flag -I /usr/local/cuda-13.4/include
	#flag -L /usr/local/cuda-13.4/lib64
	#flag -Wl,-rpath,/usr/local/cuda-13.4/lib64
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
	fn C.cudaMemsetAsync(devPtr voidptr, value int, count u64, stream voidptr) int
	fn C.cudaStreamCreateWithPriority(pStream &voidptr, flags u32, priority int) int
	fn C.cudaStreamDestroy(stream voidptr) int
	fn C.cudaStreamSynchronize(stream voidptr) int
	fn C.cudaEventCreateWithFlags(pEvent &voidptr, flags u32) int
	fn C.cudaEventDestroy(event voidptr) int
	fn C.cudaEventRecord(event voidptr, stream voidptr) int
	fn C.cudaStreamWaitEvent(stream voidptr, event voidptr, flags u32) int
	fn C.cudaGraphCreate(pGraph &voidptr, flags u32) int
	fn C.cudaStreamBeginCapture(stream voidptr, mode int) int
	fn C.cudaStreamEndCapture(stream voidptr, pGraph &voidptr) int
	fn C.cudaGraphInstantiate(pGraphExec &voidptr, graph voidptr, flags u64) int
	fn C.cudaGraphLaunch(graphExec voidptr, stream voidptr) int
	fn C.cudaGraphExecDestroy(graphExec voidptr) int
	fn C.cudaGraphDestroy(graph voidptr) int
	fn C.cudaGetDeviceCount(count &int) int
	fn C.cudaMemGetInfo(free &u64, total &u64) int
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

fn C.es_gemv_exl3(x voidptr, w_packed voidptr, scales voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream voidptr) int
fn C.es_gemv_exl3_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream voidptr) int
fn C.es_gemv_nvfp4(x voidptr, w_packed voidptr, w_scales_e4m3 voidptr, global_scale f32, y voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) int
fn C.es_gemv_dense(x voidptr, w voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, dtype i32, stream voidptr) int
fn C.es_sealkv_seal_page(sealkv_fp16 voidptr, page_fp16_slot &i32, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, num_pages i32, page_size i32, num_kv_heads i32, head_dim i32, d_page_ids &i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_decode(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream voidptr) int
fn C.es_nvfp4_mirror_page(k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, desc &C.EsGraphDesc, page_idx i32, phys i32, slot i32, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_prefill(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, total_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream voidptr) int
fn C.es_gdn_step_staged(qkvz voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_heads i32, head_dim i32, staged_mode i32, stream voidptr) int
fn C.es_gdn_step_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream voidptr) int
fn C.es_moe_route_and_gemv(hidden voidptr, router_logits voidptr, expert_weights voidptr, out voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream voidptr) int
fn C.es_qsa_topk(q_idx voidptr, k_idx voidptr, d_seqlens &i32, d_topk_indices &i32, bsz i32, top_k i32, page_size i32, stream voidptr) int
fn C.es_gr_mix(x voidptr, proj_h voidptr, upx_h voidptr, w_h voidptr, rms_eps f32, dots voidptr, post_out voidptr, mixed_out voidptr, y_prev voidptr, post_prev voidptr, rows i32, hidden_dim i32, proj_m i32, stream voidptr) int
fn C.es_rmsnorm_f16(x voidptr, weight voidptr, residual voidptr, out voidptr, rows i32, hidden_dim i32, eps f32, add_residual i32, unit_offset i32, stream voidptr) int
fn C.es_rope_yarn_f16(q voidptr, k voidptr, d_positions &i32, rows i32, num_q_heads i32, num_kv_heads i32, head_dim i32, rotary_dim i32, base_theta f32, yarn_scale f32, yarn_attn_factor f32, beta_fast f32, beta_slow f32, orig_max_pos i32, stream voidptr) int
fn C.es_swiglu_f16(gate voidptr, up voidptr, out voidptr, rows i32, inter_dim i32, stream voidptr) int
fn C.es_kv_append_fp16(k_new voidptr, v_new voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_kv_append_nvfp4(k_new voidptr, v_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &C.EsGraphDesc, num_kv_heads i32, head_dim i32, page_size i32, stream voidptr) int
fn C.es_qsa_stage_and_pool(k_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_pooled_e4m3 voidptr, d_seqlens &i32, d_block_table &i32, bsz i32, new_tokens i32, max_seq_pages i32, max_blocks i32, num_kv_heads i32, head_dim i32, page_size i32, cr i32, stream voidptr) int
fn C.es_sample_top_k_p(logits &f32, d_history &i32, d_hist_lens &i32, d_out_tokens &i32, d_out_logprobs &f32, bsz i32, vocab_size i32, history_stride i32, temperature f32, top_k i32, top_p f32, rep_penalty f32, freq_penalty f32, pres_penalty f32, rng_seed u64, stream voidptr) int
fn C.es_mtp_draft_step(hidden voidptr, tok_emb voidptr, proj_w voidptr, norm_w voidptr, lm_head_w voidptr, next_hidden_out voidptr, logits_out &f32, draft_tok_out &i32, bsz i32, hidden_dim i32, vocab_size i32, rms_eps f32, stream voidptr) int
fn C.es_embed_lookup_f16(d_token_ids &i32, embed_w voidptr, out voidptr, rows i32, hidden_dim i32, vocab_size i32, stream voidptr) int
fn C.es_residual_add_f16(dst voidptr, addend voidptr, elems i32, stream voidptr) int
fn C.es_gate_scaled_residual_add_f16(dst voidptr, addend voidptr, gate_row &f32, rows i32, hidden_dim i32, stream voidptr) int
fn C.es_rmsnorm_per_head_f16(x voidptr, weight voidptr, rows i32, num_heads i32, head_dim i32, eps f32, unit_offset i32, stream voidptr) int
fn C.es_rmsnorm_grouped_f32_f16(x voidptr, weight voidptr, out voidptr, rows_total i32, num_groups i32, group_dim i32, eps f32, unit_offset i32, stream voidptr) int
fn C.es_cast_f16_to_f32(src voidptr, dst &f32, elems i32, stream voidptr) int
fn C.es_hc_expand_f32(x_f16 voidptr, streams_f32 &f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_gr_mix_f32(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, inject_w voidptr, rms_eps f32, post_out &f32, mixed_f16 voidptr, dots_f32 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_gr_apply_f32(streams_f32 &f32, sub_f16 voidptr, post_w &f32, rows i32, hidden_dim i32, hc_mult i32, stream voidptr) int
fn C.es_hc_collapse_f16(streams_f32 &f32, hc_norm_w voidptr, down_w voidptr, up_w voidptr, rms_eps f32, out_f16 voidptr, rows i32, hidden_dim i32, hc_mult i32, lowrank i32, stream voidptr) int
fn C.es_attn_sigmoid_gate_f16(q_interleaved voidptr, attn_in voidptr, attn_out voidptr, rows i32, num_q_heads i32, head_dim i32, stream voidptr) int
fn C.es_gdn_gated_rmsnorm_f16(x_f16 voidptr, weight_f16 voidptr, z_f16 voidptr, out_f16 voidptr, rows i32, num_heads i32, head_dim i32, eps f32, unit_offset i32, is_sigmoid i32, stream voidptr) int
fn C.es_moe_topk_f32(hidden_f16 voidptr, gate_w_f16 voidptr, out_expert_ids &i32, out_weights &f32, out_shared_gate &f32, shared_gate_w_f16 voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream voidptr) int
fn C.es_moe_experts_exl3(hidden_f16 voidptr, d_expert_ids &i32, d_weights &f32, d_gate_trellis &voidptr, d_gate_suh &voidptr, d_gate_svh &voidptr, d_up_trellis &voidptr, d_up_suh &voidptr, d_up_svh &voidptr, d_down_trellis &voidptr, d_down_suh &voidptr, d_down_svh &voidptr, scratch voidptr, out_f16 voidptr, rows i32, hidden_dim i32, inter_dim i32, top_k i32, bpw i32, cb i32, stream voidptr) int
fn C.es_ple_inject_f32(streams_f32 &f32, ple_emb &f32, key_proj voidptr, val_proj voidptr, norm_key voidptr, norm_qry voidptr, norm_cnv voidptr, conv1d voidptr, tmp_key &f32, tmp_val &f32, tmp_gated &f32, state &f32, state_next &f32, slot_ids &i32, rows i32, rps i32, nseg i32, ple_dim i32, hidden_dim i32, hc_mult i32, win i32, k_sz i32, dilation i32, norm_key_len i32, norm_qry_len i32, norm_cnv_len i32, conv_len i32, eps f32, gate_scale f32, stream voidptr) int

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
	compute Stream
	dma     Stream
	dma_ev  Event
}

pub fn new_stream_pair() StreamPair {
	$if cuda ? {
		mut c_st := voidptr(unsafe { nil })
		mut d_st := voidptr(unsafe { nil })
		mut ev := voidptr(unsafe { nil })
		C.cudaStreamCreateWithPriority(&c_st, 0, 0)
		C.cudaStreamCreateWithPriority(&d_st, 0, -1)
		C.cudaEventCreateWithFlags(&ev, 2)
		return StreamPair{
			compute: c_st
			dma:     d_st
			dma_ev:  ev
		}
	}
	return StreamPair{
		compute: unsafe { nil }
		dma:     unsafe { nil }
		dma_ev:  unsafe { nil }
	}
}

pub fn (mut sp StreamPair) destroy() {
	$if cuda ? {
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

pub fn (sp &StreamPair) dma_h2d_sync(dst voidptr, src voidptr, bytes u64) int {
	$if cuda ? {
		if bytes == 0 {
			return 0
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

// Kernel ABI wrappers
pub fn gemv_exl3(x voidptr, w_packed voidptr, scales voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream Stream) int {
	return C.es_gemv_exl3(x, w_packed, scales, y, rows, k_dim, n_dim, bits_per_weight, codebook_id, stream)
}

pub fn gemv_exl3_had(x voidptr, trellis voidptr, suh voidptr, svh voidptr, work_x voidptr, y voidptr, rows i32, k_dim i32, n_dim i32, bits_per_weight i32, codebook_id i32, stream Stream) int {
	return C.es_gemv_exl3_had(x, trellis, suh, svh, work_x, y, rows, k_dim, n_dim, bits_per_weight, codebook_id, stream)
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

pub fn nvfp4_paged_attn_decode(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream Stream) int {
	return C.es_nvfp4_paged_attn_decode(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, stream)
}

pub fn nvfp4_mirror_page(k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, desc &C.EsGraphDesc, page_idx i32, phys i32, slot i32, num_kv_heads i32, head_dim i32, page_size i32, stream Stream) int {
	return C.es_nvfp4_mirror_page(k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, desc, page_idx, phys, slot, num_kv_heads, head_dim, page_size, stream)
}

pub fn nvfp4_paged_attn_prefill(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, total_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream Stream) int {
	return C.es_nvfp4_paged_attn_prefill(q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16, page_fp16_slot, desc, out, total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, stream)
}

pub fn gdn_step_staged(qkvz voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_heads i32, head_dim i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_staged(qkvz, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, d_slots, out, bsz, seqlen, num_heads, head_dim, staged_mode, stream)
}

// gdn_step_v2 wraps the GDN ABI v2 kernel (Phase-1 item 4). See es_kernels.h
// es_gdn_step_v2 for the binding argument and state-layout contract.
pub fn gdn_step_v2(qkv voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, a_proj voidptr, b_proj voidptr, a_log voidptr, dt_bias voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_k_heads i32, head_k_dim i32, num_v_heads i32, head_v_dim i32, num_gdn_layers i32, slots i32, group_factor i32, layer_idx i32, staged_mode i32, stream Stream) int {
	return C.es_gdn_step_v2(qkv, conv_w, conv_b, base_conv_state, base_ssm_state, stage_conv_state, stage_ssm_state, a_proj, b_proj, a_log, dt_bias, d_slots, out, bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream)
}

pub fn moe_route_and_gemv(hidden voidptr, router_logits voidptr, expert_weights voidptr, out voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream Stream) int {
	return C.es_moe_route_and_gemv(hidden, router_logits, expert_weights, out, rows, hidden_dim, num_experts, top_k, conf_prune_thresh, stream)
}

// Pooled indexer-K row width (elements). MUST match QSA_IDX_DIM in
// kernels/cuda/es_qsa_topk.cu (pinned there by static_assert); qwen4_exp's
// load-time indexer-readiness gate compares manifest indexer_head_dim to this
// and keeps the legacy feed when the geometry disagrees.
pub const qsa_idx_dim = 64

pub fn qsa_topk(q_idx voidptr, k_idx voidptr, d_seqlens &i32, d_topk_indices &i32, bsz i32, top_k i32, page_size i32, stream Stream) int {
	return C.es_qsa_topk(q_idx, k_idx, d_seqlens, d_topk_indices, bsz, top_k, page_size, stream)
}

pub fn gr_mix(x voidptr, proj_h voidptr, upx_h voidptr, w_h voidptr, rms_eps f32, dots voidptr, post_out voidptr, mixed_out voidptr, y_prev voidptr, post_prev voidptr, rows i32, hidden_dim i32, proj_m i32, stream Stream) int {
	return C.es_gr_mix(x, proj_h, upx_h, w_h, rms_eps, dots, post_out, mixed_out, y_prev, post_prev, rows, hidden_dim, proj_m, stream)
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

pub fn qsa_stage_and_pool(k_new voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_pooled_e4m3 voidptr, d_seqlens &i32, d_block_table &i32, bsz i32, new_tokens i32, max_seq_pages i32, max_blocks i32, num_kv_heads i32, head_dim i32, page_size i32, cr i32, stream Stream) int {
	return C.es_qsa_stage_and_pool(k_new, k_nvfp4, k_scales_e4m3, k_pooled_e4m3, d_seqlens, d_block_table, bsz, new_tokens, max_seq_pages, max_blocks, num_kv_heads, head_dim, page_size, cr, stream)
}

pub fn sample_top_k_p(logits &f32, d_history &i32, d_hist_lens &i32, d_out_tokens &i32, d_out_logprobs &f32, bsz i32, vocab_size i32, history_stride i32, temperature f32, top_k i32, top_p f32, rep_penalty f32, freq_penalty f32, pres_penalty f32, rng_seed u64, stream Stream) int {
	return C.es_sample_top_k_p(logits, d_history, d_hist_lens, d_out_tokens, d_out_logprobs, bsz, vocab_size, history_stride, temperature, top_k, top_p, rep_penalty, freq_penalty, pres_penalty, rng_seed, stream)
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

pub fn ple_inject_f32(streams_f32 &f32, ple_emb &f32, key_proj voidptr, val_proj voidptr, norm_key voidptr, norm_qry voidptr, norm_cnv voidptr, conv1d voidptr, tmp_key &f32, tmp_val &f32, tmp_gated &f32, state &f32, state_next &f32, slot_ids &i32, rows i32, rps i32, nseg i32, ple_dim i32, hidden_dim i32, hc_mult i32, win i32, k_sz i32, dilation i32, norm_key_len i32, norm_qry_len i32, norm_cnv_len i32, conv_len i32, eps f32, gate_scale f32, stream Stream) int {
	return C.es_ple_inject_f32(streams_f32, ple_emb, key_proj, val_proj, norm_key, norm_qry, norm_cnv, conv1d, tmp_key, tmp_val, tmp_gated, state, state_next, slot_ids, rows, rps, nseg, ple_dim, hidden_dim, hc_mult, win, k_sz, dilation, norm_key_len, norm_qry_len, norm_cnv_len, conv_len, eps, gate_scale, stream)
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

pub fn moe_experts_exl3(hidden_f16 voidptr, d_expert_ids &i32, d_weights &f32, d_gate_trellis &voidptr, d_gate_suh &voidptr, d_gate_svh &voidptr, d_up_trellis &voidptr, d_up_suh &voidptr, d_up_svh &voidptr, d_down_trellis &voidptr, d_down_suh &voidptr, d_down_svh &voidptr, scratch voidptr, out_f16 voidptr, rows i32, hidden_dim i32, inter_dim i32, top_k i32, bpw i32, cb i32, stream Stream) int {
	return C.es_moe_experts_exl3(hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, scratch, out_f16, rows, hidden_dim, inter_dim, top_k, bpw, cb, stream)
}

// CUDA Graph bucket capture & replay runner keyed by (bucket_rows, max_seq_pages)
// plus exact token width (':w<rows>') only when I-1 multi-row extents are armed
// (EXL3_DEV_EXTENTS); with the gate OFF keys and graphs are identical to before.
pub struct GraphBucketKey {
pub:
	bucket_rows   int
	max_seq_pages int
	rows          int // 0 = legacy single-width key; >0 = exact capture width
}

pub fn (k GraphBucketKey) str_key() string {
	if k.rows > 0 {
		return '${k.bucket_rows}:${k.max_seq_pages}:w${k.rows}'
	}
	return '${k.bucket_rows}:${k.max_seq_pages}'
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
	host_seqlens []i32
	host_table   []i32
	host_row_ids []i32
}

pub struct GraphBucketRunner {
pub:
	buckets       []int
	max_seq_pages int
pub mut:
	entries map[string]GraphBucketEntry
}

pub fn new_graph_bucket_runner(buckets []int, max_seq_pages int) GraphBucketRunner {
	mut sorted := buckets.clone()
	sorted.sort()
	return GraphBucketRunner{
		buckets:       sorted
		max_seq_pages: max_seq_pages
		entries:       map[string]GraphBucketEntry{}
	}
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

pub fn (mut r GraphBucketRunner) begin_capture(key GraphBucketKey, stream Stream) ! {
	mut entry := r.get_or_alloc(key)!
	$if cuda ? {
		if entry.exec != unsafe { nil } {
			C.cudaGraphExecDestroy(entry.exec)
			entry.exec = unsafe { nil }
		}
		if entry.graph != unsafe { nil } {
			C.cudaGraphDestroy(entry.graph)
			entry.graph = unsafe { nil }
		}
		rc := C.cudaStreamBeginCapture(stream, cuda_stream_capture_mode_relaxed)
		if rc != 0 {
			return error('cudaStreamBeginCapture(${key.str_key()}) failed: rc=${rc}')
		}
	}
	_ = stream
	entry.captured = false
}

pub fn (mut r GraphBucketRunner) end_capture_and_instantiate(key GraphBucketKey, stream Stream) ! {
	mut entry := r.get_or_alloc(key)!
	$if cuda ? {
		mut gr := voidptr(unsafe { nil })
		rc_end := C.cudaStreamEndCapture(stream, &gr)
		if rc_end != 0 {
			return error('cudaStreamEndCapture(${key.str_key()}) failed: rc=${rc_end}')
		}
		mut ex := voidptr(unsafe { nil })
		rc_inst := C.cudaGraphInstantiate(&ex, gr, 0)
		if rc_inst != 0 {
			C.cudaGraphDestroy(gr)
			return error('cudaGraphInstantiate(${key.str_key()}) failed: rc=${rc_inst}')
		}
		entry.graph = gr
		entry.exec = ex
	}
	_ = stream
	entry.captured = true
}

pub fn (mut r GraphBucketRunner) update_and_launch(key GraphBucketKey, active_rows int, extra_tokens int, host_seqlens []i32, host_block_table []i32, host_row_ids []i32, sp &StreamPair) !bool {
	mut entry := r.get_or_alloc(key)!
	if active_rows > key.bucket_rows {
		return error('active_rows ${active_rows} exceeds bucket ${key.bucket_rows}')
	}
	entry.desc.active_rows = i32(active_rows)
	entry.desc.extra_tokens = i32(extra_tokens)
	for i := 0; i < host_seqlens.len && i < entry.host_seqlens.len; i++ {
		entry.host_seqlens[i] = host_seqlens[i]
	}
	for i := 0; i < host_block_table.len && i < entry.host_table.len; i++ {
		entry.host_table[i] = host_block_table[i]
	}
	for i := 0; i < host_row_ids.len && i < entry.host_row_ids.len; i++ {
		entry.host_row_ids[i] = host_row_ids[i]
	}
	if !entry.captured {
		return false
	}
	$if cuda ? {
		if entry.desc.d_cache_seqlens != unsafe { nil } && entry.host_seqlens.len > 0 {
			sp.dma_h2d_sync(entry.desc.d_cache_seqlens, entry.host_seqlens.data, u64(entry.host_seqlens.len) * 4)
		}
		if entry.desc.d_block_table != unsafe { nil } && entry.host_table.len > 0 {
			sp.dma_h2d_sync(entry.desc.d_block_table, entry.host_table.data, u64(entry.host_table.len) * 4)
		}
		if entry.desc.d_row_ids != unsafe { nil } && entry.host_row_ids.len > 0 {
			sp.dma_h2d_sync(entry.desc.d_row_ids, entry.host_row_ids.data, u64(entry.host_row_ids.len) * 4)
		}
		if entry.exec != unsafe { nil } {
			rc := C.cudaGraphLaunch(entry.exec, sp.compute)
			if rc != 0 {
				return error('cudaGraphLaunch(${key.str_key()}) failed: rc=${rc}')
			}
		}
	}
	entry.replay_count++
	return true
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
}
