module cuda

#flag -I @VMODROOT/kernels/include
#flag @VMODROOT/kernels/cuda/es_stub.c
#include "es_kernels.h"

$if cuda ? {
	#flag -lcudart
	#include <cuda_runtime.h>
	fn C.cudaMalloc(devPtr &voidptr, size u64) int
	fn C.cudaFree(devPtr voidptr) int
	fn C.cudaHostAlloc(pHost &voidptr, size u64, flags u32) int
	fn C.cudaFreeHost(ptr voidptr) int
	fn C.cudaMemcpyAsync(dst voidptr, src voidptr, count u64, kind int, stream voidptr) int
	fn C.cudaStreamCreateWithPriority(pStream &voidptr, flags u32, priority int) int
	fn C.cudaStreamDestroy(stream voidptr) int
	fn C.cudaEventCreateWithFlags(pEvent &voidptr, flags u32) int
	fn C.cudaEventRecord(event voidptr, stream voidptr) int
	fn C.cudaStreamWaitEvent(stream voidptr, event voidptr, flags u32) int
	fn C.cudaGraphLaunch(graphExec voidptr, stream voidptr) int
}

pub type Stream = voidptr
pub type Event = voidptr
pub type GraphExec = voidptr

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
fn C.es_gemv_nvfp4(x voidptr, w_packed voidptr, w_scales_e4m3 voidptr, global_scale f32, y voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) int
fn C.es_sealkv_seal_page(k_fp16 voidptr, v_fp16 voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, num_pages i32, page_size i32, num_kv_heads i32, head_dim i32, d_page_ids &i32, stream voidptr) int
fn C.es_nvfp4_paged_attn_decode(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, sealkv_fp16 voidptr, page_fp16_slot &i32, desc &C.EsGraphDesc, out voidptr, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream voidptr) int
fn C.es_nvfp4_paged_attn_prefill(q voidptr, k_nvfp4 voidptr, k_scales_e4m3 voidptr, k_mean_fp16 voidptr, v_nvfp4 voidptr, v_scales_e4m3 voidptr, desc &C.EsGraphDesc, out voidptr, total_tokens i32, num_q_heads i32, num_kv_heads i32, head_dim i32, page_size i32, sm_scale f32, stream voidptr) int
fn C.es_gdn_step_staged(qkvz voidptr, conv_w voidptr, conv_b voidptr, base_conv_state voidptr, base_ssm_state voidptr, stage_conv_state voidptr, stage_ssm_state voidptr, d_slots &i32, out voidptr, bsz i32, seqlen i32, num_heads i32, head_dim i32, staged_mode i32, stream voidptr) int
fn C.es_moe_route_and_gemv(hidden voidptr, router_logits voidptr, expert_weights voidptr, out voidptr, rows i32, hidden_dim i32, num_experts i32, top_k i32, conf_prune_thresh f32, stream voidptr) int
fn C.es_qsa_topk(q_idx voidptr, k_idx voidptr, d_seqlens &i32, d_topk_indices &i32, bsz i32, top_k i32, page_size i32, stream voidptr) int
fn C.es_gr_mix(x voidptr, proj_h voidptr, upx_h voidptr, w_h voidptr, rms_eps f32, dots voidptr, post_out voidptr, mixed_out voidptr, y_prev voidptr, post_prev voidptr, rows i32, hidden_dim i32, proj_m i32, stream voidptr) int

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
			dma: d_st
			dma_ev: ev
		}
	}
	return StreamPair{
		compute: unsafe { nil }
		dma: unsafe { nil }
		dma_ev: unsafe { nil }
	}
}

pub fn (sp &StreamPair) dma_h2d_sync(dst voidptr, src voidptr, bytes u64) int {
	$if cuda ? {
		rc := C.cudaMemcpyAsync(dst, src, bytes, 1, sp.dma)
		if rc != 0 {
			return rc
		}
		C.cudaEventRecord(sp.dma_ev, sp.dma)
		return C.cudaStreamWaitEvent(sp.compute, sp.dma_ev, 0)
	}
	_ = dst
	_ = src
	_ = bytes
	return 0
}
