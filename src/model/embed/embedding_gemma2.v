module embed

// EmbeddingGemma-2 (`google/embeddinggemma-2`) — selective text-tower loader and
// GPU-accelerated (sm_87 Jetson Orin unified memory, sm_89, sm_120) / CPU-fallback encoder.
// Single-shard `model.safetensors`, 413 `language_model.*` BF16 tensors.

import contracts
import cuda
import loader.manifest as loader_manifest
import loader.runtime
import math
import model.adapters
import os
import sync
import tokenizer

pub const eg2_model_type = 'embedding_gemma2'
pub const eg2_shard_name = 'model.safetensors' // single-shard (index says one file, no shards)
pub const eg2_tok_proto_name = 'tokenizer.model' // repo SIDE CAR proto (R-1b) — NOT in-payload
pub const eg2_text_namespace = 'language_model.' // selective-load prefix (413 of 1 376 tensors, 516.9 MB of 1 419.8 MB)
pub const eg2_layers = 24
pub const eg2_hidden_size = 512
pub const eg2_intermediate = 2048
pub const eg2_vocab = 262_144
pub const eg2_max_ctx = 262_144
pub const eg2_embedding_dim = 768 // pooler output (embedding_projection 768x512)
pub const eg2_sliding_window = 512
pub const eg2_rms_norm_eps = 1e-6
pub const eg2_rope_theta_full = 1e6 // full-attention layers
pub const eg2_rope_theta_sliding = 1e4 // sliding-window layers (per-kind theta via rope_parameters override)
pub const eg2_text_tensor_count = 413

// Attention geometry is HETEROGENEOUS per layer — no uniform head map:
// - normal layers: 4 Q / 2 KV heads, head_dim 256 (q_proj 1024x512, k/v 512x512, o 512x1024)
// - MQA layers: 4 Q / 1 KV head, head_dim 512 (q_proj 2048x512, k/v 512x512, o 512x2048)
pub const eg2_mqa_layers = [5, 11, 17, 23] // confirmed by q_proj shapes in S0 TSV

// Layer pattern: 5 sliding-window : 1 full, four cycles; full-attention layers:
pub const eg2_full_layers = [5, 11, 17, 23]

// Matryoshka truncation dims (truncate then RENORM — order matters).
pub const eg2_mrl_dims = contracts.eg2_mrl_dims

pub fn eg2_is_mqa(idx int) bool {
	mut found := false
	for m in eg2_mqa_layers {
		if m == idx {
			found = true
			break
		}
	}
	return found
}

pub fn eg2_is_full_attention(idx int) bool {
	mut found := false
	for m in eg2_full_layers {
		if m == idx {
			found = true
			break
		}
	}
	return found
}

// ---- cfg adapter (R-1c) ----------------------------------------------------
// The Qwen-centric cfg loader cannot express EG2's per-layer heterogeneity
// (MQA layers 512-wide vs 256-wide heads), so ModelConfig carries only the
// uniform envelope (head_dim=256, kv_heads=2 = NORMAL layers) and the per-layer
// truth lives in eg2_head_dim()/eg2_num_kv_heads(); forward code MUST take
// head geometry from those, never from cfg.head_dim/num_key_value_heads.
pub fn eg2_adapt_config(cfg &loader_manifest.ModelConfig) loader_manifest.ModelConfig {
	return loader_manifest.ModelConfig{
		arch:                             'EmbeddingGemma2Model'
		model_type:                       eg2_model_type
		num_hidden_layers:                eg2_layers
		num_attention_heads:              4
		num_key_value_heads:              2
		head_dim:                         256
		rotary_dim:                       256
		hidden_size:                      eg2_hidden_size
		intermediate_size:                eg2_intermediate
		moe_intermediate_size:            0
		shared_expert_intermediate_size:  0
		num_experts:                      0
		num_experts_per_tok:              0
		full_attention_interval:          5
		linear_num_key_heads:             0
		linear_num_value_heads:           0
		linear_key_head_dim:              0
		linear_value_head_dim:            0
		linear_conv_kernel_dim:           0
		vocab_size:                       eg2_vocab
		max_position_embeddings:          eg2_max_ctx
		original_max_position_embeddings: eg2_max_ctx
		rms_norm_eps:                     f32(eg2_rms_norm_eps)
		rope_theta:                       f32(eg2_rope_theta_full)
		rope_factor:                      1.0
		partial_rotary_factor:            0.5
		hc_count:                         0
		hc_lowrank:                       0
		output_gate_type:                 'gelu_new'
		indexer_n_heads:                  0
		indexer_kv_heads:                 1
		indexer_head_dim:                 0
		indexer_budget:                   0
		indexer_compress_ratio:           4
		ple_layer_ids:                    []
		ple_embed_dim:                    eg2_hidden_size
		ple_conv_kernel_size:             4
		ngram_size:                       3
		heads_per_ngram:                  8
		eos_token_id:                     1 // EG2 tokenizer eos <eos> (cfg default 248044 overridden)
		image_token_id:                   cfg.image_token_id
		mtp_num_hidden_layers:            0
		mtp_use_dedicated_embeddings:     false
		layer_types:                      []
	}
}

pub fn eg2_layer_types() []string {
	mut out := []string{cap: eg2_layers}
	for l := 0; l < eg2_layers; l++ {
		out << if eg2_is_full_attention(l) { 'full_attention' } else { 'sliding_attention' }
	}
	return out
}

// Rope theta actually in force for a layer (hf config rope_parameters override
// per attention kind; measured facts, not assumed):
pub fn eg2_rope_theta_for(idx int) f64 {
	if eg2_is_full_attention(idx) {
		return eg2_rope_theta_full
	}
	return eg2_rope_theta_sliding
}

pub fn eg2_head_dim(idx int) int {
	if eg2_is_mqa(idx) {
		return 512
	}
	return 256
}

pub fn eg2_num_kv_heads(idx int) int {
	if eg2_is_mqa(idx) {
		return 1
	}
	return 2
}

// Encode contract (model card): input = <bos> + task_prefixed segments + <eos>;
// mean-pool over non-masked tokens -> embedding_projection (768x512) ->
// L2 normalize -> optional MRL truncate+renorm. Retrieval prefixes (caller
// substitutes placeholders):
// Matches tokenizer.eg2_format_query('') and tokenizer.eg2_format_document('', '') (model card contract).
pub const eg2_prefix_query = 'task: search result | query: '
pub const eg2_prefix_passage = 'title: none | text: '

// ---- S2/S3: Selective loader + Host/GPU encode_embeddings entrypoint --------

pub struct Eg2Exl3Linear {
pub mut:
	trellis   []u8
	suh       []u8
	svh       []u8
	k_dim     int
	n_dim     int
	bpw       int
	cb        int
	d_trellis voidptr = unsafe { nil }
	d_suh     voidptr = unsafe { nil }
	d_svh     voidptr = unsafe { nil }
}

fn (x &Eg2Exl3Linear) has_host() bool {
	return x.trellis.len > 0 && x.k_dim > 0 && x.n_dim > 0 && x.bpw > 0
}

fn (x &Eg2Exl3Linear) has_gpu() bool {
	return x.d_trellis != unsafe { nil } && x.k_dim > 0 && x.n_dim > 0 && x.bpw > 0
}

fn (x &Eg2Exl3Linear) slab_bytes() u64 {
	if !x.has_host() {
		return 0
	}
	return eg2_align256(u64(x.trellis.len)) + eg2_align256(u64(x.suh.len)) + eg2_align256(u64(x.svh.len))
}

fn eg2_release_u8_buf(mut buf []u8) {
	if buf.len > 0 || buf.cap > 0 {
		unsafe { buf.free() }
		buf = []u8{}
	}
}

fn (mut x Eg2Exl3Linear) release_host() {
	eg2_release_u8_buf(mut x.trellis)
	eg2_release_u8_buf(mut x.suh)
	eg2_release_u8_buf(mut x.svh)
}

fn (mut x Eg2Exl3Linear) clear_gpu() {
	x.d_trellis = unsafe { nil }
	x.d_suh = unsafe { nil }
	x.d_svh = unsafe { nil }
}

pub struct Eg2LayerWeights {
pub mut:
	input_layernorm              []f32
	post_attention_layernorm     []f32
	pre_feedforward_layernorm    []f32
	post_feedforward_layernorm   []f32
	q_norm                       []f32
	k_norm                       []f32
	q_proj                       []f32
	k_proj                       []f32
	v_proj                       []f32
	o_proj                       []f32
	gate_proj                    []f32
	up_proj                      []f32
	down_proj                    []f32
	ple_input_gate               []f32 // [512, 512] ple_block.per_layer_input_gate.weight
	ple_projection               []f32 // [512, 512] ple_block.per_layer_projection.weight
	ple_post_norm                []f32 // [512]      ple_block.post_per_layer_input_norm.weight
	layer_scalar                 f32     = 1.0
	exl3_q_proj                  Eg2Exl3Linear
	exl3_k_proj                  Eg2Exl3Linear
	exl3_v_proj                  Eg2Exl3Linear
	exl3_o_proj                  Eg2Exl3Linear
	exl3_gate_proj               Eg2Exl3Linear
	exl3_up_proj                 Eg2Exl3Linear
	exl3_down_proj               Eg2Exl3Linear
	exl3_ple_input_gate          Eg2Exl3Linear
	exl3_ple_projection          Eg2Exl3Linear
	exl3_ple_model_proj          Eg2Exl3Linear
	d_input_layernorm            voidptr = unsafe { nil }
	d_post_attention_layernorm   voidptr = unsafe { nil }
	d_pre_feedforward_layernorm  voidptr = unsafe { nil }
	d_post_feedforward_layernorm voidptr = unsafe { nil }
	d_q_norm                     voidptr = unsafe { nil }
	d_k_norm                     voidptr = unsafe { nil }
	d_q_proj                     voidptr = unsafe { nil }
	d_k_proj                     voidptr = unsafe { nil }
	d_v_proj                     voidptr = unsafe { nil }
	d_o_proj                     voidptr = unsafe { nil }
	d_gate_proj                  voidptr = unsafe { nil }
	d_up_proj                    voidptr = unsafe { nil }
	d_down_proj                  voidptr = unsafe { nil }
	d_ple_input_gate             voidptr = unsafe { nil }
	d_ple_projection             voidptr = unsafe { nil }
	d_ple_post_norm              voidptr = unsafe { nil }
}

struct Eg2GpuRuntime {
mut:
	streams          cuda.StreamPair
	streams_init     bool
	d_scratch        voidptr = unsafe { nil }
	scratch_cap      u64
	h_stage          voidptr = unsafe { nil }
	d_stage_mapped   voidptr = unsafe { nil }
	d_stage_fallback voidptr = unsafe { nil }
	stage_cap        u64
	using_mapped     bool
	sync_failures    int
}

pub struct EmbeddingGemma2Engine {
pub mut:
	model_dir              string
	pooling_mode           string = 'mean'
	tok                    tokenizer.UnigramTokenizer
	embed_tokens           []f32 // [vocab, hidden_size] (optional f32 table for tests)
	embed_tokens_bf16      []u16 // [vocab, hidden_size] compact BF16 table (268 MiB vs 536 MiB)
	final_norm             []f32 // [hidden_size]
	embedding_projection   []f32 // [768, 512]
	ple_model_projection   []f32 // [24 * 512, 512] ple.per_layer_model_projection.weight
	ple_projection_norm    []f32 // [512]           ple.per_layer_projection_norm.weight
	layers                 []Eg2LayerWeights
	loaded_tensor_count    int
	gpu_ready              bool
	gpu_unified_mem        bool
	cpu_weights_released   bool
	d_weight_slab          voidptr = unsafe { nil }
	h_weight_slab_mapped   voidptr = unsafe { nil }
	d_weight_slab_bytes    u64
	d_final_norm           voidptr = unsafe { nil }
	d_embedding_projection voidptr = unsafe { nil }
	d_ple_model_projection voidptr = unsafe { nil }
	d_ple_projection_norm  voidptr = unsafe { nil }
	gpu_rt_mu              sync.Mutex
	gpu_rt                 &Eg2GpuRuntime = unsafe { nil }
}

fn eg2_align256(n u64) u64 {
	return (n + 255) & ~u64(255)
}

fn eg2_slab_within_budget(used u64, alloc u64) bool {
	return used <= alloc
}

fn eg2_ptr_offset(base voidptr, offset u64) voidptr {
	if base == unsafe { nil } {
		return unsafe { nil }
	}
	return unsafe { voidptr(u64(base) + offset) }
}

fn eg2_gpu_is_unified_memory() bool {
	return cuda.eg2_is_unified_memory()
}

fn eg2_gpu_gemm_f32(x voidptr, w voidptr, y voidptr, rows int, in_dim int, out_dim int, st cuda.Stream) int {
	return cuda.eg2_gemm_f32(x, w, y, rows, in_dim, out_dim, st)
}

fn eg2_gpu_rmsnorm_f32(x voidptr, w voidptr, out voidptr, rows int, dim int, eps f32, st cuda.Stream) int {
	return cuda.eg2_rmsnorm_f32(x, w, out, rows, dim, eps, st)
}

fn eg2_gpu_rmsnorm_res_scale_f32(x voidptr, w voidptr, residual voidptr, rows int, dim int, eps f32, layer_scale f32, st cuda.Stream) int {
	return cuda.eg2_rmsnorm_res_scale_f32(x, w, residual, rows, dim, eps, layer_scale, st)
}

fn eg2_gpu_rope_f32(vec voidptr, seq_len int, n_heads int, head_dim int, theta f32, st cuda.Stream) int {
	return cuda.eg2_rope_f32(vec, seq_len, n_heads, head_dim, theta, st)
}

fn eg2_gpu_geglu_tanh_f32(gate voidptr, up voidptr, out voidptr, n int, st cuda.Stream) int {
	return cuda.eg2_geglu_tanh_f32(gate, up, out, n, st)
}

fn eg2_gpu_attn_bidir_f32(q voidptr, k voidptr, v voidptr, mask voidptr, out voidptr, seq_len int, n_heads int, n_kv_heads int, head_dim int, window_size int, scale f32, st cuda.Stream) int {
	return cuda.eg2_attn_bidir_f32(q, k, v, mask, out, seq_len, n_heads, n_kv_heads, head_dim, window_size, scale, st)
}

fn eg2_gpu_mean_pool_l2_f32(hidden voidptr, mask voidptr, proj_w voidptr, out voidptr, seq_len int, hidden_dim int, out_dim int, st cuda.Stream) int {
	return cuda.eg2_mean_pool_l2_f32(hidden, mask, proj_w, out, seq_len, hidden_dim, out_dim, st)
}

fn eg2_gpu_linear_f32(x voidptr, d_dense_w voidptr, exl3 &Eg2Exl3Linear, d_dequant voidptr, y voidptr, rows int, in_dim int, out_dim int, st cuda.Stream) int {
	if exl3.has_gpu() {
		rc := cuda.eg2_dequant_exl3_had_f32(exl3.d_trellis, exl3.d_suh, exl3.d_svh, d_dequant, exl3.k_dim, exl3.n_dim, exl3.bpw, exl3.cb, st)
		if rc != 0 {
			return rc
		}
		return eg2_gpu_gemm_f32(x, d_dequant, y, rows, in_dim, out_dim, st)
	}
	return eg2_gpu_gemm_f32(x, d_dense_w, y, rows, in_dim, out_dim, st)
}

fn eg2_copy_bytes_to_slab(sp &cuda.StreamPair, d_slab voidptr, h_slab_mapped voidptr, offset u64, src []u8) !voidptr {
	if src.len == 0 {
		return unsafe { nil }
	}
	bytes := u64(src.len)
	d_ptr := eg2_ptr_offset(d_slab, offset)
	if h_slab_mapped != unsafe { nil } {
		h_dst := eg2_ptr_offset(h_slab_mapped, offset)
		unsafe {
			vmemcpy(h_dst, src.data, int(bytes))
		}
		return d_ptr
	}
	rc := sp.dma_h2d_sync(d_ptr, src.data, bytes)
	if rc != 0 {
		return error('EG2 EXL3 weight H2D upload failed: rc=${rc}')
	}
	return d_ptr
}

fn eg2_copy_exl3_to_slab(sp &cuda.StreamPair, d_slab voidptr, h_slab_mapped voidptr, mut off &u64, mut exl3 Eg2Exl3Linear) ! {
	if !exl3.has_host() {
		return
	}
	exl3.d_trellis = eg2_copy_bytes_to_slab(sp, d_slab, h_slab_mapped, *off, exl3.trellis)!
	unsafe {
		*off += eg2_align256(u64(exl3.trellis.len))
	}
	if exl3.suh.len > 0 {
		exl3.d_suh = eg2_copy_bytes_to_slab(sp, d_slab, h_slab_mapped, *off, exl3.suh)!
		unsafe {
			*off += eg2_align256(u64(exl3.suh.len))
		}
	}
	if exl3.svh.len > 0 {
		exl3.d_svh = eg2_copy_bytes_to_slab(sp, d_slab, h_slab_mapped, *off, exl3.svh)!
		unsafe {
			*off += eg2_align256(u64(exl3.svh.len))
		}
	}
}

fn eg2_copy_f32_to_slab(sp &cuda.StreamPair, d_slab voidptr, h_slab_mapped voidptr, offset u64, src []f32) !voidptr {
	if src.len == 0 {
		return unsafe { nil }
	}
	bytes := u64(src.len) * 4
	d_ptr := eg2_ptr_offset(d_slab, offset)
	if h_slab_mapped != unsafe { nil } {
		h_dst := eg2_ptr_offset(h_slab_mapped, offset)
		unsafe {
			vmemcpy(h_dst, src.data, int(bytes))
		}
		return d_ptr
	}
	rc := sp.dma_h2d_sync(d_ptr, src.data, bytes)
	if rc != 0 {
		return error('EG2 weight H2D upload failed: rc=${rc}')
	}
	return d_ptr
}

// EG2 does not capture CUDA graphs; synchronize owned streams before freeing device buffers.
fn (mut rt Eg2GpuRuntime) invalidate_captured_before_free() {
	if !rt.streams_init || !cuda.is_cuda_enabled() {
		return
	}
	$if cuda ? {
		if rt.streams.compute != unsafe { nil } {
			rc := cuda.stream_synchronize(rt.streams.compute)
			if rc != 0 {
				rt.sync_failures++
				eprintln('[eg2] WARN: stream_synchronize(compute) before free failed: rc=${rc}')
			}
		}
		if rt.streams.aux != unsafe { nil } {
			rc := cuda.stream_synchronize(rt.streams.aux)
			if rc != 0 {
				rt.sync_failures++
				eprintln('[eg2] WARN: stream_synchronize(aux) before free failed: rc=${rc}')
			}
		}
		if rt.streams.dma != unsafe { nil } {
			rc := cuda.stream_synchronize(rt.streams.dma)
			if rc != 0 {
				rt.sync_failures++
				eprintln('[eg2] WARN: stream_synchronize(dma) before free failed: rc=${rc}')
			}
		}
	}
}

// Release pre-uploaded GPU weight slab and cached GPU runtime buffers (if allocated).
pub fn (e &EmbeddingGemma2Engine) decode_token_ids(ids []u32) string {
	return e.tok.decode(ids)
}

pub fn (e &EmbeddingGemma2Engine) get_pooling_mode() string {
	return e.pooling_mode
}

pub fn (mut e EmbeddingGemma2Engine) set_pooling_mode(mode string) {
	e.pooling_mode = if mode == 'last' { 'last' } else { 'mean' }
}

pub fn (mut e EmbeddingGemma2Engine) free_gpu() {
	e.gpu_rt_mu.@lock()
	defer {
		e.gpu_rt_mu.unlock()
	}
	e.gpu_ready = false
	if e.gpu_rt != unsafe { nil } {
		mut rt := unsafe { e.gpu_rt }
		rt.invalidate_captured_before_free()
		if rt.d_scratch != unsafe { nil } {
			cuda.free_device(rt.d_scratch)
			rt.d_scratch = unsafe { nil }
			rt.scratch_cap = 0
		}
		if rt.using_mapped && rt.h_stage != unsafe { nil } {
			cuda.host_free_mapped(rt.h_stage)
			rt.h_stage = unsafe { nil }
			rt.d_stage_mapped = unsafe { nil }
		} else if rt.d_stage_fallback != unsafe { nil } {
			cuda.free_device(rt.d_stage_fallback)
			rt.d_stage_fallback = unsafe { nil }
		}
		rt.stage_cap = 0
		rt.using_mapped = false
		if rt.streams_init {
			rt.streams.destroy()
			rt.streams_init = false
		}
		e.gpu_rt = unsafe { nil }
	}
	if e.h_weight_slab_mapped != unsafe { nil } {
		cuda.host_free_mapped(e.h_weight_slab_mapped)
		e.h_weight_slab_mapped = unsafe { nil }
		e.d_weight_slab = unsafe { nil }
	} else if e.d_weight_slab != unsafe { nil } {
		cuda.free_device(e.d_weight_slab)
		e.d_weight_slab = unsafe { nil }
	}
	e.d_weight_slab_bytes = 0
	e.d_final_norm = unsafe { nil }
	e.d_embedding_projection = unsafe { nil }
	e.d_ple_model_projection = unsafe { nil }
	e.d_ple_projection_norm = unsafe { nil }
	for l := 0; l < e.layers.len; l++ {
		mut lw := &e.layers[l]
		lw.d_input_layernorm = unsafe { nil }
		lw.d_post_attention_layernorm = unsafe { nil }
		lw.d_pre_feedforward_layernorm = unsafe { nil }
		lw.d_post_feedforward_layernorm = unsafe { nil }
		lw.d_q_norm = unsafe { nil }
		lw.d_k_norm = unsafe { nil }
		lw.d_q_proj = unsafe { nil }
		lw.d_k_proj = unsafe { nil }
		lw.d_v_proj = unsafe { nil }
		lw.d_o_proj = unsafe { nil }
		lw.d_gate_proj = unsafe { nil }
		lw.d_up_proj = unsafe { nil }
		lw.d_down_proj = unsafe { nil }
		lw.d_ple_input_gate = unsafe { nil }
		lw.d_ple_projection = unsafe { nil }
		lw.d_ple_post_norm = unsafe { nil }
		lw.exl3_q_proj.clear_gpu()
		lw.exl3_k_proj.clear_gpu()
		lw.exl3_v_proj.clear_gpu()
		lw.exl3_o_proj.clear_gpu()
		lw.exl3_gate_proj.clear_gpu()
		lw.exl3_up_proj.clear_gpu()
		lw.exl3_down_proj.clear_gpu()
		lw.exl3_ple_input_gate.clear_gpu()
		lw.exl3_ple_projection.clear_gpu()
		lw.exl3_ple_model_proj.clear_gpu()
	}
	e.gpu_ready = false
}

fn eg2_release_f32_buf(mut buf []f32) {
	if buf.len > 0 || buf.cap > 0 {
		unsafe { buf.free() }
		buf = []f32{}
	}
}

// Release duplicate CPU FP32 weight arrays after successful GPU slab upload
// (halves unified-memory footprint on 8 GiB Jetson Orin while keeping embed_tokens on host).
fn eg2_release_cpu_layer_weights(mut eng EmbeddingGemma2Engine) {
	eg2_release_f32_buf(mut eng.final_norm)
	eg2_release_f32_buf(mut eng.embedding_projection)
	eg2_release_f32_buf(mut eng.ple_model_projection)
	eg2_release_f32_buf(mut eng.ple_projection_norm)
	for l := 0; l < eng.layers.len; l++ {
		mut lw := &eng.layers[l]
		eg2_release_f32_buf(mut lw.input_layernorm)
		eg2_release_f32_buf(mut lw.post_attention_layernorm)
		eg2_release_f32_buf(mut lw.pre_feedforward_layernorm)
		eg2_release_f32_buf(mut lw.post_feedforward_layernorm)
		eg2_release_f32_buf(mut lw.q_norm)
		eg2_release_f32_buf(mut lw.k_norm)
		eg2_release_f32_buf(mut lw.q_proj)
		eg2_release_f32_buf(mut lw.k_proj)
		eg2_release_f32_buf(mut lw.v_proj)
		eg2_release_f32_buf(mut lw.o_proj)
		eg2_release_f32_buf(mut lw.gate_proj)
		eg2_release_f32_buf(mut lw.up_proj)
		eg2_release_f32_buf(mut lw.down_proj)
		eg2_release_f32_buf(mut lw.ple_input_gate)
		eg2_release_f32_buf(mut lw.ple_projection)
		eg2_release_f32_buf(mut lw.ple_post_norm)
		lw.exl3_q_proj.release_host()
		lw.exl3_k_proj.release_host()
		lw.exl3_v_proj.release_host()
		lw.exl3_o_proj.release_host()
		lw.exl3_gate_proj.release_host()
		lw.exl3_up_proj.release_host()
		lw.exl3_down_proj.release_host()
		lw.exl3_ple_input_gate.release_host()
		lw.exl3_ple_projection.release_host()
		lw.exl3_ple_model_proj.release_host()
	}
	eng.cpu_weights_released = true
}

fn eg2_fail_gpu_upload(mut eng EmbeddingGemma2Engine, what string, err_msg string) {
	eprintln('[embedding_gemma2] WARN: GPU slab copy failed for ${what}: ${err_msg}; falling back to CPU weights')
	eng.free_gpu()
}

// Pack all 24 layers + PLE blocks + final norm + embedding projection into one 256-byte-aligned
// GPU FP32 weight slab. On failure, leaves gpu_ready=false so CPU fallback runs cleanly.
pub fn eg2_upload_weights_gpu(mut eng EmbeddingGemma2Engine) {
	if !cuda.is_cuda_enabled() || cuda.device_count() <= 0 {
		eprintln('[embedding_gemma2] WARN: GPU upload skipped (cuda_enabled=${cuda.is_cuda_enabled()} device_count=${cuda.device_count()}); falling back to CPU weights')
		return
	}
	has_proj := eng.embedding_projection.len >= eg2_embedding_dim * eg2_hidden_size
	ple_total_elems := eng.layers.len * eg2_hidden_size * eg2_hidden_size
	has_ple_global := eng.ple_model_projection.len >= ple_total_elems && ple_total_elems > 0
	mut has_ple_exl3 := false
	for l := 0; l < eng.layers.len; l++ {
		if eng.layers[l].exl3_ple_model_proj.has_host() {
			has_ple_exl3 = true
			break
		}
	}

	mut total := u64(0)
	total += eg2_align256(u64(eng.final_norm.len) * 4)
	if has_proj {
		total += eg2_align256(u64(eng.embedding_projection.len) * 4)
	}
	if has_ple_global {
		total += eg2_align256(u64(eng.ple_model_projection.len) * 4)
	}
	if (has_ple_global || has_ple_exl3) && eng.ple_projection_norm.len > 0 {
		total += eg2_align256(u64(eng.ple_projection_norm.len) * 4)
	}
	for l := 0; l < eng.layers.len; l++ {
		lw := eng.layers[l]
		total += eg2_align256(u64(lw.input_layernorm.len) * 4)
		total += eg2_align256(u64(lw.post_attention_layernorm.len) * 4)
		total += eg2_align256(u64(lw.pre_feedforward_layernorm.len) * 4)
		total += eg2_align256(u64(lw.post_feedforward_layernorm.len) * 4)
		total += eg2_align256(u64(lw.q_norm.len) * 4)
		total += eg2_align256(u64(lw.k_norm.len) * 4)
		total += eg2_align256(u64(lw.q_proj.len) * 4) + lw.exl3_q_proj.slab_bytes()
		total += eg2_align256(u64(lw.k_proj.len) * 4) + lw.exl3_k_proj.slab_bytes()
		total += eg2_align256(u64(lw.v_proj.len) * 4) + lw.exl3_v_proj.slab_bytes()
		total += eg2_align256(u64(lw.o_proj.len) * 4) + lw.exl3_o_proj.slab_bytes()
		total += eg2_align256(u64(lw.gate_proj.len) * 4) + lw.exl3_gate_proj.slab_bytes()
		total += eg2_align256(u64(lw.up_proj.len) * 4) + lw.exl3_up_proj.slab_bytes()
		total += eg2_align256(u64(lw.down_proj.len) * 4) + lw.exl3_down_proj.slab_bytes()
		total += eg2_align256(u64(lw.ple_input_gate.len) * 4) + lw.exl3_ple_input_gate.slab_bytes()
		total += eg2_align256(u64(lw.ple_projection.len) * 4) + lw.exl3_ple_projection.slab_bytes()
		total += lw.exl3_ple_model_proj.slab_bytes()
		total += eg2_align256(u64(lw.ple_post_norm.len) * 4)
	}
	if total == 0 {
		eprintln('[embedding_gemma2] WARN: GPU upload skipped (total_bytes=0); falling back to CPU weights')
		return
	}

	eng.gpu_unified_mem = eg2_gpu_is_unified_memory()
	mut d_slab := voidptr(unsafe { nil })
	mut h_mapped := voidptr(unsafe { nil })

	// Prefer L2-cached device allocation on sm_87/sm_89/sm_120; fall back to zero-copy
	// mapped memory if device allocation fails (e.g. tight VRAM on unified memory).
	d_slab = cuda.malloc_device(total) or {
		malloc_err := err.msg()
		mut h_ptr := voidptr(unsafe { nil })
		mut dev_ptr := voidptr(unsafe { nil })
		map_rc := cuda.host_alloc_mapped(&h_ptr, &dev_ptr, total)
		if map_rc == 0 && dev_ptr != unsafe { nil } {
			eprintln('[embedding_gemma2] WARN: malloc_device(${total}) failed (${malloc_err}); using host_alloc_mapped fallback')
			h_mapped = h_ptr
			dev_ptr
		} else {
			eprintln('[embedding_gemma2] WARN: GPU slab alloc failed (bytes=${total} malloc_err=${malloc_err} host_alloc_mapped_rc=${map_rc}); falling back to CPU weights')
			return
		}
	}

	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}

	eng.d_weight_slab = d_slab
	eng.h_weight_slab_mapped = h_mapped
	eng.d_weight_slab_bytes = total

	mut off := u64(0)
	eng.d_final_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, eng.final_norm) or {
		eg2_fail_gpu_upload(mut eng, 'final_norm', err.msg())
		return
	}
	off += eg2_align256(u64(eng.final_norm.len) * 4)

	if has_proj {
		eng.d_embedding_projection = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, eng.embedding_projection) or {
			eg2_fail_gpu_upload(mut eng, 'embedding_projection', err.msg())
			return
		}
		off += eg2_align256(u64(eng.embedding_projection.len) * 4)
	}

	if has_ple_global {
		eng.d_ple_model_projection = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, eng.ple_model_projection) or {
			eg2_fail_gpu_upload(mut eng, 'ple_model_projection', err.msg())
			return
		}
		off += eg2_align256(u64(eng.ple_model_projection.len) * 4)
	}
	if (has_ple_global || has_ple_exl3) && eng.ple_projection_norm.len > 0 {
		eng.d_ple_projection_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, eng.ple_projection_norm) or {
			eg2_fail_gpu_upload(mut eng, 'ple_projection_norm', err.msg())
			return
		}
		off += eg2_align256(u64(eng.ple_projection_norm.len) * 4)
	}

	for l := 0; l < eng.layers.len; l++ {
		mut lw := &eng.layers[l]
		lw.d_input_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.input_layernorm) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.input_layernorm', err.msg())
			return
		}
		off += eg2_align256(u64(lw.input_layernorm.len) * 4)

		lw.d_post_attention_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.post_attention_layernorm) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.post_attention_layernorm', err.msg())
			return
		}
		off += eg2_align256(u64(lw.post_attention_layernorm.len) * 4)

		lw.d_pre_feedforward_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.pre_feedforward_layernorm) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.pre_feedforward_layernorm', err.msg())
			return
		}
		off += eg2_align256(u64(lw.pre_feedforward_layernorm.len) * 4)

		lw.d_post_feedforward_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.post_feedforward_layernorm) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.post_feedforward_layernorm', err.msg())
			return
		}
		off += eg2_align256(u64(lw.post_feedforward_layernorm.len) * 4)

		lw.d_q_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.q_norm) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.q_norm', err.msg())
			return
		}
		off += eg2_align256(u64(lw.q_norm.len) * 4)

		lw.d_k_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.k_norm) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.k_norm', err.msg())
			return
		}
		off += eg2_align256(u64(lw.k_norm.len) * 4)

		lw.d_q_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.q_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.q_proj', err.msg())
			return
		}
		off += eg2_align256(u64(lw.q_proj.len) * 4)

		lw.d_k_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.k_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.k_proj', err.msg())
			return
		}
		off += eg2_align256(u64(lw.k_proj.len) * 4)

		lw.d_v_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.v_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.v_proj', err.msg())
			return
		}
		off += eg2_align256(u64(lw.v_proj.len) * 4)

		lw.d_o_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.o_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.o_proj', err.msg())
			return
		}
		off += eg2_align256(u64(lw.o_proj.len) * 4)

		lw.d_gate_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.gate_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.gate_proj', err.msg())
			return
		}
		off += eg2_align256(u64(lw.gate_proj.len) * 4)

		lw.d_up_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.up_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.up_proj', err.msg())
			return
		}
		off += eg2_align256(u64(lw.up_proj.len) * 4)

		lw.d_down_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.down_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.down_proj', err.msg())
			return
		}
		off += eg2_align256(u64(lw.down_proj.len) * 4)

		lw.d_ple_input_gate = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.ple_input_gate) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.ple_input_gate', err.msg())
			return
		}
		off += eg2_align256(u64(lw.ple_input_gate.len) * 4)

		lw.d_ple_projection = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.ple_projection) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.ple_projection', err.msg())
			return
		}
		off += eg2_align256(u64(lw.ple_projection.len) * 4)

		lw.d_ple_post_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.ple_post_norm) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.ple_post_norm', err.msg())
			return
		}
		off += eg2_align256(u64(lw.ple_post_norm.len) * 4)

		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_q_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_q_proj', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_k_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_k_proj', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_v_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_v_proj', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_o_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_o_proj', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_gate_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_gate_proj', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_up_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_up_proj', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_down_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_down_proj', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_ple_input_gate) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_ple_input_gate', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_ple_projection) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_ple_projection', err.msg())
			return
		}
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_ple_model_proj) or {
			eg2_fail_gpu_upload(mut eng, 'layers.${l}.exl3_ple_model_proj', err.msg())
			return
		}
	}
	if !eg2_slab_within_budget(off, eng.d_weight_slab_bytes) {
		eg2_fail_gpu_upload(mut eng, 'weight_slab_bounds', 'used=${off} alloc=${eng.d_weight_slab_bytes}')
		return
	}
	if eng.gpu_rt == unsafe { nil } {
		eng.gpu_rt = &Eg2GpuRuntime{
			streams:      cuda.new_stream_pair()
			streams_init: true
		}
	}
	eng.gpu_ready = true
	eg2_release_cpu_layer_weights(mut eng)
	eprintln('[embedding_gemma2] GPU slab uploaded bytes=${eng.d_weight_slab_bytes} used=${off} mapped=${h_mapped != unsafe { nil }} unified=${eng.gpu_unified_mem} gpu_ready=true')
}

pub fn eg2_bf16_to_f32(b u16) f32 {
	bits := u32(b) << 16
	return math.f32_from_bits(bits)
}

pub fn eg2_bf16_bytes_to_f32(raw []u8) []f32 {
	n := raw.len / 2
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		lo := u16(raw[i * 2])
		hi := u16(raw[i * 2 + 1])
		out[i] = eg2_bf16_to_f32(lo | (hi << 8))
	}
	return out
}

fn eg2_decode_tensor_bytes_f32(raw []u8, dtype string) ![]f32 {
	match dtype {
		'F32' {
			n := raw.len / 4
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				bits := u32(raw[i * 4]) | (u32(raw[i * 4 + 1]) << 8) | (u32(raw[i * 4 + 2]) << 16) | (u32(raw[i * 4 + 3]) << 24)
				out[i] = math.f32_from_bits(bits)
			}
			return out
		}
		'F16' {
			n := raw.len / 2
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				lo := u16(raw[i * 2])
				hi := u16(raw[i * 2 + 1])
				out[i] = adapters.f16_u16_to_f32(lo | (hi << 8))
			}
			return out
		}
		'BF16' {
			return eg2_bf16_bytes_to_f32(raw)
		}
		else {
			return error('unsupported embedding_gemma2 tensor dtype: ${dtype}')
		}
	}
}

fn eg2_load_tensor_f32(manifest &loader_manifest.ModelManifest, suffix string) ![]f32 {
	key := eg2_text_namespace + suffix
	loc := manifest.find_tensor(key) or { return error('tensor not found: ${key}') }
	mut raw := loader_manifest.read_tensor_loc_bytes(loc)!
	out := eg2_decode_tensor_bytes_f32(raw, loc.meta.dtype) or {
		eg2_release_u8_buf(mut raw)
		return err
	}
	eg2_release_u8_buf(mut raw)
	return out
}

fn eg2_load_norm_f32(manifest &loader_manifest.ModelManifest, suffix string) ![]f32 {
	mut w := eg2_load_tensor_f32(manifest, suffix)!
	// EmbeddingGemma-2 (Gemma 4) stores direct RMSNorm weights (mean ~ 1.0, e.g. k_norm ~ 0.06..0.12).
	// es_eg2_rmsnorm_f32 / eg2_rmsnorm_row apply (1.0 + w), so shift by -1.0 at load time.
	for i := 0; i < w.len; i++ {
		w[i] -= f32(1.0)
	}
	return w
}

fn eg2_load_embed_bf16(manifest &loader_manifest.ModelManifest) ![]u16 {
	loc := manifest.find_tensor(eg2_text_namespace + 'embed_tokens.weight') or {
		manifest.find_tensor(eg2_text_namespace + 'model.embed_tokens.weight') or {
			return error('tensor not found: language_model.embed_tokens.weight')
		}
	}
	mut raw := loader_manifest.read_tensor_loc_bytes(loc)!
	if loc.meta.dtype == 'BF16' {
		n := raw.len / 2
		mut out := []u16{len: n}
		for i := 0; i < n; i++ {
			out[i] = u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
		}
		eg2_release_u8_buf(mut raw)
		return out
	}
	// Fallback: convert F32/F16 directly from raw to BF16 u16 without re-reading the shard.
	mut f32_vals := eg2_decode_tensor_bytes_f32(raw, loc.meta.dtype) or {
		eg2_release_u8_buf(mut raw)
		return err
	}
	eg2_release_u8_buf(mut raw)
	mut out := []u16{len: f32_vals.len}
	for i, v in f32_vals {
		out[i] = u16(math.f32_bits(v) >> 16)
	}
	eg2_release_f32_buf(mut f32_vals)
	return out
}

fn eg2_try_load_exl3_linear(manifest &loader_manifest.ModelManifest, base_suffix string, k_dim int, n_dim int) ?Eg2Exl3Linear {
	t_loc := if loc := manifest.find_tensor(eg2_text_namespace + base_suffix + '.trellis') {
		loc
	} else {
		return none
	}
	mut trellis := loader_manifest.read_tensor_loc_bytes(t_loc) or {
		eprintln('[embedding_gemma2] WARN: read EXL3 trellis failed for ${base_suffix}: ${err}')
		return none
	}
	mut suh := []u8{}
	if su_loc := manifest.find_tensor(eg2_text_namespace + base_suffix + '.suh') {
		suh = loader_manifest.read_tensor_loc_bytes(su_loc) or {
			eprintln('[embedding_gemma2] WARN: read EXL3 suh failed for ${base_suffix}: ${err}')
			eg2_release_u8_buf(mut trellis)
			return none
		}
	}
	mut svh := []u8{}
	if sv_loc := manifest.find_tensor(eg2_text_namespace + base_suffix + '.svh') {
		svh = loader_manifest.read_tensor_loc_bytes(sv_loc) or {
			eprintln('[embedding_gemma2] WARN: read EXL3 svh failed for ${base_suffix}: ${err}')
			eg2_release_u8_buf(mut trellis)
			eg2_release_u8_buf(mut suh)
			return none
		}
	}
	tiles := (k_dim / 16) * (n_dim / 16)
	if tiles <= 0 || trellis.len % (tiles * 32) != 0 {
		eg2_release_u8_buf(mut trellis)
		eg2_release_u8_buf(mut suh)
		eg2_release_u8_buf(mut svh)
		return none
	}
	bpw := trellis.len / (tiles * 32)
	if bpw !in [2, 3, 4, 5, 6, 8] {
		eg2_release_u8_buf(mut trellis)
		eg2_release_u8_buf(mut suh)
		eg2_release_u8_buf(mut svh)
		return none
	}
	mut cb := 0
	if _ := manifest.find_tensor(eg2_text_namespace + base_suffix + '.mul1') {
		cb = 2
	} else if _ := manifest.find_tensor(eg2_text_namespace + base_suffix + '.mcg') {
		cb = 1
	}
	return Eg2Exl3Linear{
		trellis: trellis
		suh:     suh
		svh:     svh
		k_dim:   k_dim
		n_dim:   n_dim
		bpw:     bpw
		cb:      cb
	}
}

// Selective `language_model.*` loader for EmbeddingGemma-2 (supports EXL3 and dense BF16/F16/F32).
// Skips vision/audio towers.
pub fn load_embedding_gemma2(model_dir string) !EmbeddingGemma2Engine {
	manifest := runtime.load_model_manifest(model_dir)!
	adapted_cfg := eg2_adapt_config(&manifest.cfg)
	layer_types := eg2_layer_types()
	if adapted_cfg.num_hidden_layers != layer_types.len {
		return error('embedding_gemma2 config layer count mismatch: ${adapted_cfg.num_hidden_layers} != ${layer_types.len}')
	}
	tok_path := os.join_path(model_dir, 'tokenizer.json')
	tok := tokenizer.load_unigram_tokenizer(tok_path)!

	text_locs := manifest.find_tensors_prefix(eg2_text_namespace)
	ple_model_proj := eg2_load_tensor_f32(&manifest, 'ple.per_layer_model_projection.weight') or {
		eg2_load_tensor_f32(&manifest, 'ple.per_layer_emb.global_projector.weight') or { []f32{} }
	}
	ple_proj_norm := eg2_load_norm_f32(&manifest, 'ple.per_layer_projection_norm.weight') or {
		eg2_load_norm_f32(&manifest, 'ple.per_layer_emb.projection_norm.weight') or { []f32{} }
	}
	mut eng := EmbeddingGemma2Engine{
		model_dir:            model_dir
		tok:                  tok
		embed_tokens_bf16:    eg2_load_embed_bf16(&manifest)!
		final_norm:           eg2_load_norm_f32(&manifest, 'norm.weight')!
		embedding_projection: eg2_load_tensor_f32(&manifest, 'embedding_projection.weight')!
		ple_model_projection: ple_model_proj
		ple_projection_norm:  ple_proj_norm
		layers:               []Eg2LayerWeights{cap: eg2_layers}
		loaded_tensor_count:  text_locs.len
	}

	empty_f32 := []f32{}
	default_scalar := [f32(1.0)]
	for l := 0; l < eg2_layers; l++ {
		pfx := 'layers.' + l.str() + '.'
		hdim := eg2_head_dim(l)
		n_kv := eg2_num_kv_heads(l)
		q_dim := 4 * hdim
		kv_dim := n_kv * hdim
		scalar_vec := eg2_load_tensor_f32(&manifest, pfx + 'layer_scalar') or { default_scalar }

		exl3_q := eg2_try_load_exl3_linear(&manifest, pfx + 'self_attn.q_proj', eg2_hidden_size, q_dim)
		exl3_k := eg2_try_load_exl3_linear(&manifest, pfx + 'self_attn.k_proj', eg2_hidden_size, kv_dim)
		exl3_v := eg2_try_load_exl3_linear(&manifest, pfx + 'self_attn.v_proj', eg2_hidden_size, kv_dim)
		exl3_o := eg2_try_load_exl3_linear(&manifest, pfx + 'self_attn.o_proj', q_dim, eg2_hidden_size)
		exl3_gate := eg2_try_load_exl3_linear(&manifest, pfx + 'mlp.gate_proj', eg2_hidden_size, eg2_intermediate)
		exl3_up := eg2_try_load_exl3_linear(&manifest, pfx + 'mlp.up_proj', eg2_hidden_size, eg2_intermediate)
		exl3_down := eg2_try_load_exl3_linear(&manifest, pfx + 'mlp.down_proj', eg2_intermediate, eg2_hidden_size)
		exl3_pg := eg2_try_load_exl3_linear(&manifest, pfx + 'ple_block.per_layer_input_gate', eg2_hidden_size, eg2_hidden_size)
		exl3_pp := eg2_try_load_exl3_linear(&manifest, pfx + 'ple_block.per_layer_projection', eg2_hidden_size, eg2_hidden_size)
		exl3_pm := eg2_try_load_exl3_linear(&manifest, pfx + 'ple_block.model_projection', eg2_hidden_size, eg2_hidden_size)

		q_dense := if exl3_q != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.q_proj.weight')! }
		k_dense := if exl3_k != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.k_proj.weight')! }
		v_dense := if exl3_v != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.v_proj.weight')! }
		o_dense := if exl3_o != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.o_proj.weight')! }
		gate_dense := if exl3_gate != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'mlp.gate_proj.weight')! }
		up_dense := if exl3_up != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'mlp.up_proj.weight')! }
		down_dense := if exl3_down != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'mlp.down_proj.weight')! }
		ple_gate := if exl3_pg != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'ple_block.per_layer_input_gate.weight') or { empty_f32 } }
		ple_proj := if exl3_pp != none { empty_f32 } else { eg2_load_tensor_f32(&manifest, pfx + 'ple_block.per_layer_projection.weight') or { empty_f32 } }
		ple_post := eg2_load_norm_f32(&manifest, pfx + 'ple_block.post_per_layer_input_norm.weight') or { empty_f32 }

		max_layers := eg2_layers
		if eng.layers.len < max_layers {
			eng.layers << Eg2LayerWeights{
			input_layernorm:            eg2_load_norm_f32(&manifest, pfx + 'input_layernorm.weight')!
			post_attention_layernorm:   eg2_load_norm_f32(&manifest, pfx + 'post_attention_layernorm.weight')!
			pre_feedforward_layernorm:  eg2_load_norm_f32(&manifest, pfx + 'pre_feedforward_layernorm.weight')!
			post_feedforward_layernorm: eg2_load_norm_f32(&manifest, pfx + 'post_feedforward_layernorm.weight')!
			q_norm:                     eg2_load_norm_f32(&manifest, pfx + 'self_attn.q_norm.weight')!
			k_norm:                     eg2_load_norm_f32(&manifest, pfx + 'self_attn.k_norm.weight')!
			q_proj:                     q_dense
			k_proj:                     k_dense
			v_proj:                     v_dense
			o_proj:                     o_dense
			gate_proj:                  gate_dense
			up_proj:                    up_dense
			down_proj:                  down_dense
			ple_input_gate:             ple_gate
			ple_projection:             ple_proj
			ple_post_norm:              ple_post
			layer_scalar:               if scalar_vec.len > 0 { scalar_vec[0] } else { f32(1.0) }
			exl3_q_proj:                exl3_q or { Eg2Exl3Linear{} }
			exl3_k_proj:                exl3_k or { Eg2Exl3Linear{} }
			exl3_v_proj:                exl3_v or { Eg2Exl3Linear{} }
			exl3_o_proj:                exl3_o or { Eg2Exl3Linear{} }
			exl3_gate_proj:             exl3_gate or { Eg2Exl3Linear{} }
			exl3_up_proj:               exl3_up or { Eg2Exl3Linear{} }
			exl3_down_proj:             exl3_down or { Eg2Exl3Linear{} }
			exl3_ple_input_gate:        exl3_pg or { Eg2Exl3Linear{} }
			exl3_ple_projection:        exl3_pp or { Eg2Exl3Linear{} }
			exl3_ple_model_proj:        exl3_pm or { Eg2Exl3Linear{} }
			}
		}
	}
	eg2_upload_weights_gpu(mut eng)
	return eng
}
