module model

// EmbeddingGemma-2 (`google/embeddinggemma-2`) — selective text-tower loader and
// GPU-accelerated (sm_87 Jetson Orin unified memory, sm_89, sm_120) / CPU-fallback encoder.
// Single-shard `model.safetensors`, 413 `language_model.*` BF16 tensors.

import cuda
import loader
import math
import os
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
pub const eg2_mrl_dims = [128, 256, 512, 768]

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
pub fn eg2_adapt_config(cfg &loader.ModelConfig) loader.ModelConfig {
	return loader.ModelConfig{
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
pub const eg2_prefix_query = 'task: search result | query: '
pub const eg2_prefix_passage = 'title: none | passage: '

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
	gpu_rt                 &Eg2GpuRuntime = unsafe { nil }
}

fn eg2_align256(n u64) u64 {
	return (n + 255) & ~u64(255)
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

// Release pre-uploaded GPU weight slab and cached GPU runtime buffers (if allocated).
pub fn (mut e EmbeddingGemma2Engine) free_gpu() {
	if e.gpu_rt != unsafe { nil } {
		mut rt := unsafe { e.gpu_rt }
		if rt.streams_init {
			cuda.stream_synchronize(rt.streams.compute)
		}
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

// Pack all 24 layers + PLE blocks + final norm + embedding projection into one 256-byte-aligned
// GPU FP32 weight slab. On failure, leaves gpu_ready=false so CPU fallback runs cleanly.
fn eg2_upload_weights_gpu(mut eng EmbeddingGemma2Engine) {
	if !cuda.is_cuda_enabled() || cuda.device_count() <= 0 {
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
		return
	}

	eng.gpu_unified_mem = eg2_gpu_is_unified_memory()
	mut d_slab := voidptr(unsafe { nil })
	mut h_mapped := voidptr(unsafe { nil })

	// Prefer L2-cached device allocation on sm_87/sm_89/sm_120; fall back to zero-copy
	// mapped memory if device allocation fails (e.g. tight VRAM on unified memory).
	d_slab = cuda.malloc_device(total) or {
		mut h_ptr := voidptr(unsafe { nil })
		mut dev_ptr := voidptr(unsafe { nil })
		if cuda.host_alloc_mapped(&h_ptr, &dev_ptr, total) == 0 && dev_ptr != unsafe { nil } {
			h_mapped = h_ptr
			dev_ptr
		} else {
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
		eng.free_gpu()
		return
	}
	off += eg2_align256(u64(eng.final_norm.len) * 4)

	if has_proj {
		eng.d_embedding_projection = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, eng.embedding_projection) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(eng.embedding_projection.len) * 4)
	}

	if has_ple_global {
		eng.d_ple_model_projection = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, eng.ple_model_projection) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(eng.ple_model_projection.len) * 4)
	}
	if (has_ple_global || has_ple_exl3) && eng.ple_projection_norm.len > 0 {
		eng.d_ple_projection_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, eng.ple_projection_norm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(eng.ple_projection_norm.len) * 4)
	}

	for l := 0; l < eng.layers.len; l++ {
		mut lw := &eng.layers[l]
		lw.d_input_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.input_layernorm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.input_layernorm.len) * 4)

		lw.d_post_attention_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.post_attention_layernorm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.post_attention_layernorm.len) * 4)

		lw.d_pre_feedforward_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.pre_feedforward_layernorm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.pre_feedforward_layernorm.len) * 4)

		lw.d_post_feedforward_layernorm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.post_feedforward_layernorm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.post_feedforward_layernorm.len) * 4)

		lw.d_q_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.q_norm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.q_norm.len) * 4)

		lw.d_k_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.k_norm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.k_norm.len) * 4)

		lw.d_q_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.q_proj) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.q_proj.len) * 4)

		lw.d_k_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.k_proj) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.k_proj.len) * 4)

		lw.d_v_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.v_proj) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.v_proj.len) * 4)

		lw.d_o_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.o_proj) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.o_proj.len) * 4)

		lw.d_gate_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.gate_proj) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.gate_proj.len) * 4)

		lw.d_up_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.up_proj) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.up_proj.len) * 4)

		lw.d_down_proj = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.down_proj) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.down_proj.len) * 4)

		lw.d_ple_input_gate = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.ple_input_gate) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.ple_input_gate.len) * 4)

		lw.d_ple_projection = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.ple_projection) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.ple_projection.len) * 4)

		lw.d_ple_post_norm = eg2_copy_f32_to_slab(&sp, d_slab, h_mapped, off, lw.ple_post_norm) or {
			eng.free_gpu()
			return
		}
		off += eg2_align256(u64(lw.ple_post_norm.len) * 4)

		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_q_proj) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_k_proj) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_v_proj) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_o_proj) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_gate_proj) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_up_proj) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_down_proj) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_ple_input_gate) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_ple_projection) or { eng.free_gpu(); return }
		eg2_copy_exl3_to_slab(&sp, d_slab, h_mapped, mut &off, mut lw.exl3_ple_model_proj) or { eng.free_gpu(); return }
	}
	if eng.gpu_rt == unsafe { nil } {
		eng.gpu_rt = &Eg2GpuRuntime{
			streams:      cuda.new_stream_pair()
			streams_init: true
		}
	}
	eng.gpu_ready = true
	eg2_release_cpu_layer_weights(mut eng)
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

fn eg2_load_tensor_f32(manifest &loader.ModelManifest, suffix string) ![]f32 {
	key := eg2_text_namespace + suffix
	loc := manifest.find_tensor(key) or { return error('tensor not found: ${key}') }
	raw := loader.read_tensor_loc_bytes(loc)!
	match loc.meta.dtype {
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
				out[i] = f16_u16_to_f32(lo | (hi << 8))
			}
			return out
		}
		else {
			return eg2_bf16_bytes_to_f32(raw)
		}
	}
}

fn eg2_load_norm_f32(manifest &loader.ModelManifest, suffix string) ![]f32 {
	mut w := eg2_load_tensor_f32(manifest, suffix)!
	// EmbeddingGemma-2 (Gemma 4) stores direct RMSNorm weights (mean ~ 1.0, e.g. k_norm ~ 0.06..0.12).
	// es_eg2_rmsnorm_f32 / eg2_rmsnorm_row apply (1.0 + w), so shift by -1.0 at load time.
	for i := 0; i < w.len; i++ {
		w[i] -= f32(1.0)
	}
	return w
}

fn eg2_load_embed_bf16(manifest &loader.ModelManifest) ![]u16 {
	loc := manifest.find_tensor(eg2_text_namespace + 'embed_tokens.weight') or {
		manifest.find_tensor(eg2_text_namespace + 'model.embed_tokens.weight') or {
			return error('tensor not found: language_model.embed_tokens.weight')
		}
	}
	raw := loader.read_tensor_loc_bytes(loc)!
	if loc.meta.dtype == 'BF16' {
		n := raw.len / 2
		mut out := []u16{len: n}
		for i := 0; i < n; i++ {
			out[i] = u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
		}
		return out
	}
	// Fallback: convert F32/F16 to BF16 u16
	f32_vals := eg2_load_tensor_f32(manifest, 'embed_tokens.weight') or {
		eg2_load_tensor_f32(manifest, 'model.embed_tokens.weight')!
	}
	mut out := []u16{len: f32_vals.len}
	for i, v in f32_vals {
		out[i] = u16(math.f32_bits(v) >> 16)
	}
	return out
}

fn eg2_try_load_exl3_linear(manifest &loader.ModelManifest, base_suffix string, k_dim int, n_dim int) ?Eg2Exl3Linear {
	t_loc := manifest.find_tensor(eg2_text_namespace + base_suffix + '.trellis') or { return none }
	trellis := loader.read_tensor_loc_bytes(t_loc) or { return none }
	suh := if su_loc := manifest.find_tensor(eg2_text_namespace + base_suffix + '.suh') {
		loader.read_tensor_loc_bytes(su_loc) or { []u8{} }
	} else {
		[]u8{}
	}
	svh := if sv_loc := manifest.find_tensor(eg2_text_namespace + base_suffix + '.svh') {
		loader.read_tensor_loc_bytes(sv_loc) or { []u8{} }
	} else {
		[]u8{}
	}
	tiles := (k_dim / 16) * (n_dim / 16)
	if tiles <= 0 || trellis.len % (tiles * 32) != 0 {
		return none
	}
	bpw := trellis.len / (tiles * 32)
	if bpw !in [2, 3, 4, 5, 6, 8] {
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
	manifest := loader.load_model_manifest(model_dir)!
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

	for l := 0; l < eg2_layers; l++ {
		pfx := 'layers.' + l.str() + '.'
		hdim := eg2_head_dim(l)
		n_kv := eg2_num_kv_heads(l)
		q_dim := 4 * hdim
		kv_dim := n_kv * hdim
		scalar_vec := eg2_load_tensor_f32(&manifest, pfx + 'layer_scalar') or { [f32(1.0)] }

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

		q_dense := if exl3_q != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.q_proj.weight')! }
		k_dense := if exl3_k != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.k_proj.weight')! }
		v_dense := if exl3_v != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.v_proj.weight')! }
		o_dense := if exl3_o != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'self_attn.o_proj.weight')! }
		gate_dense := if exl3_gate != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'mlp.gate_proj.weight')! }
		up_dense := if exl3_up != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'mlp.up_proj.weight')! }
		down_dense := if exl3_down != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'mlp.down_proj.weight')! }
		ple_gate := if exl3_pg != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'ple_block.per_layer_input_gate.weight') or { []f32{} } }
		ple_proj := if exl3_pp != none { []f32{} } else { eg2_load_tensor_f32(&manifest, pfx + 'ple_block.per_layer_projection.weight') or { []f32{} } }
		ple_post := eg2_load_norm_f32(&manifest, pfx + 'ple_block.post_per_layer_input_norm.weight') or { []f32{} }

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
	eg2_upload_weights_gpu(mut eng)
	return eng
}

// Validate and apply Matryoshka Representation Learning (MRL) truncation
// followed by L2 renormalization. Supported dims: 128, 256, 512, 768 (0 => 768).
pub fn eg2_mrl_truncate_and_norm(vec []f32, dimensions int) ![]f32 {
	target := if dimensions <= 0 { eg2_embedding_dim } else { dimensions }
	mut valid := false
	for d in eg2_mrl_dims {
		if d == target {
			valid = true
			break
		}
	}
	if !valid {
		return error('unsupported EG2 MRL dimensions ${dimensions}; expected one of 128, 256, 512, 768')
	}
	if vec.len < target {
		return error('embedding vector len ${vec.len} < requested MRL dim ${target}')
	}
	mut out := []f32{len: target}
	mut sq := f64(0.0)
	for i := 0; i < target; i++ {
		v := vec[i]
		out[i] = v
		sq += f64(v) * f64(v)
	}
	norm := math.sqrt(sq)
	if norm > 1e-12 {
		inv := f32(1.0 / norm)
		for i := 0; i < target; i++ {
			out[i] *= inv
		}
	}
	return out
}

pub fn eg2_geglu_tanh_f32_host(gate []f32, up []f32) []f32 {
	n := if gate.len < up.len { gate.len } else { up.len }
	mut out := []f32{len: n}
	sqrt_2_over_pi := f64(0.7978845608028654)
	for i := 0; i < n; i++ {
		x := f64(gate[i])
		inner := sqrt_2_over_pi * (x + 0.044715 * x * x * x)
		gelu := 0.5 * x * (1.0 + math.tanh(inner))
		out[i] = f32(gelu) * up[i]
	}
	return out
}

fn eg2_rmsnorm_row(x []f32, w []f32, eps f64) []f32 {
	n := x.len
	mut sq := f64(0.0)
	for v in x {
		sq += f64(v) * f64(v)
	}
	inv := f32(1.0 / math.sqrt(sq / f64(n) + eps))
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		scale := if i < w.len { f32(1.0) + w[i] } else { f32(1.0) }
		out[i] = x[i] * inv * scale
	}
	return out
}

fn eg2_matvec(w []f32, x []f32, out_dim int, in_dim int) []f32 {
	mut out := []f32{len: out_dim}
	for r := 0; r < out_dim; r++ {
		base := r * in_dim
		mut acc := f32(0.0)
		for c := 0; c < in_dim; c++ {
			acc += w[base + c] * x[c]
		}
		out[r] = acc
	}
	return out
}

fn eg2_apply_rope_inplace(mut vec []f32, n_heads int, head_dim int, pos int, theta f64) {
	half := head_dim / 2
	for h := 0; h < n_heads; h++ {
		base := h * head_dim
		for i := 0; i < half; i++ {
			freq := 1.0 / math.pow(theta, f64(2 * i) / f64(head_dim))
			ang := f64(pos) * freq
			cos_v := f32(math.cos(ang))
			sin_v := f32(math.sin(ang))
			x0 := vec[base + i]
			x1 := vec[base + i + half]
			vec[base + i] = x0 * cos_v - x1 * sin_v
			vec[base + i + half] = x0 * sin_v + x1 * cos_v
		}
	}
}

pub fn eg2_attn_bidir_f32_host(q []f32, k []f32, v []f32, mask []u8, seq_len int, n_heads int, n_kv_heads int, head_dim int, window_size int) []f32 {
	mut out := []f32{len: seq_len * n_heads * head_dim}
	scale := f32(1.0) // Gemma 4 / EmbeddingGemma-2: q_norm/k_norm replace 1/sqrt(head_dim) scaling
	kv_group := if n_kv_heads > 0 { n_heads / n_kv_heads } else { 1 }

	for qp := 0; qp < seq_len; qp++ {
		if mask.len == seq_len && mask[qp] == 0 {
			continue
		}
		mut k_start := 0
		mut k_end := seq_len
		if window_size > 0 {
			if qp - window_size > k_start {
				k_start = qp - window_size
			}
			if qp + window_size + 1 < k_end {
				k_end = qp + window_size + 1
			}
		}
		for qh := 0; qh < n_heads; qh++ {
			kvh := if kv_group > 0 { qh / kv_group } else { 0 }
			q_base := (qp * n_heads + qh) * head_dim
			o_base := q_base

			mut max_sc := f32(-1e30)
			mut scores := []f32{len: k_end - k_start, init: f32(-1e30)}
			for kp := k_start; kp < k_end; kp++ {
				if mask.len == seq_len && mask[kp] == 0 {
					continue
				}
				k_base := (kp * n_kv_heads + kvh) * head_dim
				mut dot := f32(0.0)
				for d := 0; d < head_dim; d++ {
					dot += q[q_base + d] * k[k_base + d]
				}
				sc := dot * scale
				scores[kp - k_start] = sc
				if sc > max_sc {
					max_sc = sc
				}
			}

			mut sum_exp := f32(0.0)
			for kp := k_start; kp < k_end; kp++ {
				if mask.len == seq_len && mask[kp] == 0 {
					scores[kp - k_start] = 0.0
					continue
				}
				w := f32(math.exp(f64(scores[kp - k_start] - max_sc)))
				scores[kp - k_start] = w
				sum_exp += w
			}
			inv_sum := if sum_exp > 0.0 { f32(1.0) / sum_exp } else { f32(0.0) }
			for kp := k_start; kp < k_end; kp++ {
				w := scores[kp - k_start] * inv_sum
				if w == 0.0 {
					continue
				}
				v_base := (kp * n_kv_heads + kvh) * head_dim
				for d := 0; d < head_dim; d++ {
					out[o_base + d] += w * v[v_base + d]
				}
			}
		}
	}
	return out
}

pub fn eg2_mean_pool_l2_host(hidden []f32, mask []u8, proj_w []f32, seq_len int, hidden_dim int, out_dim int) []f32 {
	mut pooled := []f32{len: hidden_dim}
	mut valid := 0
	for t := 0; t < seq_len; t++ {
		if mask.len == seq_len && mask[t] == 0 {
			continue
		}
		valid++
		base := t * hidden_dim
		for h := 0; h < hidden_dim; h++ {
			pooled[h] += hidden[base + h]
		}
	}
	if valid > 0 {
		inv := f32(1.0) / f32(valid)
		for h := 0; h < hidden_dim; h++ {
			pooled[h] *= inv
		}
	}
	mut out := []f32{}
	if proj_w.len >= out_dim * hidden_dim {
		out = eg2_matvec(proj_w, pooled, out_dim, hidden_dim)
	} else {
		out = []f32{len: out_dim}
		lim := if hidden_dim < out_dim { hidden_dim } else { out_dim }
		for o := 0; o < lim; o++ {
			out[o] = pooled[o]
		}
	}
	mut sq := f64(0.0)
	for v in out {
		sq += f64(v) * f64(v)
	}
	norm := math.sqrt(sq)
	if norm > 1e-12 {
		inv_n := f32(1.0 / norm)
		for i := 0; i < out.len; i++ {
			out[i] *= inv_n
		}
	}
	return out
}

// GPU-accelerated EmbeddingGemma-2 forward pass using es_eg2_* CUDA kernels
// and zero-copy mapped staging (es_host_alloc_mapped) when available.
fn (e &EmbeddingGemma2Engine) encode_embeddings_gpu(texts []string, dimensions int) ![][]f32 {
	mut all_ids := [][]u32{cap: texts.len}
	mut max_seq_len := 0
	for text in texts {
		ids := e.tok.encode_with_special(text)
		if ids.len > max_seq_len {
			max_seq_len = ids.len
		}
		all_ids << ids
	}

	mut results := [][]f32{cap: texts.len}
	if max_seq_len == 0 {
		for _ in texts {
			results << eg2_mrl_truncate_and_norm([]f32{len: eg2_embedding_dim}, dimensions)!
		}
		return results
	}

	// One 256-byte-aligned device activation scratch slab for the batch:
	//   d_hidden        [max_seq_len, 512]
	//   d_inputs_embeds [max_seq_len, 512] (saved initial token embeddings for PLE)
	//   d_normed        [max_seq_len, 512]
	//   d_q             [max_seq_len, 2048] (reused as MLP gate)
	//   d_k             [max_seq_len, 512]  (reused as PLE input projection)
	//   d_v             [max_seq_len, 512]  (reused as PLE gate / projection)
	//   d_attn_out      [max_seq_len, 2048] (reused as MLP up)
	//   d_act           [max_seq_len, 2048] (GeGLU output)
	max_q_dim := 4 * 512
	max_kv_dim := 512
	hidden_bytes_max := eg2_align256(u64(max_seq_len) * u64(eg2_hidden_size) * 4)
	normed_bytes_max := hidden_bytes_max
	q_bytes_max := eg2_align256(u64(max_seq_len) * u64(max_q_dim) * 4)
	kv_bytes_max := eg2_align256(u64(max_seq_len) * u64(max_kv_dim) * 4)
	attn_bytes_max := q_bytes_max
	act_bytes_max := eg2_align256(u64(max_seq_len) * u64(eg2_intermediate) * 4)
	mask_bytes_max := eg2_align256(u64(max_seq_len))
	// Reusable 4 MiB FP32 scratch for on-the-fly EXL3 dequant (max linear matrix = 2048 x 512 f32).
	exl3_dequant_bytes := eg2_align256(u64(eg2_intermediate) * u64(eg2_hidden_size) * 4)
	scratch_bytes := hidden_bytes_max * 2 + normed_bytes_max + q_bytes_max + kv_bytes_max * 2 + attn_bytes_max + act_bytes_max + mask_bytes_max * 2 + exl3_dequant_bytes

	mut local_rt := Eg2GpuRuntime{}
	mut rt := if e.gpu_rt != unsafe { nil } {
		unsafe { e.gpu_rt }
	} else {
		&local_rt
	}
	is_cached_rt := e.gpu_rt != unsafe { nil }
	if !rt.streams_init {
		rt.streams = cuda.new_stream_pair()
		rt.streams_init = true
	}
	if rt.d_scratch == unsafe { nil } || rt.scratch_cap < scratch_bytes {
		if rt.d_scratch != unsafe { nil } {
			cuda.stream_synchronize(rt.streams.compute)
			cuda.free_device(rt.d_scratch)
			rt.d_scratch = unsafe { nil }
			rt.scratch_cap = 0
		}
		rt.d_scratch = cuda.malloc_device(scratch_bytes)!
		rt.scratch_cap = scratch_bytes
	}
	defer {
		if !is_cached_rt {
			if rt.d_scratch != unsafe { nil } {
				cuda.free_device(rt.d_scratch)
			}
			if rt.using_mapped && rt.h_stage != unsafe { nil } {
				cuda.host_free_mapped(rt.h_stage)
			} else if rt.d_stage_fallback != unsafe { nil } {
				cuda.free_device(rt.d_stage_fallback)
			}
			if rt.streams_init {
				rt.streams.destroy()
			}
		}
	}

	d_scratch := rt.d_scratch
	mut off := u64(0)
	d_hidden := eg2_ptr_offset(d_scratch, off)
	off += hidden_bytes_max
	d_inputs_embeds := eg2_ptr_offset(d_scratch, off)
	off += hidden_bytes_max
	d_normed := eg2_ptr_offset(d_scratch, off)
	off += normed_bytes_max
	d_q := eg2_ptr_offset(d_scratch, off)
	off += q_bytes_max
	d_k := eg2_ptr_offset(d_scratch, off)
	off += kv_bytes_max
	d_v := eg2_ptr_offset(d_scratch, off)
	off += kv_bytes_max
	d_attn_out := eg2_ptr_offset(d_scratch, off)
	off += attn_bytes_max
	d_act := eg2_ptr_offset(d_scratch, off)
	off += act_bytes_max
	d_mask_vram := eg2_ptr_offset(d_scratch, off)
	off += mask_bytes_max
	d_pool_mask_vram := eg2_ptr_offset(d_scratch, off)
	off += mask_bytes_max
	d_exl3_dequant := eg2_ptr_offset(d_scratch, off)

	// Zero-copy mapped staging slab via es_host_alloc_mapped (sm_87 unified memory / pinned PCIe):
	//   hidden_io      [max_seq_len, 512] f32 (scaled hidden)
	//   raw_emb_io     [max_seq_len, 512] f32 (unscaled raw embeddings for PLE = scaled / sqrt(512))
	//   mask_io        [max_seq_len]      u8
	//   pool_mask_io   [max_seq_len]      u8
	//   out768_io      [768]              f32
	out768_bytes := eg2_align256(u64(eg2_embedding_dim) * 4)
	stage_bytes := hidden_bytes_max * 2 + mask_bytes_max * 2 + out768_bytes

	if (rt.h_stage == unsafe { nil } && rt.d_stage_fallback == unsafe { nil }) || rt.stage_cap < stage_bytes {
		if rt.using_mapped && rt.h_stage != unsafe { nil } {
			cuda.stream_synchronize(rt.streams.compute)
			cuda.host_free_mapped(rt.h_stage)
			rt.h_stage = unsafe { nil }
			rt.d_stage_mapped = unsafe { nil }
		} else if rt.d_stage_fallback != unsafe { nil } {
			cuda.stream_synchronize(rt.streams.compute)
			cuda.free_device(rt.d_stage_fallback)
			rt.d_stage_fallback = unsafe { nil }
		}
		rt.stage_cap = 0
		rt.using_mapped = false
		mut h_st := voidptr(unsafe { nil })
		mut d_st := voidptr(unsafe { nil })
		if cuda.host_alloc_mapped(&h_st, &d_st, stage_bytes) == 0 && h_st != unsafe { nil } && d_st != unsafe { nil } {
			rt.h_stage = h_st
			rt.d_stage_mapped = d_st
			rt.using_mapped = true
			rt.stage_cap = stage_bytes
		} else {
			rt.d_stage_fallback = cuda.malloc_device(mask_bytes_max * 2 + out768_bytes)!
			rt.stage_cap = stage_bytes
		}
	}
	using_mapped := rt.using_mapped
	h_stage := rt.h_stage
	d_stage_mapped := rt.d_stage_mapped
	d_stage_fallback := rt.d_stage_fallback

	h_hidden_io := if using_mapped { h_stage } else { unsafe { nil } }
	h_raw_emb_io := if using_mapped { eg2_ptr_offset(h_stage, hidden_bytes_max) } else { unsafe { nil } }
	h_mask_io := if using_mapped { eg2_ptr_offset(h_stage, hidden_bytes_max * 2) } else { unsafe { nil } }
	h_pool_mask_io := if using_mapped { eg2_ptr_offset(h_stage, hidden_bytes_max * 2 + mask_bytes_max) } else { unsafe { nil } }
	h_out768_io := if using_mapped { eg2_ptr_offset(h_stage, hidden_bytes_max * 2 + mask_bytes_max * 2) } else { unsafe { nil } }

	d_mask := if using_mapped && e.gpu_unified_mem {
		eg2_ptr_offset(d_stage_mapped, hidden_bytes_max * 2)
	} else {
		d_mask_vram
	}
	d_pool_mask := if using_mapped && e.gpu_unified_mem {
		eg2_ptr_offset(d_stage_mapped, hidden_bytes_max * 2 + mask_bytes_max)
	} else {
		d_pool_mask_vram
	}
	d_out768 := if using_mapped {
		eg2_ptr_offset(d_stage_mapped, hidden_bytes_max * 2 + mask_bytes_max * 2)
	} else {
		eg2_ptr_offset(d_stage_fallback, mask_bytes_max * 2)
	}

	mut host_hidden_fb := if using_mapped { []f32{} } else { []f32{len: max_seq_len * eg2_hidden_size} }
	mut host_raw_emb_fb := if using_mapped { []f32{} } else { []f32{len: max_seq_len * eg2_hidden_size} }
	mut host_mask_fb := if using_mapped { []u8{} } else { []u8{len: max_seq_len, init: u8(1)} }
	mut host_pool_mask_fb := if using_mapped { []u8{} } else { []u8{len: max_seq_len, init: u8(1)} }

	st := rt.streams.compute
	embed_scale := f32(math.sqrt(f64(eg2_hidden_size)))
	eps := f32(eg2_rms_norm_eps)
	proj_w_ptr := e.d_embedding_projection
	use_last_pool := e.pooling_mode == 'last'
	use_bf16_embed := e.embed_tokens_bf16.len > 0

	for ids in all_ids {
		seq_len := ids.len
		if seq_len == 0 {
			results << eg2_mrl_truncate_and_norm([]f32{len: eg2_embedding_dim}, dimensions)!
			continue
		}

		// Token embedding lookup: unscaled raw_emb -> d_inputs_embeds (for PLE = scaled / sqrt(512)),
		// scaled raw_emb * sqrt(512) -> d_hidden.
		hidden_bytes := u64(seq_len) * u64(eg2_hidden_size) * 4
		if using_mapped {
			unsafe {
				mut h_f32 := &f32(h_hidden_io)
				mut h_raw := &f32(h_raw_emb_io)
				mut h_u8 := &u8(h_mask_io)
				mut h_pu8 := &u8(h_pool_mask_io)
				for t, id in ids {
					h_u8[t] = u8(1)
					h_pu8[t] = if use_last_pool {
						if t == seq_len - 1 { u8(1) } else { u8(0) }
					} else {
						u8(1)
					}
					row_base := int(id) * eg2_hidden_size
					dst_base := t * eg2_hidden_size
					if use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens_bf16.len {
						for h := 0; h < eg2_hidden_size; h++ {
							v := eg2_bf16_to_f32(e.embed_tokens_bf16[row_base + h])
							h_raw[dst_base + h] = v
							h_f32[dst_base + h] = v * embed_scale
						}
					} else if !use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens.len {
						for h := 0; h < eg2_hidden_size; h++ {
							v := e.embed_tokens[row_base + h]
							h_raw[dst_base + h] = v
							h_f32[dst_base + h] = v * embed_scale
						}
					} else {
						for h := 0; h < eg2_hidden_size; h++ {
							h_raw[dst_base + h] = f32(0.0)
							h_f32[dst_base + h] = f32(0.0)
						}
					}
				}
			}
			rc_h2d := cuda.memcpy_async(d_hidden, h_hidden_io, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_h2d != 0 {
				return error('EG2 hidden H2D failed: rc=${rc_h2d}')
			}
			rc_r2d := cuda.memcpy_async(d_inputs_embeds, h_raw_emb_io, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_r2d != 0 {
				return error('EG2 raw_emb H2D failed: rc=${rc_r2d}')
			}
			if !e.gpu_unified_mem {
				rc_m2d := cuda.memcpy_async(d_mask, h_mask_io, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
				if rc_m2d != 0 {
					return error('EG2 mask H2D failed: rc=${rc_m2d}')
				}
				rc_pm2d := cuda.memcpy_async(d_pool_mask, h_pool_mask_io, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
				if rc_pm2d != 0 {
					return error('EG2 pool mask H2D failed: rc=${rc_pm2d}')
				}
			}
		} else {
			for t, id in ids {
				host_mask_fb[t] = u8(1)
				host_pool_mask_fb[t] = if use_last_pool {
					if t == seq_len - 1 { u8(1) } else { u8(0) }
				} else {
					u8(1)
				}
				row_base := int(id) * eg2_hidden_size
				dst_base := t * eg2_hidden_size
				if use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens_bf16.len {
					for h := 0; h < eg2_hidden_size; h++ {
						v := eg2_bf16_to_f32(e.embed_tokens_bf16[row_base + h])
						host_raw_emb_fb[dst_base + h] = v
						host_hidden_fb[dst_base + h] = v * embed_scale
					}
				} else if !use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens.len {
					for h := 0; h < eg2_hidden_size; h++ {
						v := e.embed_tokens[row_base + h]
						host_raw_emb_fb[dst_base + h] = v
						host_hidden_fb[dst_base + h] = v * embed_scale
					}
				} else {
					for h := 0; h < eg2_hidden_size; h++ {
						host_raw_emb_fb[dst_base + h] = f32(0.0)
						host_hidden_fb[dst_base + h] = f32(0.0)
					}
				}
			}
			rc_h2d := cuda.memcpy_async(d_hidden, host_hidden_fb.data, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_h2d != 0 {
				return error('EG2 hidden H2D failed: rc=${rc_h2d}')
			}
			rc_r2d := cuda.memcpy_async(d_inputs_embeds, host_raw_emb_fb.data, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_r2d != 0 {
				return error('EG2 raw_emb H2D failed: rc=${rc_r2d}')
			}
			rc_m2d := cuda.memcpy_async(d_mask, host_mask_fb.data, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
			if rc_m2d != 0 {
				return error('EG2 mask H2D failed: rc=${rc_m2d}')
			}
			rc_pm2d := cuda.memcpy_async(d_pool_mask, host_pool_mask_fb.data, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
			if rc_pm2d != 0 {
				return error('EG2 pool mask H2D failed: rc=${rc_pm2d}')
			}
		}

		// 24 bidirectional transformer layers (all kernels enqueued asynchronously on `st`).
		mut rc := 0
		for l := 0; l < e.layers.len; l++ {
			lw := &e.layers[l]
			n_heads := 4
			n_kv := eg2_num_kv_heads(l)
			hdim := eg2_head_dim(l)
			q_dim := n_heads * hdim
			kv_dim := n_kv * hdim
			theta := f32(eg2_rope_theta_for(l))
			win := if eg2_is_full_attention(l) { 0 } else { eg2_sliding_window }
			attn_scale := f32(1.0) // Gemma 4 / EmbeddingGemma-2: q_norm/k_norm replace 1/sqrt(hdim)

			// Input RMSNorm -> Q, K, V projections.
			rc = eg2_gpu_rmsnorm_f32(d_hidden, lw.d_input_layernorm, d_normed, seq_len, eg2_hidden_size, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} input_layernorm failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_q_proj, &lw.exl3_q_proj, d_exl3_dequant, d_q, seq_len, eg2_hidden_size, q_dim, st)
			if rc != 0 {
				return error('EG2 layer ${l} q_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_k_proj, &lw.exl3_k_proj, d_exl3_dequant, d_k, seq_len, eg2_hidden_size, kv_dim, st)
			if rc != 0 {
				return error('EG2 layer ${l} k_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_v_proj, &lw.exl3_v_proj, d_exl3_dequant, d_v, seq_len, eg2_hidden_size, kv_dim, st)
			if rc != 0 {
				return error('EG2 layer ${l} v_proj failed: rc=${rc}')
			}

			// Per-head Q/K RMSNorm, parameter-free V RMSNorm, and Neox RoPE (in-place).
			rc = eg2_gpu_rmsnorm_f32(d_q, lw.d_q_norm, d_q, seq_len * n_heads, hdim, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} q_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_rmsnorm_f32(d_k, lw.d_k_norm, d_k, seq_len * n_kv, hdim, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} k_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_rmsnorm_f32(d_v, unsafe { nil }, d_v, seq_len * n_kv, hdim, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} v_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_rope_f32(d_q, seq_len, n_heads, hdim, theta, st)
			if rc != 0 {
				return error('EG2 layer ${l} q_rope failed: rc=${rc}')
			}
			rc = eg2_gpu_rope_f32(d_k, seq_len, n_kv, hdim, theta, st)
			if rc != 0 {
				return error('EG2 layer ${l} k_rope failed: rc=${rc}')
			}

			// Bidirectional GQA/MQA attention -> O projection -> post-attention RMSNorm + residual.
			rc = eg2_gpu_attn_bidir_f32(d_q, d_k, d_v, d_mask, d_attn_out, seq_len, n_heads, n_kv, hdim, win, attn_scale, st)
			if rc != 0 {
				return error('EG2 layer ${l} attn_bidir failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_attn_out, lw.d_o_proj, &lw.exl3_o_proj, d_exl3_dequant, d_normed, seq_len, q_dim, eg2_hidden_size, st)
			if rc != 0 {
				return error('EG2 layer ${l} o_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_rmsnorm_res_scale_f32(d_normed, lw.d_post_attention_layernorm, d_hidden, seq_len, eg2_hidden_size, eps, f32(1.0), st)
			if rc != 0 {
				return error('EG2 layer ${l} post_attn_norm failed: rc=${rc}')
			}

			// Pre-FFN RMSNorm -> Gate/Up GEMMs (reuse d_q as gate, d_attn_out as up) -> GeGLU -> Down GEMM -> post-FFN RMSNorm + residual * layer_scalar.
			rc = eg2_gpu_rmsnorm_f32(d_hidden, lw.d_pre_feedforward_layernorm, d_normed, seq_len, eg2_hidden_size, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} pre_ffn_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_gate_proj, &lw.exl3_gate_proj, d_exl3_dequant, d_q, seq_len, eg2_hidden_size, eg2_intermediate, st)
			if rc != 0 {
				return error('EG2 layer ${l} gate_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_up_proj, &lw.exl3_up_proj, d_exl3_dequant, d_attn_out, seq_len, eg2_hidden_size, eg2_intermediate, st)
			if rc != 0 {
				return error('EG2 layer ${l} up_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_geglu_tanh_f32(d_q, d_attn_out, d_act, seq_len * eg2_intermediate, st)
			if rc != 0 {
				return error('EG2 layer ${l} geglu failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_act, lw.d_down_proj, &lw.exl3_down_proj, d_exl3_dequant, d_normed, seq_len, eg2_intermediate, eg2_hidden_size, st)
			if rc != 0 {
				return error('EG2 layer ${l} down_proj failed: rc=${rc}')
			}
			has_ple_model_l := lw.exl3_ple_model_proj.has_gpu() || e.d_ple_model_projection != unsafe { nil }
			has_ple_gate_l := lw.exl3_ple_input_gate.has_gpu() || lw.d_ple_input_gate != unsafe { nil }
			has_ple_proj_l := lw.exl3_ple_projection.has_gpu() || lw.d_ple_projection != unsafe { nil }
			has_layer_ple := has_ple_model_l && has_ple_gate_l && has_ple_proj_l
			ffn_scale := if has_layer_ple { f32(1.0) } else { lw.layer_scalar }
			rc = eg2_gpu_rmsnorm_res_scale_f32(d_normed, lw.d_post_feedforward_layernorm, d_hidden, seq_len, eg2_hidden_size, eps, ffn_scale, st)
			if rc != 0 {
				return error('EG2 layer ${l} post_ffn_norm failed: rc=${rc}')
			}

			// Per-Layer Embedding (PLE) residual block:
			//   pli = rmsnorm(raw_embed @ W_ple_model_proj[l]^T, ple_proj_norm)
			//   h   = (h + rmsnorm(W_ple_proj(gelu_tanh(W_ple_gate(h)) * pli), post_ple_norm)) * layer_scalar
			if has_layer_ple {
				ple_slice_off := u64(l) * u64(eg2_hidden_size) * u64(eg2_hidden_size) * 4
				d_ple_w_l := eg2_ptr_offset(e.d_ple_model_projection, ple_slice_off)
				rc = eg2_gpu_linear_f32(d_inputs_embeds, d_ple_w_l, &lw.exl3_ple_model_proj, d_exl3_dequant, d_k, seq_len, eg2_hidden_size, eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_model_proj failed: rc=${rc}')
				}
				rc = eg2_gpu_rmsnorm_f32(d_k, e.d_ple_projection_norm, d_k, seq_len, eg2_hidden_size, eps, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_proj_norm failed: rc=${rc}')
				}
				rc = eg2_gpu_linear_f32(d_hidden, lw.d_ple_input_gate, &lw.exl3_ple_input_gate, d_exl3_dequant, d_v, seq_len, eg2_hidden_size, eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_input_gate failed: rc=${rc}')
				}
				rc = eg2_gpu_geglu_tanh_f32(d_v, d_k, d_normed, seq_len * eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_gelu_mul failed: rc=${rc}')
				}
				rc = eg2_gpu_linear_f32(d_normed, lw.d_ple_projection, &lw.exl3_ple_projection, d_exl3_dequant, d_v, seq_len, eg2_hidden_size, eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_projection failed: rc=${rc}')
				}
				rc = eg2_gpu_rmsnorm_res_scale_f32(d_v, lw.d_ple_post_norm, d_hidden, seq_len, eg2_hidden_size, eps, lw.layer_scalar, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_post_norm failed: rc=${rc}')
				}
			}
		}

		// Final RMSNorm (in-place) -> masked mean/last-pool + 768x512 projection + L2 norm.
		rc = eg2_gpu_rmsnorm_f32(d_hidden, e.d_final_norm, d_hidden, seq_len, eg2_hidden_size, eps, st)
		if rc != 0 {
			return error('EG2 final_norm failed: rc=${rc}')
		}
		rc = eg2_gpu_mean_pool_l2_f32(d_hidden, d_pool_mask, proj_w_ptr, d_out768, seq_len, eg2_hidden_size, eg2_embedding_dim, st)
		if rc != 0 {
			return error('EG2 mean_pool_l2 failed: rc=${rc}')
		}

		mut emb768 := []f32{len: eg2_embedding_dim}
		if using_mapped {
			rc_sync := cuda.stream_synchronize(st)
			if rc_sync != 0 {
				return error('EG2 stream_synchronize failed: rc=${rc_sync}')
			}
			unsafe {
				h_out := &f32(h_out768_io)
				for i := 0; i < eg2_embedding_dim; i++ {
					emb768[i] = h_out[i]
				}
			}
		} else {
			rc_d2h := cuda.memcpy_async(emb768.data, d_out768, u64(eg2_embedding_dim) * 4, cuda.cuda_memcpy_device_to_host, st)
			if rc_d2h != 0 {
				return error('EG2 out768 D2H failed: rc=${rc_d2h}')
			}
			rc_sync := cuda.stream_synchronize(st)
			if rc_sync != 0 {
				return error('EG2 stream_synchronize failed: rc=${rc_sync}')
			}
		}

		results << eg2_mrl_truncate_and_norm(emb768, dimensions)!
	}
	return results
}

// Host CPU fallback encoder (used when !cuda.is_cuda_enabled() or GPU weights unavailable).
fn (e &EmbeddingGemma2Engine) encode_embeddings_cpu(texts []string, dimensions int) ![][]f32 {
	mut results := [][]f32{cap: texts.len}
	embed_scale := f32(math.sqrt(f64(eg2_hidden_size)))

	for text in texts {
		ids := e.tok.encode_with_special(text)
		seq_len := ids.len
		if seq_len == 0 {
			results << eg2_mrl_truncate_and_norm([]f32{len: eg2_embedding_dim}, dimensions)!
			continue
		}

		// Token embedding lookup: unscaled raw_emb for PLE, scaled raw_emb * sqrt(512) for hidden.
		mut hidden := []f32{len: seq_len * eg2_hidden_size}
		mut raw_emb := []f32{len: seq_len * eg2_hidden_size}
		mut mask := []u8{len: seq_len, init: u8(1)}
		mut pool_mask := []u8{len: seq_len, init: u8(1)}
		if e.pooling_mode == 'last' {
			for t := 0; t < seq_len - 1; t++ {
				pool_mask[t] = u8(0)
			}
		}
		use_bf16_embed := e.embed_tokens_bf16.len > 0
		for t, id in ids {
			row_base := int(id) * eg2_hidden_size
			if use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens_bf16.len {
				for h := 0; h < eg2_hidden_size; h++ {
					v := eg2_bf16_to_f32(e.embed_tokens_bf16[row_base + h])
					raw_emb[t * eg2_hidden_size + h] = v
					hidden[t * eg2_hidden_size + h] = v * embed_scale
				}
			} else if !use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens.len {
				for h := 0; h < eg2_hidden_size; h++ {
					v := e.embed_tokens[row_base + h]
					raw_emb[t * eg2_hidden_size + h] = v
					hidden[t * eg2_hidden_size + h] = v * embed_scale
				}
			}
		}
		ple_slice_elems := eg2_hidden_size * eg2_hidden_size
		has_ple_global := e.ple_model_projection.len >= e.layers.len * ple_slice_elems && e.layers.len > 0
		inputs_embeds := if has_ple_global { raw_emb } else { []f32{} }

		// 24 transformer layers (heterogeneous head_dim / kv_heads / full vs sliding window).
		for l := 0; l < e.layers.len; l++ {
			lw := e.layers[l]
			n_heads := 4
			n_kv := eg2_num_kv_heads(l)
			hdim := eg2_head_dim(l)
			q_dim := n_heads * hdim
			kv_dim := n_kv * hdim
			theta := eg2_rope_theta_for(l)
			win := if eg2_is_full_attention(l) { 0 } else { eg2_sliding_window }

			mut q_all := []f32{len: seq_len * q_dim}
			mut k_all := []f32{len: seq_len * kv_dim}
			mut v_all := []f32{len: seq_len * kv_dim}

			for t := 0; t < seq_len; t++ {
				h_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
				normed := eg2_rmsnorm_row(h_row, lw.input_layernorm, eg2_rms_norm_eps)
				mut q_vec := eg2_matvec(lw.q_proj, normed, q_dim, eg2_hidden_size)
				mut k_vec := eg2_matvec(lw.k_proj, normed, kv_dim, eg2_hidden_size)
				mut v_vec := eg2_matvec(lw.v_proj, normed, kv_dim, eg2_hidden_size)

				// Per-head Q/K RMSNorm + parameter-free V RMSNorm.
				for h := 0; h < n_heads; h++ {
					q_slice := unsafe { q_vec[h * hdim..(h + 1) * hdim] }
					qn := eg2_rmsnorm_row(q_slice, lw.q_norm, eg2_rms_norm_eps)
					for d := 0; d < hdim; d++ {
						q_vec[h * hdim + d] = qn[d]
					}
				}
				for h := 0; h < n_kv; h++ {
					k_slice := unsafe { k_vec[h * hdim..(h + 1) * hdim] }
					kn := eg2_rmsnorm_row(k_slice, lw.k_norm, eg2_rms_norm_eps)
					v_slice := unsafe { v_vec[h * hdim..(h + 1) * hdim] }
					vn := eg2_rmsnorm_row(v_slice, []f32{}, eg2_rms_norm_eps)
					for d := 0; d < hdim; d++ {
						k_vec[h * hdim + d] = kn[d]
						v_vec[h * hdim + d] = vn[d]
					}
				}
				eg2_apply_rope_inplace(mut q_vec, n_heads, hdim, t, theta)
				eg2_apply_rope_inplace(mut k_vec, n_kv, hdim, t, theta)

				for d := 0; d < q_dim; d++ {
					q_all[t * q_dim + d] = q_vec[d]
				}
				for d := 0; d < kv_dim; d++ {
					k_all[t * kv_dim + d] = k_vec[d]
					v_all[t * kv_dim + d] = v_vec[d]
				}
			}

			attn_out := eg2_attn_bidir_f32_host(q_all, k_all, v_all, mask, seq_len, n_heads, n_kv, hdim, win)

			for t := 0; t < seq_len; t++ {
				a_row := unsafe { attn_out[t * q_dim..(t + 1) * q_dim] }
				o_proj := eg2_matvec(lw.o_proj, a_row, eg2_hidden_size, q_dim)
				o_norm := eg2_rmsnorm_row(o_proj, lw.post_attention_layernorm, eg2_rms_norm_eps)
				for h := 0; h < eg2_hidden_size; h++ {
					hidden[t * eg2_hidden_size + h] += o_norm[h]
				}

				h_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
				ff_in := eg2_rmsnorm_row(h_row, lw.pre_feedforward_layernorm, eg2_rms_norm_eps)
				gate := eg2_matvec(lw.gate_proj, ff_in, eg2_intermediate, eg2_hidden_size)
				up := eg2_matvec(lw.up_proj, ff_in, eg2_intermediate, eg2_hidden_size)
				act := eg2_geglu_tanh_f32_host(gate, up)
				down := eg2_matvec(lw.down_proj, act, eg2_hidden_size, eg2_intermediate)
				ff_out := eg2_rmsnorm_row(down, lw.post_feedforward_layernorm, eg2_rms_norm_eps)
				has_layer_ple := has_ple_global
					&& lw.ple_input_gate.len >= ple_slice_elems
					&& lw.ple_projection.len >= ple_slice_elems
				if has_layer_ple {
					for h := 0; h < eg2_hidden_size; h++ {
						hidden[t * eg2_hidden_size + h] += ff_out[h]
					}
					ple_w_l := unsafe { e.ple_model_projection[l * ple_slice_elems..(l + 1) * ple_slice_elems] }
					emb_row := unsafe { inputs_embeds[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
					pli_raw := eg2_matvec(ple_w_l, emb_row, eg2_hidden_size, eg2_hidden_size)
					pli := eg2_rmsnorm_row(pli_raw, e.ple_projection_norm, eg2_rms_norm_eps)
					h_ple_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
					ple_gate := eg2_matvec(lw.ple_input_gate, h_ple_row, eg2_hidden_size, eg2_hidden_size)
					ple_act := eg2_geglu_tanh_f32_host(ple_gate, pli)
					ple_proj := eg2_matvec(lw.ple_projection, ple_act, eg2_hidden_size, eg2_hidden_size)
					ple_out := eg2_rmsnorm_row(ple_proj, lw.ple_post_norm, eg2_rms_norm_eps)
					for h := 0; h < eg2_hidden_size; h++ {
						hidden[t * eg2_hidden_size + h] = (hidden[t * eg2_hidden_size + h] + ple_out[h]) * lw.layer_scalar
					}
				} else {
					for h := 0; h < eg2_hidden_size; h++ {
						hidden[t * eg2_hidden_size + h] = (hidden[t * eg2_hidden_size + h] + ff_out[h]) * lw.layer_scalar
					}
				}
			}
		}

		// Final RMSNorm per token.
		for t := 0; t < seq_len; t++ {
			h_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
			normed := eg2_rmsnorm_row(h_row, e.final_norm, eg2_rms_norm_eps)
			for h := 0; h < eg2_hidden_size; h++ {
				hidden[t * eg2_hidden_size + h] = normed[h]
			}
		}

		// Masked mean/last-pool -> 768x512 projection -> L2 norm -> MRL truncate+renorm.
		emb768 := eg2_mean_pool_l2_host(hidden, pool_mask, e.embedding_projection, seq_len, eg2_hidden_size, eg2_embedding_dim)
		results << eg2_mrl_truncate_and_norm(emb768, dimensions)!
	}
	return results
}

// End-to-end EmbeddingGemma-2 encoder:
// tokenize (<bos> ... <eos>) -> 24 bidirectional layers -> masked mean-pool
// -> 768x512 embedding_projection -> L2 norm -> MRL truncate+renorm (128/256/512/768).
pub fn (e &EmbeddingGemma2Engine) encode_embeddings(texts []string, dimensions int) ![][]f32 {
	// Validate requested MRL dimension up front before allocating GPU staging buffers.
	target := if dimensions <= 0 { eg2_embedding_dim } else { dimensions }
	mut dim_ok := false
	for d in eg2_mrl_dims {
		if d == target {
			dim_ok = true
			break
		}
	}
	if !dim_ok {
		return error('unsupported EG2 MRL dimensions ${dimensions}; expected one of 128, 256, 512, 768')
	}
	if cuda.is_cuda_enabled() && e.gpu_ready {
		if e.cpu_weights_released {
			return e.encode_embeddings_gpu(texts, dimensions)
		}
		gpu_out := e.encode_embeddings_gpu(texts, dimensions) or {
			eprintln('[eg2] GPU encode failed, falling back to CPU: ${err}')
			return e.encode_embeddings_cpu(texts, dimensions)
		}
		return gpu_out
	}
	return e.encode_embeddings_cpu(texts, dimensions)
}
