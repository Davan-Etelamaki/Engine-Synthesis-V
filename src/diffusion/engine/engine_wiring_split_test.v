// Scope: CPU-safe unit tests for single-file weight splitting, CLIP-L prefixes, role caches, and multi-stage prev_lat blending.
// Targets: classify_loaded_single_file_key, split_single_file_gpu_weights, resolve_clip_l_prefix, has_clip_l_prefix, register_pipeline_components.
// Invariants: Canonicalized TE/VAE keys partition with flags preserved; src detached; clip_l resolves post-split;
//   role caches enforce LRU/budget; multi-stage prev_lat blends iff prev_lat.len == lat_len (skips < and > mismatches).
module engine

import cuda
import encoding.base64
import math
import media
import os
import diffusion.core
import diffusion.gpu_pipeline
import diffusion.gpu_weights
import diffusion.imaging

fn make_split_test_buf(name string, bytes u64) gpu_weights.GpuTensorBuf {
	return gpu_weights.GpuTensorBuf{
		name:  name
		bytes: bytes
		dtype: 'BF16'
		shape: [i64(bytes / 2)]
	}
}

fn make_split_test_exl3(name string, bytes u64) gpu_weights.GpuExl3Layer {
	return gpu_weights.GpuExl3Layer{
		name:         name
		in_features:  16
		out_features: 16
		bits:         4
		total_bytes:  bytes
	}
}

fn test_classify_loaded_single_file_key_raw_and_canonical() {
	assert classify_loaded_single_file_key('cond_stage_model.transformer.weight') == .text_encoder
	assert classify_loaded_single_file_key('conditioner.embedders.0.transformer.weight') == .text_encoder
	assert classify_loaded_single_file_key('conditioner.embedders.1.model.ln_final.weight') == .text_encoder
	assert classify_loaded_single_file_key('text_encoder.text_model.final_layer_norm.weight') == .text_encoder
	assert classify_loaded_single_file_key('text_encoder_2.text_projection.weight') == .text_encoder
	assert classify_loaded_single_file_key('clip_l.text_model.embeddings.token_embedding.weight') == .text_encoder
	assert classify_loaded_single_file_key('clip_g.text_model.encoder.layers.0.mlp.fc1.weight') == .text_encoder
	assert classify_loaded_single_file_key('t5.encoder.block.0.layer.0.SelfAttention.q.weight') == .text_encoder

	assert classify_loaded_single_file_key('first_stage_model.decoder.conv_in.weight') == .vae
	assert classify_loaded_single_file_key('vae.decoder.conv_in.weight') == .vae
	assert classify_loaded_single_file_key('decoder.up_blocks.0.resnets.0.conv1.weight') == .vae
	assert classify_loaded_single_file_key('encoder.down_blocks.0.resnets.0.conv1.weight') == .vae
	assert classify_loaded_single_file_key('quant_conv.weight') == .vae
	assert classify_loaded_single_file_key('post_quant_conv.weight') == .vae

	assert classify_loaded_single_file_key('down_blocks.0.resnets.0.conv1.weight') == .backbone
	assert classify_loaded_single_file_key('mid_block.resnet1.conv1.weight') == .backbone
	assert classify_loaded_single_file_key('up_blocks.0.resnets.0.conv1.weight') == .backbone
	assert classify_loaded_single_file_key('conv_in.weight') == .backbone
	assert classify_loaded_single_file_key('time_mlp1.weight') == .backbone
	assert classify_loaded_single_file_key('model.diffusion_model.input_blocks.0.0.weight') == .backbone
}

fn test_split_single_file_gpu_weights_canonicalized_ldm_bundle() {
	bb_dense_keys := [
		'down_blocks.0.resnets.0.conv1.weight',
		'mid_block.resnet1.conv1.weight',
		'up_blocks.0.resnets.0.conv1.weight',
		'conv_in.weight',
		'time_mlp1.weight',
	]
	te_dense_keys := [
		'clip_l.text_model.embeddings.token_embedding.weight',
		'clip_l.text_model.encoder.layers.0.layer_norm1.weight',
		'clip_g.text_model.embeddings.token_embedding.weight',
		'clip_g.text_projection.weight',
		't5.encoder.final_layer_norm.weight',
	]
	vae_dense_keys := [
		'decoder.conv_in.weight',
		'decoder.up_blocks.0.resnets.0.conv1.weight',
		'encoder.conv_in.weight',
		'encoder.down_blocks.0.resnets.0.conv1.weight',
		'quant_conv.weight',
		'post_quant_conv.weight',
	]
	bb_exl3_key := 'down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q'
	te_exl3_key := 'clip_l.text_model.encoder.layers.0.self_attn.q_proj'
	vae_exl3_key := 'decoder.mid_block.attentions.0.to_q'

	mut src := gpu_weights.GpuModelWeights{
		arch:             .sdxl
		exl3_layers:      map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors:    map[string]gpu_weights.GpuTensorBuf{}
		workspace_bytes:  u64(4096)
		total_vram_bytes: u64(4096)
	}
	for k in bb_dense_keys {
		src.dense_tensors[k] = make_split_test_buf(k, u64(128))
		src.total_vram_bytes += u64(128)
	}
	for k in te_dense_keys {
		src.dense_tensors[k] = make_split_test_buf(k, u64(256))
		src.total_vram_bytes += u64(256)
	}
	for k in vae_dense_keys {
		src.dense_tensors[k] = make_split_test_buf(k, u64(512))
		src.total_vram_bytes += u64(512)
	}
	src.exl3_layers[bb_exl3_key] = make_split_test_exl3(bb_exl3_key, u64(1024))
	src.exl3_layers[te_exl3_key] = make_split_test_exl3(te_exl3_key, u64(2048))
	src.exl3_layers[vae_exl3_key] = make_split_test_exl3(vae_exl3_key, u64(3072))
	src.total_vram_bytes += u64(1024 + 2048 + 3072)

	mut bb, mut te, mut vae := split_single_file_gpu_weights(mut src)

	assert bb.arch == .sdxl
	assert te.arch == .sdxl
	assert vae.arch == .sdxl

	assert bb.dense_tensors.len == bb_dense_keys.len
	assert te.dense_tensors.len == te_dense_keys.len
	assert vae.dense_tensors.len == vae_dense_keys.len
	assert bb.exl3_layers.len == 1
	assert te.exl3_layers.len == 1
	assert vae.exl3_layers.len == 1

	for k in bb_dense_keys {
		assert k in bb.dense_tensors
		assert k !in te.dense_tensors
		assert k !in vae.dense_tensors
	}
	for k in te_dense_keys {
		assert k in te.dense_tensors
		assert k !in bb.dense_tensors
		assert k !in vae.dense_tensors
	}
	for k in vae_dense_keys {
		assert k in vae.dense_tensors
		assert k !in bb.dense_tensors
		assert k !in te.dense_tensors
	}
	assert bb_exl3_key in bb.exl3_layers
	assert te_exl3_key in te.exl3_layers
	assert vae_exl3_key in vae.exl3_layers

	assert bb.workspace_bytes == u64(4096)
	assert te.workspace_bytes == u64(0)
	assert vae.workspace_bytes == u64(0)
	assert te.workspace_ptr == unsafe { nil }
	assert vae.workspace_ptr == unsafe { nil }
	assert bb.total_vram_bytes == u64(4096 + 5 * 128 + 1024)
	assert te.total_vram_bytes == u64(5 * 256 + 2048)
	assert vae.total_vram_bytes == u64(6 * 512 + 3072)

	// src must be completely detached so free_gpu_weights cannot double-free.
	assert src.dense_tensors.len == 0
	assert src.exl3_layers.len == 0
	assert src.workspace_ptr == unsafe { nil }
	assert src.workspace_bytes == u64(0)
	assert src.total_vram_bytes == u64(0)

	gpu_weights.free_gpu_weights(mut src)
	gpu_weights.free_gpu_weights(mut bb)
	gpu_weights.free_gpu_weights(mut te)
	gpu_weights.free_gpu_weights(mut vae)
}

fn test_split_single_file_gpu_weights_propagates_runtime_flags() {
	fake_stream := cuda.Stream(unsafe { voidptr(u64(0x1234)) })
	mut src := gpu_weights.GpuModelWeights{
		arch:                .sd15
		exl3_layers:         map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors:       map[string]gpu_weights.GpuTensorBuf{}
		fp8_stream:          fake_stream
		allow_unscaled_fp8:  true
		use_native_fp8_gemm: true
		svdquant_group_size: 64
	}
	src.dense_tensors['conv_in.weight'] = make_split_test_buf('conv_in.weight', u64(64))
	src.dense_tensors['clip_l.text_model.embeddings.token_embedding.weight'] = make_split_test_buf('clip_l.text_model.embeddings.token_embedding.weight',
		u64(64))
	src.dense_tensors['decoder.conv_in.weight'] = make_split_test_buf('decoder.conv_in.weight',
		u64(64))

	bb, te, vae := split_single_file_gpu_weights(mut src)
	for part in [bb, te, vae] {
		assert part.fp8_stream == fake_stream
		assert part.allow_unscaled_fp8 == true
		assert part.use_native_fp8_gemm == true
		assert part.svdquant_group_size == 64
	}

	// Negative control: default false/zero flags stay false/zero.
	mut src_def := gpu_weights.GpuModelWeights{
		arch:          .sdxl
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}
	bb_d, te_d, vae_d := split_single_file_gpu_weights(mut src_def)
	for part in [bb_d, te_d, vae_d] {
		assert part.fp8_stream == unsafe { nil }
		assert part.allow_unscaled_fp8 == false
		assert part.use_native_fp8_gemm == false
		assert part.svdquant_group_size == 0
	}
}

fn test_resolve_clip_l_prefix_all_cases() {
	empty_te := gpu_weights.GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}

	// Explicit caller override wins over both use_bundled_te and te_weights contents.
	assert gpu_pipeline.resolve_clip_l_prefix('custom_clip', &empty_te, false) == 'custom_clip'
	assert gpu_pipeline.resolve_clip_l_prefix('custom_clip', &empty_te, true) == 'custom_clip'

	// Bundled TE in backbone_weights resolves to 'clip_l'.
	assert gpu_pipeline.resolve_clip_l_prefix('', &empty_te, true) == 'clip_l'

	// Split single-file: dense token_embedding moved into te_weights.
	mut te_dense_tok := gpu_weights.GpuModelWeights{
		arch:          .sdxl
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}
	te_dense_tok.dense_tensors['clip_l.text_model.embeddings.token_embedding.weight'] = make_split_test_buf('clip_l.text_model.embeddings.token_embedding.weight',
		u64(64))
	assert gpu_pipeline.resolve_clip_l_prefix('', &te_dense_tok, false) == 'clip_l'

	// Split single-file: non-embedding clip_l.* dense key in te_weights.
	mut te_dense_other := gpu_weights.GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}
	te_dense_other.dense_tensors['clip_l.text_model.final_layer_norm.weight'] = make_split_test_buf('clip_l.text_model.final_layer_norm.weight',
		u64(64))
	assert gpu_pipeline.resolve_clip_l_prefix('', &te_dense_other, false) == 'clip_l'

	// Split single-file: clip_l.* key present only in exl3_layers.
	mut te_exl3 := gpu_weights.GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}
	te_exl3.exl3_layers['clip_l.text_model.encoder.layers.0.self_attn.q_proj'] = make_split_test_exl3('clip_l.text_model.encoder.layers.0.self_attn.q_proj',
		u64(64))
	assert gpu_pipeline.resolve_clip_l_prefix('', &te_exl3, false) == 'clip_l'

	// Standalone unprefixed CLIP directory resolves to ''.
	mut te_standalone := gpu_weights.GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}
	te_standalone.dense_tensors['text_model.embeddings.token_embedding.weight'] = make_split_test_buf('text_model.embeddings.token_embedding.weight',
		u64(64))
	assert gpu_pipeline.resolve_clip_l_prefix('', &te_standalone, false) == ''

	// Empty / nil te_weights without bundling resolves to ''.
	assert gpu_pipeline.resolve_clip_l_prefix('', &empty_te, false) == ''
	assert gpu_pipeline.resolve_clip_l_prefix('', unsafe { nil }, false) == ''

	// Post-split integration: single-file SD1.5 bundle split yields use_bundled_te=false
	// while still resolving clip_l_pfx='clip_l'.
	mut src := gpu_weights.GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors: map[string]gpu_weights.GpuTensorBuf{}
	}
	src.dense_tensors['conv_in.weight'] = make_split_test_buf('conv_in.weight', u64(64))
	src.dense_tensors['clip_l.text_model.embeddings.token_embedding.weight'] = make_split_test_buf('clip_l.text_model.embeddings.token_embedding.weight',
		u64(64))
	src.dense_tensors['decoder.conv_in.weight'] = make_split_test_buf('decoder.conv_in.weight',
		u64(64))
	bb, te, _ := split_single_file_gpu_weights(mut src)
	has_bundled_te := 'clip_l.text_model.embeddings.token_embedding.weight' in bb.dense_tensors
	use_bundled_te := !gpu_pipeline.multi_has_weights(&te) && has_bundled_te
	assert !has_bundled_te
	assert !use_bundled_te
	assert gpu_pipeline.resolve_clip_l_prefix('', &te, use_bundled_te) == 'clip_l'
}

fn test_detach_runtime_stream_clears_matching_borrowed_streams() {
	dead_stream := cuda.Stream(unsafe { voidptr(u64(0xDEAD1)) })
	live_stream := cuda.Stream(unsafe { voidptr(u64(0xBEEF2)) })
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		lora_cache_bytes:       u64(1024 * 1024)
		controlnet_cache_bytes: u64(1024 * 1024)
	})
	eng.active_gpu_weights = &gpu_weights.GpuModelWeights{
		arch:       .sdxl
		fp8_stream: dead_stream
	}
	eng.gpu_lora_cache['l_dead'] = &gpu_weights.GpuModelWeights{
		arch:       .sdxl
		fp8_stream: dead_stream
	}
	eng.gpu_lora_cache['l_other'] = &gpu_weights.GpuModelWeights{
		arch:       .sdxl
		fp8_stream: live_stream
	}
	eng.gpu_controlnet_cache['c_dead'] = &gpu_weights.GpuModelWeights{
		arch:       .sdxl
		fp8_stream: dead_stream
	}
	eng.gpu_controlnet_cache['c_other'] = &gpu_weights.GpuModelWeights{
		arch:       .sdxl
		fp8_stream: live_stream
	}

	// Nil dead_stream is a safe no-op.
	detach_runtime_stream(mut eng, unsafe { nil })
	assert eng.active_gpu_weights.fp8_stream == dead_stream
	l_other_0 := eng.gpu_lora_cache['l_other'] or { panic('missing l_other') }
	assert l_other_0.fp8_stream == live_stream

	// Detaching dead_stream clears every matching borrowed reference while preserving live_stream.
	detach_runtime_stream(mut eng, dead_stream)
	assert eng.active_gpu_weights.fp8_stream == unsafe { nil }
	l_dead_1 := eng.gpu_lora_cache['l_dead'] or { panic('missing l_dead') }
	c_dead_1 := eng.gpu_controlnet_cache['c_dead'] or { panic('missing c_dead') }
	l_other_1 := eng.gpu_lora_cache['l_other'] or { panic('missing l_other') }
	c_other_1 := eng.gpu_controlnet_cache['c_other'] or { panic('missing c_other') }
	assert l_dead_1.fp8_stream == unsafe { nil }
	assert c_dead_1.fp8_stream == unsafe { nil }
	assert l_other_1.fp8_stream == live_stream
	assert c_other_1.fp8_stream == live_stream

	// Evicting detached cached adapters frees cleanly without dereferencing dead_stream.
	eng.evict_cached_adapter_by_id('l_dead', .lora)
	eng.evict_cached_adapter_by_id('c_dead', .controlnet)
	assert 'l_dead' !in eng.gpu_lora_cache
	assert 'c_dead' !in eng.gpu_controlnet_cache

	// Clean up test handles without invoking stream_synchronize on synthetic pointers.
	detach_runtime_stream(mut eng, live_stream)
	free_all_gpu_resources(mut eng)
}

fn test_touch_role_cache_fails_closed_when_missing_and_refreshes_new_file() {
	tmp := os.join_path(os.temp_dir(), 'esv_touch_role_${os.getpid()}')
	lora_dir := os.join_path(tmp, 'loras')
	cn_dir := os.join_path(tmp, 'controlnets')
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		lora_dir:       lora_dir
		controlnet_dir: cn_dir
	})
	mut lora_missing := false
	eng.touch_lora('does_not_exist') or {
		lora_missing = true
		assert err.msg().contains('not found')
	}
	assert lora_missing, 'touch_lora must fail closed when asset is absent after refresh'
	mut cn_missing := false
	eng.touch_controlnet('missing_cn') or {
		cn_missing = true
		assert err.msg().contains('not found')
	}
	assert cn_missing, 'touch_controlnet must fail closed when asset is absent after refresh'

	// Drop a valid LoRA on disk without calling refresh_assets manually; touch_lora refreshes and finds it.
	hdr_json := '{"transformer.blocks.0.attn.to_q.lora_A.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"transformer.blocks.0.attn.to_q.lora_B.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}}'
	hdr_bytes := hdr_json.bytes()
	mut raw := []u8{len: 8 + hdr_bytes.len + 16}
	hlen := u64(hdr_bytes.len)
	for i := 0; i < 8; i++ {
		raw[i] = u8((hlen >> (u64(i) * 8)) & 0xff)
	}
	for i, b in hdr_bytes {
		raw[8 + i] = b
	}
	os.write_file_array(os.join_path(lora_dir, 'fresh_lora.safetensors'), raw) or { panic(err) }
	eng.touch_lora('fresh_lora') or { panic('expected touch_lora to refresh and find fresh_lora: ${err}') }
	assert 'fresh_lora' in eng.lora_lru
}

fn create_sparse_test_file(path string, size_bytes i64) ! {
	mut f := os.create(path)!
	defer {
		f.close()
	}
	if size_bytes > 0 {
		f.seek(size_bytes - 1, .start)!
		f.write([u8(0)])!
	}
}

fn test_touch_role_cache_default_controlnet_budget_lru_and_oversized_fail_closed() {
	tmp := os.join_path(os.temp_dir(), 'esv_cn_budget_${os.getpid()}')
	cn_dir := os.join_path(tmp, 'controlnets')
	os.mkdir_all(cn_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	cn_real_sz := i64(2_755_341_352)
	cn_4g_sz := i64(4) * 1024 * 1024 * 1024
	cn_over_sz := i64(media.default_controlnet_cache_bytes) + 1

	create_sparse_test_file(os.join_path(cn_dir, 'cn_union_2_57g.safetensors'), cn_real_sz) or {
		panic(err)
	}
	create_sparse_test_file(os.join_path(cn_dir, 'cn_4g_a.safetensors'), cn_4g_sz) or { panic(err) }
	create_sparse_test_file(os.join_path(cn_dir, 'cn_4g_b.safetensors'), cn_4g_sz) or { panic(err) }
	create_sparse_test_file(os.join_path(cn_dir, 'cn_oversized.safetensors'), cn_over_sz) or {
		panic(err)
	}

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		controlnet_dir:         cn_dir
		lora_cache_bytes:       media.default_lora_cache_bytes
		controlnet_cache_bytes: media.default_controlnet_cache_bytes
	})
	_ = eng.refresh_assets() or { panic(err) }

	// 2,755,341,352-byte ControlNet and 4 GiB ControlNet both fit concurrently under the 8 GiB default budget.
	eng.touch_controlnet('cn_union_2_57g') or {
		panic('expected 2,755,341,352-byte ControlNet to be accepted: ${err}')
	}
	eng.touch_controlnet('cn_4g_a') or {
		panic('expected 4 GiB ControlNet to fit alongside 2.57 GiB ControlNet: ${err}')
	}
	st1 := eng.health_summary()
	assert st1.controlnet_cache_bytes == media.default_controlnet_cache_bytes
	assert st1.controlnet_resident_bytes == u64(cn_real_sz) + u64(cn_4g_sz)
	assert st1.evict_count == 0

	// Touching a second 4 GiB ControlNet evicts the oldest cached ControlNet (cn_union_2_57g) via LRU.
	eng.touch_controlnet('cn_4g_b') or {
		panic('expected LRU eviction to allow second 4 GiB ControlNet: ${err}')
	}
	st2 := eng.health_summary()
	assert st2.controlnet_resident_bytes == u64(cn_4g_sz) * 2
	assert st2.evict_count == 1
	assert 'cn_union_2_57g' !in eng.controlnet_lru
	assert 'cn_4g_a' in eng.controlnet_lru && 'cn_4g_b' in eng.controlnet_lru

	// Genuinely oversized ControlNet (> 8 GiB) still fails closed cleanly.
	mut failed_closed := false
	eng.touch_controlnet('cn_oversized') or {
		failed_closed = true
		assert err.msg().contains('exceeds role cache budget')
	}
	assert failed_closed, 'oversized ControlNet exceeding role cache budget must fail closed'
}

@[heap]
struct StageBlendTrace {
mut:
	calls        int
	stage_widths []int
	first_lats   map[int][]f32
	last_decoded []f32
}

struct StageBlendTestTE {
	hidden int = 4
}

fn (t StageBlendTestTE) encode_prompt(prompt string, negative_prompt string, embeddings []core.EmbeddingUnit) !([]f32, []f32, int) {
	c_val := f32((prompt.len + embeddings.len) % 17) / f32(17.0)
	u_val := f32(negative_prompt.len % 11) / f32(11.0)
	return []f32{len: t.hidden, init: c_val}, []f32{len: t.hidden, init: u_val}, 1
}

fn (t StageBlendTestTE) hidden_size() int {
	return t.hidden
}

struct StageBlendTestBackbone {
	kind  core.DiffusionArch
	trace &StageBlendTrace
}

fn (b StageBlendTestBackbone) predict(latent []f32, sigma f32, cond []f32, cond_len int, width int, height int, controls [][]f32) ![]f32 {
	mut tr := unsafe { b.trace }
	if sigma >= 0.0 && cond_len >= 0 && height > 0 && controls.len >= 0 && cond.len >= 0 {
		tr.calls++
		tr.stage_widths << width
		if width !in tr.first_lats {
			tr.first_lats[width] = latent.clone()
		}
	}
	return []f32{len: latent.len}
}

fn (b StageBlendTestBackbone) arch() core.DiffusionArch {
	return b.kind
}

struct StageBlendTestVae {
	factor int = 8
	trace  &StageBlendTrace
}

fn (v StageBlendTestVae) encode(pixels []u8, width int, height int, channels int) !([]f32, int, int) {
	lw := width / v.factor
	lh := height / v.factor
	return []f32{len: lw * lh * channels, init: f32(pixels.len % 7) / f32(7.0)}, lw, lh
}

fn (v StageBlendTestVae) decode(latent []f32, latent_w int, latent_h int, output_channels int) ![]u8 {
	mut tr := unsafe { v.trace }
	tr.last_decoded = latent.clone()
	w := latent_w * v.factor
	h := latent_h * v.factor
	return []u8{len: w * h * output_channels, init: 128}
}

fn (v StageBlendTestVae) spatial_factor() int {
	return v.factor
}

fn test_multistage_prev_lat_blend_matches_and_skips_on_size_mismatch() {
	seed := i64(77)
	// Case 1: Matching latent length (64x64 -> 64x64, lat_len=256) blends prev_lat with stage-1 noise.
	mut tr_eq := &StageBlendTrace{}
	mut eng_eq := new_diffusion_engine(DiffusionEngineConfig{})
	eng_eq.register_pipeline_components('blend_eq', .sdxl, StageBlendTestTE{}, StageBlendTestBackbone{
		kind:  .sdxl
		trace: tr_eq
	}, StageBlendTestVae{
		factor: 8
		trace:  tr_eq
	})!
	be_eq := eng_eq.backends_by_model['blend_eq'] or { panic('missing blend_eq backend') }
	plan_eq := core.WorkflowPlan{
		model:         'blend_eq'
		arch:          .sdxl
		prompt:        'blend match'
		output_format: .png
		stages:        [
			core.WorkflowStage{
				kind:      .txt2img
				width:     64
				height:    64
				steps:     2
				cfg_scale: 1.0
				denoise:   1.0
				sampler:   .euler
				scheduler: .flow_match
			},
			core.WorkflowStage{
				kind:      .hires_refine
				width:     64
				height:    64
				steps:     4
				cfg_scale: 1.0
				denoise:   0.5
				sampler:   .euler
				scheduler: .flow_match
			},
		]
	}
	no_px := ?core.DecodedPixels(none)
	_ = be_eq.generate_fn(plan_eq, seed, no_px, no_px, []core.EncodedImage{}, 1.0, 0)!
	// With zero-velocity backbone, stage 0 preserves its initial noise and stage 1 runs steps 2..3 (2 calls).
	assert tr_eq.calls == 4, 'expected 2+2 predict calls when prev_lat.len == lat_len, got ${tr_eq.calls}'
	assert tr_eq.stage_widths == [64, 64, 64, 64]
	assert tr_eq.last_decoded.len == 256
	prev_lat := core.philox_randn_f32(u64(seed), 256)
	noise1 := core.philox_randn_f32(u64(seed + 1), 256)
	sigmas1 := core.build_sigmas(.flow_match, 4, 64)!
	s0 := f32(sigmas1[2])
	assert s0 > 0.0 && s0 < 1.0
	mut max_blend_err := f64(0.0)
	mut max_diff_noise := f64(0.0)
	for i := 0; i < 256; i++ {
		exp := prev_lat[i] * (f32(1.0) - s0) + noise1[i] * s0
		be := math.abs(f64(tr_eq.last_decoded[i] - exp))
		if be > max_blend_err {
			max_blend_err = be
		}
		dn := math.abs(f64(tr_eq.last_decoded[i] - noise1[i]))
		if dn > max_diff_noise {
			max_diff_noise = dn
		}
	}
	assert max_blend_err < 1e-5, 'blended stage-1 latent mismatch: max_err=${max_blend_err}'
	assert max_diff_noise > 1e-2, 'stage-1 latent must differ from unblended noise'

	// Case 2: Mismatched latent length (64x64 -> 128x128, 256 != 1024) skips blend and never indexes prev_lat.
	mut tr_ne := &StageBlendTrace{}
	mut eng_ne := new_diffusion_engine(DiffusionEngineConfig{})
	eng_ne.register_pipeline_components('blend_ne', .sdxl, StageBlendTestTE{}, StageBlendTestBackbone{
		kind:  .sdxl
		trace: tr_ne
	}, StageBlendTestVae{
		factor: 8
		trace:  tr_ne
	})!
	be_ne := eng_ne.backends_by_model['blend_ne'] or { panic('missing blend_ne backend') }
	plan_ne := core.WorkflowPlan{
		model:         'blend_ne'
		arch:          .sdxl
		prompt:        'blend mismatch'
		output_format: .png
		stages:        [
			core.WorkflowStage{
				kind:      .txt2img
				width:     64
				height:    64
				steps:     2
				cfg_scale: 1.0
				denoise:   1.0
				sampler:   .euler
				scheduler: .flow_match
			},
			core.WorkflowStage{
				kind:      .hires_refine
				width:     128
				height:    128
				steps:     4
				cfg_scale: 1.0
				denoise:   0.5
				sampler:   .euler
				scheduler: .flow_match
			},
		]
	}
	_ = be_ne.generate_fn(plan_ne, seed, no_px, no_px, []core.EncodedImage{}, 1.0, 0)!
	assert tr_ne.calls == 6, 'expected 2+4 predict calls when prev_lat.len != lat_len, got ${tr_ne.calls}'
	assert tr_ne.stage_widths == [64, 64, 128, 128, 128, 128]
	noise1_big := core.philox_randn_f32(u64(seed + 1), 1024)
	s1_first_big := tr_ne.first_lats[128] or { panic('missing stage-1 128px trace') }
	assert s1_first_big.len == 1024
	for i := 0; i < 1024; i++ {
		assert s1_first_big[i] == noise1_big[i], 'mismatched stage-1 must start from unblended noise at i=${i}'
	}

	// Case 3: Shrinking latent length (128x128 -> 64x64, 1024 != 256) skips blend and starts from unblended noise.
	mut tr_gt := &StageBlendTrace{}
	mut eng_gt := new_diffusion_engine(DiffusionEngineConfig{})
	eng_gt.register_pipeline_components('blend_gt', .sdxl, StageBlendTestTE{}, StageBlendTestBackbone{
		kind:  .sdxl
		trace: tr_gt
	}, StageBlendTestVae{
		factor: 8
		trace:  tr_gt
	})!
	be_gt := eng_gt.backends_by_model['blend_gt'] or { panic('missing blend_gt backend') }
	plan_gt := core.WorkflowPlan{
		model:         'blend_gt'
		arch:          .sdxl
		prompt:        'blend shrink mismatch'
		output_format: .png
		stages:        [
			core.WorkflowStage{
				kind:      .txt2img
				width:     128
				height:    128
				steps:     2
				cfg_scale: 1.0
				denoise:   1.0
				sampler:   .euler
				scheduler: .flow_match
			},
			core.WorkflowStage{
				kind:      .hires_refine
				width:     64
				height:    64
				steps:     4
				cfg_scale: 1.0
				denoise:   0.5
				sampler:   .euler
				scheduler: .flow_match
			},
		]
	}
	_ = be_gt.generate_fn(plan_gt, seed, no_px, no_px, []core.EncodedImage{}, 1.0, 0)!
	assert tr_gt.calls == 6, 'expected 2+4 predict calls when prev_lat.len > lat_len, got ${tr_gt.calls}'
	assert tr_gt.stage_widths == [128, 128, 64, 64, 64, 64]
	s1_first_small := tr_gt.first_lats[64] or { panic('missing stage-1 64px trace') }
	assert s1_first_small.len == 256
	for i := 0; i < 256; i++ {
		assert s1_first_small[i] == noise1[i], 'shrinking mismatched stage-1 must start from unblended noise at i=${i}'
	}
}

// Test: test_inpaint_full_res_feathered_paste_avoids_fill_halo
// Purpose: Verify inpaint_full_res with non-original inpaint_fill and mask_feather > 0
// blends rim pixels against un-filled init_px using processed_mask instead of binarizing.
fn test_inpaint_full_res_feathered_paste_avoids_fill_halo() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        '/tmp/nonexistent_halo_models'
		vram_budget_bytes: u64(512) * u64(1024) * u64(1024)
	})
	eng.register_backend('halo_probe', RegisteredBackend{
		name:        'halo_probe'
		arch:        .qwen_image_21
		generate_fn: fn (_ core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, _ ?core.DecodedPixels, _ []core.EncodedImage, _ f32, _ int) !core.EncodedImage {
			init_px := init_image or { return error('missing init_px') }
			// Emit pure red (255, 0, 0) everywhere inside the crop.
			mut out := []u8{len: init_px.width * init_px.height * 3}
			for i := 0; i < init_px.width * init_px.height; i++ {
				out[i * 3] = 255
			}
			return imaging.encode_image(out, init_px.width, init_px.height, 3, .png, 90, seed)
		}
	})!
	w := 128
	h := 128
	// Source is pure blue (0, 0, 255).
	mut src := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		src[i * 3 + 2] = 255
	}
	// Small center mask so inpaint_full_res crop is strictly smaller than 128x128.
	mut m := []u8{len: w * h * 3}
	for y := 48; y < 80; y++ {
		for x := 48; x < 80; x++ {
			off := (y * w + x) * 3
			m[off] = 255
			m[off + 1] = 255
			m[off + 2] = 255
		}
	}
	img_b64 := base64.encode(imaging.encode_png(src, w, h, 3) or { panic(err) })
	mask_b64 := base64.encode(imaging.encode_png(m, w, h, 3) or { panic(err) })
	res := eng.edit(core.ImageEditRequest{
		base:                     core.ImageGenRequest{
			model:  'halo_probe'
			prompt: 'feather rim check'
			width:  w
			height: h
			steps:  2
		}
		image_b64:                img_b64
		mask_b64:                 mask_b64
		inpaint_fill:             .latent_noise
		inpaint_full_res:         true
		inpaint_full_res_padding: 16
		mask_feather:             8
		strength:                 0.8
	})!
	dec := imaging.decode_image(res.images[0].data) or { panic(err) }
	raw_m := imaging.decode_image(base64.decode(mask_b64)) or { panic(err) }
	proc_m := imaging.process_inpaint_mask(&raw_m, 0, 8, false)!
	gray := imaging.mask_extract_gray(&proc_m)
	mut checked_rim := 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			mv := gray[y * w + x]
			if mv > 40 && mv < 215 {
				off := (y * w + x) * 3
				alpha := f32(mv) / f32(255.0)
				exp_r := int(alpha * 255.0)
				exp_b := int((f32(1.0) - alpha) * 255.0)
				assert int(dec.pixels[off]) >= exp_r - 2 && int(dec.pixels[off]) <= exp_r + 2
				assert dec.pixels[off + 1] <= 1
				assert int(dec.pixels[off + 2]) >= exp_b - 2 && int(dec.pixels[off + 2]) <= exp_b + 2
				checked_rim++
			}
		}
	}
	assert checked_rim > 0, 'expected feathered rim pixels to verify'
}
