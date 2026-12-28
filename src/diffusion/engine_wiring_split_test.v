// Scope: CPU-safe unit tests for single-file GPU weight splitting, flag propagation,
//        and CLIP-L key prefix resolution after splitting.
// Targets: classify_loaded_single_file_key, split_single_file_gpu_weights,
//          resolve_clip_l_prefix, has_clip_l_prefix.
// Invariants: Canonicalized TE/VAE keys partition cleanly with runtime flags preserved;
//             src is detached; clip_l prefix resolves post-split for dense and EXL3 TE.
module diffusion

import cuda
import media
import os

fn make_split_test_buf(name string, bytes u64) GpuTensorBuf {
	return GpuTensorBuf{
		name:  name
		bytes: bytes
		dtype: 'BF16'
		shape: [i64(bytes / 2)]
	}
}

fn make_split_test_exl3(name string, bytes u64) GpuExl3Layer {
	return GpuExl3Layer{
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

	mut src := GpuModelWeights{
		arch:             .sdxl
		exl3_layers:      map[string]GpuExl3Layer{}
		dense_tensors:    map[string]GpuTensorBuf{}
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

	free_gpu_weights(mut src)
	free_gpu_weights(mut bb)
	free_gpu_weights(mut te)
	free_gpu_weights(mut vae)
}

fn test_split_single_file_gpu_weights_propagates_runtime_flags() {
	fake_stream := cuda.Stream(unsafe { voidptr(u64(0x1234)) })
	mut src := GpuModelWeights{
		arch:                .sd15
		exl3_layers:         map[string]GpuExl3Layer{}
		dense_tensors:       map[string]GpuTensorBuf{}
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
	mut src_def := GpuModelWeights{
		arch:          .sdxl
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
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
	empty_te := GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
	}

	// Explicit caller override wins over both use_bundled_te and te_weights contents.
	assert resolve_clip_l_prefix('custom_clip', &empty_te, false) == 'custom_clip'
	assert resolve_clip_l_prefix('custom_clip', &empty_te, true) == 'custom_clip'

	// Bundled TE in backbone_weights resolves to 'clip_l'.
	assert resolve_clip_l_prefix('', &empty_te, true) == 'clip_l'

	// Split single-file: dense token_embedding moved into te_weights.
	mut te_dense_tok := GpuModelWeights{
		arch:          .sdxl
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
	}
	te_dense_tok.dense_tensors['clip_l.text_model.embeddings.token_embedding.weight'] = make_split_test_buf('clip_l.text_model.embeddings.token_embedding.weight',
		u64(64))
	assert resolve_clip_l_prefix('', &te_dense_tok, false) == 'clip_l'

	// Split single-file: non-embedding clip_l.* dense key in te_weights.
	mut te_dense_other := GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
	}
	te_dense_other.dense_tensors['clip_l.text_model.final_layer_norm.weight'] = make_split_test_buf('clip_l.text_model.final_layer_norm.weight',
		u64(64))
	assert resolve_clip_l_prefix('', &te_dense_other, false) == 'clip_l'

	// Split single-file: clip_l.* key present only in exl3_layers.
	mut te_exl3 := GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
	}
	te_exl3.exl3_layers['clip_l.text_model.encoder.layers.0.self_attn.q_proj'] = make_split_test_exl3('clip_l.text_model.encoder.layers.0.self_attn.q_proj',
		u64(64))
	assert resolve_clip_l_prefix('', &te_exl3, false) == 'clip_l'

	// Standalone unprefixed CLIP directory resolves to ''.
	mut te_standalone := GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
	}
	te_standalone.dense_tensors['text_model.embeddings.token_embedding.weight'] = make_split_test_buf('text_model.embeddings.token_embedding.weight',
		u64(64))
	assert resolve_clip_l_prefix('', &te_standalone, false) == ''

	// Empty / nil te_weights without bundling resolves to ''.
	assert resolve_clip_l_prefix('', &empty_te, false) == ''
	assert resolve_clip_l_prefix('', unsafe { nil }, false) == ''

	// Post-split integration: single-file SD1.5 bundle split yields use_bundled_te=false
	// while still resolving clip_l_pfx='clip_l'.
	mut src := GpuModelWeights{
		arch:          .sd15
		exl3_layers:   map[string]GpuExl3Layer{}
		dense_tensors: map[string]GpuTensorBuf{}
	}
	src.dense_tensors['conv_in.weight'] = make_split_test_buf('conv_in.weight', u64(64))
	src.dense_tensors['clip_l.text_model.embeddings.token_embedding.weight'] = make_split_test_buf('clip_l.text_model.embeddings.token_embedding.weight',
		u64(64))
	src.dense_tensors['decoder.conv_in.weight'] = make_split_test_buf('decoder.conv_in.weight',
		u64(64))
	bb, te, _ := split_single_file_gpu_weights(mut src)
	has_bundled_te := 'clip_l.text_model.embeddings.token_embedding.weight' in bb.dense_tensors
	use_bundled_te := !multi_has_weights(&te) && has_bundled_te
	assert !has_bundled_te
	assert !use_bundled_te
	assert resolve_clip_l_prefix('', &te, use_bundled_te) == 'clip_l'
}

fn test_detach_runtime_stream_clears_matching_borrowed_streams() {
	dead_stream := cuda.Stream(unsafe { voidptr(u64(0xDEAD1)) })
	live_stream := cuda.Stream(unsafe { voidptr(u64(0xBEEF2)) })
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		lora_cache_bytes:       u64(1024 * 1024)
		controlnet_cache_bytes: u64(1024 * 1024)
	})
	eng.active_gpu_weights = &GpuModelWeights{
		arch:       .sdxl
		fp8_stream: dead_stream
	}
	eng.gpu_lora_cache['l_dead'] = &GpuModelWeights{
		arch:       .sdxl
		fp8_stream: dead_stream
	}
	eng.gpu_lora_cache['l_other'] = &GpuModelWeights{
		arch:       .sdxl
		fp8_stream: live_stream
	}
	eng.gpu_controlnet_cache['c_dead'] = &GpuModelWeights{
		arch:       .sdxl
		fp8_stream: dead_stream
	}
	eng.gpu_controlnet_cache['c_other'] = &GpuModelWeights{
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
