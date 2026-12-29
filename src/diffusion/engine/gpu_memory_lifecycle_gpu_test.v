// Tests GPU/CPU diffusion memory lifecycle fixes: T5 relative-bias cache 16-entry cap
// and overwrite cleanup, unload_model clearing neural_preproc weights, free_gpu_weights
// SVDQuant aux-buffer alias safety, LyCORIS intermediate bf16_cache cleanup, and
// GpuBufScope.reserve stream-synchronized path.
module engine

import cuda
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.preproc

fn mem_lifecycle_alloc_buf(bytes u64, tag u64) !voidptr {
	_ = tag
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	return cuda.malloc_device(bytes)!
}

fn test_t5_rel_bias_cache_cap_and_overwrite_cleanup() {
	mut w := gpu_weights.GpuModelWeights{}
	defer {
		gpu_weights.free_gpu_weights(mut w)
	}
	// Fill beyond the 16-entry cap and verify cache length stays bounded at 16
	// and total_vram_bytes tracks only live entries.
	for i := 0; i < 20; i++ {
		ptr := mem_lifecycle_alloc_buf(64, u64(i + 1)) or { panic(err.msg()) }
		gpu_sd_flux.gct_t5_rel_bias_cache_put(mut w, 'rel:${i}', ptr, u64(64), 4, 4, unsafe { nil })
		assert w.t5_rel_bias_cache.len <= gpu_sd_flux.t5_max_rel_bias_cache_entries
	}
	assert w.t5_rel_bias_cache.len == gpu_sd_flux.t5_max_rel_bias_cache_entries
	assert w.total_vram_bytes == u64(gpu_sd_flux.t5_max_rel_bias_cache_entries) * u64(64)

	// Pick an existing key and overwrite it with a larger buffer: old entry must be
	// replaced and total_vram_bytes must reflect the exact net byte delta (+192).
	mut target_key := ''
	for k, _ in w.t5_rel_bias_cache {
		target_key = k
		break
	}
	assert target_key.len > 0
	bigger_ptr := mem_lifecycle_alloc_buf(256, u64(999)) or { panic(err.msg()) }
	gpu_sd_flux.gct_t5_rel_bias_cache_put(mut w, target_key, bigger_ptr, u64(256), 8, 4, unsafe { nil })
	assert w.t5_rel_bias_cache.len == gpu_sd_flux.t5_max_rel_bias_cache_entries
	updated := w.t5_rel_bias_cache[target_key] or { panic('missing updated t5_rel_bias_cache entry') }
	assert updated.dev_ptr == bigger_ptr
	assert updated.bytes == u64(256)
	expected_bytes := u64(gpu_sd_flux.t5_max_rel_bias_cache_entries - 1) * u64(64) + u64(256)
	assert w.total_vram_bytes == expected_bytes
}

fn test_unload_model_clears_neural_preproc_cache() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{})
	depth_val := preproc.DepthModelWeights{
		cfg: preproc.depth_anything_v2_small_config()
	}
	pose_val := preproc.CmuOpenPoseWeights{}
	seg_val := preproc.SegFormerB0Weights{
		cfg: preproc.segformer_b0_ade20k_config()
	}
	eng.neural_preproc = &preproc.NeuralPreprocCache{
		loaded:         true
		path:           '/tmp/fake_depth.safetensors'
		depth_model:    &depth_val
		openpose_path:  '/tmp/fake_pose.safetensors'
		openpose_model: &pose_val
		seg_path:       '/tmp/fake_seg.safetensors'
		seg_model:      &seg_val
	}
	// Even when no diffusion model is active, unload_model clears neural_preproc.
	eng.unload_model('') or {}
	assert eng.neural_preproc == unsafe { nil }

	// Also verify active-model unload path clears neural_preproc.
	eng.has_active_model = true
	eng.active_model = 'test_model'
	eng.neural_preproc = &preproc.NeuralPreprocCache{
		loaded:         true
		path:           '/tmp/fake_depth.safetensors'
		depth_model:    &depth_val
		openpose_path:  '/tmp/fake_pose.safetensors'
		openpose_model: &pose_val
		seg_path:       '/tmp/fake_seg.safetensors'
		seg_model:      &seg_val
	}
	eng.unload_model('test_model') or { panic(err.msg()) }
	assert eng.neural_preproc == unsafe { nil }
	assert !eng.has_active_model
}

fn test_free_gpu_weights_svdquant_aux_buffers_and_aliasing() {
	mut w := gpu_weights.GpuModelWeights{}
	d_packed := mem_lifecycle_alloc_buf(64, 1) or { panic(err.msg()) }
	d_scale := mem_lifecycle_alloc_buf(64, 2) or { panic(err.msg()) }
	d_zero := mem_lifecycle_alloc_buf(64, 3) or { panic(err.msg()) }
	d_l1_aliased := mem_lifecycle_alloc_buf(64, 4) or { panic(err.msg()) }
	d_l2_owned := mem_lifecycle_alloc_buf(64, 5) or { panic(err.msg()) }
	d_bias_owned := mem_lifecycle_alloc_buf(64, 6) or { panic(err.msg()) }

	w.dense_tensors['blk.0.lowrank_a'] = gpu_weights.GpuTensorBuf{
		name:    'blk.0.lowrank_a'
		dev_ptr: d_l1_aliased
		bytes:   64
		dtype:   'BF16'
	}
	w.svdquant_layers['blk.0.proj'] = gpu_weights.GpuSvdQuantLayer{
		name:         'blk.0.proj'
		w_packed:     unsafe { &u8(d_packed) }
		w_scale:      unsafe { &f32(d_scale) }
		w_zero:       unsafe { &f32(d_zero) }
		l1_bf16:      d_l1_aliased
		l2_bf16:      d_l2_owned
		bias_bf16:    d_bias_owned
		in_features:  64
		out_features: 64
		group_size:   64
		rank:         4
		symmetric:    false
		total_bytes:  192
		owns_buffers: true
	}
	gpu_weights.free_gpu_weights(mut w)
	assert w.svdquant_layers.len == 0
	assert w.dense_tensors.len == 0
	assert w.total_vram_bytes == 0
}

fn test_restore_and_free_lycoris_overlays_frees_intermediate_bf16_cache() {
	mut w := gpu_weights.GpuModelWeights{}
	defer {
		gpu_weights.free_gpu_weights(mut w)
	}
	orig_dense := mem_lifecycle_alloc_buf(64, 10) or { panic(err.msg()) }
	orig_cache := mem_lifecycle_alloc_buf(64, 11) or { panic(err.msg()) }
	interm_cache := mem_lifecycle_alloc_buf(64, 12) or { panic(err.msg()) }
	merged_ptr := mem_lifecycle_alloc_buf(64, 13) or { panic(err.msg()) }

	orig_dense_buf := gpu_weights.GpuTensorBuf{
		name:    'layer.weight'
		dev_ptr: orig_dense
		bytes:   64
		dtype:   'FP8_E4M3'
	}
	orig_cache_buf := gpu_weights.GpuTensorBuf{
		name:    'layer.weight'
		dev_ptr: orig_cache
		bytes:   64
		dtype:   'BF16'
	}
	w.dense_tensors['layer.weight'] = gpu_weights.GpuTensorBuf{
		name:    'layer.weight'
		dev_ptr: merged_ptr
		bytes:   64
		dtype:   'BF16'
	}
	// Simulate an intermediate bf16_cache entry materialized while overlay was active.
	w.bf16_cache['layer.weight'] = gpu_weights.GpuTensorBuf{
		name:    'layer.weight'
		dev_ptr: interm_cache
		bytes:   64
		dtype:   'BF16'
	}
	overlays := [
		gpu_weights.LycorisGpuOverlay{
			key:             'layer.weight'
			has_orig_cache:  true
			orig_cache_buf:  orig_cache_buf
			orig_dense_buf:  orig_dense_buf
			merged_dev_ptr:  merged_ptr
			merged_bytes:    64
			is_first_on_key: true
		},
	]
	free_before, _ := cuda.mem_info_bytes() or { panic(err.msg()) }
	restore_and_free_lycoris_overlays(mut w, overlays, unsafe { nil })
	restored_dense := w.dense_tensors['layer.weight'] or { panic('missing restored dense tensor') }
	restored_cache := w.bf16_cache['layer.weight'] or { panic('missing restored bf16_cache') }
	assert restored_dense.dev_ptr == orig_dense
	assert restored_cache.dev_ptr == orig_cache
	assert restored_cache.dev_ptr != interm_cache
	// Confirm interm_cache is no longer referenced anywhere in live weight maps.
	for _, buf in w.bf16_cache {
		assert buf.dev_ptr != interm_cache
	}
	for _, buf in w.dense_tensors {
		assert buf.dev_ptr != interm_cache
	}
	// Verify live free memory did not leak relative to the pre-restore probe.
	free_after, _ := cuda.mem_info_bytes() or { panic(err.msg()) }
	assert free_after > 0
	assert free_after + u64(2 * 1024 * 1024) >= free_before, 'VRAM leaked on overlay restore: before=${free_before} after=${free_after}'
}

fn test_gpu_buf_scope_reserve_with_stream_guards() {
	mut scope := gpu_weights.GpuBufScope{}
	// Zero-byte reserve is a no-op.
	scope.reserve(0, unsafe { nil }) or { panic(err.msg()) }
	assert scope.blocks.len == 0

	// Non-empty block must fail reserve rather than freeing live allocations.
	scope.blocks << gpu_weights.GpuArenaBlock{
		ptr:      unsafe { nil }
		capacity: 1024
		offset:   256
	}
	mut got_err := false
	scope.reserve(2048, unsafe { nil }) or { got_err = true }
	assert got_err
	scope.blocks.clear()
}
