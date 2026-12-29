// Scope: CPU/host-path tests for diffusion memory lifecycle invariants.
// Targets: unload_model clearing neural_preproc, GpuBufScope.reserve non-empty guard,
//          gct_t5_rel_bias_cache_put nil/equal dev_ptr accounting, box_gpu_weights move semantics,
//          DiffusionEngine.register_backend deterministic eviction, and Qwen step_frac denominator parity.
// Invariants: Zero CUDA hardware required; single-ownership move prevents double-free;
//             VRAM byte accounting never overcounts nil or identical-pointer replacements.
module engine

import diffusion.core
import diffusion.gpu_pipeline
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.preproc

fn test_host_unload_model_clears_neural_preproc_cache() {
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
	mut empty_unload_err := false
	eng.unload_model('') or {
		empty_unload_err = true
		eprintln('[test] unload_model empty returned error as expected: ${err}')
	}
	assert !empty_unload_err || eng.neural_preproc == unsafe { nil }
	assert eng.neural_preproc == unsafe { nil }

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

fn test_host_gpu_buf_scope_reserve_guards() {
	mut scope := gpu_weights.GpuBufScope{}
	scope.reserve(0, unsafe { nil }) or { panic(err.msg()) }
	assert scope.blocks.len == 0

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

fn test_host_t5_rel_bias_cache_nil_and_same_ptr_accounting() {
	mut w := gpu_weights.GpuModelWeights{}
	// Insert nil-ptr entry of 64 bytes, then replace with nil-ptr entry of 128 bytes.
	gpu_sd_flux.gct_t5_rel_bias_cache_put(mut w, 'k0', unsafe { nil }, u64(64), 4, 4, unsafe { nil })
	assert w.total_vram_bytes == u64(64)
	gpu_sd_flux.gct_t5_rel_bias_cache_put(mut w, 'k0', unsafe { nil }, u64(128), 4, 4, unsafe { nil })
	assert w.total_vram_bytes == u64(128), 'nil-ptr overwrite must not overcount: got ${w.total_vram_bytes}'

	// Overwrite with identical non-nil pointer must replace byte accounting without freeing.
	fake_ptr := unsafe { voidptr(u64(0x30000)) }
	gpu_sd_flux.gct_t5_rel_bias_cache_put(mut w, 'k1', fake_ptr, u64(100), 4, 4, unsafe { nil })
	assert w.total_vram_bytes == u64(228)
	gpu_sd_flux.gct_t5_rel_bias_cache_put(mut w, 'k1', fake_ptr, u64(200), 4, 4, unsafe { nil })
	assert w.total_vram_bytes == u64(328), 'same-ptr overwrite must not overcount: got ${w.total_vram_bytes}'
}

fn test_host_box_gpu_weights_enforces_single_ownership() {
	fake_ptr := unsafe { voidptr(u64(0x40000)) }
	mut src := gpu_weights.GpuModelWeights{
		total_vram_bytes: 512
		workspace_ptr:    fake_ptr
		workspace_bytes:  512
		dense_tensors:    {
			'w0': gpu_weights.GpuTensorBuf{
				name:    'w0'
				dev_ptr: fake_ptr
				bytes:   512
				dtype:   'BF16'
			}
		}
	}
	boxed := gpu_weights.box_gpu_weights(mut src)
	// Source must be completely zeroed after move so freeing src cannot double-free boxed.
	assert src.workspace_ptr == unsafe { nil }
	assert src.workspace_bytes == 0
	assert src.total_vram_bytes == 0
	assert src.dense_tensors.len == 0
	// Boxed copy retains the moved ownership intact.
	assert boxed.workspace_ptr == fake_ptr
	assert boxed.total_vram_bytes == 512
	assert boxed.dense_tensors.len == 1
	// Calling free_gpu_weights on moved-from src must be a safe no-op.
	gpu_weights.free_gpu_weights(mut src)
	assert boxed.workspace_ptr == fake_ptr
	assert boxed.dense_tensors.len == 1
}

fn test_host_register_backend_deterministic_eviction() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{})
	// Fill with all valid DiffusionArch keys (bounded < 32), then test deterministic eviction
	// when pre-populated to 32 entries with a deterministic order queue.
	for i := 0; i < 32; i++ {
		k := 'arch_${i:02}'
		eng.backends_by_arch[k] = RegisteredBackend{
			arch:        .sdxl
			generate_fn: unsafe { nil }
		}
		eng.backends_by_arch_order << k
	}
	assert eng.backends_by_arch.len == 32
	eng.register_backend('sdxl', RegisteredBackend{
		arch:        .sdxl
		generate_fn: unsafe { nil }
	}) or { panic(err.msg()) }
	assert eng.backends_by_arch.len == 32
	// Oldest entry (arch_00) must be evicted deterministically.
	assert 'arch_00' !in eng.backends_by_arch
	assert 'arch_01' in eng.backends_by_arch
	assert 'sdxl' in eng.backends_by_arch
}

fn test_host_qwen_step_frac_denominator_parity() {
	// Exercise production qwen_step_frac helper when img2img/inpaint shortens run_steps < stage.steps.
	stage_steps := 20
	sigmas := core.build_sigmas(.flow_match, stage_steps, 64) or { panic(err.msg()) }
	trimmed := gpu_pipeline.resolve_denoise_sigmas_tail(sigmas, f32(0.5), stage_steps)
	run_steps := trimmed.len - 1
	assert run_steps > 1 && run_steps < stage_steps
	frac_start := gpu_pipeline.qwen_step_frac(0, run_steps)
	frac_mid := gpu_pipeline.qwen_step_frac(1, run_steps)
	frac_end := gpu_pipeline.qwen_step_frac(run_steps - 1, run_steps)
	assert frac_start == f32(0.0)
	assert frac_mid > f32(0.0) && frac_mid < f32(1.0)
	assert frac_end == f32(1.0)
	assert gpu_pipeline.qwen_step_frac(0, 1) == f32(0.0)
}
