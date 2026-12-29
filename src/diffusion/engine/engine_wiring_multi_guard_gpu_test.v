// Scope: behavioral coverage of the wired multi-architecture GPU backend guard
//        in wire_model_runtime_backend's registered generate_fn (engine_wiring.v).
// Targets: the active_multi_rt != nil entry guard must forward to the loaded
//          GpuMultiArchRuntime instead of failing closed as "not loaded".
// Invariants: a registered multi-arch backend with a live runtime enters the
//             real runtime path (reaching generate_gpu_full validation) and never
//             reports the runtime-not-loaded error while active_multi_rt is set.
// vtest vflags: -d cuda
module engine

import cuda
import os
import diffusion.core

fn write_wiring_guard_empty_safetensors(path string) {
	os.mkdir_all(os.dir(path)) or { panic(err) }
	// Valid zero-tensor safetensors container: 8-byte LE header length 2 + "{}".
	mut buf := []u8{len: 10}
	buf[0] = 2
	buf[8] = `{`
	buf[9] = `}`
	os.write_file_array(path, buf) or { panic(err) }
}

fn test_wire_model_runtime_backend_multi_runtime_guard_reaches_real_runtime() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for engine_wiring -d cuda test'
	root := os.join_path(os.temp_dir(), 'esv_wire_multi_guard_${os.getpid()}')
	os.rmdir_all(root) or {}
	defer {
		os.rmdir_all(root) or {}
	}
	model_dir := os.join_path(root, 'sd15_guard_probe')
	write_wiring_guard_empty_safetensors(os.join_path(model_dir, 'transformer', 'model.safetensors'))
	write_wiring_guard_empty_safetensors(os.join_path(model_dir, 'text_encoder', 'model.safetensors'))
	os.write_file(os.join_path(model_dir, 'text_encoder', 'config.json'), '{"model_type":"clip"}') or {
		panic(err)
	}
	os.mkdir_all(os.join_path(model_dir, 'vae')) or { panic(err) }

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		vram_budget_bytes: 1024 * 1024
	})
	wire_model_runtime_backend(mut eng, 'wire_guard_probe', .sd15, model_dir) or {
		panic('wire_model_runtime_backend failed: ${err}')
	}
	assert eng.active_multi_rt != unsafe { nil }
	assert eng.active_gpu_backend_model == 'wire_guard_probe'
	backend := eng.backends_by_model['wire_guard_probe'] or {
		panic('wire_guard_probe backend not registered')
	}
	assert backend.arch == .sd15
	no_px := ?core.DecodedPixels(none)
	mut failed := false
	mut got_err := ''
	_ = backend.generate_fn(core.WorkflowPlan{}, 1, no_px, no_px, []core.EncodedImage{}, f32(1.0), 0) or {
		failed = true
		got_err = err.msg()
		core.EncodedImage{}
	}
	assert failed
	assert !got_err.contains('GPU runtime is not loaded'), 'loaded multi runtime was hidden by guard: ${got_err}'
	assert got_err.contains('workflow plan contains zero stages'), 'expected generate_gpu_full stage validation, got: ${got_err}'
	free_all_gpu_resources(mut eng)
}
