// Unit tests for multi-reference latent blending and reference image validation.
// Verifies uniform element-wise averaging across base + extra latents and
// fail-closed rejection of empty, mismatched, or non-finite inputs.
module gpu_pipeline

import math
import os
import diffusion.core
import diffusion.gpu_weights

fn test_blend_reference_latents_f32() {
	// Single base latent returns exact copy.
	single := blend_reference_latents_f32([f32(1.0), -2.0, 3.5], [][]f32{}) or { panic(err) }
	assert single == [f32(1.0), -2.0, 3.5]

	// Base + 2 extra latents returns uniform mean.
	mean3 := blend_reference_latents_f32([f32(1.0), 2.0, 3.0], [
		[f32(4.0), 5.0, 6.0],
		[f32(7.0), 8.0, 9.0],
	]) or { panic(err) }
	assert math.abs(f64(mean3[0]) - 4.0) < 1e-6
	assert math.abs(f64(mean3[1]) - 5.0) < 1e-6
	assert math.abs(f64(mean3[2]) - 6.0) < 1e-6

	// Empty base + extra latents works cleanly.
	no_base := blend_reference_latents_f32([]f32{}, [
		[f32(2.0), 6.0],
		[f32(4.0), 10.0],
	]) or { panic(err) }
	assert math.abs(f64(no_base[0]) - 3.0) < 1e-6
	assert math.abs(f64(no_base[1]) - 8.0) < 1e-6

	// Empty everything fails closed.
	if _ := blend_reference_latents_f32([]f32{}, [][]f32{}) {
		assert false, 'expected empty input error'
	}
	// Empty extra latent entry fails closed.
	if _ := blend_reference_latents_f32([f32(1.0)], [[]f32{}]) {
		assert false, 'expected empty extra_lats error'
	}
	// Mismatched length fails closed.
	if _ := blend_reference_latents_f32([f32(1.0), 2.0], [[f32(1.0)]]) {
		assert false, 'expected length mismatch error'
	}
	// Non-finite values fail closed.
	if _ := blend_reference_latents_f32([f32(math.nan()), 1.0], [[f32(1.0), 2.0]]) {
		assert false, 'expected NaN base_lat error'
	}
	if _ := blend_reference_latents_f32([f32(1.0), 2.0], [[f32(math.inf(1)), 2.0]]) {
		assert false, 'expected Inf extra_lats error'
	}
	// validate_reference_images_b64 enforces <= 4 non-empty images.
	core.validate_reference_images_b64(['a', 'b', 'c', 'd']) or { panic(err) }
	if _ := core.validate_reference_images_b64(['a', 'b', 'c', 'd', 'e']) {
		assert false, 'expected >4 reference_images_b64 error'
	}
	if _ := core.validate_reference_images_b64(['a', '  ']) {
		assert false, 'expected blank reference_images_b64 error'
	}
}

fn test_gpu_pipeline_wave5_pub_fn_coverage() {
	mut saw_step := [0]
	cb := bridge_step_progress_cb(fn [mut saw_step] (_ bool, step int, total int, _ f64) {
		if total > 0 {
			saw_step[0] = step
		}
	})
	cb(3, 10)
	assert saw_step[0] == 3

	mut multi_rt := GpuMultiArchRuntime{}
	multi_rt.set_run_callbacks(fn (_ string) {}, fn () bool {
		return false
	}, cb)
	assert is_multi_arch_supported(.sdxl)
	assert !is_multi_arch_supported(.qwen_image_21)

	tmp := os.join_path(os.temp_dir(), 'es_w5_gp_${os.getpid()}')
	sub := os.join_path(tmp, 'vae')
	os.mkdir_all(sub) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	assert !dir_has_safetensors_file(tmp)
	os.write_file(os.join_path(tmp, 'm.safetensors'), 'x') or { panic(err) }
	assert dir_has_safetensors_file(tmp)
	assert find_optional_subdir(tmp, tmp, 'vae') == ''
	os.write_file(os.join_path(sub, 'diffusion_pytorch_model.safetensors'), 'x') or { panic(err) }
	assert find_optional_subdir(tmp, tmp, 'vae') == sub

	mut qrt := GpuQwenImageRuntime{}
	mut scope := gpu_weights.GpuBufScope{}
	if _ := qwen21_fun_prepare_control_129_device(mut qrt, &core.ControlNetUnit{}, &core.DecodedPixels{}, 16, 16, 2, 2, []f32{}, []f32{}, mut scope) {
		assert false, 'empty fun control unit must fail'
	}
}
