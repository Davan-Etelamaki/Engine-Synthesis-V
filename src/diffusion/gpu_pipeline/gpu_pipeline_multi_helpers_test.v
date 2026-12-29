// Unit tests for multi-reference latent blending and reference image validation.
// Verifies uniform element-wise averaging across base + extra latents and
// fail-closed rejection of empty, mismatched, or non-finite inputs.
module gpu_pipeline

import cuda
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

fn test_taylorseer_sde_autodisable_all_samplers() {
	stochastic := [core.SamplerKind.euler_a, .dpmpp_2m_sde]
	deterministic := [core.SamplerKind.euler, .heun, .dpmpp_2m, .unipc, .ddim]
	for s in stochastic {
		assert is_stochastic_sampler(s)
		assert resolve_taylorseer_cache_mode(.taylorseer, s) == .none
		// Non-TaylorSeer cache modes are unaffected.
		assert resolve_taylorseer_cache_mode(.teacache, s) == .teacache
		assert resolve_taylorseer_cache_mode(.fbcache, s) == .fbcache
		assert resolve_taylorseer_cache_mode(.deepcache, s) == .deepcache
		assert resolve_taylorseer_cache_mode(.none, s) == .none
	}
	for s in deterministic {
		assert !is_stochastic_sampler(s)
		assert resolve_taylorseer_cache_mode(.taylorseer, s) == .taylorseer
		assert resolve_taylorseer_cache_mode(.none, s) == .none
	}
}

fn test_taylorseer_cond_flush_triggers() {
	base := TaylorSeerCondSnapshot{
		initialized: true
		prompt:      'a red apple on stone'
		fun_sig:     '10'
		mask_phase:  1
		cfg_scale:   5.0
		interval:    2
	}
	// Uninitialized previous snapshot never triggers a spurious step-0 flush.
	uninit := TaylorSeerCondSnapshot{}
	assert !taylorseer_cond_changed(&uninit, &base)
	// Identical snapshot and sub-tolerance CFG noise do not flush.
	assert !taylorseer_cond_changed(&base, &base)
	mut tiny_cfg := base
	tiny_cfg.cfg_scale = f32(5.00001)
	assert !taylorseer_cond_changed(&base, &tiny_cfg)
	// Prompt switch flushes.
	mut p_chg := base
	p_chg.prompt = 'a blue vase on wood'
	assert taylorseer_cond_changed(&base, &p_chg)
	// Fun-ControlNet signature flip flushes.
	mut f_chg := base
	f_chg.fun_sig = '01'
	assert taylorseer_cond_changed(&base, &f_chg)
	// Inpaint mask boundary transition flushes.
	mut m_chg := base
	m_chg.mask_phase = 2
	assert taylorseer_cond_changed(&base, &m_chg)
	// CFG scale jump and non-finite CFG flush.
	mut c_chg := base
	c_chg.cfg_scale = 7.5
	assert taylorseer_cond_changed(&base, &c_chg)
	mut c_nan := base
	c_nan.cfg_scale = f32(math.nan())
	assert taylorseer_cond_changed(&base, &c_nan)
	// Interval change flushes.
	mut i_chg := base
	i_chg.interval = 3
	assert taylorseer_cond_changed(&base, &i_chg)
}

fn test_taylorseer_gap_change_flushes_slot1_and_tracker_interval() {
	// Normal constant-gap progression: 0 -> 2 -> 4 -> 6 with max_order=3.
	ord0, gap0, lg0 := taylorseer_next_record_params(-1, -1, 0, 3, 0) or { panic(err) }
	assert ord0 == 0 && gap0 == 1 && lg0 == 0
	ord1, gap1, lg1 := taylorseer_next_record_params(ord0, 0, lg0, 3, 2) or { panic(err) }
	assert ord1 == 1 && gap1 == 2 && lg1 == 2
	ord2, gap2, lg2 := taylorseer_next_record_params(ord1, 2, lg1, 3, 4) or { panic(err) }
	assert ord2 == 2 && gap2 == 2 && lg2 == 2
	assert !taylorseer_is_gap_change(lg2, 4, 6)
	ord3, gap3, lg3 := taylorseer_next_record_params(ord2, 4, lg2, 3, 6) or { panic(err) }
	assert ord3 == 3 && gap3 == 2 && lg3 == 2

	// Gap change (from 2 to 3) MUST flush to order 0 (never leaving slot 1 stale), for max_order >= 1.
	assert taylorseer_is_gap_change(lg2, 4, 7)
	ro_rst, g_rst, lg_rst := taylorseer_next_record_params(ord2, 4, lg2, 3, 7) or { panic(err) }
	assert ro_rst == 0 && g_rst == 1 && lg_rst == 0
	// After reset, the next keyframe at step 10 cleanly starts fresh order-1 with gap=3.
	ro_nxt, g_nxt, lg_nxt := taylorseer_next_record_params(ro_rst, 7, lg_rst, 3, 10) or { panic(err) }
	assert ro_nxt == 1 && g_nxt == 3 && lg_nxt == 3
	// max_order=1 also flushes cleanly to order 0 on gap change.
	ro_m1, g_m1, lg_m1 := taylorseer_next_record_params(1, 2, 2, 1, 5) or { panic(err) }
	assert ro_m1 == 0 && g_m1 == 1 && lg_m1 == 0

	// Invalid arguments fail closed.
	if _, _, _ := taylorseer_next_record_params(0, 2, 2, 3, 2) {
		assert false, 'expected non-increasing step error'
	}
	if _, _, _ := taylorseer_next_record_params(-1, -1, 0, 5, 0) {
		assert false, 'expected invalid max_order error'
	}
	if _, _, _ := taylorseer_next_record_params(-1, -1, 0, 2, -1) {
		assert false, 'expected negative step_idx error'
	}

	// MultiStepCacheTracker flushes Taylor state when cache_interval changes mid-run.
	plan := core.WorkflowPlan{
		cache_mode:     .taylorseer
		cache_interval: 2
		cache_order:    2
	}
	mut tr := new_multi_step_cache_tracker(&plan, 10, 16) or { panic(err) }
	tr.taylor_valid_ord = 2
	tr.taylor_last_kf = 4
	tr.taylor_last_gap = 2
	tr.cache_interval = 3
	reused := tr.try_reuse_gpu(5, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 16, 64, unsafe { nil }) or { panic(err) }
	assert !reused
	assert tr.taylor_valid_ord == -1
	assert tr.taylor_last_kf == -1
	assert tr.taylor_last_gap == 0
	assert tr.taylor_prev_interval == 3
}

fn test_heun_skips_corrector_on_taylor_cache_hit() {
	assert heun_should_skip_corrector(true, .taylorseer, 0.5)
	assert heun_should_skip_corrector(false, .taylorseer, 0.0)
	assert heun_should_skip_corrector(false, .none, -0.01)
	assert !heun_should_skip_corrector(false, .taylorseer, 0.5)
	assert !heun_should_skip_corrector(true, .teacache, 0.5)
	assert !heun_should_skip_corrector(true, .fbcache, 0.5)
	assert !heun_should_skip_corrector(true, .none, 0.5)
}

fn test_multi_step_cache_tracker_free_gpu_clears_non_nil_ring() {
	mut tr := MultiStepCacheTracker{
		taylor_valid_ord: 2
		taylor_last_kf:   4
		taylor_last_gap:  2
	}
	if cuda.is_cuda_enabled() {
		ptr := cuda.malloc_device(64) or { panic(err) }
		tr.taylor_ring = ptr
	} else {
		mut dummy := u8(1)
		tr.taylor_ring = voidptr(&dummy)
	}
	tr.free_gpu(unsafe { nil })
	assert tr.taylor_ring == unsafe { nil }
	assert tr.taylor_valid_ord == -1
	assert tr.taylor_last_kf == -1
	assert tr.taylor_last_gap == 0
	// Idempotent second call with nil ring stays nil.
	tr.free_gpu(unsafe { nil })
	assert tr.taylor_ring == unsafe { nil }
}

fn test_load_gpu_dense_dir_weights_rejects_empty_dir() {
	tmp := os.join_path(os.temp_dir(), 'esv_empty_safetensors_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	mut got_err := ''
	_ = load_gpu_dense_dir_weights(tmp, .sd15, unsafe { nil }) or {
		got_err = err.msg()
		gpu_weights.GpuModelWeights{}
	}
	assert got_err.contains('no .safetensors files found')
}
