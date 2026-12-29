// Scope: CPU-safe unit tests for multi-architecture GPU pipeline path resolution,
//        validation, unsupported architecture rejection, and idempotent cleanup.
// Targets: resolve_multi_backbone_dir, load_gpu_multi_runtime, GpuMultiArchRuntime.free,
//          multi_rope_3d_dims, multi_rope_4d_dims, and multi_resolve_schedule_sigmas_ext.
// Invariants: Default-DENY on missing/invalid paths and unsupported architectures; zero
//             disk residue; idempotent free() on zero-initialized and freed runtimes.
module engine

import math
import os
import tokenizer
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_pipeline
import diffusion.gpu_sd_flux
import diffusion.gpu_weights

fn gpmt_temp_dir(tag string) string {
	d := os.join_path(os.temp_dir(), 'esv_gpm_cpu_${tag}_${os.getpid()}')
	os.rmdir_all(d) or {}
	os.mkdir_all(d) or { panic(err) }
	return d
}

fn test_resolve_multi_backbone_dir_all_layouts() {
	tmp := gpmt_temp_dir('layouts')
	defer {
		os.rmdir_all(tmp) or {}
	}

	// Single-file .safetensors
	sf := os.join_path(tmp, 'model.safetensors')
	os.write_file(sf, 'hdr') or { panic(err) }
	assert gpu_pipeline.resolve_multi_backbone_dir(sf)! == sf

	// Reject non-safetensors file
	bad_file := os.join_path(tmp, 'model.bin')
	os.write_file(bad_file, 'hdr') or { panic(err) }
	if _ := gpu_pipeline.resolve_multi_backbone_dir(bad_file) {
		assert false, 'expected error for non-safetensors file'
	}

	// Flat quantization.json
	flat := os.join_path(tmp, 'flat')
	os.mkdir_all(flat) or { panic(err) }
	os.write_file(os.join_path(flat, 'quantization.json'), '{}') or { panic(err) }
	assert gpu_pipeline.resolve_multi_backbone_dir(flat)! == flat

	// Nested 5bit/4bit/3bit quantization.json
	for sub in ['5bit', '4bit', '3bit'] {
		root := os.join_path(tmp, 'nested_${sub}')
		qdir := os.join_path(root, sub)
		os.mkdir_all(qdir) or { panic(err) }
		os.write_file(os.join_path(qdir, 'quantization.json'), '{}') or { panic(err) }
		assert gpu_pipeline.resolve_multi_backbone_dir(root)! == qdir
	}

	// Priority: 5bit beats 4bit beats 3bit
	prio := os.join_path(tmp, 'prio')
	os.mkdir_all(os.join_path(prio, '4bit')) or { panic(err) }
	os.mkdir_all(os.join_path(prio, '5bit')) or { panic(err) }
	os.write_file(os.join_path(prio, '4bit', 'quantization.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(prio, '5bit', 'quantization.json'), '{}') or { panic(err) }
	assert gpu_pipeline.resolve_multi_backbone_dir(prio)! == os.join_path(prio, '5bit')

	// transformer/ subdir with safetensors
	tr_root := os.join_path(tmp, 'tr_root')
	tr_dir := os.join_path(tr_root, 'transformer')
	os.mkdir_all(tr_dir) or { panic(err) }
	os.write_file(os.join_path(tr_dir, 'model.safetensors'), 'hdr') or { panic(err) }
	assert gpu_pipeline.resolve_multi_backbone_dir(tr_root)! == tr_dir

	// unet/ subdir with safetensors
	un_root := os.join_path(tmp, 'un_root')
	un_dir := os.join_path(un_root, 'unet')
	os.mkdir_all(un_dir) or { panic(err) }
	os.write_file(os.join_path(un_dir, 'diffusion_pytorch_model.safetensors'), 'hdr') or {
		panic(err)
	}
	assert gpu_pipeline.resolve_multi_backbone_dir(un_root)! == un_dir

	// Empty directory rejected (default-DENY)
	empty := os.join_path(tmp, 'empty')
	os.mkdir_all(empty) or { panic(err) }
	if _ := gpu_pipeline.resolve_multi_backbone_dir(empty) {
		assert false, 'expected error for empty directory'
	}

	// Empty/missing path rejected
	if _ := gpu_pipeline.resolve_multi_backbone_dir('') {
		assert false, 'expected error for empty path'
	}
	if _ := gpu_pipeline.resolve_multi_backbone_dir(os.join_path(tmp, 'does_not_exist')) {
		assert false, 'expected error for missing path'
	}
}

fn test_load_gpu_multi_runtime_rejects_unsupported_and_missing() {
	tmp := gpmt_temp_dir('reject')
	defer {
		os.rmdir_all(tmp) or {}
	}
	sf := os.join_path(tmp, 'stub.safetensors')
	os.write_file(sf, 'hdr') or { panic(err) }

	// Reject qwen_image_21 and qwen_image_v1 explicitly.
	if _ := gpu_pipeline.load_gpu_multi_runtime(sf, '', .qwen_image_21) {
		assert false, 'expected error for qwen_image_21'
	}
	if _ := gpu_pipeline.load_gpu_multi_runtime(sf, '', .qwen_image_v1) {
		assert false, 'expected error for qwen_image_v1'
	}

	// Reject missing model path for supported architectures.
	missing := os.join_path(tmp, 'missing.safetensors')
	for arch in [core.DiffusionArch.flux3_klein, .flux1, .flux2, .sd35, .sdxl, .sd15] {
		if _ := gpu_pipeline.load_gpu_multi_runtime(missing, '', arch) {
			assert false, 'expected error for missing path with ${arch.str()}'
		}
	}
}

fn test_gpu_multi_runtime_free_idempotent() {
	mut rt := gpu_pipeline.GpuMultiArchRuntime{
		arch: .flux3_klein
	}
	rt.free()
	rt.free()
	assert !rt.has_stream
	assert rt.d_nonfinite == unsafe { nil }
	assert rt.controlnet_weights == unsafe { nil }
	assert rt.backbone_weights == unsafe { nil }
	assert rt.te_weights == unsafe { nil }
	assert rt.vae_weights == unsafe { nil }
}

fn test_flux3_schedule_and_generate_guards() {
	st_klein := core.WorkflowStage{
		width:     64
		height:    64
		steps:     16
		cfg_scale: 1.0
		scheduler: .flow_map_klein
	}
	sigmas, dts := gpu_pipeline.multi_resolve_schedule_sigmas_ext(.flux3_klein, st_klein, 16, 16, false)!
	assert sigmas.len == 17
	assert dts.len == 16
	assert sigmas[0] == 1.0
	assert sigmas[16] == 0.0
	assert dts[0] < 0.0

	// Fail-fast guards for generate_gpu_full and gpu_controlnet_sd_forward.
	mut rt := gpu_pipeline.GpuMultiArchRuntime{
		arch: .flux1
	}
	empty_plan := core.WorkflowPlan{
		model:  'guard'
		arch:   .flux1
		stages: [st_klein]
	}
	empty_patch := core.PromptEmbeddingPatch{}
	mut failed := false
	_ = rt.generate_gpu_full(&empty_plan, 1, none, none, []core.EncodedImage{}, &empty_patch,
		&gpu_pipeline.GpuMultiArchGenerateConfig{
			loras_flat: []gpu_weights.GpuLoraAdapter{}
		}) or {
		failed = true
		core.EncodedImage{}
	}
	assert failed
	failed = false
	_ = rt.generate_gpu_full(&empty_plan, 1, none, none, []core.EncodedImage{}, &empty_patch,
		&gpu_pipeline.GpuMultiArchGenerateConfig{}) or {
		failed = true
		core.EncodedImage{}
	}
	assert failed
	failed = false
	mut scope := gpu_weights.GpuBufScope{}
	_ = gpu_sd_flux.gpu_controlnet_sd_forward_kv(unsafe { nil }, unsafe { nil }, mut scope, unsafe { nil },
		0, 0, unsafe { nil }, unsafe { nil }, 0, unsafe { nil }, 0, 0, unsafe { nil },
		unsafe { nil }) or {
		failed = true
		gpu_sd_flux.GpuControlNetSdResult{}
	}
	assert failed
}

fn test_ddim_ve_vp_scaling_equivalence_and_guards() {
	cases := [
		[14.6146, 7.2],
		[7.2, 2.5],
		[2.5, 0.5],
		[0.5, 0.0],
		[1.0, 1.0],
	]
	x_ve := 1.37
	eps := -0.82
	for c in cases {
		s_t := c[0]
		s_n := c[1]
		ab_t, ab_n, sqrt_ab_t, inv_sqrt_ab_n := gpu_pipeline.ddim_ve_vp_scales(s_t, s_n)!
		// Simulate the exact 3-step kernel sequence at eta=0:
		x_vp := f64(sqrt_ab_t) * x_ve
		c_x := math.sqrt(f64(ab_n) / f64(ab_t))
		c_eps := math.sqrt(math.max(1.0 - f64(ab_n), 0.0)) - c_x * math.sqrt(math.max(1.0 - f64(ab_t),
			0.0))
		x_vp_next := c_x * x_vp + c_eps * eps
		x_ve_next := f64(inv_sqrt_ab_n) * x_vp_next

		// Canonical VE DDIM formula at eta=0:
		x0 := x_ve - s_t * eps
		expected := x0 + s_n * eps
		diff := math.abs(x_ve_next - expected)
		assert diff < 1e-5, 's_t=${s_t} s_n=${s_n} got=${x_ve_next} expected=${expected} diff=${diff}'
	}

	// Reject negative or non-monotonic sigmas.
	mut bad := false
	_, _, _, _ = gpu_pipeline.ddim_ve_vp_scales(-0.1, 0.0) or {
		bad = true
		f32(0), f32(0), f32(0), f32(0)
	}
	assert bad
	bad = false
	_, _, _, _ = gpu_pipeline.ddim_ve_vp_scales(1.0, 2.0) or {
		bad = true
		f32(0), f32(0), f32(0), f32(0)
	}
	assert bad
}

fn test_per_model_te_precedence_flux3_taps_and_flux1_dual_te() {
	assert gpu_pipeline.flux3_klein_default_tap_layers == [4, 8, 12, 16, 20, 24, 28, 32]

	tmp := gpmt_temp_dir('te_precedence')
	defer {
		os.rmdir_all(tmp) or {}
	}
	global_te := os.join_path(tmp, 'global_qwen3_vl_8b')
	os.mkdir_all(global_te) or { panic(err) }
	os.write_file(os.join_path(global_te, 'config.json'), '{}') or { panic(err) }

	// Model with its own populated text_encoder must win over global TE.
	flux3_dir := os.join_path(tmp, 'flux3_klein')
	flux3_te := os.join_path(flux3_dir, 'text_encoder')
	os.mkdir_all(flux3_te) or { panic(err) }
	os.write_file(os.join_path(flux3_te, 'config.json'), '{}') or { panic(err) }
	assert resolve_runtime_text_encoder_dir(global_te, flux3_dir) == flux3_te

	// Model with empty text_encoder dir falls back to global TE (preserving Qwen-Image behavior).
	qwen_dir := os.join_path(tmp, 'qwen_image')
	os.mkdir_all(os.join_path(qwen_dir, 'text_encoder')) or { panic(err) }
	assert resolve_runtime_text_encoder_dir(global_te, qwen_dir) == global_te

	// Model with no text_encoder dir at all also falls back to global TE.
	bare_dir := os.join_path(tmp, 'bare_model')
	os.mkdir_all(bare_dir) or { panic(err) }
	assert resolve_runtime_text_encoder_dir(global_te, bare_dir) == global_te

	// FLUX.1 dual-TE path resolution.
	flux1_dir := os.join_path(tmp, 'flux1_dev')
	te2_dir := gpu_pipeline.resolve_secondary_text_encoder_dir(flux1_dir)
	assert te2_dir == os.join_path(flux1_dir, 'text_encoder_2')
	assert !gpu_pipeline.dir_has_te_component_files(te2_dir)
	os.mkdir_all(os.join_path(te2_dir, '4bit')) or { panic(err) }
	assert !gpu_pipeline.dir_has_te_component_files(te2_dir)
	os.write_file(os.join_path(te2_dir, '4bit', 'quantization.json'), '{}') or { panic(err) }
	assert gpu_pipeline.dir_has_te_component_files(te2_dir)
}

fn test_multi_step_cache_tracker_all_modes_and_variation_plan() {
	// Validate WorkflowPlan carries variation/clamp/blur/spectral fields cleanly.
	req := core.ImageGenRequest{
		prompt:             'castle'
		width:              64
		height:             64
		steps:              4
		cfg_scale:          7.5
		variation_seed:     1234
		variation_strength: 0.35
		guidance_clamp:     core.GuidanceClampConfig{
			enabled:     true
			percentile:  0.95
			mimic_scale: 6.0
		}
		blur_contrast:      core.BlurContrastGuidanceConfig{
			scale:       1.5
			blur_radius: 2
			thresh:      0.4
		}
		spectral_balance:   core.SpectralBalanceConfig{
			b1: 1.2
			b2: 1.1
			s1: 0.8
			s2: 0.9
		}
	}
	plan := build_workflow_plan(req, .sdxl)!
	assert plan.variation_seed == 1234
	assert math.abs(f64(plan.variation_strength) - 0.35) < 1e-6
	assert plan.guidance_clamp.enabled && plan.guidance_clamp.mimic_scale == 6.0
	assert plan.blur_contrast.blur_radius == 2
	assert math.abs(f64(plan.spectral_balance.s1) - 0.8) < 1e-6

	// Preserved across with_rescale_phi.
	p2 := plan.with_rescale_phi(f32(0.7))!
	assert p2.variation_seed == 1234 && p2.guidance_clamp.enabled && p2.spectral_balance.s1 == plan.spectral_balance.s1

	// MultiStepCacheTracker constructs cleanly for all 5 StepCacheMode variants.
	for mode in [core.StepCacheMode.none, .teacache, .fbcache, .taylorseer, .deepcache] {
		cp := core.WorkflowPlan{
			cache_mode:     mode
			cache_thresh:   0.2
			cache_order:    2
			cache_interval: 2
		}
		tr := gpu_pipeline.new_multi_step_cache_tracker(&cp, 6, 16)!
		assert tr.mode == mode
		assert tr.total_steps == 6
	}
	// Default-DENY invalid variation_strength in request validation.
	bad_req := core.ImageGenRequest{
		...req
		variation_strength: 1.5
	}
	if _ := build_workflow_plan(bad_req, .sdxl) {
		assert false, 'expected variation_strength > 1 rejection'
	}

	// Direct GpuBufScope.reset_and_trim coverage on a zero-initialized CPU-safe scope.
	mut trim_scope := gpu_weights.GpuBufScope{
		offset: 64
	}
	trim_scope.reset_and_trim(unsafe { nil })
	assert trim_scope.offset == 0
	assert trim_scope.retired.len == 0
}

fn test_multi_ext_feature_validation_and_pag_support() {
	// PAG supported for all 6 multi-arch pipelines including FLUX.3 Klein.
	for arch in [core.DiffusionArch.sd15, .sdxl, .sd35, .flux1, .flux2, .flux3_klein] {
		assert gpu_pipeline.multi_arch_supports_pag(arch)
		p := core.WorkflowPlan{
			token_merge_ratio: if arch in [.sd15, .sdxl] { f32(0.25) } else { f32(0.0) }
		}
		gpu_pipeline.multi_validate_plan_features(arch, &p, true)!
		gpu_pipeline.multi_validate_plan_features(arch, &p, false)!
	}
	// ToMe > 0 rejected on DiT arches (sd35, flux1, flux2, flux3_klein).
	for dit_arch in [core.DiffusionArch.sd35, .flux1, .flux2, .flux3_klein] {
		p_tome := core.WorkflowPlan{
			token_merge_ratio: 0.25
		}
		if _ := gpu_pipeline.multi_validate_plan_features(dit_arch, &p_tome, false) {
			assert false, 'expected token_merge_ratio rejection for ${dit_arch.str()}'
		}
	}

	// ToMe bounds [0.0, 0.7] enforced fail-closed on UNet arches.
	p_max := core.WorkflowPlan{
		token_merge_ratio: 0.7
	}
	gpu_pipeline.multi_validate_plan_features(.sdxl, &p_max, false)!
	for bad_tome in [f32(-0.01), f32(0.71), f32(math.nan()), f32(math.inf(1))] {
		p_bad := core.WorkflowPlan{
			token_merge_ratio: bad_tome
		}
		if _ := gpu_pipeline.multi_validate_plan_features(.sdxl, &p_bad, false) {
			assert false, 'expected token_merge_ratio rejection for ${bad_tome}'
		}
	}
}

fn test_multi_ext_graph_replayability_and_batch_guards() {
	// Flux graph replayability: positive control + every negative arm.
	assert gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, false, 64, 64, false, .euler,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(false, false, false, false, false, 64, 64, false,
		.euler, .none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, true, false, false, false, 64, 64, false, .euler,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, true, false, false, 64, 64, false, .euler,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, true, false, 64, 64, false, .euler,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, true, 64, 64, false, .euler,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, false, 64, 32, false, .euler,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, false, 64, 64, true, .euler,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, false, 64, 64, false, .heun,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, false, 64, 64, false, .euler,
		.teacache, true, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, false, 64, 64, false, .euler,
		.none, false, 2)
	assert !gpu_pipeline.multi_is_flux_graph_replayable(true, false, false, false, false, 64, 64, false, .euler,
		.none, true, 0)

	// SD3.5 graph replayability: positive control + ControlNet / warmup / len guards.
	assert gpu_pipeline.multi_is_sd35_graph_replayable(true, false, false, false, 0, 77, 77, false, .dpmpp_2m,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_sd35_graph_replayable(true, false, false, false, 1, 77, 77, false, .dpmpp_2m,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_sd35_graph_replayable(true, false, false, false, 0, 77, 50, false, .dpmpp_2m,
		.none, true, 2)
	assert !gpu_pipeline.multi_is_sd35_graph_replayable(true, false, false, false, 0, 77, 77, false, .dpmpp_2m,
		.none, true, 1)

	// UNet bsz=1 graph replayability & bsz=2 batched CFG eligibility.
	assert gpu_pipeline.multi_is_unet_graph_replayable(false, false, false, false, 0, 0.0, false, .euler,
		.none, true, true)
	assert !gpu_pipeline.multi_is_unet_graph_replayable(true, false, false, false, 0, 0.0, false, .euler,
		.none, true, true)
	assert !gpu_pipeline.multi_is_unet_graph_replayable(false, false, false, false, 0, 0.25, false, .euler,
		.none, true, true)
	assert !gpu_pipeline.multi_is_unet_graph_replayable(false, false, false, false, 1, 0.0, false, .euler,
		.none, true, true)
	assert !gpu_pipeline.multi_is_unet_graph_replayable(false, false, false, false, 0, 0.0, false, .euler,
		.none, true, false)

	assert gpu_pipeline.multi_is_unet_cfg_batched_eligible(true, false, false, false)
	assert !gpu_pipeline.multi_is_unet_cfg_batched_eligible(false, false, false, false)
	assert !gpu_pipeline.multi_is_unet_cfg_batched_eligible(true, true, false, false)
	assert !gpu_pipeline.multi_is_unet_cfg_batched_eligible(true, false, true, false)
	assert !gpu_pipeline.multi_is_unet_cfg_batched_eligible(true, false, false, true)
}

fn test_multi_ext_parity_helpers_preview_and_cache() {
	// Preview callback registration and zero-D2H skip when nil.
	mut rt := gpu_pipeline.GpuMultiArchRuntime{
		arch: .sdxl
	}
	assert !gpu_pipeline.multi_maybe_emit_preview(&rt, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, false, 4, 16, 4, 2, 2, 0, 4)!
	mut seen := []string{}
	rt.set_preview_callback(fn [mut seen] (b64 string) {
		seen << b64
	}, 2)
	assert rt.preview_cb != unsafe { nil }
	assert rt.preview_interval == 2
	rt.set_preview_callback(rt.preview_cb, -3)
	assert rt.preview_interval == 0
	assert !gpu_pipeline.multi_maybe_emit_preview(&rt, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, false, 4, 16, 4, 2, 2, 0, 4)!
	assert seen.len == 0

	// Prompt schedule compilation/resolution delegates cleanly to canonical Qwen helpers.
	sched_plan := core.WorkflowPlan{
		prompt: '[day:night:0.5] city'
	}
	sched := gpu_pipeline.multi_compile_prompt_schedule(&sched_plan, 4)!
	assert sched.len == 2
	assert gpu_pipeline.multi_resolve_prompt_for_step(sched, sched_plan.prompt, 0) == 'day city'
	assert gpu_pipeline.multi_resolve_prompt_for_step(sched, sched_plan.prompt, 3) == 'night city'

	alt_plan := core.WorkflowPlan{
		prompt: '[red|blue] vase'
	}
	alt_sched := gpu_pipeline.multi_compile_prompt_schedule(&alt_plan, 4)!
	assert gpu_pipeline.multi_resolve_prompt_for_step(alt_sched, alt_plan.prompt, 0) == 'red vase'
	assert gpu_pipeline.multi_resolve_prompt_for_step(alt_sched, alt_plan.prompt, 1) == 'blue vase'

	// Attribute cutoff active check + host application.
	inactive := core.AttributeCutoff{}
	assert !gpu_pipeline.multi_attribute_cutoff_active(&inactive)
	active := core.AttributeCutoff{
		targets: ['red']
		weight:  0.8
	}
	assert gpu_pipeline.multi_attribute_cutoff_active(&active)
	embeds := [f32(1.0), 0.0, 10.0, 0.0, 3.0, 0.0]
	cut_out, did_cut := gpu_pipeline.qp_apply_attribute_cutoff_host_f32('red chair', embeds, 3, 2, &active)!
	assert did_cut
	assert cut_out.len == embeds.len
	assert cut_out[0] == embeds[0]
	assert math.abs(f64(cut_out[2]) - 3.6) < 1e-4

	// Reference AdaIN helper: zero-weight/zero-sigma no-op, eps CFG (x0-space parity with flow),
	// v-prediction x0-space conversion, and flow mode.
	cond := [f32(1.0), 2.0, 3.0, 4.0]
	uncond := [f32(0.0), 1.0, 2.0, 3.0]
	lat := [f32(5.0), 6.0, 7.0, 8.0]
	ref := [f32(10.0), 12.0, 14.0, 16.0]
	c0, u0 := gpu_pipeline.multi_apply_reference_adain_host(.eps, cond, uncond, lat, ref, 1, 4, 0.5, true,
		core.ReferenceGuideConfig{})!
	assert c0 == cond && u0 == uncond
	cs0, us0 := gpu_pipeline.multi_apply_reference_adain_host(.eps, cond, uncond, lat, ref, 1, 4, 0.0, true,
		core.ReferenceGuideConfig{
			weight:         1.0
			style_fidelity: 0.5
		})!
	assert cs0 == cond && us0 == uncond

	c_eps, u_eps := gpu_pipeline.multi_apply_reference_adain_host(.eps, cond, uncond, lat, ref, 1, 4, 0.5,
		true, core.ReferenceGuideConfig{
			weight:         1.0
			style_fidelity: 0.5
		})!
	c_flow_cfg, u_flow_cfg := gpu_pipeline.multi_apply_reference_adain_host(.flow, cond, uncond, lat, ref,
		1, 4, 0.5, true, core.ReferenceGuideConfig{
			weight:         1.0
			style_fidelity: 0.5
		})!
	assert c_eps.len == 4 && u_eps.len == 4
	for i := 0; i < 4; i++ {
		assert math.abs(f64(c_eps[i] - c_flow_cfg[i])) < 1e-4
		assert math.abs(f64(u_eps[i] - u_flow_cfg[i])) < 1e-4
		// Analytical oracle: eps_adj_c = (lat - ref) / 0.5 = [-10, -12, -14, -16]
		expected_c := (f64(lat[i]) - f64(ref[i])) / 0.5
		assert math.abs(f64(c_eps[i]) - expected_c) < 1e-3
	}

	c_vpred, u_vpred := gpu_pipeline.multi_apply_reference_adain_host(.v_prediction, cond, uncond, lat, ref,
		1, 4, 0.5, false, core.ReferenceGuideConfig{
			weight:         1.0
			style_fidelity: 0.5
		})!
	assert u_vpred == uncond
	denom := 1.0 + 0.5 * 0.5
	sqrt_denom := math.sqrt(denom)
	for i := 0; i < 4; i++ {
		expected_v := (f64(lat[i]) - denom * f64(ref[i])) / (0.5 * sqrt_denom)
		assert math.abs(f64(c_vpred[i]) - expected_v) < 1e-3
	}

	c_flow, u_flow := gpu_pipeline.multi_apply_reference_adain_host(.flow, cond, uncond, lat, ref, 1, 4,
		0.5, false, core.ReferenceGuideConfig{
			weight:         1.0
			style_fidelity: 0.5
		})!
	assert c_flow.len == 4 && u_flow == uncond
	assert c_flow != cond

	// MultiArchPromptCache borrowed seeding & idempotent free_all.
	mut cache := gpu_pipeline.MultiArchPromptCache{}
	cache.seed_borrowed('base', gpu_weights.GpuTensorBuf{}, gpu_weights.GpuTensorBuf{}, 12)
	assert cache.entries.len == 1
	assert cache.owned_ptrs.len == 0
	cache.free_all(unsafe { nil })
	cache.free_all(unsafe { nil })
	assert cache.entries.len == 0
}

// Regression test for SDXL OpenCLIP-G pooled buffer propagation and Flux.1 T5 swap:
// mut-param = mut-param in V reassigns only the local C pointer, leaving caller
// pos_pool_buf.dev_ptr == nil (HTTP 400: SDXL micro_cond requires non-nil d_pooled
// on cfg_scale == 1.0 / need_cfg == false and cfg_scale != 1.0 paths alike).
fn test_multi_move_tensor_buf_and_sdxl_pool_propagation() {
	// Sentinel addresses are never dereferenced or freed on CPU.
	clip_l_pool_ptr := unsafe { voidptr(0x1110) }
	clip_g_pool_ptr := unsafe { voidptr(0x2220) }
	t5_ctx_ptr := unsafe { voidptr(0x3330) }

	mut pos_pool_buf := gpu_weights.GpuTensorBuf{
		name:    'clip_l_pooled'
		dev_ptr: clip_l_pool_ptr
		bytes:   u64(768 * 2)
		dtype:   'BF16'
		shape:   [i64(1), 768]
	}
	mut gp := gpu_weights.GpuTensorBuf{
		name:    'clip_pooled_output'
		dev_ptr: clip_g_pool_ptr
		bytes:   u64(1280 * 2)
		dtype:   'BF16'
		shape:   [i64(1), 1280]
	}

	// Mirror multi_merge_clip_g_bufs SDXL branch after releasing old CLIP-L pool:
	// verify need_cfg == false (cfg_scale == 1.0) still receives non-nil d_pooled.
	need_cfg := false
	assert !need_cfg
	pos_pool_buf = gpu_weights.GpuTensorBuf{}
	assert pos_pool_buf.dev_ptr == unsafe { nil }
	gpu_pipeline.multi_move_tensor_buf(mut pos_pool_buf, mut gp)
	assert pos_pool_buf.dev_ptr == clip_g_pool_ptr
	assert pos_pool_buf.name == 'clip_pooled_output'
	assert pos_pool_buf.bytes == u64(1280 * 2)
	assert pos_pool_buf.dtype == 'BF16'
	assert pos_pool_buf.shape == [i64(1), 1280]
	assert gp.dev_ptr == unsafe { nil }
	assert gp.bytes == 0
	assert gp.shape.len == 0

	// Mirror multi_merge_t5_bufs Flux.1 swap branch.
	mut pos_ctx_buf := gpu_weights.GpuTensorBuf{
		name:    'clip_l_hidden'
		dev_ptr: clip_l_pool_ptr
		bytes:   u64(77 * 768 * 2)
		dtype:   'BF16'
		shape:   [i64(77), 768]
	}
	mut t5_buf := gpu_weights.GpuTensorBuf{
		name:    't5_hidden'
		dev_ptr: t5_ctx_ptr
		bytes:   u64(256 * 4096 * 2)
		dtype:   'BF16'
		shape:   [i64(256), 4096]
	}
	pos_ctx_buf = gpu_weights.GpuTensorBuf{}
	gpu_pipeline.multi_move_tensor_buf(mut pos_ctx_buf, mut t5_buf)
	assert pos_ctx_buf.dev_ptr == t5_ctx_ptr
	assert pos_ctx_buf.shape == [i64(256), 4096]
	assert t5_buf.dev_ptr == unsafe { nil }
	assert t5_buf.bytes == 0

	// Fail-closed guard: multi_merge_clip_g_bufs rejects nil OpenCLIP-G buffers
	// without clobbering existing CLIP-L ctx/pool buffers.
	mut keep_ctx := gpu_weights.GpuTensorBuf{
		name:    'clip_l_ctx'
		dev_ptr: clip_l_pool_ptr
		bytes:   u64(77 * 768 * 2)
		dtype:   'BF16'
		shape:   [i64(77), 768]
	}
	mut keep_pool := gpu_weights.GpuTensorBuf{
		name:    'clip_l_pool'
		dev_ptr: clip_g_pool_ptr
		bytes:   u64(768 * 2)
		dtype:   'BF16'
		shape:   [i64(1), 768]
	}
	mut nil_gc := gpu_weights.GpuTensorBuf{}
	mut nil_gp := gpu_weights.GpuTensorBuf{}
	mut rejected := false
	gpu_pipeline.multi_merge_clip_g_bufs(.sdxl, mut keep_ctx, mut keep_pool, mut nil_gc, mut nil_gp,
		768, 768, 1280, 1280, 77, unsafe { nil }) or {
		rejected = true
		assert err.msg().contains('nil context or pooled buffer')
	}
	assert rejected
	assert keep_ctx.dev_ptr == clip_l_pool_ptr
	assert keep_pool.dev_ptr == clip_g_pool_ptr
}

fn test_multi_blend_inpaint_mask_rgba_and_normalized() {
	// Direct call with c=4 RGBA and mismatched dims succeeds without OOB.
	mut rgb := [u8(200), 100, 50, 200, 100, 50, 200, 100, 50, 200, 100, 50]
	init_rgba := core.DecodedPixels{
		pixels:   [u8(11), 22, 33, 44]
		width:    1
		height:   1
		channels: 4
		mime:     'image/png'
	}
	mask_half := core.DecodedPixels{
		pixels:   [u8(0), 255]
		width:    2
		height:   1
		channels: 1
		mime:     'image/png'
	}
	gpu_pipeline.multi_blend_inpaint_mask(mut rgb, 2, 2, &init_rgba, &mask_half)!
	assert rgb[0] == 11 && rgb[1] == 22 && rgb[2] == 33
	assert rgb[3] == 200 && rgb[4] == 100 && rgb[5] == 50

	// Normalized path handles c=1/c=2/c=4 and mismatched non-16-aligned dims cleanly.
	mut rgb2 := [u8(220), 180, 140, 220, 180, 140, 220, 180, 140, 220, 180, 140]
	init_gray := core.DecodedPixels{
		pixels:   [u8(40), 0, 80, 255, 120, 128, 160, 200]
		width:    2
		height:   2
		channels: 2
		mime:     'image/png'
	}
	norm_init := gpu_pipeline.normalize_init_image_rgb(&init_gray, 2, 2)!
	gpu_pipeline.multi_blend_inpaint_mask(mut rgb2, 2, 2, &norm_init, &mask_half)!
	assert rgb2[0] == 40 && rgb2[1] == 40 && rgb2[2] == 40
	assert rgb2[3] == 220 && rgb2[4] == 180 && rgb2[5] == 140
}

// Test: multi_normalize_control_maps_rgb
// Purpose: Verify arbitrary-size/channel ControlNet maps normalize to per-stage RGB NCHW f32 hints.
// Covers: 40x56x4->64x64, 968x1536x4->512x512 (64x64 latent), multi-stage resize, fail-closed errors.
// Invariants: Exact 3*H*W length, finite values in [0, 1], alpha stripped, invalid inputs rejected.
fn test_multi_normalize_control_maps_rgb() {
	// 1. Mismatched-aspect c=4 RGBA (40x56x4 -> 64x64x3) matches canonical RGB NCHW converter.
	mut rgba40 := []u8{len: 40 * 56 * 4}
	for i := 0; i < 40 * 56; i++ {
		rgba40[i * 4] = u8(10 + (i % 200))
		rgba40[i * 4 + 1] = u8(40 + ((i * 3) % 180))
		rgba40[i * 4 + 2] = u8(80 + ((i * 5) % 150))
		rgba40[i * 4 + 3] = u8(i % 255)
	}
	src_rgba40 := core.DecodedPixels{
		pixels:   rgba40
		width:    40
		height:   56
		channels: 4
		mime:     'image/png'
	}
	expected_rgb := gpu_pipeline.normalize_init_image_rgb(&src_rgba40, 64, 64)!
	expected_nchw := cpu_arch.rgb_hwc_u8_to_nchw_f32(expected_rgb.pixels, 64, 64)!
	hints64 := gpu_pipeline.multi_normalize_control_maps_rgb([src_rgba40], 64, 64)!
	assert hints64.len == 1
	assert hints64[0].len == 3 * 64 * 64
	assert hints64[0] == expected_nchw
	for v in hints64[0] {
		assert core.is_finite_f32(v) && v >= 0.0 && v <= 1.0
	}

	// 2. Live production aspect ratio (968x1536x4 -> 512x512) yields 64x64 after ControlNet stem strides.
	// Fill 2x2 corner blocks so half-pixel-center 3x vertical downsampling (1536->512,
	// fy(0)=1.0, fy(511)=1534.0) samples solidly inside each corner patch.
	mut rgba_prod := []u8{len: 968 * 1536 * 4}
	for dy := 0; dy < 2; dy++ {
		for dx := 0; dx < 2; dx++ {
			tl := (dy * 968 + dx) * 4
			rgba_prod[tl] = 25
			rgba_prod[tl + 1] = 130
			rgba_prod[tl + 2] = 240
			rgba_prod[tl + 3] = 12
			br := ((1535 - dy) * 968 + (967 - dx)) * 4
			rgba_prod[br] = 210
			rgba_prod[br + 1] = 60
			rgba_prod[br + 2] = 15
			rgba_prod[br + 3] = 0
		}
	}
	src_prod := core.DecodedPixels{
		pixels:   rgba_prod
		width:    968
		height:   1536
		channels: 4
		mime:     'image/png'
	}
	hints512 := gpu_pipeline.multi_normalize_control_maps_rgb([src_prod], 512, 512)!
	assert hints512.len == 1 && hints512[0].len == 3 * 512 * 512
	mut ch_h := 512
	mut ch_w := 512
	for st in classic_controlnet_hint_strides() {
		ch_h = (ch_h - 1) / st + 1
		ch_w = (ch_w - 1) / st + 1
	}
	assert ch_h == 64 && ch_w == 64
	inv255 := f32(1.0 / 255.0)
	assert hints512[0][0] == f32(25) * inv255
	assert hints512[0][512 * 512] == f32(130) * inv255
	assert hints512[0][2 * 512 * 512] == f32(240) * inv255
	last_hw := 512 * 512 - 1
	assert hints512[0][last_hw] == f32(210) * inv255
	assert hints512[0][512 * 512 + last_hw] == f32(60) * inv255
	assert hints512[0][2 * 512 * 512 + last_hw] == f32(15) * inv255

	// 3. Multi-stage dim change with mixed c=1 grayscale and c=2 gray+alpha maps.
	gray1 := core.DecodedPixels{
		pixels:   [u8(0), 127, 255, 64]
		width:    2
		height:   2
		channels: 1
		mime:     'image/png'
	}
	gray2 := core.DecodedPixels{
		pixels:   [u8(50), 10, 100, 200, 150, 30, 200, 255]
		width:    2
		height:   2
		channels: 2
		mime:     'image/png'
	}
	stage_a := gpu_pipeline.multi_normalize_control_maps_rgb([gray1, gray2], 32, 32)!
	stage_b := gpu_pipeline.multi_normalize_control_maps_rgb([gray1, gray2], 96, 64)!
	assert stage_a.len == 2 && stage_a[0].len == 3 * 32 * 32 && stage_a[1].len == 3 * 32 * 32
	assert stage_b.len == 2 && stage_b[0].len == 3 * 96 * 64 && stage_b[1].len == 3 * 96 * 64
	assert stage_b[1][0] == stage_b[1][96 * 64] && stage_b[1][0] == stage_b[1][2 * 96 * 64]

	// 4. Invalid inputs fail closed.
	if _ := gpu_pipeline.multi_normalize_control_maps_rgb([]core.DecodedPixels{}, 64, 64) {
		assert false, 'expected empty maps rejection'
	}
	if _ := gpu_pipeline.multi_normalize_control_maps_rgb([gray1], 0, 64) {
		assert false, 'expected zero target_w rejection'
	}
	if _ := gpu_pipeline.multi_normalize_control_maps_rgb([gray1], 64, -8) {
		assert false, 'expected negative target_h rejection'
	}
	empty_px := core.DecodedPixels{
		pixels:   []u8{}
		width:    4
		height:   4
		channels: 3
	}
	if _ := gpu_pipeline.multi_normalize_control_maps_rgb([empty_px], 64, 64) {
		assert false, 'expected empty pixels rejection'
	}
	bad_ch := core.DecodedPixels{
		pixels:   [u8(1), 2, 3, 4, 5]
		width:    1
		height:   1
		channels: 5
	}
	if _ := gpu_pipeline.multi_normalize_control_maps_rgb([bad_ch], 64, 64) {
		assert false, 'expected bad channels rejection'
	}
}

// Scope: Verify per-encoder CLIP padding IDs (CLIP-L=49407 EOS, OpenCLIP-G=0).
// Targets: multi_tokenize_clip_ids with clip_l_config() and clip_g_config().
// Invariants: Both wrap content in BOS=49406 / EOS=49407 to len=77; trailing pad slots
//             match each encoder's pad_token_id without cross-contaminating SDXL/SD3.5.
fn test_multi_tokenize_clip_ids_pad_per_encoder() {
	mut bpe_vocab := map[string]u32{}
	bpe_vocab['c'] = 10
	bpe_vocab['a'] = 11
	bpe_vocab['t'] = 12
	bpe := tokenizer.new_bpe_tokenizer(bpe_vocab, []string{}, map[string]u32{})
	empty_patch := core.PromptEmbeddingPatch{}

	clip_l := cpu_arch_te.clip_l_config()
	clip_g := cpu_arch_te.clip_g_config()
	assert clip_l.pad_token_id == u32(49407)
	assert clip_g.pad_token_id == u32(0)

	ids_l := gpu_pipeline.multi_tokenize_clip_ids(&bpe, 'cat', &clip_l, &empty_patch)!
	ids_g := gpu_pipeline.multi_tokenize_clip_ids(&bpe, 'cat', &clip_g, &empty_patch)!
	assert ids_l.len == 77 && ids_g.len == 77
	assert ids_l[0] == 49406 && ids_g[0] == 49406
	assert ids_l[1] == 10 && ids_g[1] == 10
	assert ids_l[2] == 11 && ids_g[2] == 11
	assert ids_l[3] == 12 && ids_g[3] == 12
	assert ids_l[4] == 49407 && ids_g[4] == 49407
	for i := 5; i < 77; i++ {
		assert ids_l[i] == 49407, 'CLIP-L pad slot ${i}=${ids_l[i]} != 49407'
		assert ids_g[i] == 0, 'OpenCLIP-G pad slot ${i}=${ids_g[i]} != 0'
	}
}

// Test: test_gct_format_clip_nonfinite_error_and_need_pooled_gating
// Purpose: Verify CLIP non-finite fail-path diagnostics and need_pooled gating contract.
// Covers: gct_format_clip_nonfinite_error fields, skip-after-target_layer guard, and caller wiring.
// Invariants: Exact hidden_nf/pooled_nf breakdown; SD1.5/SDXL CLIP-L set need_pooled=false; OpenCLIP-G/SD3.5/FLUX.1 set true.
fn test_gct_format_clip_nonfinite_error_and_need_pooled_gating() {
	msg := gpu_sd_flux.gct_format_clip_nonfinite_error('gpu_clip_encode_prompt: detected 768 accumulated non-finite BF16 elements',
		0, 768, 1, true, true, 77, 12, 768, 768)
	assert msg.contains('hidden_nf=0')
	assert msg.contains('pooled_nf=768')
	assert msg.contains('clip_skip=1')
	assert msg.contains('use_penultimate=true')
	assert msg.contains('need_pooled=true')
	assert msg.contains('seq_len=77')
	assert msg.contains('eos_pos=12')
	assert msg.contains('h=768')
	assert msg.contains('pooled_dim=768')

	te_src := os.read_file('src/diffusion/gpu_sd_flux/gpu_te_clip_t5.v') or { panic(err) }
	assert te_src.contains('if capture_layer && !need_pooled && li > target_layer')
	assert te_src.contains('need_final_ln_on_x := need_pooled || !capture_layer')
	assert te_src.contains('if need_pooled {\n\t\tgpu_weights.check_finite_bf16_accum(d_pooled')

	multi_src := os.read_file('src/diffusion/gpu_pipeline/gpu_pipeline_multi.v') or { panic(err) }
	assert multi_src.contains('clip_l_need_pooled := rt.arch != .sd15 && rt.arch != .sdxl')
	multi_ext_src := os.read_file('src/diffusion/gpu_pipeline/gpu_pipeline_multi_ext.v') or { panic(err) }
	assert multi_ext_src.contains('clip_l_need_pooled := rt.arch != .sd15 && rt.arch != .sdxl')
}

// Test: test_sdxl_distilled_trailing_sigmas_and_detection
// Purpose: Verify distilled SDXL/SD1.5 detection and full-DDPM trailing sigma selection.
// Covers: is_distilled_diffusion_model, build_full_ddpm_trailing_sigmas, multi_resolve_schedule_sigmas_ext.
// Invariants: steps=4/8 yield strictly decreasing trailing DDPM sigmas ending in 0.0, distinct from Karras.
fn test_sdxl_distilled_trailing_sigmas_and_detection() {
	assert gpu_pipeline.is_distilled_diffusion_model('RealVisXL_V5.0_Lightning_EXL3-5bit')
	assert !gpu_pipeline.is_distilled_diffusion_model('RealVisXL_V5.0')
	assert gpu_pipeline.is_distilled_diffusion_model('/models/sdxl-turbo/model.safetensors')
	assert gpu_pipeline.is_distilled_diffusion_model('sdxl_hyper_4step')
	assert gpu_pipeline.is_distilled_diffusion_model('sd15_lcm')
	assert gpu_pipeline.is_distilled_diffusion_model('sdxl_dmd2')
	assert gpu_pipeline.is_distilled_diffusion_model('sdxl_dmd')

	st_karras := core.WorkflowStage{
		scheduler: .karras
	}
	for steps in [4, 8] {
		s_dist, dts_dist := gpu_pipeline.multi_resolve_schedule_sigmas_ext(.sdxl, st_karras, steps, 4096,
			true)!
		s_karras, _ := gpu_pipeline.multi_resolve_schedule_sigmas_ext(.sdxl, st_karras, steps, 4096,
			false)!
		assert s_dist.len == steps + 1
		assert dts_dist.len == steps
		assert s_dist[steps] == 0.0
		assert s_dist[0] == cpu_arch.sd_unet_ddpm_sigma_table[999]
		mut any_diff := false
		for i := 0; i < steps; i++ {
			assert s_dist[i] > s_dist[i + 1], 'expected strictly decreasing at ${i}: ${s_dist[i]} <= ${s_dist[i + 1]}'
			assert math.abs(dts_dist[i] - (s_dist[i + 1] - s_dist[i])) < 1e-12
			if math.abs(s_dist[i] - s_karras[i]) > 1e-6 {
				any_diff = true
			}
		}
		assert any_diff, 'distilled trailing sigmas for steps=${steps} must differ from Karras'
	}
}
