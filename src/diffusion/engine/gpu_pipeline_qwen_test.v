// Scope: CPU-safe unit tests for Qwen-Image GPU pipeline path resolution,
//        default-DENY loader guards, runtime free() idempotency, and pure helpers.
// Targets: resolve_qwen_dit_dir, load_gpu_qwen_runtime, GpuQwenImageRuntime.free,
//          BF16/F16 helpers, 3D mRoPE positions, latent packing, and mask blending.
// Invariants: zero silent fallbacks, exact resolution precedence, idempotent free.
module engine

import os
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_pipeline
import diffusion.gpu_qwen
import diffusion.gpu_weights
import diffusion.guidance
import diffusion.imaging

fn qpt_temp_dir(tag string) string {
	d := os.join_path(os.temp_dir(), 'esv_qwen_gpu_pipe_cpu_${tag}_${os.getpid()}')
	os.rmdir_all(d) or {}
	os.mkdir_all(d) or { panic(err) }
	return d
}

fn test_resolve_qwen_dit_dir_layouts_and_missing() {
	base := qpt_temp_dir('dit_resolve')
	defer {
		os.rmdir_all(base) or {}
	}

	// Empty path and non-existent dir must default-DENY.
	if _ := gpu_pipeline.resolve_qwen_dit_dir('') {
		assert false, 'empty model_dir must fail'
	}
	if _ := gpu_pipeline.resolve_qwen_dit_dir(os.join_path(base, 'missing')) {
		assert false, 'missing model_dir must fail'
	}

	// Empty existing dir must default-DENY.
	empty := os.join_path(base, 'empty')
	os.mkdir_all(empty) or { panic(err) }
	if _ := gpu_pipeline.resolve_qwen_dit_dir(empty) {
		assert false, 'empty dir without manifest/config must fail'
	}

	// 1. transformer/config.json
	d_tcfg := os.join_path(base, 'tcfg')
	os.mkdir_all(os.join_path(d_tcfg, 'transformer')) or { panic(err) }
	os.write_file(os.join_path(d_tcfg, 'transformer', 'config.json'), '{}') or { panic(err) }
	assert (gpu_pipeline.resolve_qwen_dit_dir(d_tcfg) or { panic(err) }) == os.join_path(d_tcfg, 'transformer')

	// 2. transformer/quantization.json
	d_tq := os.join_path(base, 'tq')
	os.mkdir_all(os.join_path(d_tq, 'transformer')) or { panic(err) }
	os.write_file(os.join_path(d_tq, 'transformer', 'quantization.json'), '{}') or { panic(err) }
	assert (gpu_pipeline.resolve_qwen_dit_dir(d_tq) or { panic(err) }) == os.join_path(d_tq, 'transformer')

	// 3. 3bit/, 4bit/, 5bit/
	for sub in ['3bit', '4bit', '5bit'] {
		d_sub := os.join_path(base, 'm_${sub}')
		os.mkdir_all(os.join_path(d_sub, sub)) or { panic(err) }
		os.write_file(os.join_path(d_sub, sub, 'quantization.json'), '{}') or { panic(err) }
		assert (gpu_pipeline.resolve_qwen_dit_dir(d_sub) or { panic(err) }) == os.join_path(d_sub, sub)
	}

	// 4. Flat quantization.json takes priority over subdirs.
	d_flat := os.join_path(base, 'flat')
	os.mkdir_all(os.join_path(d_flat, '5bit')) or { panic(err) }
	os.write_file(os.join_path(d_flat, '5bit', 'quantization.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(d_flat, 'quantization.json'), '{}') or { panic(err) }
	assert (gpu_pipeline.resolve_qwen_dit_dir(d_flat) or { panic(err) }) == d_flat
}

fn test_load_gpu_qwen_runtime_default_deny_guards() {
	base := qpt_temp_dir('load_guards')
	defer {
		os.rmdir_all(base) or {}
	}
	os.mkdir_all(os.join_path(base, '5bit')) or { panic(err) }
	os.write_file(os.join_path(base, '5bit', 'quantization.json'), '{}') or { panic(err) }

	// Unsupported architecture must fail.
	if _ := gpu_pipeline.load_gpu_qwen_runtime(base, '', .sdxl) {
		assert false, 'non-Qwen arch must fail'
	}

	// Missing text_encoder dir (default and explicit) must fail.
	if _ := gpu_pipeline.load_gpu_qwen_runtime(base, '', .qwen_image_21) {
		assert false, 'missing default text_encoder dir must fail'
	}
	if _ := gpu_pipeline.load_gpu_qwen_runtime(base, os.join_path(base, 'no_te'), .qwen_image_21) {
		assert false, 'missing explicit text_encoder dir must fail'
	}

	// Create text_encoder dir; missing vae dir must fail.
	os.mkdir_all(os.join_path(base, 'text_encoder')) or { panic(err) }
	if _ := gpu_pipeline.load_gpu_qwen_runtime(base, '', .qwen_image_21) {
		assert false, 'missing vae dir must fail'
	}

	// Create empty vae dir; missing diffusion_pytorch_model.safetensors must fail.
	os.mkdir_all(os.join_path(base, 'vae')) or { panic(err) }
	if _ := gpu_pipeline.load_gpu_qwen_runtime(base, '', .qwen_image_21) {
		assert false, 'missing vae safetensors must fail'
	}
}

fn test_gpu_qwen_runtime_free_idempotent() {
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch: .qwen_image_21
	}
	rt.free()
	rt.free()
	assert !rt.has_stream
	assert rt.d_nonfinite == unsafe { nil }
	assert rt.te_weights == unsafe { nil }
	assert rt.dit_weights == unsafe { nil }
	assert rt.vae_weights == unsafe { nil }
	assert rt.controlnet_weights == unsafe { nil }
}

fn test_qwen_gpu_pipeline_pure_helpers() {
	// Patchify/unpatchify latent round-trip exactness and finiteness.
	mut lat := []f32{len: 64 * 4}
	for i := 0; i < lat.len; i++ {
		lat[i] = f32((i % 13) - 6) * 0.1
	}
	toks, pw, ph := cpu_arch.patchify_latents_f32(lat, 64, 2, 2, 2) or { panic(err) }
	assert pw == 1 && ph == 1 && toks.len == 64 * 4
	unpacked := cpu_arch.unpatchify_latents_f32(toks, 64, pw, ph, 2) or { panic(err) }
	assert unpacked.len == lat.len
	assert unpacked == lat
	cpu_arch_te.assert_all_finite_f32(unpacked, 'unpacked') or { panic(err) }

	// Fail-fast guards for generate_gpu, load_controlnet_weights, and gpu_qwen_dit_build_prefix_kv.
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch: .qwen_image_21
	}
	empty_patch := core.PromptEmbeddingPatch{}
	mut failed := false
	rt.load_controlnet_weights('') or { failed = true }
	assert failed
	failed = false
	_ = rt.generate_gpu(&core.WorkflowPlan{}, 1, none, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{},
		0, &empty_patch, false) or {
		failed = true
		core.EncodedImage{}
	}
	assert failed
	failed = false
	mut dummy_w := gpu_weights.GpuModelWeights{}
	_ = gpu_qwen.gpu_qwen_dit_build_prefix_kv(mut dummy_w, unsafe { nil }, unsafe { nil }, 0,
		map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, unsafe { nil }) or {
		failed = true
		gpu_qwen.GpuQwenPrefixKvCache{}
	}
	assert failed

	// Pixel mask blending: black mask preserves init, white mask keeps generated.
	gen := [u8(200), 100, 50, 200, 100, 50]
	init_img := core.DecodedPixels{
		pixels:   [u8(10), 20, 30, 10, 20, 30]
		width:    2
		height:   1
		channels: 3
		mime:     'image/png'
	}
	mask_img := core.DecodedPixels{
		pixels:   [u8(0), 0, 0, 255, 255, 255]
		width:    2
		height:   1
		channels: 3
		mime:     'image/png'
	}
	blended := gpu_pipeline.qp_blend_output_pixels(gen, 2, 1, 3, init_img, mask_img, 1.0, core.SoftBlendConfig{})!
	assert blended == [u8(10), 20, 30, 200, 100, 50]
	// Without mask, qp_blend_output_pixels returns gen unchanged (zero double-denoise ghosting).
	unmasked := gpu_pipeline.qp_blend_output_pixels(gen, 2, 1, 3, init_img, none, 0.5, core.SoftBlendConfig{})!
	assert unmasked == gen
}

fn test_qwen_fixes_cpu_invariants() {
	// 1. tile_overlaps_for_index computes exact overlap for clamped final tile.
	starts := cpu_arch.tile_axis_starts_checked(100, 64, 8) or { panic(err) }
	assert starts == [0, 36]
	ov_l0, ov_r0 := cpu_arch.tile_overlaps_for_index(0, starts, 64)
	ov_l1, ov_r1 := cpu_arch.tile_overlaps_for_index(1, starts, 64)
	assert ov_l0 == 0 && ov_r0 == 28 && ov_l1 == 28 && ov_r1 == 0

	// 2. RNE f32->bf16 rounds half-to-even instead of truncating.
	// 1.0 + 2^-8 (0x3F808000): midpoint between 0x3F80 (even) and 0x3F81 (odd) -> 0x3F80.
	assert helper_qp_f32_to_bf16_rne(f32(1.0 + 1.0 / 256.0)) == u16(0x3F80)
	// 1.0 + 3*2^-8 (0x3F818000): midpoint between 0x3F81 (odd) and 0x3F82 (even) -> 0x3F82.
	assert helper_qp_f32_to_bf16_rne(f32(1.0 + 3.0 / 256.0)) == u16(0x3F82)

	// 3. Resize init_image and downsample mask to latent grid.
	src := core.DecodedPixels{
		pixels:   [u8(0), 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255]
		width:    2
		height:   2
		channels: 3
		mime:     'image/png'
	}
	rs := gpu_pipeline.normalize_init_image_rgb(&src, 4, 4)!
	rs_canon := imaging.mask_resize_bilinear(&src, 4, 4)
	assert rs.width == 4 && rs.height == 4 && rs.pixels.len == 48
	assert rs.pixels == rs_canon.pixels
	lm := gpu_pipeline.qp_downsample_mask_to_latent(&src, 1, 2)
	assert lm.len == 2 && lm[0] == 0.0 && lm[1] == 1.0

	// 4. Zero-terminal-SNR sigmas end strictly at 0.0 and remain monotone.
	zs := gpu_pipeline.qp_apply_zero_snr_sigmas([1.0, 0.75, 0.5, 0.25, 0.0]) or { panic(err) }
	assert zs.len == 5 && zs[4] == 0.0
	for i := 0; i < zs.len - 1; i++ {
		assert zs[i] >= zs[i + 1]
	}

	// 5. Production tokenizer path rejects nil tokenizer (default-DENY).
	mut nil_rejected := false
	_, _, _ = gpu_qwen.qte_tokenize_prompt_with_drop_ex(unsafe { nil }, 'hello', unsafe { nil }, 1000,
		false) or {
		nil_rejected = true
		[]int{}, 0, []int{}
	}
	assert nil_rejected

	// 6. ControlNet rejects multiple control_maps and missing unit weights.
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch:           .qwen_image_21
		has_controlnet: true
	}
	mut scope := gpu_weights.GpuBufScope{}
	mut multi_rejected := false
	_, _ = gpu_pipeline.qp_prepare_controlnet_residuals(mut rt, &core.WorkflowStage{}, [core.EncodedImage{}, core.EncodedImage{}],
		2, 2, mut scope) or {
		multi_rejected = true
		[]voidptr{}, false
	}
	assert multi_rejected
	mut no_unit_rejected := false
	_, _ = gpu_pipeline.qp_prepare_controlnet_residuals(mut rt, &core.WorkflowStage{}, [core.EncodedImage{}], 2, 2,
		mut scope) or {
		no_unit_rejected = true
		[]voidptr{}, false
	}
	assert no_unit_rejected
}

fn helper_qp_f32_to_bf16_rne(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn test_blend_multi_control_maps_f32_and_fun_weights() {
	red := core.DecodedPixels{
		pixels:   [u8(200), 0, 0, 200, 0, 0, 200, 0, 0, 200, 0, 0]
		width:    2
		height:   2
		channels: 3
		mime:     'image/png'
	}
	blue := core.DecodedPixels{
		pixels:   [u8(0), 0, 100, 0, 0, 100, 0, 0, 100, 0, 0, 100]
		width:    2
		height:   2
		channels: 3
		mime:     'image/png'
	}
	u0 := core.ControlNetUnit{
		model:          'edge'
		enabled:        true
		weight:         0.75
		guidance_start: 0.0
		guidance_end:   1.0
		resize_mode:    .just_resize
	}
	u1 := core.ControlNetUnit{
		model:          'depth'
		enabled:        true
		weight:         0.25
		guidance_start: 0.0
		guidance_end:   1.0
		resize_mode:    .just_resize
	}
	blended := gpu_pipeline.blend_multi_control_maps_f32([red, blue], [u0, u1], 2, 2, f32(0.5))!
	assert blended.width == 2 && blended.height == 2 && blended.channels == 3
	// Normalized blend: 0.75 * [200,0,0] + 0.25 * [0,0,100] = [150, 0, 25].
	assert blended.pixels[0] == 150 && blended.pixels[1] == 0 && blended.pixels[2] == 25

	// Single-unit blend equals input exactly.
	single := gpu_pipeline.blend_multi_control_maps_f32([red], [u0], 2, 2, f32(0.5))!
	assert single.pixels == red.pixels

	// Zero-weight units yield safe all-zero map.
	zero_u := core.ControlNetUnit{
		...u0
		weight: 0.0
	}
	z_out := gpu_pipeline.blend_multi_control_maps_f32([red], [zero_u], 2, 2, f32(0.5))!
	for b in z_out.pixels {
		assert b == 0
	}

	// Fun multi-unit layer weights sum enabled units safely capped at 4.0.
	fw := gpu_pipeline.qp_fun_control_weights_for_step(&core.WorkflowStage{
		controlnets: [u0, u1]
	}, 4, f32(0.5))!
	assert fw.len == 4
	for wv in fw {
		assert wv > 0.0 && wv <= 4.0
	}

	// Default-DENY on length mismatch or negative weight.
	if _ := gpu_pipeline.blend_multi_control_maps_f32([red, blue], [u0], 2, 2, f32(0.5)) {
		assert false, 'expected imgs/units length mismatch rejection'
	}
	bad_u := core.ControlNetUnit{
		...u0
		weight: -0.5
	}
	if _ := gpu_pipeline.blend_multi_control_maps_f32([red], [bad_u], 2, 2, f32(0.5)) {
		assert false, 'expected negative weight rejection'
	}
}

struct QwenExtTestCounter {
mut:
	n int
}

struct QwenExtTestPreviews {
mut:
	items []string
}

fn test_qwen_ext_prompt_schedule_and_cache_hits() {
	// [from:to:when] switching + host cache hit/miss accounting.
	req := core.ImageGenRequest{
		model:   'qwen21'
		prompt:  '[red vase:blue lamp:0.5]'
		width:   16
		height:  16
		steps:   4
		sampler: .euler
	}
	plan := build_workflow_plan(req, .qwen_image_21)!
	sched := gpu_pipeline.qp_compile_stage_prompt_schedule(&plan, 4)!
	assert sched.len == 2
	assert sched[0].step == 0 && sched[0].prompt == 'red vase'
	assert sched[1].step == 2 && sched[1].prompt == 'blue lamp'

	mut cache := gpu_pipeline.QwenHostPromptCache{}
	mut encode_calls := &QwenExtTestCounter{}
	enc := fn [mut encode_calls] (p string) ![]f32 {
		encode_calls.n++
		return [f32(p.len), f32(encode_calls.n)]
	}
	mut seen := []string{}
	for step := 0; step < 4; step++ {
		p := gpu_pipeline.qp_resolve_scheduled_prompt(sched, plan.prompt, step)
		seen << p
		emb := cache.get_or_encode(p, enc)!
		assert emb.len == 2
	}
	assert seen == ['red vase', 'red vase', 'blue lamp', 'blue lamp']
	assert encode_calls.n == 2
	assert cache.misses == 2
	assert cache.hits == 2

	// Alternating [a|b] syntax compiled directly via qp_compile_stage_prompt_schedule.
	alt_plan := core.WorkflowPlan{
		prompt: '[cat|dog]'
	}
	alt_sched := gpu_pipeline.qp_compile_stage_prompt_schedule(&alt_plan, 4)!
	assert alt_sched.len == 4
	assert gpu_pipeline.qp_resolve_scheduled_prompt(alt_sched, '', 0) == 'cat'
	assert gpu_pipeline.qp_resolve_scheduled_prompt(alt_sched, '', 1) == 'dog'
	assert gpu_pipeline.qp_resolve_scheduled_prompt(alt_sched, '', 2) == 'cat'
	assert gpu_pipeline.qp_resolve_scheduled_prompt(alt_sched, '', 3) == 'dog'
}

fn test_qp_prompt_cache_key_and_seed_borrowed_keyed() {
	patch_a := core.PromptEmbeddingPatch{
		cleaned_prompt:  'red vase'
		hidden_dim:      4
		embedding_names: ['ti_a']
		slices:          [
			core.EmbeddingPatchSlice{
				token_pos:  1
				trigger:    'ti_a'
				weight:     1.0
				vectors:    [f32(0.5), 0.25, -0.25, 0.75]
				num_tokens: 1
				hidden_dim: 4
			},
		]
	}
	patch_b := core.PromptEmbeddingPatch{
		cleaned_prompt:  'red vase'
		hidden_dim:      4
		embedding_names: ['ti_b']
		slices:          [
			core.EmbeddingPatchSlice{
				token_pos:  1
				trigger:    'ti_b'
				weight:     1.0
				vectors:    [f32(0.5), 0.25, -0.25, 0.75]
				num_tokens: 1
				hidden_dim: 4
			},
		]
	}
	cutoff_a := core.AttributeCutoff{
		targets: ['red']
		padding: '_'
		weight:  0.8
	}
	cutoff_b := core.AttributeCutoff{
		targets: ['blue']
		padding: '_'
		weight:  0.8
	}

	k_base := gpu_pipeline.qp_prompt_cache_key('red vase', &patch_a, &cutoff_a, f32(0.25))
	k_same := gpu_pipeline.qp_prompt_cache_key('red vase', &patch_a, &cutoff_a, f32(0.25))
	assert k_base == k_same
	assert k_base.len == 64

	k_prompt := gpu_pipeline.qp_prompt_cache_key('blue lamp', &patch_a, &cutoff_a, f32(0.25))
	k_patch := gpu_pipeline.qp_prompt_cache_key('red vase', &patch_b, &cutoff_a, f32(0.25))
	k_patch_nil := gpu_pipeline.qp_prompt_cache_key('red vase', unsafe { nil }, &cutoff_a, f32(0.25))
	k_cutoff := gpu_pipeline.qp_prompt_cache_key('red vase', &patch_a, &cutoff_b, f32(0.25))
	k_cutoff_nil := gpu_pipeline.qp_prompt_cache_key('red vase', &patch_a, unsafe { nil }, f32(0.25))
	k_tome := gpu_pipeline.qp_prompt_cache_key('red vase', &patch_a, &cutoff_a, f32(0.5))

	assert k_prompt != k_base
	assert k_patch != k_base
	assert k_patch_nil != k_base
	assert k_cutoff != k_base
	assert k_cutoff_nil != k_base
	assert k_tome != k_base

	mut cache := gpu_pipeline.QwenPromptEmbCache{}
	seeded_buf := gpu_weights.GpuTensorBuf{
		shape: [3, 4]
	}
	cache.seed_borrowed_keyed('red vase', &patch_a, &cutoff_a, f32(0.25), seeded_buf, u64(0xCAFEBABE), 3)
	assert cache.owned_ptrs.len == 0
	assert cache.entries.len == 1

	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch: .qwen_image_21
	}
	hit := cache.get_or_encode(mut rt, 'red vase', &patch_a, &cutoff_a, f32(0.25))!
	assert hit.hash == u64(0xCAFEBABE)
	assert hit.length == 3
	assert cache.hits == 1
	assert cache.misses == 0

	// Differing tome_ratio misses composite key and fails closed without GPU runtime.
	mut tome_missed := false
	_ = cache.get_or_encode(mut rt, 'red vase', &patch_a, &cutoff_a, f32(0.5)) or {
		tome_missed = true
		gpu_pipeline.QwenPromptEmbCacheEntry{}
	}
	assert tome_missed
	assert cache.misses == 1

	// Differing attribute_cutoff misses composite key and fails closed without GPU runtime.
	mut cutoff_missed := false
	_ = cache.get_or_encode(mut rt, 'red vase', &patch_a, &cutoff_b, f32(0.25)) or {
		cutoff_missed = true
		gpu_pipeline.QwenPromptEmbCacheEntry{}
	}
	assert cutoff_missed
	assert cache.misses == 2
	assert cache.hits == 1
	assert cache.owned_ptrs.len == 0
}

fn test_qwen_ext_latent_preview_intervals() {
	assert !gpu_pipeline.qp_should_emit_preview(0, 5, 0)
	assert !gpu_pipeline.qp_should_emit_preview(-1, 5, 1)
	assert !gpu_pipeline.qp_should_emit_preview(5, 5, 1)
	mut fired := []int{}
	for i := 0; i < 5; i++ {
		if gpu_pipeline.qp_should_emit_preview(i, 5, 2) {
			fired << i
		}
	}
	// interval=2 on 5 steps fires at steps 2, 4, and final 5 (indices 1, 3, 4).
	assert fired == [1, 3, 4]

	mut got_b64 := &QwenExtTestPreviews{}
	cb := fn [mut got_b64] (b64 string) {
		got_b64.items << b64
	}
	lat := []f32{len: 4 * 2 * 2, init: f32(0.25)}
	assert !(gpu_pipeline.qp_emit_latent_preview(lat, 4, 2, 2, 0, 5, 2, cb)!)
	assert got_b64.items.len == 0
	assert gpu_pipeline.qp_emit_latent_preview(lat, 4, 2, 2, 1, 5, 2, cb)!
	assert gpu_pipeline.qp_emit_latent_preview(lat, 4, 2, 2, 4, 5, 2, cb)!
	assert got_b64.items.len == 2 && got_b64.items[0].len > 16 && got_b64.items[1].len > 16
	if _ := gpu_pipeline.qp_emit_latent_preview(lat, 4, 2, 2, 1, 5, 2, unsafe { nil }) {
		assert got_b64.items.len == 2
	}
	// Invalid dims propagate explicit error.
	if _ := gpu_pipeline.qp_emit_latent_preview([f32(1.0)], 4, 2, 2, 0, 1, 1, cb) {
		assert false, 'mismatched latent length must error'
	}
}

fn test_qwen_ext_regional_ref_cutoff_tome_and_control_lora() {
	// 1. regional_zones spatial blending (left zone vs right zone).
	zones := [
		core.PromptZone{
			x1:      0.0
			y1:      0.0
			x2:      0.5
			y2:      1.0
			prompt:  'left'
			weight:  1.0
			feather: 0.0
		},
		core.PromptZone{
			x1:      0.5
			y1:      0.0
			x2:      1.0
			y2:      1.0
			prompt:  'right'
			weight:  1.0
			feather: 0.0
		},
	]
	base := [f32(0.0), 0.0, 0.0, 0.0]
	zp0 := [f32(10.0), 10.0, 10.0, 10.0]
	zp1 := [f32(20.0), 20.0, 20.0, 20.0]
	reg := gpu_pipeline.qp_apply_regional_zones_f32(base, [zp0, zp1], zones, 1, 2, 2)!
	assert math.abs(f64(reg[0] - 10.0)) < 1e-5
	assert math.abs(f64(reg[1] - 20.0)) < 1e-5
	assert math.abs(f64(reg[2] - 10.0)) < 1e-5
	assert math.abs(f64(reg[3] - 20.0)) < 1e-5
	if _ := gpu_pipeline.qp_apply_regional_zones_f32(base, [zp0], zones, 1, 2, 2) {
		assert false, 'zone_preds length mismatch must fail'
	}

	// 2. reference_guide AdaIN in flow coordinates transfers reference mean/std to x0.
	cur_lat := [f32(1.0), 1.0, 1.0, 1.0]
	cond_v := [f32(0.0), 1.0, 2.0, 3.0]
	uncond_v := [f32(0.5), 0.5, 1.5, 2.5]
	ref_lat := [f32(4.0), 6.0, 8.0, 10.0]
	ac, au := gpu_pipeline.qp_apply_reference_adain_flow_f32(cond_v, uncond_v, cur_lat, ref_lat, 1, 4, f32(0.5),
		true, core.ReferenceGuideConfig{
			weight:         1.0
			style_fidelity: 0.5
		})!
	mut x0_mean := 0.0
	for i := 0; i < 4; i++ {
		x0_i := f64(cur_lat[i]) - 0.5 * f64(ac[i])
		x0_mean += x0_i
	}
	assert math.abs(x0_mean / 4.0 - 7.0) < 1e-4, 'AdaIN x0 mean expected 7.0, got ${x0_mean / 4.0}'
	assert ac != cond_v && au != uncond_v
	ic, _ := gpu_pipeline.qp_apply_reference_adain_flow_f32(cond_v, uncond_v, cur_lat, ref_lat, 1, 4, f32(0.5),
		false, core.ReferenceGuideConfig{
			weight: 0.0
		})!
	assert ic == cond_v

	// 3. attribute_cutoff attenuates masked token rows and keeps unmasked rows bit-exact.
	embeds := [
		f32(1.0),
		2.0, // BOS slot
		f32(10.0),
		20.0, // "red" (masked)
		f32(3.0),
		4.0, // "chair" (unmasked)
	]
	cut_out, did_cut := gpu_pipeline.qp_apply_attribute_cutoff_host_f32('red chair', embeds, 3, 2,
		&core.AttributeCutoff{
			targets: ['red']
			weight:  1.0
		})!
	assert did_cut
	// Unmasked rows (BOS=[1,2], chair=[3,4]) mean is [2,3]; masked row shifts to [2,3].
	assert cut_out[0] == 1.0 && cut_out[1] == 2.0
	assert math.abs(f64(cut_out[2] - 2.0)) < 1e-5 && math.abs(f64(cut_out[3] - 3.0)) < 1e-5
	assert cut_out[4] == 3.0 && cut_out[5] == 4.0

	// 4. token_merge_ratio (ToMe) shrinks sequence length and round-trips identical tokens.
	tome_in := [
		f32(1.0),
		0.0,
		f32(1.0),
		0.0,
		f32(0.0),
		1.0,
		f32(0.0),
		1.0,
	]
	mp, merged := gpu_pipeline.qp_apply_tome_to_tokens_f32(tome_in, 4, 2, f32(0.5))!
	assert mp.orig_len == 4 && mp.merged_len == 2 && merged.len == 4
	unm := core.unmerge_tokens_f32(merged, &mp, 2)!
	assert unm == tome_in

	// 5. Control-LoRA adapter merging, cache epoch hashing, and latent hint conditioning.
	a_base := gpu_weights.GpuLoraAdapter{ in_dim: 4, out_dim: 4, rank: 2, scale: 0.5 }
	a_ctrl := gpu_weights.GpuLoraAdapter{ in_dim: 4, out_dim: 4, rank: 4, scale: 0.8 }
	merged_l := gpu_pipeline.qp_merge_lora_maps({
		'b.0': [a_base]
	}, {
		'b.0': [a_ctrl]
		'b.1': [a_ctrl]
	})
	b0 := merged_l['b.0'] or { panic('missing b.0') }
	b1 := merged_l['b.1'] or { panic('missing b.1') }
	assert b0.len == 2 && b1.len == 1
	assert b0[0].rank == 2 && b0[1].rank == 4

	ep0 := gpu_pipeline.qp_effective_lora_epoch(10, map[string][]gpu_weights.GpuLoraAdapter{}, false)
	ep1 := gpu_pipeline.qp_effective_lora_epoch(10, {
		'b.0': [a_ctrl]
	}, true)
	a_ctrl2 := gpu_weights.GpuLoraAdapter{ in_dim: 4, out_dim: 4, rank: 4, scale: 0.9 }
	ep2 := gpu_pipeline.qp_effective_lora_epoch(10, {
		'b.0': [a_ctrl2]
	}, true)
	assert ep0 == 10 && ep1 != ep0 && ep2 != ep1

	h_out := qp_blend_control_hint_latent_f32([f32(1.0), 2.0], [f32(3.0), -1.0], 1, 1, 2, f32(0.5))!
	assert math.abs(f64(h_out[0] - 2.5)) < 1e-6 && math.abs(f64(h_out[1] - 1.5)) < 1e-6

	// Runtime setter/clear + generate_gpu default-DENY when plan.control_lora unbound.
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch: .qwen_image_21
	}
	rt.set_control_lora({
		'b.0': [a_ctrl]
	}, [f32(0.5), 0.25], f32(0.75))!
	rt_b0 := rt.control_loras['b.0'] or { panic('missing rt.control_loras b.0') }
	assert rt.has_control_lora && rt_b0.len == 1 && rt.control_hint.len == 2
	rt.clear_control_lora()
	assert !rt.has_control_lora && rt.control_loras.len == 0 && rt.control_hint.len == 0
	if _ := rt.set_control_lora(map[string][]gpu_weights.GpuLoraAdapter{}, [f32(math.nan())], f32(1.0)) {
		assert false, 'non-finite control_hint must fail'
	}
	mut cb_count := 0
	rt.set_preview_callback(fn [mut cb_count] (_ string) {
		cb_count++
	}, 2)
	assert rt.preview_cb != unsafe { nil } && rt.preview_interval == 2
	rt.free()
	assert !rt.has_control_lora
}

// qp_blend_control_hint_latent_f32 is the CPU reference helper for residual Control-LoRA
// latent hint conditioning (replaced on device by qp_apply_control_hint_device).
fn qp_blend_control_hint_latent_f32(latent []f32, control_hint []f32, ch int, h int, w int, scale f32) ![]f32 {
	if ch <= 0 || h <= 0 || w <= 0 {
		return error('qp_blend_control_hint_latent_f32: invalid dims (${ch}, ${h}, ${w})')
	}
	total := ch * h * w
	if latent.len != total || control_hint.len != total {
		return error('qp_blend_control_hint_latent_f32: shape mismatch latent=${latent.len} hint=${control_hint.len} expected=${total}')
	}
	if !core.is_finite_f32(scale) || scale < f32(-4.0) || scale > f32(4.0) {
		return error('qp_blend_control_hint_latent_f32: scale must be finite in [-4.0, 4.0], got ${scale}')
	}
	for i := 0; i < total; i++ {
		if !core.is_finite_f32(latent[i]) {
			return error('qp_blend_control_hint_latent_f32: non-finite latent at ${i}')
		}
		if !core.is_finite_f32(control_hint[i]) {
			return error('qp_blend_control_hint_latent_f32: non-finite control_hint at ${i}')
		}
	}
	if scale == f32(0.0) {
		return latent.clone()
	}
	mut out := []f32{len: total}
	for i := 0; i < total; i++ {
		v := f32(f64(latent[i]) + f64(scale) * f64(control_hint[i]))
		if !core.is_finite_f32(v) {
			return error('qp_blend_control_hint_latent_f32: non-finite output at ${i}')
		}
		out[i] = v
	}
	return out
}

fn test_normalize_init_image_rgb_and_blend() {
	// 1. c=4 RGBA + non-16-aligned dims (40x56x4 -> 64x64x3) preserves RGB and drops alpha.
	mut rgba40 := []u8{len: 40 * 56 * 4}
	for i := 0; i < 40 * 56; i++ {
		rgba40[i * 4] = u8(12 + (i % 200))
		rgba40[i * 4 + 1] = u8(50 + ((i * 3) % 180))
		rgba40[i * 4 + 2] = u8(90 + ((i * 5) % 150))
		rgba40[i * 4 + 3] = u8(i % 255)
	}
	src_rgba40 := core.DecodedPixels{
		pixels:   rgba40
		width:    40
		height:   56
		channels: 4
		mime:     'image/png'
	}
	norm64 := gpu_pipeline.normalize_init_image_rgb(&src_rgba40, 64, 64)!
	assert norm64.width == 64 && norm64.height == 64 && norm64.channels == 3
	assert norm64.pixels.len == 64 * 64 * 3
	assert norm64.mime == 'image/png'
	assert norm64.pixels[0] == rgba40[0]
	assert norm64.pixels[1] == rgba40[1]
	assert norm64.pixels[2] == rgba40[2]
	mut nz := 0
	for v in norm64.pixels {
		if v > 0 {
			nz++
		}
	}
	assert nz > norm64.pixels.len / 2

	// 2. Real production-reported shape: 968x1536x4 -> 968x1536x3 and -> 960x1536x3.
	mut rgba_prod := []u8{len: 968 * 1536 * 4}
	rgba_prod[0] = 17
	rgba_prod[1] = 143
	rgba_prod[2] = 229
	rgba_prod[3] = 88
	last_px := (968 * 1536 - 1) * 4
	rgba_prod[last_px] = 201
	rgba_prod[last_px + 1] = 77
	rgba_prod[last_px + 2] = 33
	rgba_prod[last_px + 3] = 0
	src_prod := core.DecodedPixels{
		pixels:   rgba_prod
		width:    968
		height:   1536
		channels: 4
		mime:     'image/png'
	}
	norm_same := gpu_pipeline.normalize_init_image_rgb(&src_prod, 968, 1536)!
	assert norm_same.width == 968 && norm_same.height == 1536 && norm_same.channels == 3
	assert norm_same.pixels.len == 968 * 1536 * 3
	assert norm_same.pixels[0] == 17 && norm_same.pixels[1] == 143 && norm_same.pixels[2] == 229
	last_rgb := (968 * 1536 - 1) * 3
	assert norm_same.pixels[last_rgb] == 201 && norm_same.pixels[last_rgb + 1] == 77
	assert norm_same.pixels[last_rgb + 2] == 33

	// 3. c=1 grayscale and c=2 gray+alpha replicate gray cleanly to RGB.
	gray1 := core.DecodedPixels{
		pixels:   [u8(10), 120, 240, 50]
		width:    2
		height:   2
		channels: 1
		mime:     'image/png'
	}
	g1_rgb := gpu_pipeline.normalize_init_image_rgb(&gray1, 2, 2)!
	assert g1_rgb.channels == 3 && g1_rgb.pixels == [u8(10), 10, 10, 120, 120, 120, 240, 240, 240,
		50, 50, 50]

	gray2 := core.DecodedPixels{
		pixels:   [u8(15), 0, 99, 128, 200, 255, 42, 64]
		width:    2
		height:   2
		channels: 2
		mime:     'image/png'
	}
	g2_rgb := gpu_pipeline.normalize_init_image_rgb(&gray2, 2, 2)!
	assert g2_rgb.channels == 3 && g2_rgb.pixels == [u8(15), 15, 15, 99, 99, 99, 200, 200, 200,
		42, 42, 42]

	// 4. c=3 exact size clones cleanly without aliasing source.
	mut rgb3_buf := [u8(1), 2, 3, 4, 5, 6]
	rgb3 := core.DecodedPixels{
		pixels:   rgb3_buf
		width:    2
		height:   1
		channels: 3
		mime:     'image/png'
	}
	c3_same := gpu_pipeline.normalize_init_image_rgb(&rgb3, 2, 1)!
	rgb3_buf[0] = 250
	assert c3_same.pixels[0] == 1 && c3_same.pixels.data != rgb3.pixels.data

	// 5. Invalid inputs fail closed.
	if _ := gpu_pipeline.normalize_init_image_rgb(unsafe { nil }, 4, 4) {
		assert false, 'expected nil image rejection'
	}
	for bad_ch in [0, -1, 5] {
		bad_img := core.DecodedPixels{
			pixels:   [u8(1), 2, 3, 4]
			width:    1
			height:   1
			channels: bad_ch
		}
		if _ := gpu_pipeline.normalize_init_image_rgb(&bad_img, 4, 4) {
			assert false, 'expected invalid channel ${bad_ch} rejection'
		}
	}
	bad_len := core.DecodedPixels{
		pixels:   [u8(1), 2, 3]
		width:    2
		height:   2
		channels: 4
	}
	if _ := gpu_pipeline.normalize_init_image_rgb(&bad_len, 4, 4) {
		assert false, 'expected bad buffer len rejection'
	}
	if _ := gpu_pipeline.normalize_init_image_rgb(&gray1, 0, 4) {
		assert false, 'expected zero target width rejection'
	}
	if _ := gpu_pipeline.normalize_init_image_rgb(&gray1, 4, -2) {
		assert false, 'expected negative target height rejection'
	}

	// 6. qp_blend_output_pixels handles c=4 + mismatched dims, c=1 without cyan tint, and preserves alpha for out_ch=4.
	gen3 := [u8(200), 100, 50, 200, 100, 50, 200, 100, 50, 200, 100, 50]
	mask_keep_left := core.DecodedPixels{
		pixels:   [u8(0), 255]
		width:    2
		height:   1
		channels: 1
	}
	init_rgba_mismatch := core.DecodedPixels{
		pixels:   [u8(10), 20, 30, 128]
		width:    1
		height:   1
		channels: 4
	}
	bl_rgba := gpu_pipeline.qp_blend_output_pixels(gen3, 2, 2, 3, init_rgba_mismatch, mask_keep_left, 1.0,
		core.SoftBlendConfig{})!
	assert bl_rgba[0] == 10 && bl_rgba[1] == 20 && bl_rgba[2] == 30
	assert bl_rgba[3] == 200 && bl_rgba[4] == 100 && bl_rgba[5] == 50

	bl_gray := gpu_pipeline.qp_blend_output_pixels(gen3, 2, 2, 3, gray1, mask_keep_left, 1.0,
		core.SoftBlendConfig{})!
	assert bl_gray[0] == 10 && bl_gray[1] == 10 && bl_gray[2] == 10

	gen4 := [u8(200), 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255]
	bl_alpha := gpu_pipeline.qp_blend_output_pixels(gen4, 2, 2, 4, init_rgba_mismatch, mask_keep_left, 1.0,
		core.SoftBlendConfig{})!
	assert bl_alpha[0] == 10 && bl_alpha[1] == 20 && bl_alpha[2] == 30 && bl_alpha[3] == 128
	assert bl_alpha[4] == 200 && bl_alpha[7] == 255

	// Invalid mask returns gen unchanged (no OOB/panic).
	bad_mask := core.DecodedPixels{
		pixels:   [u8(0)]
		width:    2
		height:   2
		channels: 1
	}
	assert gpu_pipeline.qp_blend_output_pixels(gen3, 2, 2, 3, init_rgba_mismatch, bad_mask, 1.0,
		core.SoftBlendConfig{})! == gen3

	// 4-ch RGBA mask uses canonical luma * alpha (no r==g==b==0 cliff).
	mask_rgba_black := core.DecodedPixels{
		pixels:   [u8(0), 0, 0, 0, 0, 0, 0, 255]
		width:    2
		height:   1
		channels: 4
	}
	bl_rgba_mask := gpu_pipeline.qp_blend_output_pixels(gen3, 2, 2, 3, init_rgba_mismatch, mask_rgba_black,
		1.0, core.SoftBlendConfig{})!
	assert bl_rgba_mask[0] == 10 && bl_rgba_mask[1] == 20 && bl_rgba_mask[2] == 30
	assert bl_rgba_mask[3] == 10 && bl_rgba_mask[4] == 20 && bl_rgba_mask[5] == 30

	// Single-channel gray resize before interpolation prevents RGBA halo cliff:
	// (0,0,0,0) -> 0, (255,255,255,255) -> 255. Upsampling 2x1 -> 4x1 at x=1,2 yields
	// gray 64 (0.25) and 191 (0.75) rather than pre-multiplied RGB*A darkening.
	mask_rgba_halo := core.DecodedPixels{
		pixels:   [u8(0), 0, 0, 0, 255, 255, 255, 255]
		width:    2
		height:   1
		channels: 4
	}
	init_4x1_zero := core.DecodedPixels{
		pixels:   []u8{len: 4 * 1 * 3}
		width:    4
		height:   1
		channels: 3
	}
	gen_4x1_200 := []u8{len: 4 * 1 * 3, init: u8(200)}
	bl_halo := gpu_pipeline.qp_blend_output_pixels(gen_4x1_200, 4, 1, 3, init_4x1_zero, mask_rgba_halo, 1.0,
		core.SoftBlendConfig{})!
	assert bl_halo[0] == 0
	assert bl_halo[3] >= 48 && bl_halo[3] <= 52, 'expected ~50 (0.25*200), got ${bl_halo[3]}'
	assert bl_halo[6] >= 148 && bl_halo[6] <= 152, 'expected ~150 (0.75*200), got ${bl_halo[6]}'
	assert bl_halo[9] == 200

	// 3-ch RGB mask uses luminance (pure green != channel 0).
	mask_rgb_green := core.DecodedPixels{
		pixels:   [u8(0), 0, 0, 0, 255, 0]
		width:    2
		height:   1
		channels: 3
	}
	bl_rgb_mask := gpu_pipeline.qp_blend_output_pixels(gen3, 2, 2, 3, init_rgba_mismatch, mask_rgb_green, 1.0,
		core.SoftBlendConfig{})!
	assert bl_rgb_mask[0] == 10 && bl_rgb_mask[1] == 20 && bl_rgb_mask[2] == 30
	// luma(0,255,0) = 0.587 -> r: 0.587*200 + 0.413*10 = 121.53 -> 122
	assert bl_rgb_mask[3] == 122

	// Bilinear mask upsampling: 2x1 mask [0, 255] -> 4x1 yields smooth ramp (no stair-step).
	init_4x1 := core.DecodedPixels{
		pixels:   [u8(0), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
		width:    4
		height:   1
		channels: 3
	}
	gen_4x1 := []u8{len: 4 * 1 * 3, init: u8(200)}
	bl_bi := gpu_pipeline.qp_blend_output_pixels(gen_4x1, 4, 1, 3, init_4x1, mask_keep_left, 1.0,
		core.SoftBlendConfig{})!
	// Bilinear sample positions: x=0->0, x=1->64 (50), x=2->191 (150), x=3->255 (200).
	assert bl_bi[0] == 0
	assert bl_bi[3] > 35 && bl_bi[3] < 65
	assert bl_bi[6] > 135 && bl_bi[6] < 165
	assert bl_bi[9] == 200

	// 7. normalize_init_image_rgb matches mask_resize_bilinear (half-pixel-center) for 2x1 -> 4x1.
	init_2x1 := core.DecodedPixels{
		pixels:   [u8(0), 0, 0, 255, 255, 255]
		width:    2
		height:   1
		channels: 3
	}
	norm_4x1 := gpu_pipeline.normalize_init_image_rgb(&init_2x1, 4, 1)!
	expected_4x1 := imaging.mask_resize_bilinear(&init_2x1, 4, 1)
	assert norm_4x1.pixels == expected_4x1.pixels
	// Half-pixel-center samples at x=0,1,2,3 yield [0, 64, 191, 255], not align-corners [0, 85, 170, 255].
	assert norm_4x1.pixels[3] >= 60 && norm_4x1.pixels[3] <= 68
	assert norm_4x1.pixels[6] >= 187 && norm_4x1.pixels[6] <= 195

	// 8. qp_blend_output_pixels applies soft_blend consistently with blend_decoded_inpaint_mask.
	soft_cfg := core.SoftBlendConfig{
		enabled:               true
		schedule_bias:         1.0
		transition_contrast:   8.0
		preservation_strength: 0.5
	}
	mid_mask := core.DecodedPixels{
		pixels:   [u8(0), 128, 200, 255]
		width:    4
		height:   1
		channels: 1
	}
	bl_soft_off := gpu_pipeline.qp_blend_output_pixels(gen_4x1, 4, 1, 3, init_4x1, mid_mask, 1.0, core.SoftBlendConfig{
		enabled:               false
		schedule_bias:         1.0
		transition_contrast:   8.0
		preservation_strength: 0.5
	})!
	bl_soft_on := gpu_pipeline.qp_blend_output_pixels(gen_4x1, 4, 1, 3, init_4x1, mid_mask, 1.0, soft_cfg)!
	assert bl_soft_on != bl_soft_off
	mut ref_pixels := gen_4x1.clone()
	imaging.blend_decoded_inpaint_mask(mut ref_pixels, &init_4x1, &mid_mask, 3, soft_cfg)!
	assert bl_soft_on == ref_pixels
}

// Test: qp_normalize_control_map_rgb and blend_multi_control_maps_f32
// Purpose: Verify Qwen Fun-ControlNet maps normalize c=1..4 to exact stage_w x stage_h RGB.
// Covers: .just_resize, .crop, .fill modes on 40x56x4->64x64, grayscale multi-blend, fail-closed checks.
// Invariants: Exact target dims, 3 RGB channels, invalid/nil inputs rejected cleanly.
fn test_qp_normalize_control_map_rgb_and_multi_blend() {
	mut rgba40 := []u8{len: 40 * 56 * 4}
	for i := 0; i < 40 * 56; i++ {
		rgba40[i * 4] = u8(20 + (i % 180))
		rgba40[i * 4 + 1] = u8(60 + ((i * 2) % 160))
		rgba40[i * 4 + 2] = u8(100 + ((i * 3) % 140))
		rgba40[i * 4 + 3] = u8(i % 255)
	}
	src_rgba40 := core.DecodedPixels{
		pixels:   rgba40
		width:    40
		height:   56
		channels: 4
		mime:     'image/png'
	}
	for mode in [core.ControlResizeMode.just_resize, .crop, .fill] {
		out := gpu_pipeline.qp_normalize_control_map_rgb(&src_rgba40, 64, 64, mode)!
		assert out.width == 64 && out.height == 64 && out.channels == 3
		assert out.pixels.len == 64 * 64 * 3
	}
	// .just_resize matches canonical normalize_init_image_rgb exactly.
	jr := gpu_pipeline.qp_normalize_control_map_rgb(&src_rgba40, 64, 64, .just_resize)!
	canon := gpu_pipeline.normalize_init_image_rgb(&src_rgba40, 64, 64)!
	assert jr.pixels == canon.pixels

	// Grayscale c=1 and gray+alpha c=2 blend cleanly without channel errors.
	gray1 := core.DecodedPixels{
		pixels:   [u8(20), 20, 20, 20]
		width:    2
		height:   2
		channels: 1
	}
	gray2 := core.DecodedPixels{
		pixels:   [u8(80), 0, 80, 128, 80, 255, 80, 64]
		width:    2
		height:   2
		channels: 2
	}
	u0 := core.ControlNetUnit{
		model:       'depth'
		enabled:     true
		weight:      1.0
		resize_mode: .just_resize
	}
	u1 := core.ControlNetUnit{
		model:       'canny'
		enabled:     true
		weight:      1.0
		resize_mode: .crop
	}
	bl := gpu_pipeline.blend_multi_control_maps_f32([gray1, gray2], [u0, u1], 8, 8, f32(0.5))!
	assert bl.width == 8 && bl.height == 8 && bl.channels == 3
	assert bl.pixels.len == 8 * 8 * 3
	assert bl.pixels[0] == 50 && bl.pixels[1] == 50 && bl.pixels[2] == 50

	// Fail-closed checks.
	if _ := gpu_pipeline.qp_normalize_control_map_rgb(unsafe { nil }, 8, 8, .just_resize) {
		assert false, 'expected nil rejection'
	}
	if _ := gpu_pipeline.qp_normalize_control_map_rgb(&src_rgba40, 0, 8, .just_resize) {
		assert false, 'expected zero width rejection'
	}
	if _ := gpu_pipeline.qp_normalize_control_map_rgb(&src_rgba40, 8, -4, .crop) {
		assert false, 'expected negative height rejection'
	}
	empty_px := core.DecodedPixels{
		pixels:   []u8{}
		width:    4
		height:   4
		channels: 3
	}
	if _ := gpu_pipeline.qp_normalize_control_map_rgb(&empty_px, 8, 8, .fill) {
		assert false, 'expected empty pixel buffer rejection'
	}
}

fn qpt_write_min_sd15_safetensors(path string) {
	hdr := '{"down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight":{"dtype":"F16","shape":[4,4],"data_offsets":[0,32]}}'
	hdr_bytes := hdr.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut out := []u8{len: 8 + hdr_bytes.len + 32}
	for i in 0 .. 8 {
		out[i] = u8((hdr_len >> (i * 8)) & u64(0xff))
	}
	for i in 0 .. hdr_bytes.len {
		out[8 + i] = hdr_bytes[i]
	}
	os.write_file_array(path, out) or { panic(err) }
}

// Test: Qwen ControlNet encoder fail-closed guards, c=1/2/4 normalization, and arch mismatch.
// Purpose: Verify qp_ctrl_encode_cond_in/hint_block reject non-RGB or wrong-sized inputs,
//          qp_normalize_control_map_rgb normalizes c=1,2,4 non-aligned maps to 3-ch RGB, and
//          an sd15 ControlNet is rejected when active arch is qwen_image_21.
// Invariants: Exact error messages/arch mismatch, zero silent coercion, clean temp cleanup.
fn test_qp_ctrl_guards_normalization_and_arch_mismatch() {
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch:           .qwen_image_21
		has_controlnet: true
	}
	mut scope := gpu_weights.GpuBufScope{}
	stage_w := 32
	stage_h := 32

	// Non-RGB (c=1, c=2, c=4) and wrong-sized RGB inputs must fail closed on both encoders.
	bad_inputs := [
		core.DecodedPixels{
			pixels:   []u8{len: stage_w * stage_h * 1}
			width:    stage_w
			height:   stage_h
			channels: 1
		},
		core.DecodedPixels{
			pixels:   []u8{len: stage_w * stage_h * 2}
			width:    stage_w
			height:   stage_h
			channels: 2
		},
		core.DecodedPixels{
			pixels:   []u8{len: stage_w * stage_h * 4}
			width:    stage_w
			height:   stage_h
			channels: 4
		},
		core.DecodedPixels{
			pixels:   []u8{len: (stage_w - 8) * stage_h * 3}
			width:    stage_w - 8
			height:   stage_h
			channels: 3
		},
		core.DecodedPixels{
			pixels:   []u8{len: stage_w * (stage_h + 8) * 3}
			width:    stage_w
			height:   stage_h + 8
			channels: 3
		},
	]
	for bad in bad_inputs {
		mut cond_rej := false
		_ = gpu_pipeline.qp_ctrl_encode_cond_in(mut rt, &bad, stage_w, stage_h, 2, 2, mut scope) or {
			cond_rej = err.msg().contains('expected normalized RGB')
			unsafe { nil }
		}
		assert cond_rej, 'cond_in must reject ${bad.width}x${bad.height}x${bad.channels}'
		mut hint_rej := false
		_ = gpu_pipeline.qp_ctrl_encode_hint_block(mut rt, &bad, stage_w, stage_h, 2, 2, mut scope) or {
			hint_rej = err.msg().contains('expected normalized RGB')
			unsafe { nil }
		}
		assert hint_rej, 'hint_block must reject ${bad.width}x${bad.height}x${bad.channels}'
	}

	// Non-aligned c=1, c=2, c=4 control maps normalize cleanly to 3-channel RGB at (stage_w, stage_h).
	for ch in [1, 2, 4] {
		raw_w := 25
		raw_h := 39
		mut px := []u8{len: raw_w * raw_h * ch}
		for i := 0; i < px.len; i++ {
			px[i] = u8((i * 17 + ch * 11) % 256)
		}
		src := core.DecodedPixels{
			pixels:   px
			width:    raw_w
			height:   raw_h
			channels: ch
			mime:     'image/png'
		}
		norm := gpu_pipeline.qp_normalize_control_map_rgb(&src, stage_w, stage_h, .crop)!
		assert norm.width == stage_w && norm.height == stage_h && norm.channels == 3
		assert norm.pixels.len == stage_w * stage_h * 3
	}

	// ControlNet arch-compatibility guard rejects an sd15 ControlNet for qwen_image_21.
	tmp := qpt_temp_dir('ctrl_arch_mismatch')
	defer {
		os.rmdir_all(tmp) or {}
	}
	sd15_path := os.join_path(tmp, 'sd15_canny.safetensors')
	qpt_write_min_sd15_safetensors(sd15_path)
	sd15_hdr := core.read_safetensors_header(sd15_path)!
	mut hdr_rejected := false
	gpu_qwen.validate_qwen21_fun_controlnet_header(&sd15_hdr) or {
		hdr_rejected = err.msg().contains('arch mismatch')
	}
	assert hdr_rejected, 'validate_qwen21_fun_controlnet_header must reject sd15 with arch mismatch'

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		controlnet_dir: tmp
	})
	plan := core.WorkflowPlan{
		arch:   .qwen_image_21
		stages: [
			core.WorkflowStage{
				width:       stage_w
				height:      stage_h
				steps:       4
				controlnets: [
					core.ControlNetUnit{
						model:   'sd15_canny'
						enabled: true
						weight:  1.0
					},
				]
			},
		]
	}
	mut resolve_rejected := false
	_ = resolve_live_qwen_controlnet(mut eng, mut rt, &plan) or {
		resolve_rejected = err.msg().contains('arch mismatch')
		false
	}
	assert resolve_rejected, 'resolve_live_qwen_controlnet must reject sd15 with arch mismatch'
}

struct SimArenaBlock {
mut:
	capacity u64
	offset   u64
}

// gpu_buf_scope_sim_multistep replays the exact multi-chunk GpuBufScope.alloc() + reset()
// state machine across multiple denoising steps without CUDA calls.
fn gpu_buf_scope_sim_multistep(steps int, allocs_per_step int, alloc_bytes u64) !(u64, u64, int, int, int) {
	if steps <= 0 || allocs_per_step <= 0 || alloc_bytes == 0 {
		return error('gpu_buf_scope_sim_multistep: invalid args steps=${steps} allocs=${allocs_per_step} bytes=${alloc_bytes}')
	}
	aligned := gpu_weights.gpu_arena_align_up(alloc_bytes, gpu_weights.gpu_buf_arena_align)!
	mut blocks := []SimArenaBlock{}
	mut cur_idx := 0
	mut total_cap := u64(0)
	mut max_chunk := u64(0)
	mut total_grows := 0
	mut grows_after_step0 := 0
	for step := 0; step < steps; step++ {
		for _ in 0 .. allocs_per_step {
			mut placed := false
			if blocks.len > 0 && cur_idx >= 0 && cur_idx < blocks.len {
				if aligned <= blocks[cur_idx].capacity - blocks[cur_idx].offset {
					blocks[cur_idx].offset = core.checked_add_u64(blocks[cur_idx].offset, aligned)!
					placed = true
				} else {
					for i := cur_idx + 1; i < blocks.len; i++ {
						if aligned <= blocks[i].capacity - blocks[i].offset {
							cur_idx = i
							blocks[i].offset = core.checked_add_u64(blocks[i].offset, aligned)!
							placed = true
							break
						}
					}
				}
			}
			if !placed {
				chunk_cap := gpu_weights.gpu_buf_scope_next_chunk_cap(total_cap, aligned)!
				blocks << SimArenaBlock{
					capacity: chunk_cap
					offset:   aligned
				}
				cur_idx = blocks.len - 1
				total_cap = core.checked_add_u64(total_cap, chunk_cap)!
				if chunk_cap > max_chunk {
					max_chunk = chunk_cap
				}
				total_grows++
				if step > 0 {
					grows_after_step0++
				}
			}
		}
		for i := 0; i < blocks.len; i++ {
			blocks[i].offset = 0
		}
		cur_idx = 0
	}
	return total_cap, max_chunk, blocks.len, total_grows, grows_after_step0
}

// Test: Multi-chunk GpuBufScope bounded allocation, 1-layer Qwen DiT KV reserve math,
//       and 24 GiB RTX 4090 Qwen-Image-2.1 Peak-VRAM Budget Proof.
// Purpose: Eliminate 1280 MiB OOM / 5.89 GiB retired graveyard and 60-layer KV slab blowup.
// Invariants: chunks <= 64 MiB (unless single alloc > 64 MiB), zero retired graveyard,
//             zero steady-state churn, total VRAM <= 20.5 GiB (>= 3.5 GiB headroom under 24 GiB).
fn test_gpu_buf_scope_next_cap_and_qwen_dit_exact_reserve_math() {
	// 1. Initial/small chunk growth doubles total while < 64 MiB, then caps each chunk at 64 MiB.
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(0, u64(512))!) == gpu_weights.gpu_buf_arena_min_block
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(0, u64(2) << 20)!) == u64(2) << 20
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(u64(4) << 20, u64(1) << 20)!) == u64(4) << 20
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(u64(32) << 20, u64(16) << 20)!) == u64(32) << 20
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(u64(64) << 20, u64(16) << 20)!) == u64(64) << 20
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(u64(1) << 30, u64(16) << 20)!) == gpu_weights.gpu_buf_arena_max_chunk
	// Exact-fit in (32 MiB, 64 MiB] avoids tail waste; > 64 MiB allocates exact aligned size.
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(u64(1) << 30, u64(40) << 20)!) == u64(40) << 20
	assert (gpu_weights.gpu_buf_scope_next_chunk_cap(u64(1) << 30, u64(96) << 20)!) == u64(96) << 20

	// 2. 25-step 1.2 GiB/step (30 x 40 MiB) simulation proves <= 64 MiB chunks, zero O(N^2) graveyard,
	//    and zero grows on steps 1..24.
	final_cap, max_chunk, num_chunks, total_grows, grows_after_step0 := gpu_buf_scope_sim_multistep(25,
		30, u64(40) << 20)!
	assert final_cap == u64(1200) << 20
	assert final_cap <= u64(1536) << 20
	assert max_chunk <= gpu_weights.gpu_buf_arena_max_chunk
	assert num_chunks == 30
	assert total_grows == 30
	assert grows_after_step0 == 0
	cap_50, mc_50, nc_50, grows_50, gas_50 := gpu_buf_scope_sim_multistep(50, 30, u64(40) << 20)!
	assert cap_50 == final_cap && mc_50 == max_chunk && nc_50 == num_chunks
	assert grows_50 == total_grows && gas_50 == 0
	// Also verify small-alloc packing (40 x 10 MiB = 400 MiB) caps chunks at 64 MiB and stabilizes.
	cap_sm, mc_sm, _, _, gas_sm := gpu_buf_scope_sim_multistep(25, 40, u64(10) << 20)!
	assert mc_sm <= gpu_weights.gpu_buf_arena_max_chunk
	assert cap_sm >= u64(400) << 20 && cap_sm <= u64(512) << 20
	assert gas_sm == 0
	if _, _, _, _, _ := gpu_buf_scope_sim_multistep(0, 30, u64(40) << 20) {
		assert false, 'expected zero steps rejection'
	}

	// 3. Exact QwenDitScratch reserve sum for bsz=1 (7 img_tok) and bsz=2 (9 img_tok).
	in_lat := i64(16 * 128 * 128)
	out_lat := i64(16 * 128 * 128)
	in_patch := i64(4096 * 64)
	out_patch := i64(4096 * 64)
	img_tok := i64(4096 * 3072)
	mlp := i64(4096 * 12288)
	hidden := 3072
	sinu_dim := 256
	blk_mod_cap := 6 * hidden

	align_bf16 := fn (elems i64) !u64 {
		return gpu_weights.gpu_arena_align_up(u64(elems) * u64(2), gpu_weights.gpu_buf_arena_align)
	}
	base_sum := align_bf16(in_lat)! + align_bf16(in_patch)! + align_bf16(out_patch)! +
		align_bf16(out_lat)! + u64(3) * align_bf16(mlp)! +
		gpu_weights.gpu_arena_align_up(u64(sizeof(f32)), gpu_weights.gpu_buf_arena_align)! +
		align_bf16(i64(sinu_dim))! + u64(4) * align_bf16(i64(hidden))! +
		align_bf16(i64(4 * hidden))! + align_bf16(i64(2 * hidden))! +
		align_bf16(i64(blk_mod_cap))!

	got_b1 := gpu_qwen.qwen_dit_scratch_total_bytes(1, in_lat, out_lat, in_patch, out_patch, img_tok, mlp,
		hidden, sinu_dim, blk_mod_cap)!
	assert got_b1 == base_sum + u64(7) * align_bf16(img_tok)!

	got_b2 := gpu_qwen.qwen_dit_scratch_total_bytes(2, in_lat, out_lat, in_patch, out_patch, img_tok, mlp,
		hidden, sinu_dim, blk_mod_cap)!
	assert got_b2 == base_sum + u64(9) * align_bf16(img_tok)!
	assert got_b2 - got_b1 == u64(2) * align_bf16(img_tok)!

	// 4. 24 GiB RTX 4090 Qwen-Image-2.1 Peak-VRAM Budget Proof at 1024x1024 and 968x1536
	//    (60 layers, h=3072, inter=12288, bsz=1 & bsz=2 + Fun-ControlNet multi-chunk arena).
	resident_bytes := u64(15565) << 20 // 15.20 GiB resident on 24 GiB target GPU
	budget_cap := u64(20992) << 20 // 20.50 GiB (>= 3.5 GiB headroom under 24 GiB RTX 4090)
	vram_24g := u64(24) << 30
	assert vram_24g - budget_cap == u64(3584) << 20
	cond_len := u64(256)
	pref_bytes := core.checked_mul_u64(core.checked_mul_u64(cond_len, u64(hidden))!, u64(2))!
	fun_ctrl_arena_12g := u64(1200) << 20 // 30 x 40 MiB multi-chunk Fun-ControlNet arena
	shapes := [
		[128, 128], // 1024x1024 -> ph=64, pw=64, img_len=4096
		[192, 122], // 968x1536 padded to patch=2 -> ph=96, pw=61, img_len=5856
	]
	for sh in shapes {
		lh := sh[0]
		lw := sh[1]
		ph := lh / 2
		pw := lw / 2
		img_len := i64(ph) * i64(pw)
		img_tok_1 := img_len * i64(hidden)
		img_tok_bytes := core.checked_mul_u64(u64(img_tok_1), u64(2))!
		kv_bytes := core.checked_add_u64(pref_bytes, img_tok_bytes)!
		kv_aligned := gpu_weights.gpu_arena_align_up(kv_bytes, gpu_weights.gpu_buf_arena_align)!
		kv_all_b1 := core.checked_mul_u64(kv_aligned, u64(2))!
		kv_b2_bytes := core.checked_mul_u64(kv_bytes, u64(2))!
		kv_b2_aligned := gpu_weights.gpu_arena_align_up(kv_b2_bytes, gpu_weights.gpu_buf_arena_align)!
		kv_all_b2 := core.checked_mul_u64(kv_b2_aligned, u64(2))!
		// 1-layer shared KV buffer stays <= 128 MiB (bsz=1) / <= 256 MiB (bsz=2) — 60x reduction.
		assert kv_all_b1 <= u64(128) << 20
		assert kv_all_b2 <= u64(256) << 20
		in_l := i64(16) * i64(lh) * i64(lw)
		in_p := img_len * i64(64)
		sc_b1 := gpu_qwen.qwen_dit_scratch_total_bytes(1, in_l, in_l, in_p, in_p, img_tok_1,
			img_len * i64(12288), hidden, sinu_dim, blk_mod_cap)!
		sc_b2 := gpu_qwen.qwen_dit_scratch_total_bytes(2, in_l, in_l * 2, in_p, in_p * 2, img_tok_1 * 2,
			img_len * 2 * i64(12288), hidden, sinu_dim, blk_mod_cap)!
		peak_b1 := resident_bytes + sc_b1 + kv_all_b1 + fun_ctrl_arena_12g
		peak_b2 := resident_bytes + sc_b2 + kv_all_b2 + fun_ctrl_arena_12g
		assert peak_b1 <= budget_cap, 'shape ${lw * 8}x${lh * 8} bsz=1 peak ${peak_b1} > ${budget_cap}'
		assert peak_b2 <= budget_cap, 'shape ${lw * 8}x${lh * 8} bsz=2 peak ${peak_b2} > ${budget_cap}'
	}

	// Invalid zero/negative element count fails closed.
	if _ := gpu_qwen.qwen_dit_scratch_total_bytes(1, 0, out_lat, in_patch, out_patch, img_tok, mlp, hidden,
		sinu_dim, blk_mod_cap) {
		assert false, 'expected zero in_lat rejection'
	}
}

fn test_resolve_denoise_sigmas_tail_turbo() {
	full := gpu_pipeline.resolve_denoise_sigmas_tail(core.turbo_8_step_sigmas, 1.0, 8)
	assert full.len == 9
	assert full[0] == 1.0
	assert full[full.len - 1] == 0.0
	assert full == core.turbo_8_step_sigmas

	t90 := gpu_pipeline.resolve_denoise_sigmas_tail(core.turbo_8_step_sigmas, 0.90, 8)
	assert t90 == [0.89508, 0.845148, 0.704534, 0.414568, 0.0]

	t75 := gpu_pipeline.resolve_denoise_sigmas_tail(core.turbo_8_step_sigmas, 0.75, 8)
	assert t75 == [0.704534, 0.414568, 0.0]

	t50 := gpu_pipeline.resolve_denoise_sigmas_tail(core.turbo_8_step_sigmas, 0.50, 8)
	assert t50 == [0.414568, 0.0]

	t25 := gpu_pipeline.resolve_denoise_sigmas_tail(core.turbo_8_step_sigmas, 0.25, 8)
	assert t25 == [0.414568, 0.0]

	// Exact on-grid anchor membership across all tested denoise values (zero off-grid rescaling).
	for target in [f32(0.95), f32(0.90), f32(0.75), f32(0.70), f32(0.50), f32(0.25)] {
		tail := gpu_pipeline.resolve_denoise_sigmas_tail(core.turbo_8_step_sigmas, target, 8)
		assert tail.len >= 2, 'expected >= 1 step for denoise=${target}, got len=${tail.len}'
		assert tail[tail.len - 1] == 0.0, 'expected terminal sigma 0.0, got ${tail[tail.len - 1]}'
		if tail.len > 2 {
			assert tail[0] <= f64(target), 'expected s0 <= ${target}, got ${tail[0]}'
		}
		for v in tail {
			assert v in core.turbo_8_step_sigmas, 'off-grid sigma ${v} for denoise=${target}'
		}
		for i := 0; i < tail.len - 1; i++ {
			assert tail[i] > tail[i + 1], 'expected strictly decreasing tail at ${i}: ${tail[i]} vs ${tail[i + 1]}'
		}
	}
}

fn test_guidance_clamp_zero_origin_rescale_parity() {
	// Non-zero-mean inputs distinguish zero-origin Lin et al. rescale from mean-preserving rescale.
	uncond := [1.0, 2.0, 1.5, 2.5, 1.2, 2.8]
	cond := [2.0, 4.0, 1.0, 5.0, 3.0, 3.0]
	scale := 5.0
	for phi in [0.0, 0.5, 1.0] {
		ref := core.cfg_combine_f64(uncond, cond, scale, phi)!
		mut raw := []f64{len: cond.len}
		for i := 0; i < cond.len; i++ {
			raw[i] = uncond[i] + scale * (cond[i] - uncond[i])
		}
		core.apply_cfg_rescale_f64(mut raw, cond, phi)
		for i := 0; i < raw.len; i++ {
			assert math.abs(raw[i] - ref[i]) < 1e-12, 'apply_cfg_rescale_f64 mismatch at phi=${phi}, i=${i}: ${raw[i]} vs ${ref[i]}'
		}
	}
	// Verify guidance_clamp + apply_cfg_rescale_f64 uses zero-origin formula (not mean-preserving).
	clamp_cfg := core.GuidanceClampConfig{
		enabled:     true
		percentile:  0.85
		mimic_scale: 3.0
	}
	base_clamped := guidance.apply_guidance_percentile_clamp_f64(uncond, cond, scale, clamp_cfg)!
	mut got := base_clamped.clone()
	core.apply_cfg_rescale_f64(mut got, cond, 0.7)
	std_cond := core.slice_std_f64(cond)
	std_base := core.slice_std_f64(base_clamped)
	assert std_base > 1e-6 && std_cond > 1e-6
	factor := std_cond / std_base
	mut mean_base := 0.0
	for v in base_clamped {
		mean_base += v
	}
	mean_base /= f64(base_clamped.len)
	mut max_diff_from_mean_preserving := 0.0
	for i := 0; i < got.len; i++ {
		want_zero_origin := 0.7 * (base_clamped[i] * factor) + 0.3 * base_clamped[i]
		assert math.abs(got[i] - want_zero_origin) < 1e-12, 'zero-origin mismatch at ${i}: ${got[i]} vs ${want_zero_origin}'
		mean_pres := mean_base + (base_clamped[i] - mean_base) * (0.7 * factor + 0.3)
		d := math.abs(got[i] - mean_pres)
		if d > max_diff_from_mean_preserving {
			max_diff_from_mean_preserving = d
		}
	}
	assert max_diff_from_mean_preserving > 1e-2, 'expected zero-origin to differ from mean-preserving, max_diff=${max_diff_from_mean_preserving}'

	// Zero / near-zero std guards leave values finite and unchanged.
	mut flat := [3.0, 3.0, 3.0, 3.0]
	core.apply_cfg_rescale_f64(mut flat, [1.0, 2.0, 3.0, 4.0], 1.0)
	for v in flat {
		assert v == 3.0
	}
	mut varying := [1.0, 2.0, 4.0, 5.0]
	core.apply_cfg_rescale_f64(mut varying, [2.0, 2.0, 2.0, 2.0], 1.0)
	assert varying == [1.0, 2.0, 4.0, 5.0]
}

fn test_qp_effective_guidance_mode_pag_zero_falls_back_to_cfg() {
	assert gpu_pipeline.qp_effective_guidance_mode(.pag, 0.0) == .cfg
	assert gpu_pipeline.qp_effective_guidance_mode(.pag, -0.5) == .cfg
	assert gpu_pipeline.qp_effective_guidance_mode(.pag, 1.5) == .pag
	for mode in [core.GuidanceMode.cfg, .cfg_zero_star, .apg, .nag] {
		assert gpu_pipeline.qp_effective_guidance_mode(mode, 0.0) == mode
		assert gpu_pipeline.qp_effective_guidance_mode(mode, 1.5) == mode
	}
}

fn test_qwen_vae_banner_8x513_tile_starts() {
	// Mirrors gpu_qwen_vae.v clamping (tile_lat=64, overlap_lat=8) for extreme aspect ratios.
	lat_w := 513
	lat_h := 8
	tile_lat := 64
	overlap_lat := 8
	ltw := if tile_lat < lat_w { tile_lat } else { lat_w }
	lth := if tile_lat < lat_h { tile_lat } else { lat_h }
	xs := if lat_w <= ltw {
		[0]
	} else {
		cpu_arch.tile_axis_starts_checked(lat_w, ltw, overlap_lat) or { panic(err) }
	}
	ys := if lat_h <= lth {
		[0]
	} else {
		cpu_arch.tile_axis_starts_checked(lat_h, lth, overlap_lat) or { panic(err) }
	}
	assert ys == [0]
	assert xs == [0, 56, 112, 168, 224, 280, 336, 392, 448, 449]
	mut rejected := false
	_ = cpu_arch.tile_axis_starts_checked(lat_h, lth, overlap_lat) or {
		rejected = true
		[]int{}
	}
	assert rejected
}
