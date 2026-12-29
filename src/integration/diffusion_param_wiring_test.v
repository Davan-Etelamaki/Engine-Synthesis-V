// Runtime behavioral propagation tests for diffusion engine, LoRA, ControlNet,
// textual inversion, optional adapter, and color_match parameter wiring.
// Proves end-to-end propagation and fail-closed rejection with zero silent drops.
// Covers per-stage LoRAs, SD3.5 ControlNet header/loader, and multi-CN Qwen checks.
module integration

import cuda
import encoding.base64
import math
import os
import diffusion.core
import diffusion.engine
import diffusion.gpu_pipeline
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.imaging

fn dpw_emit_param_receipt(name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'diffusion_param_wiring.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|param_prop|${name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

fn make_solid_png_b64_for_wiring_test(w int, h int, r u8, g u8, b u8) string {
	mut px := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		px[i * 3] = r
		px[i * 3 + 1] = g
		px[i * 3 + 2] = b
	}
	enc := imaging.encode_image(px, w, h, 3, .png, 100, 1) or { panic('encode_image failed: ${err}') }
	return base64.encode(enc.data)
}

fn write_test_sd35_cn_safetensors(path string, header_json string, payload_len int) {
	hdr_bytes := header_json.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut data := []u8{cap: 8 + hdr_bytes.len + payload_len}
	for i := 0; i < 8; i++ {
		data << u8((hdr_len >> u64(i * 8)) & u64(0xff))
	}
	data << hdr_bytes
	for _ in 0 .. payload_len {
		data << u8(0)
	}
	os.write_file_array(path, data) or { panic('write safetensors failed: ${err}') }
}

fn test_collect_effective_plan_loras_merges_and_deduplicates() {
	plan := core.WorkflowPlan{
		loras:  [
			core.LoraUnit{
				name:          'global_style'
				weight:        0.8
				text_weight:   0.8
				block_weights: [f32(1.0), f32(0.5)]
			},
		]
		stages: [
			core.WorkflowStage{
				loras: [
					core.LoraUnit{
						name:          'global_style'
						weight:        0.8
						text_weight:   0.8
						block_weights: [f32(1.0), f32(0.5)]
					},
					core.LoraUnit{
						name:        'stage0_detail'
						weight:      0.6
						text_weight: 0.6
					},
				]
			},
			core.WorkflowStage{
				loras: [
					core.LoraUnit{
						name:        'stage1_refine'
						weight:      0.4
						text_weight: 0.4
					},
				]
			},
		]
	}
	eff := engine.collect_effective_plan_loras(&plan)
	assert eff.len == 3
	assert eff[0].name == 'global_style'
	assert eff[0].block_weights.len == 2
	assert math.abs(f64(eff[0].block_weights[1]) - 0.5) < 1e-6
	assert eff[1].name == 'stage0_detail'
	assert eff[2].name == 'stage1_refine'
	dpw_emit_param_receipt('diffusion.plan_loras_merge_dedup', 'test_collect_effective_plan_loras_merges_and_deduplicates')
}

fn test_lora_unit_runtime_support_fail_closed() {
	te_entry := core.ResolvedLoraPlanEntry{
		unit:   core.LoraUnit{
			name:        'te_split'
			weight:      0.8
			text_weight: 0.4
			start_step:  0.0
			end_step:    1.0
		}
		parsed: core.ParsedLora{
			pairs: [
				core.LoraPair{
					target_key: 'lora_te_text_model_encoder_layers_0_mlp_fc1'
				},
			]
		}
	}
	mut te_rejected := false
	engine.validate_lora_unit_runtime_support(te_entry) or { te_rejected = true }
	assert te_rejected

	// Distinct text_weight with only UNet/DiT pairs (no TE pairs) is allowed.
	unet_entry := core.ResolvedLoraPlanEntry{
		unit:   core.LoraUnit{
			name:        'unet_only'
			weight:      0.8
			text_weight: 0.4
			start_step:  0.0
			end_step:    1.0
		}
		parsed: core.ParsedLora{
			pairs: [
				core.LoraPair{
					target_key: 'lora_unet_down_blocks_0_attentions_0_to_q'
				},
			]
		}
	}
	engine.validate_lora_unit_runtime_support(unet_entry) or {
		assert false, 'unet-only lora should pass: ${err}'
	}

	// Partial step window fails closed clearly (no silent drop).
	step_entry := core.ResolvedLoraPlanEntry{
		unit:   core.LoraUnit{
			name:        'partial_step'
			weight:      0.8
			text_weight: 0.8
			start_step:  0.2
			end_step:    0.8
		}
		parsed: core.ParsedLora{}
	}
	mut step_rejected := false
	engine.validate_lora_unit_runtime_support(step_entry) or { step_rejected = true }
	assert step_rejected
	dpw_emit_param_receipt('diffusion.lora_runtime_support_fail_closed', 'test_lora_unit_runtime_support_fail_closed')
}

fn test_embeddings_positive_auto_trigger_and_neg_patch_resolution() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	mut vec_pos := []f32{len: 768, init: f32(0.25)}
	mut vec_neg := []f32{len: 768, init: f32(-0.5)}
	eng.embeddings.entries['sks_style'] = core.LoadedEmbedding{
		name:       'sks_style'
		trigger:    'sks_style'
		vectors:    {
			'clip_l': vec_pos
		}
		dims:       {
			'clip_l': 768
		}
		num_tokens: 1
	}
	eng.embeddings.entries['bad_hands'] = core.LoadedEmbedding{
		name:       'bad_hands'
		trigger:    'bad_hands'
		vectors:    {
			'clip_l': vec_neg
		}
		dims:       {
			'clip_l': 768
		}
		num_tokens: 1
	}

	// Positive prompt trigger must auto-detect even when plan.embeddings is empty!
	plan := core.WorkflowPlan{
		prompt:          'a portrait in sks_style lighting'
		negative_prompt: 'blurry, bad_hands, lowres'
		embeddings:      []core.EmbeddingUnit{}
		stages:          [
			core.WorkflowStage{
				width:  512
				height: 512
				steps:  4
			},
		]
	}
	_, _, _, _, emb_patch := engine.resolve_live_lora_and_adapters(mut eng, &plan, .sd15, unsafe { nil },
		cuda.Stream(unsafe { nil })) or {
		assert false, 'resolve_live_lora_and_adapters failed: ${err}'
		return
	}
	assert emb_patch.slices.len == 1
	assert emb_patch.slices[0].trigger == 'sks_style'
	assert emb_patch.slices[0].hidden_dim == 768

	// Negative prompt trigger must also resolve for multi-arch!
	neg_patch := engine.resolve_arch_neg_embedding_patch(&eng.embeddings, &plan, .sd15) or {
		assert false, 'resolve_arch_neg_embedding_patch failed: ${err}'
		return
	}
	assert neg_patch.slices.len == 1
	assert neg_patch.slices[0].trigger == 'bad_hands'
	assert math.abs(f64(neg_patch.slices[0].vectors[0]) + 0.5) < 1e-6

	// Plain negative prompt yields empty patch.
	plain_plan := core.WorkflowPlan{
		negative_prompt: 'blurry, lowres'
	}
	empty_neg := engine.resolve_arch_neg_embedding_patch(&eng.embeddings, &plain_plan, .sd15) or {
		assert false, 'empty neg patch failed: ${err}'
		return
	}
	assert empty_neg.slices.len == 0
	dpw_emit_param_receipt('diffusion.embeddings_pos_neg_trigger', 'test_embeddings_positive_auto_trigger_and_neg_patch_resolution')
}

fn test_generate_color_match_reference_and_fail_closed() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	// Register a deterministic blue-tinted mock backend.
	eng.register_backend('cm_test_model', engine.RegisteredBackend{
		arch:        .qwen_image_21
		name:        'cm_test_model'
		generate_fn: fn (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = init_image
			_ = mask
			_ = control_maps
			_ = strength
			_ = mask_feather
			w := plan.stages[0].width
			h := plan.stages[0].height
			mut px := []u8{len: w * h * 3}
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					off := (y * w + x) * 3
					px[off] = u8(20 + (x % 20))
					px[off + 1] = u8(40 + (y % 20))
					px[off + 2] = u8(210 + ((x + y) % 20))
				}
			}
			return imaging.encode_image(px, w, h, 3, plan.output_format, plan.output_compression, seed)
		}
	}) or { panic(err) }

	// 1. color_match requested with NO reference image must fail closed!
	mut fail_no_ref := false
	eng.generate(&core.ImageGenRequest{
		model:       'cm_test_model'
		prompt:      'test'
		width:       32
		height:      32
		steps:       2
		cfg_scale:   1.0
		seed:        7
		color_match: 'stats'
	}) or { fail_no_ref = true }
	assert fail_no_ref

	// 2. color_match='stats' WITH warm-red reference shifts output R > B!
	ref_b64 := make_solid_png_b64_for_wiring_test(32, 32, 220, 60, 30)
	res_base := eng.generate(&core.ImageGenRequest{
		model:     'cm_test_model'
		prompt:    'test'
		width:     32
		height:    32
		steps:     2
		cfg_scale: 1.0
		seed:      7
	}) or {
		assert false, 'baseline generate failed: ${err}'
		return
	}
	res_cm := eng.generate(&core.ImageGenRequest{
		model:                'cm_test_model'
		prompt:               'test'
		width:                32
		height:               32
		steps:                2
		cfg_scale:            1.0
		seed:                 7
		color_match:          'stats'
		reference_images_b64: [ref_b64]
	}) or {
		assert false, 'color_match generate failed: ${err}'
		return
	}
	dec_base := imaging.decode_image(res_base.images[0].data) or { panic(err) }
	dec_cm := imaging.decode_image(res_cm.images[0].data) or { panic(err) }
	// Baseline is blue-dominant; color-matched output must shift strongly toward red.
	assert dec_base.pixels[2] > dec_base.pixels[0]
	assert dec_cm.pixels[0] > dec_base.pixels[0] + 100
	assert dec_cm.pixels[2] < dec_base.pixels[2] - 100
	dpw_emit_param_receipt('diffusion.color_match_stats_and_fail_closed', 'test_generate_color_match_reference_and_fail_closed')
}

fn test_sd35_controlnet_header_validation_and_resolver() {
	tmp := os.join_path(os.temp_dir(), 'esv_sd35_cn_test_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }

	// Native SD3.5 ControlNet (3 blocks).
	native_path := os.join_path(tmp, 'sd35_canny.safetensors')
	native_hdr := '{"__metadata__":{"exl3_arch":"sd35"},"control_proj.weight":{"dtype":"BF16","shape":[16,16,2,2],"data_offsets":[0,2048]},"joint_blocks.0.x_block.attn.qkv.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[2048,2560]},"zero_out_projs.2.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[2560,3072]}}'
	write_test_sd35_cn_safetensors(native_path, native_hdr, 3072)
	hdr_n := core.read_safetensors_header(native_path) or { panic(err) }
	nb_n := engine.validate_sd35_controlnet_header(&hdr_n) or {
		assert false, 'native sd35 cn failed: ${err}'
		return
	}
	assert nb_n == 3

	// Diffusers SD3.5 ControlNet (2 blocks via pos_embed.proj + transformer_blocks + controlnet_blocks).
	diff_path := os.join_path(tmp, 'sd35_diffusers.safetensors')
	diff_hdr := '{"pos_embed.proj.weight":{"dtype":"BF16","shape":[16,16,2,2],"data_offsets":[0,2048]},"transformer_blocks.1.attn.to_q.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[2048,2560]},"controlnet_blocks.1.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[2560,3072]}}'
	write_test_sd35_cn_safetensors(diff_path, diff_hdr, 3072)
	hdr_d := core.read_safetensors_header(diff_path) or { panic(err) }
	nb_d := engine.validate_sd35_controlnet_header(&hdr_d) or {
		assert false, 'diffusers sd35 cn failed: ${err}'
		return
	}
	assert nb_d == 2

	// Wrong arch metadata must fail closed.
	bad_arch_path := os.join_path(tmp, 'sd15_wrong.safetensors')
	bad_arch_hdr := '{"__metadata__":{"exl3_arch":"sd15"},"control_proj.weight":{"dtype":"BF16","shape":[16,16,2,2],"data_offsets":[0,2048]},"joint_blocks.0.w":{"dtype":"BF16","shape":[16,16],"data_offsets":[2048,2560]}}'
	write_test_sd35_cn_safetensors(bad_arch_path, bad_arch_hdr, 2560)
	hdr_b := core.read_safetensors_header(bad_arch_path) or { panic(err) }
	mut bad_rejected := false
	_ = engine.validate_sd35_controlnet_header(&hdr_b) or {
		bad_rejected = true
		0
	}
	assert bad_rejected

	// Empty plan returns empty list cleanly.
	empty_plan := core.WorkflowPlan{
		stages: [core.WorkflowStage{}]
	}
	cns_empty := engine.resolve_live_sd35_controlnets(unsafe { nil }, tmp, &empty_plan,
		cuda.Stream(unsafe { nil })) or {
		assert false, 'empty sd35 cn plan failed: ${err}'
		return
	}
	assert cns_empty.len == 0

	// Active wrong-arch CN in plan fails closed during resolve_live_sd35_controlnets.
	bad_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				controlnets: [
					core.ControlNetUnit{
						model:   'sd15_wrong'
						enabled: true
						weight:  0.8
					},
				]
			},
		]
	}
	mut resolver_rejected_arch := false
	_ = engine.resolve_live_sd35_controlnets(unsafe { nil }, tmp, &bad_plan,
		cuda.Stream(unsafe { nil })) or {
		resolver_rejected_arch = true
		[]gpu_sd_flux.GpuSd35ControlNet{}
	}
	assert resolver_rejected_arch
	dpw_emit_param_receipt('diffusion.sd35_controlnet_header_resolver', 'test_sd35_controlnet_header_validation_and_resolver')
}

fn test_optional_adapters_and_qwen_multi_cn_guards_fail_closed() {
	eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	ref_b64 := make_solid_png_b64_for_wiring_test(16, 16, 128, 128, 128)

	// T2I adapter without image_b64 fails closed.
	mut t2i_no_img := false
	_ = engine.resolve_live_optional_adapters(&eng, &core.WorkflowPlan{
		t2i_adapters: [core.AdapterSpec{
			name: 't2i_canny'
			path: 't2i_canny.safetensors'
		}]
	}, .sdxl) or {
		t2i_no_img = err.msg().contains('image_b64')
		engine.ResolvedLiveAdapters{}
	}
	assert t2i_no_img

	// IP-Adapter fails closed clearly when controlnet_dir / encoder weights are absent.
	mut ip_rejected := false
	_ = engine.resolve_live_optional_adapters(&eng, &core.WorkflowPlan{
		ip_adapters: [core.AdapterSpec{
			name:      'ip_plus'
			path:      'ip_plus.safetensors'
			image_b64: ref_b64
		}]
	}, .sdxl) or {
		ip_rejected = true
		engine.ResolvedLiveAdapters{}
	}
	assert ip_rejected

	// IP-Adapter without image_b64 fails closed immediately.
	mut ip_no_img := false
	_ = engine.resolve_live_optional_adapters(&eng, &core.WorkflowPlan{
		ip_adapters: [core.AdapterSpec{
			name: 'ip_plus'
			path: 'ip_plus.safetensors'
		}]
	}, .sdxl) or {
		ip_no_img = err.msg().contains('image_b64')
		engine.ResolvedLiveAdapters{}
	}
	assert ip_no_img

	// Qwen qp_prepare_controlnet_residuals accepts 2 control_maps paired with 2 enabled units
	// (advancing past count validation to weight validation instead of rejecting len > 1).
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch:               .qwen_image_21
		has_controlnet:     true
		controlnet_weights: &gpu_weights.GpuModelWeights{}
	}
	mut scope := gpu_weights.GpuBufScope{}
	two_stage := core.WorkflowStage{
		controlnets: [
			core.ControlNetUnit{
				model:   'cn0'
				enabled: true
				weight:  0.8
			},
			core.ControlNetUnit{
				model:   'cn1'
				enabled: true
				weight:  0.5
			},
		]
	}
	mut multi_err := ''
	_, _ = gpu_pipeline.qp_prepare_controlnet_residuals(mut rt, &two_stage, [core.EncodedImage{}, core.EncodedImage{}],
		2, 2, mut scope) or {
		multi_err = err.msg()
		[]voidptr{}, false
	}
	assert multi_err.contains('lack real latent encoder tensors'), 'unexpected error: ${multi_err}'
	dpw_emit_param_receipt('diffusion.optional_adapters_qwen_multi_cn', 'test_optional_adapters_and_qwen_multi_cn_guards_fail_closed')
}

fn test_advanced_adapter_and_cache_params_propagate_and_fail_closed() {
	eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	ref_b64 := make_solid_png_b64_for_wiring_test(16, 16, 64, 96, 128)
	req := core.ImageGenRequest{
		prompt:         'wire test'
		width:          64
		height:         64
		steps:          4
		cache_mode:     .taylorseer
		cache_thresh:   0.25
		cache_order:    3
		cache_interval: 4
		t2i_adapters:   [
			core.AdapterSpec{
				name:      't2i_depth'
				path:      't2i_depth.safetensors'
				scale:     0.8
				image_b64: ref_b64
			},
		]
		ip_adapters:    [
			core.AdapterSpec{
				name:      'ip_ref'
				path:      'ip_ref.safetensors'
				scale:     0.6
				image_b64: ref_b64
			},
		]
	}
	plan := engine.build_workflow_plan(req, .sd35) or { panic('build_workflow_plan failed: ${err}') }
	assert plan.t2i_adapters.len == 1 && plan.t2i_adapters[0].name == 't2i_depth'
	assert plan.ip_adapters.len == 1 && plan.ip_adapters[0].name == 'ip_ref'
	assert plan.cache_thresh == f32(0.25)
	assert plan.cache_order == 3
	assert plan.cache_interval == 4

	// Unsupported arch for T2I adapter fails closed (no silent drop).
	mut t2i_arch_err := ''
	_ = engine.resolve_live_optional_adapters(&eng, &core.WorkflowPlan{
		t2i_adapters: plan.t2i_adapters
	}, .sd35) or {
		t2i_arch_err = err.msg()
		engine.ResolvedLiveAdapters{}
	}
	assert t2i_arch_err.len > 0

	// Unsupported arch for IP-Adapter fails closed (no silent drop).
	mut ip_arch_err := ''
	_ = engine.resolve_live_optional_adapters(&eng, &core.WorkflowPlan{
		ip_adapters: plan.ip_adapters
	}, .qwen_image_21) or {
		ip_arch_err = err.msg()
		engine.ResolvedLiveAdapters{}
	}
	assert ip_arch_err.contains('requires SD1.5 or SDXL')

	// Step cache tracker consumes cache_thresh, cache_order, cache_interval from plan.
	tc_plan := core.WorkflowPlan{
		...plan
		cache_mode: .teacache
	}
	tr := gpu_pipeline.new_multi_step_cache_tracker(&tc_plan, 8, 16) or {
		panic('new_multi_step_cache_tracker failed: ${err}')
	}
	assert tr.cache_interval == 4
	assert tr.deep_cfg.interval == 4
	assert tr.tea_cfg.rel_l1_thresh == 0.25
	assert tr.fb_cfg.rel_l1_thresh == 0.25
	dpw_emit_param_receipt('diffusion.advanced_cache_and_adapter_wiring', 'test_advanced_adapter_and_cache_params_propagate_and_fail_closed')
}
